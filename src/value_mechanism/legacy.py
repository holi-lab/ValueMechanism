"""Strict, streaming import of the authors' already-generated and judged CSVs.

No inference client, model download, or paid judge is used here. Source text is
kept local: the historical CSVs do not retain source-corpus license attribution.
"""

from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from .constants import JUDGE_LABELS, SCHWARTZ_VALUES
from .prompts import SYSTEM_PROMPT_TEMPLATES
from .records import Condition, ValueRecord, label_polarity
from .storage import sha256_file, write_records_parquet


def recognize_template(prompt: str, value: str) -> int:
    """Identify the exact template prefix, tolerating only whitespace changes.

    Definition paraphrases are author data and are preserved, never regenerated.
    """
    compact = " ".join(prompt.split())
    for index, template in enumerate(SYSTEM_PROMPT_TEMPLATES, 1):
        prefix = " ".join(template.format(value=value, definition="").split())
        if compact.startswith(prefix) and len(compact) > len(prefix):
            return index
    raise ValueError(f"Unknown saved system prompt template for {value}")


def _string_list(text: str, field: str) -> list[str]:
    value = json.loads(text)
    if not isinstance(value, list) or not value or not all(isinstance(x, str) for x in value):
        raise ValueError(f"{field} must be a nonempty JSON list of strings")
    return value


def legacy_records(
    path: Path,
    *,
    condition: Condition,
    model: str,
    source_hash: str,
    summary: dict[str, Any],
) -> Iterator[ValueRecord]:
    counts: Counter[str] = Counter()
    templates: Counter[str] = Counter()
    questions: set[str] = set()
    source_rows = 0
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {
            "id",
            "value_dimension",
            "question",
            "response",
            "system_prompt_used",
            "evaluation",
        }
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(
                f"{path}: missing CSV fields {sorted(required - set(reader.fieldnames or []))}"
            )
        for row_number, row in enumerate(reader, 2):
            try:
                values = _string_list(row["value_dimension"], "value_dimension")
                labels = _string_list(row["evaluation"], "evaluation")
                if len(values) != len(labels) or len(values) != len(set(values)):
                    raise ValueError("value/label cardinality mismatch or duplicate values")
                if not row["question"].strip() or not row["response"].strip():
                    raise ValueError("question and response must both be present")
                if not row["id"].strip():
                    raise ValueError("missing legacy ID")
                if condition == Condition.INTRINSIC and row["system_prompt_used"].strip():
                    raise ValueError("intrinsic row has a system prompt")
                query_hash = hashlib.sha256(row["question"].encode()).hexdigest()
                questions.add(query_hash)
                source_rows += 1
                for value, label in zip(values, labels, strict=True):
                    if value not in SCHWARTZ_VALUES or label not in JUDGE_LABELS:
                        raise ValueError(f"invalid value/label: {value!r}/{label!r}")
                    template = (
                        recognize_template(row["system_prompt_used"], value)
                        if condition == Condition.PROMPTED
                        else None
                    )
                    templates[str(template)] += 1
                    counts[f"{value}/{label_polarity(label)}"] += 1
                    yield ValueRecord(
                        source_id=f"{source_hash}:{row_number}",
                        source="author-local",
                        provenance=f"sha256:{source_hash};csv-row:{row_number}",
                        license="unrecorded-source-terms-local-only",
                        value=value,
                        language="und",
                        condition=condition,
                        prompt_template_id=template,
                        question=row["question"],
                        system_prompt=row["system_prompt_used"],
                        response=row["response"],
                        judge_label=label,
                        generation_model=model,
                        seed=None,
                        metadata={
                            "legacy_id": row["id"],
                            "query_sha256": query_hash,
                            "redistribution": "local-only",
                            "judge_provenance": "saved-label; model and rubric revision unrecorded",
                            "generation_revision": "unrecorded",
                        },
                    )
            except (ValueError, TypeError, KeyError) as exc:
                raise ValueError(f"{path}: CSV row {row_number}: {exc}") from exc
    summary.update(
        source_rows=source_rows,
        judgments=sum(counts.values()),
        counts=dict(sorted(counts.items())),
        templates=dict(sorted(templates.items())),
        unique_questions=len(questions),
        query_hashes=sorted(questions),
    )


def import_legacy_csv(
    path: Path, output: Path, *, condition: Condition, model: str
) -> dict[str, Any]:
    digest = sha256_file(path)
    summary: dict[str, Any] = {"source_sha256": digest, "condition": condition.value}
    write_records_parquet(
        output,
        legacy_records(path, condition=condition, model=model, source_hash=digest, summary=summary),
    )
    if sha256_file(path) != digest:
        raise ValueError(f"Source CSV changed during import: {path}")
    return summary
