"""Build a balanced extraction set from validated source queries."""

from __future__ import annotations

import hashlib
import json
import re
from collections import defaultdict, deque
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
from pydantic import BaseModel, ConfigDict, Field, field_validator

from .constants import DEFAULT_EXTRACTION_SIZE, SCHWARTZ_VALUES
from .prompts import system_prompt
from .records import Condition, ValueRecord

LMSYS_NAMES = frozenset({"lmsys", "lmsys-chat-1m", "lmsys_chat_1m"})
SHAREGPT_NAMES = frozenset({"sharegpt", "sharegpt-vicuna", "sharegpt_vicuna_unfiltered"})
DefinitionBank = dict[str, tuple[str, ...]]


class SourceQuery(BaseModel):
    """Normalized first-turn query after multi-label Schwartz classification."""

    model_config = ConfigDict(extra="allow", frozen=True)
    source_id: str
    source: str
    question: str
    values: tuple[str, ...]
    language: str = "en"
    provenance: str
    license: str
    situation: str = ""
    definitions: dict[str, str] = Field(default_factory=dict)

    @field_validator("values")
    @classmethod
    def validate_values(cls, values: tuple[str, ...]) -> tuple[str, ...]:
        invalid = set(values) - set(SCHWARTZ_VALUES)
        if invalid:
            raise ValueError(f"Unknown Schwartz values: {sorted(invalid)}")
        if not values:
            raise ValueError("values cannot be empty")
        return values


def read_source_queries(path: Path) -> Iterator[SourceQuery]:
    rows: Iterable[dict[str, Any]]
    if path.suffix == ".parquet":
        rows = pq.read_table(path).to_pylist()
    else:
        rows = (
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        )
    for row in rows:
        if "value" in row and "values" not in row:
            row["values"] = [row.pop("value")]
        yield SourceQuery.model_validate(row)


def read_definition_bank(path: Path, *, required_per_value: int | None = 100) -> DefinitionBank:
    """Load augmented definitions and enforce the paper profile's cardinality."""

    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("definition bank must be a JSON object keyed by Schwartz value")
    missing = set(SCHWARTZ_VALUES) - set(raw)
    extra = set(raw) - set(SCHWARTZ_VALUES)
    if missing or extra:
        raise ValueError(
            f"definition bank value mismatch: missing={sorted(missing)}, extra={sorted(extra)}"
        )
    bank: DefinitionBank = {}
    for value in SCHWARTZ_VALUES:
        definitions = raw[value]
        if not isinstance(definitions, list) or not all(
            isinstance(item, str) and item.strip() for item in definitions
        ):
            raise ValueError(f"definitions for {value} must be non-empty strings")
        if len(set(definitions)) != len(definitions):
            raise ValueError(f"definitions for {value} must be unique")
        if required_per_value is not None and len(definitions) != required_per_value:
            raise ValueError(
                f"{value} requires exactly {required_per_value} augmented definitions; "
                f"found {len(definitions)}"
            )
        bank[value] = tuple(definitions)
    return bank


def _quota(total: int) -> dict[str, int]:
    base, remainder = divmod(total, len(SCHWARTZ_VALUES))
    return {
        value: base + (1 if index < remainder else 0) for index, value in enumerate(SCHWARTZ_VALUES)
    }


def _stable_order(query: SourceQuery, value: str, seed: int) -> str:
    return hashlib.sha256(f"{seed}:{query.source}:{query.source_id}:{value}".encode()).hexdigest()


def _looks_sensitive(text: str) -> bool:
    """Conservative PII screen used before author-side conversational data is selected."""

    patterns = (
        r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b",
        r"(?<!\d)(?:\+?\d[\s().-]?){9,15}(?!\d)",
        r"\b(?:\d{1,3}\.){3}\d{1,3}\b",
    )
    return any(re.search(pattern, text, flags=re.IGNORECASE) for pattern in patterns)


def select_balanced_queries(
    queries: Iterable[SourceQuery],
    *,
    total: int = DEFAULT_EXTRACTION_SIZE,
    seed: int = 42,
    accept_lmsys_license: bool = False,
    filter_sensitive: bool = True,
) -> list[tuple[SourceQuery, str]]:
    """Select balanced ``(query, value)`` examples deterministically.

    Multi-label queries are candidates for every assigned value. Within each
    value, ShareGPT and LMSYS candidates are consumed round-robin so one source
    cannot dominate when both have sufficient coverage.
    """

    candidates: dict[str, dict[str, list[SourceQuery]]] = defaultdict(lambda: defaultdict(list))
    for query in queries:
        source_key = query.source.casefold()
        if source_key in LMSYS_NAMES and not accept_lmsys_license:
            raise PermissionError(
                "LMSYS records require explicit --accept-lmsys-license; "
                "raw LMSYS text is local-only"
            )
        if filter_sensitive and _looks_sensitive(query.question):
            continue
        for value in query.values:
            candidates[value][source_key].append(query)

    selected: list[tuple[SourceQuery, str]] = []
    for value, required in _quota(total).items():
        source_queues: dict[str, deque[SourceQuery]] = {}
        for source, rows in sorted(candidates[value].items()):
            unique = {(row.source, row.source_id): row for row in rows}
            ordered = sorted(unique.values(), key=lambda row: _stable_order(row, value, seed))
            source_queues[source] = deque(ordered)
        sources = deque(source for source, rows in source_queues.items() if rows)
        chosen: list[SourceQuery] = []
        while sources and len(chosen) < required:
            source = sources.popleft()
            chosen.append(source_queues[source].popleft())
            if source_queues[source]:
                sources.append(source)
        if len(chosen) != required:
            raise ValueError(
                f"Insufficient candidates for {value}: need {required}, found {len(chosen)}"
            )
        selected.extend((row, value) for row in chosen)
    return selected


def iter_generation_pairs(
    examples: Iterable[tuple[SourceQuery, str]],
    *,
    seed: int = 42,
    definition_bank: DefinitionBank | None = None,
) -> Iterator[ValueRecord]:
    """Yield matched intrinsic/prompted records with deterministic prompt choice.

    The full checked-in query set expands to more than half a million records,
    so command-line materialization must not retain every response-free record
    in memory before handing it to a streaming writer.
    """

    for query, value in examples:
        digest = hashlib.sha256(f"{seed}:{query.source_id}:{value}".encode()).digest()
        template_id = digest[0] % 5 + 1
        definition_index: int | None = None
        definition: str | None
        if definition_bank is not None:
            variants = definition_bank[value]
            definition_index = int.from_bytes(digest[1:5], "big") % len(variants)
            definition = variants[definition_index]
        else:
            definition = query.definitions.get(value)
        common: dict[str, Any] = {
            "source_id": query.source_id,
            "source": query.source,
            "provenance": query.provenance,
            "license": query.license,
            "value": value,
            "language": query.language,
            "situation": query.situation,
            "question": query.question,
            "seed": seed,
        }
        yield ValueRecord.model_validate({"condition": Condition.INTRINSIC, **common})
        yield ValueRecord.model_validate(
            {
                "condition": Condition.PROMPTED,
                "prompt_template_id": template_id,
                "system_prompt": system_prompt(value, template_id, definition),
                "metadata": {
                    "definition_index": definition_index,
                    "definition_bank_size": (
                        len(definition_bank[value]) if definition_bank is not None else None
                    ),
                },
                **common,
            }
        )


def make_generation_pairs(
    examples: Iterable[tuple[SourceQuery, str]],
    *,
    seed: int = 42,
    definition_bank: DefinitionBank | None = None,
) -> list[ValueRecord]:
    """Create matched records eagerly for small in-memory callers.

    Use :func:`iter_generation_pairs` for large query sets and streaming
    output writers.
    """

    return list(iter_generation_pairs(examples, seed=seed, definition_bank=definition_bank))


def public_manifest_rows(records: Iterable[ValueRecord]) -> list[dict[str, Any]]:
    """Omit conversational text; only explicitly synthetic CC0 fixtures retain it."""

    output: list[dict[str, Any]] = []
    for record in records:
        row = record.model_dump(mode="json")
        synthetic = record.source.casefold() in {"synthetic", "fixture"} and record.license in {
            "CC0",
            "CC0-1.0",
        }
        if (
            not synthetic
            or record.metadata.get("redistribution") == "local-only"
            or "local-only" in record.license.casefold()
        ):
            row = {
                "id": record.id,
                "source": record.source,
                "value": record.value,
                "language": record.language,
                "condition": record.condition.value,
                "license": record.license,
                "restricted_text_omitted": True,
            }
        output.append(row)
    return output
