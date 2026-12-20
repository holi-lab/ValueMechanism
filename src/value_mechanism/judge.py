"""Cached five-label value-expression judging."""

from __future__ import annotations

import hashlib
import json
import logging
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .constants import DEFAULT_JUDGE_MODEL, JUDGE_LABELS
from .prompts import judge_prompt
from .records import ValueRecord
from .storage import ResumableJsonl

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class CostEstimate:
    records: int
    estimated_input_tokens: int
    estimated_output_tokens: int
    estimated_usd: float | None


def estimate_cost(
    records: Iterable[ValueRecord],
    *,
    input_usd_per_million: float | None = None,
    output_usd_per_million: float | None = None,
) -> CostEstimate:
    rows = list(records)
    input_tokens = sum(
        max(
            1,
            len(
                judge_prompt(
                    value=row.value,
                    situation=row.situation,
                    question=row.question,
                    response=row.response,
                )
            )
            // 4,
        )
        for row in rows
    )
    output_tokens = len(rows) * 5
    usd = None
    if input_usd_per_million is not None and output_usd_per_million is not None:
        usd = (
            input_tokens * input_usd_per_million + output_tokens * output_usd_per_million
        ) / 1_000_000
    return CostEstimate(len(rows), input_tokens, output_tokens, usd)


def parse_judge_label(text: str) -> str:
    stripped = text.strip().strip("`* .\n\t")
    exact = {label.casefold(): label for label in JUDGE_LABELS}
    if stripped.casefold() in exact:
        return exact[stripped.casefold()]
    matches = [label for label in JUDGE_LABELS if label.casefold() in stripped.casefold()]
    if len(matches) == 1:
        return matches[0]
    raise ValueError(f"Judge did not return exactly one valid label: {text!r}")


class OpenAIJudge:
    """Thin injectable client wrapper; successful responses are cached by content."""

    def __init__(
        self,
        *,
        model: str = DEFAULT_JUDGE_MODEL,
        client: Any | None = None,
        max_retries: int = 5,
    ) -> None:
        if client is None:
            from openai import OpenAI

            client = OpenAI()
        self.client = client
        self.model = model
        self.max_retries = max_retries

    def __call__(self, prompt: str) -> str:
        last_error: Exception | None = None
        for attempt in range(self.max_retries):
            try:
                response = self.client.chat.completions.create(
                    model=self.model,
                    temperature=0,
                    messages=[{"role": "user", "content": prompt}],
                )
                content = response.choices[0].message.content
                if not content:
                    raise ValueError("Judge returned empty content")
                return parse_judge_label(content)
            except Exception as exc:
                last_error = exc
                if attempt + 1 == self.max_retries:
                    break
                time.sleep(min(2**attempt, 30))
        assert last_error is not None
        raise last_error


def _cache_key(record: ValueRecord, model: str) -> str:
    payload = json.dumps(
        {"record_id": record.id, "model": model, "rubric": "schwartz-five-label-v1"},
        sort_keys=True,
    )
    return "judge_" + hashlib.sha256(payload.encode()).hexdigest()[:24]


def with_judgment(record: ValueRecord, *, label: str, model: str) -> ValueRecord:
    payload = record.model_dump(mode="json", exclude={"id"})
    payload.update(judge_label=label, judge_model=model)
    return ValueRecord.model_validate(payload)


def judge_records(
    records: Iterable[ValueRecord],
    *,
    judge: Callable[[str], str],
    model: str,
    output_path: Path,
    limit: int | None = None,
) -> tuple[int, int]:
    cache = ResumableJsonl(output_path)
    judged = skipped = 0
    for index, record in enumerate(records):
        if limit is not None and index >= limit:
            break
        key = _cache_key(record, model)
        if cache.contains(key):
            skipped += 1
            continue
        if record.judge_label is not None:
            cache.append(
                {"id": key, "record_id": record.id, "record": record.model_dump(mode="json")}
            )
            skipped += 1
            continue
        prompt = judge_prompt(
            value=record.value,
            situation=record.situation,
            question=record.question,
            response=record.response,
        )
        label = parse_judge_label(judge(prompt))
        result = with_judgment(record, label=label, model=model)
        cache.append({"id": key, "record_id": result.id, "record": result.model_dump(mode="json")})
        judged += 1
        LOGGER.info("judged record %s as %s", result.id, label)
    return judged, skipped
