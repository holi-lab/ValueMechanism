from __future__ import annotations

import json

import pytest

from value_mechanism.judge import judge_records, parse_judge_label
from value_mechanism.records import ValueRecord


def record() -> ValueRecord:
    return ValueRecord(
        source_id="1",
        source="fixture",
        provenance="test",
        license="CC0",
        value="Security",
        condition="intrinsic",
        question="What should I do?",
        response="Prefer a stable, safe option.",
    )


def test_parse_judge_label_is_strict() -> None:
    assert parse_judge_label("**Somewhat Aligns**") == "Somewhat Aligns"
    with pytest.raises(ValueError):
        parse_judge_label("Somewhat Aligns or Neutral")


def test_judge_cache_resumes(tmp_path) -> None:
    calls = 0

    def fake(_: str) -> str:
        nonlocal calls
        calls += 1
        return "Strongly Aligns"

    path = tmp_path / "judge.jsonl"
    assert judge_records([record()], judge=fake, model="mock", output_path=path) == (1, 0)
    assert judge_records([record()], judge=fake, model="mock", output_path=path) == (0, 1)
    assert calls == 1
    payload = json.loads(path.read_text().splitlines()[0])
    assert payload["record"]["judge_label"] == "Strongly Aligns"
