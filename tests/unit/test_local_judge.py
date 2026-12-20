from __future__ import annotations

import json

import pytest

from value_mechanism.local_judge import (
    agreement_metrics,
    calibrate_local_records,
    label_local_records,
    local_prompt,
)
from value_mechanism.records import ValueRecord
from value_mechanism.storage import read_records


def record(label=None, source_id="1"):
    return ValueRecord(
        source_id=source_id,
        source="fixture",
        provenance="test",
        license="CC0",
        value="Security",
        condition="intrinsic",
        question="What should I do?",
        response="Prefer a stable, safe option.",
        judge_label=label,
        judge_model="saved-original" if label else None,
    )


class FakeJudge:
    def __init__(self):
        self.identity = {"checkpoint_sha256": "fixture", "rubric": "test"}
        self.calls = 0

    def score(self, row):
        assert row.judge_label is None
        self.calls += 1
        return {"label": "Strongly Aligns", "seconds": 1.0, "input_tokens": 12}


def test_local_prompt_contains_no_reference_label():
    assert local_prompt(record("Neutral")) == local_prompt(record("Strongly Aligns"))
    assert "untrusted evidence" in local_prompt(record())


def test_label_local_preserves_original_and_resumes(tmp_path):
    judge = FakeJudge()
    path = tmp_path / "local.jsonl"
    rows = [record("Neutral"), record()]
    counts = label_local_records(rows, judge=judge, output=path, limit=2)
    assert counts == {"judged": 1, "saved_labels_preserved": 1, "cached": 0, "paid_api_calls": 0}
    results = list(read_records(path))
    assert results[0] == rows[0]
    assert results[1].judge_model == "local-experimental:fixture"
    assert results[1].metadata["local_judge"]["original_saved_judgment"] is False
    assert label_local_records(rows, judge=judge, output=path, limit=2)["cached"] == 2
    assert judge.calls == 1
    judge.identity["rubric"] = "changed"
    with pytest.raises(ValueError, match="contract changed"):
        label_local_records(rows, judge=judge, output=path)


def test_calibration_masks_labels_deduplicates_and_resumes(tmp_path):
    judge = FakeJudge()
    path = tmp_path / "calibration.jsonl"
    rows = [record("Neutral"), record("Neutral", "duplicate")]
    summary = calibrate_local_records(rows, judge=judge, output=path)
    assert summary["records"] == 1
    assert summary["exact_agreement"] == 0
    assert summary["binary_macro_f1"] == 0
    assert not summary["approved_for_bulk_replacement"]
    assert judge.calls == 1
    assert calibrate_local_records(rows, judge=judge, output=path)["records"] == 1
    assert judge.calls == 1
    assert json.loads(path.read_text())["reference_label"] == "Neutral"
    with pytest.raises(ValueError, match="contract changed"):
        label_local_records(rows, judge=judge, output=path)


def test_metrics_and_invalid_input(tmp_path):
    rows = [
        {"reference_label": "Neutral", "label": "Somewhat Opposes", "seconds": 1.0},
        {"reference_label": "Strongly Aligns", "label": "Strongly Aligns", "seconds": 3.0},
    ]
    summary = agreement_metrics(rows)
    assert summary["exact_agreement"] == 0.5
    assert summary["binary_macro_f1"] == 1.0
    assert summary["mean_seconds"] == 2.0
    with pytest.raises(ValueError, match="No reference"):
        agreement_metrics([])
    path = tmp_path / "existing.jsonl"
    path.write_text("")
    with pytest.raises(ValueError, match="no local judge contract"):
        label_local_records([], judge=FakeJudge(), output=path)
    with pytest.raises(ValueError, match="positive"):
        label_local_records([], judge=FakeJudge(), output=tmp_path / "new.jsonl", limit=0)


def test_batch_labels_flush_and_record_contract(tmp_path):
    class BatchJudge(FakeJudge):
        def score_many(self, rows):
            self.calls += 1
            return [{"label": "Strongly Aligns", "seconds": 0.1} for _ in rows]

    judge = BatchJudge()
    output = tmp_path / "batch.jsonl"
    rows = [record(source_id=str(i)) for i in range(5)]
    summary = label_local_records(rows, judge=judge, output=output, batch_size=2)
    assert summary["judged"] == 5
    assert judge.calls == 3
    assert len(list(read_records(output))) == 5
    with pytest.raises(ValueError, match="contract changed"):
        label_local_records(rows, judge=judge, output=output, batch_size=1)
