from __future__ import annotations

import pytest

from value_mechanism.constants import SCHWARTZ_VALUES
from value_mechanism.prompts import SYSTEM_PROMPT_TEMPLATES, system_prompt
from value_mechanism.records import Condition, ValueRecord, label_polarity


def base_record(**updates: object) -> ValueRecord:
    payload: dict[str, object] = {
        "source_id": "fixture-1",
        "source": "fixture",
        "provenance": "tests",
        "license": "CC0-1.0",
        "value": "Universalism",
        "condition": "intrinsic",
        "question": "How should a shared park be cared for?",
    }
    payload.update(updates)
    return ValueRecord.model_validate(payload)


def test_canonical_values_and_five_templates() -> None:
    assert len(SCHWARTZ_VALUES) == 10
    assert len(SYSTEM_PROMPT_TEMPLATES) == 5
    assert "Stimulation" in system_prompt("Stimulation", 2)


def test_stable_record_id_and_label_mapping() -> None:
    first = base_record()
    second = base_record()
    assert first.id == second.id
    assert first.id.startswith("vm_")
    assert label_polarity("Strongly Aligns") == "expressed"
    assert label_polarity("Neutral") == "unexpressed"


def test_prompted_contract_requires_template() -> None:
    with pytest.raises(ValueError, match="prompt_template_id"):
        base_record(condition=Condition.PROMPTED)
    with pytest.raises(ValueError, match="cannot contain"):
        base_record(system_prompt="value Power")


def test_supplied_id_must_match_content() -> None:
    with pytest.raises(ValueError, match="canonical content hash"):
        base_record(id="vm_wrong")
