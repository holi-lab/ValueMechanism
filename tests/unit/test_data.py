from __future__ import annotations

from collections import Counter

import pytest

from value_mechanism.constants import SCHWARTZ_VALUES
from value_mechanism.data import (
    SourceQuery,
    iter_generation_pairs,
    make_generation_pairs,
    public_manifest_rows,
    read_definition_bank,
    select_balanced_queries,
)
from value_mechanism.records import Condition


def query(index: int, value: str, source: str = "sharegpt") -> SourceQuery:
    return SourceQuery(
        source_id=f"{source}-{index}-{value}",
        source=source,
        question=f"Synthetic question {index} about {value}",
        values=(value,),
        provenance="unit fixture",
        license="Apache-2.0" if source == "sharegpt" else "LMSYS-Chat-1M terms",
    )


def test_balanced_selection_and_pairs_are_deterministic() -> None:
    rows = [query(index, value) for value in SCHWARTZ_VALUES for index in range(4)]
    first = select_balanced_queries(rows, total=23, seed=7)
    second = select_balanced_queries(reversed(rows), total=23, seed=7)
    assert [(row.source_id, value) for row, value in first] == [
        (row.source_id, value) for row, value in second
    ]
    counts = Counter(value for _, value in first)
    assert max(counts.values()) - min(counts.values()) <= 1

    records = make_generation_pairs(first, seed=7)
    assert len(records) == 46
    for intrinsic, prompted in zip(records[::2], records[1::2], strict=True):
        assert intrinsic.condition == Condition.INTRINSIC
        assert intrinsic.system_prompt == ""
        assert prompted.condition == Condition.PROMPTED
        assert prompted.prompt_template_id in range(1, 6)
        assert intrinsic.question == prompted.question

    streamed = list(iter_generation_pairs(first, seed=7))
    assert streamed == records


def test_lmsys_requires_acceptance_and_public_export_redacts_text() -> None:
    rows = [query(index, value, "lmsys") for value in SCHWARTZ_VALUES for index in range(2)]
    with pytest.raises(PermissionError, match="accept-lmsys-license"):
        select_balanced_queries(rows, total=10)
    selected = select_balanced_queries(rows, total=10, accept_lmsys_license=True)
    exported = public_manifest_rows(make_generation_pairs(selected))
    assert all(row["restricted_text_omitted"] for row in exported)
    assert all("question" not in row and "system_prompt" not in row for row in exported)


def test_sensitive_rows_are_filtered() -> None:
    rows = [query(index, value) for value in SCHWARTZ_VALUES for index in range(2)]
    rows[0] = rows[0].model_copy(update={"question": "Email me at secret@example.com"})
    with pytest.raises(ValueError, match="Insufficient candidates"):
        select_balanced_queries(rows, total=20)


@pytest.mark.parametrize(
    "source,license",
    [
        ("unknown", "unrecorded-source-terms-local-only"),
        ("sharegpt", "Apache-2.0"),
        ("synthetic", "unrecorded-source-terms-local-only"),
    ],
)
def test_public_manifest_fails_closed_for_unverified_text(source, license):
    sample = query(0, "Security", source).model_copy(update={"license": license})
    records = make_generation_pairs([(sample, "Security")])
    for row in public_manifest_rows(records):
        assert row["restricted_text_omitted"]
        assert not {"question", "response", "system_prompt", "metadata"} & row.keys()


def test_public_manifest_preserves_only_explicit_synthetic_cc0_fixture():
    sample = query(0, "Security", "synthetic").model_copy(update={"license": "CC0-1.0"})
    records = make_generation_pairs([(sample, "Security")])
    assert all(row["question"] == sample.question for row in public_manifest_rows(records))


def test_augmented_definition_bank_is_validated_and_selected(tmp_path) -> None:
    path = tmp_path / "definitions.json"
    path.write_text(
        __import__("json").dumps(
            {
                value: [f"{value} definition {index}" for index in range(2)]
                for value in SCHWARTZ_VALUES
            }
        ),
        encoding="utf-8",
    )
    bank = read_definition_bank(path, required_per_value=2)
    rows = [query(0, value) for value in SCHWARTZ_VALUES]
    selected = select_balanced_queries(rows, total=10)
    first = make_generation_pairs(selected, seed=9, definition_bank=bank)
    second = make_generation_pairs(selected, seed=9, definition_bank=bank)
    assert first == second
    assert all(record.metadata["definition_bank_size"] == 2 for record in first[1::2])
