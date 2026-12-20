from __future__ import annotations

import numpy as np
import pytest

from value_mechanism.records import ValueRecord
from value_mechanism.storage import (
    load_vector_bundle,
    read_records,
    save_vector_bundle,
    write_records_jsonl,
    write_records_parquet,
)


def record() -> ValueRecord:
    return ValueRecord(
        source_id="fixture",
        source="fixture",
        provenance="test",
        license="CC0",
        value="Hedonism",
        condition="intrinsic",
        question="Choose an activity.",
    )


@pytest.mark.parametrize("suffix", [".jsonl", ".parquet"])
def test_record_roundtrip(tmp_path, suffix: str) -> None:
    path = tmp_path / f"records{suffix}"
    writer = write_records_jsonl if suffix == ".jsonl" else write_records_parquet
    assert writer(path, [record()]) == 1
    assert list(read_records(path)) == [record()]


def test_safetensors_metadata_contract(tmp_path) -> None:
    path = tmp_path / "vectors.safetensors"
    with pytest.raises(ValueError, match="metadata"):
        save_vector_bundle(path, {"x": np.ones(2, dtype=np.float32)}, {})
    metadata = {
        "model": "tiny",
        "model_revision": "abc",
        "layer_convention": "zero-based",
        "config_hash": "123",
        "source_manifest": "fixture",
    }
    save_vector_bundle(path, {"x": np.ones(2, dtype=np.float32)}, metadata)
    np.testing.assert_array_equal(load_vector_bundle(path)["x"], np.ones(2))


def test_read_records_accepts_resumable_cache_wrapper(tmp_path) -> None:
    path = tmp_path / "cache.jsonl"
    path.write_text(
        __import__("json").dumps({"id": "cache-key", "record": record().model_dump(mode="json")})
        + "\n",
        encoding="utf-8",
    )
    assert list(read_records(path)) == [record()]
