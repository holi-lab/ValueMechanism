"""Validated, atomic artifact storage for resumable stages."""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Iterable, Iterator, Mapping
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
from safetensors.numpy import load_file as load_safetensors
from safetensors.numpy import save_file as save_safetensors

from .records import ValueRecord


def sha256_file(path: Path, *, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _atomic_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + f".tmp-{os.getpid()}")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


def write_json(path: Path, payload: Mapping[str, Any]) -> None:
    _atomic_text(path, json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n")


def read_records(path: Path) -> Iterator[ValueRecord]:
    if path.suffix == ".parquet":
        for batch in pq.ParquetFile(path).iter_batches(batch_size=2048):
            for row in batch.to_pylist():
                metadata = row.get("metadata")
                if isinstance(metadata, str):
                    row["metadata"] = json.loads(metadata)
                yield ValueRecord.model_validate(row)
        return
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                payload = json.loads(line)
                # Generation/judge caches wrap the immutable record with their
                # stage cache key; canonical JSONL stores the record directly.
                if isinstance(payload, dict) and "record" in payload:
                    payload = payload["record"]
                yield ValueRecord.model_validate(payload)
            except Exception as exc:
                raise ValueError(f"Invalid record at {path}:{line_number}: {exc}") from exc


def write_records_jsonl(path: Path, records: Iterable[ValueRecord]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + f".tmp-{os.getpid()}")
    count = 0
    try:
        with temporary.open("w", encoding="utf-8") as handle:
            for record in records:
                handle.write(record.model_dump_json() + "\n")
                count += 1
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
    return count


def write_records_parquet(
    path: Path, records: Iterable[ValueRecord], *, batch_size: int = 2048
) -> int:
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    # Explicit schema handles all-null optional fields in early row groups.
    schema = pa.schema(
        [
            (name, pa.int64() if name in {"seed", "prompt_template_id"} else pa.string())
            for name in ValueRecord.model_fields
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + f".tmp-{os.getpid()}")
    count = 0
    rows = []
    try:
        with pq.ParquetWriter(temporary, schema, compression="zstd") as writer:
            for record in records:
                row = record.model_dump(mode="json")
                row["metadata"] = json.dumps(row["metadata"], ensure_ascii=False, sort_keys=True)
                rows.append(row)
                count += 1
                if len(rows) >= batch_size:
                    writer.write_table(pa.Table.from_pylist(rows, schema=schema))
                    rows.clear()
            if rows:
                writer.write_table(pa.Table.from_pylist(rows, schema=schema))
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
    return count


class ResumableJsonl:
    """Append-only JSONL cache keyed by an immutable item ID."""

    def __init__(self, path: Path, id_field: str = "id") -> None:
        self.path = path
        self.id_field = id_field
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._seen: set[str] = set()
        if path.exists():
            with path.open(encoding="utf-8") as handle:
                for line in handle:
                    if line.strip():
                        item = json.loads(line)
                        self._seen.add(str(item[id_field]))

    def contains(self, item_id: str) -> bool:
        return item_id in self._seen

    def append(self, item: Mapping[str, Any]) -> bool:
        item_id = str(item[self.id_field])
        if item_id in self._seen:
            return False
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(dict(item), ensure_ascii=False, sort_keys=True) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        self._seen.add(item_id)
        return True


def save_vector_bundle(
    path: Path,
    tensors: Mapping[str, Any],
    metadata: Mapping[str, str],
) -> None:
    """Write a safetensors bundle atomically with mandatory provenance metadata."""

    required = {"model", "model_revision", "layer_convention", "config_hash", "source_manifest"}
    missing = required - metadata.keys()
    if missing:
        raise ValueError(f"Missing vector metadata: {sorted(missing)}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + f".tmp-{os.getpid()}")
    save_safetensors(dict(tensors), str(temporary), metadata=dict(metadata))
    temporary.replace(path)


def load_vector_bundle(path: Path) -> dict[str, Any]:
    return dict(load_safetensors(str(path)))
