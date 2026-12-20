"""Small I/O helpers: fingerprints and strict JSON / JSONL writers (NaN/inf -> null)."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, TextIO
from uuid import uuid4


def fingerprint(obj: Any) -> str:
    """Short sha256 of a JSON-serializable object (prompts, ids, settings, model, vectors...)."""
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()[:16]


def sha256(data: bytes | str | Path) -> str:
    """Hex sha256 of bytes, or of a file's contents (streamed) when given a path."""
    if isinstance(data, bytes):
        return hashlib.sha256(data).hexdigest()
    h = hashlib.sha256()
    with open(data, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def parse_jsonl(data: bytes) -> list[dict[str, Any]]:
    """Rows of a JSONL buffer (use with `sha256(buffer)` to hash exactly what was parsed)."""
    return [json.loads(line) for line in data.decode("utf-8").split("\n") if line.strip()]


def json_safe(obj: Any) -> Any:
    """Replace non-finite floats (unavailable statistics) with None, recursively."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [json_safe(v) for v in obj]
    if hasattr(obj, "item") and getattr(obj, "ndim", None) == 0:  # numpy / torch scalars
        return json_safe(obj.item())
    return obj


def dumps(obj: Any, **kw: Any) -> str:
    """json.dumps that writes null for NaN/inf and refuses any other non-standard value."""
    return json.dumps(json_safe(obj), ensure_ascii=False, allow_nan=False, default=str, **kw)


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


@contextmanager
def _atomic_writer(path: Path) -> Iterator[TextIO]:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    with tmp.open("x", encoding="utf-8") as stream:
        try:
            yield stream
            stream.close()
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)


def write_jsonl(path: str | Path, rows: Iterable[dict[str, Any]]) -> None:
    """Atomic JSONL write."""
    with _atomic_writer(Path(path)) as stream:
        for row in rows:
            stream.write(dumps(row) + "\n")


def write_json(path: str | Path, obj: Any) -> None:
    """Atomic strict-JSON write."""
    with _atomic_writer(Path(path)) as stream:
        stream.write(dumps(obj, indent=2))
