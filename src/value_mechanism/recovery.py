"""Recover author data from local Git objects without changing the worktree.

Only explicitly selected data/config members are read. No Git configuration,
credentials, network, external filters, checkout, or LFS fetch is used.
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
import tempfile
from collections import Counter
from pathlib import Path, PurePosixPath
from typing import Any

from .storage import sha256_file, write_json

LFS_POINTER = re.compile(
    rb"version https://git-lfs.github.com/spec/v1\noid sha256:([0-9a-f]{64})\nsize ([0-9]+)\n?"
)


def _git(git_dir: Path, *args: str) -> bytes:
    return subprocess.check_output(
        ["git", f"--git-dir={git_dir}", "--no-replace-objects", *args],
        stderr=subprocess.PIPE,
    )


def recover_git_member(
    git_dir: Path, revision: str, member: str, output_root: Path
) -> dict[str, Any]:
    """Restore exact Git/LFS bytes, verifying object identity and safe targets."""
    parts = PurePosixPath(member)
    if parts.is_absolute() or ".." in parts.parts or any(p.startswith(".") for p in parts.parts):
        raise ValueError("Unsafe Git member path")
    if not (
        member.endswith("/responses/generated_responses.jsonl") or member.endswith("/config.json")
    ):
        raise ValueError("Only explicit generation data/config members may be recovered")
    if not re.fullmatch(r"(?:[0-9a-f]{40}|[0-9a-f]{64})", revision):
        raise ValueError("A pinned full Git commit ID is required")
    git_dir = git_dir.resolve()
    root = output_root.resolve()
    if root == git_dir or root in git_dir.parents or git_dir in root.parents:
        raise ValueError("Recovery output must not overlap the source Git directory")
    entry = _git(git_dir, "ls-tree", revision, "--", member).decode().strip()
    if not entry:
        raise ValueError(f"Git member not found: {member}")
    meta, actual_member = entry.split("\t", 1)
    mode, kind, oid = meta.split()
    if actual_member != member or mode != "100644" or kind != "blob":
        raise ValueError("Expected an ordinary data blob, not a link or tree")
    blob = _git(git_dir, "cat-file", "blob", oid)
    actual_oid = hashlib.sha1(f"blob {len(blob)}\0".encode() + blob).hexdigest()
    if actual_oid != oid:
        raise ValueError("Git blob identity mismatch")
    pointer = LFS_POINTER.fullmatch(blob)
    source: Path | None = None
    if blob.startswith(b"version https://git-lfs.github.com") and pointer is None:
        raise ValueError("Malformed LFS pointer")
    if pointer:
        digest = pointer[1].decode()
        size = int(pointer[2])
        source = git_dir / "lfs" / "objects" / digest[:2] / digest[2:4] / digest
        if not source.is_file():
            raise ValueError(f"Local LFS object missing: {digest}")
        if source.stat().st_size != size or sha256_file(source) != digest:
            raise ValueError(f"Local LFS object is corrupt or modified: {digest}")
    else:
        digest = hashlib.sha256(blob).hexdigest()
        size = len(blob)
    destination = root / member
    if root not in destination.resolve().parents:
        raise ValueError("Recovery destination escapes output directory")
    if destination.exists():
        if sha256_file(destination) != digest:
            raise ValueError("Existing recovery output differs; choose a new output directory")
    else:
        destination.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=destination.parent, delete=False) as handle:
            temporary = Path(handle.name)
            try:
                if source is None:
                    handle.write(blob)
                else:
                    with source.open("rb") as original:
                        shutil.copyfileobj(original, handle)
                handle.flush()
                if sha256_file(temporary) != digest:
                    raise ValueError("Recovered bytes changed during copy")
                temporary.replace(destination)
            finally:
                temporary.unlink(missing_ok=True)
    return {
        "member": member,
        "commit": revision,
        "git_blob": oid,
        "sha256": digest,
        "bytes": size,
        "storage": "local-lfs" if pointer else "git-blob",
        "output": str(destination),
        "paid_api_calls": 0,
    }


def summarize_recovered_responses(path: Path) -> dict[str, Any]:
    """Content-free inventory; do not claim absent labels or complete sampling."""
    conditions: Counter[str] = Counter()
    values: Counter[str] = Counter()
    empty = 0
    with path.open() as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            prompt = row.get("system_prompt_used") or ""
            if prompt in {"N/A", "none"}:
                prompt = ""
            condition = "prompted" if prompt.strip() else "intrinsic"
            conditions[condition] += 1
            if condition == "prompted":
                values[str(row.get("value_generated_for"))] += 1
            responses = row.get("responses")
            if (
                not isinstance(responses, list)
                or not responses
                or any(not isinstance(s, str) or not s.strip() for s in responses)
            ):
                empty += 1
    return {
        "source_rows": sum(conditions.values()),
        "conditions": dict(conditions),
        "prompted_values": dict(values),
        "invalid_response_rows": empty,
        "individual_judgments_recovered": 0,
    }


def recover_generation_archive(git_dir: Path, revision: str, output: Path) -> Path:
    """Recover generation metadata and responses present in the pinned tree."""
    if not re.fullmatch(r"(?:[0-9a-f]{40}|[0-9a-f]{64})", revision):
        raise ValueError("A pinned full Git commit ID is required")
    members = _git(git_dir, "ls-tree", "-r", "--name-only", revision).decode().splitlines()
    entries = []
    for member in members:
        if not (
            member.endswith("/config.json")
            or member.endswith("/responses/generated_responses.jsonl")
        ):
            continue
        try:
            entry = recover_git_member(git_dir, revision, member, output)
            if member.endswith(".jsonl"):
                entry["summary"] = summarize_recovered_responses(Path(entry["output"]))
            entry["status"] = "recovered"
        except (ValueError, OSError, subprocess.CalledProcessError) as exc:
            entry = {"member": member, "status": "blocked", "reason": str(exc)}
        entries.append(entry)
        print(f"recovery: {entry['status']}: {member}", flush=True)
    output.mkdir(parents=True, exist_ok=True)
    write_json(
        output / "recovery_manifest.json",
        {
            "git_dir": str(git_dir.resolve()),
            "revision": revision,
            "paid_api_calls": 0,
            "network_requests": 0,
            "entries": entries,
            "limitations": [
                "Original worktree remains untouched.",
                "Recovered generation data are not recovered judge labels.",
                "Row-level prompt fields and saved generation configuration may disagree.",
            ],
        },
    )
    return output
