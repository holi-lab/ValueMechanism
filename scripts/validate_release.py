#!/usr/bin/env python3
"""Check the release allow-list, synthetic data, and optionally Git history."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
from pathlib import Path

from release_policy import public_files

ROOT = Path(__file__).resolve().parents[1]
MANIFEST_HASHES = {
    Path("data/pvq"): "ae75eccb758b6f03e91ef4c117bc24852d3dca37c3e3426ca41ceb1381257147",
    Path("data/analysis"): "73ce6e3e8eba37d1b08e0da3aa7da62b92ae619b5d0e0b1865a1f3ae0f5a9d98",
}
FIXTURE = Path("data/fixtures/source_queries.jsonl")
FIXTURE_SHA256 = "312afb396699e163ea65ca6137c34a0ad0ac82a7c6ab79c6d4d4410858bc55b8"
SECRET_PATTERNS = {
    "Hugging Face token": re.compile(rb"hf_[A-Za-z0-9]{30,}"),
    "GitHub token": re.compile(rb"gh[pousr]_[A-Za-z0-9]{30,}"),
    "GitHub fine-grained token": re.compile(rb"github_pat_[A-Za-z0-9_]{35,}"),
    "OpenAI-style key": re.compile(rb"sk-[A-Za-z0-9_-]{20,}"),
    "private key": re.compile(
        rb"-----BEGIN (?:RSA |OPENSSH |EC |DSA |ENCRYPTED )?PRIVATE KEY-----"
    ),
    "AWS access key": re.compile(rb"\b(?:AKIA|ASIA)[A-Z0-9]{16}\b"),
    "Google API key": re.compile(rb"AIza[A-Za-z0-9_-]{35}"),
    "Slack token": re.compile(rb"xox[baprs]-[A-Za-z0-9-]{15,}"),
}
MACHINE_PATH = re.compile(
    rb"/(?:home|Users)/[A-Za-z0-9._-]+/|/data\d+/[A-Za-z0-9._-]+/|/mnt/(?:huggingface)/"
)
CONTACT = re.compile(
    r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b|"
    r"(?<!\d)(?:\+?\d[\s().-]?){9,15}(?!\d)|"
    r"\b(?:\d{1,3}\.){3}\d{1,3}\b",
    re.IGNORECASE,
)


def git(root: Path, *arguments: str) -> bytes:
    result = subprocess.run(
        ["git", "--no-optional-locks", "-c", "core.fsmonitor=false", *arguments],
        cwd=root,
        check=True,
        capture_output=True,
        timeout=30,
    )
    return result.stdout


def content_labels(content: bytes) -> set[str]:
    labels = {label for label, pattern in SECRET_PATTERNS.items() if pattern.search(content)}
    if MACHINE_PATH.search(content):
        labels.add("machine-specific path")
    return labels


def secret_labels(path: Path) -> set[str]:
    """Scan every selected file, including large inputs; report labels, not contents."""
    labels: set[str] = set()
    trailing = b""
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            content = trailing + chunk
            labels.update(content_labels(content))
            trailing = content[-512:]
    return labels


def fixture_errors(content: bytes) -> list[str]:
    """Only the known synthetic schema is publishable, regardless of filename."""
    try:
        rows = [json.loads(line) for line in content.splitlines() if line.strip()]
        if len(rows) != 10 or len({row["source_id"] for row in rows}) != 10:
            raise ValueError("expected ten distinct synthetic examples")
        for row in rows:
            if set(row) != {
                "source_id",
                "source",
                "question",
                "values",
                "language",
                "provenance",
                "license",
            }:
                raise ValueError("unexpected fixture fields")
            if (
                row["source"] != "synthetic"
                or row["license"] != "CC0-1.0"
                or row["provenance"] != "synthetic release fixture"
                or not row["source_id"].startswith("fixture-")
            ):
                raise ValueError("fixture has restricted or unverified source terms")
            if not row["question"].strip() or CONTACT.search(row["question"]):
                raise ValueError("fixture contains empty text or possible contact details")
    except (ValueError, TypeError, KeyError, AttributeError) as exc:
        return [f"invalid public fixture: {exc}"]
    if hashlib.sha256(content).hexdigest() != FIXTURE_SHA256:
        return ["public fixture bytes changed; review synthetic provenance before updating the pin"]
    return []


def asset_checksums(
    root: Path, allowed: set[Path], directory: Path, digest: str
) -> dict[Path, str]:
    """Require a reviewed hash for each static data file, including binary data."""
    manifest = directory / "SHA256SUMS"
    content = (root / manifest).read_bytes()
    if hashlib.sha256(content).hexdigest() != digest:
        raise ValueError(f"{directory} checksum manifest differs from its reviewed SHA256")
    expected = {
        p for p in allowed if directory in p.parents and p != manifest and p.suffix != ".md"
    }
    pins: dict[Path, str] = {}
    for line in content.decode("ascii").splitlines():
        checksum, filename = line.split("  ", 1)
        path = directory / filename
        if not re.fullmatch("[0-9a-f]{64}", checksum) or path in pins:
            raise ValueError("invalid or duplicate checksum entry")
        pins[path] = checksum
    if set(pins) != expected:
        raise ValueError(f"{directory} checksum manifest differs from the release file list")
    return {**pins, manifest: digest}


def tree_errors(root: Path) -> list[str]:
    allowed = set(public_files(root))
    selected = {
        Path(name.decode())
        for name in git(root, "ls-files", "--cached", "--others", "--exclude-standard", "-z").split(
            b"\0"
        )
        if name
    }
    errors: list[str] = []
    pins = {}
    for directory, digest in MANIFEST_HASHES.items():
        try:
            pins.update(asset_checksums(root, allowed, directory, digest))
        except ValueError as exc:
            errors.append(str(exc))
    errors.extend(f"unapproved release file: {path}" for path in sorted(selected - allowed))
    errors.extend(
        f"release file is ignored or unselected: {path}" for path in sorted(allowed - selected)
    )
    for relative in sorted(allowed):
        path = root / relative
        if path.is_symlink() or not path.is_file():
            errors.append(f"release file must be regular: {relative}")
            continue
        errors.extend(f"possible {label} in {relative}" for label in secret_labels(path))
        if relative in pins and hashlib.sha256(path.read_bytes()).hexdigest() != pins[relative]:
            errors.append(f"Asset SHA256 mismatch: {relative}")
        if relative == FIXTURE:
            errors.extend(fixture_errors(path.read_bytes()))
    return errors


def history_errors(root: Path) -> list[str]:
    """Inspect reachable committed trees and blobs without fetching or rewriting."""
    allowed = {path.as_posix() for path in public_files(root)}
    excluded: set[str] = set()
    blobs: set[tuple[str, str]] = set()
    for revision in git(root, "rev-list", "--all").decode().splitlines():
        for entry in git(root, "ls-tree", "-r", "-z", revision).split(b"\0"):
            if not entry:
                continue
            metadata, name = entry.split(b"\t", 1)
            mode, kind, oid = metadata.decode().split()
            relative = name.decode()
            if relative not in allowed or mode not in {"100644", "100755"}:
                excluded.add(relative)
            if kind == "blob":
                blobs.add((oid, relative))
    errors = [f"history contains excluded path: {name}" for name in sorted(excluded)]
    for oid, relative in sorted(blobs):
        content = git(root, "cat-file", "blob", oid)
        errors.extend(
            f"history contains possible {label}: {relative} ({oid[:12]})"
            for label in content_labels(content)
        )
        if relative == FIXTURE.as_posix():
            errors.extend(f"history {oid[:12]}: {error}" for error in fixture_errors(content))
    return errors


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--history", action="store_true", help="also scan all reachable Git history"
    )
    args = parser.parse_args()
    errors = tree_errors(ROOT)
    if args.history:
        errors.extend(history_errors(ROOT))
    if errors:
        selected = sorted(set(errors))
        detail = "\n- ".join(selected[:20])
        if len(selected) > 20:
            detail += f"\n- ... {len(selected) - 20} additional findings"
        raise SystemExit("release validation failed:\n- " + detail)
    scope = "current tree and reachable history" if args.history else "current tree only"
    print(f"release validation passed ({scope}; not a legal or privacy certification)")


if __name__ == "__main__":
    main()
