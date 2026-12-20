#!/usr/bin/env python3
"""Copy an explicit, small release selection into an existing clean checkout."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from release_policy import public_files


def prepare_release(source: Path, destination: Path) -> int:
    """Copy only release files, checking every target before the first write."""
    source, destination = source.resolve(), destination.resolve()
    if not (destination / ".git").exists() or destination == source:
        raise ValueError("destination must be a separate existing Git checkout")
    if any(path.name != ".git" for path in destination.iterdir()):
        raise ValueError("destination checkout must be empty except for .git")
    files = public_files(source)
    for relative in files:
        target = destination / relative
        if target.exists() or target.is_symlink():
            raise ValueError(f"refusing existing release target: {relative}")
    for relative in files:
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source / relative, target)
    return len(files)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--destination", type=Path, required=True)
    args = parser.parse_args()
    try:
        count = prepare_release(Path(__file__).resolve().parents[1], args.destination)
    except ValueError as exc:
        parser.error(str(exc))
    print(f"Copied {count} release files; no Git history or local-only assets copied.")


if __name__ == "__main__":
    main()
