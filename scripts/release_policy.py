"""Resolve the explicit source-distribution allow-list; shared by release tools."""

from __future__ import annotations

import tomllib
from pathlib import Path, PurePosixPath


def public_files(root: Path) -> list[Path]:
    config = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
    patterns = config["tool"]["hatch"]["build"]["targets"]["sdist"]["include"]
    files: set[Path] = set()
    for pattern in patterns:
        relative = PurePosixPath(pattern.removeprefix("/"))
        if ".." in relative.parts or "**" in pattern:
            raise ValueError(f"unsafe or recursive release pattern: {pattern}")
        matches = list(root.glob(str(relative)))
        if not matches:
            raise ValueError(f"missing release file: {relative}")
        for path in matches:
            if path.is_symlink() or not path.is_file():
                raise ValueError(f"release target must be a regular file: {path.relative_to(root)}")
            if any((root / parent).is_symlink() for parent in path.relative_to(root).parents):
                raise ValueError(f"symlinked release directory: {relative}")
            files.add(path.relative_to(root))
    return sorted(files)
