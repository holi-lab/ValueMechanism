from __future__ import annotations

import json
import runpy
import subprocess
import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def release(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    return {
        name: runpy.run_path(str(ROOT / "scripts" / f"{name}.py"))
        for name in ("release_policy", "prepare_public_release", "validate_release")
    }


def git(root, *args):
    return subprocess.run(
        ["git", "-c", "user.name=Fixture", "-c", "user.email=fixture@example.invalid", *args],
        cwd=root,
        check=True,
        capture_output=True,
    )


def checkout(tmp_path, release):
    destination = tmp_path / "release"
    destination.mkdir()
    git(destination, "init", "-q")
    release["prepare_public_release"]["prepare_release"](ROOT, destination)
    return destination


def test_export_is_complete_minimal_and_excludes_local_assets(tmp_path, release):
    destination = checkout(tmp_path, release)
    files = release["release_policy"]["public_files"](ROOT)
    assert set(files) == set(release["release_policy"]["public_files"](destination))
    assert len([p for p in files if p.parts[0] == "scripts"]) == 21
    sums = Path("data/pvq/SHA256SUMS")
    pvq = {sums.parent / line.split("  ", 1)[1] for line in (ROOT / sums).read_text().splitlines()}
    assert {p for p in files if p.parts[0] == "data"} == {
        Path("data/fixtures/source_queries.jsonl"),
        Path("data/pvq/README.md"),
        Path("data/pvq/results.md"),
        sums,
        *pvq,
        Path("data/analysis/README.md"),
        Path("data/analysis/SHA256SUMS"),
        Path("data/analysis/llama3.1-8b.safetensors"),
        Path("data/analysis/qwen2.5-1.5b.safetensors"),
        Path("data/analysis/qwen2.5-7b-advbench.json"),
        Path("data/analysis/qwen2.5-7b-circle.png"),
        Path("data/analysis/qwen2.5-7b.safetensors"),
    }
    assert {p.name for p in pvq if p.suffix == ".safetensors"} == {
        "qwen2.5-7b.safetensors",
        "qwen2.5-1.5b.safetensors",
        "llama3.1-8b.safetensors",
    }
    assert (destination / "README.md").read_bytes() == (ROOT / "README.md").read_bytes()
    assert not (destination / "data/paper").exists()
    assert not (destination / "configs/existing").exists()
    assert not release["validate_release"]["tree_errors"](destination)


def test_pipeline_export_scope(tmp_path, release):
    destination = checkout(tmp_path, release)
    assert {int(p.name[:2]) for p in (destination / "scripts").glob("[0-9][0-9]_*.py")} == set(
        range(1, 16)
    )
    assert (destination / "tests/paper/test_pipeline_io.py").is_file()
    assert (destination / "LICENSES/MIT-ValuePortrait.txt").is_file()
    assert not (destination / "prompts/jailbreak").exists()
    assert all(p.suffix == ".md" for p in (destination / "docs/data").iterdir())
    excluded = [
        "data/queries/external.jsonl",
        "data/pvq/PVQ-RR_multilang.json",
        "scripts/14_jailbreak.py",
        "prompts/jailbreak/fixture.txt",
        "outputs/activations.pt",
        "src/value_mechanism/__pycache__/fixture.pyc",
    ]
    for relative in excluded:
        path = destination / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"fixture")
    selected = git(destination, "ls-files", "--others", "--exclude-standard", "-z").stdout
    names = set(selected.decode().split("\0"))
    assert all(path not in names for path in excluded)
    assert not release["validate_release"]["tree_errors"](destination)


def test_test_selection_and_package_selection_cannot_drift(release):
    config = tomllib.loads((ROOT / "pyproject.toml").read_text())
    tests = {
        p.as_posix()
        for p in release["release_policy"]["public_files"](ROOT)
        if p.parts[0] == "tests" and p.name.startswith("test_")
    }
    assert tests == set(config["tool"]["pytest"]["ini_options"]["testpaths"])


def test_export_preflights_destination_without_overwriting(tmp_path, release):
    destination = tmp_path / "occupied"
    destination.mkdir()
    git(destination, "init", "-q")
    existing = destination / "LICENSE"
    existing.write_text("User-owned license")
    with pytest.raises(ValueError, match="empty"):
        release["prepare_public_release"]["prepare_release"](ROOT, destination)
    assert existing.read_text() == "User-owned license"
    assert not (destination / "README.md").exists()


def test_source_symlink_is_not_exported(tmp_path, release):
    source = checkout(tmp_path, release)
    target = source / "LICENSE"
    target.unlink()
    target.symlink_to(ROOT / "LICENSE")
    with pytest.raises(ValueError, match="regular file"):
        release["release_policy"]["public_files"](source)


def test_restricted_rows_are_rejected_even_under_approved_fixture_name(release):
    rows = [
        json.loads(line)
        for line in (ROOT / "data/fixtures/source_queries.jsonl").read_text().splitlines()
    ]
    rows[0].update(source="author-local", license="unrecorded-source-terms-local-only")
    payload = "\n".join(json.dumps(row) for row in rows).encode()
    errors = release["validate_release"]["fixture_errors"](payload)
    assert errors and "source terms" in errors[0]


def test_large_files_and_new_token_formats_are_scanned(tmp_path, release):
    path = tmp_path / "large.txt"
    prefix = b"x" * (2_000_000 + 10)
    path.write_bytes(prefix + b"github_pat_" + b"A" * 50)
    assert "GitHub fine-grained token" in release["validate_release"]["secret_labels"](path)


def test_history_check_catches_removed_restricted_file(tmp_path, release):
    destination = checkout(tmp_path, release)
    private = destination / "private-input.jsonl"
    private.write_text('{"source":"author-local","question":"synthetic test only"}\n')
    git(destination, "add", "-f", private.name)
    git(destination, "commit", "-qm", "Synthetic excluded input")
    git(destination, "rm", "--cached", private.name)
    git(destination, "add", ".")
    git(destination, "commit", "-qm", "Clean current release tree")
    assert not release["validate_release"]["tree_errors"](destination)
    assert any(
        "private-input.jsonl" in error
        for error in release["validate_release"]["history_errors"](destination)
    )


@pytest.mark.parametrize(
    "relative",
    [
        "data/pvq/vectors/llama3.1-8b.safetensors",
        "data/pvq/per_value_results.csv",
        "data/pvq/SHA256SUMS",
        "data/analysis/SHA256SUMS",
        "data/analysis/qwen2.5-7b.safetensors",
        "data/analysis/qwen2.5-7b-advbench.json",
    ],
)
def test_reviewed_assets_are_pinned(tmp_path, release, relative):
    destination = checkout(tmp_path, release)
    with (destination / relative).open("ab") as output:
        output.write(b"changed")
    errors = release["validate_release"]["tree_errors"](destination)
    assert any("SHA256" in error for error in errors)


def test_exported_cpu_quickstart(tmp_path, release, capsys):
    destination = checkout(tmp_path, release)
    demo = destination / "examples/quickstart.py"
    runpy.run_path(str(demo), run_name="__main__")
    assert capsys.readouterr().out.splitlines() == [
        "PVQ closed intrinsic: +1.74",
        "PVQ closed prompted: +2.21",
        "PVQ open intrinsic: +0.98",
        "PVQ open prompted: +1.04",
        "10 shared axes at layer 14, PC1 + PC2: 72.49%",
        "AdvBench ASR@1: 7.52%",
        "AdvBench ASR@9: 46.35%",
    ]
    assert (destination / "examples/quickstart.ipynb").is_file()
    assert (destination / "RELEASE.md").is_file()
