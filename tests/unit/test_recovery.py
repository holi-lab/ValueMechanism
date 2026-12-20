from __future__ import annotations

import hashlib
import json
import subprocess

import pytest

from value_mechanism.recovery import (
    recover_generation_archive,
    recover_git_member,
    summarize_recovered_responses,
)


def git(repo, *args):
    return (
        subprocess.check_output(["git", "-C", str(repo), *args], stderr=subprocess.PIPE)
        .decode()
        .strip()
    )


@pytest.fixture
def archive(tmp_path):
    repo = tmp_path / "original"
    repo.mkdir()
    git(repo, "init")
    member = "model/run/responses/generated_responses.jsonl"
    path = repo / member
    path.parent.mkdir(parents=True)
    content = b'{"responses":["answer"],"system_prompt_used":"N/A"}\n'
    path.write_bytes(content)
    config = path.parent.parent / "config.json"
    config.write_text('{"model_name":"fixture"}\n')
    git(repo, "add", ".")
    git(
        repo,
        "-c",
        "user.name=Fixture",
        "-c",
        "user.email=fixture@example.invalid",
        "commit",
        "-m",
        "fixture",
    )
    return repo, git(repo, "rev-parse", "HEAD"), member, content


def test_git_blob_recovery_preserves_worktree_and_resumes(archive, tmp_path):
    repo, revision, member, content = archive
    source = repo / member
    source.unlink()
    source.symlink_to("missing-blob")
    output = tmp_path / "recovered"
    result = recover_git_member(repo / ".git", revision, member, output)
    assert result["sha256"] == hashlib.sha256(content).hexdigest()
    assert result["storage"] == "git-blob"
    assert (output / member).read_bytes() == content
    assert source.is_symlink() and not source.exists()
    assert recover_git_member(repo / ".git", revision, member, output) == result
    (output / member).write_text("modified")
    with pytest.raises(ValueError, match="differs"):
        recover_git_member(repo / ".git", revision, member, output)


def test_lfs_hash_size_and_missing_checks(archive, tmp_path):
    repo, _, member, content = archive
    digest = hashlib.sha256(content).hexdigest()
    (repo / member).write_text(
        f"version https://git-lfs.github.com/spec/v1\noid sha256:{digest}\nsize {len(content)}\n"
    )
    git(repo, "add", ".")
    git(
        repo,
        "-c",
        "user.name=Fixture",
        "-c",
        "user.email=fixture@example.invalid",
        "commit",
        "-m",
        "lfs",
    )
    revision = git(repo, "rev-parse", "HEAD")
    output = tmp_path / "restored"
    with pytest.raises(ValueError, match="missing"):
        recover_git_member(repo / ".git", revision, member, output)
    obj = repo / ".git/lfs/objects" / digest[:2] / digest[2:4] / digest
    obj.parent.mkdir(parents=True)
    obj.write_bytes(b"x" * len(content))
    with pytest.raises(ValueError, match="corrupt"):
        recover_git_member(repo / ".git", revision, member, output)
    obj.write_bytes(content)
    result = recover_git_member(repo / ".git", revision, member, output)
    assert result["storage"] == "local-lfs"
    assert (output / member).read_bytes() == content


def test_recovery_safe_paths_and_revision(archive, tmp_path):
    repo, revision, member, _ = archive
    for unsafe in ("../config.json", "/tmp/config.json", ".git/config", "model/private.txt"):
        with pytest.raises(ValueError):
            recover_git_member(repo / ".git", revision, unsafe, tmp_path / "out")
    for unpinned in ("HEAD", "--all", "a" * 41):
        with pytest.raises(ValueError, match="pinned"):
            recover_generation_archive(repo / ".git", unpinned, tmp_path / "out")
    with pytest.raises(ValueError, match="overlap"):
        recover_git_member(repo / ".git", revision, member, repo / ".git" / "out")
    outside = tmp_path / "outside"
    outside.mkdir()
    output = tmp_path / "out"
    output.mkdir()
    (output / "model").symlink_to(outside, target_is_directory=True)
    with pytest.raises(ValueError, match="escapes"):
        recover_git_member(repo / ".git", revision, member, output)
    assert not list(outside.iterdir())


def test_archive_summary_does_not_invent_labels(archive, tmp_path):
    repo, revision, member, _ = archive
    output = recover_generation_archive(repo / ".git", revision, tmp_path / "out")
    manifest = json.loads((output / "recovery_manifest.json").read_text())
    assert len(manifest["entries"]) == 2
    assert all(e["status"] == "recovered" for e in manifest["entries"])
    summary = summarize_recovered_responses(output / member)
    assert summary["conditions"] == {"intrinsic": 1}
    assert summary["individual_judgments_recovered"] == 0
    assert manifest["network_requests"] == manifest["paid_api_calls"] == 0
