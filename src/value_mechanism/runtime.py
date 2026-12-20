"""Deterministic runs, JSON logging, and content-addressed stage manifests."""

from __future__ import annotations

import json
import logging
import os
import platform
import random
import subprocess
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import torch

from .config import RunConfig
from .storage import sha256_file


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "timestamp": datetime.now(UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        return json.dumps(payload, ensure_ascii=False, sort_keys=True)


def configure_logging(level: int = logging.INFO) -> None:
    handler = logging.StreamHandler()
    handler.setFormatter(JsonFormatter())
    logging.basicConfig(level=level, handlers=[handler], force=True)


def set_deterministic_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def git_commit(cwd: Path) -> str | None:
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=cwd,
        check=False,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip() if result.returncode == 0 else None


@dataclass(frozen=True)
class RunManifest:
    config_hash: str
    stage: str
    created_at: str
    git_commit: str | None
    lock_hash: str | None
    seed: int
    python: str
    torch: str
    cuda: str | None
    hardware: str
    model_revisions: dict[str, str]
    dataset_revisions: dict[str, str]
    api_model_ids: tuple[str, ...]
    inputs: dict[str, str]


def build_manifest(
    *,
    config: RunConfig,
    stage: str,
    repository: Path,
    inputs: dict[str, Path] | None = None,
) -> RunManifest:
    lock = repository / "uv.lock"
    return RunManifest(
        config_hash=config.content_hash,
        stage=stage,
        created_at=datetime.now(UTC).isoformat(),
        git_commit=git_commit(repository),
        lock_hash=sha256_file(lock) if lock.exists() else None,
        seed=config.seed,
        python=platform.python_version(),
        torch=torch.__version__,
        cuda=torch.version.cuda,
        hardware=(
            torch.cuda.get_device_name(0) if torch.cuda.is_available() else platform.processor()
        ),
        model_revisions=dict(config.model_revisions),
        dataset_revisions=dict(config.dataset_revisions),
        api_model_ids=(config.judge_model,),
        inputs={name: sha256_file(path) for name, path in (inputs or {}).items()},
    )
