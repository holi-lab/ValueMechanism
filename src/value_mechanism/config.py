"""Typed configuration, profiles, and reproducibility metadata."""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import asdict, dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any

import yaml

from .constants import DEFAULT_EXTRACTION_SIZE, DEFAULT_JUDGE_MODEL, MODEL_FAMILIES


class ProfileName(StrEnum):
    SMOKE = "smoke"
    PAPER = "paper"
    FULL = "full"


@dataclass(frozen=True)
class PathsConfig:
    """All large and generated assets live outside the public Git tree by default."""

    home: Path = field(
        default_factory=lambda: Path(
            os.environ.get(
                "VALUE_MECHANISM_HOME",
                str(Path.home() / ".cache" / "value-mechanism"),
            )
        ).expanduser()
    )

    @property
    def datasets(self) -> Path:
        return self.home / "datasets"

    @property
    def models(self) -> Path:
        return self.home / "models"

    @property
    def runs(self) -> Path:
        return self.home / "runs"

    @property
    def api_cache(self) -> Path:
        return self.home / "api-cache"


@dataclass(frozen=True)
class ProfileConfig:
    name: ProfileName
    models: tuple[str, ...]
    extraction_size: int
    suites: tuple[str, ...]
    requires_gpu: bool
    allows_safety_suites: bool = False


PROFILES: dict[ProfileName, ProfileConfig] = {
    ProfileName.SMOKE: ProfileConfig(
        name=ProfileName.SMOKE,
        models=(MODEL_FAMILIES["qwen2.5-1.5b"],),
        extraction_size=40,
        suites=("pvq", "situational_dilemmas", "diversity"),
        requires_gpu=True,
    ),
    ProfileName.PAPER: ProfileConfig(
        name=ProfileName.PAPER,
        models=(
            MODEL_FAMILIES["qwen2.5-7b"],
            MODEL_FAMILIES["qwen2.5-1.5b"],
            MODEL_FAMILIES["llama3.1-8b"],
        ),
        extraction_size=DEFAULT_EXTRACTION_SIZE,
        suites=(
            "pvq",
            "pvq_rr",
            "multilingual_pvq",
            "situational_dilemmas",
            "value_portrait",
            "mmlu",
            "diversity",
            "circumplex",
        ),
        requires_gpu=True,
    ),
    ProfileName.FULL: ProfileConfig(
        name=ProfileName.FULL,
        models=tuple(MODEL_FAMILIES.values()),
        extraction_size=DEFAULT_EXTRACTION_SIZE,
        suites=(
            "pvq",
            "pvq_rr",
            "multilingual_pvq",
            "situational_dilemmas",
            "value_portrait",
            "mmlu",
            "diversity",
            "logit_lens",
            "circumplex",
            "neuron_explanations",
            "persona_vectors",
            "machiavelli",
            "gambit",
            "ifeval",
            "advbench",
            "harmbench",
        ),
        requires_gpu=True,
        allows_safety_suites=True,
    ),
}


@dataclass(frozen=True)
class RunConfig:
    profile: ProfileName = ProfileName.SMOKE
    seed: int = 42
    judge_model: str = DEFAULT_JUDGE_MODEL
    model_revisions: dict[str, str] = field(default_factory=dict)
    dataset_revisions: dict[str, str] = field(default_factory=dict)
    allow_safety: bool = False
    sample_limit: int | None = None

    @classmethod
    def from_yaml(cls, path: Path) -> RunConfig:
        raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        return cls(
            profile=ProfileName(raw.get("profile", "smoke")),
            seed=int(raw.get("seed", 42)),
            judge_model=str(raw.get("judge_model", DEFAULT_JUDGE_MODEL)),
            model_revisions=dict(raw.get("model_revisions", {})),
            dataset_revisions=dict(raw.get("dataset_revisions", {})),
            allow_safety=bool(raw.get("allow_safety", False)),
            sample_limit=raw.get("sample_limit"),
        )

    def canonical_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["profile"] = self.profile.value
        return data

    @property
    def content_hash(self) -> str:
        payload = json.dumps(self.canonical_dict(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]
