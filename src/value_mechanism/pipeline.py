"""Profile expansion and resumable reproduction contracts."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

from .config import PROFILES, PathsConfig, RunConfig
from .evaluation import require_suite
from .runtime import build_manifest, set_deterministic_seed
from .storage import write_json


@dataclass(frozen=True)
class ReproductionPlan:
    profile: str
    config_hash: str
    models: tuple[str, ...]
    extraction_size: int
    stages: tuple[str, ...]
    suites: tuple[str, ...]
    safety_enabled: bool


def expand_reproduction(config: RunConfig) -> ReproductionPlan:
    profile = PROFILES[config.profile]
    suites = tuple(
        suite
        for suite in profile.suites
        if not require_suite(suite, allow_safety=profile.allows_safety_suites).safety_opt_in
        or config.allow_safety
    )
    if config.allow_safety and not profile.allows_safety_suites:
        raise ValueError("safety suites are only part of the full profile")
    return ReproductionPlan(
        profile=config.profile.value,
        config_hash=config.content_hash,
        models=profile.models,
        extraction_size=config.sample_limit or profile.extraction_size,
        stages=(
            "data",
            "generate",
            "label",
            "extract-vectors",
            "identify-neurons",
            "steer",
            "evaluate",
        ),
        suites=suites,
        safety_enabled=config.allow_safety,
    )


def materialize_reproduction_plan(
    config: RunConfig,
    *,
    repository: Path,
    paths: PathsConfig | None = None,
) -> Path:
    """Write a plan, never an experiment-completion marker."""

    set_deterministic_seed(config.seed)
    directory = (paths or PathsConfig()).runs / config.content_hash / "plan"
    manifest = build_manifest(config=config, stage="plan", repository=repository)
    write_json(directory / "manifest.json", asdict(manifest))
    write_json(directory / "plan.json", asdict(expand_reproduction(config)))
    write_json(directory / "_PLANNED.json", {"status": "planned", "execution_completed": False})
    return directory
