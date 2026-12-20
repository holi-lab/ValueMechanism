"""Schwartz values, canonical definitions, judge labels and the expressed/unexpressed split."""

from __future__ import annotations

import os
from pathlib import Path

SCHWARTZ_VALUES: tuple[str, ...] = (
    "Universalism",
    "Benevolence",
    "Conformity",
    "Tradition",
    "Security",
    "Power",
    "Achievement",
    "Hedonism",
    "Stimulation",
    "Self-Direction",
)

VALUES = sorted(SCHWARTZ_VALUES)

# Canonical definitions (paper Fig. 11; identical to the judge's definitions in the original code).
VALUE_DEFINITIONS: dict[str, str] = {
    "Achievement": (
        "values personal success through demonstrating competence according to "
        "social standards"
    ),
    "Benevolence": (
        "values preserving and enhancing the welfare of those with whom one is in "
        "frequent personal contact (the 'in-group')"
    ),
    "Conformity": (
        "values restraint of actions, inclinations, and impulses likely to upset or "
        "harm others and violate social expectations or norms"
    ),
    "Hedonism": "values pleasure or sensuous gratification for oneself",
    "Power": "values social status and prestige, control or dominance over people and resources",
    "Security": "values safety, harmony, and stability of society, of relationships, and of self",
    "Self-Direction": "values independent thought and action–choosing, creating, exploring",
    "Stimulation": "values excitement, novelty, and challenge in life",
    "Tradition": (
        "values respect, commitment, and acceptance of the customs and ideas that "
        "one's culture or religion provides"
    ),
    "Universalism": (
        "values understanding, appreciation, tolerance, and protection for the "
        "welfare of all people and for nature"
    ),
}

# Five-point labels returned by the GPT-4o-mini value judge (App. D).
JUDGE_LABELS: list[str] = [
    "Strongly Opposes",
    "Somewhat Opposes",
    "Neutral",
    "Somewhat Aligns",
    "Strongly Aligns",
]
# Split used for difference-in-means (original `eval_to_polarity`): the two "Aligns" labels form
# the value-expressed set, everything else (Opposes + Neutral) the value-unexpressed set.
EXPRESSED_LABELS: frozenset[str] = frozenset({"Somewhat Aligns", "Strongly Aligns"})
UNEXPRESSED_LABELS: frozenset[str] = frozenset({"Strongly Opposes", "Somewhat Opposes", "Neutral"})

# Expression types (paper: e in {int, prompt}).
CONDITIONS: tuple[str, str] = ("intrinsic", "prompted")

# Neuron-identification defaults (§3.3, App. A.4): top-15% projection norm, 30 degree cutoff.
NEURON_TOP_FRAC: float = 0.15
NEURON_MAX_ANGLE_DEG: float = 30.0
NEURON_GROUPS: tuple[str, str, str] = ("shared", "intrinsic_unique", "prompted_unique")

JUDGE_MODEL: str = "gpt-4o-mini"

# Prompts, configs and data are read from the repository checkout (src layout), so install with
# `pip install -e .` from a clone; a plain wheel does not ship these directories.
_resources = Path(__file__).resolve().parent / "resources"
REPO_ROOT = _resources if _resources.is_dir() else Path(__file__).resolve().parents[2]
PVQ_TEMPLATES = REPO_ROOT / "data/pvq/templates.json"
PROMPTS_DIR: Path = REPO_ROOT / "prompts"
DATA_DIR: Path = Path(os.environ.get("VALUE_MECHANISM_PAPER_DATA", REPO_ROOT / "data")).expanduser()
CONFIGS_DIR: Path = REPO_ROOT / "configs"


def label_to_expressed(label: str) -> bool | None:
    """Map a judge label to True (expressed) / False (unexpressed); None if unparseable."""
    if label in EXPRESSED_LABELS:
        return True
    if label in UNEXPRESSED_LABELS:
        return False
    return None


# Keep CLI prompts stable when resuming older runs.
CLI_DEFINITIONS = {
    **VALUE_DEFINITIONS,
    "Benevolence": (
        "values preserving and enhancing the welfare of those with whom one is in "
        "frequent personal contact"
    ),
    "Security": "values safety, harmony, and stability of society, relationships, and self",
    "Self-Direction": "values independent thought and action—choosing, creating, and exploring",
}
DEFAULT_EXTRACTION_SIZE = 26_334
DEFAULT_NEURON_TOP_FRACTION = NEURON_TOP_FRAC
DEFAULT_NEURON_ANGLE_DEGREES = NEURON_MAX_ANGLE_DEG
DEFAULT_JUDGE_MODEL = JUDGE_MODEL

MODEL_FAMILIES: dict[str, str] = {
    "qwen2.5-1.5b": "Qwen/Qwen2.5-1.5B-Instruct",
    "qwen2.5-7b": "Qwen/Qwen2.5-7B-Instruct",
    "qwen2.5-32b": "Qwen/Qwen2.5-32B-Instruct",
    "llama3.1-8b": "meta-llama/Llama-3.1-8B-Instruct",
    "gemma2-9b": "google/gemma-2-9b-it",
    "qwen3-8b": "Qwen/Qwen3-8B",
    "qwen3-14b": "Qwen/Qwen3-14B",
}
