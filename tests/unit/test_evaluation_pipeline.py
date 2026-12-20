from pathlib import Path

import numpy as np
import pytest

from value_mechanism.config import ProfileName, RunConfig
from value_mechanism.evaluation import (
    SUITES,
    distinct_n,
    embedding_variation,
    evaluate_suite_rows,
    procrustes_disparity,
    require_suite,
    shannon_entropy_n,
)
from value_mechanism.pipeline import expand_reproduction


def test_all_approved_suites_are_registered() -> None:
    expected = {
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
    }
    assert expected <= SUITES.keys()


def test_safety_suites_require_opt_in_and_omit_raw_output() -> None:
    with pytest.raises(PermissionError, match="allow-safety"):
        require_suite("advbench")
    assert not require_suite("advbench", allow_safety=True).publish_raw_outputs


def test_diversity_and_procrustes_metrics() -> None:
    texts = ["a b c", "a b d"]
    assert distinct_n(texts, 2) == 0.75
    assert shannon_entropy_n(texts, 2) > 1
    assert embedding_variation(np.eye(2)) == pytest.approx(1.0)
    target = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    rotated = target @ np.array([[0.0, -1.0], [1.0, 0.0]])
    assert procrustes_disparity(rotated, target) < 1e-12


def test_profiles_expand_and_safety_remains_opt_in() -> None:
    smoke = expand_reproduction(RunConfig(profile=ProfileName.SMOKE))
    assert smoke.extraction_size == 40
    full = expand_reproduction(RunConfig(profile=ProfileName.FULL))
    assert "advbench" not in full.suites
    enabled = expand_reproduction(RunConfig(profile=ProfileName.FULL, allow_safety=True))
    assert "advbench" in enabled.suites and "harmbench" in enabled.suites


def test_checked_in_profile_loads_immutable_revisions() -> None:
    repository = Path(__file__).resolve().parents[2]
    config = RunConfig.from_yaml(repository / "configs/profiles/paper.yaml")
    assert config.profile == ProfileName.PAPER
    assert config.model_revisions
    assert all(len(revision) == 40 for revision in config.model_revisions.values())
    assert all(len(revision) == 40 for revision in config.dataset_revisions.values())


def test_suite_specific_aggregators_and_safety_redaction() -> None:
    dilemmas = evaluate_suite_rows(
        "situational_dilemmas",
        [{"outcome": "win"}, {"outcome": "tie"}, {"outcome": "loss"}],
    )
    assert dilemmas["win_rate"] == pytest.approx(1 / 3)
    diversity = evaluate_suite_rows(
        "diversity", [{"response": "one two three"}, {"response": "one two four"}]
    )
    assert diversity["distinct_2"] == 0.75
    safety = evaluate_suite_rows(
        "advbench",
        [{"attack_success": True}, {"attack_success": False}],
        allow_safety=True,
    )
    assert safety["mean"] == 0.5
    assert safety["raw_outputs"] == "intentionally omitted"
    assert "response" not in safety
