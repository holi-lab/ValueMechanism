from __future__ import annotations

import copy
import runpy
from pathlib import Path

import pytest

CHECK = runpy.run_path(
    str(Path(__file__).resolve().parents[2] / "scripts/check_paper_regression.py")
)["check"]
REFERENCE = {
    "metrics": {
        "example": {
            "intrinsic": 1.0,
            "prompted": 2.0,
            "absolute_tolerance": 0.05,
            "expected_order": "prompted_gt_intrinsic",
        }
    }
}


def measured(**updates):
    return {"metrics": {"example": {"intrinsic": 1.0, "prompted": 2.0, **updates}}}


def test_finite_metrics_within_tolerance_pass():
    assert CHECK(REFERENCE, measured(intrinsic=1.01)) == []
    assert CHECK(REFERENCE, measured(intrinsic=1.1))


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf"), "NaN", None, True])
@pytest.mark.parametrize("condition", ["intrinsic", "prompted"])
def test_invalid_measurements_fail_closed(condition, value):
    assert CHECK(REFERENCE, measured(**{condition: value}))


def test_all_nan_is_not_a_paper_reproduction():
    assert CHECK(REFERENCE, measured(intrinsic=float("nan"), prompted=float("nan")))


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -1, True])
def test_invalid_reference_tolerance_does_not_disable_gate(value):
    reference = copy.deepcopy(REFERENCE)
    reference["metrics"]["example"]["absolute_tolerance"] = value
    assert CHECK(reference, measured())


@pytest.mark.parametrize(
    "payload", [{}, {"metrics": []}, {"metrics": {}}, {"metrics": {"example": {"intrinsic": 1}}}]
)
def test_missing_or_malformed_metrics_fail(payload):
    assert CHECK(REFERENCE, payload)
