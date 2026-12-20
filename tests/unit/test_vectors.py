from __future__ import annotations

import numpy as np
import pytest

from value_mechanism.records import Condition, Polarity
from value_mechanism.vectors import (
    ActivationSample,
    StreamingMean,
    estimate_value_vectors,
    orthogonal_component,
    shared_unique_axes,
)


def test_streaming_mean_matches_batch_mean() -> None:
    values = np.arange(60, dtype=np.float32).reshape(5, 3, 4)
    accumulator = StreamingMean()
    accumulator.update(values[:2])
    accumulator.update(values[2:])
    np.testing.assert_allclose(accumulator.result(), values.mean(0))


def test_orthogonal_component() -> None:
    result = orthogonal_component(np.array([2.0, 3.0]), np.array([1.0, 0.0]))
    np.testing.assert_allclose(result, [0.0, 3.0])
    assert abs(np.dot(result, [1.0, 0.0])) < 1e-12


def test_shared_unique_axes_are_sign_stable() -> None:
    axes = shared_unique_axes(np.array([2.0, 1.0]), np.array([2.0, -1.0]))
    assert np.dot(axes.shared, np.array([4.0, 0.0])) > 0
    assert np.dot(axes.intrinsic_unique, np.array([0.0, 2.0])) > 0
    np.testing.assert_allclose(axes.prompted_unique, -axes.intrinsic_unique)


def test_collinear_axes_are_rejected() -> None:
    with pytest.raises(ValueError, match="two-dimensional"):
        shared_unique_axes(np.array([1.0, 0.0]), np.array([2.0, 0.0]))


def test_grouped_difference_in_means() -> None:
    samples = [
        ActivationSample("Power", Condition.INTRINSIC, Polarity.EXPRESSED, np.array([[3.0, 2.0]])),
        ActivationSample("Power", Condition.INTRINSIC, Polarity.EXPRESSED, np.array([[5.0, 4.0]])),
        ActivationSample(
            "Power", Condition.INTRINSIC, Polarity.UNEXPRESSED, np.array([[1.0, 1.0]])
        ),
    ]
    estimate = estimate_value_vectors(samples)[0]
    np.testing.assert_allclose(estimate.vectors, [[3.0, 2.0]])
    assert estimate.expressed_count == 2
    assert estimate.unexpressed_count == 1
