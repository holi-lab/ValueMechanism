from __future__ import annotations

import numpy as np

from value_mechanism.neurons import identify_value_neurons, project_output_directions


def test_projection_scores_and_axis_classification() -> None:
    intrinsic = np.array([2.0, 1.0, 0.0])
    prompted = np.array([2.0, -1.0, 0.0])
    outputs = np.array(
        [
            [3.0, 0.0, 9.0],
            [0.0, 2.0, 9.0],
            [0.0, -4.0, 9.0],
            [1.0, 1.0, 0.0],
        ]
    )
    projected, scores = project_output_directions(outputs, intrinsic, prompted)
    np.testing.assert_allclose(projected[:, 2], 0.0, atol=1e-10)
    np.testing.assert_allclose(scores, [3.0, 2.0, 4.0, np.sqrt(2)])

    assignments = identify_value_neurons(
        output_directions=outputs,
        intrinsic=intrinsic,
        prompted=prompted,
        value="Power",
        layer=4,
        top_fraction=1.0,
        angle_threshold_degrees=30.0,
    )
    by_index = {item.index: item.axis for item in assignments}
    assert by_index == {0: "shared", 1: "intrinsic_unique", 2: "prompted_unique"}


def test_top_fraction_uses_ceiling() -> None:
    outputs = np.eye(3)
    assignments = identify_value_neurons(
        output_directions=outputs,
        intrinsic=np.array([2.0, 1.0, 0.0]),
        prompted=np.array([2.0, -1.0, 0.0]),
        value="Power",
        layer=0,
        top_fraction=0.34,
        angle_threshold_degrees=91,
    )
    assert len(assignments) == 2
