from __future__ import annotations

import json

import pytest

from value_mechanism.records import Condition
from value_mechanism.saved_evaluations import evaluate_saved_pvq, pvq_files, pvq_input_files


def fixture_pvq(tmp_path):
    directories = {condition: tmp_path / condition.value for condition in Condition}
    for _condition, value, _layer, weight, path in pvq_files(
        directories, ("Security",), 1, (0.0, 1.0)
    ):
        path.parent.mkdir(parents=True, exist_ok=True)
        scores = [2, 4] if weight == 0 else [4, -9999]
        valid = [score for score in scores if score != -9999]
        payload = {
            "value": value,
            "weight": weight,
            "system_prompt_used": "",
            "mean_score": sum(valid) / len(valid),
            "fail_count": 2 - len(valid),
            "output_json": [
                {
                    "id": str(index),
                    "question": f"synthetic item {index}",
                    "value_dimension": value,
                    "system_prompt_used": "",
                    "numeric_response": score,
                }
                for index, score in enumerate(scores)
            ],
        }
        path.write_text(json.dumps(payload))
    return directories


def test_saved_pvq_matches_items_and_excludes_failure_sentinel(tmp_path):
    directories = fixture_pvq(tmp_path)
    output = tmp_path / "out"
    output.mkdir()
    evaluate_saved_pvq(directories, ("Security",), 1, (0.0, 1.0), output)
    summary = json.loads((output / "pvq_summary.json").read_text())
    assert summary["runs"] == 4
    assert summary["saved_response_rows"] == 8
    assert summary["invalid_responses"] == 2
    assert summary["paid_api_calls"] == 0
    assert [row["macro_mean_paired_delta"] for row in summary["curves"]] == [0.0, 2.0, 0.0, 2.0]
    assert (output / "pvq_curve.svg").is_file()


@pytest.mark.parametrize("problem", ["mean", "items", "invalid-score", "fail-count"])
def test_saved_pvq_rejects_inconsistent_results(tmp_path, problem):
    directories = fixture_pvq(tmp_path)
    path = pvq_files(directories, ("Security",), 1, (1.0,))[0][-1]
    payload = json.loads(path.read_text())
    if problem == "mean":
        payload["mean_score"] = 6
    elif problem == "items":
        payload["output_json"][0]["question"] = "changed item"
    elif problem == "invalid-score":
        payload["output_json"][0]["numeric_response"] = 9
    else:
        payload["fail_count"] = 0
    path.write_text(json.dumps(payload))
    output = tmp_path / "out"
    output.mkdir()
    with pytest.raises(ValueError):
        evaluate_saved_pvq(directories, ("Security",), 1, (0.0, 1.0), output)


def test_projected_filename_variant_uses_same_validation(tmp_path):
    directories = fixture_pvq(tmp_path)
    suffix = "_projL_0_q_0p98_non_system.json"
    old = pvq_files(directories, ("Security",), 1, (0.0, 1.0))
    new = pvq_files(directories, ("Security",), 1, (0.0, 1.0), filename_suffix=suffix)
    for before, after in zip(old, new, strict=True):
        before[-1].rename(after[-1])
    output = tmp_path / "out"
    output.mkdir()
    evaluate_saved_pvq(directories, ("Security",), 1, (0.0, 1.0), output, filename_suffix=suffix)
    assert json.loads((output / "pvq_summary.json").read_text())["runs"] == 4
    with pytest.raises(ValueError, match="Unsupported"):
        pvq_files(directories, ("Security",), 1, (0.0,), filename_suffix="../../escape")


def fixture_shared_baselines(tmp_path):
    directories = fixture_pvq(tmp_path)
    for condition, directory in directories.items():
        original = pvq_files({condition: directory}, ("Security",), 1, (0.0,))[0][-1]
        payload = json.loads(original.read_text())
        payload["weight"] = "baseline"
        (directory / "Security_baseline_non_system.json").write_text(json.dumps(payload))
        steered = pvq_files({condition: directory}, ("Security",), 1, (1.0,))[0][-1]
        for *_, weight, path in pvq_files({condition: directory}, ("Security",), 2, (2.0, 4.0)):
            payload = json.loads(steered.read_text())
            payload["weight"] = weight
            path.write_text(json.dumps(payload))
    return directories


def test_sparse_grid_shared_baselines_are_not_counted_as_layer_runs(tmp_path):
    directories = fixture_shared_baselines(tmp_path)
    output = tmp_path / "out"
    output.mkdir()
    inputs = pvq_input_files(directories, ("Security",), 2, (2.0, 4.0), baseline_mode="shared_file")
    assert len(inputs) == 10  # Eight steering files and two real baseline files.
    outputs = evaluate_saved_pvq(
        directories, ("Security",), 2, (2.0, 4.0), output, baseline_mode="shared_file"
    )
    summary = json.loads((output / "pvq_summary.json").read_text())
    assert summary["runs"] == 8
    assert summary["saved_response_rows"] == 16
    assert summary["invalid_responses"] == 8
    assert summary["unique_baseline_files"] == 2
    assert summary["baseline_saved_response_rows"] == 4
    assert summary["baseline_included_in_run_totals"] is False
    assert summary["steering_weights"] == [2.0, 4.0]
    assert all(row["macro_mean_paired_delta"] == 2 for row in summary["curves"])
    assert output / "pvq_baselines.json" in outputs
    assert len(json.loads((output / "pvq_baselines.json").read_text())["files"]) == 2


@pytest.mark.parametrize("problem", ["missing", "identity", "items", "mean", "duplicate"])
def test_shared_baselines_are_checked_as_strictly_as_steered_runs(tmp_path, problem):
    directories = fixture_shared_baselines(tmp_path)
    baseline = directories[Condition.INTRINSIC] / "Security_baseline_non_system.json"
    payload = json.loads(baseline.read_text())
    if problem == "missing":
        baseline.unlink()
    else:
        if problem == "identity":
            payload["weight"] = 0
        elif problem == "items":
            payload["output_json"][0]["id"] = "wrong"
        elif problem == "mean":
            payload["mean_score"] = 5
        else:
            payload["output_json"].append(payload["output_json"][0])
        baseline.write_text(json.dumps(payload))
    output = tmp_path / "out"
    output.mkdir()
    with pytest.raises((ValueError, FileNotFoundError)):
        evaluate_saved_pvq(
            directories, ("Security",), 2, (2.0, 4.0), output, baseline_mode="shared_file"
        )
    assert not (output / "pvq_summary.json").exists()


@pytest.mark.parametrize("weights", [(), (2.0, 2.0), (float("nan"),), (float("inf"),)])
def test_invalid_weight_grids_fail_early(tmp_path, weights):
    with pytest.raises(ValueError, match="weights"):
        pvq_files({Condition.INTRINSIC: tmp_path}, ("Security",), 1, weights)


def test_baseline_modes_cannot_be_silently_mixed(tmp_path):
    directories = fixture_pvq(tmp_path)
    with pytest.raises(ValueError, match="zero-weight"):
        pvq_input_files(directories, ("Security",), 1, (2.0, 4.0))
    with pytest.raises(ValueError, match="duplicated"):
        pvq_input_files(directories, ("Security",), 1, (0.0, 2.0), baseline_mode="shared_file")
