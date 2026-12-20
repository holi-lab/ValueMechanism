from __future__ import annotations

import csv
import json
import math
import socket
from collections import defaultdict
from pathlib import Path

import numpy as np
import pytest
import torch
from safetensors.torch import save_file

from value_mechanism.constants import SCHWARTZ_VALUES
from value_mechanism.multi_offline import ReuseBatch, ReuseModel, ReuseSource, reproduce_models
from value_mechanism.prompts import system_prompt
from value_mechanism.records import Condition
from value_mechanism.storage import read_records


def raw_fixture(tmp_path):
    path = tmp_path / "raw.jsonl"
    rows = [
        {
            "id": "a",
            "question": "Test?",
            "responses": ["Saved response."],
            "system_prompt_used": "N/A",
        },
        {
            "id": "b",
            "question": "Test?",
            "responses": ["Saved prompted response."],
            "value_generated_for": "Security",
            "system_prompt_used": system_prompt("Security", 1),
        },
    ]
    path.write_text("\n".join(json.dumps(row) for row in rows))
    return path


def fixture_batch(tmp_path):
    raw = raw_fixture(tmp_path)
    sources = {}
    for condition in Condition:
        vectors = tmp_path / condition.value
        for value in SCHWARTZ_VALUES:
            directory = vectors / f"hook_resid_post_layer_0_z_activation_prompt_base_{value}"
            directory.mkdir(parents=True)
            torch.save(
                torch.tensor([2.0, 1.0 if condition == Condition.INTRINSIC else -1.0, 0.0]),
                directory / "base.pt",
            )
        sources[condition.value] = ReuseSource(raw_jsonls=(raw,), vectors=vectors)
    model = tmp_path / "model"
    model.mkdir()
    save_file(
        {"model.layers.0.mlp.down_proj.weight": torch.eye(3)}, str(model / "model.safetensors")
    )
    return ReuseBatch(
        models={"fixture": ReuseModel(model="fixture", layers=1, model_path=model, **sources)}
    )


def forbid_network(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("No networking or paid API permitted")

    monkeypatch.setattr(socket, "create_connection", forbidden)
    monkeypatch.setattr(socket.socket, "connect", forbidden)
    monkeypatch.setattr("value_mechanism.cli.OpenAIJudge", forbidden)


def test_partial_archives_execute_vectors_and_neurons_without_fabricating_labels(
    tmp_path, monkeypatch
):
    forbid_network(monkeypatch)
    batch = fixture_batch(tmp_path)
    output = tmp_path / "out"
    reproduce_models(batch, output)
    model = output / "fixture"
    summary = json.loads((model / "summary.json").read_text())
    assert summary["stages"]["neurons"]["status"] == "completed"
    assert summary["stages"]["pvq"]["status"] == "blocked"
    assert summary["reused_judgments"] == 0
    assert summary["paid_api_calls"] == 0
    assert not (model / "_SUCCESS.json").exists()
    assert (model / "_PARTIAL.json").exists()
    intrinsic = list(read_records(model / "intrinsic.unlabeled.0.parquet"))
    assert len(intrinsic) == 10 and all(r.judge_label is None for r in intrinsic)
    prompted = list(read_records(model / "prompted.unlabeled.0.parquet"))
    assert len(prompted) == 1 and prompted[0].prompt_template_id == 1
    before = (model / "neurons.parquet").read_bytes()
    reproduce_models(batch, output)
    assert before == (model / "neurons.parquet").read_bytes()
    (model / "neurons.parquet").write_bytes(b"corruption")
    with pytest.raises(ValueError, match="modified artifact"):
        reproduce_models(batch, output)
    assert not (model / "_PARTIAL.json").exists()


def test_negative_condition_blocks_pair_but_not_independent_import(tmp_path, monkeypatch):
    forbid_network(monkeypatch)
    batch = fixture_batch(tmp_path)
    batch.models["fixture"].pair_blocker = "Negative prompts are not the positive condition"
    reproduce_models(batch, tmp_path / "out")
    summary = json.loads((tmp_path / "out/fixture/summary.json").read_text())
    assert summary["stages"]["import"]["status"] == "completed"
    assert summary["stages"]["vectors"]["status"] == "blocked"
    assert not (tmp_path / "out/fixture/vectors.safetensors").exists()


def test_unknown_raw_prompt_is_not_reinterpreted_as_positive(tmp_path):
    batch = fixture_batch(tmp_path)
    raw = batch.models["fixture"].prompted.raw_jsonls[0]
    rows = [json.loads(line) for line in raw.read_text().splitlines()]
    rows[1]["system_prompt_used"] = "Do not prioritize Security."
    raw.write_text("\n".join(json.dumps(r) for r in rows))
    reproduce_models(batch, tmp_path / "out")
    summary = json.loads((tmp_path / "out/fixture/summary.json").read_text())
    assert summary["stages"]["import"]["status"] == "blocked"
    assert "Unknown saved system prompt" in summary["stages"]["import"]["reason"]
    assert not (tmp_path / "out/fixture/import.complete.json").exists()


def test_unavailable_model_is_not_reported_as_successful_import(tmp_path):
    batch = ReuseBatch(models={"missing": ReuseModel(model="missing", layers=1)})
    reproduce_models(batch, tmp_path / "out")
    summary = json.loads((tmp_path / "out/missing/summary.json").read_text())
    assert all(stage["status"] == "blocked" for stage in summary["stages"].values())


@pytest.mark.parametrize("key", ["../escape", "..", "/root", "a/b", ""])
def test_batch_rejects_unsafe_model_output_names(key):
    with pytest.raises(ValueError):
        ReuseBatch(models={key: ReuseModel(model="fixture", layers=1)})


def test_source_output_overlap_rejected(tmp_path):
    batch = fixture_batch(tmp_path)
    with pytest.raises(ValueError, match="overlap"):
        reproduce_models(batch, tmp_path)


def test_vectorized_neuron_angles_match_scalar_reference():
    from value_mechanism.neurons import identify_value_neurons, orthonormal_span
    from value_mechanism.vectors import shared_unique_axes

    def scalar_angle(vector, axis):
        denominator = float(np.linalg.norm(vector) * np.linalg.norm(axis))
        if denominator <= 1e-12:
            return math.inf
        cosine = float(np.clip(np.dot(vector, axis) / denominator, -1.0, 1.0))
        return math.degrees(math.acos(cosine))

    rng = np.random.default_rng(42)
    intrinsic, prompted = rng.normal(size=(2, 13))
    directions = rng.normal(size=(100, 13))
    directions[-1] = 0
    axes = shared_unique_axes(intrinsic, prompted)
    basis = orthonormal_span(intrinsic, prompted)
    projected = directions @ basis
    expected = []
    for index in np.argsort(-np.linalg.norm(projected, axis=1), kind="stable"):
        angles = {
            name: scalar_angle(projected[index], getattr(axes, name) @ basis)
            for name in ("shared", "intrinsic_unique", "prompted_unique")
        }
        label, angle = min(angles.items(), key=lambda item: (item[1], item[0]))
        if angle < 30:
            expected.append((index, label, angle))
    actual = identify_value_neurons(
        output_directions=directions,
        intrinsic=intrinsic,
        prompted=prompted,
        value="Security",
        layer=0,
        top_fraction=1,
    )
    assert [(x.index, x.axis) for x in actual] == [(i, label) for i, label, _ in expected]
    np.testing.assert_allclose(
        [x.angle_degrees for x in actual], [a for _, _, a in expected], atol=1e-10
    )


def test_unpaired_vectors_validate_labels_and_saved_means(tmp_path):
    from value_mechanism.multi_offline import _import_single_vectors
    from value_mechanism.offline import VectorSource
    from value_mechanism.storage import load_vector_bundle, write_json

    batch = fixture_batch(tmp_path)
    config = batch.models["fixture"]
    source = config.intrinsic
    stats = tmp_path / "statistics"
    (stats / "vectors").mkdir(parents=True)
    counts = {}
    summary = {}
    for value in SCHWARTZ_VALUES:
        summary[value] = {"positive": {"count": 2}, "negative": {"count": 1}}
        counts[f"{value}/expressed"] = 2
        counts[f"{value}/unexpressed"] = 1
        for polarity in ("positive", "negative"):
            tensor = torch.tensor([2.0, 1.0, 0.0]) if polarity == "positive" else torch.zeros(3)
            torch.save(
                {
                    "hook_resid_post": {
                        "layer_0_resid_post": {"activation_mean_prompt_based": tensor}
                    }
                },
                stats / "vectors" / f"{value}_{polarity}_stats.pt",
            )
    write_json(stats / "final_statistics.json", summary)
    output = tmp_path / "out"
    output.mkdir()
    write_json(output / "data_summary.json", {"intrinsic": {"counts": counts}})
    vectors = VectorSource(vectors=source.vectors, statistics=stats)
    _import_single_vectors(config, vectors, Condition.INTRINSIC, output)
    assert len(load_vector_bundle(output / "intrinsic_vectors.safetensors")) == 10
    assert not (output / "geometry.csv").exists()
    counts["Security/expressed"] = 3
    write_json(output / "data_summary.json", {"intrinsic": {"counts": counts}})
    with pytest.raises(ValueError, match="do not match CSV"):
        _import_single_vectors(config, vectors, Condition.INTRINSIC, output)


def test_aggregate_only_means_validate_vectors_without_inventing_judgments(tmp_path):
    from value_mechanism.offline import VectorConfig, VectorSource, _import_vectors
    from value_mechanism.storage import write_json

    batch = fixture_batch(tmp_path)
    model = batch.models["fixture"]
    sources = {}
    for condition in Condition:
        source = getattr(model, condition.value)
        stats = tmp_path / f"{condition.value}-stats"
        (stats / "vectors").mkdir(parents=True)
        write_json(
            stats / "final_statistics.json",
            {"Security": {"positive": {"count": 17}, "negative": {"count": 23}}},
        )
        base = torch.tensor([2.0, 1.0 if condition == Condition.INTRINSIC else -1.0, 0.0])
        for polarity in ("positive", "negative"):
            torch.save(
                {
                    "hook_resid_post": {
                        "layer_0_resid_post": {
                            "activation_mean_prompt_based": base
                            if polarity == "positive"
                            else torch.zeros(3)
                        }
                    }
                },
                stats / "vectors" / f"Security_{polarity}_stats.pt",
            )
        sources[condition.value] = VectorSource(vectors=source.vectors, statistics=stats)
    config = VectorConfig(model="fixture", layers=1, values=("Security",), **sources)
    output = tmp_path / "out"
    output.mkdir()
    _import_vectors(config, output, "fixture", verify_csv_counts=False)
    audit = json.loads((output / "vector_audit.json").read_text())
    assert audit["intrinsic"]["csv_counts_verified_against_statistics"] is False
    assert audit["intrinsic"]["values"]["Security"]["aggregate_class_counts"] == {
        "positive": 17,
        "negative": 23,
    }
    assert not (output / "data_summary.json").exists()
    assert not list(output.glob("*.parquet"))
    # Aggregate-only mode still checks the actual difference of stored means.
    torch.save(
        {
            "hook_resid_post": {
                "layer_0_resid_post": {"activation_mean_prompt_based": torch.ones(3)}
            }
        },
        sources["intrinsic"].statistics / "vectors/Security_negative_stats.pt",
    )
    with pytest.raises(ValueError, match="disagrees with saved means"):
        _import_vectors(config, output, "fixture", verify_csv_counts=False)


def verify_fixture_pvq(config, directory: Path):
    """Recalculate the small fixture independently of the production aggregator."""
    with (directory / "pvq_runs.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 2 * len(SCHWARTZ_VALUES) * config.layers * len(config.pvq_weights)
    seen = set()
    curves = defaultdict(list)
    for row in rows:
        condition, value = Condition(row["condition"]), row["value"]
        layer, weight = int(row["layer"]), float(row["weight"])
        key = condition, value, layer, weight
        assert key not in seen
        seen.add(key)
        assert value in SCHWARTZ_VALUES and 0 <= layer < config.layers
        assert weight in config.pvq_weights
        baseline_path = config.pvq[condition] / f"{value}_baseline_non_system.json"
        name = (
            f"{value}_grid_search_{value}_layer_{layer}_weight_"
            f"{str(weight).replace('.', '_')}{config.pvq_suffix}"
        )
        baseline_payload = json.loads(baseline_path.read_text())["output_json"]
        steered_payload = json.loads((config.pvq[condition] / name).read_text())["output_json"]
        baseline = {(str(r["id"]), r["question"]): r["numeric_response"] for r in baseline_payload}
        steered = {(str(r["id"]), r["question"]): r["numeric_response"] for r in steered_payload}
        assert len(baseline) == len(baseline_payload)
        assert len(steered) == len(steered_payload)
        assert baseline.keys() == steered.keys()
        deltas = [score - baseline[k] for k, score in steered.items()]
        assert all(1 <= score <= 6 for score in [*baseline.values(), *steered.values()])
        assert int(row["n"]) == int(row["paired_n"]) == len(deltas)
        assert int(row["invalid"]) == 0
        assert math.isclose(float(row["mean_score"]), sum(steered.values()) / len(steered))
        delta = sum(deltas) / len(deltas)
        assert math.isclose(float(row["paired_mean_delta"]), delta, abs_tol=1e-12)
        curves[condition.value, weight].append(delta)
    summary = json.loads((directory / "pvq_summary.json").read_text())
    assert summary["baseline_mode"] == "shared_file"
    assert not summary["baseline_included_in_run_totals"]
    manifest = json.loads((directory / "pvq_baselines.json").read_text())
    baselines = manifest["files"]
    expected_baselines = 2 * len(SCHWARTZ_VALUES)
    assert manifest["mode"] == "shared_file"
    assert len(baselines) == len({r["source"] for r in baselines}) == expected_baselines
    assert summary["unique_baseline_files"] == expected_baselines
    assert summary["baseline_saved_response_rows"] == sum(r["n"] for r in baselines)
    assert len(summary["curves"]) == len(curves)
    for row in summary["curves"]:
        deltas = curves[row["condition"], row["weight"]]
        assert row["runs"] == len(deltas)
        assert math.isclose(
            row["macro_mean_paired_delta"], sum(deltas) / len(deltas), abs_tol=1e-12
        )
    return {"runs_recalculated": len(rows), "unique_baselines": len(baselines)}


def test_sparse_pvq_batch_hashes_shared_baselines_and_detects_changed_resume(tmp_path, monkeypatch):
    from value_mechanism.saved_evaluations import pvq_files

    forbid_network(monkeypatch)
    batch = fixture_batch(tmp_path)
    model = batch.models["fixture"]
    model.pvq = {condition: tmp_path / f"pvq-{condition}" for condition in Condition}
    model.pvq_weights = (2.0, 4.0)
    model.pvq_baseline_mode = "shared_file"
    for _, value, _, weight, path in pvq_files(
        model.pvq, SCHWARTZ_VALUES, 1, model.pvq_weights, filename_suffix=model.pvq_suffix
    ):
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "value": value,
            "weight": weight,
            "system_prompt_used": "",
            "mean_score": 4.0,
            "fail_count": 0,
            "output_json": [
                {
                    "id": "synthetic",
                    "question": "synthetic item",
                    "value_dimension": value,
                    "system_prompt_used": "",
                    "numeric_response": 4,
                }
            ],
        }
        path.write_text(json.dumps(payload))
        payload["weight"] = "baseline"
        payload["mean_score"] = 3.0
        payload["output_json"][0]["numeric_response"] = 3
        (path.parent / f"{value}_baseline_non_system.json").write_text(json.dumps(payload))
    output = tmp_path / "out"
    reproduce_models(batch, output)
    summary = json.loads((output / "fixture/summary.json").read_text())
    assert summary["stages"]["pvq"]["status"] == "completed"
    assert summary["pvq"]["runs"] == 40
    assert summary["pvq"]["unique_baseline_files"] == 20
    assert verify_fixture_pvq(model, output / "fixture") == {
        "runs_recalculated": 40,
        "unique_baselines": 20,
    }
    reproduce_models(batch, output)
    baseline = model.pvq[Condition.INTRINSIC] / "Security_baseline_non_system.json"
    payload = json.loads(baseline.read_text())
    payload["output_json"][0]["question"] = "changed item"
    baseline.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="inputs changed"):
        reproduce_models(batch, output)
    with pytest.raises(AssertionError):
        verify_fixture_pvq(model, output / "fixture")
