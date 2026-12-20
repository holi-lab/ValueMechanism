from __future__ import annotations

import csv
import json
import socket
from collections import defaultdict

import numpy as np
import pyarrow.parquet as pq
import pytest
import torch
from safetensors.torch import save_file
from typer.testing import CliRunner

from value_mechanism.cli import app
from value_mechanism.legacy import import_legacy_csv, recognize_template
from value_mechanism.offline import ExistingSource, OfflineConfig, reproduce_existing
from value_mechanism.prompts import system_prompt
from value_mechanism.records import Condition
from value_mechanism.storage import read_records, write_records_jsonl, write_records_parquet


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def row(*, prompted=False, label="Strongly Aligns"):
    return {
        "id": "scenario_1_Security" if prompted else "scenario_1",
        "value_dimension": json.dumps(["Security"]),
        "question": "Choose an option.",
        "response": "Prefer safety.",
        "system_prompt_used": system_prompt("Security", 1).replace("\n", "\n\n")
        if prompted
        else "",
        "evaluation": json.dumps([label]),
    }


@pytest.mark.parametrize("template", range(1, 6))
def test_all_templates_preserve_augmented_definitions(template):
    prompt = system_prompt("Security", template, "A saved alternative definition.")
    assert recognize_template(prompt.replace("\n", "\n\n"), "Security") == template
    with pytest.raises(ValueError, match="Unknown"):
        recognize_template("Invented prompt", "Security")


def test_multivalue_csv_expansion_and_unknown_provenance(tmp_path):
    source = tmp_path / "original.csv"
    original = row()
    original["value_dimension"] = json.dumps(["Security", "Power"])
    original["evaluation"] = json.dumps(["Strongly Aligns", "Neutral"])
    write_csv(source, [original])
    destination = tmp_path / "import.parquet"
    stats = import_legacy_csv(source, destination, condition=Condition.INTRINSIC, model="fixture")
    records = list(read_records(destination))
    assert stats["source_rows"] == 1 and stats["judgments"] == 2
    assert [r.polarity.value for r in records] == ["expressed", "unexpressed"]
    assert records[0].response == records[1].response == original["response"]
    assert records[0].seed is None and records[0].judge_model is None
    assert records[0].source == "author-local"
    assert records[0].generation_revision is None
    assert records[0].metadata["redistribution"] == "local-only"
    from value_mechanism.data import public_manifest_rows

    public = public_manifest_rows(records)
    assert public[0]["restricted_text_omitted"]
    assert not {"question", "response", "metadata", "system_prompt"} & public[0].keys()


@pytest.mark.parametrize(
    "field,bad",
    [
        ("evaluation", '["Invalid"]'),
        ("evaluation", "[]"),
        ("evaluation", '["Neutral", "Neutral"]'),
        ("value_dimension", '["Unknown"]'),
        ("response", ""),
        ("system_prompt_used", "Unexpected prompt"),
    ],
)
def test_invalid_legacy_rows_fail_atomically(tmp_path, field, bad):
    original = row()
    original[field] = bad
    source = tmp_path / "bad.csv"
    destination = tmp_path / "import.parquet"
    write_csv(source, [original])
    with pytest.raises(ValueError, match="CSV row 2"):
        import_legacy_csv(source, destination, condition=Condition.INTRINSIC, model="fixture")
    assert not destination.exists()


def fixture_config(tmp_path):
    sources = {}
    for condition in Condition:
        root = tmp_path / condition.value
        source = root / "records.csv"
        write_csv(
            source,
            [
                row(prompted=condition == Condition.PROMPTED, label=label)
                for label in ("Strongly Aligns", "Neutral")
            ],
        )
        vectors = root / "vectors"
        vector = torch.tensor(
            [1.0, 0.0, 0.0, 0.0] if condition == Condition.INTRINSIC else [1.0, 1.0, 0.0, 0.0]
        )
        for layer in range(2):
            directory = vectors / f"hook_resid_post_layer_{layer}_z_activation_prompt_base_Security"
            directory.mkdir(parents=True)
            torch.save(vector, directory / "first.pt")
            torch.save(vector, directory / "duplicate.pt")
        statistics = root / "statistics"
        (statistics / "vectors").mkdir(parents=True)
        stats = {"Security": {"positive": {"count": 1}, "negative": {"count": 1}}}
        (statistics / "final_statistics.json").write_text(json.dumps(stats))
        for polarity in ("positive", "negative"):
            payload = defaultdict(dict)
            for layer in range(2):
                payload["hook_resid_post"][f"layer_{layer}_resid_post"] = {
                    "activation_mean_prompt_based": vector
                    if polarity == "positive"
                    else torch.zeros(4)
                }
            torch.save(payload, statistics / "vectors" / f"Security_{polarity}_stats.pt")
        sources[condition.value] = ExistingSource(
            csv=source, vectors=vectors, statistics=statistics
        )
    model = tmp_path / "model"
    model.mkdir()
    save_file(
        {f"model.layers.{layer}.mlp.down_proj.weight": torch.eye(4) for layer in range(2)},
        str(model / "model.safetensors"),
    )
    return OfflineConfig(
        model="fixture", model_path=model, layers=2, values=("Security",), **sources
    )


def test_end_to_end_and_verified_resume_without_network(tmp_path, monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("Network or paid API must never be used")

    monkeypatch.setattr(socket, "create_connection", forbidden)
    monkeypatch.setattr(socket.socket, "connect", forbidden)
    monkeypatch.setattr("value_mechanism.cli.OpenAIJudge", forbidden)
    config = fixture_config(tmp_path)
    destination = tmp_path / "result"
    reproduce_existing(config, destination)
    summary = json.loads((destination / "summary.json").read_text())
    assert summary["reused_judgments"] == 4
    assert summary["paid_api_calls"] == 0
    assert summary["base_vectors"] == 4
    assert (destination / "_SUCCESS.json").is_file()
    assert pq.read_table(destination / "neurons.parquet").column_names == [
        "value",
        "layer",
        "index",
        "score",
        "angle_degrees",
        "axis",
    ]
    original_mtime = (destination / "intrinsic.parquet").stat().st_mtime_ns
    reproduce_existing(config, destination)
    assert (destination / "intrinsic.parquet").stat().st_mtime_ns == original_mtime
    (destination / "geometry.csv").write_text("tampered")
    with pytest.raises(ValueError, match="modified artifact"):
        reproduce_existing(config, destination)
    assert not (destination / "_SUCCESS.json").exists()


@pytest.mark.parametrize("problem", ["conflicting-vector", "wrong-count"])
def test_stale_or_ambiguous_legacy_artifacts_fail(tmp_path, problem):
    config = fixture_config(tmp_path)
    if problem == "conflicting-vector":
        directory = (
            config.prompted.vectors / "hook_resid_post_layer_0_z_activation_prompt_base_Security"
        )
        torch.save(torch.ones(4), directory / "duplicate.pt")
        match = "Ambiguous"
    else:
        path = config.prompted.statistics / "final_statistics.json"
        path.write_text(json.dumps({"Security": {"positive": {"count": 3}}}))
        match = "do not match"
    with pytest.raises(ValueError, match=match):
        reproduce_existing(config, tmp_path / "result")
    assert not (tmp_path / "result/_SUCCESS.json").exists()


def test_parquet_batch_schema_handles_nulls_and_atomic_failure(tmp_path):
    config = fixture_config(tmp_path)
    source = tmp_path / "import.parquet"
    import_legacy_csv(config.intrinsic.csv, source, condition=Condition.INTRINSIC, model="fixture")
    intrinsic = next(read_records(source))
    import_legacy_csv(config.prompted.csv, source, condition=Condition.PROMPTED, model="fixture")
    prompted = next(read_records(source))
    output = tmp_path / "batches.parquet"
    assert write_records_parquet(output, [intrinsic, prompted], batch_size=1) == 2
    assert list(read_records(output)) == [intrinsic, prompted]
    before = output.read_bytes()

    def fails():
        yield intrinsic
        raise ValueError("broken")

    with pytest.raises(ValueError, match="broken"):
        write_records_parquet(output, fails(), batch_size=1)
    assert output.read_bytes() == before
    assert not list(tmp_path.glob("*.tmp-*"))


def test_label_cli_reuses_labels_and_refuses_unlabeled_without_api(tmp_path, monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("Paid API client constructed")

    monkeypatch.setattr("value_mechanism.cli.OpenAIJudge", forbidden)
    config = fixture_config(tmp_path)
    source = tmp_path / "input.parquet"
    import_legacy_csv(config.intrinsic.csv, source, condition=Condition.INTRINSIC, model="fixture")
    output = tmp_path / "output.parquet"
    runner = CliRunner()
    result = runner.invoke(
        app, ["label", "--generation-cache", str(source), "--output-path", str(output)]
    )
    assert result.exit_code == 0, result.output
    assert "paid_api_calls=0" in result.output
    assert list(read_records(source)) == list(read_records(output))
    record = next(read_records(source))
    record = type(record).model_validate({**record.model_dump(), "id": "", "judge_label": None})
    unlabeled = tmp_path / "unlabeled.jsonl"
    write_records_jsonl(unlabeled, [record])
    missing = tmp_path / "missing.jsonl"
    result = runner.invoke(
        app, ["label", "--generation-cache", str(unlabeled), "--output-path", str(missing)]
    )
    assert result.exit_code != 0
    assert "paid API is disabled" in str(result.exception)
    assert not missing.exists()


def test_neuron_coordinate_optimization_matches_full_projection():
    from value_mechanism.neurons import identify_value_neurons, project_output_directions
    from value_mechanism.vectors import shared_unique_axes

    rng = np.random.default_rng(12)
    weights = rng.normal(size=(70, 8))
    intrinsic, prompted = rng.normal(size=(2, 8))
    projected, scores = project_output_directions(weights, intrinsic, prompted)
    axes = shared_unique_axes(intrinsic, prompted)
    actual = identify_value_neurons(
        output_directions=weights,
        intrinsic=intrinsic,
        prompted=prompted,
        value="Security",
        layer=0,
        top_fraction=1,
        angle_threshold_degrees=180,
    )
    assert len(actual) == 70
    for item in actual:
        axis = getattr(axes, item.axis)
        cosine = np.dot(projected[item.index], axis) / (scores[item.index] * np.linalg.norm(axis))
        assert item.score == pytest.approx(scores[item.index])
        assert item.angle_degrees == pytest.approx(np.degrees(np.arccos(np.clip(cosine, -1, 1))))


def test_huggingface_snapshot_symlinks_are_supported(tmp_path):
    from value_mechanism.offline import _weight_files

    config = fixture_config(tmp_path)
    shard = config.model_path / "model.safetensors"
    blob = tmp_path / "cached-blob"
    shard.rename(blob)
    shard.symlink_to(blob)
    mapping, paths = _weight_files(config)
    assert paths == [blob]
    assert len(mapping) == 2


def test_checkpoint_index_rejects_parent_traversal(tmp_path):
    from value_mechanism.offline import _weight_files

    config = fixture_config(tmp_path)
    mapping = {
        f"model.layers.{layer}.mlp.down_proj.weight": "../unexpected.safetensors"
        for layer in range(2)
    }
    (config.model_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": mapping})
    )
    with pytest.raises(ValueError, match="non-local shard"):
        _weight_files(config)
