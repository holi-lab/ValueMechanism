from __future__ import annotations

import json
import socket
from pathlib import Path

from typer.testing import CliRunner

from value_mechanism.cli import app
from value_mechanism.storage import read_records

ROOT = Path(__file__).resolve().parents[2]


def test_fixture_and_plan_commands_are_offline_and_do_not_claim_completion(tmp_path, monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("No network or paid API allowed")

    monkeypatch.setattr(socket.socket, "connect", forbidden)
    monkeypatch.setattr("value_mechanism.cli.OpenAIJudge", forbidden)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setenv("VALUE_MECHANISM_HOME", str(tmp_path / "runtime"))
    runner = CliRunner()
    output = tmp_path / "inputs.jsonl"
    result = runner.invoke(
        app,
        [
            "data",
            "--input-path",
            str(ROOT / "data/fixtures/source_queries.jsonl"),
            "--output-path",
            str(output),
            "--total",
            "10",
        ],
    )
    assert result.exit_code == 0, result.output
    assert len(list(read_records(output))) == 20
    result = runner.invoke(app, ["plan", "--profile", "smoke", "--sample-limit", "40"])
    assert result.exit_code == 0, result.output
    assert "no experiment executed" in result.output
    assert not list(tmp_path.rglob("_SUCCESS.json"))
    [marker] = tmp_path.rglob("_PLANNED.json")
    assert json.loads(marker.read_text())["execution_completed"] is False
    assert list(tmp_path.rglob("plan.json"))


def test_reproduce_requires_saved_inputs_instead_of_succeeding_with_a_plan():
    result = CliRunner().invoke(app, ["reproduce"])
    assert result.exit_code != 0
    assert "existing-config" in result.output


def test_generate_refuses_in_place_overwrite_before_loading_model(tmp_path, monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("Must reject paths before loading a model")

    monkeypatch.setattr("value_mechanism.cli.TransformersGenerator", forbidden)
    path = tmp_path / "input.jsonl"
    path.write_text("unchanged")
    result = CliRunner().invoke(
        app,
        [
            "generate",
            "--records-path",
            str(path),
            "--output-path",
            str(path),
        ],
    )
    assert result.exit_code != 0
    assert "input and output paths must differ" in result.output
    assert path.read_text() == "unchanged"
