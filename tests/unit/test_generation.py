from __future__ import annotations

import json
from dataclasses import dataclass

import pytest

from value_mechanism.generation import TransformersGenerator, generate_records
from value_mechanism.records import ValueRecord
from value_mechanism.storage import read_records


@dataclass
class FakeGenerator:
    temperature: float = 0.0
    max_new_tokens: int = 16
    model_id: str = "fixture"
    revision: str = "pinned-fixture"
    calls: int = 0

    @property
    def generation_config(self):
        return {"temperature": self.temperature, "max_new_tokens": self.max_new_tokens}

    def generate(self, **kwargs):
        self.calls += 1
        return "A synthetic response."


def record():
    return ValueRecord(
        source_id="fixture-generation",
        source="synthetic",
        provenance="test",
        license="CC0",
        value="Security",
        condition="intrinsic",
        question="Choose a safe option.",
    )


def test_same_generation_contract_resumes_and_records_settings(tmp_path):
    backend = FakeGenerator()
    output = tmp_path / "responses.jsonl"
    assert generate_records([record()], backend, output) == (1, 0)
    assert generate_records([record()], backend, output) == (0, 1)
    assert backend.calls == 1
    result = next(read_records(output))
    assert result.metadata["generation_config"] == backend.generation_config
    assert json.loads(output.with_suffix(".jsonl.contract.json").read_text())["revision"] == (
        backend.revision
    )


@pytest.mark.parametrize(
    "change",
    [
        {"temperature": 0.7},
        {"max_new_tokens": 32},
        {"revision": "other"},
        {"model_id": "other"},
    ],
)
def test_changed_generation_contract_cannot_reuse_or_mix_cache(tmp_path, change):
    output = tmp_path / "responses.jsonl"
    generate_records([record()], FakeGenerator(), output)
    original = output.read_bytes()
    backend = FakeGenerator(**change)
    with pytest.raises(ValueError, match="contract changed"):
        generate_records([record()], backend, output)
    assert backend.calls == 0
    assert output.read_bytes() == original
    assert generate_records([record()], backend, tmp_path / "other.jsonl") == (1, 0)


def test_legacy_cache_without_config_is_not_silently_adopted(tmp_path):
    output = tmp_path / "legacy.jsonl"
    output.write_text('{"id":"old-format"}\n')
    with pytest.raises(ValueError, match="no contract"):
        generate_records([record()], FakeGenerator(), output)
    assert output.read_text() == '{"id":"old-format"}\n'


@pytest.mark.parametrize("temperature", [float("nan"), float("inf")])
def test_nonfinite_generation_contract_is_rejected_before_writing(tmp_path, temperature):
    output = tmp_path / "responses.jsonl"
    with pytest.raises(ValueError):
        generate_records([record()], FakeGenerator(temperature=temperature), output)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize(
    "options",
    [
        {"temperature": float("nan")},
        {"temperature": float("inf")},
        {"temperature": -0.1},
        {"max_new_tokens": 0},
    ],
)
def test_invalid_decoding_settings_are_rejected_before_model_loading(monkeypatch, options):
    import transformers

    def forbidden(*args, **kwargs):
        raise AssertionError("Must validate settings before loading weights")

    monkeypatch.setattr(transformers.AutoModelForCausalLM, "from_pretrained", forbidden)
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", forbidden)
    with pytest.raises(ValueError, match="positive"):
        TransformersGenerator("fixture", **options)
