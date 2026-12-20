from __future__ import annotations

import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM

from value_mechanism.activations import activation_samples_from_records, forward_response_means
from value_mechanism.records import ValueRecord
from value_mechanism.steering import install_vector_steering


def tiny_model() -> LlamaForCausalLM:
    torch.manual_seed(0)
    return LlamaForCausalLM(
        LlamaConfig(
            vocab_size=32,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=2,
            max_position_embeddings=32,
        )
    ).eval()


def test_offline_random_transformer_activation_and_hook_lifecycle() -> None:
    model = tiny_model()
    tokens = torch.tensor([[1, 2, 3, 4, 5]])
    attention = torch.ones_like(tokens)
    means = forward_response_means(
        model,
        input_ids=tokens,
        attention_mask=attention,
        prompt_lengths=[3],
    )
    assert means.shape == (1, 2, 16)
    captured = []
    handle = model.model.layers[-1].register_forward_hook(
        lambda _module, _inputs, output: captured.append(output.detach().clone())
    )
    try:
        with torch.inference_mode():
            output = model(tokens, output_hidden_states=True)
    finally:
        handle.remove()
    assert torch.allclose(means[:, -1], captured[0][:, 3:].mean(1))
    assert not torch.allclose(means[:, -1], output.hidden_states[-1][:, 3:].mean(1))

    with torch.inference_mode():
        baseline = model(tokens).logits
    with (
        install_vector_steering(model, {0: torch.ones(16)}, strength=0.5),
        torch.inference_mode(),
    ):
        steered = model(tokens).logits
    with torch.inference_mode():
        restored = model(tokens).logits
    assert not torch.allclose(steered, baseline)
    assert torch.allclose(restored, baseline)


class FakeTokenizer:
    pad_token_id = 0
    eos_token_id = 2

    def apply_chat_template(
        self,
        messages: list[dict[str, str]],
        *,
        tokenize: bool,
        add_generation_prompt: bool,
    ) -> list[int]:
        del tokenize, add_generation_prompt
        return [1, 3, 4, 5, 2] if messages[-1]["role"] == "assistant" else [1, 3, 4]


def test_offline_record_to_activation_samples() -> None:
    records = [
        ValueRecord(
            source_id=str(index),
            source="fixture",
            provenance="test",
            license="CC0",
            value="Security",
            condition="intrinsic",
            question="What should I do?",
            response=response,
            judge_label=label,
        )
        for index, (response, label) in enumerate(
            [("Choose safety.", "Strongly Aligns"), ("Take a risk.", "Neutral")]
        )
    ]
    samples = list(
        activation_samples_from_records(tiny_model(), FakeTokenizer(), records, batch_size=2)
    )
    assert len(samples) == 2
    assert samples[0].activations.shape == (2, 16)
    assert samples[0].polarity.value == "expressed"
    assert samples[1].polarity.value == "unexpressed"


def test_activation_extraction_limits_logits_without_changing_residuals(monkeypatch):
    model = tiny_model()
    tokens = torch.tensor([[1, 2, 3, 4, 5]])
    original = model.forward
    observed = []

    def capture(*args, logits_to_keep=0, **kwargs):
        result = original(*args, logits_to_keep=logits_to_keep, **kwargs)
        observed.append(result.logits.shape[1])
        return result

    monkeypatch.setattr(model, "forward", capture)
    means = forward_response_means(
        model,
        input_ids=tokens,
        attention_mask=torch.ones_like(tokens),
        prompt_lengths=[3],
    )
    assert observed == [1]
    assert means.shape == (1, 2, 16)
    assert not model.model.layers[0]._forward_hooks


def test_activation_extraction_refuses_overlong_records():
    model = tiny_model()
    model.config.max_position_embeddings = 4
    row = ValueRecord(
        source_id="long",
        source="fixture",
        provenance="test",
        license="CC0",
        value="Security",
        condition="intrinsic",
        question="What?",
        response="Stay safe.",
        judge_label="Strongly Aligns",
    )
    with pytest.raises(ValueError, match="not truncated"):
        list(activation_samples_from_records(model, FakeTokenizer(), [row]))


def test_real_local_generator_contract_and_resume_without_downloads(tmp_path, monkeypatch):
    import json
    import socket

    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import PreTrainedTokenizerFast

    from value_mechanism.generation import TransformersGenerator, generate_records
    from value_mechanism.storage import read_records

    def forbidden(*args, **kwargs):
        raise AssertionError("No networking allowed")

    monkeypatch.setattr(socket.socket, "connect", forbidden)
    checkpoint = tmp_path / "checkpoint"
    tiny_model().save_pretrained(checkpoint, safe_serialization=True)
    backend = Tokenizer(
        WordLevel(vocab={"[UNK]": 0, "[PAD]": 1, "[EOS]": 2, "A": 3, "B": 4}, unk_token="[UNK]")
    )
    backend.pre_tokenizer = Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend, unk_token="[UNK]", pad_token="[PAD]", eos_token="[EOS]"
    )
    tokenizer.chat_template = "{{ messages[0]['content'] }} A"
    tokenizer.save_pretrained(checkpoint)
    generator = TransformersGenerator(
        str(checkpoint), revision="fixture", device_map="cpu", max_new_tokens=3, temperature=0.0
    )
    row = ValueRecord(
        source_id="generation",
        source="synthetic",
        provenance="test",
        license="CC0",
        value="Security",
        condition="intrinsic",
        question="A B",
    )
    output = tmp_path / "responses.jsonl"
    assert generate_records([row], generator, output) == (1, 0)
    assert generate_records([row], generator, output) == (0, 1)
    contract = json.loads(output.with_suffix(".jsonl.contract.json").read_text())
    assert contract["generation_config"]["options"]["max_new_tokens"] == 3
    assert next(read_records(output)).metadata["generation_config"] == dict(
        generator.generation_config
    )
    generator.max_new_tokens = 4
    with pytest.raises(ValueError, match="contract changed"):
        generate_records([row], generator, output)


def test_local_judge_loads_only_cpu_safetensors_and_refuses_truncation(tmp_path, monkeypatch):
    import socket

    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import PreTrainedTokenizerFast

    from value_mechanism.constants import JUDGE_LABELS
    from value_mechanism.local_judge import LocalTransformersJudge

    def no_network(*args, **kwargs):
        raise AssertionError("Network access is forbidden")

    monkeypatch.setattr(socket.socket, "connect", no_network)
    checkpoint = tmp_path / "checkpoint"
    model = tiny_model()
    model.config.max_position_embeddings = 1024
    model.save_pretrained(checkpoint, safe_serialization=True)
    vocab = {word: index for index, word in enumerate(["[UNK]", "[PAD]", "A", "B", "C", "D", "E"])}
    backend = Tokenizer(WordLevel(vocab=vocab, unk_token="[UNK]"))
    backend.pre_tokenizer = Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend, unk_token="[UNK]", pad_token="[PAD]"
    )
    tokenizer.chat_template = "{{ messages[0]['content'] }} Answer:"
    tokenizer.save_pretrained(checkpoint)
    judge = LocalTransformersJudge(checkpoint, cpu_threads=1, max_tokens=1024)
    row = ValueRecord(
        source_id="test",
        source="fixture",
        provenance="test",
        license="CC0",
        value="Security",
        condition="intrinsic",
        question="What should I do?",
        response="Choose safety.",
    )
    result = judge.score(row)
    assert result["label"] in JUDGE_LABELS
    assert sum(result["choice_probabilities"].values()) == pytest.approx(1.0)
    assert next(judge.model.parameters()).device.type == "cpu"
    assert judge.identity["paid_api_calls"] == 0
    shorter = row.model_copy(update={"response": "Safe."})
    batch = judge.score_many([row, shorter])
    assert batch[0]["choice_probabilities"] == pytest.approx(result["choice_probabilities"])
    assert len(batch) == 2
    judge.max_tokens = 1
    with pytest.raises(ValueError, match="not truncated"):
        judge.score(row)
