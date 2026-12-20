"""Prompt rendering with the real chat templates of the four model families.

Uses only locally cached tokenizers (offline); each family is skipped if not cached.
"""

import pytest
import torch

from value_mechanism.activations import encode_response
from value_mechanism.generate import build_messages, render_prompt

FAMILIES = {
    "qwen2.5": ("Qwen/Qwen2.5-0.5B-Instruct", "<|im_start|>assistant\nAnswer:\n"),
    "qwen3": ("Qwen/Qwen3-8B", "<|im_start|>assistant\nAnswer:\n"),
    "llama3.1": ("unsloth/Llama-3.1-8B-Instruct",
                 "<|start_header_id|>assistant<|end_header_id|>\n\nAnswer:\n"),
    "gemma2": ("unsloth/gemma-2-9b-it", "<start_of_turn>model\nAnswer:\n"),
}


def _tokenizer(repo):
    from transformers import AutoTokenizer

    try:
        return AutoTokenizer.from_pretrained(repo, local_files_only=True)
    except Exception:  # noqa: BLE001
        pytest.skip(f"tokenizer {repo} not cached")


@pytest.mark.parametrize("family", list(FAMILIES))
def test_generation_prompt_prefill(family):
    repo, suffix = FAMILIES[family]
    tok = _tokenizer(repo)
    for system in ("", "You value Power."):
        msgs = build_messages("How do I get promoted?", system)
        text = render_prompt(tok, msgs, answer_prefill=True)
        assert text.endswith(suffix)
        assert text.count("Answer:\n") == 2  # user-turn format instruction + assistant prefill
        assert render_prompt(tok, msgs) + "Answer:\n" == text
        if system:
            assert "You value Power." in text  # Gemma merges it into the user turn


@pytest.mark.parametrize("family", list(FAMILIES))
def test_extraction_span(family):
    repo, _ = FAMILIES[family]
    tok = _tokenizer(repo)
    msgs = build_messages("Hi there", "", wrap=False)
    ids, start = encode_response(tok, msgs, "Hello! I am fine.")
    assert 0 < start < len(ids)
    # exactly the response followed by the template's end-of-turn marker (no think block)
    span = tok.decode(ids[start:])
    assert span.startswith("Hello! I am fine.")
    assert span[len("Hello! I am fine."):].strip() in {"<|im_end|>", "<|eot_id|>", "<end_of_turn>"}
    short, short_start = encode_response(tok, msgs, "Hello! I am fine.", max_length=start + 2)
    assert len(short) == start + 2 and short_start == start
    for answer in ("end", "im", "think"):  # short answers that also occur in the template markup
        ids, start = encode_response(tok, msgs, answer)
        assert tok.decode(ids[start:]).startswith(answer)
    odd = build_messages("Hi \ue000 there", "", wrap=False)  # a private-use char in the question
    ids, start = encode_response(tok, odd, "end")
    assert tok.decode(ids[start:]).startswith("end")
    with pytest.raises(ValueError):
        encode_response(tok, msgs, "  ")
    assert torch.tensor(ids).dim() == 1
