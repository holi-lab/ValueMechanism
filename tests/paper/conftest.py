"""Tiny random HF models and a character-level fake tokenizer for CPU tests."""

from __future__ import annotations

import pytest
import torch

VOCAB = 128


def _tiny_configs():
    from transformers import Gemma2Config, LlamaConfig, Qwen2Config

    common = dict(vocab_size=VOCAB, hidden_size=32, intermediate_size=64, num_hidden_layers=3,
                  num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=256)
    cfgs = {
        "llama": LlamaConfig(**common),
        "qwen2": Qwen2Config(**common),
        "gemma2": Gemma2Config(**common, head_dim=8),
    }
    try:
        from transformers import Qwen3Config

        cfgs["qwen3"] = Qwen3Config(**common, head_dim=8)
    except ImportError:
        pass
    return cfgs


ARCHS = list(_tiny_configs())


@pytest.fixture(params=ARCHS)
def tiny_model(request):
    from transformers import AutoModelForCausalLM

    torch.manual_seed(0)
    cfg = _tiny_configs()[request.param]
    cfg._attn_implementation = "eager"
    model = AutoModelForCausalLM.from_config(cfg).eval()
    return model


class FakeTokenizer:
    """Char-level tokenizer with a simple chat template (prompt is a prefix of prompt+response)."""

    pad_token_id = 0
    eos_token_id = 1
    pad_token = "<pad>"
    eos_token = "<eos>"
    padding_side = "left"

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False, **_):
        text = "".join(f"<{m['role']}>{m['content']}</>" for m in messages)
        return text + ("<assistant>" if add_generation_prompt else "")

    def encode_text(self, text):
        return [2 + (ord(c) % (VOCAB - 2)) for c in text]

    def __call__(self, text, return_tensors=None, padding=False, add_special_tokens=True):
        if isinstance(text, str):
            return {"input_ids": self.encode_text(text)}
        ids = [self.encode_text(t) for t in text]
        width = max(map(len, ids))
        input_ids = torch.full((len(ids), width), self.pad_token_id)
        attn = torch.zeros((len(ids), width), dtype=torch.long)
        for i, row in enumerate(ids):
            input_ids[i, width - len(row):] = torch.tensor(row)
            attn[i, width - len(row):] = 1
        return {"input_ids": input_ids, "attention_mask": attn}

    def batch_decode(self, rows, skip_special_tokens=True):
        return ["".join(chr(65 + int(t) % 26) for t in row) for row in rows]


@pytest.fixture
def fake_tokenizer():
    return FakeTokenizer()

@pytest.fixture
def require_data():
    """Skip archive-specific assertions until the external dataset is installed."""
    from value_mechanism.constants import DATA_DIR

    def check(*paths):
        missing = [str(path) for path in paths if not (DATA_DIR / path).is_file()]
        if missing:
            pytest.skip("External dataset required: " + ", ".join(missing))
    return check
