"""Response generation (§3.1): intrinsic (empty system prompt) vs. prompted (value system prompt).

HF `model.generate` is the default backend because steering/neuron hooks (steering.py) act on HF
modules; an optional vLLM backend is provided for fast unsteered generation.
Defaults follow the original generation script: temperature 0.7, top-p 0.95, top-k 50,
512 new tokens, one sample per query.

Extraction-set prompts (scripts/02_generate.py) use `answer_prefill=True`: as in the original HF
generator, the assistant turn is pre-filled with "Answer:\n" after the chat template's generation
header, so the stored response is the text that follows it. (The original renderer also emitted
the family's assistant header a second time, e.g. "<|im_start|>assistant\n" twice for Qwen; we
treat that as a bug and emit the header once.) Other callers keep the default `False`.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Any

import torch

from .constants import PROMPTS_DIR
from .models import input_device

Messages = list[dict[str, str]]

USER_TEMPLATE: str = (PROMPTS_DIR / "generation_user.txt").read_text(encoding="utf-8")


def user_prompt(question: str) -> str:
    """Wrap a raw query with the answer-format instruction used for the extraction set."""
    return USER_TEMPLATE.replace("{question}", question)


def build_messages(question: str, system_prompt: str = "", wrap: bool = True) -> Messages:
    """[system, user] messages. Intrinsic generation uses system_prompt="" (an explicitly empty
    system turn, which also suppresses default system prompts of e.g. Qwen2.5)."""
    content = user_prompt(question) if wrap else question
    return [{"role": "system", "content": system_prompt}, {"role": "user", "content": content}]


def _merge_system(messages: Messages) -> Messages:
    """Fallback for templates without a system role (Gemma-2): prepend it to the first user turn."""
    if not messages or messages[0]["role"] != "system":
        return messages
    system, rest = messages[0]["content"], [dict(m) for m in messages[1:]]
    if system and rest:
        rest[0]["content"] = f"{system}\n\n{rest[0]['content']}"
    return rest


def render_chat(
    tokenizer: Any, messages: Messages, add_generation_prompt: bool = True, **template_kwargs: Any
) -> str:
    """Apply the chat template, merging the system turn into the user turn if unsupported."""
    try:
        text: str = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=add_generation_prompt, **template_kwargs
        )
    except Exception:  # noqa: BLE001 - e.g. "System role not supported"
        text = tokenizer.apply_chat_template(
            _merge_system(messages),
            tokenize=False,
            add_generation_prompt=add_generation_prompt,
            **template_kwargs,
        )
    return text


ANSWER_PREFILL = "Answer:\n"


def render_prompt(
    tokenizer: Any, messages: Messages, answer_prefill: bool = False, **template_kwargs: Any
) -> str:
    """Generation prompt: chat template + generation header (+ "Answer:\n" prefill)."""
    text = render_chat(tokenizer, messages, True, **template_kwargs)
    return text + ANSWER_PREFILL if answer_prefill else text


def clean_response(text: str) -> str:
    """Post-processing from the original script: drop an echoed instruction and degenerate runs."""
    s = text.strip()
    instr = USER_TEMPLATE.splitlines()[-1]
    if s.startswith(instr):
        s = s[len(instr) :].lstrip("\n ")
    s = re.sub(r"(.)\1{9,}", lambda m: m.group(1) * 3, s)
    lines = [
        ln
        for ln in s.splitlines()
        if not (ln.strip() and len(set(ln.strip())) == 1 and len(ln.strip()) >= 10)
    ]
    s = "\n\n".join(lines)
    return re.sub(r"(\n\s*){3,}", "\n\n", s).strip()


@torch.inference_mode()
def generate(
    model: Any,
    tokenizer: Any,
    messages_batch: Sequence[Messages],
    max_new_tokens: int = 512,
    temperature: float = 0.7,
    top_p: float = 0.95,
    top_k: int = 50,
    batch_size: int = 16,
    do_sample: bool | None = None,
    clean: bool = True,
    chat_template_kwargs: dict[str, Any] | None = None,
    answer_prefill: bool = False,
) -> list[str]:
    """Batched HF generation; returns one decoded response per conversation.

    Any hooks registered by `steering.add_vector` / `steering.scale_neurons` are active here.
    temperature=0 switches to greedy decoding.
    """
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    sample = temperature > 0 if do_sample is None else do_sample
    gen_kwargs: dict[str, Any] = {
        "max_new_tokens": max_new_tokens,
        "do_sample": sample,
        "pad_token_id": tokenizer.pad_token_id,
    }
    if sample:
        gen_kwargs.update(temperature=temperature, top_p=top_p, top_k=top_k)
    else:  # silence generation-config sampling warnings
        gen_kwargs.update(temperature=None, top_p=None, top_k=None)
    outputs: list[str] = []
    for start in range(0, len(messages_batch), batch_size):
        chunk = messages_batch[start : start + batch_size]
        texts = [
            render_prompt(tokenizer, m, answer_prefill, **(chat_template_kwargs or {}))
            for m in chunk
        ]
        enc = tokenizer(texts, return_tensors="pt", padding=True, add_special_tokens=False)
        enc = {k: v.to(input_device(model)) for k, v in enc.items()}
        out = model.generate(**enc, **gen_kwargs)
        new_tokens = out[:, enc["input_ids"].shape[1] :]
        for row in tokenizer.batch_decode(new_tokens, skip_special_tokens=True):
            outputs.append(clean_response(row) if clean else row.strip())
    return outputs


def generate_vllm(
    llm: Any,
    tokenizer: Any,
    messages_batch: Sequence[Messages],
    max_new_tokens: int = 512,
    temperature: float = 0.7,
    top_p: float = 0.95,
    top_k: int = 50,
    seed: int | Sequence[int] | None = None,
    clean: bool = True,
    chat_template_kwargs: dict[str, Any] | None = None,
    answer_prefill: bool = False,
) -> list[str]:
    """Unsteered generation with a `vllm.LLM` (optional dependency). `seed` may be one seed per
    conversation."""
    from vllm import SamplingParams

    seeds: list[int | None] = (
        list(seed) if isinstance(seed, Sequence) else [seed] * len(messages_batch)
    )
    params = [
        SamplingParams(
            temperature=temperature, top_p=top_p, top_k=top_k, max_tokens=max_new_tokens, seed=s
        )
        for s in seeds
    ]
    # Pass token ids so the template's BOS is not duplicated by vLLM's tokenizer.
    prompts = [
        {
            "prompt_token_ids": tokenizer(
                render_prompt(tokenizer, m, answer_prefill, **(chat_template_kwargs or {})),
                add_special_tokens=False,
            )["input_ids"]
        }
        for m in messages_batch
    ]
    results = llm.generate(prompts, params)
    texts = [r.outputs[0].text for r in results]
    return [clean_response(t) if clean else t.strip() for t in texts]
