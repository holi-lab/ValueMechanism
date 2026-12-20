"""Assistant-token residual activation collection."""

from __future__ import annotations

import inspect
from collections import defaultdict
from collections.abc import Hashable, Iterable, Iterator, Sequence
from dataclasses import dataclass
from typing import Any

import torch
from tqdm import tqdm

from .generate import Messages, render_chat
from .models import input_device
from .records import ValueRecord
from .steering import transformer_layers
from .vectors import ActivationSample


def response_token_mask(
    attention_mask: torch.Tensor,
    prompt_lengths: Sequence[int],
    *,
    padding_side: str = "right",
) -> torch.Tensor:
    """Return a boolean mask selecting assistant response tokens only."""

    if attention_mask.ndim != 2:
        raise ValueError("attention_mask must have shape [batch, sequence]")
    if len(prompt_lengths) != attention_mask.shape[0]:
        raise ValueError("prompt_lengths must contain one entry per batch row")
    if padding_side not in {"left", "right"}:
        raise ValueError("padding_side must be 'left' or 'right'")
    output = torch.zeros_like(attention_mask, dtype=torch.bool)
    sequence_length = attention_mask.shape[1]
    for row, prompt_length in enumerate(prompt_lengths):
        valid = int(attention_mask[row].sum().item())
        if not 0 <= prompt_length <= valid:
            raise ValueError(
                f"prompt length {prompt_length} is outside valid token count {valid} for row {row}"
            )
        offset = sequence_length - valid if padding_side == "left" else 0
        output[row, offset + prompt_length : offset + valid] = True
    return output & attention_mask.bool()


def masked_token_mean(activations: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Average ``[batch, sequence, hidden]`` activations over each row's mask."""

    if activations.ndim != 3 or mask.shape != activations.shape[:2]:
        raise ValueError("activations and mask shapes must be [B, S, D] and [B, S]")
    counts = mask.sum(dim=1)
    if torch.any(counts == 0):
        rows = torch.nonzero(counts == 0, as_tuple=False).flatten().tolist()
        raise ValueError(f"response token mask is empty for batch rows {rows}")
    weights = mask.to(dtype=activations.dtype).unsqueeze(-1)
    return (activations * weights).sum(dim=1) / counts.to(activations.dtype).unsqueeze(-1)


def layerwise_response_means(
    hidden_states: Sequence[torch.Tensor],
    attention_mask: torch.Tensor,
    prompt_lengths: Sequence[int],
    *,
    padding_side: str = "right",
    includes_embedding_state: bool = True,
) -> torch.Tensor:
    """Return ``[batch, layer, hidden]`` residual means.

    This reducer does not undo final normalization. Use ``forward_response_means``
    to capture actual decoder-block outputs rather than HF's final hidden state.
    """

    states = hidden_states[1:] if includes_embedding_state else hidden_states
    if not states:
        raise ValueError("no transformer hidden states were supplied")
    mask = response_token_mask(attention_mask, prompt_lengths, padding_side=padding_side)
    # With an Accelerate device map, residual states may live on different
    # GPUs. Reduce each layer locally, then gather only the small means on CPU.
    means = [
        masked_token_mean(state, mask.to(state.device)).to(device="cpu", dtype=torch.float32)
        for state in states
    ]
    return torch.stack(means, dim=1)


@dataclass(frozen=True)
class TokenizedRecord:
    input_ids: list[int]
    prompt_length: int


def tokenize_record(tokenizer: Any, record: ValueRecord) -> TokenizedRecord:
    """Chat-format a completed record and locate the assistant response boundary."""

    base_messages: list[dict[str, str]] = []
    if record.system_prompt:
        base_messages.append({"role": "system", "content": record.system_prompt})
    base_messages.append({"role": "user", "content": record.question})
    full_messages = [*base_messages, {"role": "assistant", "content": record.response}]
    prompt_ids = tokenizer.apply_chat_template(
        base_messages,
        tokenize=True,
        add_generation_prompt=True,
    )
    full_ids = tokenizer.apply_chat_template(
        full_messages,
        tokenize=True,
        add_generation_prompt=False,
    )
    if isinstance(prompt_ids, torch.Tensor):
        prompt_ids = prompt_ids.flatten().tolist()
    if isinstance(full_ids, torch.Tensor):
        full_ids = full_ids.flatten().tolist()
    if len(full_ids) <= len(prompt_ids):
        raise ValueError(
            f"record {record.id} has no assistant response tokens after chat formatting"
        )
    if full_ids[: len(prompt_ids)] != prompt_ids:
        raise ValueError("chat template does not preserve the assistant-prefix token boundary")
    return TokenizedRecord(list(full_ids), len(prompt_ids))


def forward_response_means(
    model: Any,
    *,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    prompt_lengths: Sequence[int],
    padding_side: str = "right",
) -> torch.Tensor:
    """Run one HF batch and return CPU float32 response-token residual means."""

    mask = response_token_mask(attention_mask, prompt_lengths, padding_side=padding_side)
    return _capture_means(
        model, input_ids, attention_mask, mask, range(len(transformer_layers(model)))
    )


def _capture_means(
    model: Any,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    mask: torch.Tensor,
    layer_ids: Sequence[int],
    *,
    allow_empty: bool = False,
    decoder_only: bool = False,
) -> torch.Tensor:
    """Capture post-block residuals once. Truncated paper rows keep a NaN sentinel."""
    blocks = transformer_layers(model)
    counts = mask.sum(1, keepdim=True).float().cpu()
    if not allow_empty and (counts == 0).any():
        raise ValueError("response token mask is empty")
    means: dict[int, torch.Tensor] = {}
    handles = []
    try:
        for index in layer_ids:

            def collect(
                _module: Any, _inputs: Any, output: Any, *, layer_index: int = index
            ) -> None:
                hidden = output if torch.is_tensor(output) else output[0]
                weights = mask.to(hidden.device).unsqueeze(-1)
                means[layer_index] = (hidden.float() * weights).sum(1).cpu() / counts

            handles.append(blocks[index].register_forward_hook(collect))
        with torch.inference_mode():
            # The record CLI preserves the model's forward wrapper. The paper
            # extractor can call the decoder directly and skip the LM head.
            backbone = (
                model.get_decoder() if decoder_only and hasattr(model, "get_decoder") else model
            )
            opts = (
                {"logits_to_keep": 1}
                if "logits_to_keep" in inspect.signature(backbone.forward).parameters
                else {}
            )
            backbone(input_ids=input_ids, attention_mask=attention_mask, use_cache=False, **opts)
    finally:
        for handle in handles:
            handle.remove()
    if len(means) != len(set(layer_ids)):
        raise ValueError("not all decoder blocks produced residual outputs")
    return torch.stack([means[index] for index in layer_ids], dim=1)


def activation_samples_from_records(
    model: Any,
    tokenizer: Any,
    records: Iterable[ValueRecord],
    *,
    batch_size: int = 4,
) -> Iterator[ActivationSample]:
    """Yield labeled response-token means without retaining all activations."""

    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    batch: list[ValueRecord] = []
    for record in records:
        batch.append(record)
        if len(batch) == batch_size:
            yield from _activation_batch(model, tokenizer, batch)
            batch.clear()
    if batch:
        yield from _activation_batch(model, tokenizer, batch)


def _activation_batch(
    model: Any, tokenizer: Any, records: Sequence[ValueRecord]
) -> Iterator[ActivationSample]:
    tokenized = [tokenize_record(tokenizer, record) for record in records]
    maximum = max(len(item.input_ids) for item in tokenized)
    context_limit = getattr(getattr(model, "config", None), "max_position_embeddings", None)
    if context_limit is not None and maximum > context_limit:
        raise ValueError(
            f"Extraction input has {maximum} tokens, exceeds {context_limit}; not truncated"
        )
    pad_token_id = tokenizer.pad_token_id
    if pad_token_id is None:
        pad_token_id = tokenizer.eos_token_id
    if pad_token_id is None:
        raise ValueError("tokenizer must define a pad or EOS token")
    input_ids = torch.full((len(records), maximum), int(pad_token_id), dtype=torch.long)
    attention_mask = torch.zeros_like(input_ids)
    for row, item in enumerate(tokenized):
        length = len(item.input_ids)
        input_ids[row, :length] = torch.tensor(item.input_ids, dtype=torch.long)
        attention_mask[row, :length] = 1
    embedding_device = model.get_input_embeddings().weight.device
    input_ids = input_ids.to(embedding_device)
    attention_mask = attention_mask.to(embedding_device)
    means = forward_response_means(
        model,
        input_ids=input_ids,
        attention_mask=attention_mask,
        prompt_lengths=[item.prompt_length for item in tokenized],
    ).numpy()
    for record, activation in zip(records, means, strict=True):
        polarity = record.polarity
        if polarity is None:
            raise ValueError(f"record {record.id} has no mapped judge label")
        yield ActivationSample(
            value=record.value,
            condition=record.condition,
            polarity=polarity,
            activations=activation,
        )


def encode_response(
    tokenizer: Any, messages: Messages, response: str, max_length: int | None = None
) -> tuple[list[int], int]:
    """Token ids of prompt+response and the index where the response starts."""
    prompt = render_chat(tokenizer, messages, add_generation_prompt=True)
    full = render_chat(
        tokenizer,
        [*messages, {"role": "assistant", "content": response}],
        add_generation_prompt=False,
    )
    if not response.strip():
        raise ValueError("empty response")
    prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    full_ids = tokenizer(full, add_special_tokens=False)["input_ids"]
    start = len(prompt_ids)
    # where the template puts the content: render a placeholder instead of the response, so the
    # lookup never searches the template suffix (e.g. a short answer "end" inside "<|im_end|>")
    marker = next(chr(c) for c in range(0xE000, 0xF900) if chr(c) not in full)  # absent elsewhere
    probe = render_chat(
        tokenizer,
        [*messages, {"role": "assistant", "content": marker}],
        add_generation_prompt=False,
    )
    pos = probe.rfind(marker)  # the final assistant payload
    if pos > len(prompt) and probe[:pos] == full[:pos]:  # markup (e.g. Qwen3's think block)
        offsets = tokenizer(full, add_special_tokens=False, return_offsets_mapping=True)[
            "offset_mapping"
        ]
        start = max(start, next(i for i, (_, end) in enumerate(offsets) if end > pos))
    if max_length is not None:
        full_ids = full_ids[:max_length]
    return full_ids, min(start, len(full_ids))


@torch.inference_mode()
def response_mean_activations(
    model: Any,
    tokenizer: Any,
    conversations: Sequence[tuple[Messages, str]],
    layers: Sequence[int] | None = None,
    batch_size: int = 8,
    max_length: int | None = None,
    progress: bool = False,
) -> torch.Tensor:
    """Mean residual activation over response tokens for each (messages, response).

    Returns float32 CPU tensor [N, n_selected_layers, d_model] (all layers by default).
    Rows with no response tokens are NaN.
    """
    blocks = transformer_layers(model)
    layer_ids = list(range(len(blocks))) if layers is None else list(layers)
    pad_id = (
        tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    )
    results: list[torch.Tensor] = []
    starts = range(0, len(conversations), batch_size)
    for start in tqdm(starts, disable=not progress, desc="activations"):
        chunk = conversations[start : start + batch_size]
        encoded = [encode_response(tokenizer, m, r, max_length) for m, r in chunk]
        width = max(len(ids) for ids, _ in encoded)
        input_ids = torch.full((len(chunk), width), pad_id, dtype=torch.long)
        attn = torch.zeros((len(chunk), width), dtype=torch.long)
        mask = torch.zeros((len(chunk), width), dtype=torch.bool)
        for i, (ids, resp_start) in enumerate(encoded):  # right padding
            input_ids[i, : len(ids)] = torch.tensor(ids)
            attn[i, : len(ids)] = 1
            mask[i, resp_start : len(ids)] = True
        dev = input_device(model)
        results.append(
            _capture_means(
                model,
                input_ids.to(dev),
                attn.to(dev),
                mask,
                layer_ids,
                allow_empty=True,
                decoder_only=True,
            )
        )
    return torch.cat(results, 0) if results else torch.empty(0)


class MeanAccumulator:
    """Running sums of token-averaged activations per group key (e.g. (value, expressed))."""

    def __init__(self) -> None:
        self.sums: dict[Hashable, torch.Tensor] = {}
        self.counts: dict[Hashable, int] = defaultdict(int)

    def add(self, key: Hashable, acts: torch.Tensor) -> None:
        """Add one [n_layers, d] row (or a batch [B, n_layers, d]) to group `key`."""
        acts = acts.double()
        if acts.dim() == 2:
            acts = acts.unsqueeze(0)
        acts = acts[~torch.isnan(acts).flatten(1).any(1)]
        if len(acts) == 0:
            return
        s = acts.sum(0)
        self.sums[key] = self.sums[key] + s if key in self.sums else s
        self.counts[key] += len(acts)

    def mean(self, key: Hashable) -> torch.Tensor:
        return (self.sums[key] / self.counts[key]).float()

    def state_dict(self) -> dict[str, Any]:
        return {"sums": self.sums, "counts": dict(self.counts)}

    @classmethod
    def from_state_dict(cls, state: dict[str, Any]) -> MeanAccumulator:
        acc = cls()
        acc.sums = dict(state["sums"])
        acc.counts = defaultdict(int, state["counts"])
        return acc
