"""Logit-lens projection of value vectors (§6.2, Fig. 9, App. H).

Each (steering) vector v is passed through the model's final normalisation layer and the
unembedding matrix, logits = W_U · norm(v)  (original `apply_logit_lens`: `lm_head(model.norm(v))`
with the model's own RMSNorm weights). From the induced distribution p = softmax(logits) we
report the normalised entropy H(p) / log |V| (Fig. 9) and the top/bottom-25 tokens
(Tables 20-24). App. H.3 compares the top-50 logit-lens tokens with the most frequent
output words that steered and unsteered (base) responses share (Table 26), via overlap
frequency |L_lens ∩ L_out| / min(|L_lens|, |L_out|) and the overlap rank sum (Table 25).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import torch
from torch import nn


def final_norm(model: nn.Module) -> nn.Module:
    """The final norm applied before the LM head (Qwen/Llama/Gemma: `model.model.norm`)."""
    for path in ("model.norm", "model.language_model.norm", "transformer.ln_f"):
        obj: Any = model
        for attr in path.split("."):
            obj = getattr(obj, attr, None)
            if obj is None:
                break
        if isinstance(obj, nn.Module):
            return obj
    raise AttributeError("could not locate the final normalisation layer")


@torch.no_grad()
def vector_logits(model: Any, vectors: torch.Tensor) -> torch.Tensor:
    """[k, d] (or [d]) vectors -> [k, |V|] float32 logits = lm_head(final_norm(v))."""
    head = model.get_output_embeddings()
    v = vectors.unsqueeze(0) if vectors.dim() == 1 else vectors
    v = v.to(device=head.weight.device, dtype=head.weight.dtype)
    # No final-logit softcapping (Gemma-2), as in the original projection.
    logits: torch.Tensor = head(final_norm(model)(v))
    return logits.float().cpu()


def normalized_entropy(logits: torch.Tensor) -> torch.Tensor:
    """H(softmax(logits)) / log |V| along the last dimension (0 = one token, 1 = uniform)."""
    logp = torch.log_softmax(logits.double(), dim=-1)
    h = -(logp.exp() * logp).sum(-1)
    return (h / math.log(logits.shape[-1])).float()


def top_tokens(logits: torch.Tensor, tokenizer: Any, k: int = 25,
               largest: bool = True) -> list[tuple[str, float]]:
    """Top-k promoted (largest=True) or suppressed (largest=False) tokens for one vector."""
    vals, idx = torch.topk(logits if largest else -logits, k)
    vals = vals if largest else -vals
    return [(tokenizer.decode([int(i)]), float(v)) for i, v in zip(idx, vals, strict=False)]


def logit_lens_report(model: nn.Module, tokenizer: Any, vectors: dict[str, torch.Tensor],
                      k: int = 25) -> dict[str, dict[str, Any]]:
    """{name: {"normalized_entropy", "top", "bottom"}} for named [d] vectors."""
    names = list(vectors)
    logits = vector_logits(model, torch.stack([vectors[n].float() for n in names]))
    ent = normalized_entropy(logits)
    return {n: {"normalized_entropy": float(ent[i]),
                "top": top_tokens(logits[i], tokenizer, k, True),
                "bottom": top_tokens(logits[i], tokenizer, k, False)}
            for i, n in enumerate(names)}


# ---------------------------------------------------------------- App. H.3 overlap metrics
def overlap_frequency(lens_tokens: Sequence[str], output_tokens: Sequence[str]) -> float:
    """|L_lens ∩ L_out| / min(|L_lens|, |L_out|) over the two top-k lists (k = 50; App. H.3)."""
    a = {t.strip().lower() for t in lens_tokens}
    b = {t.strip().lower() for t in output_tokens}
    return len(a & b) / max(1, min(len(a), len(b)))


def overlap_rank_sum(lens_tokens: Sequence[str], output_tokens: Sequence[str]
                     ) -> dict[str, float]:
    """sum over shared tokens t of (r_lens(t) + r_out(t)) with 1-based ranks; lower = stronger
    alignment. Also returns the number of shared tokens and the average rank."""
    ra: dict[str, int] = {}
    for i, t in enumerate(lens_tokens):
        ra.setdefault(t.strip().lower(), i + 1)
    rb: dict[str, int] = {}
    for i, t in enumerate(output_tokens):
        rb.setdefault(t.strip().lower(), i + 1)
    shared = [t for t in ra if t in rb]
    rank_sum = float(sum(ra[t] + rb[t] for t in shared))
    return {"n_overlap": float(len(shared)), "rank_sum": rank_sum,
            "avg_rank": rank_sum / (2 * len(shared)) if shared else float("nan")}
