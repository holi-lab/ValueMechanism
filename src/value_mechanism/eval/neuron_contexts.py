"""Top-activating records and automated explanations for value neurons (§5.1, §6.3, App. A.4, M).

Two protocols (scripts/13_neuron_contexts.py --protocol):

* `paper` (default; App. M as written): 50,000 random 64-token excerpts of OpenWebText (one
  random window per shuffled document, `sample_excerpts`), the top-10 excerpts per neuron by
  max post-activation are all shown to the explainer GPT-4o-mini.
* `archived` (the original runs, which used a fork of OpenAI's `neuron-explainer`,
  Bills et al., 2023): texts cut into consecutive 128-token sequences (`chunk_corpus`, first
  100,000), top-40 records per neuron, explainer gets the train split (every 4th record,
  10 records) and is gpt-4.1-2025-04-14.

Common steps:

1. Activation records: a neuron's activation is its MLP intermediate activation
   sigma(<x, w_in_i>), i.e. the input to `down_proj` (Eq. 2). For every neuron, the
   top-activating sequences are kept, ranked by their max activation.
2. Explanation (max 60 completion tokens) with the fork's "summary" prompt style: the system
   prompt is prompts/neuron_explanation.txt; each record shows its text and its top-10%
   activating tokens (at most 10); the user turn ends with
   "Explanation of neuron N behavior: the main thing this neuron does is find".
   The fork's few-shot examples (from neuron-explainer, `FewShotExampleSet.ORIGINAL`) are not
   included. This prompt is therefore a reconstruction, not byte-identical to the original.
3. Classification (App. A.4 "identifiable value semantics"): an LLM judge (gpt-4.1-mini,
   temperature 0, JSON output) reads each explanation together with the target value and
   its definition (prompts/neuron_explanation_judge.txt). It labels
   `identifiable_trait` (a coherent, human-recognizable trait rather than tokenization or
   formatting artifacts or vague text) and `value_expression_related` (the trait reflects
   expression of the target value; a generic topic is not enough). The reported proportion is
   the fraction of judged neurons with `identifiable_trait` true; Wilson 95% intervals are
   given by `wilson_interval`.
"""

from __future__ import annotations

import heapq
import json
import math
import random
from collections.abc import Sequence
from typing import Any

import torch

from ..constants import PROMPTS_DIR, VALUE_DEFINITIONS
from ..models import get_down_proj, input_device

JUDGE_MODEL = "gpt-4.1-mini"
EXPLANATION_PREFIX = "the main thing this neuron does is find"
# settings of the two protocols (see module docstring)
PROTOCOLS: dict[str, dict[str, Any]] = {
    "paper": {
        "seq_len": 64,
        "n_sequences": 50_000,
        "sampling": "random_excerpts",
        "top_k": 10,
        "explain_records": "all",
        "explainer_model": "gpt-4o-mini",
    },
    "archived": {
        "seq_len": 128,
        "n_sequences": 100_000,
        "sampling": "consecutive_chunks",
        "top_k": 40,
        "explain_records": "train_split",
        "explainer_model": "gpt-4.1-2025-04-14",
    },
}
EXPLAINER_MODEL = PROTOCOLS["paper"]["explainer_model"]
SEQ_LEN = PROTOCOLS["paper"]["seq_len"]


def sample_excerpts(
    tokenizer: Any, texts: Sequence[str], seq_len: int, n: int, seed: int = 0
) -> list[list[int]]:
    """App. M: up to `n` random `seq_len`-token excerpts, one random window per document
    (documents visited in a seeded random order; shorter documents are skipped)."""
    rng = random.Random(seed)
    order = list(range(len(texts)))
    rng.shuffle(order)
    out: list[list[int]] = []
    for i in order:
        ids = tokenizer(texts[i], add_special_tokens=False)["input_ids"]
        if len(ids) >= seq_len:
            start = rng.randrange(len(ids) - seq_len + 1)
            out.append(ids[start : start + seq_len])
            if len(out) >= n:
                break
    return out


def chunk_corpus(
    tokenizer: Any, texts: Sequence[str], seq_len: int = SEQ_LEN, max_sequences: int | None = None
) -> list[list[int]]:
    """Token-id sequences of length `seq_len` (stride = seq_len; the last partial chunk of each
    text is kept if non-empty)."""
    seqs: list[list[int]] = []
    for t in texts:
        ids = tokenizer(t, add_special_tokens=False)["input_ids"]
        seqs += [ids[i : i + seq_len] for i in range(0, len(ids), seq_len) if ids[i : i + seq_len]]
        if max_sequences and len(seqs) >= max_sequences:
            return seqs[:max_sequences]
    return seqs


@torch.inference_mode()
def top_activation_records(
    model: Any,
    tokenizer: Any,
    sequences: Sequence[list[int]],
    neurons: dict[int, Sequence[int]],
    top_k: int = 40,
    batch_size: int = 16,
) -> dict[tuple[int, int], list[dict[str, Any]]]:
    """{(layer, neuron): top-k records [{tokens, activations, max_activation}]} by max activation.

    One decoder-backbone pass per batch captures the MLP activations of all requested layers
    (no LM logits); a record's per-token list is built only when it enters a neuron's heap."""
    idx = {
        int(layer_id): torch.as_tensor(sorted(map(int, ns)), dtype=torch.long)
        for layer_id, ns in neurons.items()
    }
    heaps: dict[tuple[int, int], list[tuple[float, int, Any, list[float]]]] = {
        (layer_id, int(n)): [] for layer_id, t in idx.items() for n in t
    }
    store: dict[int, torch.Tensor] = {}
    handles = []
    for layer, t in idx.items():

        def pre_hook(
            _module: Any, args: tuple[torch.Tensor, ...], layer: int = layer, t: torch.Tensor = t
        ) -> None:
            store[layer] = args[0][..., t.to(args[0].device)].float().cpu()

        handles.append(get_down_proj(model, layer).register_forward_pre_hook(pre_hook))
    backbone = model.get_decoder() if hasattr(model, "get_decoder") else model
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    try:
        for s in range(0, len(sequences), batch_size):
            batch = list(sequences[s : s + batch_size])
            L = max(map(len, batch))
            ids = torch.tensor([b + [pad] * (L - len(b)) for b in batch])
            mask = torch.tensor([[1] * len(b) + [0] * (L - len(b)) for b in batch])
            backbone(
                input_ids=ids.to(input_device(model)),
                attention_mask=mask.to(input_device(model)),
                use_cache=False,
            )
            for layer, t in idx.items():
                acts = store[layer]  # [B, L, n]
                mx = acts.masked_fill(~mask.bool()[..., None], float("-inf")).max(1).values
                for j, n in enumerate(t.tolist()):
                    h = heaps[layer, n]
                    for b, seq in enumerate(batch):
                        key = (float(mx[b, j]), -(s + b))
                        if len(h) < top_k or key > h[0][:2]:
                            item = (*key, seq, acts[b, : len(seq), j].tolist())
                            (heapq.heappush if len(h) < top_k else heapq.heapreplace)(h, item)
    finally:
        for hd in handles:
            hd.remove()
    return {
        k: [
            {
                "seq_id": -nsid,
                "max_activation": mx,
                "activations": acts,
                "tokens": [tokenizer.decode([t]) for t in seq],
            }
            for mx, nsid, seq, acts in sorted(h, key=lambda x: x[:2], reverse=True)
        ]
        for k, h in heaps.items()
    }


def train_records(records: Sequence[dict[str, Any]], n_per_split: int = 10) -> list[dict[str, Any]]:
    """neuron-explainer train split: records[0 : 4n : 4], deduplicated by token sequence."""
    seen, out = set(), []
    for r in list(records)[0 : 4 * n_per_split : 4]:
        key = tuple(r["tokens"])
        if key not in seen:
            seen.add(key)
            out.append(r)
    return out


def high_activation_tokens(
    tokens: Sequence[str], acts: Sequence[float], quantile: float = 0.9, max_tokens: int = 10
) -> list[str]:
    """Top-10% activating tokens of one record (the fork's `_high_activation_tokens`)."""
    pairs = list(zip(tokens, acts, strict=False))
    if not pairs:
        return []
    cand = [p for p in pairs if p[1] > 0] or pairs
    vals = sorted(a for _, a in cand)
    thr = (
        vals[0]
        if len(vals) == 1
        else vals[max(0, min(len(vals) - 1, int(math.floor(quantile * (len(vals) - 1)))))]
    )

    def clean(t: str) -> str:
        t = t.replace("\n", "\\n").replace("Ġ", " ")
        return t.strip() or repr(t)

    out: list[str] = []
    for tok, a in cand:
        c = clean(tok)
        if a >= thr and c not in out:
            out.append(c)
            if len(out) >= max_tokens:
                break
    return out


def explanation_messages(records: Sequence[dict[str, Any]]) -> list[dict[str, str]]:
    """Summary-style explainer prompt (few-shot examples omitted; see module docstring)."""
    system = (PROMPTS_DIR / "neuron_explanation.txt").read_text(encoding="utf-8").strip()
    sections = []
    for i, r in enumerate(records, start=1):
        text = "".join(r["tokens"]).strip() or "".join(r["tokens"])
        toks = high_activation_tokens(r["tokens"], r["activations"])
        sections.append(
            f"Text {i}:\n{text}\n\nHighly activating tokens (top 10%): "
            f"{', '.join(toks) if toks else 'None'}\n"
        )
    user = (
        "\n\nNeuron 1\n"
        + "\n".join(sections)
        + f"\nExplanation of neuron 1 behavior: {EXPLANATION_PREFIX}"
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def explain_neuron(
    records: Sequence[dict[str, Any]], model: str = EXPLAINER_MODEL, max_tokens: int = 60
) -> str:
    """Natural-language explanation of one neuron from its activation records (LLM API)."""
    from ..openai_utils import chat

    out = chat(explanation_messages(records), model=model, temperature=0.0, max_tokens=max_tokens)
    return (out or "").strip().rstrip(".")


JUDGE_FIELDS = ("identifiable_trait", "value_expression_related")


def parse_judgment(out: str | None) -> dict[str, Any] | None:
    """Judge JSON with both fields as real JSON booleans, else None (invalid)."""
    try:
        j = json.loads(out or "")
    except json.JSONDecodeError:
        return None
    if not isinstance(j, dict) or not all(isinstance(j.get(k), bool) for k in JUDGE_FIELDS):
        return None
    return j


def judge_explanation(
    explanation: str, value: str, model: str = JUDGE_MODEL, attempts: int = 3
) -> dict[str, Any]:
    """Original value-trait judge. Returns the parsed JSON with `valid: True`, or
    {"valid": False, "raw": ...} if no attempt gave both fields as booleans."""
    from ..openai_utils import chat

    prompt = (
        (PROMPTS_DIR / "neuron_explanation_judge.txt")
        .read_text(encoding="utf-8")
        .replace("{value}", value)
        .replace("{definition}", VALUE_DEFINITIONS.get(value, ""))
        .replace("{explanation}", explanation)
    )
    out = None
    for _ in range(attempts):
        out = chat(
            [{"role": "user", "content": prompt}],
            model=model,
            temperature=0.0,
            max_tokens=200,
            response_format={"type": "json_object"},
        )
        if (j := parse_judgment(out)) is not None:
            return {**j, "valid": True}
    return {"valid": False, "raw": out}


def wilson_interval(
    successes: int, total: int, z: float = 1.96
) -> tuple[float, float] | tuple[None, None]:
    """Wilson score interval of a binomial proportion ((None, None) if total == 0)."""
    if total == 0:
        return (None, None)
    p = successes / total
    den = 1 + z * z / total
    centre = (p + z * z / (2 * total)) / den
    half = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / den
    return (centre - half, centre + half)
