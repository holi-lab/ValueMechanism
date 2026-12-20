"""Top-activating excerpts, automated explanations and value-trait judging of value neurons
(§5.1, §6.3, App. A.4, App. M Tables 33-35).

    python scripts/13_neuron_contexts.py --model qwen2.5-7b --out_dir runs/qwen2.5-7b \
        --layers 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 --corpus openwebtext.jsonl --explain --judge
    # the original (archived) workflow: 128-token chunks, top-40 records, gpt-4.1 explainer
    python scripts/13_neuron_contexts.py ... --layers 14 --protocol archived

Neurons come from scripts/05 (<out_dir>/neurons/layers/layer_<l>.pt). For each value and group
(shared / intrinsic_unique / prompted_unique), the `--n_neurons` neurons with the largest
projection norm onto the value plane are selected jointly over all `--layers` and identified
as L<layer>-<index> (as in Tables 33-35). Corpus texts: jsonl field `text` / `response`
(OpenWebText in the paper).
--protocol paper (default, App. M): 50,000 random 64-token excerpts (one random window per
document, seeded by --seed), top-10 excerpts per neuron by max post-activation, all shown to
GPT-4o-mini. --protocol archived: consecutive 128-token chunks (first 100,000), top-40 records,
the explainer sees the train split (every 4th, 10 records), gpt-4.1-2025-04-14. Each setting
can be overridden by its flag. --judge labels every explanation with the original value-trait
judge and reports the identifiable-trait and value-related proportions per group, with Wilson
95% intervals (App. A.4). Both judge fields must be JSON booleans (up to 3 attempts);
proportions use valid judgments only and `coverage` reports their share. The explainer prompt
omits the neuron-explainer few-shot examples (see eval/neuron_contexts.py).
Output: <out_dir>/analysis/neuron_explanations_layer<l>[_<l2>...].json, with the protocol
settings, corpus seed and the selected (layer, neuron) pairs.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import torch

from value_mechanism.constants import NEURON_GROUPS, VALUES
from value_mechanism.eval import neuron_contexts as NC
from value_mechanism.eval.steer_utils import read_jsonl, write_json
from value_mechanism.models import load_model


def select(
    neurons: dict[int, dict], values: list[str], groups: list[str], n: int
) -> dict[tuple[str, str], list[tuple[int, int, float]]]:
    """{(value, group): [(layer, neuron, score)]}: top-n by projection norm over all layers."""
    chosen = {}
    for value in values:
        for g in groups:
            cand = [
                (layer, int(i), float(d[value]["score"][i]))
                for layer, d in neurons.items()
                for i in d[value][g]
            ]
            chosen[(value, g)] = sorted(cand, key=lambda c: -c[2])[:n]
    return chosen


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--model", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument(
        "--layers",
        "--layer",
        type=int,
        nargs="+",
        required=True,
        help="step-05 layers whose neurons are ranked jointly",
    )
    ap.add_argument("--corpus", nargs="+", required=True, help="jsonl files with a text field")
    ap.add_argument("--protocol", choices=list(NC.PROTOCOLS), default="paper")
    ap.add_argument("--seq_len", type=int, default=None, help="tokens per excerpt (paper 64)")
    ap.add_argument(
        "--max_sequences",
        type=int,
        default=None,
        help="excerpts scanned (paper 50,000; archived 100,000)",
    )
    ap.add_argument("--top_k", type=int, default=None, help="records kept per neuron (paper 10)")
    ap.add_argument("--explainer_model", default=None, help="paper: gpt-4o-mini")
    ap.add_argument("--values", nargs="+", default=VALUES)
    ap.add_argument("--groups", nargs="+", default=list(NEURON_GROUPS))
    ap.add_argument("--n_neurons", type=int, default=10)
    ap.add_argument("--explain", action="store_true")
    ap.add_argument("--judge", action="store_true", help="value-trait judge (needs --explain)")
    ap.add_argument("--judge_model", default=NC.JUDGE_MODEL)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0, help="corpus sampling seed")
    ap.add_argument("--dtype", default="bfloat16")
    args = ap.parse_args()
    if args.judge and not args.explain:
        ap.error("--judge requires --explain")
    proto = dict(NC.PROTOCOLS[args.protocol])
    for k, flag in (
        ("seq_len", "seq_len"),
        ("n_sequences", "max_sequences"),
        ("top_k", "top_k"),
        ("explainer_model", "explainer_model"),
    ):
        if getattr(args, flag) is not None:
            proto[k] = getattr(args, flag)

    neurons = {
        layer: torch.load(
            Path(args.out_dir) / "neurons" / "layers" / f"layer_{layer}.pt", weights_only=True
        )
        for layer in args.layers
    }
    chosen = select(neurons, args.values, args.groups, args.n_neurons)
    by_layer: dict[int, set[int]] = defaultdict(set)
    for picks in chosen.values():
        for layer, n, _ in picks:
            by_layer[layer].add(n)

    texts = [
        str(r.get("text") or r.get("response") or "") for p in args.corpus for r in read_jsonl(p)
    ]
    texts = [t for t in texts if t.strip()]
    model, tok = load_model(args.model, dtype=args.dtype)
    if proto["sampling"] == "random_excerpts":
        seqs = NC.sample_excerpts(tok, texts, proto["seq_len"], proto["n_sequences"], args.seed)
    else:
        import random

        random.Random(args.seed).shuffle(texts)
        seqs = NC.chunk_corpus(tok, texts, proto["seq_len"], proto["n_sequences"])
    if not seqs:
        raise SystemExit(
            f"no excerpts of {proto['seq_len']} tokens in the corpus; nothing to explain"
        )
    if len(seqs) < proto["n_sequences"]:
        print(f"WARNING: corpus gave only {len(seqs)} of {proto['n_sequences']} excerpts")
    print(
        f"{sum(map(len, by_layer.values()))} neurons in {len(by_layer)} layers, {len(seqs)} "
        f"sequences of {proto['seq_len']} tokens"
    )
    records = NC.top_activation_records(model, tok, seqs, by_layer, proto["top_k"], args.batch_size)

    out: dict = {
        "layers": args.layers,
        "protocol": args.protocol,
        "settings": proto,
        "corpus": args.corpus,
        "corpus_seed": args.seed,
        "n_sequences": len(seqs),
        "selected": {
            f"{v}/{g}": [f"L{layer}-{n}" for layer, n, _ in picks]
            for (v, g), picks in chosen.items()
        },
        "neurons": {},
        "judge_summary": {},
    }
    counts: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0, 0])  # ident, value, valid, total
    for (value, g), picks in chosen.items():
        rows = []
        for layer, n, score in picks:
            recs = records[layer, n]
            shown = NC.train_records(recs) if proto["explain_records"] == "train_split" else recs
            entry = {
                "id": f"L{layer}-{n}",
                "layer": layer,
                "neuron": n,
                "score": score,
                "records": shown,
            }
            if args.explain:
                entry["explanation"] = NC.explain_neuron(shown, proto["explainer_model"])
                if args.judge:
                    j = NC.judge_explanation(entry["explanation"], value, args.judge_model)
                    entry["judgment"] = j
                    c = counts[g]
                    if j["valid"]:
                        c[0] += j["identifiable_trait"]
                        c[1] += j["value_expression_related"]
                        c[2] += 1
                    c[3] += 1
                print(f"[{value}/{g}] L{layer}-{n}: {entry['explanation']}")
            rows.append(entry)
        out["neurons"].setdefault(value, {})[g] = rows
    for g, (ident, val, tot, n_all) in counts.items():  # proportions over valid judgments
        out["judge_summary"][g] = {
            "n": tot,
            "n_judged": n_all,
            "coverage": tot / n_all,
            "identifiable_trait": ident / tot if tot else None,
            "identifiable_ci95": NC.wilson_interval(ident, tot),
            "value_expression_related": val / tot if tot else None,
            "value_related_ci95": NC.wilson_interval(val, tot),
        }
        print(
            f"{g:18s} identifiable {ident}/{tot}  value-related {val}/{tot}  "
            f"(valid judgments {tot}/{n_all})"
        )
    name = "_".join(map(str, args.layers))
    write_json(Path(args.out_dir) / "analysis" / f"neuron_explanations_layer{name}.json", out)


if __name__ == "__main__":
    main()
