"""Logit-lens vocabulary analysis of value vectors (§6.2, Fig. 9, App. H Tables 20-26).

    python scripts/12_logit_lens.py --model qwen2.5-7b --out_dir runs/qwen2.5-7b --layer 27
    # App. H.3: compare with the most frequent words of steered outputs (script 08)
    python scripts/12_logit_lens.py --model qwen2.5-7b --out_dir runs/qwen2.5-7b --layer 27 \
        --outputs_dir runs/qwen2.5-7b/steer_dilemmas/en

For each value and steering setting (intrinsic, prompted, intrinsic_orthogonal,
prompted_orthogonal; G.5 adds any extra vector file via --extra name=path) the layer vector is
mapped to logits = W_U · final_norm(v). Reports the normalised entropy of softmax(logits)
(Fig. 9; G.5 reports 0.313 intrinsic / 0.141 prompted / 0.159 implicit on average), the
top/bottom-25 tokens, and with --outputs_dir the overlap frequency / rank sum between the
top-50 logit-lens tokens and the top-50 output words shared by steered and base responses
(Tables 25-26; needs <outputs_dir>/base.jsonl and manifest.json from script 08, whose values,
item ids and setting directories are used). The per-value common-word lists (Table 26) are saved
as overlap.<setting>.common_words; --coef optionally asserts the strength of the manifest's run.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from value_mechanism.constants import VALUES
from value_mechanism.eval import diversity as D
from value_mechanism.eval.logit_lens import (
    logit_lens_report,
    overlap_frequency,
    overlap_rank_sum,
    top_tokens,
    vector_logits,
)
from value_mechanism.eval.steer_utils import check_ids, read_jsonl, read_manifest, write_json
from value_mechanism.models import load_model
from value_mechanism.vectors import load_vectors, steering_directions

SETTINGS = ("intrinsic", "prompted", "intrinsic_orthogonal", "prompted_orthogonal")


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--model", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--vectors", default=None, help="default: <out_dir>/vectors.safetensors")
    ap.add_argument(
        "--layer", type=int, default=None, help="default: last layer (27 for Qwen2.5-7B)"
    )
    ap.add_argument(
        "--extra",
        action="append",
        default=[],
        help="name=vectors.safetensors; uses its 'prompted' vectors (e.g. implicit, G.5)",
    )
    ap.add_argument("--top_k", type=int, default=25)
    ap.add_argument(
        "--outputs_dir", default=None, help="script 08 output dir, e.g. <run>/steer_dilemmas/en"
    )
    ap.add_argument(
        "--coef",
        type=float,
        default=None,
        help="optional check: abort unless the manifest's vector settings were run at "
        "this alpha (script 08 --coef)",
    )
    ap.add_argument("--overlap_k", type=int, default=50)
    ap.add_argument("--dtype", default="bfloat16")
    args = ap.parse_args()

    model, tok = load_model(args.model, dtype=args.dtype)
    vectors = load_vectors(args.vectors or Path(args.out_dir) / "vectors.safetensors")
    extras = {k: load_vectors(p) for k, p in (e.split("=", 1) for e in args.extra)}
    n_layers = next(iter(vectors.values()))["intrinsic"].shape[0]
    layer = n_layers - 1 if args.layer is None else args.layer

    report: dict = {"layer": layer, "per_value": {}, "mean_normalized_entropy": {}}
    for value in VALUES:
        dirs = steering_directions(vectors[value]["intrinsic"], vectors[value]["prompted"])
        named = {s: dirs[s][layer] for s in SETTINGS}
        named.update({k: ex[value]["prompted"][layer] for k, ex in extras.items()})
        report["per_value"][value] = logit_lens_report(model, tok, named, args.top_k)
    names = list(report["per_value"][VALUES[0]])
    for s in names:
        ent = [report["per_value"][v][s]["normalized_entropy"] for v in VALUES]
        report["mean_normalized_entropy"][s] = float(np.mean(ent))
        print(
            f"{s:24s} mean normalized entropy {np.mean(ent):.3f}  "
            + " ".join(f"{v[:4]}={e:.3f}" for v, e in zip(VALUES, ent, strict=False))
        )

    if args.outputs_dir:
        from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

        out_root = Path(args.outputs_dir)
        man = read_manifest(out_root)
        base_path = out_root / "base.jsonl"
        if not base_path.exists():
            raise SystemExit(f"{base_path} (unsteered responses from script 08) is required")
        base_rows = read_jsonl(base_path)
        check_ids(base_rows, [i for v in man["values"] for i in man["item_ids"][v]], str(base_path))
        base_by_value: dict[str, list[str]] = {}
        for value in man["values"]:
            sub = [r for r in base_rows if r["value"] == value]
            check_ids(sub, man["item_ids"][value], f"{base_path} [{value}]")
            base_by_value[value] = [r["response"] for r in sub]
        overlap: dict = {}
        for s in SETTINGS:
            if s not in man["settings"]:
                continue
            if args.coef is not None and man["settings"][s] != f"{s}_alpha{args.coef}":
                ap.error(
                    f"{out_root}/manifest.json records {man['settings'][s]} for {s}, not "
                    f"alpha={args.coef}: rerun script 08 with --coef {args.coef}"
                )
            freq, ranks, words = [], [], {}
            for value in man["values"]:
                f = out_root / man["settings"][s] / f"{value}.jsonl"
                if not f.exists():
                    raise SystemExit(f"{f} listed in the manifest but missing: rerun script 08")
                rows = read_jsonl(f)
                check_ids(rows, man["item_ids"][value], str(f))
                out_words = D.shared_top_words(
                    base_by_value[value],
                    [r["response"] for r in rows],
                    args.overlap_k,
                    ENGLISH_STOP_WORDS,
                )
                vec = steering_directions(vectors[value]["intrinsic"], vectors[value]["prompted"])[
                    s
                ][layer]
                lens = [t for t, _ in top_tokens(vector_logits(model, vec)[0], tok, args.overlap_k)]
                freq.append(overlap_frequency(lens, out_words))
                ranks.append(overlap_rank_sum(lens, out_words))
                words[value] = list(out_words)
            overlap[s] = {
                "overlap_frequency": float(np.mean(freq)),
                "rank_sum": float(np.mean([r["rank_sum"] for r in ranks])),
                "avg_rank": float(np.nanmean([r["avg_rank"] for r in ranks])),
                "directory": man["settings"][s],
                "common_words": words,
            }
            print(
                f"{s:24s} overlap {overlap[s]['overlap_frequency']:.3f}  "
                f"rank-sum {overlap[s]['rank_sum']:.1f}"
            )
        report["overlap"] = overlap
    write_json(Path(args.out_dir) / "analysis" / f"logit_lens_layer{layer}.json", report)


if __name__ == "__main__":
    main()
