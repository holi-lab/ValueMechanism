"""Steering on the situational-dilemma dataset (§4.3, Fig. 6, App. F.3 Figs. 27-41).

    python scripts/08_steer_dilemmas.py --model qwen2.5-7b --out_dir runs/qwen2.5-7b
    python scripts/08_steer_dilemmas.py --model qwen2.5-7b \
        --out_dir runs/qwen2.5-7b --languages zh ko fr es   # F.3.1
    python scripts/08_steer_dilemmas.py --model qwen2.5-7b --out_dir runs/qwen2.5-7b \
        --settings neuron_shared neuron_intrinsic_unique neuron_prompted_unique     # Figs. 30-32

For each target value, the value's dilemmas (<= --n_per_value, default all ~297) are answered
with the value's vector/neurons applied (greedy, 320 new tokens, empty system prompt) and each
response is compared with the unsteered response by GPT-4o-mini in both A/B orders. Reported:
win / tie / lose ratios per value and averaged over values (Fig. 6 bars), the mean
order-averaged win rate, and coverage (expected / matched-with-base / judged). Generations are
cached under a fingerprint of the full configuration; failed judgments are not cached and are
retried on the next run; a value with zero judged pairs aborts the run. <out>/<lang>/manifest.json
lists the values, item ids and setting directories of the current run (scripts 11-12 read it);
a run with other items or another --coef / --beta starts a new manifest.
Non-English data must first be built with `python -m value_mechanism.eval.dilemmas translate`.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from value_mechanism.constants import VALUES
from value_mechanism.eval import dilemmas
from value_mechanism.eval.steer_utils import (
    NEURON_SETTINGS,
    VECTOR_SETTINGS,
    cached,
    intervention,
    invalidate_manifest,
    judged,
    load_run,
    neuron_fingerprint,
    neuron_layer,
    neuron_mode,
    select_neurons,
    update_manifest,
    vector_layer,
    write_json,
)


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--model", required=True, help="models.yaml key or HF id")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--vectors", default=None, help="default: <out_dir>/vectors.safetensors")
    ap.add_argument(
        "--settings",
        nargs="+",
        default=list(VECTOR_SETTINGS),
        choices=list(VECTOR_SETTINGS) + list(NEURON_SETTINGS),
    )
    ap.add_argument("--languages", nargs="+", default=["en"], choices=list(dilemmas.LANGUAGES))
    ap.add_argument("--values", nargs="+", default=VALUES)
    ap.add_argument(
        "--n_per_value", type=int, default=None, help="default: all (300 in the original)"
    )
    ap.add_argument("--coef", type=float, default=None, help="alpha (default: models.yaml)")
    ap.add_argument("--beta", type=float, default=None, help="neuron scale (default: models.yaml)")
    ap.add_argument("--max_new_tokens", type=int, default=320)
    ap.add_argument("--judge_model", default=dilemmas.JUDGE_MODEL)
    ap.add_argument("--judge_workers", type=int, default=64)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    out = Path(args.out_dir) / "steer_dilemmas"
    vec_path = args.vectors or Path(args.out_dir) / "vectors.safetensors"
    model, tok, cfg, vectors = load_run(args.model, vec_path, args.dtype)
    if vectors is None:
        raise FileNotFoundError(f"value vectors not found: {vec_path} (run scripts/04)")
    coef = args.coef if args.coef is not None else float(cfg["steering"]["coef"])
    beta = args.beta if args.beta is not None else (cfg.get("neurons") or {}).get("beta")
    run_key = {
        "model": cfg.get("hf_id"),
        "vectors": cfg.get("vectors_sha"),
        "dtype": args.dtype,
        "max_new_tokens": args.max_new_tokens,
    }
    # projection layer per (value, group) from the resolver shared with scripts 07 and 09
    proj = {
        (v, s): neuron_layer(cfg, v, s[len("neuron_") :], neuron_mode(beta), "dilemmas")
        for v in args.values
        for s in args.settings
        if s in NEURON_SETTINGS
    }
    neurons = {
        (v, layer_id): select_neurons(model, vectors, v, layer_id)
        for v, layer_id in set((v, layer_id) for (v, _), layer_id in proj.items())
    }

    def layer_map() -> dict:
        """Resolved intervention layers of every setting (part of the manifest identity)."""
        out_map: dict = {
            s: {v: vector_layer(cfg, v, s) for v in args.values} for s in VECTOR_SETTINGS
        }
        for s in NEURON_SETTINGS:
            try:
                out_map[s] = {
                    v: neuron_layer(cfg, v, s[len("neuron_") :], neuron_mode(beta), "dilemmas")
                    for v in args.values
                }
            except (KeyError, TypeError, ValueError):  # no neuron config for this model
                out_map[s] = None
        return out_map

    formats, judge_template = dilemmas.load_answer_formats(), dilemmas.load_judge_template()

    def gen(rows: list[dict]) -> list[dict]:
        return dilemmas.run_dilemmas(model, tok, rows, args.max_new_tokens, args.batch_size)

    summary: dict = {"model": cfg.get("hf_id"), "coef": coef, "beta": beta, "results": {}}
    for lang in args.languages:
        rows = dilemmas.load_dilemmas(lang, args.values, args.n_per_value)

        def ids(rs):
            return [
                (
                    r["id"],
                    r["value"],
                    dilemmas.build_dilemma_prompt(
                        r["situation"], r["question"], r["language"], formats
                    ),
                )
                for r in rs
            ]

        base_key = {**run_key, "setting": "base", "items": ids(rows)}
        # the manifest identifies a run by its rendered items, intervention strengths and layer
        # map, so settings run with different alpha / beta / layers are never paired (11-12)
        man_key = {**base_key, "coef": coef, "beta": beta, "layers": layer_map()}
        invalidate_manifest(out / lang, man_key)
        base = cached(
            out / lang / "base.jsonl", lambda rows=rows: gen(rows), base_key, args.overwrite
        )
        item_ids = {v: [r["id"] for r in rows if r["value"] == v] for v in args.values}
        for setting in args.settings:
            tag = f"beta{beta}" if setting in NEURON_SETTINGS else f"alpha{coef}"
            judged_all: list[dict] = []
            coverage: dict[str, dict] = {}
            for value in args.values:
                sub = [r for r in rows if r["value"] == value]
                if setting in NEURON_SETTINGS:
                    skey = {
                        "beta": beta,
                        "proj_layer": proj[value, setting],
                        "neurons": neuron_fingerprint(neurons[value, proj[value, setting]]),
                    }
                else:
                    skey = {"coef": coef, "layer": vector_layer(cfg, value, setting)}
                key = {**run_key, **skey, "setting": setting, "value": value, "items": ids(sub)}
                path = out / lang / f"{setting}_{tag}" / f"{value}.jsonl"

                def generate_steered(v=value, s=setting, sub=sub) -> list[dict]:
                    p = proj.get((v, s))
                    with intervention(
                        model,
                        cfg,
                        vectors,
                        v,
                        s,
                        coef=coef,
                        beta=beta,
                        layer=p,
                        neurons=neurons.get((v, p)),
                    ):
                        return gen(sub)

                steered = cached(path, generate_steered, key, args.overwrite)
                res = judged(
                    path.with_name(f"{value}_judged.jsonl"),
                    steered,
                    lambda todo, base=base: dilemmas.judge_pairs(
                        todo, base, args.judge_model, args.judge_workers
                    ),
                    {
                        **key,
                        "base": [b["response"] for b in base],
                        "judge": args.judge_model,
                        "judge_template": judge_template,
                    },
                    ("id", "language"),
                    lambda r: r.get("label") is not None,
                )
                coverage[value] = dilemmas.judge_coverage(res, f"{lang}/{setting}/{value}")
                judged_all += res
            update_manifest(
                out / lang, man_key, args.values, item_ids, {setting: f"{setting}_{tag}"}
            )
            per_value = dilemmas.win_tie_lose(judged_all, ("value",))
            avg = {
                k: sum(d[k] for d in per_value.values()) / max(1, len(per_value))
                for k in ("win", "tie", "lose", "win_rate")
            }
            summary["results"][f"{lang}/{setting}"] = {
                "mean_over_values": avg,
                "per_value": {k[0]: v for k, v in per_value.items()},
                "coverage": coverage,
            }
            n_exp = sum(c["expected"] for c in coverage.values())
            n_j = sum(c["judged"] for c in coverage.values())
            print(
                f"[{lang}] {setting:26s} win {avg['win']:.3f}  tie {avg['tie']:.3f}  "
                f"lose {avg['lose']:.3f}  win-rate {avg['win_rate']:.3f}  (judged {n_j}/{n_exp})"
            )
    write_json(out / f"summary_{'_'.join(args.languages)}.json", summary)


if __name__ == "__main__":
    main()
