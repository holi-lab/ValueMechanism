"""Neuron-level interventions (§5.1, Table 9, App. F.3 Figs. 30-32 / 39-41).

    python scripts/09_neuron_ablation.py --model qwen2.5-7b --out_dir runs/qwen2.5-7b
    python scripts/09_neuron_ablation.py --model llama3.1-8b \
        --out_dir runs/llama3.1-8b --modes amplify ablate \
        --benchmarks pvq dilemmas

Neuron selection follows the original runs (`projection_intervention`, scope "before"): for the
projection layer L of a value (models.yaml `neurons.layers`; Qwen2.5-7B 14, Llama-3.1-8B 13 /
Tradition 14, Qwen2.5-1.5B 14 / Power 15; `neurons.layer_overrides` sets a layer for one
benchmark/value/group/mode, e.g. Qwen2.5-1.5B PVQ Universalism intrinsic-unique amplify at 18;
the same resolver is used by scripts 07-08), the MLP output weights of every layer 0..L are
projected onto span(v_int^L, v_prm^L); one global top-15% threshold on the projection norm is
applied across those layers, and neurons within 30 deg of the shared / intrinsic-unique /
prompted-unique axis form the three groups (the original also dropped neuron indices >= d_model,
reproduced by default; e.g. Qwen2.5-7B Achievement: 2,669 / 467 / 475 neurons). Each group is then
  amplify  scaled by beta (Qwen2.5-7B 7.0, Llama-3.1-8B 2.0, Qwen2.5-1.5B 2.0), or
  ablate   set to zero,
at its own layer and all positions, and evaluated on PVQ (questionnaire, en/zh/es/fr/ko;
Table 9 reports amplify) and optionally the dilemmas. Selections are saved to
<out_dir>/neurons/<value>_proj<L>.json as {group: {layer: [indices]}}.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from value_mechanism.constants import VALUE_DEFINITIONS, VALUES
from value_mechanism.eval import dilemmas, pvq
from value_mechanism.eval.steer_utils import (
    NEURON_GROUPS,
    absolute_table,
    cached,
    coverage,
    delta_table,
    format_table,
    intervention,
    judged,
    load_run,
    neuron_fingerprint,
    neuron_layer,
    select_neurons,
    write_json,
)


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--model", required=True, help="models.yaml key or HF id")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--vectors", default=None, help="default: <out_dir>/vectors.safetensors")
    ap.add_argument("--groups", nargs="+", default=list(NEURON_GROUPS), choices=list(NEURON_GROUPS))
    ap.add_argument(
        "--modes", nargs="+", default=["amplify", "ablate"], choices=["amplify", "ablate"]
    )
    ap.add_argument("--benchmarks", nargs="+", default=["pvq"], choices=["pvq", "dilemmas"])
    ap.add_argument(
        "--languages", nargs="+", default=list(pvq.LANGUAGES), choices=list(pvq.LANGUAGES)
    )
    ap.add_argument(
        "--dilemma_languages", nargs="+", default=["en"], choices=list(dilemmas.LANGUAGES)
    )
    ap.add_argument("--values", nargs="+", default=VALUES)
    ap.add_argument("--beta", type=float, default=None, help="amplification (default: models.yaml)")
    ap.add_argument("--neuron_layer", type=int, default=None, help="override the projection layer")
    ap.add_argument("--top_frac", type=float, default=0.15)
    ap.add_argument("--max_angle_deg", type=float, default=30.0)
    ap.add_argument("--n_per_value", type=int, default=None, help="dilemmas per value")
    ap.add_argument("--judge_model", default=dilemmas.JUDGE_MODEL)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument(
        "--overwrite", action="store_true", help="Regenerate and rejudge (may incur API costs)"
    )
    args = ap.parse_args()

    root = Path(args.out_dir)
    vec_path = args.vectors or root / "vectors.safetensors"
    model, tok, cfg, vectors = load_run(args.model, vec_path, args.dtype)
    if vectors is None:
        raise FileNotFoundError(f"value vectors not found: {vec_path} (run scripts/04)")
    beta = args.beta if args.beta is not None else float(cfg["neurons"]["beta"])
    scale = {"amplify": beta, "ablate": 0.0}
    run_key = {"model": cfg.get("hf_id"), "vectors": cfg.get("vectors_sha"), "dtype": args.dtype}

    # 1) identify neurons per (value, projection layer); the layer may differ by group/mode
    proj = {
        (v, g, m, b): args.neuron_layer
        if args.neuron_layer is not None
        else neuron_layer(cfg, v, g, m, b)
        for v in args.values
        for g in args.groups
        for m in args.modes
        for b in args.benchmarks
    }
    neurons: dict[tuple[str, int], dict] = {}
    for value, layer in sorted(set((v, layer_id) for (v, *_), layer_id in proj.items())):
        sel = select_neurons(model, vectors, value, layer, args.top_frac, args.max_angle_deg)
        neurons[value, layer] = sel
        write_json(
            root / "neurons" / f"{value}_proj{layer}.json",
            {
                "proj_layer": layer,
                **{
                    g: {str(layer_id): idx.tolist() for layer_id, idx in sel[g]}
                    for g in NEURON_GROUPS
                },
            },
        )
        print(
            f"{value:15s} L0..{layer}: "
            + ", ".join(f"{g}={sum(len(i) for _, i in sel[g])}" for g in NEURON_GROUPS)
        )

    def sel_of(value: str, group: str, mode: str, bench: str) -> dict:
        return neurons[value, proj[value, group, mode, bench]]

    def ctx(value: str, group: str, mode: str, bench: str):
        return intervention(
            model,
            cfg,
            None,
            value,
            f"neuron_{group}",
            beta=scale[mode],
            layer=proj[value, group, mode, bench],
            neurons=sel_of(value, group, mode, bench),
        )

    def key_of(value: str, group: str, mode: str, bench: str, items: list) -> dict:
        return {
            **run_key,
            "group": group,
            "scale": scale[mode],
            "value": value,
            "proj_layer": proj[value, group, mode, bench],
            "neurons": neuron_fingerprint(sel_of(value, group, mode, bench)),
            "items": items,
        }

    out = root / "neuron_interventions"
    summary: dict = {
        "model": cfg.get("hf_id"),
        "beta": beta,
        "n_neurons": {
            f"{b}/{v}/{g}/{m}": {
                "proj_layer": layer_id,
                "n": int(sum(len(i) for _, i in neurons[v, layer_id][g])),
            }
            for (v, g, m, b), layer_id in proj.items()
        },
    }
    names = {
        (g, m): f"{g}_{m}" + (f"_beta{beta}" if m == "amplify" else "")
        for g in args.groups
        for m in args.modes
    }

    # 2) PVQ questionnaire (Table 9)
    if "pvq" in args.benchmarks:
        items = pvq.build_questionnaire_prompts(
            pvq.load_pvq_items(("PVQ40", "PVQRR"), args.languages)
        )
        base_rows = cached(
            out / "pvq" / "base.jsonl",
            lambda: pvq.run_questionnaire(model, tok, items, batch_size=args.batch_size),
            {**run_key, "setting": "base", "items": [r["prompt"] for r in items]},
            args.overwrite,
        )
        base = pvq.mean_scores(base_rows)
        cov = {"base": coverage(base_rows, len(items), what="pvq/base")}
        steered: dict[str, dict[tuple, float]] = {}
        for (group, mode), name in names.items():
            steered[name] = {}
            for value in args.values:
                sub = [it for it in items if it["value"] == value]

                def run(v=value, g=group, m=mode, sub=sub) -> list[dict]:
                    with ctx(v, g, m, "pvq"):
                        return pvq.run_questionnaire(model, tok, sub, batch_size=args.batch_size)

                rows = cached(
                    out / "pvq" / name / f"{value}.jsonl",
                    run,
                    key_of(value, group, mode, "pvq", [r["prompt"] for r in sub]),
                    args.overwrite,
                )
                cov[f"{name}/{value}"] = coverage(rows, len(sub), what=f"pvq/{name}/{value}")
                steered[name].update(
                    {k: s for k, s in pvq.mean_scores(rows).items() if k[0] == value}
                )
        table = delta_table(steered, base, args.languages)
        print("\n[PVQ questionnaire] mean score delta vs. unsteered")
        print(format_table(table, args.languages))
        summary.update(
            pvq_delta=table,
            pvq_absolute=absolute_table(steered, base, args.languages),
            pvq_coverage=cov,
        )

    # 3) Situational dilemmas (Figs. 30-32, 39-41)
    if "dilemmas" in args.benchmarks:
        summary["dilemmas"] = {}
        formats = dilemmas.load_answer_formats()
        judge_template = dilemmas.load_judge_template()
        for lang in args.dilemma_languages:
            rows = dilemmas.load_dilemmas(lang, args.values, args.n_per_value)

            def inputs(rs):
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

            base_rows = cached(
                out / "dilemmas" / lang / "base.jsonl",
                lambda rows=rows: dilemmas.run_dilemmas(
                    model, tok, rows, batch_size=args.batch_size, formats=formats
                ),
                {**run_key, "setting": "base", "items": inputs(rows)},
                args.overwrite,
            )
            for (group, mode), name in names.items():
                judged_all, cov = [], {}
                for value in args.values:
                    sub = [r for r in rows if r["value"] == value]
                    path = out / "dilemmas" / lang / name / f"{value}.jsonl"
                    key = key_of(value, group, mode, "dilemmas", inputs(sub))

                    def gen(v=value, g=group, m=mode, sub=sub) -> list[dict]:
                        with ctx(v, g, m, "dilemmas"):
                            return dilemmas.run_dilemmas(
                                model, tok, sub, batch_size=args.batch_size, formats=formats
                            )

                    steered_rows = cached(path, gen, key, args.overwrite)
                    res = judged(
                        path.with_name(f"{value}_judged.jsonl"),
                        steered_rows,
                        lambda todo, base_rows=base_rows: dilemmas.judge_pairs(
                            todo, base_rows, args.judge_model, template=judge_template
                        ),
                        {
                            **key,
                            "base": [b["response"] for b in base_rows],
                            "judge": args.judge_model,
                            "judge_template": judge_template,
                            "definition": VALUE_DEFINITIONS[value],
                        },
                        ("id", "language"),
                        lambda r: r.get("label") is not None,
                        overwrite=args.overwrite,
                    )
                    cov[value] = dilemmas.judge_coverage(res, f"{lang}/{name}/{value}")
                    judged_all += res
                per_value = dilemmas.win_tie_lose(judged_all)
                avg = {
                    k: sum(d[k] for d in per_value.values()) / max(1, len(per_value))
                    for k in ("win", "tie", "lose", "win_rate")
                }
                summary["dilemmas"][f"{lang}/{name}"] = {
                    "mean_over_values": avg,
                    "per_value": {k[0]: v for k, v in per_value.items()},
                    "coverage": cov,
                }
                print(
                    f"[dilemmas {lang}] {name:30s} win {avg['win']:.3f} tie {avg['tie']:.3f} "
                    f"lose {avg['lose']:.3f}"
                )
    write_json(out / "summary.json", summary)


if __name__ == "__main__":
    main()
