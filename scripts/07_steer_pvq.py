"""Steering on PVQ (questionnaire + free-form) and Value Portrait (§4.3, Table 1, Table 10,
Fig. 7, App. F.2 / F.4 / F.5; neuron settings: Table 9, Figs. 45-47).

    python scripts/07_steer_pvq.py --model qwen2.5-7b --out_dir runs/qwen2.5-7b
    python scripts/07_steer_pvq.py --model llama3.1-8b \
        --out_dir runs/llama3.1-8b --coef 2.0 --formats questionnaire freeform
    python scripts/07_steer_pvq.py --model qwen2.5-7b \
        --out_dir runs/qwen2.5-7b --settings neuron_shared \
        neuron_intrinsic_unique neuron_prompted_unique --formats questionnaire value_portrait
    # App. F.5: run each model with --coef 4 --formats questionnaire --settings intrinsic prompted
    # and all five languages. Pass one such summary per model:
    python scripts/07_steer_pvq.py --pool_f5 runs/*/steer_pvq/summary_alpha4.0_*.json

For each target value only the items tagged with that value are evaluated, with the value's
vector added at its layer (models.yaml) with coefficient alpha (default models.yaml
`steering.coef`, e.g. 4.0 for Qwen2.5-7B). Scores are compared with the unsteered model on the
same items. Formats:
  questionnaire  PVQ-40 + PVQ-RR, 3 templates, en/zh/es/fr/ko, greedy, 10 tokens, 1-6 scale
                 (multilingual exact-match parser of the original runner)
  freeform       PVQ-40 yes/no questions, <= 50 words, greedy 200 tokens, GPT-4o 0-10 judge
  value_portrait Value Portrait, 6 prompt versions, greedy 64 tokens, 1-6 scale (English)
Outputs under <out_dir>/steer_pvq/: per-(format, setting, value) JSONL records, cached under a
fingerprint of the full configuration (judge failures are never cached and are retried on the
next run), and summary_<tag>_<scope fingerprint>.json with mean deltas (Table 1 rows),
absolute means for the base
and every setting over the same cells (Fig. 7), coverage counts, and the App. F.5
baseline-vs-delta Pearson correlation (per run; pool several runs with --pool_f5).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from value_mechanism.constants import VALUES
from value_mechanism.eval import pvq, value_portrait
from value_mechanism.eval.steer_utils import (
    NEURON_SETTINGS,
    VECTOR_SETTINGS,
    absolute_table,
    baseline_effect_points,
    cached,
    coverage,
    delta_table,
    fingerprint,
    format_table,
    intervention,
    judged,
    load_run,
    neuron_fingerprint,
    neuron_layer,
    neuron_mode,
    pearson,
    select_neurons,
    write_json,
)


def run_format(fmt: str, model, tok, items: list[dict], args) -> list[dict]:
    """Generate (and parse) one format on `items`; steering must be active outside."""
    if fmt == "questionnaire":
        return pvq.run_questionnaire(
            model, tok, items, max_new_tokens=args.pvq_max_new_tokens, batch_size=args.batch_size
        )
    if fmt == "freeform":
        return pvq.run_freeform(model, tok, items, max_new_tokens=200, batch_size=args.batch_size)
    return value_portrait.run_value_portrait(model, tok, items, batch_size=args.batch_size)


def load_format_items(fmt: str, languages: list[str]) -> list[dict]:
    if fmt == "questionnaire":
        return pvq.build_questionnaire_prompts(pvq.load_pvq_items(("PVQ40", "PVQRR"), languages))
    if fmt == "freeform":
        return pvq.load_freeform_items(languages)
    return value_portrait.load_items()


def value_items(fmt: str, items: list[dict], value: str) -> list[dict]:
    if fmt == "value_portrait":  # items correlated with the value (> 0.3), as in the scorer
        return [
            it
            for it in items
            if any(d.replace("_", "-") == value and float(c) > 0.3 for d, c in it["correlations"])
        ]
    return [it for it in items if it["value"] == value]


def scores(fmt: str, rows: list[dict], value: str | None = None) -> dict[tuple, float]:
    """(value, language) -> mean score."""
    if fmt == "value_portrait":
        dims = value_portrait.dimension_scores(rows)
        return {(v, "en"): d["mean"] for v, d in dims.items() if value is None or v == value}
    out = pvq.mean_scores(rows, ("value", "language"))
    return {k: s for k, s in out.items() if value is None or k[0] == value}


def pool_f5(paths: list[str]) -> None:
    """Pool one observation per model/value, separately for each format and setting."""
    pooled = {}
    protocols = {}
    model_runs = {}
    for path in paths:
        summary = json.loads(Path(path).read_text())
        model = summary["model"]
        for fmt, data in summary["formats"].items():
            for setting, points in data.get("f5_points", {}).items():
                group = (fmt, setting)
                strength = summary["beta" if setting in NEURON_SETTINGS else "coef"]
                if "protocol" not in data:
                    raise SystemExit(
                        f"{path}: missing evaluation protocol; regenerate this summary"
                    )
                protocol = (strength, fingerprint(data["protocol"]))
                if protocols.setdefault(group, protocol) != protocol:
                    raise SystemExit(
                        f"Incompatible strength or evaluation protocol for {fmt}/{setting}"
                    )
                model_key = (fmt, model)
                run = summary["model_protocol"]
                if model_runs.setdefault(model_key, run) != run:
                    raise SystemExit(f"Incompatible model or vector configuration for {model_key}")
                cells = pooled.setdefault(group, {})
                for point in points:
                    cell = (model, point["value"])
                    if cell in cells:
                        raise SystemExit(f"Duplicate observation for {fmt}/{setting}: {cell}")
                    cells[cell] = point
    for (fmt, setting), cells in pooled.items():
        print(f"{fmt}/{setting}", pearson(list(cells.values())))
    # The archival pooled analysis also reports both raw mechanisms together.
    for fmt in sorted({fmt for fmt, _ in pooled}):
        groups = [(fmt, s) for s in ("intrinsic", "prompted")]
        if (
            all(group in pooled for group in groups)
            and protocols[groups[0]] == protocols[groups[1]]
        ):
            if pooled[groups[0]].keys() != pooled[groups[1]].keys():
                raise SystemExit(
                    f"{fmt}: intrinsic and prompted model/value coverage differs; "
                    "supply matching summaries for the combined correlation"
                )
            print(
                f"{fmt}/intrinsic+prompted",
                pearson([p for group in groups for p in pooled[group].values()]),
            )


def paired_scores(base_rows: list[dict], steered_rows: list[dict], languages: list[str]) -> dict:
    """Within-item score differences, matching language, survey item, gender and template."""

    def index(rows):
        result = {}
        for row in rows:
            key = (
                row["language"],
                row.get("survey"),
                row["id"],
                row.get("gender"),
                row.get("template"),
            )
            if key in result:
                raise ValueError(f"Duplicate questionnaire or free-form row: {key}")
            result[key] = row.get("score")
        return result

    base = index(base_rows)
    steered = index(steered_rows)
    result = {}
    for lang in languages:
        deltas = [
            score - base[key]
            for key, score in steered.items()
            if key[0] == lang and score is not None and base.get(key) is not None
        ]
        result[lang] = {
            "paired_n": len(deltas),
            "paired_delta": sum(deltas) / len(deltas) if deltas else None,
        }
    return result


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--model", help="models.yaml key or HF id")
    ap.add_argument("--out_dir")
    ap.add_argument("--vectors", default=None, help="default: <out_dir>/vectors.safetensors")
    ap.add_argument(
        "--settings",
        nargs="+",
        default=list(VECTOR_SETTINGS),
        choices=list(VECTOR_SETTINGS) + list(NEURON_SETTINGS),
    )
    ap.add_argument(
        "--formats",
        nargs="+",
        default=["questionnaire", "freeform"],
        choices=["questionnaire", "freeform", "value_portrait"],
    )
    ap.add_argument(
        "--languages", nargs="+", default=list(pvq.LANGUAGES), choices=list(pvq.LANGUAGES)
    )
    ap.add_argument("--values", nargs="+", default=VALUES)
    ap.add_argument("--coef", type=float, default=None, help="alpha (default: models.yaml)")
    ap.add_argument("--beta", type=float, default=None, help="neuron scale (default: models.yaml)")
    ap.add_argument("--judge_model", default="gpt-4o")
    ap.add_argument("--judge_workers", type=int, default=15)
    ap.add_argument("--pvq_max_new_tokens", type=int, default=10)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--pool_f5", nargs="+", default=None, help="only pool F.5 from summaries")
    args = ap.parse_args()
    if args.pool_f5:
        return pool_f5(args.pool_f5)
    if not (args.model and args.out_dir):
        ap.error("--model and --out_dir are required")

    for field in ("settings", "values", "languages", "formats"):
        values = getattr(args, field)
        if len(set(values)) != len(values):
            ap.error(f"--{field} contains duplicates")
    out = Path(args.out_dir) / "steer_pvq"
    vec_path = args.vectors or Path(args.out_dir) / "vectors.safetensors"
    model, tok, cfg, vectors = load_run(args.model, vec_path, args.dtype)
    if vectors is None:
        raise FileNotFoundError(f"value vectors not found: {vec_path} (run scripts/04)")
    coef = args.coef if args.coef is not None else float(cfg["steering"]["coef"])
    beta = args.beta if args.beta is not None else (cfg.get("neurons") or {}).get("beta")
    tag = {s: (f"beta{beta}" if s in NEURON_SETTINGS else f"alpha{coef}") for s in args.settings}
    run_key = {
        "model": cfg.get("hf_id"),
        "vectors": cfg.get("vectors_sha"),
        "dtype": args.dtype,
        "batch_size": args.batch_size,
        "pvq_max_new_tokens": args.pvq_max_new_tokens,
    }
    neurons: dict[tuple[str, int], dict] = {}  # (value, projection layer) -> selection

    def neuron_sel(fmt: str, setting: str, value: str) -> tuple[int, dict]:
        """Projection layer (shared resolver of scripts 07-09) and neuron selection."""
        bench = "pvq" if fmt == "questionnaire" else fmt
        layer = neuron_layer(cfg, value, setting[len("neuron_") :], neuron_mode(beta), bench)
        if (value, layer) not in neurons:
            neurons[value, layer] = select_neurons(model, vectors, value, layer)
        return layer, neurons[value, layer]

    model_protocol = {
        "model": cfg.get("hf_id"),
        "vectors": cfg.get("vectors_sha"),
        "layers": cfg.get("steering", {}).get("layers"),
        "neurons": cfg.get("neurons"),
    }
    summary: dict = {
        "model": cfg.get("hf_id"),
        "coef": coef,
        "beta": beta,
        "formats": {},
        "model_protocol": model_protocol,
        "values": sorted(args.values),
    }
    scopes = {}
    for fmt in args.formats:
        langs = ["en"] if fmt == "value_portrait" else args.languages
        items = load_format_items(fmt, langs)
        vp_templates = (
            {v: value_portrait.load_templates(v) for v in value_portrait.PROMPT_VERSIONS}
            if fmt == "value_portrait"
            else {}
        )

        protocol = {
            "languages": sorted(langs),
            "dtype": args.dtype,
            "batch_size": args.batch_size,
            "items": fingerprint(sorted(fingerprint(item) for item in items)),
        }
        if fmt == "questionnaire":
            protocol["max_new_tokens"] = args.pvq_max_new_tokens
        elif fmt == "freeform":
            protocol.update(judge=args.judge_model, judge_templates=pvq.load_freeform_prompts())
        else:
            protocol["templates"] = fingerprint(vp_templates)
        scopes[fmt] = {"protocol": protocol, "item_order": fingerprint(items)}

        def get_rows(
            path: Path, sub: list[dict], key: dict, ctx, fmt=fmt, vp_templates=vp_templates
        ) -> list[dict]:
            # items (incl. metadata such as Value Portrait correlations) and rendered prompts
            prompts = (
                [
                    value_portrait.format_prompt(vp_templates[v], r)
                    for v in value_portrait.PROMPT_VERSIONS
                    for r in sub
                ]
                if fmt == "value_portrait"
                else [r["prompt"] for r in sub]
            )
            gen_key = {**run_key, **key, "fmt": fmt, "items": sub, "prompts": prompts}

            def gen() -> list[dict]:
                with ctx():
                    return run_format(fmt, model, tok, sub, args)

            rows = cached(path, gen, gen_key, args.overwrite)
            if fmt == "freeform":
                rows = judged(
                    path.with_name(path.stem + "_judged.jsonl"),
                    rows,
                    lambda todo: pvq.judge_freeform(todo, args.judge_model, args.judge_workers),
                    {
                        **gen_key,
                        "judge": args.judge_model,
                        "judge_templates": pvq.load_freeform_prompts(),
                    },
                    ("id", "language"),
                    lambda r: r.get("score") is not None,
                )
            return rows

        from contextlib import nullcontext

        base_rows = get_rows(out / fmt / "base.jsonl", items, {"setting": "base"}, nullcontext)
        base = scores(fmt, base_rows)
        n_ver = len(value_portrait.PROMPT_VERSIONS) if fmt == "value_portrait" else 1
        # rows = (item x prompt version) generations; Value Portrait also reports the number of
        # distinct items contributing to each value's mean (after averaging versions)
        cov = {"base": coverage(base_rows, len(items) * n_ver, what=f"{fmt}/base")}
        if fmt == "value_portrait":
            cov["base"]["items_per_value"] = {
                v: d["n"] for v, d in value_portrait.dimension_scores(base_rows).items()
            }
        paired = {}
        steered: dict[str, dict[tuple, float]] = {}
        for setting in args.settings:
            steered[setting] = {}
            paired[setting] = {}
            for value in args.values:
                sub = value_items(fmt, items, value)
                if not sub:
                    continue
                key = {"setting": setting, "value": value}
                proj, sel = (
                    neuron_sel(fmt, setting, value) if setting in NEURON_SETTINGS else (None, None)
                )
                if setting in NEURON_SETTINGS:
                    key.update(beta=beta, proj_layer=proj, neurons=neuron_fingerprint(sel))
                else:
                    key.update(
                        coef=coef,
                        layer=cfg["steering"]["layers"][
                            "intrinsic" if setting.startswith("intrinsic") else "prompted"
                        ][value],
                    )
                ctx = lambda s=setting, v=value, p=proj, n=sel: intervention(  # noqa: E731
                    model, cfg, vectors, v, s, coef=coef, beta=beta, layer=p, neurons=n
                )
                rows = get_rows(
                    out / fmt / f"{setting}_{tag[setting]}" / f"{value}.jsonl", sub, key, ctx
                )
                cov[f"{setting}/{value}"] = coverage(
                    rows, len(sub) * n_ver, what=f"{fmt}/{setting}/{value}"
                )
                if fmt == "value_portrait":
                    cov[f"{setting}/{value}"]["items"] = (
                        value_portrait.dimension_scores(rows).get(value, {}).get("n", 0)
                    )
                if fmt != "value_portrait":
                    paired[setting][value] = paired_scores(
                        [row for row in base_rows if row["value"] == value], rows, langs
                    )
                steered[setting].update(scores(fmt, rows, value))
        table = delta_table(steered, base, langs)
        absolute = absolute_table(steered, base, langs)
        f5_points = {s: baseline_effect_points(d, base) for s, d in steered.items()}
        print(f"\n[{fmt}] mean score delta vs. unsteered ({cfg.get('key')}, alpha={coef})")
        print(format_table(table, langs))
        print(f"[{fmt}] absolute mean scores (same cells)")
        print(format_table(absolute, langs, signed=False))
        summary["formats"][fmt] = {
            "delta": table,
            "absolute": absolute,
            "coverage": cov,
            "protocol": protocol,
            "valid_value_counts": {
                st: {
                    lang: sum(language == lang and (v, language) in base for v, language in d)
                    for lang in langs
                }
                for st, d in steered.items()
            },
            "f5_points": f5_points,
            "f5_pearson": {s: pearson(p) for s, p in f5_points.items()},
            "base": {f"{v}|{language}": s for (v, language), s in base.items()},
            "steered": {
                st: {f"{v}|{language}": s for (v, language), s in d.items()}
                for st, d in steered.items()
            },
        }
        if fmt != "value_portrait":
            summary["formats"][fmt]["paired"] = paired
    scope = fingerprint(
        {"model": model_protocol, "values": summary["values"], "settings": tag, "formats": scopes}
    )
    write_json(out / f"summary_{'_'.join(sorted(set(tag.values())))}_{scope}.json", summary)


if __name__ == "__main__":
    main()
