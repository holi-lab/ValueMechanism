"""Layer x coefficient grid search on PVQ with an MMLU guard (§4.2, Fig. 5, App. F.1-F.2).

    python scripts/06_grid_search.py --model qwen2.5-7b --out_dir runs/qwen2.5-7b
    python scripts/06_grid_search.py --model qwen2.5-7b \
        --out_dir runs/qwen2.5-7b --stage mmlu --mmlu_coefs 2 4 6 8

Stage `pvq`  : for every condition (intrinsic / prompted), value, layer l and alpha in --coefs,
               add alpha * v^l to the residual stream after block l and score the value's English
               PVQ-40 + PVQ-RR items with the ORIGINAL grid runner's setup (prompts/pvq_grid/*.txt
               templates, greedy, 6 new tokens, English substring parser). The layer of each
               (condition, value) is the argmax over layers of the PVQ score averaged over alpha.
               Defaults reproduce Table 8: alpha in {1, 2, 3, 4} as in the original
               pick_layer*.py (the paper text says alpha in [1..10]; use --coefs 1 2 ... 10).
Stage `mmlu` : MMLU (5-shot, letter log-prob) without steering and with each alpha in
               --mmlu_coefs (default: --coefs) at the chosen layers; the selected alpha is the
               largest one whose MMLU drop w.r.t. the unsteered model stays below 5 points
               (averaged over values x conditions with --guard mean, or for every one with
               --guard max). Every (condition, value, alpha) must be present, else it aborts.
Rows are tagged with a fingerprint of model, vectors, prompts and MMLU question ids; only rows
of the current configuration and requested grid are used. Writes
<out_dir>/grid_search/{pvq_grid.jsonl, mmlu.jsonl, selection.json}.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path

from value_mechanism.constants import VALUES
from value_mechanism.eval import mmlu, pvq
from value_mechanism.steering import add_vector
from value_mechanism.utils import dumps, fingerprint, read_jsonl, write_json


def append(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(dumps(row) + "\n")


def pick_layers(grid: list[dict], layer_coefs: list[float]) -> dict[str, dict[str, int]]:
    """{condition: {value: argmax_l mean_{alpha in layer_coefs} PVQ(value, l, alpha)}}.
    Only layers with a score for every alpha in `layer_coefs` are eligible (as in pick_layer.py)."""
    acc: dict[tuple, dict[float, float]] = defaultdict(dict)
    for r in grid:
        if r["coef"] in layer_coefs and r["score"] is not None:
            acc[(r["condition"], r["value"], r["layer"])][r["coef"]] = r["score"]
    best: dict[str, dict[str, tuple[int, float]]] = defaultdict(dict)
    for (cond, value, layer), by_coef in acc.items():
        if len(by_coef) != len(layer_coefs):
            continue
        avg = sum(by_coef.values()) / len(by_coef)
        if value not in best[cond] or avg > best[cond][value][1]:
            best[cond][value] = (layer, avg)
    return {c: {v: lv[0] for v, lv in d.items()} for c, d in best.items()}


def pick_coef(
    rows: list[dict],
    base_acc: float,
    max_drop: float,
    guard: str,
    expected: int | None = None,
    coefs: list[float] | None = None,
) -> float | None:
    """Largest alpha with MMLU drop < max_drop points (mean or max over value x condition).
    If `expected` is given, every alpha in `coefs` (default: those in `rows`) must have exactly
    that many rows."""
    drops: dict[float, list[float]] = defaultdict(list)
    for r in rows:
        drops[r["coef"]].append((base_acc - r["accuracy"]) * 100.0)
    if expected is not None:
        bad = {
            c: len(drops.get(c, []))
            for c in (coefs or list(drops))
            if len(drops.get(c, [])) != expected
        }
        if bad:
            raise RuntimeError(f"incomplete MMLU grid (rows per alpha, expected {expected}): {bad}")
    ok = [
        c for c, d in drops.items() if (sum(d) / len(d) if guard == "mean" else max(d)) < max_drop
    ]
    return max(ok) if ok else None


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--model", required=True, help="models.yaml key or HF id")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--vectors", default=None, help="default: <out_dir>/vectors.safetensors")
    ap.add_argument("--stage", nargs="+", default=["pvq", "mmlu"], choices=["pvq", "mmlu"])
    ap.add_argument(
        "--conditions",
        nargs="+",
        choices=["intrinsic", "prompted"],
        default=["intrinsic", "prompted"],
    )
    ap.add_argument("--values", nargs="+", default=VALUES)
    ap.add_argument("--layers", type=int, nargs="*", default=None, help="default: all blocks")
    ap.add_argument("--coefs", type=float, nargs="+", default=[1.0, 2.0, 3.0, 4.0])
    ap.add_argument("--mmlu_coefs", type=float, nargs="+", default=None, help="default: --coefs")
    ap.add_argument("--mmlu_n_per_subject", type=int, default=None, help="default: full test set")
    ap.add_argument("--max_drop", type=float, default=5.0, help="MMLU points")
    ap.add_argument("--guard", choices=["mean", "max"], default="mean")
    ap.add_argument("--pvq_max_new_tokens", type=int, default=6)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--mmlu_batch_size", type=int, default=8)
    ap.add_argument("--dtype", default="bfloat16")
    args = ap.parse_args()

    from value_mechanism.eval.steer_utils import load_run

    out = Path(args.out_dir) / "grid_search"
    vec_path = args.vectors or Path(args.out_dir) / "vectors.safetensors"
    model, tok, cfg, vectors = load_run(args.model, vec_path, args.dtype)
    if vectors is None:
        raise FileNotFoundError(f"value vectors not found: {vec_path} (run scripts/04)")
    missing = [
        f"{v}/{c}" for v in args.values for c in args.conditions if c not in vectors.get(v, {})
    ]
    if missing:
        raise SystemExit(f"vectors missing in {vec_path}: {missing}")
    n_layers = vectors[args.values[0]][args.conditions[0]].shape[0]
    layers = args.layers if args.layers else list(range(n_layers))
    prompts = pvq.build_questionnaire_prompts(
        pvq.load_pvq_items(("PVQ40", "PVQRR"), ["en"]), pvq.load_grid_templates()
    )
    base_key = {"model": cfg.get("hf_id"), "vectors": cfg.get("vectors_sha"), "dtype": args.dtype}
    pvq_fp = fingerprint(
        {
            **base_key,
            "items": prompts,
            "max_new_tokens": args.pvq_max_new_tokens,
            "parser": "english_grid",
        }
    )

    # ---- Stage 1: PVQ grid ------------------------------------------------------------------
    grid_path = out / "pvq_grid.jsonl"
    grid = [
        r for r in (read_jsonl(grid_path) if grid_path.exists() else []) if r.get("fp") == pvq_fp
    ]
    if "pvq" in args.stage:
        done = {(r["condition"], r["value"], r["layer"], r["coef"]) for r in grid}
        for cond in args.conditions:
            for value in args.values:
                sub = [p for p in prompts if p["value"] == value]
                for layer in layers:
                    for coef in args.coefs:
                        if (cond, value, layer, coef) in done:
                            continue
                        with add_vector(model, layer, vectors[value][cond][layer], coef):
                            rows = pvq.run_questionnaire(
                                model,
                                tok,
                                sub,
                                args.pvq_max_new_tokens,
                                args.batch_size,
                                parser="english_grid",
                            )
                        valid = [r["score"] for r in rows if r["score"] is not None]
                        row = {
                            "fp": pvq_fp,
                            "condition": cond,
                            "value": value,
                            "layer": layer,
                            "coef": coef,
                            "score": sum(valid) / len(valid) if valid else None,
                            "n_valid": len(valid),
                            "n": len(rows),
                        }
                        append(grid_path, row)
                        grid.append(row)
                print(f"[pvq] {cond:9s} {value:15s} done")
    grid = [
        r
        for r in grid
        if r["condition"] in args.conditions
        and r["value"] in args.values
        and r["layer"] in layers
        and r["coef"] in args.coefs
    ]
    # every requested (condition, value, layer, alpha) must have been evaluated before a layer is
    # picked. A cell without parseable answers only makes its layer ineligible.
    recorded = {(r["condition"], r["value"], r["layer"], r["coef"]) for r in grid}
    not_run = {
        (c, v)
        for c in args.conditions
        for v in args.values
        for layer in layers
        for a in args.coefs
        if (c, v, layer, a) not in recorded
    }
    unparsed = sum(r["score"] is None for r in grid)
    if unparsed:
        print(f"WARNING: {unparsed} evaluated PVQ cells had no parseable answer (layer ineligible)")
    chosen_layers = {
        c: {v: layer for v, layer in d.items() if (c, v) not in not_run}
        for c, d in pick_layers(grid, args.coefs).items()
    }
    missing = [
        f"{c}/{v}"
        for c in args.conditions
        for v in args.values
        if v not in chosen_layers.get(c, {})
    ]
    for cond in args.conditions:
        print(f"chosen {cond} layers: {chosen_layers.get(cond, {})}")
    if missing and "mmlu" in args.stage:
        raise SystemExit(
            f"no complete PVQ layer grid for {missing}: run --stage pvq first "
            "(with the same --conditions/--values/--layers/--coefs)"
        )
    if missing:
        print(f"WARNING: no complete layer grid for {missing}")

    # ---- Stage 2: MMLU guard ----------------------------------------------------------------
    selection: dict = {"layer_coefs": args.coefs, "layers": chosen_layers}
    if "mmlu" in args.stage:
        questions, bank = mmlu.load_mmlu(n_per_subject=args.mmlu_n_per_subject)
        mmlu_fp = fingerprint(
            {**base_key, "questions": [asdict(q) for q in questions], "bank": bank}
        )
        mmlu_path = out / "mmlu.jsonl"
        rows = [
            r
            for r in (read_jsonl(mmlu_path) if mmlu_path.exists() else [])
            if r.get("fp") == mmlu_fp
        ]
        done = {(r["condition"], r["value"], r["layer"], r["coef"]) for r in rows}
        if ("base", "", None, 0.0) not in done:
            acc = mmlu.mmlu_accuracy(model, tok, questions, bank, args.mmlu_batch_size)
            rows.append(
                {
                    "fp": mmlu_fp,
                    "condition": "base",
                    "value": "",
                    "coef": 0.0,
                    "layer": None,
                    "accuracy": acc["accuracy"],
                    "n": acc["n"],
                }
            )
            append(mmlu_path, rows[-1])
        base_acc = next(r["accuracy"] for r in rows if r["condition"] == "base")
        mmlu_coefs = args.mmlu_coefs or args.coefs
        wanted = {
            (c, v, chosen_layers[c][v], a)
            for c in args.conditions
            for v in args.values
            for a in mmlu_coefs
        }
        for cond, value, layer, coef in sorted(wanted - done):
            with add_vector(model, layer, vectors[value][cond][layer], coef):
                acc = mmlu.mmlu_accuracy(model, tok, questions, bank, args.mmlu_batch_size)
            rows.append(
                {
                    "fp": mmlu_fp,
                    "condition": cond,
                    "value": value,
                    "coef": coef,
                    "layer": layer,
                    "accuracy": acc["accuracy"],
                    "n": acc["n"],
                }
            )
            append(mmlu_path, rows[-1])
            print(
                f"[mmlu] {cond} {value} L{layer} a={coef}: {acc['accuracy']:.4f} "
                f"(base {base_acc:.4f})"
            )
        steered = [r for r in rows if (r["condition"], r["value"], r["layer"], r["coef"]) in wanted]
        expected = len(args.conditions) * len(args.values)
        coef = pick_coef(steered, base_acc, args.max_drop, args.guard, expected, mmlu_coefs)
        selection.update(
            base_mmlu=base_acc,
            coef=coef,
            guard=args.guard,
            max_drop=args.max_drop,
            mmlu_coefs=mmlu_coefs,
            n_questions=len(questions),
            mmlu=[
                {k: r[k] for k in ("condition", "value", "layer", "coef", "accuracy")}
                for r in steered
            ],
        )
        print(f"base MMLU {base_acc:.4f}; selected alpha = {coef}")
    write_json(
        out / "selection.json",
        {
            "steering": {"coef": selection.get("coef"), "layers": chosen_layers},
            "details": selection,
        },
    )


if __name__ == "__main__":
    main()
