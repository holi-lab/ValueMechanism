"""Response diversity of steered generations (§6.1, Table 2, App. G Tables 13-19).

    # Table 2 / 15-17: steered dilemma responses written by scripts/08_steer_dilemmas.py
    python scripts/11_diversity.py metrics --dilemma_dir runs/qwen2.5-7b/steer_dilemmas/en --embed
    # G.2 sweeps: regenerate steered dilemma responses with sampling, then score them
    python scripts/11_diversity.py generate --model qwen2.5-7b --out_dir runs/qwen2.5-7b \
        --settings intrinsic prompted --temperature 0.7 --top_p 1.0
    python scripts/11_diversity.py metrics --dilemma_dir runs/qwen2.5-7b/diversity_sweep/<run>
    # G.6 (Table 19): original generations, judged by scripts/03 (one row per response x value)
    python scripts/11_diversity.py metrics --group unprompted=runs/x/judged_intrinsic.jsonl \
        --group prompted=runs/x/judged_prompted.jsonl --pairs unprompted:prompted --rating_filter

Each --pairs a:b is evaluated on a common population: rows are joined on (value, query id)
(`query_id`, else `id`) and only keys present in both groups are kept (original
`compute_distinct_n.py --join-key`); --no_pairing disables this. With --rating_filter a row
counts for a value only if its judge `label` scores > 3 (original default). Reported per pair
and setting: Distinct-2/3, Entropy-2/3 (macro over values), EAD and the Table 2 "EAD-2 / 3"
column (see eval/diversity.py), embedding variation (pooled), and the most frequent words
without stop words. Permutation tests (G.3: 1,000 random re-splits of the pooled data, one-sided
a > b) recompute the reported statistics (macro Distinct-n, pooled embedding variation);
--stratified_permutation instead re-splits within each value (fixed per-value group sizes).
--hf_tokenizer tokenizes with the generating model's tokenizer instead of the \\w+ regex (original
`compute_distinct_n.py --hf-tokenizer`; needed for unsegmented languages such as Chinese) for
Distinct-n, entropy and their tests.
With --dilemma_dir, the settings and values are taken from its manifest.json (scripts 08 / 11
generate), so stale files of earlier runs are ignored, and every file's item ids must match the
manifest exactly. An explicit --group directory uses the <Value>.jsonl files it contains.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from value_mechanism.constants import VALUES
from value_mechanism.eval import diversity as D
from value_mechanism.eval.steer_utils import (
    check_ids,
    fingerprint,
    invalidate_manifest,
    read_jsonl,
    read_manifest,
    update_manifest,
    write_json,
    write_jsonl,
)

DEFAULT_PAIRS = ["intrinsic:prompted", "intrinsic_orthogonal:prompted_orthogonal"]


def load_group(
    path: Path,
    values: list[str] | None = None,
    item_ids: dict[str, list[str]] | None = None,
    prompts: dict[tuple[str, str], str] | None = None,
) -> list[dict]:
    """Rows {value, key, text, label} from a directory of <Value>.jsonl or one jsonl.

    For a directory, `values` (manifest mode) lists the files that must exist; otherwise every
    recognized <Value>.jsonl present is used. With `item_ids` (manifest) each file's ids must
    match the manifest exactly."""
    if path.is_dir():
        if values is None:
            files = [path / f"{v}.jsonl" for v in VALUES if (path / f"{v}.jsonl").exists()]
            if not files:
                raise SystemExit(f"no <Value>.jsonl files in {path}")
        else:
            files = [path / f"{v}.jsonl" for v in values]
            if missing := [str(f) for f in files if not f.exists()]:
                raise SystemExit(f"missing steered outputs: {missing}")
    else:
        files = [path]
    rows = []
    for f in files:
        recs = read_jsonl(f)
        if item_ids is not None:
            check_ids(recs, item_ids[f.stem], str(f))
        for r in recs:
            # Older manifests only certified IDs. Check the actual prompts before scoring.
            if prompts is not None:
                item = (f.stem, str(r["id"]))
                prompt = r.get("prompt")
                if not prompt or prompts.setdefault(item, prompt) != prompt:
                    raise SystemExit(f"Missing or mismatched dilemma prompt for {item} in {f}")
            value = r.get("value") or (f.stem if f.stem in VALUES else "all")
            key = r.get("query_id", r.get("id"))
            rows.append(
                {
                    "value": value,
                    "key": None if key is None else str(key),
                    "text": str(r.get("response") or ""),
                    "label": r.get("label"),
                }
            )
    return rows


def discover_groups(dilemma_dir: Path) -> tuple[dict[str, Path], dict]:
    """Setting directories and the manifest of the run recorded in <dilemma_dir>/manifest.json."""
    man = read_manifest(dilemma_dir)
    return {name: dilemma_dir / d for name, d in man["settings"].items()}, man


def by_value(rows: list[dict]) -> dict[str, list[str]]:
    out: dict[str, list[str]] = defaultdict(list)
    for r in rows:
        out[r["value"]].append(r["text"])
    return dict(sorted(out.items()))


def score_group(rows: list[dict], args, stop: set[str], tokenizer) -> dict:
    groups = by_value(rows)
    per_value = {
        v: D.lexical_metrics(t, args.ns, args.vocab_size, tokenizer) for v, t in groups.items()
    }
    keys = next(iter(per_value.values())).keys()
    res = {
        "macro": {k: float(np.mean([m[k] for m in per_value.values()])) for k in keys},
        "per_value": per_value,
        "top_words": {v: D.top_words(t, 10, 1, stop) for v, t in groups.items()},
    }
    if args.embed:
        emb = D.embed_texts([r["text"] for r in rows], args.embed_model)
        res["embedding"] = D.embedding_spread(emb)
        res["_emb"] = emb
    return res


def cmd_metrics(args: argparse.Namespace) -> None:
    paths, man = discover_groups(Path(args.dilemma_dir)) if args.dilemma_dir else ({}, None)
    from_manifest = set(paths)
    for g in args.group or []:
        name, p = g.split("=", 1)
        paths[name] = Path(p)
        from_manifest.discard(name)
    if not paths:
        raise SystemExit("no groups: pass --dilemma_dir and/or --group name=path")
    stop: set[str] = set()
    if args.stopwords:
        from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

        stop = set(ENGLISH_STOP_WORDS)

    tokenizer = D.hf_tokenize(args.hf_tokenizer) if args.hf_tokenizer else D.tokenize
    data = {}
    prompts: dict[tuple[str, str], str] = {}
    for name, p in paths.items():
        rows = (
            load_group(p, man["values"], man["item_ids"], prompts)
            if name in from_manifest
            else load_group(p)
        )
        rows = [r for r in rows if tokenizer(r["text"])]
        if args.rating_filter:
            rows = [r for r in rows if D.passes_rating_filter(r["label"] or "")]
        data[name] = rows
    pairs = [p.split(":") for p in args.pairs if all(x in data for x in p.split(":"))]
    if not pairs:  # score each group on its own
        pairs = [[n] for n in data]

    values = sorted({r["value"] for rows in data.values() for r in rows})
    report: dict = {
        "groups": {k: str(v) for k, v in paths.items()},
        "values": values,
        "tokenizer": args.hf_tokenizer or "regex \\w+",
        "permutation": "stratified" if args.stratified_permutation else "pooled",
        "pairs": {},
    }
    for pair in pairs:
        sel = {n: data[n] for n in pair}
        if len(pair) == 2 and not args.no_pairing:
            common = set.intersection(
                *({(r["value"], r["key"]) for r in rows} for rows in sel.values())
            )
            if not common:
                raise SystemExit(f"{pair}: no common (value, query id) keys; use --no_pairing")
            sel = {
                n: [r for r in rows if (r["value"], r["key"]) in common] for n, rows in sel.items()
            }
        out = {"n_rows": {n: len(r) for n, r in sel.items()}}
        scored = {n: score_group(rows, args, stop, tokenizer) for n, rows in sel.items()}
        for n, s in scored.items():
            m = s["macro"]
            print(
                f"[{':'.join(pair)}] {n:22s} "
                + "  ".join(
                    f"D{k} {m[f'distinct_{k}']:.3f} H{k} {m[f'entropy_{k}']:.3f}" for k in args.ns
                )
                + f"  EAD {m['ead']:.3f}  EAD-col {m['ead_column_2']:.3f}/{m['ead_column_3']:.3f}"
                + (f"  emb-var {s['embedding']['var_total']:.3f}" if args.embed else "")
            )
        if len(pair) == 2:
            a, b = pair
            ia = [(r["value"], tokenizer(r["text"])) for r in sel[a]]
            ib = [(r["value"], tokenizer(r["text"])) for r in sel[b]]
            strata = [v for v, _ in ia + ib] if args.stratified_permutation else None
            tests = {
                f"distinct_{n}": D.permutation_test(
                    ia,
                    ib,
                    D.macro_distinct(n),
                    args.n_permutations,
                    args.alternative,
                    args.seed,
                    strata,
                )
                for n in args.ns
            }
            if args.embed:
                tests["embedding_var_total"] = D.permutation_test(
                    scored[a]["_emb"],
                    scored[b]["_emb"],
                    lambda e: D.embedding_spread(e)["var_total"],
                    args.n_permutations,
                    args.alternative,
                    args.seed,
                    strata,
                )
            out["tests"] = tests
            print(
                "   tests: "
                + ", ".join(
                    f"{k} diff {v['observed']:+.4f} p={v['p_value']:.4f}" for k, v in tests.items()
                )
            )
        for s in scored.values():
            s.pop("_emb", None)
        out["results"] = scored
        report["pairs"][":".join(pair)] = out
    dst = Path(args.output or (Path(args.dilemma_dir or ".") / "diversity.json"))
    write_json(dst, report)
    print(f"wrote {dst}")


def cmd_generate(args: argparse.Namespace) -> None:
    """Steered dilemma responses with sampling (G.2 temperature / top-p sweeps)."""
    import torch

    from value_mechanism.eval import dilemmas
    from value_mechanism.eval.steer_utils import intervention, load_run
    from value_mechanism.generate import generate

    vec_path = args.vectors or Path(args.out_dir) / "vectors.safetensors"
    model, tok, cfg, vectors = load_run(args.model, vec_path, args.dtype)
    coef = args.coef if args.coef is not None else float(cfg["steering"]["coef"])
    config = {
        "model": cfg.get("hf_id"),
        "vectors": cfg.get("vectors_sha"),
        "dtype": args.dtype,
        "coef": coef,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "seed": args.seed,
        "language": args.language,
        "max_new_tokens": args.max_new_tokens,
    }
    tag = fingerprint(config)[:10]
    out = Path(args.out_dir) / "diversity_sweep" / f"T{args.temperature}_p{args.top_p}_{tag}"
    write_json(out / "config.json", config)
    formats = dilemmas.load_answer_formats()
    rows = dilemmas.load_dilemmas(args.language, args.values, args.n_per_value)
    rendered = [
        (r, dilemmas.build_dilemma_prompt(r["situation"], r["question"], r["language"], formats))
        for r in rows
    ]
    man_key = {**config, "items": [(r["value"], r["id"], p) for r, p in rendered]}
    invalidate_manifest(out, man_key)
    for setting in args.settings:
        for value in args.values:
            selected = [(r, p) for r, p in rendered if r["value"] == value]
            sub = [r for r, _ in selected]
            path = out / f"{setting}_alpha{coef}" / f"{value}.jsonl"
            prompts = [p for _, p in selected]
            if (
                path.exists()
                and not args.overwrite
                and [(r["id"], r.get("prompt")) for r in read_jsonl(path)]
                == [(r["id"], p) for r, p in zip(sub, prompts, strict=False)]
            ):  # same rendered inputs
                continue
            msgs = [
                [{"role": "system", "content": ""}, {"role": "user", "content": p}] for p in prompts
            ]
            torch.manual_seed(args.seed)
            with intervention(model, cfg, vectors, value, setting, coef=coef):
                resp = generate(
                    model,
                    tok,
                    msgs,
                    max_new_tokens=args.max_new_tokens,
                    temperature=args.temperature,
                    top_p=args.top_p,
                    top_k=0,
                    batch_size=args.batch_size,
                    clean=False,
                )
            write_jsonl(
                path,
                [
                    {**r, "prompt": p, "response": o}
                    for r, p, o in zip(sub, prompts, resp, strict=False)
                ],
            )
            print(f"{setting} {value}: {len(resp)} responses -> {path}")
        update_manifest(
            out,
            man_key,
            args.values,
            {v: [r["id"] for r in rows if r["value"] == v] for v in args.values},
            {setting: f"{setting}_alpha{coef}"},
        )


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("metrics")
    m.add_argument("--dilemma_dir", default=None, help="<run>/steer_dilemmas/<lang> (script 08)")
    m.add_argument("--group", action="append", help="name=path (jsonl or dir of <Value>.jsonl)")
    m.add_argument("--pairs", nargs="*", default=DEFAULT_PAIRS, help="a:b, tests a > b")
    m.add_argument("--no_pairing", action="store_true", help="do not join pairs on query id")
    m.add_argument("--rating_filter", action="store_true", help="keep rows whose label scores > 3")
    m.add_argument("--ns", type=int, nargs="+", default=[2, 3])
    m.add_argument("--vocab_size", type=int, default=D.EAD_DEFAULT_VOCAB)
    m.add_argument("--embed", action="store_true", help="OpenAI text-embedding-3-small spread")
    m.add_argument("--embed_model", default=D.EMBED_MODEL)
    m.add_argument("--n_permutations", type=int, default=1000)
    m.add_argument("--alternative", default="greater", choices=["greater", "less", "two-sided"])
    m.add_argument("--no_stopwords", dest="stopwords", action="store_false")
    m.add_argument(
        "--stratified_permutation",
        action="store_true",
        help="re-split within each value (default: pooled re-splits, App. G.3)",
    )
    m.add_argument(
        "--hf_tokenizer",
        default=None,
        help="HF tokenizer id/path of the generating model for lexical metrics",
    )
    m.add_argument("--seed", type=int, default=0)
    m.add_argument("--output", default=None)
    m.set_defaults(func=cmd_metrics)

    g = sub.add_parser("generate")
    g.add_argument("--model", required=True)
    g.add_argument("--out_dir", required=True)
    g.add_argument("--vectors", default=None)
    g.add_argument("--settings", nargs="+", default=["intrinsic", "prompted"])
    g.add_argument("--values", nargs="+", default=VALUES)
    g.add_argument("--language", default="en")
    g.add_argument("--n_per_value", type=int, default=None)
    g.add_argument("--coef", type=float, default=None)
    g.add_argument("--temperature", type=float, default=0.7, help="G.2: 0.3 / 0.7 / 1.0")
    g.add_argument("--top_p", type=float, default=1.0, help="G.2: 1.0 / 0.9 / 0.7 / 0.5")
    g.add_argument("--max_new_tokens", type=int, default=320)
    g.add_argument("--batch_size", type=int, default=64)
    g.add_argument("--seed", type=int, default=0)
    g.add_argument("--dtype", default="bfloat16")
    g.add_argument("--overwrite", action="store_true")
    g.set_defaults(func=cmd_generate)
    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
