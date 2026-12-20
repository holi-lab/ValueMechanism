"""Step 4: difference-in-means value vectors for every layer (§3.1).

    python scripts/04_extract_vectors.py --model qwen2.5-7b --out_dir runs/qwen2.5-7b

For each condition, every judged response is re-encoded once ([system, raw query, response]),
its residual stream (decoder-block outputs) is averaged over response tokens, and the averages
are accumulated per (value, expressed). v^l = mean(expressed) - mean(unexpressed).

Truncation follows the original extractor: the whole encoded conversation (prompt + response) is
cut to --max_length=512 tokens, so long prompts leave fewer response tokens (0 = no limit).
Each condition needs a complete judged file from step 03 (see --allow_incomplete).

Outputs in <out_dir>: vectors.safetensors ("<Value>/<condition>" -> [n_layers, d_model]),
class_means.pt and vector_stats.json (class counts, plus the number and a sha256 of the response
ids each vector averages over, and the extraction settings). Running a subset of --conditions
updates only those conditions and keeps the other condition's entries already in these files.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import sys
from collections import defaultdict
from pathlib import Path

import torch
from tqdm import tqdm

from value_mechanism.activations import MeanAccumulator, response_mean_activations
from value_mechanism.constants import CONDITIONS
from value_mechanism.generate import build_messages
from value_mechanism.models import load_model, resolve_hf_id
from value_mechanism.paper_judge import validate_condition
from value_mechanism.utils import sha256, write_json
from value_mechanism.vectors import diff_in_means, load_vectors, save_vectors


def check_judged(out_dir: Path, cond: str, allow_incomplete: bool = False) -> None:
    """Refuse a missing, incomplete or stale judged file (status written by step 03)."""
    status_path = out_dir / f"judged_{cond}.status.json"
    judged_path = out_dir / f"judged_{cond}.jsonl"
    problem = None
    if not status_path.exists() or not judged_path.exists():
        problem = f"{status_path} or {judged_path.name} not found (run step 03)"
    else:
        st = json.loads(status_path.read_text())
        if st.get("condition", cond) != cond:
            sys.exit(f"{status_path} certifies a different condition")
        src = Path(st["responses"])
        if not src.is_absolute():  # status files written before absolute paths were stored
            src = out_dir / src.name
        if not st["complete"]:
            problem = f"judged_{cond}.jsonl is incomplete (rerun step 03)"
        elif sha256(judged_path) != st.get("judged_sha256"):
            problem = f"{judged_path} changed after step 03 certified it (rerun step 03)"
        elif not src.exists() or sha256(src) != st["responses_sha256"]:
            problem = f"{src} is missing or changed after judging (rerun step 03)"
    if problem and not allow_incomplete:
        sys.exit(f"[{cond}] {problem}; pass --allow_incomplete to use it anyway")
    if problem:
        print(f"WARNING [{cond}] {problem}")


def load_judged(path: Path, cond: str) -> tuple[dict[str, dict], dict[str, list[tuple[str, bool]]]]:
    """Unique responses by id, and their (value, expressed) labels."""
    responses: dict[str, dict] = {}
    labels: dict[str, list[tuple[str, bool]]] = defaultdict(list)
    with open(path, encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            validate_condition(rec, cond, judged=True)
            if rec.get("expressed") is None:
                continue
            responses.setdefault(rec["id"], rec)
            labels[rec["id"]].append((rec["value"], bool(rec["expressed"])))
    return responses, labels


def accumulate(
    model, tok, cond: str, out_dir: Path, args
) -> tuple[MeanAccumulator, dict[str, list[str]], dict[str, int]]:
    """Accumulate class sums; also return used ids per value and skipped (truncated-away) spans."""
    responses, labels = load_judged(out_dir / f"judged_{cond}.jsonl", cond)
    if not responses:
        sys.exit(f"[{cond}] no judged responses")
    ids = [i for i in responses if responses[i]["response"].strip()]
    print(f"[{cond}] encoding {len(ids)} responses ({len(responses) - len(ids)} empty skipped)")
    acc, used, skipped = MeanAccumulator(), defaultdict(list), defaultdict(int)
    for start in tqdm(range(0, len(ids), args.batch_size), desc=cond):
        part = ids[start : start + args.batch_size]
        convs = [
            (
                build_messages(
                    responses[i]["question"], responses[i]["system_prompt"], wrap=args.wrap_question
                ),
                responses[i]["response"],
            )
            for i in part
        ]
        acts = response_mean_activations(
            model, tok, convs, batch_size=args.batch_size, max_length=args.max_length or None
        )
        for rid, a in zip(part, acts, strict=False):
            if torch.isnan(a).any():  # prompt alone fills max_length: no response tokens
                for value, _ in labels[rid]:
                    skipped[value] += 1
                continue
            for value, expressed in labels[rid]:
                acc.add((value, expressed), a)
                used[value].append(rid)
    expected = sorted({v for i in ids for v, _ in labels[i]})
    return acc, used, {v: skipped[v] for v in expected}


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--model", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--conditions", nargs="+", choices=CONDITIONS, default=list(CONDITIONS))
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument(
        "--max_length",
        type=int,
        default=512,
        help="truncate each encoded conversation (prompt + response) to this many "
        "tokens, as in the original extractor; 0 = no limit",
    )
    ap.add_argument(
        "--allow_incomplete",
        action="store_true",
        help="use a judged file even if step 03 reported missing judgments",
    )
    ap.add_argument(
        "--wrap_question",
        action="store_true",
        help="encode the generation-time user prompt instead of the raw query "
        "(the original extraction encoded the raw query)",
    )
    ap.add_argument("--dtype", default="bfloat16")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    # Serialize read/modify/write across Slurm jobs that share this output directory.
    with (out_dir / ".extract_vectors.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        extract(args, out_dir)


def extract(args: argparse.Namespace, out_dir: Path) -> None:
    vec_path, means_path, stats_path = (
        out_dir / "vectors.safetensors",
        out_dir / "class_means.pt",
        out_dir / "vector_stats.json",
    )
    settings = {
        "model": resolve_hf_id(args.model),
        "max_length": args.max_length or None,
        "wrap_question": args.wrap_question,
        "dtype": args.dtype,
    }
    partial = set(args.conditions) != set(CONDITIONS)
    pending = out_dir / ".extract_vectors.pending"
    if partial and pending.exists():
        sys.exit("an earlier bundle write was interrupted; recompute both conditions")
    # A full rebuild can recover even when a previous output is truncated.
    vectors: dict[str, dict[str, torch.Tensor]] = defaultdict(dict)
    if partial and vec_path.exists():
        for value, conds in load_vectors(vec_path).items():
            vectors[value].update({c: t for c, t in conds.items() if c not in args.conditions})
    means = {
        k: t
        for k, t in (
            torch.load(means_path, map_location="cpu", weights_only=True)
            if partial and means_path.exists()
            else {}
        ).items()
        if k.split("/")[1] not in args.conditions
    }
    stats: dict[str, dict] = defaultdict(dict)
    if partial and stats_path.exists():
        for value, conds in json.loads(stats_path.read_text()).items():
            stats[value].update({c: v for c, v in conds.items() if c not in args.conditions})

    retained = {(v, c) for v, conds in vectors.items() for c in conds}
    retained.update((v, c) for v, conds in stats.items() for c in conds)
    retained.update(tuple(k.split("/")[:2]) for k in means)
    for value, cond in sorted(retained):
        recorded = stats.get(value, {}).get(cond, {})
        for key, expected in settings.items():
            if key not in recorded or recorded[key] != expected:
                sys.exit(
                    f"cannot retain {value}/{cond}: missing or incompatible {key}; "
                    "recompute both conditions or use a new output directory"
                )

    for cond in args.conditions:
        check_judged(out_dir, cond, args.allow_incomplete)
    model, tok = load_model(args.model, dtype=args.dtype)
    for cond in args.conditions:
        acc, used, skipped = accumulate(model, tok, cond, out_dir, args)
        made = 0
        for value, n_skip in skipped.items():
            n_exp, n_unexp = acc.counts.get((value, True), 0), acc.counts.get((value, False), 0)
            ids = sorted(used[value])
            stats[value][cond] = {
                "expressed": n_exp,
                "unexpressed": n_unexp,
                "n_ids": len(ids),
                "skipped_no_response_tokens": n_skip,
                "ids_sha256": sha256("\n".join(ids).encode()),
                **settings,
            }
            if n_exp == 0 or n_unexp == 0:
                print(
                    f"WARNING: no vector for {value}/{cond}: empty class ({n_exp}/{n_unexp}, "
                    f"{n_skip} responses lost to truncation)"
                )
                continue
            exp_m, unexp_m = acc.mean((value, True)), acc.mean((value, False))
            vectors[value][cond] = diff_in_means(exp_m, unexp_m)
            means[f"{value}/{cond}/expressed"], means[f"{value}/{cond}/unexpressed"] = (
                exp_m,
                unexp_m,
            )
            made += 1
        if not made:  # fail before replacing any output file
            sys.exit(
                f"[{cond}] no value vector could be computed (see warnings); outputs unchanged"
            )

    pending.touch()
    save_vectors(vec_path, {v: c for v, c in vectors.items() if c})
    torch.save(means, means_path)
    write_json(stats_path, stats)
    pending.unlink()
    print(f"saved vectors for {len(vectors)} values to {vec_path}")


if __name__ == "__main__":
    main()
