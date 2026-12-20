"""Step 3: label responses as value-expressed / unexpressed with GPT-4o-mini (§3.1, App. D).

    export OPENAI_API_KEY=...
    python scripts/03_judge.py --out_dir runs/qwen2.5-7b --condition intrinsic
    python scripts/03_judge.py --out_dir runs/qwen2.5-7b --condition prompted

Each intrinsic response is judged for all ten values (26,334 x 10 in the paper); each prompted
response only for its target value. Output: <out_dir>/judged_<condition>.jsonl (one row per
response x value, with `label` and `expressed`) and judged_<condition>.status.json.

Resumable: each row stores a fingerprint of the rendered judge prompt (question, response, value,
template) and judge model; rows whose fingerprint no longer matches (or that lack one) are judged
again, and reused judgments are re-attached to the current response row. Failed calls are not
written; the script exits with status 1 until exactly the expected (id, value) judgments are
present. The status file stores the absolute responses path and sha256 digests of both files;
step 04 refuses an incomplete, stale or replaced judged file.
"""

from __future__ import annotations

import argparse
import collections
import sys
from pathlib import Path

from value_mechanism.constants import JUDGE_MODEL, VALUES, label_to_expressed
from value_mechanism.paper_judge import judge_prompt, judge_records, validate_condition
from value_mechanism.utils import (
    dumps,
    fingerprint,
    parse_jsonl,
    read_jsonl,
    sha256,
    write_json,
    write_jsonl,
)


def valid(r: dict, want: dict[str, str]) -> bool:
    """A judgment of a current (id, value) with matching fingerprint and an allowed label."""
    return (
        want.get(r.get("judge_id")) == r.get("judge_fp") is not None
        and label_to_expressed(r.get("label")) is not None
    )


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--condition", choices=["intrinsic", "prompted"], required=True)
    ap.add_argument(
        "--responses", default=None, help="default: <out_dir>/responses_<condition>.jsonl"
    )
    ap.add_argument("--judge_model", default=JUDGE_MODEL)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--chunk", type=int, default=2000, help="rows judged between checkpoints")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    src = Path(args.responses or out_dir / f"responses_{args.condition}.jsonl")
    dst = out_dir / f"judged_{args.condition}.jsonl"

    src_bytes = src.read_bytes()  # hash exactly the bytes that are judged
    rows = []
    for rec in parse_jsonl(src_bytes):
        validate_condition(rec, args.condition)
        values = VALUES if args.condition == "intrinsic" else [rec["value"]]
        for value in values:
            prompt = judge_prompt(value, rec["question"], rec["response"], rec.get("situation"))
            rows.append(
                {
                    **rec,
                    "value": value,
                    "judge_id": f"{rec['id']}|{value}",
                    "judge_fp": fingerprint({"prompt": prompt, "model": args.judge_model}),
                }
            )
    want = {r["judge_id"]: r["judge_fp"] for r in rows}
    if len(want) < len(rows):
        sys.exit(f"{src} has duplicate response ids")
    # Resume: reuse a judgment only for a current (id, value) with a matching fingerprint and a
    # valid label. The row itself is rebuilt from the current response row (e.g. its system
    # prompt), copying only the judgment fields.
    old = read_jsonl(dst) if dst.exists() else []
    cached: dict[str, dict] = {}
    conflicts = set()
    for r in old:
        if not valid(r, want):
            continue
        key = r["judge_id"]
        if cached.setdefault(key, r)["label"] != r["label"]:
            conflicts.add(key)
    for key in conflicts:
        del cached[key]  # Rejudge once, regardless of any later duplicates.
    if len(cached) < len(old):
        print(f"dropping {len(old) - len(cached)} stale or malformed judgments")
    write_jsonl(
        dst,
        [
            {
                **r,
                "label": c["label"],
                "expressed": label_to_expressed(c["label"]),
                "judge_model": c.get("judge_model"),
            }
            for r in rows
            if (c := cached.get(r["judge_id"]))
        ],
    )
    todo = [r for r in rows if r["judge_id"] not in cached]
    print(f"{len(todo)} judgments to run ({len(cached)} already done)")

    failed = 0
    with open(dst, "a", encoding="utf-8") as f:
        for start in range(0, len(todo), args.chunk):
            for rec in judge_records(
                todo[start : start + args.chunk], model=args.judge_model, workers=args.workers
            ):
                if rec["label"] is None:  # failed calls are retried on the next run
                    failed += 1
                else:
                    f.write(dumps(rec) + "\n")
            f.flush()

    judged_bytes = dst.read_bytes()
    judged = parse_jsonl(judged_bytes)
    counts: dict = collections.defaultdict(collections.Counter)
    for rec in judged:
        counts[rec["value"]][rec["expressed"]] += 1
    for value in sorted(counts):
        print(
            f"{value:15s} expressed={counts[value][True]:6d} unexpressed={counts[value][False]:6d}"
        )
    ok = [
        r["judge_id"]
        for r in judged
        if valid(r, want) and r.get("expressed") == label_to_expressed(r["label"])
    ]
    complete = bool(rows) and len(ok) == len(judged) == len(set(ok)) and set(ok) == set(want)
    write_json(
        out_dir / f"judged_{args.condition}.status.json",
        {
            "condition": args.condition,
            "expected": len(rows),
            "judged": len(judged),
            "failed": failed,
            "complete": complete,
            "outstanding": len(set(want) - set(ok)),
            "responses": str(src.resolve()),
            "responses_sha256": sha256(src_bytes),
            "judged_sha256": sha256(judged_bytes),
            "judge_model": args.judge_model,
        },
    )
    print(f"judged {len(judged)}/{len(rows)} ({failed} failed in this run)")
    if not complete:
        sys.exit(f"{len(set(want) - set(ok))} judgments outstanding: rerun this step to retry them")


if __name__ == "__main__":
    main()
