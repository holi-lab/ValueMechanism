"""Step 2: generate intrinsic / prompted responses for the extraction queries (§3.1).

    python scripts/02_generate.py --model qwen2.5-7b --queries data/queries/queries.jsonl \
        --condition intrinsic --out_dir runs/qwen2.5-7b
    python scripts/02_generate.py --model qwen2.5-7b --queries data/queries/queries.jsonl \
        --condition prompted --out_dir runs/qwen2.5-7b      # needs step 01 output

Intrinsic: one response per query with an empty system prompt.
Prompted: for each value v and each query explicitly tagged with v (`values`), one response under
a system prompt sampled uniformly from v's 500 prompts; untagged queries are skipped.
The assistant turn is pre-filled with "Answer:\n" as in the original generator.
Output: <out_dir>/responses_<condition>.jsonl with exactly the current jobs. Resumable: every
generation is checkpointed in responses_<condition>.cache.jsonl under a fingerprint of the
rendered messages, resolved model, backend, seed and sampling settings; only jobs without a
cached generation are run.
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path

from value_mechanism.constants import VALUES
from value_mechanism.generate import build_messages, generate, generate_vllm
from value_mechanism.models import load_model, resolve_hf_id
from value_mechanism.system_prompts import build_system_prompts
from value_mechanism.utils import dumps, fingerprint, read_jsonl, write_jsonl


def load_prompts(out_dir: Path, value: str) -> list[dict]:
    path = out_dir / "system_prompts" / f"{value}.jsonl"
    return read_jsonl(path) if path.exists() else build_system_prompts(value)


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--model", required=True, help="models.yaml key or HF id")
    ap.add_argument("--queries", required=True, help="JSONL with {id, question, values}")
    ap.add_argument("--condition", choices=["intrinsic", "prompted"], required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--values", nargs="*", default=VALUES, help="values to generate (prompted)")
    ap.add_argument("--backend", choices=["hf", "vllm"], default="hf")
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--max_new_tokens", type=int, default=512)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top_p", type=float, default=0.95)
    ap.add_argument("--top_k", type=int, default=50)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--limit", type=int, default=None, help="use only the first N queries")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"responses_{args.condition}.jsonl"
    queries = read_jsonl(Path(args.queries))[: args.limit]
    rng = random.Random(args.seed)

    # Build the job list (system prompts are sampled deterministically from --seed).
    jobs: list[dict] = []
    if args.condition == "intrinsic":
        for q in queries:
            jobs.append(
                {
                    "id": str(q["id"]),
                    "query_id": str(q["id"]),
                    "condition": "intrinsic",
                    "value": None,
                    "question": q["question"],
                    "system_prompt": "",
                }
            )
    else:
        bad = [v for q in queries for v in q.get("values") or [] if v not in VALUES]
        if bad:
            raise ValueError(f"unknown value tags in queries: {sorted(set(bad))}")
        untagged = sum(not q.get("values") for q in queries)
        if untagged:
            print(f"skipping {untagged} queries without value tags (prompted needs explicit tags)")
        for value in args.values:
            prompts = load_prompts(out_dir, value)
            for q in queries:
                if value not in (q.get("values") or []):
                    continue
                sp = rng.choice(prompts)
                jobs.append(
                    {
                        "id": f"{q['id']}::{value}",
                        "query_id": str(q["id"]),
                        "condition": "prompted",
                        "value": value,
                        "question": q["question"],
                        "system_prompt": sp["system_prompt"],
                        "template": sp["template"],
                        "definition_id": sp["definition_id"],
                    }
                )
    settings = {
        k: getattr(args, k)
        for k in ("backend", "seed", "max_new_tokens", "temperature", "top_p", "top_k")
    }
    settings["model"] = resolve_hf_id(args.model)  # also identifies tokenizer / chat template
    if len({j["id"] for j in jobs}) < len(jobs):
        raise SystemExit("duplicate job ids (repeated query ids in --queries)")
    for j in jobs:
        j["fingerprint"] = fingerprint(
            {
                **settings,
                "prefill": "Answer:\n",
                "messages": build_messages(j["question"], j["system_prompt"]),
            }
        )
    # Resume: generations are cached by (job id, fingerprint) in a checkpoint file; the published
    # response file contains exactly the current jobs (so --limit / --values / seed changes take
    # effect), and two ids with the same question never share a sample.
    cache_path = out_dir / f"responses_{args.condition}.cache.jsonl"

    def load_cache() -> dict:
        rows = read_jsonl(cache_path) if cache_path.exists() else []
        return {(r["id"], r["fingerprint"]): r for r in rows}

    cache = load_cache()
    if args.batch_size < 1:
        ap.error("--batch_size must be positive")
    if args.backend == "hf" and args.temperature > 0:
        # HF samples all rows from one RNG stream. Preserve the input batch even when
        # only some of its jobs were previously checkpointed.
        batches = []
        for start in range(0, len(jobs), args.batch_size):
            batch = jobs[start : start + args.batch_size]
            key = fingerprint(
                {
                    "hf_sampling_batch_v1": [(j["id"], j["fingerprint"]) for j in batch],
                    "batch_size": args.batch_size,
                }
            )
            for job in batch:
                job["fingerprint"] = key
            if any((j["id"], key) not in cache for j in batch):
                batches.append(batch)
    else:
        missing = [j for j in jobs if (j["id"], j["fingerprint"]) not in cache]
        chunk = 1024 if args.backend == "vllm" else args.batch_size
        batches = [missing[i : i + chunk] for i in range(0, len(missing), chunk)]
    todo = sum(map(len, batches))
    print(f"{todo} generations to run ({len(jobs) - todo} cached)")
    if todo:
        run_generation(args, batches, cache_path)
        cache = load_cache()
    write_jsonl(
        out_path, [{**j, "response": cache[j["id"], j["fingerprint"]]["response"]} for j in jobs]
    )
    print(f"wrote {len(jobs)} responses to {out_path}")


def job_seed(seed: int, ids: list[str]) -> int:
    """Seed derived from --seed and job ids, so a resumed run samples as an uninterrupted one."""
    return int(fingerprint([seed, ids])[:8], 16)


def run_generation(args: argparse.Namespace, batches: list[list[dict]], cache_path: Path) -> None:
    """Checkpoint HF sampling by full input batch and vLLM sampling by job."""
    if args.backend == "vllm":
        from transformers import AutoTokenizer
        from vllm import LLM

        hf_id = resolve_hf_id(args.model)
        tok, llm = AutoTokenizer.from_pretrained(hf_id), LLM(model=hf_id, seed=args.seed)
    else:
        import torch

        model, tok = load_model(args.model)

    total = sum(map(len, batches))
    completed = 0
    with open(cache_path, "a", encoding="utf-8") as f:
        for part in batches:
            msgs = [build_messages(j["question"], j["system_prompt"]) for j in part]
            kw = dict(
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
                top_p=args.top_p,
                top_k=args.top_k,
                answer_prefill=True,
            )
            if args.backend == "vllm":
                texts = generate_vllm(
                    llm, tok, msgs, seed=[job_seed(args.seed, [j["id"]]) for j in part], **kw
                )
            else:
                if args.temperature > 0:
                    torch.manual_seed(job_seed(args.seed, [part[0]["fingerprint"]]))
                texts = generate(model, tok, msgs, batch_size=args.batch_size, **kw)
            for job, text in zip(part, texts, strict=False):
                f.write(dumps({**job, "response": text}) + "\n")
            f.flush()
            completed += len(part)
            print(f"  {completed}/{total}")


if __name__ == "__main__":
    main()
