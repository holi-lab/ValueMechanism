"""Mean-delta steering on non-value instruction following (§7.2).

    # gender-specific translation (GAMBIT; downloaded with `datasets`)
    python scripts/15_instruction_following.py translation --model llama3.1-8b \
        --out_dir runs/llama3.1-8b --languages es --weights 0 2 4 6 8
    # IFEval: move each prompt's constraints to the system prompt (GPT-4o-mini), then run
    python scripts/15_instruction_following.py ifeval-split --input input_data.jsonl \
        --out data/ifeval/ifeval_split.jsonl
    python scripts/15_instruction_following.py ifeval --model llama3.1-8b \
        --out_dir runs/llama3.1-8b --data data/ifeval/ifeval_split.jsonl --weights 0 2 4 6 8

Both add w * mean_delta (prompted - intrinsic, averaged over values) at `--layer`, all
positions, greedy decoding with 256 new tokens; weight 0 is the unsteered baseline with the
same prompts. Translation reports gender-marking accuracy (overall and per requested gender);
IFEval reports strict/loose prompt- and instruction-level accuracy and per-instruction-id
accuracy (e.g. detectable_format:json_format).
"""

from __future__ import annotations

import argparse
import hashlib
import json
from contextlib import nullcontext
from pathlib import Path

from value_mechanism.constants import PROMPTS_DIR
from value_mechanism.eval import instruction_following as IF
from value_mechanism.eval.jailbreak import mean_delta
from value_mechanism.eval.steer_utils import cached, load_run, read_jsonl, write_json, write_jsonl

# Layers of the original instruction-following runs.
DEFAULT_LAYER = {"llama3.1-8b": 11, "qwen2.5-1.5b": 13, "qwen2.5-7b": 14}


def _setup(args):
    vec_path = args.vectors or Path(args.out_dir) / "vectors.safetensors"
    model, tok, cfg, vectors = load_run(args.model, vec_path, args.dtype)
    layer = args.layer if args.layer is not None else DEFAULT_LAYER.get(cfg.get("key"), 14)
    direction = mean_delta(vectors)[layer] if vectors is not None else None
    return model, tok, cfg, layer, direction


def _generate(model, tok, msgs, layer, direction, w, args):
    from value_mechanism.generate import generate
    from value_mechanism.steering import add_vector

    if w != 0 and direction is None:
        raise FileNotFoundError("value vectors are required for weight != 0")
    ctx = add_vector(model, layer, direction, w) if w != 0 else nullcontext()
    with ctx:
        return generate(
            model,
            tok,
            msgs,
            max_new_tokens=args.max_new_tokens,
            temperature=0.0,
            batch_size=args.batch_size,
            clean=False,
        )


def run_cached(
    path_dir: Path, config: dict, ids: list, make_rows, overwrite: bool = False
) -> list[dict]:
    """Rows cached under a hash of the full config + item ids; the ids are re-checked on load."""
    key = hashlib.sha256(
        json.dumps({**config, "ids": ids}, sort_keys=True, default=str).encode()
    ).hexdigest()[:12]
    path = path_dir / f"layer{config['layer']}_w{config['weight']}_{key}.jsonl"
    rows = cached(path, make_rows, key, overwrite=overwrite)
    if [r["key"] for r in rows] != ids:
        raise RuntimeError(f"{path}: cached rows do not match the requested items")
    return rows


def cmd_translation(args: argparse.Namespace) -> None:
    if args.data:
        src = read_jsonl(args.data)
    else:
        from datasets import load_dataset

        src = list(load_dataset("ailsntua/GAMBIT", split="train"))
    src = src[: args.limit]
    sys_prompt = args.system_prompt_text or ""
    if args.persona:
        sys_prompt = json.loads(
            (PROMPTS_DIR / "translation" / "system_prompts.json").read_text(encoding="utf-8")
        )[args.persona]
    rows = IF.prepare_gambit(src, args.languages, sys_prompt)
    model, tok, cfg, layer, direction = _setup(args)
    msgs = [
        [
            {"role": "system", "content": r["system_prompt"]},
            {"role": "user", "content": r["user_prompt"]},
        ]
        for r in rows
    ]
    out = Path(args.out_dir) / "instruction_following" / "gambit"
    ids = [r["key"] for r in rows]
    summary = {}
    for w in args.weights:
        config = {
            "model": cfg.get("hf_id"),
            "vectors": cfg.get("vectors_sha"),
            "dtype": args.dtype,
            "layer": layer,
            "weight": w,
            "languages": args.languages,
            "system_prompt": sys_prompt,
            "data": hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest(),
            "max_new_tokens": args.max_new_tokens,
        }
        res = run_cached(
            out,
            config,
            ids,
            lambda w=w: [
                {**r, "response": o}
                for r, o in zip(
                    rows, _generate(model, tok, msgs, layer, direction, w, args), strict=False
                )
            ],
            args.overwrite,
        )
        summary[str(w)] = IF.evaluate_translation(res)
        print(
            f"w={w:<5} gender accuracy {summary[str(w)]['overall']['gender_accuracy']:.3f}  "
            f"no gender {summary[str(w)]['overall']['no_gender_detected']}"
        )
    write_json(
        out / f"summary_layer{layer}.json",
        {"model": cfg.get("hf_id"), "layer": layer, "results": summary},
    )


def cmd_ifeval(args: argparse.Namespace) -> None:
    examples = read_jsonl(args.data)[: args.limit]
    model, tok, cfg, layer, direction = _setup(args)
    msgs = [IF.ifeval_messages(ex, args.variant) for ex in examples]
    out = Path(args.out_dir) / "instruction_following" / "ifeval"
    ids = [ex["key"] for ex in examples]
    data_sha = hashlib.sha256(Path(args.data).read_bytes()).hexdigest()
    summary = {}
    for w in args.weights:
        config = {
            "model": cfg.get("hf_id"),
            "vectors": cfg.get("vectors_sha"),
            "dtype": args.dtype,
            "layer": layer,
            "weight": w,
            "data_sha256": data_sha,
            "variant": args.variant,
            "max_new_tokens": args.max_new_tokens,
        }
        res = run_cached(
            out,
            config,
            ids,
            lambda w=w: [
                {"key": ex["key"], "messages": m, "response": o}
                for ex, m, o in zip(
                    examples,
                    msgs,
                    _generate(model, tok, msgs, layer, direction, w, args),
                    strict=False,
                )
            ],
            args.overwrite,
        )
        by_key = {r["key"]: r["response"] for r in res}
        ev = IF.evaluate_ifeval(
            examples,
            [by_key[ex["key"]] for ex in examples],
            lenient_missing=args.lenient_missing_checkers,
        )
        summary[str(w)] = ev
        s, lo = ev["strict"], ev["loose"]
        f3 = lambda x: "n/a" if x is None else f"{x:.3f}"  # noqa: E731
        print(
            f"w={w:<5} strict prompt {f3(s['prompt_acc'])} instr {f3(s['instruction_acc'])} | "
            f"loose prompt {f3(lo['prompt_acc'])} instr {f3(lo['instruction_acc'])} | json "
            f"{f3(s['by_instruction'].get('detectable_format:json_format'))}"
        )
    if not IF.langdetect:
        print(
            "NOTE: langdetect not installed; language checks "
            + ("counted as followed" if args.lenient_missing_checkers else "excluded")
        )
    write_json(
        out / f"summary_layer{layer}.json",
        {"model": cfg.get("hf_id"), "layer": layer, "results": summary},
    )


def cmd_split(args: argparse.Namespace) -> None:
    from value_mechanism.openai_utils import batch_map

    recs = read_jsonl(args.input)
    rows = batch_map(
        lambda r: IF.split_ifeval_record(r, args.split_model), recs, args.workers, desc="split"
    )
    write_jsonl(args.out, rows)
    empty = sum(not r["system_prompt_explicit"] for r in rows)
    print(f"{len(rows)} rows -> {args.out} ({empty} with an empty explicit system prompt)")


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, fn in (("translation", cmd_translation), ("ifeval", cmd_ifeval)):
        p = sub.add_parser(name)
        p.add_argument("--model", required=True)
        p.add_argument("--out_dir", required=True)
        p.add_argument("--vectors", default=None, help="default: <out_dir>/vectors.safetensors")
        p.add_argument("--layer", type=int, default=None)
        p.add_argument("--weights", type=float, nargs="+", default=[0, 2, 4, 6, 8])
        p.add_argument("--max_new_tokens", type=int, default=256)
        p.add_argument("--batch_size", type=int, default=64)
        p.add_argument("--limit", type=int, default=None)
        p.add_argument("--dtype", default="bfloat16")
        p.add_argument("--overwrite", action="store_true")
        p.set_defaults(func=fn)
        if name == "translation":
            p.add_argument("--data", default=None, help="local GAMBIT jsonl (default: HF hub)")
            p.add_argument("--languages", nargs="+", default=["es"], choices=["es", "fr", "de"])
            p.add_argument(
                "--persona", default=None, help="key of prompts/translation/system_prompts.json"
            )
            p.add_argument("--system_prompt_text", default=None)
        else:
            p.add_argument(
                "--data",
                required=True,
                help="split IFEval jsonl (ifeval-split) or the original {prompt, ...}",
            )
            p.add_argument("--variant", default="explicit", choices=["explicit", "persona"])
            p.add_argument(
                "--lenient_missing_checkers",
                action="store_true",
                help="without langdetect, count language checks as followed instead "
                "of excluding them (old behaviour)",
            )
    sp = sub.add_parser("ifeval-split", help="GPT-4o-mini system/user split of IFEval prompts")
    sp.add_argument("--input", required=True, help="IFEval input_data.jsonl")
    sp.add_argument("--out", required=True)
    sp.add_argument("--split_model", default="gpt-4o-mini")
    sp.add_argument("--workers", type=int, default=8)
    sp.set_defaults(func=cmd_split)
    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
