"""Step 1: build the 5 x 100 value-eliciting system prompts per value (§3.4, App. C.1).

python scripts/01_build_system_prompts.py --out_dir runs/qwen2.5-7b
# optionally re-generate the 100 definitions per value with GPT-4o-mini first:
python scripts/01_build_system_prompts.py --out_dir runs/new --regenerate_definitions
# App. G.5 implicit prompts (PVQ-40 items rewritten as behavioral rules; no API call), for a
# separate run whose step 02-04 "prompted" vectors are the implicit vectors:
python scripts/01_build_system_prompts.py --out_dir runs/qwen2.5-7b-implicit --implicit
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from value_mechanism.constants import VALUES
from value_mechanism.system_prompts import (
    build_implicit_system_prompts,
    build_system_prompts,
    generate_definitions,
    load_definitions,
)


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--values", nargs="*", default=VALUES)
    ap.add_argument("--definitions_dir", default=None, help="default: data/value_definitions")
    ap.add_argument(
        "--regenerate_definitions",
        action="store_true",
        help="call GPT-4o-mini to create new definitions (written to out_dir/value_definitions)",
    )
    ap.add_argument("--definition_model", default="gpt-4o-mini")
    ap.add_argument(
        "--implicit",
        action="store_true",
        help="App. G.5: implicit prompts from the value's PVQ-40 items instead",
    )
    args = ap.parse_args()
    if args.implicit and args.regenerate_definitions:
        ap.error("--implicit does not use definitions")

    out = Path(args.out_dir)
    (out / "system_prompts").mkdir(parents=True, exist_ok=True)
    for value in args.values:
        if args.implicit:
            prompts = build_implicit_system_prompts(value)
        elif args.regenerate_definitions:
            defs = generate_definitions(value, model=args.definition_model)
            def_dir = out / "value_definitions"
            def_dir.mkdir(exist_ok=True)
            (def_dir / f"{value}.json").write_text(
                json.dumps({"value": value, "definitions": defs}, indent=2, ensure_ascii=False)
            )
            prompts = build_system_prompts(value, defs)
        else:
            prompts = build_system_prompts(value, load_definitions(value, args.definitions_dir))
        with open(out / "system_prompts" / f"{value}.jsonl", "w", encoding="utf-8") as f:
            for p in prompts:
                f.write(json.dumps(p, ensure_ascii=False) + "\n")
        print(f"{value}: {len(prompts)} system prompts")


if __name__ == "__main__":
    main()
