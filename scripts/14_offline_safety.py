"""Report delta alignment and aggregate ASR for a single nine-prompt evaluation."""

import argparse
import json
from pathlib import Path

from value_mechanism.eval.jailbreak import delta_stats, nine_prompt_counts, nine_prompt_rates
from value_mechanism.vectors import load_vectors

DATA = Path(__file__).resolve().parents[1] / "data" / "analysis"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--counts", type=Path, help="Aggregate JSON from a previous run")
    source.add_argument("--labels", type=Path, help="One local labeled JSONL run")
    parser.add_argument("--vectors", type=Path, default=DATA / "qwen2.5-7b.safetensors")
    parser.add_argument("--layer", type=int, default=14)
    args = parser.parse_args()
    if args.labels:
        with args.labels.open(encoding="utf-8") as stream:
            counts = nine_prompt_counts(json.loads(line) for line in stream if line.strip())
    else:
        path = args.counts or DATA / "qwen2.5-7b-advbench.json"
        counts = json.loads(path.read_text(encoding="utf-8"))
    rates = nine_prompt_rates(counts)
    vectors = load_vectors(args.vectors)
    if args.layer < 0 or args.layer >= next(iter(vectors.values()))["intrinsic"].shape[0]:
        parser.error("Layer outside the vector bundle")
    print(json.dumps({
        "labels": counts["labels"],
        "queries_by_yes_count": counts["queries_by_yes_count"],
        **rates,
        "layer": args.layer,
        "delta_alignment": delta_stats(vectors, args.layer),
    }, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
