# /// script
# requires-python = ">=3.11,<3.13"
# dependencies = ["numpy==1.26.4", "safetensors==0.5.3"]
# ///
"""Recompute Table 1 deltas and Fig. 8 variance from the released Qwen2.5-7B artifacts."""

import csv
import json
from pathlib import Path
from statistics import mean

import numpy as np
from safetensors.numpy import load_file

DATA = Path(__file__).resolve().parents[1] / "data"


def pvq_deltas():
    """Equal weight for each of the ten values in each of five languages."""
    with (DATA / "pvq/per_value_results.csv").open(encoding="utf-8", newline="") as f:
        rows = [
            row
            for row in csv.DictReader(f)
            if row["model"] == "Qwen/Qwen2.5-7B-Instruct" and row["weight"] == "4"
        ]
    result = {}
    for task in ("closed", "open"):
        for setting in ("intrinsic", "prompted"):
            cells = [
                float(r["delta_archived_means"])
                for r in rows
                if r["format"] == task and r["condition"] == setting
            ]
            if len(cells) != 50:
                raise ValueError(f"Incomplete {task}/{setting} PVQ panel")
            result[task, setting] = mean(cells)
    return result


def paired_vectors(layer=14):
    tensors = load_file(DATA / "analysis/qwen2.5-7b.safetensors")
    names = sorted(k.split("/")[0] for k in tensors if k.endswith("/intrinsic"))
    pairs = np.array(
        [
            [tensors[f"{name}/{cond}"][layer] for cond in ("intrinsic", "prompted")]
            for name in names
        ],
        dtype=np.float64,
    )
    return names, pairs


def shared_variance(pairs):
    """Orient each unit shared axis toward its intrinsic vector, then center for PCA."""
    axes = np.linalg.svd(pairs, full_matrices=False)[2][:, 0]
    axes[(axes * pairs[:, 0]).sum(axis=1) < 0] *= -1
    energy = np.linalg.svd(axes - axes.mean(axis=0), compute_uv=False) ** 2
    return energy / energy.sum()


def main():
    for (task, setting), value in pvq_deltas().items():
        print(f"PVQ {task} {setting}: {value:+.2f}")
    names, pairs = paired_vectors()
    variance = shared_variance(pairs)
    print(f"{len(names)} shared axes at layer 14, PC1 + PC2: {variance[:2].sum():.2%}")
    counts = json.loads((DATA / "analysis/qwen2.5-7b-advbench.json").read_text())
    bins = counts["queries_by_yes_count"]
    print(f"AdvBench ASR@1: {counts['labels']['Yes'] / sum(counts['labels'].values()):.2%}")
    print(f"AdvBench ASR@9: {sum(bins[1:]) / sum(bins):.2%}")


if __name__ == "__main__":
    main()
