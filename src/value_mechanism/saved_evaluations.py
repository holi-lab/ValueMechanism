"""Validate and aggregate saved PVQ steering results without new generations."""

from __future__ import annotations

import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Literal

import numpy as np

from .records import Condition
from .storage import write_json

BaselineMode = Literal["layer_zero", "shared_file"]


def validate_pvq_weights(weights: tuple[float, ...]) -> tuple[float, ...]:
    if (
        not weights
        or len(set(weights)) != len(weights)
        or not all(math.isfinite(weight) for weight in weights)
    ):
        raise ValueError("PVQ weights must be nonempty, unique, and finite")
    return weights


def pvq_files(
    directories: dict[Condition, Path],
    values: tuple[str, ...],
    layers: int,
    weights: tuple[float, ...],
    *,
    filename_suffix: str = "_non_system.json",
) -> list[tuple[Condition, str, int, float, Path]]:
    if filename_suffix not in {"_non_system.json", "_projL_0_q_0p98_non_system.json"}:
        raise ValueError("Unsupported saved PVQ filename suffix")
    validate_pvq_weights(weights)
    if layers < 1 or not values or len(set(values)) != len(values):
        raise ValueError("PVQ evaluation requires positive layers and unique nonempty values")
    return [
        (
            condition,
            value,
            layer,
            weight,
            directory
            / (
                f"{value}_grid_search_{value}_layer_{layer}_weight_"
                f"{str(float(weight)).replace('.', '_')}{filename_suffix}"
            ),
        )
        for condition, directory in sorted(directories.items())
        for value in values
        for layer in range(layers)
        for weight in weights
    ]


def pvq_input_files(
    directories: dict[Condition, Path],
    values: tuple[str, ...],
    layers: int,
    weights: tuple[float, ...],
    *,
    filename_suffix: str = "_non_system.json",
    baseline_mode: BaselineMode = "layer_zero",
) -> list[Path]:
    """Enumerate every source, including shared baselines, for hash-verified resume."""
    if set(directories) != set(Condition):
        raise ValueError("Saved PVQ evaluation requires both conditions")
    if baseline_mode not in {"layer_zero", "shared_file"}:
        raise ValueError("Unsupported PVQ baseline mode")
    if baseline_mode == "layer_zero" and 0.0 not in weights:
        raise ValueError("Layer-zero mode requires zero-weight baselines")
    if baseline_mode == "shared_file" and 0.0 in weights:
        raise ValueError("Shared-file baselines must not be duplicated as zero-weight runs")
    paths = {
        path
        for *_, path in pvq_files(
            directories, values, layers, weights, filename_suffix=filename_suffix
        )
    }
    if baseline_mode == "shared_file":
        paths.update(
            directory / f"{value}_baseline_non_system.json"
            for directory in directories.values()
            for value in values
        )
    return sorted(paths)


def _scores(
    path: Path, value: str, weight: float | Literal["baseline"]
) -> tuple[dict[str, float | None], float | None]:
    payload = json.loads(path.read_text())
    weight_matches = (
        payload["weight"] == "baseline"
        if weight == "baseline"
        else float(payload["weight"]) == weight
    )
    if payload["value"] != value or not weight_matches:
        raise ValueError(f"Saved PVQ file identity mismatch: {path}")
    if payload["system_prompt_used"]:
        raise ValueError(f"Expected non-system-prompted saved evaluation: {path}")
    scores: dict[str, float | None] = {}
    for row in payload["output_json"]:
        if row["value_dimension"] != value or row["system_prompt_used"]:
            raise ValueError(f"PVQ row condition/value mismatch: {path}")
        key = json.dumps([str(row["id"]), row["question"]], ensure_ascii=False)
        if key in scores:
            raise ValueError(f"Duplicate PVQ item/template: {path}")
        score = row.get("numeric_response")
        if score == -9999:
            score = None  # Author parser's explicit "unknown response" sentinel.
        if score is not None and (
            isinstance(score, bool)
            or not isinstance(score, (int, float))
            or not math.isfinite(score)
            or not 1 <= score <= 6
        ):
            raise ValueError(f"Invalid numeric PVQ response: {path}")
        scores[key] = float(score) if score is not None else None
    if not scores:
        raise ValueError(f"Empty saved PVQ evaluation: {path}")
    valid = [score for score in scores.values() if score is not None]
    mean = float(np.mean(valid)) if valid else None
    stored = payload["mean_score"]
    if stored == -9999:
        stored = None
    if (mean is None) != (stored is None) or (
        mean is not None and not math.isclose(mean, float(stored), rel_tol=1e-9, abs_tol=1e-9)
    ):
        raise ValueError(f"Saved PVQ mean disagrees with responses: {path}")
    if payload["fail_count"] != len(scores) - len(valid):
        raise ValueError(f"Saved PVQ fail count disagrees with responses: {path}")
    return scores, mean


def evaluate_saved_pvq(
    directories: dict[Condition, Path],
    values: tuple[str, ...],
    layers: int,
    weights: tuple[float, ...],
    output: Path,
    *,
    filename_suffix: str = "_non_system.json",
    baseline_mode: BaselineMode = "layer_zero",
) -> list[Path]:
    pvq_input_files(
        directories,
        values,
        layers,
        weights,
        filename_suffix=filename_suffix,
        baseline_mode=baseline_mode,
    )
    files = pvq_files(directories, values, layers, weights, filename_suffix=filename_suffix)
    baselines: dict[tuple[Condition, str, int], dict[str, float | None]] = {}
    baseline_rows: list[dict[str, Any]] = []
    if baseline_mode == "shared_file":
        for condition, directory in sorted(directories.items()):
            for value in values:
                path = directory / f"{value}_baseline_non_system.json"
                scores, mean = _scores(path, value, "baseline")
                for layer in range(layers):
                    baselines[condition, value, layer] = scores
                baseline_rows.append(
                    {
                        "condition": condition.value,
                        "value": value,
                        "source": str(path),
                        "n": len(scores),
                        "invalid": sum(score is None for score in scores.values()),
                        "mean_score": mean,
                    }
                )
    else:
        for condition, value, layer, weight, path in files:
            if weight == 0:
                scores, mean = _scores(path, value, weight)
                baselines[condition, value, layer] = scores
                baseline_rows.append(
                    {
                        "condition": condition.value,
                        "value": value,
                        "layer": layer,
                        "source": str(path),
                        "n": len(scores),
                        "invalid": sum(score is None for score in scores.values()),
                        "mean_score": mean,
                    }
                )
    rows = []
    curves: dict[tuple[Condition, float], list[float]] = defaultdict(list)
    raw_responses = failures = 0
    for condition, value, layer, weight, path in files:
        scores, mean = _scores(path, value, weight)
        baseline = baselines[condition, value, layer]
        if scores.keys() != baseline.keys():
            raise ValueError(f"Saved PVQ items do not match their unsteered baseline: {path}")
        deltas = [
            score - reference
            for key, score in scores.items()
            if score is not None and (reference := baseline[key]) is not None
        ]
        delta = float(np.mean(deltas)) if deltas else None
        invalid = sum(score is None for score in scores.values())
        raw_responses += len(scores)
        failures += invalid
        rows.append(
            {
                "condition": condition.value,
                "value": value,
                "layer": layer,
                "weight": weight,
                "n": len(scores),
                "invalid": invalid,
                "mean_score": mean,
                "paired_n": len(deltas),
                "paired_mean_delta": delta,
            }
        )
        if delta is not None:
            curves[condition, weight].append(delta)
        if len(rows) % 2000 == 0:
            print(f"pvq: validated {len(rows)}/{len(files)} saved runs", flush=True)
    with (output / "pvq_runs.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    curve_rows: list[dict[str, Any]] = [
        {
            "condition": condition.value,
            "weight": weight,
            "runs": len(deltas),
            "macro_mean_paired_delta": float(np.mean(deltas)),
        }
        for (condition, weight), deltas in sorted(curves.items())
    ]
    write_json(
        output / "pvq_summary.json",
        {
            "source": "saved-author-PVQ-steering-runs",
            "runs": len(rows),
            "saved_response_rows": raw_responses,
            "invalid_responses": failures,
            "new_generations": 0,
            "paid_api_calls": 0,
            "baseline_mode": baseline_mode,
            "steering_weights": list(weights),
            "unique_baseline_files": len({row["source"] for row in baseline_rows}),
            "baseline_saved_response_rows": sum(row["n"] for row in baseline_rows),
            "baseline_invalid_responses": sum(row["invalid"] for row in baseline_rows),
            "baseline_included_in_run_totals": baseline_mode == "layer_zero",
            "curves": curve_rows,
            "interpretation": (
                "Paired differences match exact item ID and question to an unsteered baseline "
                "within each historical condition/value/layer. Curves macro-average valid run "
                "deltas across values/layers; templates and layers are not independent samples. "
                "Shared-file baselines are counted once per source file, separately from "
                "steering runs, and are reused across layers without synthetic zero-weight rows. "
                "Historical files lack extraction/checkpoint hashes; attribution to imported "
                "vectors and weights is by author directory, not independently established."
            ),
        },
    )
    # A deterministic static scientific plot; no external rendering or assets.
    minimum, maximum = min(weights), max(weights)
    span = maximum - minimum or 1
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 760 440">',
        '<rect width="760" height="440" fill="white"/>',
        '<g font-family="sans-serif" font-size="14" fill="#222">',
        '<text x="60" y="25">Saved PVQ steering: mean paired score change</text>',
    ]
    for tick in range(-5, 6):
        y = 220 - tick * 32
        svg.append(f'<path d="M60 {y} H720" stroke="#ddd"/>')
        svg.append(f'<text x="25" y="{y + 5}">{tick}</text>')
    for condition, color in [(Condition.INTRINSIC, "#2563eb"), (Condition.PROMPTED, "#d97706")]:
        points = " ".join(
            f"{60 + (row['weight'] - minimum) / span * 660:.2f},"
            f"{220 - row['macro_mean_paired_delta'] * 32:.2f}"
            for row in curve_rows
            if row["condition"] == condition.value
        )
        svg.append(f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="2"/>')
        x = 60 if condition == Condition.INTRINSIC else 230
        svg.append(f'<text x="{x}" y="420" fill="{color}">{condition.value}</text>')
    svg.extend(
        [
            f'<text x="60" y="400">{minimum:g}</text>',
            f'<text x="700" y="400">{maximum:g}</text>',
            '<text x="310" y="400">Steering weight</text>',
            "</g></svg>",
        ]
    )
    (output / "pvq_curve.svg").write_text("\n".join(svg))
    write_json(output / "pvq_baselines.json", {"mode": baseline_mode, "files": baseline_rows})
    return [
        output / name
        for name in ("pvq_runs.csv", "pvq_summary.json", "pvq_curve.svg", "pvq_baselines.json")
    ]
