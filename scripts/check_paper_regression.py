#!/usr/bin/env python3
"""Check reproduced Qwen2.5-7B headline metrics against rounded paper values."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any


def check(reference: dict[str, Any], measured: dict[str, Any]) -> list[str]:
    failures: list[str] = []
    if not isinstance(reference.get("metrics"), dict) or not reference["metrics"]:
        return ["reference metrics must be a nonempty object"]
    if not isinstance(measured.get("metrics"), dict):
        return ["measured metrics must be an object"]
    for name, expected in reference["metrics"].items():
        if name not in measured["metrics"]:
            failures.append(f"missing metric: {name}")
            continue
        actual = measured["metrics"][name]
        try:
            tolerance = finite_number(expected["absolute_tolerance"])
            if tolerance < 0:
                raise ValueError("absolute_tolerance must be nonnegative")
            reference_values = {
                condition: finite_number(expected[condition])
                for condition in ("intrinsic", "prompted")
            }
            measured_values = {
                condition: finite_number(actual[condition])
                for condition in ("intrinsic", "prompted")
            }
            order = expected["expected_order"]
            if order not in {"prompted_gt_intrinsic", "intrinsic_gt_prompted"}:
                raise ValueError("unknown expected_order")
        except (KeyError, TypeError, ValueError, OverflowError) as exc:
            failures.append(f"{name}: invalid metric ({exc})")
            continue
        for condition in ("intrinsic", "prompted"):
            error = abs(measured_values[condition] - reference_values[condition])
            if error > tolerance:
                failures.append(
                    f"{name}.{condition}: absolute error {error:.4f} exceeds {tolerance:.4f}"
                )
        intrinsic = measured_values["intrinsic"]
        prompted = measured_values["prompted"]
        if order == "prompted_gt_intrinsic" and prompted <= intrinsic:
            failures.append(f"{name}: expected prompted > intrinsic")
        if order == "intrinsic_gt_prompted" and intrinsic <= prompted:
            failures.append(f"{name}: expected intrinsic > prompted")
    return failures


def finite_number(value: Any) -> float:
    if isinstance(value, bool):
        raise ValueError("booleans are not measurements")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("measurements and tolerances must be finite")
    return number


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--measured", type=Path, required=True)
    parser.add_argument(
        "--reference",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "configs/paper_reference.json",
    )
    arguments = parser.parse_args()
    reference = json.loads(arguments.reference.read_text(encoding="utf-8"))
    measured = json.loads(arguments.measured.read_text(encoding="utf-8"))
    failures = check(reference, measured)
    if failures:
        raise SystemExit("paper regression failed:\n- " + "\n- ".join(failures))
    print("paper regression passed")


if __name__ == "__main__":
    main()
