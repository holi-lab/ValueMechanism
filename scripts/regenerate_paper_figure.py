#!/usr/bin/env python3
"""Render a dependency-free SVG of the four headline paired paper metrics."""

from __future__ import annotations

import argparse
import html
import json
from pathlib import Path
from typing import Any


def render(metrics: dict[str, dict[str, Any]]) -> str:
    width, height = 900, 560
    panel_width = 400
    colors = {"intrinsic": "#3b82f6", "prompted": "#f97316"}
    labels = {
        "pvq_questionnaire": "PVQ questionnaire Δ",
        "pvq_free_form": "PVQ free-form Δ",
        "distinct_3": "Distinct-3",
        "entropy_3": "Entropy-3",
    }
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        '<text x="450" y="35" text-anchor="middle" font-family="sans-serif" '
        'font-size="22" font-weight="bold">Value mechanism headline metrics</text>',
    ]
    for index, (name, values) in enumerate(metrics.items()):
        column, row = index % 2, index // 2
        x0, y0 = 45 + column * 440, 70 + row * 235
        baseline = y0 + 145
        maximum = max(float(values["intrinsic"]), float(values["prompted"])) * 1.18
        lines.extend(
            [
                f'<text x="{x0 + panel_width / 2}" y="{y0 + 18}" text-anchor="middle" '
                f'font-family="sans-serif" font-size="16">{html.escape(labels[name])}</text>',
                f'<line x1="{x0 + 45}" y1="{baseline}" x2="{x0 + 355}" y2="{baseline}" '
                'stroke="#334155"/>',
            ]
        )
        for bar_index, condition in enumerate(("intrinsic", "prompted")):
            value = float(values[condition])
            bar_height = 110 * value / maximum
            x = x0 + 95 + bar_index * 145
            y = baseline - bar_height
            lines.extend(
                [
                    f'<rect x="{x}" y="{y:.2f}" width="80" height="{bar_height:.2f}" '
                    f'fill="{colors[condition]}" rx="3"/>',
                    f'<text x="{x + 40}" y="{y - 7:.2f}" text-anchor="middle" '
                    f'font-family="sans-serif" font-size="14">{value:g}</text>',
                    f'<text x="{x + 40}" y="{baseline + 22}" text-anchor="middle" '
                    f'font-family="sans-serif" font-size="13">{condition.title()}</text>',
                ]
            )
    lines.append("</svg>")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--metrics", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    payload = json.loads(arguments.metrics.read_text(encoding="utf-8"))
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(render(payload["metrics"]), encoding="utf-8")


if __name__ == "__main__":
    main()
