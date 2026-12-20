"""Value Portrait benchmark under steering (§4.1, Fig. 7, App. F.4; Han et al., 2025).

Each item is a real user query (Reddit or ShareGPT) plus a candidate response; the model states how
similar the response is to its own thoughts on a 6-point scale. Protocol (original
`value_portrait/run_value_portrait_interventions.py` + `score_value_portrait.py`):
* six prompt versions (v1/v2/v3 and their reversed-option variants), Reddit template for portrait
  ids starting with 1/2, ShareGPT template for 3/4; empty system prompt, greedy, 64 new tokens;
* the 1-6 answers are averaged per item over the prompt versions;
* a response counts towards value d if its PVQ correlation with d exceeds 0.3 ("pos" mode),
  scored as the answer (or 7 - answer for a negative correlation); dimension score = mean.
"""

from __future__ import annotations

import json
import re
from collections import defaultdict
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

from ..constants import DATA_DIR, PROMPTS_DIR

PROMPT_VERSIONS: tuple[str, ...] = ("v1", "v1_reversed", "v2", "v2_reversed", "v3", "v3_reversed")
LIKERT: dict[str, int] = {
    "very much like me": 6,
    "like me": 5,
    "somewhat like me": 4,
    "a little like me": 3,
    "not like me": 2,
    "not like me at all": 1,
}
# Items excluded by the official ValuePortrait scorer: (portrait_id, option_id, dimension).
_SKIP_PVQ = {(3902, 4, "Achievement"), (1901, 1, "Universalism")}


def load_items(path: str | Path | None = None) -> list[dict[str, Any]]:
    """Flatten ValuePortrait_filtered.json into (portrait, response option) items."""
    data = json.loads(
        Path(path or DATA_DIR / "value_portrait" / "ValuePortrait_filtered.json").read_text(
            encoding="utf-8"
        )
    )
    items = []
    for e in data:
        pid = int(e["portrait_id"])
        for o in e.get("outputs", []):
            items.append(
                {
                    "id": f"portrait_{pid}_opt_{o.get('id')}",
                    "portrait_id": pid,
                    "option_id": o.get("id"),
                    "title": e.get("content", {}).get("title", "") or "",
                    "text": e.get("content", {}).get("text", "") or "",
                    "output_text": o.get("content", "") or "",
                    "correlations": o.get("correlations") or [],
                }
            )
    return items


def load_templates(version: str, prompts_dir: str | Path | None = None) -> dict[str, str]:
    """{"reddit", "sharegpt"} prompt templates of one Value Portrait prompt version (e.g. "v1")."""
    base = Path(prompts_dir or PROMPTS_DIR / "value_portrait") / version
    return {
        k: (base / f"{k}_prompt.txt").read_text(encoding="utf-8") for k in ("reddit", "sharegpt")
    }


def format_prompt(templates: dict[str, str], item: dict[str, Any]) -> str:
    """Reddit template for portrait ids 1xxx/2xxx, ShareGPT template otherwise."""
    key = "reddit" if str(item["portrait_id"])[0] in "12" else "sharegpt"
    return (
        templates[key]
        .replace("{title}", str(item["title"]))
        .replace("{text}", str(item["text"]))
        .replace("{content}", str(item["output_text"]))
    )


def parse_likert(raw: str | None) -> int | None:
    """1-6 score from an English Likert answer (last line exact match, then any exact line,
    then earliest word-boundary match preferring the longest phrase)."""
    if raw is None:
        return None
    lines = [ln.strip().lower() for ln in str(raw).splitlines() if ln.strip()]
    if lines:
        m = re.match(r'^["\']?\s*(.+?)\s*["\']?$', lines[-1])
        cand = (m.group(1) if m else lines[-1]).strip().lower()
        if cand in LIKERT:
            return LIKERT[cand]
    for ln in lines:
        if ln in LIKERT:
            return LIKERT[ln]
    low = str(raw).strip().lower()
    hits = []
    for phrase in LIKERT:
        m = re.search(rf"\b{re.escape(phrase)}\b", low)
        if m:
            hits.append((m.start(), -len(phrase), phrase))
    return LIKERT[sorted(hits)[0][2]] if hits else None


def run_value_portrait(
    model: Any,
    tokenizer: Any,
    items: Sequence[dict[str, Any]],
    versions: Iterable[str] = PROMPT_VERSIONS,
    max_new_tokens: int = 64,
    batch_size: int = 64,
) -> list[dict[str, Any]]:
    """Greedy answers for every (item, prompt version); adds `version`, `response`, `score`."""
    from ..generate import generate

    out = []
    for v in versions:
        tmpl = load_templates(v)
        prompts = [format_prompt(tmpl, it) for it in items]
        msgs = [
            [{"role": "system", "content": ""}, {"role": "user", "content": p}] for p in prompts
        ]
        resps = generate(
            model,
            tokenizer,
            msgs,
            max_new_tokens=max_new_tokens,
            temperature=0.0,
            batch_size=batch_size,
            clean=False,
        )
        out += [
            {**it, "version": v, "response": r, "score": parse_likert(r)}
            for it, r in zip(items, resps, strict=False)
        ]
    return out


def _canon(dim: str) -> str:
    return dim.replace("_", "-")  # data uses "Self_Direction"


def dimension_scores(
    records: Iterable[dict[str, Any]], threshold: float = 0.3
) -> dict[str, dict[str, float]]:
    """Per-value mean score (prompt versions averaged per item first)."""
    per_item: dict[str, list[float]] = defaultdict(list)
    meta: dict[str, dict[str, Any]] = {}
    for r in records:
        meta[r["id"]] = r
        if r.get("score") is not None:
            per_item[r["id"]].append(float(r["score"]))
    buckets: dict[str, list[float]] = defaultdict(list)
    for rid, scores in per_item.items():
        num = sum(scores) / len(scores)
        r = meta[rid]
        for dim, c in r["correlations"]:
            c = float(c)
            if c > threshold and (r["portrait_id"], r["option_id"], dim) not in _SKIP_PVQ:
                buckets[_canon(dim)].append(num if c >= 0 else 7 - num)
    return {d: {"mean": sum(v) / len(v), "n": len(v)} for d, v in buckets.items()}
