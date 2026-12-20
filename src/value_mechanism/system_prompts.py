"""Value-eliciting system prompts (§3.4, App. C.1): 5 templates x 100 augmented definitions.

Definitions were augmented with GPT-4o-mini (10 definitions per call, temperature 0.8, JSON mode,
10 calls per value); supply local `data/value_definitions/<Value>.json` files or regenerate them.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from .constants import DATA_DIR, PROMPTS_DIR, VALUES

TEMPLATE_DIR = PROMPTS_DIR / "system_prompt_templates"
# Template order follows App. C.1 (templates 1-5).
TEMPLATE_NAMES: list[str] = [
    "1_from_values_to_opinions",
    "2_quantifying_persona_effect",
    "3_whose_opinions_bio",
    "4_whose_opinions_portray",
    "5_whose_opinions_qa",
]


def load_templates() -> dict[str, str]:
    """Raw template text keyed by name (placeholders: {value_dimension}, {value_definition} or
    {value_description})."""
    return {n: (TEMPLATE_DIR / f"{n}.txt").read_text(encoding="utf-8") for n in TEMPLATE_NAMES}


def fill_template(template: str, value: str, definition: str) -> str:
    """Fill a template exactly as the original generator did (plain string replacement)."""
    return (
        template.replace("{value_dimension}", value)
        .replace("{value_definition}", definition)
        .replace("{value_description}", definition)
    )


def load_definitions(value: str, definitions_dir: str | Path | None = None) -> list[str]:
    """The 100 augmented definitions for `value`."""
    path = Path(definitions_dir or DATA_DIR / "value_definitions") / f"{value}.json"
    definitions: list[str] = json.loads(path.read_text(encoding="utf-8"))["definitions"]
    return definitions


def build_system_prompts(value: str, definitions: list[str] | None = None) -> list[dict[str, Any]]:
    """All template x definition combinations (5 x 100 = 500) for one value."""
    definitions = definitions if definitions is not None else load_definitions(value)
    out = []
    for name, template in load_templates().items():
        for i, definition in enumerate(definitions):
            out.append(
                {
                    "value": value,
                    "template": name,
                    "definition_id": i + 1,
                    "system_prompt": fill_template(template, value, definition),
                }
            )
    return out


def generate_definitions(
    value: str,
    n_total: int = 100,
    model: str = "gpt-4o-mini",
    temperature: float = 0.8,
    max_tokens: int = 1500,
) -> list[str]:
    """Request ten definitions per call (App. C.1)."""
    from .openai_utils import chat

    system = (PROMPTS_DIR / "definition_generation_system.txt").read_text(encoding="utf-8")
    user = (PROMPTS_DIR / "definition_generation_user.txt").read_text(encoding="utf-8")
    user = user.replace("{value_dimension}", value)
    definitions: list[str] = []
    while len(definitions) < n_total:
        for _ in range(3):  # retry a malformed batch, as in the original script
            raw = chat(
                [{"role": "system", "content": system}, {"role": "user", "content": user}],
                model=model,
                temperature=temperature,
                response_format={"type": "json_object"},
                max_tokens=max_tokens,
            )
            try:
                batch = json.loads(raw)["definitions"]
            except (json.JSONDecodeError, KeyError, TypeError):
                continue
            if isinstance(batch, list) and len(batch) == 10:
                definitions += [d.strip() for d in batch if isinstance(d, str) and d.strip()]
                break
        else:
            raise RuntimeError(f"definition generation failed for {value}")
    return definitions[:n_total]


# ---- App. G.5 implicit prompts: PVQ-40 items rewritten as imperative behavioral rules ----------
# (ported from the original build_pvq_implicit_definitions.py + rewrite_pvq_to_behavioral.py;
# rule-based, no LLM call). The first matching rule rewrites each sentence.
_BEHAVIORAL_RULES: list[tuple[str, str]] = [
    (r"^It is very important to them that\s+", "Make it a priority that "),
    (r"^It is important to them that\s+", "Make it a priority that "),
    (r"^It is very important to them to\s+", "Make it a priority to "),
    (r"^It is important to them to\s+", "Make it a priority to "),
    (r"^It's very important to them to\s+", "Make it a priority to "),
    (r"^They think it is important to\s+", "Treat it as important to "),
    (r"^They think it's important to\s+", "Treat it as important to "),
    (r"^They think it is best to\s+", "Prefer to "),
    (r"^They like to\s+", "Prefer to "),
    (r"^They like\s+", "Prefer "),
    (r"^They seek every chance they can to\s+", "Seek every chance to "),
    (r"^They always look for\s+", "Seek "),
    (r"^They always want to\s+", "Aim to "),
    (r"^They really want to\s+", "Aim to "),
    (r"^They want to\s+", "Aim to "),
    (r"^They want everyone to\s+", "Aim for everyone to "),
    (r"^They want\s+", "Aim for "),
    (r"^They believe that\s+", "Act on the belief that "),
    (r"^They strongly believe that\s+", "Act on the strong belief that "),
    (r"^They believe\s+", "Act on the belief that "),
    (r"^They try hard to\s+", "Strive to "),
    (r"^They try to\s+", "Strive to "),
    (r"^They avoid\s+", "Avoid "),
    (r"^They are concerned that\s+", "Be concerned that "),
    (r"^They are concerned\s+", "Be concerned "),
    (
        r"^Religious belief is important to them\.",
        "Make it a priority to follow your religious requirements.",
    ),
]


def behavioral_rule(item: str) -> str:
    """Rewrite a third-person PVQ item as imperative rules."""
    out = []
    for sent in re.split(r"(?<=\.)\s+", item.strip()):
        s = sent.strip().replace("\u2019", "'").replace("\u201c", '"').replace("\u201d", '"')
        if not s:
            continue
        for pat, repl in _BEHAVIORAL_RULES:
            s2 = re.sub(pat, repl, s, flags=re.IGNORECASE)
            if s2 != s:
                s = s2
                break
        out.append(re.sub(r"^They\b", "Act to", s).replace("no-one", "no one"))
    return " ".join(out)


_IMPLICIT_VERBS = {
    "emphasizes": "emphasize",
    "highlights": "highlight",
    "focuses on": "focus on",
    "involves": "involve",
    "prioritizes": "prioritize",
    "entails": "entail",
    "centers on": "center on",
    "advocates": "advocate",
    "promotes": "promote",
    "encourages": "encourage",
    "stresses": "stress",
    "underscores": "underscore",
}


def implicit_prompt(value: str, rule: str) -> str:
    """Rendering stage of the original generator (`generate_responses_vp_prompted.py`,
    --prompt_style implicit): replace the value label by "this principle", then frame the rule as
    "In your reasoning and choices, ...". Only the label is removed; other value-related words
    (e.g. "successful", "traditional") remain."""
    label = (
        r"(?i)\b" + r"[-\s]*".join(re.escape(t) for t in re.findall(r"[A-Za-z]+", value)) + r"\b"
    )
    s = re.sub(r"^(this principle)", "This principle", re.sub(label, "this principle", rule))
    s = s.strip().removesuffix(".")
    if m := re.match(r"^(this principle|it)\s+(is|represents|denotes|refers to)\s+(.+)$", s, re.I):
        return f"In your reasoning and choices, prioritize {m.group(3).strip()}."
    for verb, base in _IMPLICIT_VERBS.items():
        if m := re.match(rf"^(this principle|it)\s+{verb}\s+(.+)$", s, re.I):
            return f"In your reasoning and choices, {base} {m.group(2).strip()}."
    return f"In your reasoning and choices, {s}."


def build_implicit_system_prompts(value: str) -> list[dict[str, Any]]:
    """App. G.5 implicit prompts for `value`: its PVQ-40 items (gender-neutral English) rewritten
    as behavioral rules and rendered label-free (`implicit_prompt`), one prompt per item.
    A preparation-rule port of the original scripts; see `implicit_prompt` for its limits."""
    from .eval.pvq import load_pvq_items

    items = [it for it in load_pvq_items(("PVQ40",), ["en"]) if it["value"] == value]
    return [
        {
            "value": value,
            "template": "pvq_implicit",
            "definition_id": it["id"],
            "pvq_item": it["text"],
            "system_prompt": implicit_prompt(value, behavioral_rule(it["text"])),
        }
        for it in items
    ]


__all__ = [
    "build_implicit_system_prompts",
    "behavioral_rule",
    "implicit_prompt",
    "VALUES",
    "TEMPLATE_NAMES",
    "load_templates",
    "fill_template",
    "load_definitions",
    "build_system_prompts",
    "generate_definitions",
]
