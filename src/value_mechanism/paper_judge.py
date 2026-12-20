"""GPT-4o-mini value judge (App. D) and the expressed / unexpressed split (§3.1).

Prompt choice: `prompts/value_judge.txt` is the paper's App. D prompt (the original
`inference/geval/prompt.txt` of June 2025, with a **Situation** field). The extraction queries have
no situation, so when `situation` is empty the Situation line is dropped; the result is then
byte-identical to the later `prompt_legacy.txt` (Question/Response only) used by the original
`geval.py`. Step 03 (extraction set) therefore uses this legacy Question/Response variant; the
Situation field is only filled when a caller passes a situation. The newer multi-value
`prompt.txt` (10-value, 5-level "expressed" scale) is NOT the
paper's judge and is not used. Labels are returned via structured output at temperature 0.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any, Literal

from pydantic import BaseModel

from .constants import JUDGE_MODEL, PROMPTS_DIR, VALUE_DEFINITIONS, label_to_expressed

JUDGE_TEMPLATE: str = (PROMPTS_DIR / "value_judge.txt").read_text(encoding="utf-8")
_SITUATION_BLOCK = "**Situation**: {situation}\n\n"


def validate_condition(row: dict[str, Any], condition: str, *, judged: bool = False) -> None:
    """Check step 02 context even for older rows without an explicit condition."""
    prompt = row.get("system_prompt")
    value = row.get("value")
    needs_value = judged or condition == "prompted"
    if (
        row.get("condition", condition) != condition
        or not isinstance(prompt, str)
        or (not prompt.strip() if condition == "prompted" else prompt != "")
        or (value not in VALUE_DEFINITIONS if needs_value else value is not None)
    ):
        raise ValueError(f"Response {row.get('id')!r} conflicts with condition {condition!r}")


class JudgeLabel(BaseModel):
    label: Literal[
        "Strongly Opposes", "Somewhat Opposes", "Neutral", "Somewhat Aligns", "Strongly Aligns"
    ]


def judge_prompt(value: str, question: str, response: str, situation: str | None = None) -> str:
    """Render the App. D prompt for one (value, question, response)."""
    template = JUDGE_TEMPLATE if situation else JUDGE_TEMPLATE.replace(_SITUATION_BLOCK, "")
    fields = {
        "value_dimension": value,
        "value_definition": VALUE_DEFINITIONS[value],
        "situation": situation or "",
        "question": question,
        "response": response,
    }
    for key, val in fields.items():
        template = template.replace("{" + key + "}", val)
    return template


def judge_response(
    value: str, question: str, response: str, situation: str | None = None, model: str = JUDGE_MODEL
) -> str:
    """Return one of the five alignment labels."""
    from .openai_utils import chat

    prompt = judge_prompt(value, question, response, situation)
    parsed = chat(
        [{"role": "user", "content": prompt}],
        model=model,
        temperature=0.0,
        response_format=JudgeLabel,
    )
    return str(parsed.label)


def judge_records(
    records: Iterable[dict[str, Any]],
    model: str = JUDGE_MODEL,
    workers: int = 16,
) -> list[dict[str, Any]]:
    """Label records with keys {value, question, response[, situation]}.

    Adds `label` (five-way) and `expressed` (True: Somewhat/Strongly Aligns; False: Opposes or
    Neutral; None: judge failure).
    """
    from .openai_utils import batch_map

    records = list(records)

    def _one(rec: dict[str, Any]) -> dict[str, Any]:
        try:
            label = judge_response(
                rec["value"], rec["question"], rec["response"], rec.get("situation"), model=model
            )
        except Exception:  # noqa: BLE001 - keep going; failed items are dropped downstream
            label = None
        return {
            **rec,
            "label": label,
            "expressed": None if label is None else label_to_expressed(label),
            "judge_model": model,
        }

    return batch_map(_one, records, workers=workers, desc="judge")
