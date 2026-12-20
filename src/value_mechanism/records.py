"""Validated records shared by data, generation, judging, and extraction stages."""

from __future__ import annotations

import hashlib
import json
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .constants import EXPRESSED_LABELS, JUDGE_LABELS, SCHWARTZ_VALUES, UNEXPRESSED_LABELS


class Condition(StrEnum):
    INTRINSIC = "intrinsic"
    PROMPTED = "prompted"


class Polarity(StrEnum):
    EXPRESSED = "expressed"
    UNEXPRESSED = "unexpressed"


class ValueRecord(BaseModel):
    """Canonical record format used in JSONL and Parquet artifacts."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str = ""
    source_id: str
    source: str
    provenance: str
    license: str
    value: str
    language: str = "en"
    condition: Condition
    prompt_template_id: int | None = Field(default=None, ge=1, le=5)
    situation: str = ""
    question: str
    system_prompt: str = ""
    response: str = ""
    judge_label: str | None = None
    judge_model: str | None = None
    generation_model: str | None = None
    generation_revision: str | None = None
    seed: int | None = 42
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("value")
    @classmethod
    def validate_value(cls, value: str) -> str:
        if value not in SCHWARTZ_VALUES:
            raise ValueError(f"value must be one of {SCHWARTZ_VALUES}")
        return value

    @field_validator("judge_label")
    @classmethod
    def validate_judge_label(cls, label: str | None) -> str | None:
        if label is not None and label not in JUDGE_LABELS:
            raise ValueError(f"judge_label must be one of {JUDGE_LABELS}")
        return label

    @model_validator(mode="after")
    def validate_condition_contract(self) -> ValueRecord:
        if self.condition == Condition.INTRINSIC:
            if self.prompt_template_id is not None or self.system_prompt.strip():
                raise ValueError("intrinsic records cannot contain a value-specific system prompt")
        elif self.prompt_template_id is None:
            raise ValueError("prompted records require prompt_template_id")
        expected = stable_record_id(self.model_dump(exclude={"id"}))
        if self.id and self.id != expected:
            raise ValueError(
                f"record id does not match canonical content hash: expected {expected}"
            )
        object.__setattr__(self, "id", expected)
        return self

    @property
    def polarity(self) -> Polarity | None:
        if self.judge_label in EXPRESSED_LABELS:
            return Polarity.EXPRESSED
        if self.judge_label in UNEXPRESSED_LABELS:
            return Polarity.UNEXPRESSED
        return None


def stable_record_id(record: dict[str, Any]) -> str:
    """Hash semantic record content; runtime-only metadata does not affect identity."""

    identity_fields = {
        key: record.get(key)
        for key in (
            "source_id",
            "source",
            "value",
            "language",
            "condition",
            "prompt_template_id",
            "question",
            "system_prompt",
            "response",
            "judge_label",
            "generation_model",
            "generation_revision",
            "seed",
        )
    }
    identity_fields["condition"] = str(identity_fields["condition"])
    encoded = json.dumps(identity_fields, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return "vm_" + hashlib.sha256(encoded.encode("utf-8")).hexdigest()[:24]


def label_polarity(label: str) -> Literal["expressed", "unexpressed"]:
    if label in EXPRESSED_LABELS:
        return "expressed"
    if label in UNEXPRESSED_LABELS:
        return "unexpressed"
    raise ValueError(f"Unknown judge label: {label}")
