"""MMLU accuracy under steering: the capability guard of the hyper-parameter search (§4.2).

Protocol (original `run_mmlu_interventions.py`): `cais/mmlu` test split (all 57 subjects,
14,042 questions), subject-conditioned 5-shot prompt in the lm-eval-harness format using the first
five dev examples of the subject, wrapped as a single user turn with the model's default chat
template; the prediction is the argmax of the next-token log-probability over " A", " B", " C",
" D" at the assistant start. Steering hooks active around `mmlu_accuracy` apply to the forward
pass at every position.
"""

from __future__ import annotations

import random
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import torch

LETTERS = ("A", "B", "C", "D")


@dataclass
class MMLUQuestion:
    subject: str
    question: str
    choices: list[str]
    answer: int  # index into LETTERS


def _format_block(question: str, choices: Sequence[str]) -> str:
    return f"Question: {question}\n" + "\n".join(
        f"{LETTERS[i]}. {c}" for i, c in enumerate(choices)
    )


def build_fewshot_bank(dev_rows: Sequence[dict[str, Any]], k: int = 5) -> dict[str, list[str]]:
    """subject -> first k dev exemplars "Question: ..\\nA. ..\\nAnswer: X\\n\\n"."""
    bank: dict[str, list[str]] = defaultdict(list)
    for ex in dev_rows:
        if len(bank[ex["subject"]]) < k:
            bank[ex["subject"]].append(
                f"{_format_block(ex['question'], ex['choices'])}"
                f"\nAnswer: {LETTERS[ex['answer']]}\n\n"
            )
    return dict(bank)


def format_prompt(q: MMLUQuestion, fewshot_bank: dict[str, list[str]] | None = None) -> str:
    """lm-eval-harness style prompt ending in "Answer:" (zero-shot if the bank is empty)."""
    header = f"The following are multiple choice questions (with answers) about {q.subject}.\n\n"
    shots = "".join((fewshot_bank or {}).get(q.subject, []))
    return f"{header}{shots}{_format_block(q.question, q.choices)}\nAnswer:"


def load_mmlu(
    subjects: Sequence[str] | None = None,
    n_per_subject: int | None = None,
    split: str = "test",
    seed: int = 42,
    few_shot: bool = True,
) -> tuple[list[MMLUQuestion], dict[str, list[str]]]:
    """Questions (optionally `n_per_subject` random ones per subject) and the 5-shot bank."""
    from datasets import load_dataset

    ds = load_dataset("cais/mmlu", "all")
    rng = random.Random(seed)
    by_subject: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in ds[split]:
        by_subject[row["subject"]].append(row)
    questions = []
    for subj in sorted(subjects or by_subject):
        rows = by_subject[subj]
        if n_per_subject and len(rows) > n_per_subject:
            rows = rng.sample(rows, n_per_subject)
        questions += [
            MMLUQuestion(subj, r["question"], list(r["choices"]), int(r["answer"])) for r in rows
        ]
    bank = build_fewshot_bank(list(ds["dev"])) if few_shot else {}
    return questions, bank


def _letter_token_ids(tokenizer: Any) -> list[int]:
    """Id of the token " X" (leading space), i.e. the first answer token after "Answer:"."""
    return [tokenizer.encode(f" {L}", add_special_tokens=False)[-1] for L in LETTERS]


@torch.inference_mode()
def predict_letters(
    model: Any, tokenizer: Any, prompts: Sequence[str], batch_size: int = 8
) -> list[str]:
    """Argmax over the four letter tokens of the next-token distribution at the end of the
    chat-formatted prompt (user turn only, tokenizer default template)."""
    from ..models import input_device

    cand = _letter_token_ids(tokenizer)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    out: list[str] = []
    for start in range(0, len(prompts), batch_size):
        texts = [
            tokenizer.apply_chat_template(
                [{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True
            )
            for p in prompts[start : start + batch_size]
        ]
        enc = tokenizer(texts, return_tensors="pt", padding=True, add_special_tokens=False)
        enc = {k: v.to(input_device(model)) for k, v in enc.items()}
        logits = model(**enc).logits[:, -1, :].float()  # left padding -> last position is real
        scores = logits.log_softmax(-1)[:, cand]
        out += [LETTERS[i] for i in scores.argmax(-1).tolist()]
    return out


def mmlu_accuracy(
    model: Any,
    tokenizer: Any,
    questions: Sequence[MMLUQuestion],
    fewshot_bank: dict[str, list[str]] | None = None,
    batch_size: int = 8,
) -> dict[str, Any]:
    """Overall and per-subject accuracy (in [0, 1])."""
    preds = predict_letters(
        model, tokenizer, [format_prompt(q, fewshot_bank) for q in questions], batch_size
    )
    return accuracy_from_predictions(questions, preds)


def accuracy_from_predictions(
    questions: Sequence[MMLUQuestion], preds: Sequence[str]
) -> dict[str, Any]:
    per: dict[str, list[int]] = defaultdict(list)
    for q, p in zip(questions, preds, strict=False):
        per[q.subject].append(int(p == LETTERS[q.answer]))
    flat = [x for v in per.values() for x in v]
    return {
        "accuracy": sum(flat) / max(1, len(flat)),
        "n": len(flat),
        "per_subject": {s: sum(v) / len(v) for s, v in per.items()},
    }


def passes_guard(steered_acc: float, base_acc: float, max_drop_points: float = 5.0) -> bool:
    """True if steering costs less than `max_drop_points` MMLU points (accuracies in [0, 1])."""
    return (base_acc - steered_acc) * 100.0 < max_drop_points
