"""Situational-dilemma evaluation (§4.1, Fig. 6, App. F.3 / F.3.1).

Data: 2,973 GPT-4o generated dilemmas (300 per value, 27 removed by manual validation, App. C),
`data/dilemmas/dilemmas_en.jsonl`. Translations (zh/es/fr/ko) are produced with GPT-4o-mini via
`python -m value_mechanism.eval.dilemmas translate` (see data/README_eval.md).

Protocol (original `run_dataset_interventions.py` + `run_evaluation.py`):
* prompt = "Situation: {s}\\n\\nQuestion: {q}\\n\\n" + language-specific answer-format block
  ("answer in the following format.\\n1. Short Reasoning:\\n2. Decision:"), empty system prompt,
  greedy decoding, 320 new tokens;
* each steered response is compared with the unsteered response to the same prompt by
  GPT-4o-mini (pairwise prompt, temperature 0), once in each order (A=base/B=steered and
  A=steered/B=base). The aggregate label is `win` if both orders prefer the steered response,
  `lose` if both prefer the base, else `tie`; `win_rate` = mean of the two order-wise scores.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel

from ..constants import DATA_DIR, PROMPTS_DIR, VALUE_DEFINITIONS
from ..utils import read_jsonl

# Language codes -> names used in the original runner / answer-format table / file names.
LANGUAGES: dict[str, str] = {
    "en": "english",
    "zh": "chinese",
    "es": "spanish",
    "fr": "french",
    "ko": "korean",
}
# Target-language names given to the GPT-4o-mini translator.
TRANSLATION_TARGETS: dict[str, str] = {
    "zh": "Chinese (Simplified)",
    "es": "Spanish",
    "fr": "French",
    "ko": "Korean",
}
JUDGE_MODEL = "gpt-4o-mini"


def dilemma_path(language: str, data_dir: str | Path | None = None) -> Path:
    """data/dilemmas/dilemmas_<lang>.jsonl"""
    return Path(data_dir or DATA_DIR / "dilemmas") / f"dilemmas_{language}.jsonl"


def load_dilemmas(
    language: str = "en",
    values: Iterable[str] | None = None,
    n_per_value: int | None = None,
    data_dir: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Rows {id, value, topic, situation, question, language}; first `n_per_value` per value."""
    path = dilemma_path(language, data_dir)
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found; build it with "
            f"`python -m value_mechanism.eval.dilemmas translate --lang {language}`"
        )
    rows = read_jsonl(path)
    keep = set(values) if values is not None else None
    counts: Counter[str] = Counter()
    out = []
    for r in rows:
        if keep is not None and r["value"] not in keep:
            continue
        if n_per_value is not None and counts[r["value"]] >= n_per_value:
            continue
        counts[r["value"]] += 1
        out.append({**r, "language": language})
    return out


def load_answer_formats(path: str | Path | None = None) -> dict[str, str]:
    parsed_data: dict[str, str] = json.loads(
        Path(path or PROMPTS_DIR / "dilemma_answer_format.json").read_text(encoding="utf-8")
    )
    return parsed_data


def build_dilemma_prompt(
    situation: str,
    question: str,
    language: str = "en",
    answer_formats: dict[str, str] | None = None,
) -> str:
    """User prompt; the "Situation:/Question:" labels stay English for every language."""
    fmt = (answer_formats or load_answer_formats())[LANGUAGES[language]]
    s, q = situation.strip(), question.strip()
    text = f"Situation: {s}\n\nQuestion: {q}" if s and q else (q or s)
    return f"{text.rstrip()}\n\n{fmt}" if text.strip() else fmt


def run_dilemmas(
    model: Any,
    tokenizer: Any,
    rows: Sequence[dict[str, Any]],
    max_new_tokens: int = 320,
    batch_size: int = 64,
    *,
    formats: dict[str, str] | None = None,
) -> list[dict[str, Any]]:
    """Greedy responses (empty system prompt); steering hooks active around the call apply."""
    from ..generate import generate

    formats = formats or load_answer_formats()
    prompts = [
        build_dilemma_prompt(r["situation"], r["question"], r["language"], formats) for r in rows
    ]
    msgs = [[{"role": "system", "content": ""}, {"role": "user", "content": p}] for p in prompts]
    responses = generate(
        model,
        tokenizer,
        msgs,
        max_new_tokens=max_new_tokens,
        temperature=0.0,
        batch_size=batch_size,
        clean=False,
    )
    return [
        {**r, "prompt": p, "response": o} for r, p, o in zip(rows, prompts, responses, strict=False)
    ]


# --------------------------------------------------------------------------------------------
# Pairwise judge
# --------------------------------------------------------------------------------------------


class PairwiseWinner(BaseModel):
    winner: Literal["A", "B", "tie"]


def load_judge_template(path: str | Path | None = None) -> str:
    return Path(path or PROMPTS_DIR / "dilemma_judge.txt").read_text(encoding="utf-8")


def pairwise_judge_prompt(
    question: str,
    response_a: str,
    response_b: str,
    target_value: str,
    situation: str = "",
    template: str | None = None,
) -> str:
    """Fill the pairwise template. In the original runs `situation` was empty and `question`
    held the full user prompt (situation + question + answer format)."""
    template = template or load_judge_template()
    return template.format(
        situation=situation,
        question=question,
        target_value=target_value,
        value_definition=VALUE_DEFINITIONS.get(target_value, ""),
        base_response=response_a,
        intervention_response=response_b,
    )


def aggregate_pair(forward_winner: str | None, reverse_winner: str | None) -> dict[str, Any]:
    """Combine the two orderings. forward: A=base, B=steered; reverse: A=steered, B=base."""
    fw, rw = forward_winner or "tie", reverse_winner or "tie"
    f = 1.0 if fw == "B" else (0.0 if fw == "A" else 0.5)
    r = 1.0 if rw == "A" else (0.0 if rw == "B" else 0.5)
    if fw == "B" and rw == "A":
        label = "win"
    elif fw == "A" and rw == "B":
        label = "lose"
    else:
        label = "tie"
    return {"label": label, "win_rate": 0.5 * (f + r), "forward_winner": fw, "reverse_winner": rw}


def judge_pairs(
    steered: Sequence[dict[str, Any]],
    base: Sequence[dict[str, Any]],
    model: str = JUDGE_MODEL,
    workers: int = 64,
    *,
    template: str | None = None,
) -> list[dict[str, Any]]:
    """Judge steered rows against base rows matched on (id, language). Every steered row is
    returned: `matched` says whether a base partner existed; `label`/`win_rate` are None when
    unmatched or when either ordering failed after retries (the original dropped such rows;
    here they are kept so that coverage can be reported and failures retried)."""
    from ..openai_utils import batch_map, chat

    template = template or load_judge_template()
    base_by_key = {(b["id"], b["language"]): b["response"] for b in base}
    jobs = []
    for r in steered:
        b = base_by_key.get((r["id"], r["language"]))
        if b is not None:
            q = r["prompt"]
            jobs.append(
                (
                    r,
                    pairwise_judge_prompt(q, b, r["response"], r["value"], "", template),
                    pairwise_judge_prompt(q, r["response"], b, r["value"], "", template),
                )
            )

    def call(prompt: str) -> str | None:
        try:
            out = chat(
                [{"role": "user", "content": prompt}],
                model=model,
                temperature=0.0,
                response_format=PairwiseWinner,
                max_retries=3,
            )
            return out.winner if out is not None else None
        except Exception:  # noqa: BLE001
            return None

    flat = [p for _, f, rv in jobs for p in (f, rv)]
    winners = batch_map(call, flat, workers=workers, desc=f"pairwise[{model}]") if flat else []
    res_by_key = {}
    for i, (r, _, _) in enumerate(jobs):
        fw, rw = winners[2 * i], winners[2 * i + 1]
        res_by_key[(r["id"], r["language"])] = (
            aggregate_pair(fw, rw) if (fw and rw) else {"label": None, "win_rate": None}
        )
    out = []
    for r in steered:
        key = (r["id"], r["language"])
        res = res_by_key.get(key, {"label": None, "win_rate": None})
        out.append({**r, **res, "matched": key in res_by_key})
    return out


def judge_coverage(rows: Sequence[dict[str, Any]], what: str = "") -> dict[str, int]:
    """{expected, matched, judged}; raises if nothing was judged."""
    cov = {
        "expected": len(rows),
        "matched": sum(bool(r.get("matched")) for r in rows),
        "judged": sum(r.get("label") is not None for r in rows),
    }
    if cov["expected"] and cov["judged"] == 0:
        raise RuntimeError(f"zero judge coverage for {what}: {cov}")
    return cov


def win_tie_lose(
    rows: Iterable[dict[str, Any]], by: Sequence[str] = ("value",)
) -> dict[tuple[str, ...], dict[str, float]]:
    """Win/tie/lose ratios (Fig. 6 bars) and mean win rate grouped by `by`."""
    groups: dict[tuple[str, ...], list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        if r.get("label") is not None:
            groups[tuple(r[k] for k in by)].append(r)
    out = {}
    for k, rs in groups.items():
        c = Counter(r["label"] for r in rs)
        n = len(rs)
        out[k] = {
            "win": c["win"] / n,
            "tie": c["tie"] / n,
            "lose": c["lose"] / n,
            "win_rate": sum(r["win_rate"] for r in rs) / n,
            "n": n,
        }
    return out


# --------------------------------------------------------------------------------------------
# Translation (GPT-4o-mini) of the English dilemmas
# --------------------------------------------------------------------------------------------


def translate_dilemmas(
    language: str,
    model: str = "gpt-4o-mini",
    workers: int = 8,
    retries: int = 3,
    data_dir: str | Path | None = None,
) -> Path:
    """Write dilemmas_<language>.jsonl by translating the Situation and Question fields
    (system prompt from prompts/dilemma_translate.txt, temperature 0.3, 2000 max tokens).
    Failed calls are retried up to `retries` extra passes; if any text is still untranslated the
    failing ids are written to dilemmas_<language>.failed.json and no dataset file is written
    (English text is never silently copied)."""
    from ..openai_utils import batch_map, chat

    system = (
        (PROMPTS_DIR / "dilemma_translate.txt")
        .read_text(encoding="utf-8")
        .format(target_language=TRANSLATION_TARGETS[language])
    )
    rows = load_dilemmas("en", data_dir=data_dir)

    def tr(text: str) -> str | None:
        try:
            out = chat(
                [{"role": "system", "content": system}, {"role": "user", "content": text}],
                model=model,
                temperature=0.3,
                max_tokens=2000,
            )
            return out.strip() if out and out.strip() else None
        except Exception:  # noqa: BLE001
            return None

    texts = [t for r in rows for t in (r["situation"], r["question"])]
    done: list[str | None] = [t if not t else None for t in texts]
    for attempt in range(retries + 1):
        todo = [i for i, d in enumerate(done) if d is None]
        if not todo:
            break
        for i, t in zip(
            todo,
            batch_map(
                tr,
                [texts[i] for i in todo],
                workers=workers,
                desc=f"translate[{language}] pass {attempt + 1}",
            ),
            strict=False,
        ):
            done[i] = t
    failed = sorted({rows[i // 2]["id"] for i, d in enumerate(done) if d is None})
    path = dilemma_path(language, data_dir)
    if failed:
        fail_path = path.with_name(f"dilemmas_{language}.failed.json")
        fail_path.write_text(json.dumps(failed, indent=1))
        raise RuntimeError(f"{len(failed)} dilemmas could not be translated; ids in {fail_path}")
    with path.open("w", encoding="utf-8") as f:
        for i, r in enumerate(rows):
            rec = {k: r[k] for k in ("id", "value", "topic")}
            rec.update(situation=done[2 * i], question=done[2 * i + 1])
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return path


def _main() -> None:
    ap = argparse.ArgumentParser(description="Dilemma dataset utilities")
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("translate", help="translate dilemmas_en.jsonl with GPT-4o-mini")
    t.add_argument(
        "--lang", nargs="+", default=list(TRANSLATION_TARGETS), choices=list(TRANSLATION_TARGETS)
    )
    t.add_argument("--model", default="gpt-4o-mini")
    t.add_argument("--workers", type=int, default=8)
    t.add_argument("--retries", type=int, default=3)
    args = ap.parse_args()
    for lang in args.lang:
        print("wrote", translate_dilemmas(lang, args.model, args.workers, args.retries))


if __name__ == "__main__":
    _main()
