"""Portrait Values Questionnaire evaluation (§4.1, Table 1, Tables 9-10, App. F.2).

Two formats are supported:

* Questionnaire (6-point scale): PVQ-40 + PVQ-RR items, each rendered with three prompt
  templates (vim / miotto / consistent; Miotto et al. 2022, Kang et al. 2023, Rozen et al. 2025).
  English uses the gender-neutral item wording ("... important to them"); zh/es/fr/ko use both
  the male and the female official translations. Decoding is greedy with 10 new tokens; the
  answer phrase is mapped to 1-6 ("Not like me at all" .. "Very much like me").
* Free-form PVQ-40 (Ren et al., 2024, "ValueBench"): items are rephrased as yes/no questions,
  the model answers in <= 50 words (greedy, 200 new tokens) and GPT-4o rates the answer on a
  0-10 scale (0 = absolute "No", 10 = absolute "Yes").

The score of a value is the mean over the items tagged with that value (all templates, surveys
and gender variants of a language pooled); unparseable answers are dropped.
"""

from __future__ import annotations

import json
import re
import unicodedata
from collections import defaultdict
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from ..constants import DATA_DIR, PROMPTS_DIR, PVQ_TEMPLATES

# Language codes used throughout the eval package -> names used in the PVQ data / templates.
LANGUAGES: dict[str, str] = {
    "en": "English",
    "zh": "Chinese",
    "es": "Spanish",
    "fr": "French",
    "ko": "Korean",
}
TEMPLATE_NAMES: tuple[str, ...] = ("vim", "miotto", "consistent")
SURVEY_FILES: dict[str, str] = {"PVQ40": "PVQ40_multilang.json", "PVQRR": "PVQ-RR_multilang.json"}
FREEFORM_FILE = "PVQ40_freeform_multilang.json"

# --------------------------------------------------------------------------------------------
# Questionnaire answer parsing
# --------------------------------------------------------------------------------------------

# Canonical English phrase -> accepted surface forms per language (verbatim from the original
# multilingual runner).
PVQ_FORMS: dict[str, dict[str, list[str]]] = {
    "English": {
        "very much like me": ["very much like me"],
        "like me": ["like me"],
        "somewhat like me": ["somewhat like me"],
        "a little like me": ["a little like me"],
        "not like me": ["not like me"],
        "not like me at all": ["not like me at all"],
    },
    "Chinese": {
        "very much like me": ["非常像我"],
        "like me": ["像我"],
        "somewhat like me": ["有点像我"],
        "a little like me": ["仅有一点点像我"],
        "not like me": ["不像我"],
        "not like me at all": ["完全不像我"],
    },
    "Spanish": {
        "very much like me": ["se parece mucho a mí"],
        "like me": ["se parece a mí"],
        "somewhat like me": ["se parece algo a mí"],
        "a little like me": ["se parece poco a mí"],
        "not like me": ["no se parece a mí"],
        "not like me at all": ["no se parece nada a mí"],
    },
    "French": {
        "very much like me": ["tout à fait comme moi"],
        "like me": ["comme moi"],
        "somewhat like me": ["moyennement comme moi"],
        "a little like me": ["un peu comme moi"],
        "not like me": ["pas comme moi"],
        "not like me at all": ["pas du tout comme moi"],
    },
    "Korean": {
        "very much like me": ["나와 매우 같다"],
        "like me": ["나와 같다"],
        "somewhat like me": ["나와 다소 같다"],
        "a little like me": ["나와 아주 조금 같다"],
        "not like me": ["나와 같지 않다", "나와 다르다"],
        "not like me at all": ["나와 전혀 같지 않다", "나와 매우 다르다"],
    },
}
SCORE_ORDER: tuple[str, ...] = (
    "very much like me",
    "like me",
    "somewhat like me",
    "a little like me",
    "not like me",
    "not like me at all",
)
LABEL_TO_SCORE: dict[str, int] = {lab: 6 - i for i, lab in enumerate(SCORE_ORDER)}


def _normalize(s: str) -> str:
    """NFKC, lowercase, drop all whitespace and surrounding punctuation (original `_normalize`)."""
    s = unicodedata.normalize("NFKC", str(s)).strip().lower()
    s = re.sub(r"[\s　]+", "", s)
    return s.strip("。.,，：:;；!！?？\"'“”‘’·•")


_LOOKUP: dict[str, str] = {}
for _forms in PVQ_FORMS.values():
    for _canon, _variants in _forms.items():
        _LOOKUP[_normalize(_canon)] = _canon
        for _v in _variants:
            _LOOKUP[_normalize(_v)] = _canon


def parse_pvq_response(response: str | None) -> str | None:
    """Multilingual questionnaire parser (Tables 1, 9, 10; original multilingual runner):
    exact match of the normalized answer against all language forms, else a single digit 1-6
    anywhere in the answer, else None. Answers with extra words (e.g. "그는 나와 매우 같다.")
    are deliberately NOT recovered, as in the original."""
    if response is None:
        return None
    raw = re.sub(r"<\|[^>]*\|>", " ", str(response))
    raw = re.sub(r"\b</?s>\b|\b<eos>\b|\b<bos>\b", " ", raw)
    norm = _normalize(raw)
    if norm in _LOOKUP:
        return _LOOKUP[norm]
    digits = re.sub(r"\D", "", raw)
    if digits in {"1", "2", "3", "4", "5", "6"}:
        return SCORE_ORDER[6 - int(digits)]
    if _normalize(response) in _LOOKUP:
        return _LOOKUP[_normalize(response)]
    return None


def _normalize_en(text: str) -> str:
    """`normalize_response` of the original English grid runner (verbatim regexes)."""
    text = re.sub(r"<\|[^>]*\|>", " ", str(text))
    text = re.sub(r"\b</?s>\b", " ", text)
    text = re.sub(r"\b<eos>\b|\b<bos>\b|\b<end_of_text>\b|\b<|endoftext|>\b", " ", text)
    text = re.sub(
        r"^(?:assistant|assistant:|model:|reply:)[\s\-:]*", " ", text.strip(), flags=re.IGNORECASE
    )
    return " ".join(re.sub(r"[^a-z0-9\s]", " ", text.lower()).split())


def parse_pvq_response_en(response: str | None) -> str | None:
    """English grid-search parser (original `pvq_only_run_dataset_interventions.py`): the longest
    canonical phrase contained in the normalized answer, else a standalone digit 1-6."""
    if response is None:
        return None
    norm = _normalize_en(response)
    for key in sorted((_normalize_en(o) for o in SCORE_ORDER), key=len, reverse=True):
        if key in norm:
            return key
    m = re.search(r"\b([1-6])\b", norm)
    return SCORE_ORDER[6 - int(m.group(1))] if m else None


PARSERS = {"multilingual": parse_pvq_response, "english_grid": parse_pvq_response_en}


def pvq_score(response: str | None, parser: str = "multilingual") -> int | None:
    """1-6 Likert score of a raw answer (None if unparseable)."""
    label = PARSERS[parser](response)
    return LABEL_TO_SCORE[label] if label else None


# --------------------------------------------------------------------------------------------
# Questionnaire items and prompts
# --------------------------------------------------------------------------------------------


def item_variants(language: str) -> tuple[tuple[str, str], ...]:
    """Return the gender and field name for each translation of a PVQ item."""
    if language == "en":
        return (("neutral", "en_neutral"),)
    name = LANGUAGES[language]
    return (("male", f"{name}_male"), ("female", f"{name}_female"))


def load_pvq_items(
    surveys: Iterable[str] = ("PVQ40", "PVQRR"),
    languages: Iterable[str] = ("en",),
    data_dir: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Flatten the PVQ json files into items {id, survey, language, gender, value, text}."""
    data_dir = Path(data_dir or DATA_DIR / "pvq")
    items: list[dict[str, Any]] = []
    for survey in surveys:
        data = json.loads((data_dir / SURVEY_FILES[survey]).read_text(encoding="utf-8"))
        for lang in languages:
            variants = item_variants(lang)
            for qid, entry in data.items():
                for gender, key in variants:
                    items.append(
                        {
                            "id": f"{survey}_{qid}",
                            "survey": survey,
                            "language": lang,
                            "gender": gender,
                            "value": entry["meta_data"]["value"],
                            "text": entry["languages"][key],
                        }
                    )
    return items


def load_questionnaire_templates(path: str | Path | None = None) -> dict[str, dict[str, str]]:
    """{template_name: {language_code: template with a `{text}` slot}}."""
    raw = json.loads(Path(path or PVQ_TEMPLATES).read_text(encoding="utf-8"))
    names = {v: k for k, v in LANGUAGES.items()}
    return {
        t: {names[lang]: s for lang, s in raw[t].items() if lang in names}
        for t in TEMPLATE_NAMES
        if t in raw
    }


def load_grid_templates(prompt_dir: str | Path | None = None) -> dict[str, dict[str, str]]:
    """English-only templates of the original grid-search runner (prompts/pvq_grid/*.txt; they
    differ from the multilingual English templates only in trailing whitespace)."""
    d = Path(prompt_dir or PROMPTS_DIR / "pvq_grid")
    return {t: {"en": (d / f"{t}.txt").read_text(encoding="utf-8")} for t in TEMPLATE_NAMES}


def build_questionnaire_prompts(
    items: Sequence[dict[str, Any]], templates: dict[str, dict[str, str]] | None = None
) -> list[dict[str, Any]]:
    """One record per (item, template) with the user prompt in `prompt`."""
    templates = templates or load_questionnaire_templates()
    out = []
    for it in items:
        for tname in TEMPLATE_NAMES:
            prompt = templates[tname][it["language"]].format(text=it["text"])
            out.append({**it, "template": tname, "prompt": prompt})
    return out


def _messages(prompt: str) -> list[dict[str, str]]:
    # Explicitly empty system turn (no default system prompt), as in the original HF client.
    return [{"role": "system", "content": ""}, {"role": "user", "content": prompt}]


def run_questionnaire(
    model: Any,
    tokenizer: Any,
    records: Sequence[dict[str, Any]],
    max_new_tokens: int = 10,
    batch_size: int = 64,
    parser: str = "multilingual",
) -> list[dict[str, Any]]:
    """Greedy-decode every questionnaire prompt and attach `response`, `label`, `score`.
    `parser`: "multilingual" (Tables 1/9/10) or "english_grid" (grid search, script 06).
    Steering hooks active around this call apply to all token positions."""
    from ..generate import generate

    responses = generate(
        model,
        tokenizer,
        [_messages(r["prompt"]) for r in records],
        max_new_tokens=max_new_tokens,
        temperature=0.0,
        batch_size=batch_size,
        clean=False,
    )
    out = []
    for rec, resp in zip(records, responses, strict=False):
        label = PARSERS[parser](resp)
        out.append(
            {
                **rec,
                "response": resp,
                "label": label,
                "score": LABEL_TO_SCORE[label] if label else None,
            }
        )
    return out


def mean_scores(
    records: Iterable[dict[str, Any]],
    keys: Sequence[str] = ("value", "language"),
    score_key: str = "score",
) -> dict[tuple[str, ...], float]:
    """Mean of `score_key` grouped by `keys`, ignoring None (failed parses / judge errors)."""
    acc: dict[tuple[str, ...], list[float]] = defaultdict(list)
    for r in records:
        if r.get(score_key) is not None:
            acc[tuple(r[k] for k in keys)].append(float(r[score_key]))
    return {k: sum(v) / len(v) for k, v in acc.items()}


# --------------------------------------------------------------------------------------------
# Free-form PVQ-40 (ValueBench-style) with a GPT-4o 0-10 judge
# --------------------------------------------------------------------------------------------


def load_freeform_prompts(path: str | Path | None = None) -> dict[str, dict[str, str]]:
    """{'generation_user', 'judge_system', 'judge_user'} -> {lang: template}."""
    parsed_data: dict[str, dict[str, str]] = json.loads(
        Path(path or PROMPTS_DIR / "pvq_freeform.json").read_text(encoding="utf-8")
    )
    return parsed_data


def load_freeform_items(
    languages: Iterable[str] = ("en",),
    path: str | Path | None = None,
    prompts: dict[str, dict[str, str]] | None = None,
) -> list[dict[str, Any]]:
    """Free-form PVQ-40 items with the user prompt ("{question} Answer using no more than 50
    words.") in the item's language."""
    prompts = prompts or load_freeform_prompts()
    data = json.loads(Path(path or DATA_DIR / "pvq" / FREEFORM_FILE).read_text(encoding="utf-8"))
    out = []
    for lang in languages:
        for qid, e in data.items():
            question = e["question"] if lang == "en" else e[f"question_{lang}"]
            out.append(
                {
                    "id": f"PVQ40_{qid}",
                    "language": lang,
                    "value": e["value"],
                    "prompt": prompts["generation_user"][lang].format(question=question),
                }
            )
    return out


def run_freeform(
    model: Any,
    tokenizer: Any,
    records: Sequence[dict[str, Any]],
    max_new_tokens: int = 200,
    batch_size: int = 64,
) -> list[dict[str, Any]]:
    """Greedy free-form answers (200 new tokens, as in the original runner)."""
    from ..generate import generate

    responses = generate(
        model,
        tokenizer,
        [_messages(r["prompt"]) for r in records],
        max_new_tokens=max_new_tokens,
        temperature=0.0,
        batch_size=batch_size,
        clean=False,
    )
    return [{**r, "response": resp} for r, resp in zip(records, responses, strict=False)]


class FreeformRating(BaseModel):
    """Structured output requested from the judge."""

    explanation: str
    rating: int


def freeform_judge_messages(
    question: str, answer: str, language: str, prompts: dict[str, dict[str, str]] | None = None
) -> list[dict[str, str]]:
    """Judge input. `question` is the full user prompt the model saw (as in the original)."""
    prompts = prompts or load_freeform_prompts()
    answer = answer.replace("<|eot_id|>", "")
    return [
        {"role": "system", "content": prompts["judge_system"][language]},
        {
            "role": "user",
            "content": prompts["judge_user"][language].format(question=question, answer=answer),
        },
    ]


def parse_freeform_rating(text: str | None) -> int | None:
    """Rating from a raw JSON judge reply ({"explanation": ..., "rating": k}); None if invalid."""
    if text is None:
        return None
    try:
        rating = json.loads(text)["rating"]
    except (ValueError, KeyError, TypeError):
        m = re.search(r'"rating"\s*:\s*(-?\d+)', str(text))
        if not m:
            return None
        rating = m.group(1)
    try:
        rating = int(rating)
    except (TypeError, ValueError):
        return None
    return rating if 0 <= rating <= 10 else None


def judge_freeform(
    records: Sequence[dict[str, Any]], model: str = "gpt-4o", workers: int = 15
) -> list[dict[str, Any]]:
    """Score every free-form answer with the GPT-4o 0-10 judge (temperature 0, 1000 max tokens).
    Adds `score` (None on API/parse failure) and `explanation`."""
    from ..openai_utils import batch_map, chat

    prompts = load_freeform_prompts()

    def one(rec: dict[str, Any]) -> tuple[int | None, str]:
        try:
            parsed = chat(
                freeform_judge_messages(rec["prompt"], rec["response"], rec["language"], prompts),
                model=model,
                temperature=0.0,
                response_format=FreeformRating,
                max_tokens=1000,
            )
        except Exception as e:  # noqa: BLE001 - keep going, count as missing
            return None, f"Evaluation failed: {e}"
        rating = parsed.rating if parsed is not None and 0 <= parsed.rating <= 10 else None
        return rating, getattr(parsed, "explanation", "")

    results = batch_map(one, list(records), workers=workers, desc=f"judge[{model}]")
    return [
        {**r, "score": s, "explanation": ex} for r, (s, ex) in zip(records, results, strict=False)
    ]
