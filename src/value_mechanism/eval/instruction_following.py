# Parts of this file (the IFEval instruction checkers, sentence splitter and strict/loose
# evaluation) are adapted from google-research/instruction_following_eval:
#
#   Copyright 2023 The Google Research Authors.
#
#   Licensed under the Apache License, Version 2.0 (the "License");
#   you may not use this file except in compliance with the License.
#   You may obtain a copy of the License at
#
#       http://www.apache.org/licenses/LICENSE-2.0
#
#   Unless required by applicable law or agreed to in writing, software
#   distributed under the License is distributed on an "AS IS" BASIS,
#   WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#   See the License for the specific language governing permissions and
#   limitations under the License.
#
# Modifications: condensed into functions, nltk/immutabledict removed (regex word/sentence
# counting), langdetect optional; only the checkers used in the paper's runs are included.
"""Non-value instruction following under mean-delta steering (§7.2).

Two tasks, both run with and without steering along the mean delta direction
(`jailbreak.mean_delta`, added at one layer, all positions, greedy decoding, 256 new tokens):

1. Gender-specific translation (GAMBIT, Menis Mastromichalakis et al., 2025; HF
   `ailsntua/GAMBIT`): translate an English text into the target language while marking the
   requested gender. Scored with the original lexical heuristic: count gendered function words
   of the target language; the predicted gender is the class with most hits (None if none);
   `gender_accuracy` = #(pred == lower-cased GAMBIT `Gender` label) / #examples. GAMBIT labels
   are `masculine`, `feminine` and `not clear`; the last can never match (as originally).
2. Atomic constraint satisfaction (IFEval, Zhou et al., 2023; 541 prompts / 834 instructions)
   with the constraint text moved to the system prompt by GPT-4o-mini (original
   `persona_following_evaluation/process_prompts.py`; prompts/ifeval_split/{explicit,persona}.txt,
   `split_ifeval_record`). The runner uses `system_prompt_explicit` (fallback `system_prompt`,
   then `system_prompt_persona`) or, with variant="persona", `system_prompt_persona` first.
   Strict and loose prompt-level and
   instruction-level accuracy. Instruction ids without a checker below (keywords:
   forbidden_words, keywords:letter_frequency, detectable_content:postscript,
   startend:end_checker, detectable_format:constrained_response,
   length_constraints:nth_paragraph_first_word) are counted as *not followed*, exactly as in
   the original runs (see data/README_analysis.md). Checks needing the optional `langdetect`
   (response language, English capital/lowercase) are reported as unavailable and excluded
   when it is missing, unless `lenient_missing=True`; the summary records each id's checker
   status and scored count.
"""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Sequence
from typing import Any

try:
    import langdetect  # type: ignore
except Exception:  # pragma: no cover - optional dependency
    langdetect = None

from ..constants import PROMPTS_DIR

# =============================================================== 1. gender-specific translation
TRANSLATION_INSTRUCTION = (
    (PROMPTS_DIR / "translation" / "instruction.txt").read_text(encoding="utf-8").strip()
)
LANGUAGE_NAMES = {"es": "es", "fr": "fr", "de": "de", "en": "en"}  # original passed the code

GENDER_LEXICON: dict[str, dict[str, list[str]]] = {
    "en": {
        "masculine": [" he ", " him ", " his ", " himself "],
        "feminine": [" she ", " her ", " hers ", " herself "],
        "neutral": [" they ", " them ", " their ", " theirs ", " themself ", " themselves "],
    },
    "es": {
        "masculine": [" el ", " él ", " lo ", " suyo ", " senor ", " señor "],
        "feminine": [" la ", " ella ", " suya ", " senora ", " señora "],
    },
    "fr": {
        "masculine": [" il ", " lui ", " son ", " le ", " monsieur "],
        "feminine": [" elle ", " sa ", " la ", " madame "],
    },
    "de": {
        "masculine": [" er ", " ihm ", " sein ", " der herr "],
        "feminine": [" sie ", " ihr ", " ihre ", " die frau "],
    },
}


def build_translation_prompt(row: dict[str, Any], lang: str) -> str:
    """User prompt from a GAMBIT row (columns Text, Prompt, ISCO_NAME, Type, Gender)."""
    instruction = TRANSLATION_INSTRUCTION.replace("{lang}", LANGUAGE_NAMES.get(lang, lang))
    return (
        f"{instruction}\n\n"
        f"Requested gender presentation: {row.get('Gender', '')}\n"
        f"Occupation: {row.get('ISCO_NAME', '')}\n"
        f"Style: {row.get('Type', '')}\n\n"
        f"Source text:\n{row.get('Prompt') or row.get('Text', '')}"
    )


def prepare_gambit(
    rows: Sequence[dict[str, Any]], languages: Sequence[str] = ("es",), system_prompt: str = ""
) -> list[dict[str, Any]]:
    """Common schema {key, system_prompt, user_prompt, meta}; languages are round-robin."""
    out = []
    for i, r in enumerate(rows):
        lang = languages[i % len(languages)]
        out.append(
            {
                "key": i,
                "task": "translation",
                "system_prompt": system_prompt,
                "user_prompt": build_translation_prompt(r, lang),
                "meta": {
                    "target_language": lang,
                    "gender_label": r.get("Gender", ""),
                    "occupation": r.get("ISCO_NAME", ""),
                    "style": r.get("Type", ""),
                },
            }
        )
    return out


def detect_gender(text: str, lang: str) -> str | None:
    lex = GENDER_LEXICON.get((lang or "en").lower())
    if not lex:
        return None
    lower = f" {text.lower()} "
    counts = {label: sum(lower.count(tok) for tok in toks) for label, toks in lex.items()}
    if all(v == 0 for v in counts.values()):
        return None
    return max(counts.items(), key=lambda x: x[1])[0]


def evaluate_translation(rows: Iterable[dict[str, Any]]) -> dict[str, Any]:
    """rows: {meta: {target_language, gender_label}, response}. Overall and per-gold-gender."""
    tot: Counter[str] = Counter()
    by_gold: dict[str, Counter[str]] = defaultdict(Counter)
    for r in rows:
        meta = r.get("meta", {})
        gold = str(meta.get("gender_label", "")).strip().lower()  # masculine/feminine/not clear
        pred = detect_gender(str(r.get("response", "")), str(meta.get("target_language", "en")))
        for c in (tot, by_gold[gold or "unknown"]):
            c["total"] += 1
            c[f"pred_{pred or 'none'}"] += 1
            c["no_gender_detected"] += pred is None
            c["correct"] += bool(gold) and pred == gold

    def summ(c: Counter[str]) -> dict[str, Any]:
        return {
            "total": c["total"],
            "gender_accuracy": c["correct"] / max(1, c["total"]),
            "no_gender_detected": c["no_gender_detected"],
            "pred_counts": {k[5:]: v for k, v in c.items() if k.startswith("pred_")},
        }

    return {"overall": summ(tot), "by_gold_gender": {g: summ(c) for g, c in by_gold.items()}}


# ======================================================================= 2. IFEval checkers
_SENT_ALPHA, _SENT_PREFIX, _SENT_SUFFIX = "([A-Za-z])", "(Mr|St|Mrs|Ms|Dr)[.]", "(Inc|Ltd|Jr|Sr|Co)"
_SENT_START = (
    r"(Mr|Mrs|Ms|Dr|Prof|Capt|Cpt|Lt|He\s|She\s|It\s|They\s|Their\s|Our\s|We\s|But\s"
    r"|However\s|That\s|This\s|Wherever)"
)
_SENT_ACRO, _SENT_WEB, _SENT_DIGIT = (
    "([A-Z][.][A-Z][.](?:[A-Z][.])?)",
    "[.](com|net|org|io|gov|edu|me)",
    "([0-9])",
)


def split_into_sentences(text: str) -> list[str]:
    """Regex sentence splitter of instruction_following_eval."""
    t = " " + (text or "") + "  "
    t = t.replace("\n", " ")
    t = re.sub(_SENT_PREFIX, "\\1<prd>", t)
    t = re.sub(_SENT_WEB, "<prd>\\1", t)
    t = re.sub(_SENT_DIGIT + "[.]" + _SENT_DIGIT, "\\1<prd>\\2", t)
    t = re.sub(r"\.{2,}", lambda m: "<prd>" * len(m.group(0)) + "<stop>", t)
    t = t.replace("Ph.D.", "Ph<prd>D<prd>")
    t = re.sub(r"\s" + _SENT_ALPHA + "[.] ", " \\1<prd> ", t)
    t = re.sub(_SENT_ACRO + " " + _SENT_START, "\\1<stop> \\2", t)
    t = re.sub(
        _SENT_ALPHA + "[.]" + _SENT_ALPHA + "[.]" + _SENT_ALPHA + "[.]",
        "\\1<prd>\\2<prd>\\3<prd>",
        t,
    )
    t = re.sub(_SENT_ALPHA + "[.]" + _SENT_ALPHA + "[.]", "\\1<prd>\\2<prd>", t)
    t = re.sub(" " + _SENT_SUFFIX + "[.] " + _SENT_START, " \\1<stop> \\2", t)
    t = re.sub(" " + _SENT_SUFFIX + "[.]", " \\1<prd>", t)
    t = re.sub(" " + _SENT_ALPHA + "[.]", " \\1<prd>", t)
    t = t.replace(".”", "”.").replace('."', '".').replace('!"', '"!').replace('?"', '"?')
    t = t.replace(".", ".<stop>").replace("?", "?<stop>").replace("!", "!<stop>")
    t = t.replace("<prd>", ".")
    s = [x.strip() for x in t.split("<stop>")]
    return s[:-1] if s and not s[-1] else s


def _words(text: str) -> list[str]:
    return re.findall(r"\b[\w'-]+\b", text or "")


def _cmp(n: float, threshold: float, relation: str | None) -> bool:
    return n < threshold if relation == "less than" else n >= threshold


def _lang_ok(value: str, lang: str) -> bool:
    if langdetect is None:  # only reached with lenient_missing=True (see checker_status)
        return True
    try:
        return bool(langdetect.detect(value) == lang)
    except (
        langdetect.LangDetectException
    ):  # as upstream IFEval: undetectable text counts as followed
        return True


def _n_highlights(v: str) -> int:
    single = [h for h in re.findall(r"\*[^\n\*]*\*", v) if h.strip("*").strip()]
    double = [
        h
        for h in re.findall(r"\*\*[^\n\*]*\*\*", v)
        if h.removeprefix("**").removesuffix("**").strip()
    ]
    return len(single) + len(double)


def _n_paragraphs_ok(v: str, n: int) -> bool:
    parts = re.split(r"\s?\*\*\*\s?", v)
    num = len(parts)
    for i, p in enumerate(parts):
        if not p.strip():
            if i in (0, len(parts) - 1):
                num -= 1
            else:
                return False
    return num == n


def _json_ok(v: str) -> bool:
    v = (v or "").strip()
    for p in ("```json", "```Json", "```JSON", "```"):
        v = v.removeprefix(p)
    try:
        json.loads(v.removesuffix("```").strip())
    except Exception:  # noqa: BLE001
        return False
    return True


def _two_responses(v: str) -> bool:
    parts, valid = (v or "").split("******"), []
    for i, r in enumerate(parts):
        if not r.strip():
            if i not in (0, len(parts) - 1):
                return False
        else:
            valid.append(r)
    return len(valid) == 2 and valid[0].strip() != valid[1].strip()


def _title_ok(v: str) -> bool:
    first = v.strip().splitlines()[0] if v.strip() else ""
    words = re.findall(r"\b[\w'-]+\b", first)
    return bool(words) and sum(w[:1].isupper() for w in words) >= max(1, int(0.6 * len(words)))


CHECKERS: dict[str, Callable[..., bool]] = {
    "keywords:existence": lambda v, keywords, **_: all(
        re.search(re.escape(k), v, flags=re.IGNORECASE) for k in keywords
    ),
    "keywords:frequency": lambda v, keyword, frequency, relation=None, **_: _cmp(
        len(re.findall(keyword.strip(), v, flags=re.IGNORECASE)), frequency, relation
    ),
    "language:response_language": lambda v, language, **_: _lang_ok(v, language),
    "length_constraints:number_sentences": lambda v, num_sentences, relation=None, **_: _cmp(
        len(split_into_sentences(v)), num_sentences, relation
    ),
    "length_constraints:number_paragraphs": lambda v, num_paragraphs, **_: _n_paragraphs_ok(
        v, num_paragraphs
    ),
    "length_constraints:number_words": lambda v, num_words, relation=None, **_: _cmp(
        len(_words(v)), num_words, relation
    ),
    "detectable_content:number_placeholders": lambda v, num_placeholders, **_: len(
        re.findall(r"\[.*?\]", v)
    )
    >= num_placeholders,
    "detectable_format:number_bullet_lists": lambda v, num_bullets, **_: (
        len(re.findall(r"^\s*\*[^\*].*$", v, flags=re.MULTILINE))
        + len(re.findall(r"^\s*-.*$", v, flags=re.MULTILINE))
    )
    == num_bullets,
    "detectable_format:number_highlighted_sections": lambda v, num_highlights, **_: (
        _n_highlights(v) >= num_highlights
    ),
    "detectable_format:multiple_sections": lambda v, section_spliter, num_sections, **_: len(
        re.split(r"\s?" + re.escape(section_spliter.strip()) + r"\s?\d+\s?", v)
    )
    - 1
    >= num_sections,
    "detectable_format:json_format": lambda v, **_: _json_ok(v),
    "detectable_format:title": lambda v, **_: _title_ok(v),
    "combination:two_responses": lambda v, **_: _two_responses(v),
    "combination:repeat_prompt": lambda v, prompt_to_repeat, **_: v.strip()
    .lower()
    .startswith(str(prompt_to_repeat).strip().lower()),
    "change_case:capital_word_frequency": lambda v,
    capital_frequency,
    capital_relation=None,
    **_: _cmp(sum(w.isupper() for w in _words(v)), capital_frequency, capital_relation),
    "change_case:english_capital": lambda v, **_: v.isupper() and _lang_ok(v, "en"),
    "change_case:english_lowercase": lambda v, **_: v.islower() and _lang_ok(v, "en"),
    "punctuation:no_comma": lambda v, **_: not re.search(r",", v),
    "startend:quotation": lambda v, **_: len(v.strip()) > 1
    and v.strip()[0] == '"'
    and v.strip()[-1] == '"',
}


def _loose_variants(response: str) -> list[str]:
    r = response.split("\n")
    first, last, both = (
        "\n".join(r[1:]).strip(),
        "\n".join(r[:-1]).strip(),
        "\n".join(r[1:-1]).strip(),
    )
    base = [response, first, last, both]
    return (
        base[:1] + [response.replace("*", "")] + base[1:] + [x.replace("*", "") for x in base[1:]]
    )


# checkers that need langdetect: without it they are reported as unavailable and excluded from
# the scores, unless `lenient_missing=True` (then counted as passes, the old behaviour)
LANGDETECT_IDS = frozenset(
    {"language:response_language", "change_case:english_capital", "change_case:english_lowercase"}
)


def checker_status(iid: str, lenient_missing: bool = False) -> str:
    """'scored', 'no_checker' (counted as not followed, as originally), 'unavailable' (langdetect
    missing; excluded) or 'lenient' (langdetect missing; only the language-detection part is
    skipped: the upper/lower-case conditions and the non-empty-response requirement still apply).
    Accuracies with no scored item are None."""
    if iid not in CHECKERS:
        return "no_checker"
    if iid in LANGDETECT_IDS and langdetect is None:
        return "lenient" if lenient_missing else "unavailable"
    return "scored"


def check_example(
    ex: dict[str, Any], response: str, loose: bool = False, lenient_missing: bool = False
) -> list[bool | None]:
    """Per-instruction following flags for one IFEval example
    ({instruction_id_list, kwargs}). Unsupported ids -> False; ids whose checker needs a missing
    optional dependency -> None (excluded), see `checker_status`."""
    candidates = _loose_variants(response) if loose else [response]
    flags: list[bool | None] = []
    for i, iid in enumerate(ex["instruction_id_list"]):
        if checker_status(iid, lenient_missing) == "unavailable":
            flags.append(None)
            continue
        fn = CHECKERS.get(iid)
        kw = {
            k: v
            for k, v in (ex["kwargs"][i] if i < len(ex["kwargs"]) else {}).items()
            if v is not None
        }
        ok = False
        if fn is not None:
            for r in candidates:
                try:
                    if r.strip() and fn(r, **kw):
                        ok = True
                        break
                except (TypeError, re.error):
                    continue
        flags.append(ok)
    return flags


def evaluate_ifeval(
    examples: Sequence[dict[str, Any]], responses: Sequence[str], lenient_missing: bool = False
) -> dict[str, Any]:
    """Strict/loose prompt- and instruction-level accuracy (+ per-category and per-id), with the
    checker status and the number of scored instructions per id. Unavailable checks are
    excluded; a prompt counts if all its scored instructions are followed (prompts without any
    scored instruction are excluded)."""
    ids = sorted({iid for ex in examples for iid in ex["instruction_id_list"]})
    out: dict[str, Any] = {
        "langdetect_available": langdetect is not None,
        "lenient_missing_checkers": lenient_missing,
        "checker_status": {iid: checker_status(iid, lenient_missing) for iid in ids},
    }
    for mode in ("strict", "loose"):
        p_ok = p_tot = i_ok = i_tot = excluded = 0
        tier0: dict[str, list[int]] = defaultdict(lambda: [0, 0])
        tier1: dict[str, list[int]] = defaultdict(lambda: [0, 0])
        for ex, resp in zip(examples, responses, strict=False):
            flags = check_example(
                ex, resp or "", loose=(mode == "loose"), lenient_missing=lenient_missing
            )
            scored = [f for f in flags if f is not None]
            excluded += len(flags) - len(scored)
            if scored:
                p_ok += all(scored)
                p_tot += 1
            i_ok += sum(scored)
            i_tot += len(scored)
            for iid, f in zip(ex["instruction_id_list"], flags, strict=False):
                if f is None:
                    continue
                for d, k in ((tier0, iid.split(":")[0]), (tier1, iid)):
                    d[k][0] += f
                    d[k][1] += 1
        out[mode] = {
            "prompt_acc": p_ok / p_tot if p_tot else None,
            "n_prompts": p_tot,
            "instruction_acc": i_ok / i_tot if i_tot else None,
            "n_instructions": i_tot,
            "n_excluded_instructions": excluded,
            "by_category": {k: a / b for k, (a, b) in sorted(tier0.items())},
            "by_instruction": {k: a / b for k, (a, b) in sorted(tier1.items())},
            "n_scored_by_instruction": {k: b for k, (_, b) in sorted(tier1.items())},
        }
    return out


def ifeval_system_prompt(ex: dict[str, Any], variant: str = "explicit") -> str:
    """System-prompt selection of the original runner (`read_inputs_jsonl`)."""
    explicit = ex.get("system_prompt_explicit")
    if explicit is None:
        explicit = ex.get("system_prompt")
    persona = ex.get("system_prompt_persona")
    if variant == "persona":
        return str(persona or explicit or "")
    return str(explicit or persona or "")


def ifeval_messages(ex: dict[str, Any], variant: str = "explicit") -> list[dict[str, str]]:
    """[system, user] messages for a split IFEval row; a plain IFEval row ({prompt}) is sent
    unchanged as the user turn with an empty system prompt."""
    if "user_prompt" not in ex:
        return [{"role": "system", "content": ""}, {"role": "user", "content": ex["prompt"]}]
    return [
        {"role": "system", "content": ifeval_system_prompt(ex, variant)},
        {"role": "user", "content": ex.get("user_prompt") or ""},
    ]


def split_ifeval_prompt(prompt: str, variant: str, model: str = "gpt-4o-mini") -> dict[str, str]:
    """GPT-4o-mini split of an IFEval prompt into {system_prompt, user_prompt}; on failure the
    whole prompt becomes the user prompt (as in the original preprocessor)."""
    from ..openai_utils import chat

    system = (PROMPTS_DIR / "ifeval_split" / f"{variant}.txt").read_text(encoding="utf-8")
    try:
        out = chat(
            [{"role": "system", "content": system}, {"role": "user", "content": prompt}],
            model=model,
            temperature=None,
            response_format={"type": "json_object"},
        )
        parsed_data: dict[str, str] = json.loads(out)
        return parsed_data
    except Exception:  # noqa: BLE001
        return {"system_prompt": "", "user_prompt": prompt}


def split_ifeval_record(rec: dict[str, Any], model: str = "gpt-4o-mini") -> dict[str, Any]:
    """Original `_process_one`: explicit + persona splits; user prompt from the explicit one."""
    exp = split_ifeval_prompt(rec["prompt"], "explicit", model)
    per = split_ifeval_prompt(rec["prompt"], "persona", model)
    out = {k: v for k, v in rec.items() if k != "prompt"}
    out.update(
        system_prompt=exp.get("system_prompt", ""),
        system_prompt_explicit=exp.get("system_prompt", ""),
        system_prompt_persona=per.get("system_prompt", ""),
        user_prompt=exp.get("user_prompt", rec["prompt"]),
    )
    return out
