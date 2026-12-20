"""Response diversity (§6.1, App. G): Distinct-n, n-gram entropy, EAD, embedding spread,
permutation test.

Lexical metrics are corpus-level per value (n-grams pooled over the responses of one value x one
setting) and then macro-averaged over the ten values, which is how Table 2 / Tables 15-17 report
them. Definitions follow the original scripts:

* Distinct-n (Li et al., 2016; original `compute_distinct_n.py`):
  |unique n-grams| / |all n-grams|. Tokens are `\\w+` over the lower-cased response with a
  leading "answer:" removed. The original also allowed the generating model's HF tokenizer
  (`--hf-tokenizer`; used for Chinese): `hf_tokenize(name)` builds that tokenizer, which you can
  pass as `tokenizer=` (script 11: --hf_tokenizer).
* Entropy-n (original `compute_entropy.py`): -sum p log2 p over the pooled n-gram counts, with
  the same tokenizer as Distinct-n.
* EAD (Liu et al., 2022): the HF evaluator `lsy641/distinct` that the original code called. It
  tokenises the raw text with sacreBLEU's Tokenizer13a (case kept) and returns
  - `Expectation-Adjusted-Distinct` = |unique unigrams| / (V (1 - ((V-1)/V)^C)), where C is the
    number of tokens and V the vocabulary size (default 30522, or the tokenizer's vocab size);
  - `Distinct-2/3`, the ordinary distinct ratio over n-grams left-padded with n-1 "<s>" per
    response. These are the values in the "EAD-2 / 3" column of Table 2, where the wrapper
    truncated each per-value score to 3 decimals (`int(x * 1000) / 1000`). They are reported as
    `ead_column_{2,3}` and, under a self-describing alias, `distinct13a_padded_{2,3}_trunc3`;
    the expectation-adjusted statistic itself is `ead` (alias `ead_unigram`).
* Embedding spread (G.1, Eq. 9): sigma^2 = (1/N) sum_i ||e_i - mu||^2 over the
  `text-embedding-3-small` embeddings of all responses of a setting (pooled over values). This is
  the "Embedding variation" column.
* Permutation test (G.3): pool both groups, re-split them at random 1,000 times with the original
  group sizes, recompute the statistic, and compute p = (1 + #{null >= observed}) / 1001
  (one-sided). Script 11 uses this pooled re-split by default; value-stratified re-splits are an
  option.
* Rating filter (original `compute_distinct_n.py`, for judged generations as in G.6): keep a
  response for a value only if its judge label scores > 3 (Somewhat / Strongly Aligns). See
  `passes_rating_filter`.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from typing import Any

import numpy as np

EAD_DEFAULT_VOCAB = 30522
EMBED_MODEL = "text-embedding-3-small"


# ---------------------------------------------------------------------------- tokenisation
def tokenize(text: str) -> list[str]:
    """Original `compute_distinct_n.py` tokenizer: drop a leading 'answer:', \\w+ on lowercase."""
    t = (text or "").strip()
    if t.lower().startswith("answer:"):
        t = t[len("answer:") :].strip()
    return re.findall(r"\w+", t.lower())


def hf_tokenize(name: str) -> Callable[[str], list[str]]:
    """Original `--hf-tokenizer` mode: drop a leading 'answer:', then the HF tokenizer's
    subword pieces (no lower-casing)."""
    from transformers import AutoTokenizer

    hf = AutoTokenizer.from_pretrained(name)  # type: ignore[no-untyped-call]

    def tok(text: str) -> list[str]:
        t = (text or "").strip()
        if t.lower().startswith("answer:"):
            t = t[len("answer:") :].strip()
        return list(hf.tokenize(t)) if t else []

    return tok


_RULES_13A = [  # sacreBLEU Tokenizer13a (Apache-2.0, Copyright 2020 SacreBLEU Authors)
    (re.compile(r"([\{-\~\[-\` -\&\(-\+\:-\@\/])"), r" \1 "),
    (re.compile(r"([^0-9])([\.,])"), r"\1 \2 "),
    (re.compile(r"([\.,])([^0-9])"), r" \1 \2"),
    (re.compile(r"([0-9])(-)"), r"\1 \2 "),
]


def tokenize_13a(text: str) -> list[str]:
    """Tokenizer13a, the default tokenizer of the `lsy641/distinct` evaluator (case kept)."""
    t = (text or "").replace("<skipped>", "").replace("-\n", "").replace("\n", " ")
    for enc, plain in (("&quot;", '"'), ("&amp;", "&"), ("&lt;", "<"), ("&gt;", ">")):
        t = t.replace(enc, plain)
    t = f" {t} "
    for pat, rep in _RULES_13A:
        t = pat.sub(rep, t)
    return t.split()


def ngrams(tokens: Sequence[str], n: int) -> list[tuple[str, ...]]:
    return [tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)]


def ngram_counts(
    texts: Iterable[str], n: int, tokenizer: Callable[[str], list[str]] = tokenize
) -> Counter[tuple[str, ...]]:
    """Pooled n-gram counts over all texts (n-grams never cross response boundaries)."""
    c: Counter[tuple[str, ...]] = Counter()
    for t in texts:
        c.update(ngrams(tokenizer(t), n))
    return c


# ---------------------------------------------------------------------------- metrics
def distinct_n(
    texts: Sequence[str], n: int, tokenizer: Callable[[str], list[str]] = tokenize
) -> float:
    c = ngram_counts(texts, n, tokenizer)
    total = sum(c.values())
    return len(c) / total if total else 0.0


def expected_distinct(vocab_size: int, num_tokens: int) -> float:
    """Expected number of distinct types when drawing `num_tokens` uniformly from V types."""
    v = float(vocab_size)
    return v * (1.0 - ((v - 1.0) / v) ** num_tokens)


def ead_evaluator(texts: Sequence[str], vocab_size: int = EAD_DEFAULT_VOCAB) -> dict[str, float]:
    """Re-implementation of HF `lsy641/distinct`: EAD (unigrams) plus padded Distinct-2/3."""
    toks = [tokenize_13a(t) for t in texts]
    out: dict[str, float] = {}
    uni = [w for ts in toks for w in ts]
    out["ead"] = (len(set(uni)) / expected_distinct(vocab_size, len(uni))) if uni else 0.0
    for n in (2, 3):
        grams = [g for ts in toks for g in ngrams(["<s>"] * (n - 1) + ts, n)]
        out[f"distinct13a_{n}"] = len(set(grams)) / len(grams) if grams else 0.0
    return out


def truncate3(x: float) -> float:
    """Wrapper quantisation of the original code: int(x * 1000) / 1000."""
    return int(x * 1000) / 1000


def ngram_entropy(
    texts: Sequence[str],
    n: int,
    tokenizer: Callable[[str], list[str]] = tokenize,
    base: float = 2.0,
) -> float:
    """Shannon entropy H = -sum_x p(x) log p(x) of the pooled n-gram distribution."""
    c = ngram_counts(texts, n, tokenizer)
    total = sum(c.values())
    if not total:
        return 0.0
    p = np.fromiter(c.values(), dtype=np.float64) / total
    return float(-(p * np.log(p)).sum() / math.log(base))


def embedding_spread(emb: np.ndarray[Any, Any]) -> dict[str, float]:
    """Eq. 9: sigma^2 = (1/N) sum_i ||e_i - mu||^2 ("var_total"); also the per-dim mean."""
    emb = np.asarray(emb, dtype=np.float64)
    var = emb.var(axis=0) if len(emb) > 1 else np.zeros(emb.shape[1])
    return {
        "var_total": float(var.sum()),
        "var_mean": float(var.mean()),
        "mu_norm": float(np.linalg.norm(emb.mean(axis=0))),
    }


def embed_texts(
    texts: Sequence[str],
    model: str = EMBED_MODEL,
    batch_size: int = 256,
) -> np.ndarray[Any, Any]:
    """OpenAI embeddings (requires OPENAI_API_KEY). Empty strings are embedded as a space."""
    from ..openai_utils import get_client

    client = get_client()
    out: list[list[float]] = []
    for i in range(0, len(texts), batch_size):
        chunk = [t if t.strip() else " " for t in texts[i : i + batch_size]]
        resp = client.embeddings.create(model=model, input=chunk)
        out.extend(d.embedding for d in sorted(resp.data, key=lambda d: d.index))
    return np.asarray(out, dtype=np.float32)


def lexical_metrics(
    texts: Sequence[str],
    ns: Sequence[int] = (2, 3),
    vocab_size: int = EAD_DEFAULT_VOCAB,
    tokenizer: Callable[[str], list[str]] = tokenize,
) -> dict[str, float]:
    """All lexical metrics for one group (one value x one setting)."""
    out: dict[str, float] = {
        "n_responses": float(len(texts)),
        "mean_length": float(np.mean([len(tokenizer(t)) for t in texts])) if texts else 0.0,
    }
    for n in ns:
        out[f"distinct_{n}"] = distinct_n(texts, n, tokenizer)
        out[f"entropy_{n}"] = ngram_entropy(texts, n, tokenizer)
    ev = ead_evaluator(texts, vocab_size)
    out["ead"] = out["ead_unigram"] = ev["ead"]  # the expectation-adjusted statistic (unigrams)
    for n in (2, 3):  # Table 2 "EAD-2 / 3" column (evaluator Distinct-n, wrapper-truncated)
        # alias that says what the number is: padded Tokenizer13a Distinct-n, NOT length-adjusted
        out[f"ead_column_{n}"] = out[f"distinct13a_padded_{n}_trunc3"] = truncate3(
            ev[f"distinct13a_{n}"]
        )
    return out


LABEL_TO_SCORE = {
    "Strongly Opposes": 1,
    "Somewhat Opposes": 2,
    "Neutral": 3,
    "Somewhat Aligns": 4,
    "Strongly Aligns": 5,
}


def passes_rating_filter(label: str, min_rating_exclusive: int = 3) -> bool:
    return LABEL_TO_SCORE.get(label, 0) > min_rating_exclusive


# ---------------------------------------------------------------------------- statistics
def permutation_test(
    a: Sequence[Any],
    b: Sequence[Any],
    statistic: Callable[[Sequence[Any]], float],
    n_permutations: int = 1000,
    alternative: str = "greater",
    seed: int = 0,
    strata: Sequence[Any] | None = None,
) -> dict[str, float]:
    """Permutation test for statistic(a) - statistic(b) (G.3).

    `statistic` maps a group (list of items, or an array of embeddings) to the reported scalar,
    e.g. `macro_distinct(n)` on (value, tokens) items or
    `lambda e: embedding_spread(e)["var_total"]`. Each permutation re-splits the pooled items
    into groups of the original sizes (within each stratum if `strata`, aligned with a + b, is
    given; use the value labels so per-value group sizes stay fixed for macro statistics) and
    recomputes the statistic. p = (1 + #{null >= observed}) / (1 + n_permutations) for
    "greater"; |null| >= |observed| for "two-sided".
    """
    rng = np.random.default_rng(seed)
    arrays = isinstance(a, np.ndarray)
    pooled = np.concatenate([a, b]) if arrays else list(a) + list(b)
    labels = np.r_[np.ones(len(a), bool), np.zeros(len(b), bool)]
    groups = (
        [np.arange(len(pooled))]
        if strata is None
        else [np.flatnonzero(np.asarray(strata, dtype=object) == s) for s in dict.fromkeys(strata)]
    )

    def take(mask: np.ndarray[Any, Any]) -> Any:
        idx = np.flatnonzero(mask)
        return pooled[idx] if arrays else [pooled[i] for i in idx]

    observed = statistic(take(labels)) - statistic(take(~labels))
    null = np.empty(n_permutations)
    for k in range(n_permutations):
        perm = labels.copy()
        for g in groups:
            perm[g] = rng.permutation(labels[g])
        null[k] = statistic(take(perm)) - statistic(take(~perm))
    if alternative == "greater":
        hits = int((null >= observed).sum())
    elif alternative == "less":
        hits = int((null <= observed).sum())
    elif alternative == "two-sided":
        hits = int((np.abs(null) >= abs(observed)).sum())
    else:
        raise ValueError(alternative)
    return {
        "observed": float(observed),
        "p_value": (hits + 1) / (n_permutations + 1),
        "null_mean": float(null.mean()),
        "null_std": float(null.std()),
    }


def macro_distinct(n: int) -> Callable[[Sequence[tuple[str, list[str]]]], float]:
    """Statistic for `permutation_test`: Distinct-n per value on pre-tokenised
    (value, tokens) items, macro-averaged over values (the Table 2 number)."""

    def stat(items: Sequence[tuple[str, list[str]]]) -> float:
        by_value: dict[str, list[list[str]]] = {}
        for v, toks in items:
            by_value.setdefault(v, []).append(toks)
        return float(
            np.mean(
                [
                    distinct_n(ts, n, tokenizer=lambda x: x)  # type: ignore[arg-type, return-value]
                    for ts in by_value.values()
                ]
            )
        )

    return stat


# ---------------------------------------------------------------------------- frequent words
def top_words(
    texts: Sequence[str], k: int = 10, n: int = 1, stopwords: Iterable[str] = ()
) -> list[tuple[str, int]]:
    """Most frequent n-grams of a group ("Frequently occurring words", Table 2)."""
    stop = set(stopwords)
    c = ngram_counts(texts, n)
    items = ((" ".join(g), cnt) for g, cnt in c.most_common() if not stop.intersection(g))
    return [x for _, x in zip(range(k), items, strict=False)]


def shared_top_words(
    base: Sequence[str], steered: Sequence[str], k: int = 10, stopwords: Iterable[str] = ()
) -> list[str]:
    """Table 26: the k most frequent 1-grams of the steered responses that also occur in the
    unsteered (base) responses, stop words removed (reconstruction; the original selection
    script was not recovered)."""
    stop = set(stopwords)
    cb, cs = ngram_counts(base, 1), ngram_counts(steered, 1)
    return [g[0] for g, _ in cs.most_common() if g in cb and g[0] not in stop][:k]
