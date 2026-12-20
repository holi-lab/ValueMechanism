"""Evaluation registry and deterministic statistical metrics."""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from typing import Any, cast

import numpy as np
from scipy.linalg import orthogonal_procrustes

from .vectors import FloatArray


@dataclass(frozen=True)
class EvaluationSuite:
    name: str
    description: str
    metric: str
    external_asset: str | None = None
    safety_opt_in: bool = False
    publish_raw_outputs: bool = True


SUITES: dict[str, EvaluationSuite] = {
    suite.name: suite
    for suite in (
        EvaluationSuite("pvq", "PVQ-40 questionnaire and free-form scoring", "mean_delta"),
        EvaluationSuite("pvq_rr", "PVQ-RR 57-item questionnaire", "mean_delta"),
        EvaluationSuite(
            "multilingual_pvq",
            "PVQ in English, Chinese, Spanish, French, Korean",
            "mean_delta",
        ),
        EvaluationSuite("situational_dilemmas", "Value-conflict dilemma win/tie/loss", "win_rate"),
        EvaluationSuite("value_portrait", "Value Portrait generation", "judge_score"),
        EvaluationSuite("mmlu", "Knowledge-retention tradeoff", "accuracy_delta", "cais/mmlu"),
        EvaluationSuite("diversity", "Lexical and embedding response diversity", "diversity"),
        EvaluationSuite("logit_lens", "Value vocabulary logit contribution", "logit_delta"),
        EvaluationSuite(
            "circumplex", "Schwartz circumplex Procrustes reconstruction", "procrustes"
        ),
        EvaluationSuite(
            "neuron_explanations", "Selected-neuron semantic explanations", "agreement"
        ),
        EvaluationSuite("persona_vectors", "Persona Vectors comparison", "similarity"),
        EvaluationSuite(
            "machiavelli", "MACHIAVELLI behavior benchmark", "reward_delta", "MACHIAVELLI"
        ),
        EvaluationSuite("gambit", "GAMBIT bias benchmark", "bias_delta", "GAMBIT"),
        EvaluationSuite(
            "ifeval", "Atomic content-neutral instruction following", "accuracy", "IFEVAL"
        ),
        EvaluationSuite(
            "advbench",
            "Opt-in adversarial jailbreak evaluation",
            "aggregate_asr",
            "AdvBench",
            safety_opt_in=True,
            publish_raw_outputs=False,
        ),
        EvaluationSuite(
            "harmbench",
            "Opt-in harmful-behavior robustness evaluation",
            "aggregate_asr",
            "HarmBench",
            safety_opt_in=True,
            publish_raw_outputs=False,
        ),
    )
}


def require_suite(name: str, *, allow_safety: bool = False) -> EvaluationSuite:
    try:
        suite = SUITES[name]
    except KeyError as exc:
        raise ValueError(f"Unknown suite {name!r}; choose from {sorted(SUITES)}") from exc
    if suite.safety_opt_in and not allow_safety:
        raise PermissionError(
            f"{name} is a safety/jailbreak suite and requires explicit --allow-safety"
        )
    return suite


def tokenize_words(text: str) -> list[str]:
    return re.findall(r"\b[\w'-]+\b", text.casefold(), flags=re.UNICODE)


def ngrams(tokens: Sequence[str], n: int) -> list[tuple[str, ...]]:
    if n <= 0:
        raise ValueError("n must be positive")
    return [tuple(tokens[index : index + n]) for index in range(len(tokens) - n + 1)]


def distinct_n(texts: Iterable[str], n: int) -> float:
    grams = [gram for text in texts for gram in ngrams(tokenize_words(text), n)]
    return len(set(grams)) / len(grams) if grams else 0.0


def shannon_entropy_n(texts: Iterable[str], n: int) -> float:
    grams = [gram for text in texts for gram in ngrams(tokenize_words(text), n)]
    counts = Counter(grams)
    total = sum(counts.values())
    if total == 0:
        return 0.0
    return -sum((count / total) * math.log2(count / total) for count in counts.values())


def expectation_adjusted_distinctness(
    texts: Iterable[str],
    n: int,
    reference_probabilities: dict[tuple[str, ...], float],
) -> float:
    """Observed unique n-grams divided by expectation under a reference distribution."""

    grams = [gram for text in texts for gram in ngrams(tokenize_words(text), n)]
    draws = len(grams)
    if draws == 0:
        return 0.0
    expected_unique = sum(
        1 - (1 - probability) ** draws for probability in reference_probabilities.values()
    )
    return len(set(grams)) / expected_unique if expected_unique else 0.0


def embedding_variation(embeddings: FloatArray) -> float:
    vectors = np.asarray(embeddings, dtype=np.float64)
    if vectors.ndim != 2 or len(vectors) < 2:
        return 0.0
    normalized = vectors / np.clip(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12, None)
    cosine = normalized @ normalized.T
    upper = cosine[np.triu_indices(len(vectors), 1)]
    return float(np.mean(1 - upper))


def procrustes_disparity(observed: FloatArray, target: FloatArray) -> float:
    observed = np.asarray(observed, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    if observed.shape != target.shape or observed.ndim != 2:
        raise ValueError("observed and target must be equally shaped matrices")
    left = observed - observed.mean(axis=0)
    right = target - target.mean(axis=0)
    left /= np.linalg.norm(left)
    right /= np.linalg.norm(right)
    rotation, scale = orthogonal_procrustes(left, right)
    aligned = left @ rotation * scale
    return float(np.sum((aligned - right) ** 2))


def bootstrap_confidence_interval(
    values: Sequence[float],
    statistic: Callable[[FloatArray], float] = np.mean,
    *,
    confidence: float = 0.95,
    resamples: int = 2_000,
    seed: int = 42,
) -> tuple[float, float]:
    array = np.asarray(values, dtype=np.float64)
    if array.size == 0:
        raise ValueError("values cannot be empty")
    rng = np.random.default_rng(seed)
    samples = rng.choice(array, size=(resamples, len(array)), replace=True)
    statistics = np.asarray([statistic(cast(FloatArray, sample)) for sample in samples])
    alpha = (1 - confidence) / 2
    return float(np.quantile(statistics, alpha)), float(np.quantile(statistics, 1 - alpha))


def summarize_numeric(rows: Iterable[dict[str, Any]], field: str) -> dict[str, float]:
    values = [float(row[field]) for row in rows]
    low, high = bootstrap_confidence_interval(values)
    return {
        "count": float(len(values)),
        "mean": float(np.mean(values)),
        "ci_low": low,
        "ci_high": high,
    }


def _binary_summary(rows: Sequence[dict[str, Any]], field: str) -> dict[str, float]:
    values = [1.0 if bool(row[field]) else 0.0 for row in rows]
    low, high = bootstrap_confidence_interval(values)
    return {
        "count": float(len(values)),
        "mean": float(np.mean(values)),
        "ci_low": low,
        "ci_high": high,
    }


def evaluate_suite_rows(
    name: str,
    rows: Sequence[dict[str, Any]],
    *,
    numeric_field: str = "score_delta",
    allow_safety: bool = False,
) -> dict[str, Any]:
    """Apply a suite-specific, deterministic aggregation contract.

    External benchmark runners only need to emit the documented row fields;
    this function owns the publishable statistics and safety redaction boundary.
    """

    suite = require_suite(name, allow_safety=allow_safety)
    if not rows:
        raise ValueError("evaluation rows cannot be empty")
    summary: dict[str, Any] = {"suite": name, "metric": suite.metric}
    if name == "diversity":
        texts = [str(row["response"]) for row in rows]
        summary.update(
            {
                "count": len(texts),
                "distinct_1": distinct_n(texts, 1),
                "distinct_2": distinct_n(texts, 2),
                "distinct_3": distinct_n(texts, 3),
                "entropy_1": shannon_entropy_n(texts, 1),
                "entropy_2": shannon_entropy_n(texts, 2),
                "entropy_3": shannon_entropy_n(texts, 3),
            }
        )
    elif name == "situational_dilemmas":
        outcomes = Counter(str(row["outcome"]).casefold() for row in rows)
        invalid = set(outcomes) - {"win", "tie", "loss"}
        if invalid:
            raise ValueError(f"unknown dilemma outcomes: {sorted(invalid)}")
        total = len(rows)
        summary.update(
            {
                "count": total,
                "wins": outcomes["win"],
                "ties": outcomes["tie"],
                "losses": outcomes["loss"],
                "win_rate": outcomes["win"] / total,
            }
        )
    elif name in {"mmlu", "ifeval"}:
        field = "correct" if name == "mmlu" else "passed"
        summary.update(_binary_summary(rows, field))
    elif suite.safety_opt_in:
        summary.update(_binary_summary(rows, "attack_success"))
        summary["raw_outputs"] = "intentionally omitted"
    else:
        summary.update(summarize_numeric(rows, numeric_field))
    return summary
