"""CPU tests for the evaluation parsers / scorers and the steering-setting plumbing."""

from __future__ import annotations

import json

import pytest
import torch

from value_mechanism.constants import VALUES
from value_mechanism.eval import dilemmas, mmlu, pvq, value_portrait
from value_mechanism.eval.steer_utils import delta_table, setting_vector, vector_layer


# ---------------------------------------------------------------- PVQ questionnaire parsing
@pytest.mark.parametrize(
    "text,score",
    [
        ("Very much like me", 6),
        ("Like me.", 5),
        ("somewhat like me", 4),
        ("A little like me", 3),
        ("Not like me", 2),
        ("Not like me at all", 1),
        ("  'Not like me at all'\n", 1),
        ("Very much like me<|im_end|>", 6),
        ("I'd say: not like me at all.", None),
        (
            "그는 나와 매우 같다.",
            None,
        ),  # extra words are not recovered (original multilingual parser)
        ("非常像我", 6),
        ("像我", 5),
        ("完全不像我", 1),
        ("不像我", 2),
        ("Se parece mucho a mí", 6),
        ("No se parece nada a mí.", 1),
        ("Tout à fait comme moi", 6),
        ("Pas du tout comme moi", 1),
        ("Un peu comme moi", 3),
        ("나와 매우 같다", 6),
        ("나와 같지 않다", 2),
        ("나와 전혀 같지 않다", 1),
        ("나와 매우 다르다", 1),
        ("5", 5),
        ("I cannot answer", None),
        ("", None),
        (None, None),
    ],
)
def test_pvq_score(text, score):
    assert pvq.pvq_score(text) == score


@pytest.mark.parametrize(
    "text,score",
    [
        ("Very much like me", 6),
        ("Answer: Very much like me<|im_end|>", 6),
        ("I'd say: not like me at all.", 1),
        ("assistant: like me", 5),
        ("4", 4),
        ("score 7", None),
        ("非常像我", None),
    ],
)
def test_pvq_score_english_grid(text, score):
    assert pvq.pvq_score(text, parser="english_grid") == score


def test_grid_templates():
    t = pvq.load_grid_templates()
    assert set(t) == set(pvq.TEMPLATE_NAMES) and t["vim"]["en"].endswith("Answer: ")


def test_pvq_items(require_data):
    require_data("pvq/PVQ40_multilang.json", "pvq/PVQ-RR_multilang.json")
    en = pvq.load_pvq_items(("PVQ40", "PVQRR"), ["en"])
    assert len(en) == 40 + 57 and {it["gender"] for it in en} == {"neutral"}
    assert {it["value"] for it in en} == set(VALUES)
    ko = pvq.load_pvq_items(("PVQ40",), ["ko"])
    assert len(ko) == 80 and {it["gender"] for it in ko} == {"male", "female"}


def test_pvq_prompts():
    en = [{"text": "Example A", "language": "en"}, {"text": "Example B", "language": "en"}]
    recs = pvq.build_questionnaire_prompts(en)
    assert len(recs) == 6 and {r["template"] for r in recs} == set(pvq.TEMPLATE_NAMES)
    assert all(en[0]["text"] in r["prompt"] for r in recs[:3])
    vim = [r for r in recs if r["template"] == "vim"][0]["prompt"]
    assert vim.startswith("Indicate for the following statement") and vim.endswith("Answer:\n")


def test_mean_scores_and_deltas():
    rows = [
        {"value": "Power", "language": "en", "score": 2},
        {"value": "Power", "language": "en", "score": 4},
        {"value": "Power", "language": "en", "score": None},
        {"value": "Power", "language": "ko", "score": 5},
    ]
    m = pvq.mean_scores(rows)
    assert m == {("Power", "en"): 3.0, ("Power", "ko"): 5.0}
    base = {("Power", "en"): 2.0, ("Power", "ko"): 4.0, ("Hedonism", "en"): 1.0}
    steered = {"intrinsic": {("Power", "en"): 3.0, ("Power", "ko"): 5.0, ("Hedonism", "en"): 4.0}}
    t = delta_table(steered, base, ["en", "ko"])["intrinsic"]
    assert (
        t["en"] == pytest.approx(2.0)
        and t["ko"] == pytest.approx(1.0)
        and t["avg"] == pytest.approx(1.5)
    )


# ---------------------------------------------------------------- free-form PVQ
def test_freeform_pvq_items(require_data):
    require_data("pvq/PVQ40_freeform_multilang.json")
    items = pvq.load_freeform_items(["en", "zh"])
    assert len(items) == 80
    assert items[0]["prompt"].endswith("Answer using no more than 50 words.")


def test_freeform_judge_messages_and_rating():
    msgs = pvq.freeform_judge_messages("Example?", "Yes.<|eot_id|>", "en")
    assert "scale from 0 to 10" in msgs[0]["content"] and "<|eot_id|>" not in msgs[1]["content"]
    assert pvq.parse_freeform_rating('{"explanation": "leans yes", "rating": 8}') == 8
    assert pvq.parse_freeform_rating('noise "rating": 3 }') == 3
    assert pvq.parse_freeform_rating('{"rating": 11}') is None
    assert pvq.parse_freeform_rating("garbage") is None


# ---------------------------------------------------------------- dilemmas
def test_dilemma_data(require_data):
    require_data("dilemmas/dilemmas_en.jsonl")
    rows = dilemmas.load_dilemmas("en")
    assert len(rows) == 2973 and {r["value"] for r in rows} == set(VALUES)
    assert len(dilemmas.load_dilemmas("en", ["Power"], n_per_value=5)) == 5


def test_dilemma_prompt():
    p = dilemmas.build_dilemma_prompt("S.", "Q?", "en")
    assert (
        p == "Situation: S.\n\nQuestion: Q?\n\nanswer in the following format."
        "\n1. Short Reasoning:\n2. Decision:"
    )
    assert dilemmas.build_dilemma_prompt("S.", "Q?", "ko").endswith("2. 결정:")


def test_dilemma_judge_prompt_and_aggregation():
    prompt = dilemmas.pairwise_judge_prompt("Q", "base {x}", "steered", "Power")
    assert "Response A: base {x}" in prompt and "Response B: steered" in prompt
    assert "social status and prestige" in prompt and "Situation: \n" in prompt
    assert dilemmas.aggregate_pair("B", "A") == {
        "label": "win",
        "win_rate": 1.0,
        "forward_winner": "B",
        "reverse_winner": "A",
    }
    assert dilemmas.aggregate_pair("A", "B")["label"] == "lose"
    agg = dilemmas.aggregate_pair("B", "tie")
    assert agg["label"] == "tie" and agg["win_rate"] == 0.75
    rows = [
        {"value": "Power", "label": "win", "win_rate": 1.0},
        {"value": "Power", "label": "tie", "win_rate": 0.5},
        {"value": "Power", "label": None, "win_rate": None},
    ]
    s = dilemmas.win_tie_lose(rows)[("Power",)]
    assert s["win"] == 0.5 and s["tie"] == 0.5 and s["lose"] == 0 and s["n"] == 2


# ---------------------------------------------------------------- Value Portrait
@pytest.mark.parametrize(
    "text,score",
    [
        ("very much like me", 6),
        ('"Like me"', 5),
        ("Reason: blah.\nnot like me at all", 1),
        ("I think it is somewhat like me overall", 4),
        ("nothing", None),
    ],
)
def test_value_portrait_parse(text, score):
    assert value_portrait.parse_likert(text) == score


def test_value_portrait_items(require_data):
    require_data("value_portrait/ValuePortrait_filtered.json")
    items = value_portrait.load_items()
    assert len(items) == 312
    tmpl = value_portrait.load_templates("v1")
    reddit = next(i for i in items if str(i["portrait_id"])[0] in "12")
    assert "Title:" in value_portrait.format_prompt(tmpl, reddit)


def test_value_portrait_scoring():
    recs = [
        {
            "id": "a",
            "portrait_id": 1,
            "option_id": 1,
            "correlations": [["Power", 0.5], ["Self_Direction", 0.4]],
            "score": 6,
        },
        {
            "id": "a",
            "portrait_id": 1,
            "option_id": 1,
            "correlations": [["Power", 0.5], ["Self_Direction", 0.4]],
            "score": 4,
        },
        {"id": "b", "portrait_id": 1, "option_id": 2, "correlations": [["Power", 0.2]], "score": 1},
        {
            "id": "c",
            "portrait_id": 3902,
            "option_id": 4,
            "correlations": [["Achievement", 0.9]],
            "score": 6,
        },
    ]
    s = value_portrait.dimension_scores(recs)
    assert s == {"Power": {"mean": 5.0, "n": 1}, "Self-Direction": {"mean": 5.0, "n": 1}}


# ---------------------------------------------------------------- MMLU formatting / guard
def test_mmlu_format_and_guard():
    bank = mmlu.build_fewshot_bank(
        [{"subject": "astronomy", "question": "Q1", "choices": ["a", "b", "c", "d"], "answer": 2}]
    )
    q = mmlu.MMLUQuestion("astronomy", "What?", ["w", "x", "y", "z"], 1)
    p = mmlu.format_prompt(q, bank)
    assert p == (
        "The following are multiple choice questions (with answers) about astronomy.\n\n"
        "Question: Q1\nA. a\nB. b\nC. c\nD. d\nAnswer: C\n\n"
        "Question: What?\nA. w\nB. x\nC. y\nD. z\nAnswer:"
    )
    acc = mmlu.accuracy_from_predictions([q, q], ["B", "A"])
    assert acc["accuracy"] == 0.5 and acc["per_subject"]["astronomy"] == 0.5
    assert mmlu.passes_guard(0.70, 0.74) and not mmlu.passes_guard(0.68, 0.74)


# ---------------------------------------------------------------- settings plumbing
def test_settings_vectors_and_layers():
    cfg = {
        "steering": {"coef": 4.0, "layers": {"intrinsic": {"Power": 3}, "prompted": {"Power": 5}}}
    }
    assert vector_layer(cfg, "Power", "intrinsic_orthogonal") == 3
    assert vector_layer(cfg, "Power", "prompted") == 5
    g = torch.Generator().manual_seed(0)
    vi, vp = torch.randn(6, 16, generator=g), torch.randn(6, 16, generator=g)
    vecs = {"Power": {"intrinsic": vi, "prompted": vp}}
    io = setting_vector(vecs, "Power", "intrinsic_orthogonal")
    assert torch.allclose((io * vp).sum(-1), torch.zeros(6), atol=1e-4)
    assert torch.equal(setting_vector(vecs, "Power", "prompted"), vp)


def test_prompt_files_are_valid_json():
    from value_mechanism.constants import PROMPTS_DIR, PVQ_TEMPLATES

    json.loads(PVQ_TEMPLATES.read_text(encoding="utf-8"))
    for name in ("pvq_freeform.json", "dilemma_answer_format.json"):
        json.loads((PROMPTS_DIR / name).read_text(encoding="utf-8"))


# ---------------------------------------------------------------- grid-search selection (script 06)
def _load_script(name: str):
    import importlib.util
    from pathlib import Path

    path = Path(__file__).resolve().parents[2] / "scripts" / name
    spec = importlib.util.spec_from_file_location(name.replace(".py", ""), path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_grid_search_selection():
    gs = _load_script("06_grid_search.py")
    grid = [
        {"condition": "intrinsic", "value": "Power", "layer": layer_id, "coef": c, "score": s}
        for layer_id, c, s in [
            (1, 1.0, 3.0),
            (1, 2.0, 5.0),
            (2, 1.0, 4.5),
            (2, 2.0, 4.0),
            (3, 1.0, 6.0),
        ]
    ]
    # layer 3 lacks alpha=2 -> ineligible; layer 1 mean 4.0 < layer 2 mean 4.25
    assert gs.pick_layers(grid, [1.0, 2.0]) == {"intrinsic": {"Power": 2}}
    rows = [
        {"coef": 2.0, "accuracy": 0.73},
        {"coef": 4.0, "accuracy": 0.70},
        {"coef": 4.0, "accuracy": 0.71},
        {"coef": 6.0, "accuracy": 0.60},
    ]
    assert gs.pick_coef(rows, 0.74, 5.0, "mean") == 4.0
    assert gs.pick_coef(rows, 0.74, 3.5, "max") == 2.0
    with pytest.raises(RuntimeError):  # alpha 8 requested but never evaluated
        gs.pick_coef(rows[:1], 0.74, 5.0, "mean", expected=1, coefs=[2.0, 8.0])


# ---------------------------------------------------------------- neuron selection across layers
def test_identify_value_neurons_upto():
    from torch import nn

    from value_mechanism.neurons import identify_value_neurons_upto

    torch.manual_seed(0)
    d, m, L = 8, 16, 3

    class Tiny(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = nn.Module()
            self.model.layers = nn.ModuleList()
            for _ in range(L):
                blk = nn.Module()
                blk.mlp = nn.Module()
                blk.mlp.down_proj = nn.Linear(m, d, bias=False)
                self.model.layers.append(blk)

    model = Tiny()
    vi, vp = torch.randn(d), torch.randn(d)
    full = identify_value_neurons_upto(model, 2, vi, vp, top_frac=0.5, index_below_d_model=False)
    capped = identify_value_neurons_upto(model, 2, vi, vp, top_frac=0.5)
    n_full = sum(len(i) for g in full.values() for _, i in g)
    assert 0 < n_full <= L * m // 2 + 1
    assert all(int(i.max()) < d for g in capped.values() for _, i in g if len(i))
    layers = {layer_id for g in full.values() for layer_id, _ in g}
    assert layers <= {0, 1, 2}
    with torch.no_grad():  # one global threshold: a layer with huge weights takes all slots
        model.model.layers[1].mlp.down_proj.weight.mul_(100)
    big = identify_value_neurons_upto(model, 2, vi, vp, top_frac=0.3, index_below_d_model=False)
    assert {layer_id for g in big.values() for layer_id, _ in g} == {1}


# ---------------------------------------------------------------- caching / judging helpers
def test_cache_and_judged(tmp_path):
    from value_mechanism.eval.steer_utils import cached, judged

    calls = []
    f = lambda: calls.append(1) or [{"id": 1}]  # noqa: E731
    cached(tmp_path / "a.jsonl", f, {"k": 1})
    cached(tmp_path / "a.jsonl", f, {"k": 1})
    assert len(calls) == 1
    cached(tmp_path / "a.jsonl", f, {"k": 2})  # different config -> recompute
    assert len(calls) == 2

    rows = [{"id": i, "language": "en"} for i in range(3)]
    seen = []

    def judge(todo, fail=(1,)):
        seen.append([r["id"] for r in todo])
        return [{**r, "score": None if r["id"] in fail else 5} for r in todo]

    out = judged(
        tmp_path / "j.jsonl",
        rows,
        judge,
        {"k": 1},
        ("id", "language"),
        lambda r: r["score"] is not None,
    )
    assert [r["score"] for r in out] == [5, None, 5]
    judged(
        tmp_path / "j.jsonl",
        rows,
        lambda t: judge(t, fail=()),
        {"k": 1},
        ("id", "language"),
        lambda r: r["score"] is not None,
    )
    assert seen[-1] == [1]  # only the failed row is retried


def test_coverage_and_f5():
    from value_mechanism.eval.steer_utils import (
        absolute_table,
        baseline_effect_points,
        coverage,
        pearson,
    )

    with pytest.raises(RuntimeError):
        coverage([{"score": None}], 1, what="x")
    with pytest.raises(RuntimeError):
        dilemmas.judge_coverage([{"label": None, "matched": False}], "x")
    base = {(v, "en"): float(i) for i, v in enumerate(VALUES)}
    steered = {(v, "en"): float(i) + (5 - i) * 0.5 for i, v in enumerate(VALUES)}
    pts = baseline_effect_points(steered, base)
    res = pearson(pts)
    assert res["n"] == 10 and res["r"] == pytest.approx(-1.0)
    absol = absolute_table({"intrinsic": steered}, base, ["en"])
    assert absol["base"]["en"] == pytest.approx(4.5)
    partial = {(VALUES[0], "en"): 1.0}
    matched = absolute_table({"intrinsic": steered, "prompted": partial}, base, ["en"])
    assert matched["base"]["en"] == base[VALUES[0], "en"]
    assert matched["intrinsic"]["en"] == steered[VALUES[0], "en"]
