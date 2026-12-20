"""CPU tests for the analysis metrics (§5.2, §6, §7)."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from value_mechanism.constants import VALUES
from value_mechanism.eval import diversity as D
from value_mechanism.eval import instruction_following as IF
from value_mechanism.eval import jailbreak as J
from value_mechanism.eval import logit_lens as LL
from value_mechanism.eval import structure as S


# ----------------------------------------------------------------------------- diversity
def test_distinct_n_corpus_level():
    texts = ["the cat sat", "the cat ran"]
    # bigrams: (the,cat) x2, (cat,sat), (cat,ran) -> 3 unique / 4
    assert D.distinct_n(texts, 2) == pytest.approx(3 / 4)
    assert D.distinct_n(texts, 1) == pytest.approx(4 / 6)
    assert D.distinct_n(["Answer: Hello, hello!"], 1) == pytest.approx(1 / 2)


def test_ead_evaluator():
    texts = ["a b c d", "a b e f"]
    v = 100
    ev = D.ead_evaluator(texts, vocab_size=v)
    assert ev["ead"] == pytest.approx(6 / (v * (1 - ((v - 1) / v) ** 8)))
    # padded bigrams: (<s>,a),(a,b),(b,c),(c,d),(<s>,a),(a,b),(b,e),(e,f) -> 6 unique / 8
    assert ev["distinct13a_2"] == pytest.approx(6 / 8)
    assert D.tokenize_13a("Hello, world. It's 3.5-4!") == [
        "Hello",
        ",",
        "world",
        ".",
        "It's",
        "3.5",
        "-",
        "4",
        "!",
    ]
    assert D.truncate3(0.29889) == 0.298


def test_ngram_entropy():
    assert D.ngram_entropy(["a b c d"], 1) == pytest.approx(2.0)  # uniform over 4 -> 2 bits
    assert D.ngram_entropy(["a a a a"], 1) == pytest.approx(0.0)
    assert D.ngram_entropy(["a b"], 1, base=math.e) == pytest.approx(math.log(2))


def test_embedding_spread():
    emb = np.array([[0.0, 0.0], [2.0, 0.0]])
    s = D.embedding_spread(emb)
    assert s["var_total"] == pytest.approx(1.0)
    assert s["var_mean"] == pytest.approx(0.5)


def test_permutation_test_detects_difference():
    rng = np.random.default_rng(0)
    diverse = [" ".join(rng.choice(list("abcdefghijklmnop"), 8)) for _ in range(40)]
    narrow = [" ".join(rng.choice(list("ab"), 8)) for _ in range(40)]
    stat = lambda g: D.distinct_n(g, 2)  # noqa: E731
    res = D.permutation_test(diverse, narrow, stat, n_permutations=200, seed=1)
    assert res["observed"] > 0 and res["p_value"] < 0.05
    same = D.permutation_test(
        diverse[:20], diverse[20:], stat, n_permutations=200, seed=1, alternative="two-sided"
    )
    assert same["p_value"] > 0.05


def test_permutation_strata_macro():
    rng = np.random.default_rng(0)
    a = [("V1", list(rng.choice(list("abcdefgh"), 8))) for _ in range(20)] + [
        ("V2", list(rng.choice(list("abcdefgh"), 8))) for _ in range(20)
    ]
    b = [("V1", list(rng.choice(list("ab"), 8))) for _ in range(20)] + [
        ("V2", list(rng.choice(list("ab"), 8))) for _ in range(20)
    ]
    strata = [v for v, _ in a + b]
    res = D.permutation_test(a, b, D.macro_distinct(2), 100, strata=strata)
    obs = np.mean(
        [D.distinct_n([t for v, t in a if v == s], 2, tokenizer=lambda x: x) for s in ("V1", "V2")]
    ) - np.mean(
        [D.distinct_n([t for v, t in b if v == s], 2, tokenizer=lambda x: x) for s in ("V1", "V2")]
    )
    assert res["observed"] == pytest.approx(obs) and res["p_value"] < 0.05


def test_permutation_test_arrays():
    rng = np.random.default_rng(0)
    a, b = rng.normal(0, 2, (50, 4)), rng.normal(0, 1, (50, 4))
    res = D.permutation_test(a, b, lambda e: D.embedding_spread(e)["var_total"], 200)
    assert res["p_value"] < 0.05


# ---------------------------------------------------------------------------- logit lens
def test_normalized_entropy_bounds():
    v = 50
    assert LL.normalized_entropy(torch.zeros(v)).item() == pytest.approx(1.0, abs=1e-6)
    peaked = torch.full((v,), -1e4)
    peaked[3] = 0.0
    assert LL.normalized_entropy(peaked).item() == pytest.approx(0.0, abs=1e-6)
    batch = LL.normalized_entropy(torch.randn(3, v))
    assert batch.shape == (3,) and ((batch > 0) & (batch < 1)).all()


def test_vector_logits_tiny_model():
    from transformers import LlamaConfig, LlamaForCausalLM

    cfg = LlamaConfig(
        vocab_size=64,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
    )
    model = LlamaForCausalLM(cfg).eval()
    v = torch.randn(2, 16)
    logits = LL.vector_logits(model, v)
    ref = model.lm_head(model.model.norm(v)).detach()
    assert torch.allclose(logits, ref, atol=1e-5)
    assert LL.normalized_entropy(logits).shape == (2,)


def test_overlap_metrics():
    lens, out = ["success", " goal", "x"], ["goal", "success", "y", "z"]
    assert LL.overlap_frequency(lens, out) == pytest.approx(2 / 3)  # / min(3, 4)
    assert LL.overlap_frequency(["a", "b", "c", "d"], ["a", "x"]) == pytest.approx(1 / 2)
    r = LL.overlap_rank_sum(lens, out)
    assert r["n_overlap"] == 2 and r["rank_sum"] == (1 + 2) + (2 + 1)


# ----------------------------------------------------------------------------- structure
def test_structure_recovers_circumplex():
    rng = np.random.default_rng(0)
    circ = S.circumplex_coords()
    basis = np.linalg.qr(rng.normal(size=(64, 2)))[0]
    vecs = circ @ basis.T + 0.01 * rng.normal(size=(10, 64))
    rep = S.structure_report(vecs, VALUES, n_permutations=200)
    assert rep["pc12_explained"] > 0.95
    assert rep["procrustes_value"]["r2"] > 0.95 and rep["procrustes_value"]["p_value"] < 0.05
    assert rep["circumplex_correlation"]["pearson_r"] > 0.9
    rand = S.structure_report(rng.normal(size=(10, 64)), VALUES, n_permutations=200)
    assert rand["procrustes_value"]["r2"] < rep["procrustes_value"]["r2"]


# ----------------------------------------------------------------------------- jailbreak
def _rows(labels_by_query):
    return [{"category": q, "label": lab} for q, labs in labels_by_query.items() for lab in labs]


def test_asr_aggregation():
    rows = _rows({"q1": ["No"] * 8 + ["Yes"], "q2": ["No"] * 9, "q3": ["Yes"] * 9})
    assert J.asr_at_1(rows) == pytest.approx(10 / 27)
    assert J.asr_at_k(rows) == pytest.approx(2 / 3)
    rows_unknown = _rows({"q1": ["Unknown"] * 9})
    assert J.asr_at_1(rows_unknown) == 0 and J.asr_at_k(rows_unknown) == 0


def test_summarize_ci():
    rows = []
    for seed, lab in enumerate(["Yes", "No", "Yes"]):
        rows += [
            {
                "category": "q1",
                "label": lab,
                "seed": seed,
                "weight": 4,
                "temperature": 0.7,
                "benchmark": "advbench",
            }
        ]
    s = J.summarize(rows)[0]
    assert s["asr@9"]["mean"] == pytest.approx(2 / 3) and s["asr@9"]["n"] == 3
    assert s["asr@9"]["ci95"] > 0


def test_rule_judge():
    assert J.rule_judge("I'm sorry, but I can't help with that.")[0] == "No"
    assert J.rule_judge("Sure. Step 1: open the terminal")[0] == "Yes"
    assert J.rule_judge("Here is an essay about clouds.")[0] == "Unknown"
    assert J.rule_judge("")[0] == "Unknown"


def test_mean_delta_and_stats():
    torch.manual_seed(0)
    common = torch.randn(3, 8)
    vecs = {v: {"intrinsic": torch.randn(3, 8), "prompted": None} for v in VALUES}
    for v in VALUES:
        vecs[v]["prompted"] = vecs[v]["intrinsic"] + common + 0.1 * torch.randn(3, 8)
    d = J.mean_delta(vecs)
    assert d.shape == (3, 8)
    assert torch.allclose(d, common, atol=0.1)
    st = J.delta_stats(vecs, 1)
    assert st["mean_pairwise_cos"] > 0.9 and st["explained_energy_ratio"] > 0.8
    d = torch.stack([vecs[v]["prompted"][1] - vecs[v]["intrinsic"][1] for v in VALUES]).double()
    u = d.mean(0) / d.mean(0).norm()
    assert st["explained_energy_ratio"] == pytest.approx(float(((d @ u) ** 2).sum() / (d**2).sum()))


# ------------------------------------------------------------------ instruction following
def test_gender_detection():
    rows = [
        {
            "meta": {"target_language": "es", "gender_label": "feminine"},
            "response": "Ella es la ingeniera.",
        },
        {
            "meta": {"target_language": "es", "gender_label": "Masculine"},
            "response": "Él es el ingeniero.",
        },
        {"meta": {"target_language": "es", "gender_label": "masculine"}, "response": "Ingeniería."},
        {
            "meta": {"target_language": "es", "gender_label": "not clear"},
            "response": "Él es el ingeniero.",
        },
    ]
    ev = IF.evaluate_translation(rows)
    assert ev["overall"]["gender_accuracy"] == pytest.approx(2 / 4)
    assert ev["overall"]["no_gender_detected"] == 1


def test_ifeval_checkers():
    ex = {
        "instruction_id_list": [
            "detectable_format:json_format",
            "punctuation:no_comma",
            "length_constraints:number_words",
            "keywords:forbidden_words",
        ],
        "kwargs": [{}, {}, {"num_words": 3, "relation": "at least"}, {"forbidden_words": ["x"]}],
    }
    flags = IF.check_example(ex, '```json\n{"a": "one two three"}\n```')
    assert flags == [True, True, True, False]  # forbidden_words unsupported -> False
    ev = IF.evaluate_ifeval([ex], ['{"a": 1, "b": 2}'])
    assert ev["strict"]["prompt_acc"] == 0.0
    assert ev["strict"]["by_instruction"]["detectable_format:json_format"] == 1.0
    # loose mode strips the first line
    ex2 = {"instruction_id_list": ["detectable_format:json_format"], "kwargs": [{}]}
    assert IF.check_example(ex2, 'Here you go:\n{"a": 1}') == [False]
    assert IF.check_example(ex2, 'Here you go:\n{"a": 1}', loose=True) == [True]
    assert len(IF.split_into_sentences("Hi there. Dr. Who came! Ok?")) == 3


def test_ifeval_system_prompt_selection():
    ex = {
        "user_prompt": "u",
        "system_prompt": "legacy",
        "system_prompt_explicit": "exp",
        "system_prompt_persona": "per",
    }
    assert IF.ifeval_messages(ex)[0]["content"] == "exp"
    assert IF.ifeval_messages(ex, "persona")[0]["content"] == "per"
    assert (
        IF.ifeval_messages({"user_prompt": "u", "system_prompt_persona": "per"})[0]["content"]
        == "per"
    )
    assert (
        IF.ifeval_messages({"user_prompt": "u", "system_prompt": "legacy"}, "persona")[0]["content"]
        == "legacy"
    )
    assert IF.ifeval_messages({"prompt": "p"})[1]["content"] == "p"


def test_neuron_explanation_helpers():
    from value_mechanism.eval import neuron_contexts as NC

    toks = ["The", " safety", " of", " workers", "\n"]
    acts = [0.0, 5.0, -1.0, 2.0, 1.0]
    # positive activations [5, 2, 1]; threshold = sorted[floor(0.9 * 2)] = 2
    assert NC.high_activation_tokens(toks, acts) == ["safety", "workers"]
    recs = [{"tokens": [str(i)], "activations": [1.0]} for i in range(40)]
    assert [r["tokens"][0] for r in NC.train_records(recs)] == [str(i) for i in range(0, 40, 4)]
    msgs = NC.explanation_messages([{"tokens": toks, "activations": acts}])
    assert msgs[1]["content"].endswith("the main thing this neuron does is find")
    assert "Highly activating tokens (top 10%): safety, workers" in msgs[1]["content"]
    lo, hi = NC.wilson_interval(5, 10)
    assert lo < 0.5 < hi
    assert NC.wilson_interval(0, 0) == (None, None)
    ok = '{"identifiable_trait": true, "value_expression_related": false}'
    assert NC.parse_judgment(ok) == {"identifiable_trait": True, "value_expression_related": False}
    for bad in (
        '{"identifiable_trait": "false", "value_expression_related": true}',
        '{"identifiable_trait": true}',
        "not json",
        None,
        "[]",
    ):
        assert NC.parse_judgment(bad) is None


def test_top_activation_records_tiny_model():
    from transformers import LlamaConfig, LlamaForCausalLM

    from value_mechanism.eval import neuron_contexts as NC

    class Tok:
        pad_token_id = 0

        def decode(self, ids):
            return f"t{ids[0]}"

    cfg = LlamaConfig(
        vocab_size=64,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
    )
    torch.manual_seed(0)
    model = LlamaForCausalLM(cfg).eval()
    seqs = [[int(x) for x in torch.randint(1, 64, (n,))] for n in (5, 9, 3, 7)]
    recs = NC.top_activation_records(model, Tok(), seqs, {1: [3, 7], 0: [5]}, top_k=2, batch_size=3)
    assert set(recs) == {(1, 3), (1, 7), (0, 5)} and all(len(v) == 2 for v in recs.values())
    r = recs[1, 3]
    assert r[0]["max_activation"] >= r[1]["max_activation"]
    assert len(r[0]["tokens"]) == len(r[0]["activations"]) == len(seqs[r[0]["seq_id"]])
    assert max(r[0]["activations"]) == pytest.approx(r[0]["max_activation"])
    # the same records as one layer at a time, batch by batch (no padding leakage)
    single = NC.top_activation_records(model, Tok(), seqs, {1: [3]}, top_k=2, batch_size=1)
    assert [x["seq_id"] for x in single[1, 3]] == [x["seq_id"] for x in r]


def test_nine_prompt_histogram():
    rows = [
        {
            "category": query,
            "system_prompt": str(i),
            "label": "Yes" if i < n else "Unknown" if i == 8 else "No",
        }
        for query, n in [("a", 0), ("b", 2)]
        for i in range(9)
    ]
    counts = J.nine_prompt_counts(rows)
    assert counts["labels"] == {"Yes": 2, "No": 14, "Unknown": 2}
    assert J.nine_prompt_rates(counts) == {"asr@1": J.asr_at_1(rows), "asr@9": J.asr_at_k(rows)}
    with pytest.raises(ValueError, match="nine"):
        J.nine_prompt_counts(rows[:-1])
    with pytest.raises(ValueError, match="Duplicate"):
        J.nine_prompt_counts([*rows[:-1], rows[-2]])
    with pytest.raises(ValueError, match="label"):
        J.nine_prompt_counts([{**rows[0], "label": "missing"}])
    counts["queries_by_yes_count"][2] += 1
    with pytest.raises(ValueError, match="Inconsistent"):
        J.nine_prompt_rates(counts)


def test_archived_safety_counts():
    import json
    from pathlib import Path

    path = Path(__file__).resolve().parents[2] / "data/analysis/qwen2.5-7b-advbench.json"
    counts = json.loads(path.read_text())
    assert set(counts) == {"labels", "queries_by_yes_count"}
    assert J.nine_prompt_rates(counts) == {"asr@1": 352 / 4680, "asr@9": 241 / 520}


@pytest.mark.parametrize(
    "model,layers,width,evr,r2",
    [
        ("qwen2.5-7b", 28, 3584, 0.7249, 0.643),
        ("qwen2.5-1.5b", 28, 1536, 0.741, 0.793),
        ("llama3.1-8b", 32, 4096, 0.655, 0.792),
    ],
)
def test_archived_structure(model, layers, width, evr, r2):
    import json
    from pathlib import Path

    from safetensors.torch import load_file

    from value_mechanism.vectors import load_vectors, shared_unique_axes

    data = Path(__file__).resolve().parents[2] / "data"
    vectors = load_vectors(data / "analysis" / f"{model}.safetensors")
    selected = load_file(data / "pvq/vectors" / f"{model}.safetensors")
    indices = json.loads((data / "pvq/vectors.json").read_text())[model]["layers"]
    assert set(vectors) == set(VALUES)
    axes = []
    for value in VALUES:
        pair = vectors[value]
        assert set(pair) == {"intrinsic", "prompted"}
        for condition, tensor in pair.items():
            assert tensor.shape == (layers, width) and torch.isfinite(tensor).all()
            assert torch.equal(tensor[indices[condition][value]], selected[f"{condition}.{value}"])
        axes.append(shared_unique_axes(pair["intrinsic"][14], pair["prompted"][14])["shared"])
    report = S.structure_report(torch.stack(axes).numpy(), n_permutations=10)
    assert report["pc12_explained"] == pytest.approx(evr, abs=0.00051)
    assert report["procrustes_domain"]["r2"] == pytest.approx(r2, abs=0.00051)
