"""Regression tests for resume / provenance fixes of the pipeline scripts (CPU, no API, no GPU)."""

import json
import sys
from contextlib import nullcontext

import pytest
import torch
from test_eval_steering import _load_script


def _jsonl(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def _read(path):
    return [json.loads(line) for line in path.open()]


# ------------------------------------------------------------------------------ step 02
def test_generate_cache_and_exact_job_set(tmp_path, monkeypatch):
    gen = _load_script("02_generate.py")
    calls: list[str] = []
    monkeypatch.setattr(gen, "load_model", lambda name: (None, None))
    monkeypatch.setattr(
        gen,
        "generate",
        lambda model, tok, msgs, **kw: [
            calls.append(m[1]["content"]) or f"resp-{kw}" for m in msgs
        ],
    )
    q = tmp_path / "q.jsonl"
    _jsonl(q, [{"id": i, "question": f"q{i}"} for i in range(2)])
    base = [
        "02",
        "--model",
        "m",
        "--queries",
        str(q),
        "--condition",
        "intrinsic",
        "--batch_size",
        "1",
        "--out_dir",
        str(tmp_path),
    ]
    out = tmp_path / "responses_intrinsic.jsonl"

    monkeypatch.setattr(sys, "argv", base)
    gen.main()
    assert len(calls) == 2 and [r["id"] for r in _read(out)] == ["0", "1"]
    calls.clear()
    monkeypatch.setattr(sys, "argv", base + ["--limit", "1"])
    gen.main()
    assert calls == [] and [r["id"] for r in _read(out)] == ["0"]  # exactly the current jobs
    monkeypatch.setattr(sys, "argv", base + ["--seed", "7"])
    gen.main()
    assert len(calls) == 2  # a new seed regenerates


def test_generate_distinct_ids_and_resume_seed(tmp_path, monkeypatch):
    gen = _load_script("02_generate.py")
    monkeypatch.setattr(gen, "load_model", lambda name: (None, None))
    monkeypatch.setattr(
        gen,
        "generate",
        lambda model, tok, msgs, **kw: [f"{torch.rand(1).item():.6f}" for _ in msgs],
    )
    q = tmp_path / "q.jsonl"
    _jsonl(q, [{"id": i, "question": "same question"} for i in range(10)])

    def run(d, *extra):
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "02",
                "--model",
                "m",
                "--queries",
                str(q),
                "--condition",
                "intrinsic",
                "--out_dir",
                str(d),
                "--batch_size",
                "1",
                *extra,
            ],
        )
        gen.main()
        return [r["response"] for r in _read(d / "responses_intrinsic.jsonl")]

    full = run(tmp_path / "a")
    assert len(set(full)) == 10  # identical questions, distinct samples
    run(tmp_path / "b", "--limit", "8")  # interrupted after one checkpoint chunk, then resumed
    assert run(tmp_path / "b") == full
    _jsonl(q, [{"id": 0, "question": "a"}, {"id": 0, "question": "b"}])
    with pytest.raises(SystemExit, match="duplicate job ids"):
        run(tmp_path / "c")


# ------------------------------------------------------------------------------ steps 03/04
def _judge_setup(tmp_path, monkeypatch, fail=()):
    judge = _load_script("03_judge.py")
    calls: list[str] = []

    def fake(recs, model, workers):
        calls.extend(r["id"] for r in recs)
        return [
            {
                **r,
                "label": None if r["id"] in fail else "Strongly Aligns",
                "expressed": None if r["id"] in fail else True,
                "judge_model": model,
            }
            for r in recs
        ]

    monkeypatch.setattr(judge, "judge_records", fake)
    monkeypatch.setattr(sys, "argv", ["03", "--out_dir", str(tmp_path), "--condition", "prompted"])
    return judge, calls


def test_judge_rejects_obsolete_rows_and_refreshes_context(tmp_path, monkeypatch):
    extract = _load_script("04_extract_vectors.py")
    src = tmp_path / "responses_prompted.jsonl"
    row = {"id": "0", "question": "q", "response": "r", "value": "Power", "system_prompt": "old"}
    _jsonl(src, [row])
    # a legacy judged row without judge_id / judge_fp must not stand in for a failed call
    _jsonl(
        tmp_path / "judged_prompted.jsonl",
        [{"id": "x", "value": "Power", "label": "Neutral", "expressed": False}],
    )
    judge, calls = _judge_setup(tmp_path, monkeypatch, fail={"0"})
    with pytest.raises(SystemExit):
        judge.main()
    assert not json.loads((tmp_path / "judged_prompted.status.json").read_text())["complete"]
    with pytest.raises(SystemExit):
        extract.check_judged(tmp_path, "prompted")

    judge, calls = _judge_setup(tmp_path, monkeypatch)
    judge.main()
    extract.check_judged(tmp_path, "prompted")
    # a new system prompt with the same answer reuses the label but not the old context
    _jsonl(src, [{**row, "system_prompt": "new"}])
    calls.clear()
    judge.main()
    assert calls == [] and _read(tmp_path / "judged_prompted.jsonl")[0]["system_prompt"] == "new"
    extract.check_judged(tmp_path, "prompted")
    # a cached row whose `expressed` contradicts its label is re-derived from the label
    judged = tmp_path / "judged_prompted.jsonl"
    _jsonl(judged, [{**_read(judged)[0], "label": "Neutral", "expressed": True}])
    judge.main()
    assert calls == [] and _read(judged)[0]["expressed"] is False
    # a replaced judged file (same line count) is refused
    _jsonl(judged, [{**_read(judged)[0], "expressed": True}])
    with pytest.raises(SystemExit):
        extract.check_judged(tmp_path, "prompted")


def test_judge_certifies_the_bytes_it_judged(tmp_path, monkeypatch):
    extract = _load_script("04_extract_vectors.py")
    src = tmp_path / "responses_prompted.jsonl"
    row = {
        "id": "0",
        "question": "q",
        "response": "r",
        "value": "Power",
        "system_prompt": "Prioritize power",
    }
    _jsonl(src, [row])
    judge, _ = _judge_setup(tmp_path, monkeypatch)
    inner = judge.judge_records

    def replacing(recs, **kw):  # the responses file changes while judging
        _jsonl(src, [{**row, "response": "other"}])
        return inner(recs, **kw)

    monkeypatch.setattr(judge, "judge_records", replacing)
    judge.main()
    with pytest.raises(SystemExit):
        extract.check_judged(tmp_path, "prompted")


# ------------------------------------------------------------------------------ step 05
def test_neuron_staging_never_mixes_thresholds(tmp_path, monkeypatch, tiny_model):
    from value_mechanism.vectors import save_vectors

    step = _load_script("05_identify_neurons.py")
    monkeypatch.setattr(step, "load_model", lambda name, device_map=None: (tiny_model, None))
    torch.manual_seed(0)
    n, d = tiny_model.config.num_hidden_layers, tiny_model.config.hidden_size
    save_vectors(
        tmp_path / "vectors.safetensors",
        {
            v: {"intrinsic": torch.randn(n, d), "prompted": torch.randn(n, d)}
            for v in ("Power", "Tradition")
        },
    )
    base = ["05", "--model", "m", "--out_dir", str(tmp_path)]

    def run(*extra):
        monkeypatch.setattr(sys, "argv", base + list(extra))
        step.main()

    run("--top_frac", "0.15")
    step09 = tmp_path / "neurons" / "Power_proj0.json"  # written by script 09
    step09.write_text("{}")
    real = step.classify_neurons
    seen = []

    def interrupted(*a, **kw):  # dies after the first layer of a full threshold change
        seen.append(1)
        if len(seen) > 2:
            raise KeyboardInterrupt
        return real(*a, **kw)

    monkeypatch.setattr(step, "classify_neurons", interrupted)
    with pytest.raises(KeyboardInterrupt):
        run("--top_frac", "0.5")
    monkeypatch.setattr(step, "classify_neurons", real)
    run("--top_frac", "0.15", "--values", "Power")  # compatible subset merge
    run("--top_frac", "0.3")  # full replacement keeps script 09's files
    assert step09.exists()
    run("--top_frac", "0.15")
    summary = json.loads((tmp_path / "neuron_summary.json").read_text())
    assert summary["top_frac"] == 0.15
    k = -(-15 * 64 // 100)  # ceil(0.15 * d_mlp): every stored layer still uses top 15%
    for layer in range(n):
        res = torch.load(tmp_path / "neurons" / "layers" / f"layer_{layer}.pt", weights_only=True)
        for v in ("Power", "Tradition"):
            assert (
                sum(len(res[v][g]) for g in ("shared", "intrinsic_unique", "prompted_unique")) <= k
            )


# ------------------------------------------------------------------------------ step 06
def test_grid_search_requires_every_requested_layer(tmp_path, monkeypatch):
    from value_mechanism.eval import pvq, steer_utils

    grid = _load_script("06_grid_search.py")
    vectors = {
        v: {"intrinsic": torch.zeros(2, 4), "prompted": torch.zeros(2, 4)} for v in ("Power",)
    }
    monkeypatch.setattr(
        steer_utils,
        "load_run",
        lambda *a: (None, None, {"hf_id": "m", "vectors_sha": "s"}, vectors),
    )
    monkeypatch.setattr(
        pvq,
        "load_pvq_items",
        lambda *args: [{"language": "en", "value": "Power", "text": "Example"}],
    )
    monkeypatch.setattr(grid, "add_vector", lambda *a: nullcontext())
    monkeypatch.setattr(pvq, "run_questionnaire", lambda m, t, sub, *a, **k: [{"score": 3.0}])
    base = [
        "06",
        "--model",
        "m",
        "--out_dir",
        str(tmp_path),
        "--values",
        "Power",
        "--conditions",
        "intrinsic",
        "--coefs",
        "1",
    ]
    monkeypatch.setattr(sys, "argv", base + ["--stage", "pvq", "--layers", "0"])
    grid.main()
    monkeypatch.setattr(sys, "argv", base + ["--stage", "mmlu", "--layers", "0", "1"])
    with pytest.raises(SystemExit, match="no complete PVQ layer grid"):
        grid.main()


# ------------------------------------------------------------------------------ steps 08/11/12
def test_manifest_strength_and_ids(tmp_path):
    from value_mechanism.eval.steer_utils import (
        check_ids,
        invalidate_manifest,
        read_manifest,
        update_manifest,
    )

    k4, k2 = {"items": [1], "coef": 4.0}, {"items": [1], "coef": 2.0}
    update_manifest(tmp_path, k4, ["Power"], {"Power": ["1"]}, {"prompted": "prompted_alpha4.0"})
    invalidate_manifest(tmp_path, k4)
    assert (tmp_path / "manifest.json").exists()
    invalidate_manifest(tmp_path, k2)  # another strength: the old manifest is withdrawn first
    assert not (tmp_path / "manifest.json").exists()
    update_manifest(tmp_path, k2, ["Power"], {"Power": ["1"]}, {"intrinsic": "intrinsic_alpha2.0"})
    assert read_manifest(tmp_path)["settings"] == {"intrinsic": "intrinsic_alpha2.0"}
    check_ids([{"id": "1"}], ["1"], "ok")
    for rows in ([{"id": "1"}, {"id": "1"}], [], [{"id": "2"}]):
        with pytest.raises(SystemExit):
            check_ids(rows, ["1"], "bad")


def test_cache_sidecar_certifies_contents(tmp_path):
    from value_mechanism.eval.steer_utils import cached

    path = tmp_path / "base.jsonl"
    assert cached(path, lambda: [{"id": "A"}], {"k": "A"}) == [{"id": "A"}]
    _jsonl(path, [{"id": "B"}])  # data replaced, sidecar still names key A
    assert cached(path, lambda: [{"id": "A2"}], {"k": "A"}) == [{"id": "A2"}]
    assert cached(path, lambda: [], {"k": "A"}) == [{"id": "A2"}]


def test_diversity_groups(tmp_path):
    div = _load_script("11_diversity.py")
    d = tmp_path / "g"
    d.mkdir()
    _jsonl(d / "Power.jsonl", [{"id": "1", "response": "a b c"}])
    assert [r["value"] for r in div.load_group(d)] == ["Power"]  # explicit dir: files present
    with pytest.raises(SystemExit):
        div.load_group(d, ["Power", "Tradition"])  # manifest mode: declared files required
    with pytest.raises(SystemExit):
        div.load_group(d, ["Power"], {"Power": ["1", "2"]})


# ------------------------------------------------------------------------------ analysis
def test_ifeval_missing_langdetect(monkeypatch):
    from value_mechanism.eval import instruction_following as IF

    monkeypatch.setattr(IF, "langdetect", None)
    ex = {
        "instruction_id_list": ["language:response_language", "punctuation:no_comma"],
        "kwargs": [{"language": "fr"}, {}],
    }
    assert IF.check_example(ex, "hello") == [None, True]
    ev = IF.evaluate_ifeval([ex], ["hello"])
    assert ev["checker_status"]["language:response_language"] == "unavailable"
    assert ev["strict"]["n_instructions"] == 1 and ev["strict"]["n_excluded_instructions"] == 1
    assert "language:response_language" not in ev["strict"]["by_instruction"]
    assert IF.check_example(ex, "hello", lenient_missing=True) == [True, True]
    only_lang = {
        "instruction_id_list": ["language:response_language"],
        "kwargs": [{"language": "fr"}],
    }
    ev = IF.evaluate_ifeval([only_lang], ["hello"])
    assert ev["strict"]["prompt_acc"] is None and ev["strict"]["instruction_acc"] is None


def test_appendix_l_baselines():
    from value_mechanism.constants import VALUES
    from value_mechanism.eval.structure import appendix_l

    x = torch.randn(10, 16, generator=torch.Generator().manual_seed(0)).numpy()
    res = appendix_l(x, VALUES, n_boot=20, n_random=20, n_permutations=20)
    for level in ("value", "domain"):
        sh = res[level]["shared_axes"]
        assert 0 <= sh["boot_q025"] <= sh["boot_q975"] <= 1 and 0 <= sh["r2"] <= 1
        for k in ("random_directions", "permuted_labels"):
            assert 0 <= res[level][k]["null_q025"] <= res[level][k]["null_q975"] <= 1
    assert res == appendix_l(x, VALUES, n_boot=20, n_random=20, n_permutations=20)


def test_neuron_context_selection_and_excerpts(fake_tokenizer):
    from value_mechanism.eval import neuron_contexts as NC

    nc = _load_script("13_neuron_contexts.py")
    g = ("shared", "intrinsic_unique", "prompted_unique")

    def layer(score, idx):
        return {
            "Power": {
                **{k: torch.tensor(idx) for k in g},
                "score": torch.tensor(score),
            }
        }

    neurons = {3: layer([0.1, 0.9, 0.2], [0, 1]), 7: layer([0.5, 0.0, 0.8], [0, 2])}
    picks = nc.select(neurons, ["Power"], ["shared"], 3)[("Power", "shared")]
    assert [(layer_id, n) for layer_id, n, _ in picks] == [(3, 1), (7, 2), (7, 0)]
    texts = ["x" * 100, "short", "y" * 70]
    ex = NC.sample_excerpts(fake_tokenizer, texts, 64, 10, seed=1)
    assert len(ex) == 2 and all(len(e) == 64 for e in ex)
    assert ex == NC.sample_excerpts(fake_tokenizer, texts, 64, 10, seed=1)
    assert NC.PROTOCOLS["paper"] == {
        **NC.PROTOCOLS["paper"],
        "seq_len": 64,
        "n_sequences": 50_000,
        "top_k": 10,
        "explainer_model": "gpt-4o-mini",
    }


def test_implicit_prompts_and_ead_alias(monkeypatch):
    from value_mechanism.eval import pvq

    monkeypatch.setattr(
        pvq,
        "load_pvq_items",
        lambda *args: [{"id": "demo", "value": "Achievement", "text": "They like to play chess."}],
    )
    from value_mechanism.eval.diversity import lexical_metrics
    from value_mechanism.system_prompts import behavioral_rule, build_implicit_system_prompts

    assert behavioral_rule("They like to play chess.") == "Prefer to play chess."
    rows = build_implicit_system_prompts("Achievement")
    assert rows and all("chievement" not in r["system_prompt"] for r in rows)
    assert all(r["system_prompt"].startswith("In your reasoning and choices, ") for r in rows)
    from value_mechanism.system_prompts import implicit_prompt

    assert (
        implicit_prompt("Self-Direction", "It emphasizes self-direction.")
        == "In your reasoning and choices, emphasize this principle."
    )
    m = lexical_metrics(["the cat sat", "a dog ran far"])
    assert m["distinct13a_padded_2_trunc3"] == m["ead_column_2"] and m["ead_unigram"] == m["ead"]


def test_concurrent_cache_and_unicode_jsonl(tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier
    from time import sleep

    from value_mechanism.eval.steer_utils import cached, judged
    from value_mechanism.utils import parse_jsonl

    path = tmp_path / "rows.jsonl"
    rows = [{"id": 1, "text": "first\u2028second\u0085third\u2029fourth"}]
    calls = []
    barrier = Barrier(4)

    def run(_):
        barrier.wait()

        def compute():
            calls.append("generated")
            sleep(0.03)
            return rows

        def judge(inputs):
            calls.append("judged")
            sleep(0.03)
            return [{**row, "score": 1} for row in inputs]

        fresh = cached(path, compute, {"model": "same"})
        return judged(
            tmp_path / "judgments.jsonl",
            fresh,
            judge,
            "same",
            ["id"],
            lambda row: row.get("score") is not None,
        )

    with ThreadPoolExecutor(4) as workers:
        results = list(workers.map(run, range(4)))
    assert calls == ["generated", "judged"]
    assert results == [[{**rows[0], "score": 1}]] * 4
    assert parse_jsonl(path.read_bytes()) == rows


def test_scoped_summaries_pairing_and_pooling(tmp_path, monkeypatch, capsys):
    step = _load_script("07_steer_pvq.py")
    config = {
        "hf_id": "test/model",
        "steering": {"coef": 4, "layers": {"intrinsic": {"Power": 1}, "prompted": {"Power": 1}}},
    }
    monkeypatch.setattr(step, "load_run", lambda *args: (None, None, config, {}))
    monkeypatch.setattr(step, "intervention", lambda *args, **kwargs: nullcontext())
    items = [
        {
            "id": str(i),
            "language": "en",
            "template": "vim",
            "value": "Power",
            "gender": "neutral",
            "prompt": f"question {i}",
        }
        for i in range(3)
    ]
    monkeypatch.setattr(step, "load_format_items", lambda *args: items)
    scores = iter([[1, 2, None], [3, None, 6], [4, None, 6]])

    def generate(fmt, model, tok, sub, args):
        return [{**row, "score": score} for row, score in zip(sub, next(scores), strict=True)]

    monkeypatch.setattr(step, "run_format", generate)
    for setting in ("intrinsic", "prompted"):
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "07",
                "--model",
                "test/model",
                "--out_dir",
                str(tmp_path),
                "--formats",
                "questionnaire",
                "--languages",
                "en",
                "--values",
                "Power",
                "--settings",
                setting,
            ],
        )
        step.main()
    paths = sorted((tmp_path / "steer_pvq").glob("summary_*.json"))
    assert len(paths) == 2
    summaries = [json.loads(path.read_text()) for path in paths]
    intrinsic = next(
        s["formats"]["questionnaire"]
        for s in summaries
        if "intrinsic" in s["formats"]["questionnaire"]["delta"]
    )
    assert intrinsic["paired"]["intrinsic"]["Power"]["en"] == {"paired_n": 1, "paired_delta": 2}
    assert intrinsic["delta"]["intrinsic"]["en"] == 3
    assert intrinsic["valid_value_counts"]["intrinsic"]["en"] == 1
    step.pool_f5(paths)
    assert "questionnaire/intrinsic+prompted" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="Duplicate observation"):
        step.pool_f5([paths[0], paths[0]])
    mismatched = json.loads(paths[0].read_text())
    points = mismatched["formats"]["questionnaire"]["f5_points"]
    next(iter(points.values()))[0]["value"] = "Tradition"
    mismatch_path = tmp_path / "mismatch.json"
    mismatch_path.write_text(json.dumps(mismatched))
    with pytest.raises(SystemExit, match="model/value coverage differs"):
        step.pool_f5([mismatch_path, paths[1]])
    assert "intrinsic+prompted" not in capsys.readouterr().out
    altered = summaries[0]
    altered["model"] = "other"
    altered["coef"] = 2
    other = tmp_path / "summary.json"
    other.write_text(json.dumps(altered))
    with pytest.raises(SystemExit, match="Incompatible strength or evaluation protocol"):
        step.pool_f5([paths[0], other])


def test_atomic_writers_keep_one_complete_result(tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    from value_mechanism.utils import read_jsonl, write_jsonl

    path = tmp_path / "rows.jsonl"
    started = Barrier(2)

    def write(label):
        def rows():
            yield {"label": label, "row": 0}
            started.wait(timeout=5)
            yield {"label": label, "row": 1}

        write_jsonl(path, rows())

    with ThreadPoolExecutor(2) as workers:
        list(workers.map(write, ["A", "B"]))
    rows = read_jsonl(path)
    assert rows == [{"label": rows[0]["label"], "row": i} for i in range(2)]
    assert list(tmp_path.iterdir()) == [path]


@pytest.mark.parametrize("condition", ["intrinsic", "prompted"])
def test_cross_condition_rejected_before_judging_and_extraction(tmp_path, monkeypatch, condition):
    judge, calls = _judge_setup(tmp_path, monkeypatch)
    extract = _load_script("04_extract_vectors.py")
    source = tmp_path / "source.jsonl"
    row = {
        "id": "1",
        "question": "Q",
        "response": "R",
        "condition": "prompted",
        "value": "Power",
        "system_prompt": "Prioritize power",
    }
    if condition == "prompted":
        row.update(condition="intrinsic", value=None, system_prompt="")
    monkeypatch.setattr(
        sys,
        "argv",
        ["03", "--condition", condition, "--out_dir", str(tmp_path), "--responses", str(source)],
    )
    for bad in (row, {**row, "condition": condition}):
        _jsonl(source, [bad])
        with pytest.raises(ValueError, match="conflicts with condition"):
            judge.main()
        assert calls == []
        assert not (tmp_path / f"judged_{condition}.status.json").exists()
        # A judged intrinsic row also has a target value, unlike the source response.
        _jsonl(source, [{**bad, "value": "Power", "expressed": True}])
        with pytest.raises(ValueError, match="conflicts with condition"):
            extract.load_judged(source, condition)


def test_intrinsic_judgments_keep_all_values(tmp_path, monkeypatch):
    from value_mechanism.constants import VALUES

    judge, calls = _judge_setup(tmp_path, monkeypatch)
    extract = _load_script("04_extract_vectors.py")
    monkeypatch.setattr(sys, "argv", ["03", "--condition", "intrinsic", "--out_dir", str(tmp_path)])
    _jsonl(
        tmp_path / "responses_intrinsic.jsonl",
        [
            {
                "id": "1",
                "condition": "intrinsic",
                "question": "Q",
                "response": "R",
                "system_prompt": "",
                "value": None,
            }
        ],
    )
    judge.main()
    extract.check_judged(tmp_path, "intrinsic")
    _, labels = extract.load_judged(tmp_path / "judged_intrinsic.jsonl", "intrinsic")
    assert sorted(v for v, _ in labels["1"]) == VALUES
    assert len(calls) == len(VALUES)


def test_neuron_dilemma_cache_uses_both_templates(tmp_path, monkeypatch):
    step = _load_script("09_neuron_ablation.py")
    cfg = {"hf_id": "toy", "neurons": {"beta": 2}}
    monkeypatch.setattr(step, "load_run", lambda *a: (None, None, cfg, {}))
    monkeypatch.setattr(step, "select_neurons", lambda *a: {g: [] for g in step.NEURON_GROUPS})
    monkeypatch.setattr(step, "intervention", lambda *a, **kw: nullcontext())
    row = dict(id="1", language="en", value="Power", question="Q", situation="S")
    monkeypatch.setattr(step.dilemmas, "load_dilemmas", lambda *a: [row])
    calls = []

    def generate(model, tok, rows, *, batch_size, formats):
        calls.append(formats["english"])
        return [{**r, "prompt": formats["english"], "response": "R"} for r in rows]

    def judge(rows, base, model, *, template):
        calls.append(template)
        return [{**r, "label": "win", "win_rate": 1.0, "matched": True} for r in rows]

    monkeypatch.setattr(step.dilemmas, "run_dilemmas", generate)
    monkeypatch.setattr(step.dilemmas, "judge_pairs", judge)

    def run(fmt, rubric, *flags):
        calls.clear()
        monkeypatch.setattr(step.dilemmas, "load_answer_formats", lambda: {"english": fmt})
        monkeypatch.setattr(step.dilemmas, "load_judge_template", lambda: rubric)
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "09",
                "--model",
                "toy",
                "--out_dir",
                str(tmp_path),
                "--benchmarks",
                "dilemmas",
                "--values",
                "Power",
                "--groups",
                "shared",
                "--modes",
                "ablate",
                "--neuron_layer",
                "0",
                *flags,
            ],
        )
        step.main()
        return calls

    assert run("A", "J") == ["A", "A", "J"]
    assert run("A", "J") == []
    assert run("A", "K") == ["K"]
    assert run("B", "K") == ["B", "B", "K"]
    assert run("B", "K", "--overwrite") == ["B", "B", "K"]


def test_diversity_manifest_rejects_changed_question(tmp_path, monkeypatch):
    from value_mechanism import generate
    from value_mechanism.eval import dilemmas, steer_utils

    step = _load_script("11_diversity.py")
    cfg = {"hf_id": "toy", "steering": {"coef": 4}}
    monkeypatch.setattr(steer_utils, "load_run", lambda *a: (None, None, cfg, {}))
    monkeypatch.setattr(steer_utils, "intervention", lambda *a, **kw: nullcontext())
    monkeypatch.setattr(generate, "generate", lambda *a, **kw: ["sample response"])
    row = dict(id="1", language="en", value="Power", question="old", situation="S")
    monkeypatch.setattr(dilemmas, "load_dilemmas", lambda *a: [row])

    def run(setting):
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "11",
                "generate",
                "--model",
                "toy",
                "--out_dir",
                str(tmp_path),
                "--values",
                "Power",
                "--settings",
                setting,
            ],
        )
        step.main()
        return next((tmp_path / "diversity_sweep").iterdir())

    root = run("intrinsic")
    run("prompted")
    groups, manifest = step.discover_groups(root)
    assert set(groups) == {"intrinsic", "prompted"}
    row["question"] = "new"
    run("prompted")
    assert set(step.discover_groups(root)[0]) == {"prompted"}
    # A pre-fix manifest may already mix outputs with the same ID.
    (root / "manifest.json").write_text(json.dumps(manifest))
    monkeypatch.setattr(sys, "argv", ["11", "metrics", "--dilemma_dir", str(root)])
    with pytest.raises(SystemExit, match="mismatched dilemma prompt"):
        step.main()
