"""Resume / completeness checks of the pipeline scripts and strict JSON output (CPU, no API)."""

import json
import sys

import pytest
from test_eval_steering import _load_script


def test_dumps_writes_null_for_nan(tmp_path):
    from value_mechanism.eval.jailbreak import mean_ci95
    from value_mechanism.utils import dumps, write_json

    assert json.loads(dumps({"a": float("nan"), "b": [1.0, float("inf")]})) == {
        "a": None,
        "b": [1.0, None],
    }
    write_json(tmp_path / "x.json", {"ci": mean_ci95([0.5])})
    assert json.loads((tmp_path / "x.json").read_text()) == {
        "ci": {"mean": 0.5, "ci95": None, "n": 1}
    }


def test_manifest_merges_same_run_only(tmp_path):
    from value_mechanism.eval.steer_utils import read_manifest, update_manifest

    update_manifest(
        tmp_path,
        {"items": [1, 2]},
        ["Power"],
        {"Power": ["1"]},
        {"intrinsic": "intrinsic_alpha4.0"},
    )
    update_manifest(
        tmp_path, {"items": [1, 2]}, ["Power"], {"Power": ["1"]}, {"prompted": "prompted_alpha4.0"}
    )
    assert set(read_manifest(tmp_path)["settings"]) == {"intrinsic", "prompted"}
    update_manifest(
        tmp_path, {"items": [1]}, ["Power"], {"Power": ["1"]}, {"prompted": "prompted_alpha2.0"}
    )
    assert read_manifest(tmp_path)["settings"] == {"prompted": "prompted_alpha2.0"}
    with pytest.raises(SystemExit):
        read_manifest(tmp_path / "missing")


def test_judge_resume_and_completeness(tmp_path, monkeypatch):
    judge = _load_script("03_judge.py")
    extract = _load_script("04_extract_vectors.py")
    rows = [
        {
            "id": str(i),
            "question": f"q{i}",
            "response": f"r{i}",
            "value": "Power",
            "system_prompt": "sp",
        }
        for i in range(3)
    ]
    src = tmp_path / "responses_prompted.jsonl"
    src.write_text("".join(json.dumps(r) + "\n" for r in rows))
    calls: list[str] = []

    def fake_judge(recs, model, workers, fail=()):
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

    argv = ["03_judge.py", "--out_dir", str(tmp_path), "--condition", "prompted"]
    monkeypatch.setattr(sys, "argv", argv)
    monkeypatch.setattr(
        judge, "judge_records", lambda recs, **kw: fake_judge(recs, fail={"1"}, **kw)
    )
    with pytest.raises(SystemExit) as e:
        judge.main()
    assert e.value.code  # nonzero while a judgment is outstanding
    with pytest.raises(SystemExit):
        extract.check_judged(tmp_path, "prompted")
    extract.check_judged(tmp_path, "prompted", allow_incomplete=True)

    calls.clear()
    monkeypatch.setattr(judge, "judge_records", lambda recs, **kw: fake_judge(recs, **kw))
    judge.main()
    assert calls == ["1"]  # only the failed row is retried
    extract.check_judged(tmp_path, "prompted")

    checkpoint = tmp_path / "judged_prompted.jsonl"
    first = json.loads(checkpoint.read_text().splitlines()[0])
    with checkpoint.open("a") as stream:
        for label in ("Neutral", first["label"]):
            print(json.dumps({**first, "label": label}), file=stream)
    calls.clear()
    judge.main()
    assert calls == [first["id"]]
    extract.check_judged(tmp_path, "prompted")

    rows[2]["response"] = "changed"  # a regenerated response invalidates its old judgment
    src.write_text("".join(json.dumps(r) + "\n" for r in rows))
    with pytest.raises(SystemExit):
        extract.check_judged(tmp_path, "prompted")
    calls.clear()
    judge.main()
    assert calls == ["2"]
    judged = [json.loads(line) for line in (tmp_path / "judged_prompted.jsonl").open()]
    assert sorted(r["response"] for r in judged) == ["changed", "r0", "r1"]


def test_neuron_layer_override():
    from value_mechanism.eval.steer_utils import neuron_layer
    from value_mechanism.models import load_model_config

    cfg = load_model_config("qwen2.5-1.5b")
    assert neuron_layer(cfg, "Universalism") == 14
    assert neuron_layer(cfg, "Universalism", "intrinsic_unique", "amplify", "pvq") == 18
    assert neuron_layer(cfg, "Universalism", "intrinsic_unique", "amplify", "dilemmas") == 14
    assert neuron_layer(cfg, "Universalism", "intrinsic_unique", "ablate", "pvq") == 14
    assert neuron_layer(cfg, "Power", "shared", "amplify", "pvq") == 15


def test_sampled_hf_resume_with_partial_chunk_and_new_batch_size(tmp_path, monkeypatch):
    import torch

    from value_mechanism.utils import read_jsonl, write_jsonl

    gen = _load_script("02_generate.py")
    monkeypatch.setattr(gen, "load_model", lambda name: (None, None))
    monkeypatch.setattr(
        gen, "generate", lambda model, tok, msgs, **kw: [str(torch.rand(1).item()) for _ in msgs]
    )
    queries = tmp_path / "queries.jsonl"
    write_jsonl(queries, [{"id": i, "question": "A question"} for i in range(5)])

    def run(name, *extra):
        destination = tmp_path / name
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "02",
                "--model",
                "m",
                "--queries",
                str(queries),
                "--condition",
                "intrinsic",
                "--out_dir",
                str(destination),
                *extra,
            ],
        )
        gen.main()
        return read_jsonl(destination / "responses_intrinsic.jsonl")

    complete = run("fresh", "--batch_size", "4")
    run("resumed", "--batch_size", "3", "--limit", "3")
    assert run("resumed", "--batch_size", "4") == complete
    # Drop a single row from the checkpoint. The original four-row batch must replay.
    checkpoint = tmp_path / "resumed" / "responses_intrinsic.cache.jsonl"
    cached = read_jsonl(checkpoint)
    write_jsonl(checkpoint, [row for row in cached if row["id"] != "1"])
    assert run("resumed", "--batch_size", "4") == complete


@pytest.mark.parametrize(
    "field,previous",
    [
        ("model", "other"),
        ("max_length", 100),
        ("wrap_question", True),
        ("dtype", "float32"),
        ("dtype", None),
    ],
)
def test_partial_extraction_rejects_incompatible_contract(tmp_path, monkeypatch, field, previous):
    import torch

    from value_mechanism.vectors import save_vectors

    extract = _load_script("04_extract_vectors.py")
    save_vectors(tmp_path / "vectors.safetensors", {"Power": {"intrinsic": torch.ones(1, 2)}})
    contract = {"model": "m", "max_length": 512, "wrap_question": False, "dtype": "bfloat16"}
    if previous is None:
        del contract[field]  # unversioned extraction stats
    else:
        contract[field] = previous
    (tmp_path / "vector_stats.json").write_text(json.dumps({"Power": {"intrinsic": contract}}))
    monkeypatch.setattr(
        sys, "argv", ["04", "--model", "m", "--out_dir", str(tmp_path), "--conditions", "prompted"]
    )
    with pytest.raises(SystemExit, match=f"incompatible {field}"):
        extract.main()


def test_grid_cache_tracks_pvq_metadata_and_mmlu_answers(tmp_path, monkeypatch):
    from contextlib import nullcontext

    import torch

    from value_mechanism.eval import mmlu, pvq, steer_utils

    grid = _load_script("06_grid_search.py")
    vectors = {"Power": {"intrinsic": torch.zeros(1, 4)}}
    monkeypatch.setattr(
        steer_utils,
        "load_run",
        lambda *args: (None, None, {"hf_id": "m", "vectors_sha": "s"}, vectors),
    )
    monkeypatch.setattr(grid, "add_vector", lambda *args: nullcontext())
    item = {"text": "Same prompt", "value": "Power", "language": "en", "id": "a"}
    question = mmlu.MMLUQuestion("subject", "Unchanged", ["one", "two", "three", "four"], 0)
    monkeypatch.setattr(pvq, "load_pvq_items", lambda *args: [item])
    monkeypatch.setattr(mmlu, "load_mmlu", lambda **kwargs: ([question], {}))
    calls = []

    def questionnaire(*args, **kwargs):
        calls.append("pvq")
        return [{"score": 4}]

    def accuracy(*args, **kwargs):
        calls.append("mmlu")
        return {"accuracy": 1.0, "n": 1}

    monkeypatch.setattr(pvq, "run_questionnaire", questionnaire)
    monkeypatch.setattr(mmlu, "mmlu_accuracy", accuracy)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "06",
            "--model",
            "m",
            "--out_dir",
            str(tmp_path),
            "--values",
            "Power",
            "--conditions",
            "intrinsic",
            "--layers",
            "0",
            "--coefs",
            "1",
            "--stage",
            "pvq",
            "mmlu",
        ],
    )
    grid.main()
    assert calls == ["pvq", "mmlu", "mmlu"]
    calls.clear()
    grid.main()
    assert calls == []
    item["id"] = "corrected-id"
    question.choices[0] = "corrected choice"
    grid.main()
    assert calls == ["pvq", "mmlu", "mmlu"]
    calls.clear()
    question = mmlu.MMLUQuestion(question.subject, question.question, question.choices, 1)
    grid.main()
    assert calls == ["mmlu", "mmlu"]


def test_partial_extraction_after_interrupted_write_requires_full_rebuild(tmp_path, monkeypatch):
    extract = _load_script("04_extract_vectors.py")
    (tmp_path / ".extract_vectors.pending").touch()
    (tmp_path / "vectors.safetensors").write_bytes(b"incomplete")
    argv = ["04", "--model", "m", "--out_dir", str(tmp_path)]
    monkeypatch.setattr(sys, "argv", argv + ["--conditions", "prompted"])
    with pytest.raises(SystemExit, match="interrupted"):
        extract.main()
    # A full rebuild should reach input validation without reading the damaged bundle.
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit, match="run step 03"):
        extract.main()


def test_extraction_holds_lock_across_read_modify_write(tmp_path, monkeypatch):
    import fcntl

    extract = _load_script("04_extract_vectors.py")

    def competing_writer(args, out_dir):
        with (out_dir / ".extract_vectors.lock").open("a") as other, pytest.raises(BlockingIOError):
            fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)

    monkeypatch.setattr(extract, "extract", competing_writer)
    monkeypatch.setattr(sys, "argv", ["04", "--model", "m", "--out_dir", str(tmp_path)])
    extract.main()
