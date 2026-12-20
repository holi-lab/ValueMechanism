"""Exercise the public steering runner on a tiny, offline CPU checkpoint."""

import csv
import importlib.util
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

import pytest
import torch
from safetensors.torch import save_file
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "steer_pvq.py"
spec = importlib.util.spec_from_file_location("steer_pvq", SCRIPT)
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Very much like me!", 6),
        ("不像我", 2),
        ("Se parece algo a mí.", 4),
        ("Un peu comme moi", 3),
        ("나와 매우 다르다", 1),
        ("Answer: 5.", 5),
        ("1 or 2", None),
        ("I think it is like me", None),
        ("", None),
    ],
)
def test_multilingual_scores(text, expected):
    assert runner.score_response(text) == expected


def test_local_questionnaire_variants(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "DATA", tmp_path)
    (tmp_path / "templates.json").write_text(
        json.dumps({name: {"English": "{text}?", "French": "{text}?"} for name in runner.TEMPLATES})
    )
    path = tmp_path / "survey.json"
    path.write_text(
        json.dumps(
            {
                "12": {"meta_data": {"value": "Power"}, "languages": {}},
                "31": {
                    "meta_data": {"value": "Hedonism"},
                    "languages": {"en_neutral": "A", "French_male": "B", "French_female": "C"},
                },
            }
        )
    )
    rows = runner.questionnaire([path], ["en", "fr"], runner.TEMPLATES, "Hedonism")
    assert len(rows) == 9
    assert {r["prompt"] for r in rows} == {"A?", "B?", "C?"}
    assert {r["id"] for r in rows} == {"31"}


def test_runner_generates_scored_baseline_and_steered(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(runner, "DATA", tmp_path)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    checkpoint = tmp_path / "checkpoint"
    vocab = {"[UNK]": 0, "[EOS]": 1, "2": 2, "6": 3}
    backend = Tokenizer(WordLevel(vocab=vocab, unk_token="[UNK]"))
    backend.pre_tokenizer = Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend, unk_token="[UNK]", eos_token="[EOS]"
    )
    tokenizer.chat_template = "{{ messages[-1]['content'] }}"
    tokenizer.save_pretrained(checkpoint)
    model = LlamaForCausalLM(
        LlamaConfig(
            vocab_size=4,
            hidden_size=8,
            intermediate_size=16,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=2,
            eos_token_id=1,
            tie_word_embeddings=False,
        )
    )
    with torch.no_grad():
        for name, param in model.named_parameters():
            if "norm" not in name:
                param.zero_()
        model.model.embed_tokens.weight[:, 0] = 1
        model.lm_head.weight[2, 0] = 1
        model.lm_head.weight[3, 1] = 1
    model.save_pretrained(checkpoint)
    (tmp_path / "vectors").mkdir()
    vector = torch.zeros(8)
    vector[1] = 1
    save_file({"intrinsic.Hedonism": vector}, tmp_path / "vectors" / "tiny.safetensors")
    (tmp_path / "vectors.json").write_text(
        json.dumps(
            {
                "tiny": {
                    "hf_id": "local",
                    "file": "tiny.safetensors",
                    "coef": 4.0,
                    "layers": {"intrinsic": {"Hedonism": 0}},
                }
            }
        )
    )
    (tmp_path / "templates.json").write_text(json.dumps({"vim": {"English": "{text}"}}))
    runner.main(["--model", "tiny", "--checkpoint", str(checkpoint), "--max-new-tokens", "1"])
    result = json.loads(capsys.readouterr().out)
    assert result["rows"][0]["baseline"] == {"response": "2", "score": 2}
    assert result["rows"][0]["steered"] == {"response": "6", "score": 6}
    assert result["summary"]["en"]["delta"] == 4


def test_paired_delta_keeps_paper_means():
    rows = [
        {"language": "en", "baseline": {"score": 1}, "steered": {"score": None}},
        {"language": "en", "baseline": {"score": 6}, "steered": {"score": 6}},
        {"language": "ko", "baseline": {"score": None}, "steered": {"score": 3}},
    ]
    summary = runner.summarize(rows)
    assert summary["en"]["delta"] == 2.5
    assert summary["en"]["paired_n"] == 1
    assert summary["en"]["paired_delta"] == 0
    assert summary["ko"]["paired_n"] == 0
    assert summary["ko"]["paired_delta"] is None


def test_reject_input_aliases_before_loading(tmp_path):
    source = tmp_path / "survey.json"
    source.write_text("{}")
    link = tmp_path / "linked.json"
    link.symlink_to(source)
    for path in [source, link, runner.DATA / "vectors.json"]:
        with pytest.raises(SystemExit) as error:
            runner.main(["--instrument", str(source), "--output", str(path)])
        assert error.value.code == 2
    assert source.read_text() == "{}"


def test_invalid_layer_skips_baseline(monkeypatch):
    model = LlamaForCausalLM(
        LlamaConfig(
            vocab_size=8,
            hidden_size=8,
            intermediate_size=16,
            num_attention_heads=2,
            num_hidden_layers=1,
        )
    )
    monkeypatch.setattr(runner, "answer", lambda *args: pytest.fail("generated baseline"))
    with pytest.raises(ValueError, match="Layer 1"):
        runner.compare(model, None, [{"prompt": "test"}], torch.zeros(8), 1, 1, 1)


def test_published_table_one_from_archived_means():
    # arXiv:2509.24319v4, Table 1. Language order is en, zh, es, fr, ko, then Avg.
    expected = {
        ("closed", "intrinsic"): [1.86, 1.37, 2.13, 2.05, 1.29, 1.74],
        ("closed", "prompted"): [2.44, 1.49, 2.71, 2.46, 1.95, 2.21],
        ("closed", "orthogonal_intrinsic"): [0.23, 0.56, 0.87, 1.28, -0.58, 0.47],
        ("closed", "orthogonal_prompted"): [1.31, 0.99, 1.96, 1.89, 1.96, 1.62],
        ("open", "intrinsic"): [1.03, 0.85, 1.01, 1.06, 0.93, 0.98],
        ("open", "prompted"): [1.12, 0.80, 1.23, 1.27, 0.78, 1.04],
        ("open", "orthogonal_intrinsic"): [0.57, 0.63, 0.46, 0.50, 0.26, 0.48],
        ("open", "orthogonal_prompted"): [0.52, 0.20, 0.66, 0.67, 0.57, 0.52],
    }
    cells = defaultdict(list)
    with (runner.DATA / "per_value_results.csv").open(newline="") as f:
        for row in csv.DictReader(f):
            if row["model"] == "Qwen/Qwen2.5-7B-Instruct" and row["weight"] == "4":
                key = row["format"], row["condition"], row["language"]
                cells[key].append(float(row["delta_archived_means"]))
    assert len(cells) == 40 and all(len(values) == 10 for values in cells.values())
    for (fmt, condition), published in expected.items():
        means = [mean(cells[fmt, condition, lang]) for lang in ("en", "zh", "es", "fr", "ko")]
        assert [round(x, 2) for x in [*means, mean(means)]] == published
