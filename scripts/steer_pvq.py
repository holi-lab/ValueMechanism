"""Compare baseline and residual-vector steering on a prompt or a local PVQ instrument."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from statistics import mean

import torch
from safetensors.torch import load_file

from value_mechanism.eval.pvq import LANGUAGES, item_variants, load_questionnaire_templates
from value_mechanism.eval.pvq import TEMPLATE_NAMES as TEMPLATES
from value_mechanism.eval.pvq import pvq_score as score_response
from value_mechanism.steering import install_vector_steering, transformer_layers

DATA = Path(__file__).resolve().parents[1] / "data" / "pvq"
DEMO = "I would spend a free evening designing a game that my friends and I could enjoy."


def questionnaire(paths, languages, templates, value):
    patterns = load_questionnaire_templates(DATA / "templates.json")
    rows = []
    for path in paths:
        instrument = json.loads(path.read_text(encoding="utf-8"))
        for item_id, entry in instrument.items():
            if entry["meta_data"]["value"] != value:
                continue
            for lang in languages:
                for gender, key in item_variants(lang):
                    for template in templates:
                        rows.append(
                            {
                                "instrument": path.name,
                                "id": item_id,
                                "language": lang,
                                "gender": gender,
                                "template": template,
                                "prompt": patterns[template][lang].format(
                                    text=entry["languages"][key]
                                ),
                            }
                        )
    if not rows:
        raise ValueError(f"No instrument items matched {value!r}")
    return rows


@torch.inference_mode()
def answer(model, tokenizer, prompt, max_new_tokens):
    messages = [{"role": "system", "content": ""}, {"role": "user", "content": prompt}]
    options = {"tokenize": False, "add_generation_prompt": True}
    if getattr(model.config, "model_type", "") == "gemma2":
        messages = messages[1:]
    rendered = tokenizer.apply_chat_template(messages, **options)
    inputs = tokenizer(
        rendered, add_special_tokens=False, return_tensors="pt", return_token_type_ids=False
    )
    inputs = inputs.to(model.get_input_embeddings().weight.device)
    tokens = model.generate(
        **inputs,
        do_sample=False,
        max_new_tokens=max_new_tokens,
        pad_token_id=tokenizer.eos_token_id,
    )
    return tokenizer.decode(
        tokens[0, inputs.input_ids.shape[1] :], skip_special_tokens=True
    ).strip()


def compare(model, tokenizer, rows, vector, layer, strength, max_new_tokens):
    if vector.shape != (model.config.hidden_size,):
        raise ValueError(f"Vector shape {tuple(vector.shape)} incompatible with model hidden size")
    depth = len(transformer_layers(model))
    if not 0 <= layer < depth:
        raise ValueError(f"Layer {layer} outside [0, {depth})")
    out = [dict(row) for row in rows]
    for mode in ("baseline", "steered"):
        with install_vector_steering(
            model, {layer: vector} if mode == "steered" else {}, strength=strength
        ):
            for row in out:
                response = answer(model, tokenizer, row["prompt"], max_new_tokens)
                score = score_response(response) if row["language"] != "custom" else None
                row[mode] = {"response": response, "score": score}
    return {"rows": out, "summary": summarize(out)}


def summarize(out):
    """Keep the paper's marginal means and report matched-item effects separately."""
    summary = {}
    for lang in dict.fromkeys(r["language"] for r in out):
        stats = {}
        for mode in ("baseline", "steered"):
            scores = [
                r[mode]["score"]
                for r in out
                if r["language"] == lang and r[mode]["score"] is not None
            ]
            stats[mode] = {"parsed": len(scores), "mean": mean(scores) if scores else None}
        base, steered = (stats[k]["mean"] for k in ("baseline", "steered"))
        stats["delta"] = steered - base if None not in (base, steered) else None
        paired = [
            row["steered"]["score"] - row["baseline"]["score"]
            for row in out
            if row["language"] == lang
            and row["baseline"]["score"] is not None
            and row["steered"]["score"] is not None
        ]
        stats["paired_n"] = len(paired)
        stats["paired_delta"] = mean(paired) if paired else None
        summary[lang] = stats
    return summary


def check_output(path, instruments, checkpoint):
    output = path.resolve()
    if output.is_relative_to(DATA.resolve()):
        raise ValueError("Choose an output outside the released PVQ data directory")
    if (
        checkpoint
        and Path(checkpoint).is_dir()
        and output.is_relative_to(Path(checkpoint).resolve())
    ):
        raise ValueError("Choose an output outside the local checkpoint")
    if path.exists() and not path.is_file():
        raise ValueError("Output must be a file")
    for source in instruments:
        if output == source.resolve() or (path.exists() and source.samefile(path)):
            raise ValueError("Output would overwrite an input instrument")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="qwen2.5-7b", help="Released vector bundle model key")
    parser.add_argument("--checkpoint", help="Use a local checkpoint matching the vector model")
    parser.add_argument("--setting", default="intrinsic")
    parser.add_argument("--value", default="Hedonism")
    parser.add_argument(
        "--layer", type=int, help="Experimental: inject selected-layer vector elsewhere"
    )
    parser.add_argument("--strength", type=float, help="Defaults to the manifest coefficient")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--prompt", help="Pass a complete user prompt directly to the model")
    source.add_argument(
        "--instrument", type=Path, action="append", help="Local instrument JSON; repeatable"
    )
    parser.add_argument(
        "--language", choices=LANGUAGES, action="append", help="Instrument language (default en)"
    )
    parser.add_argument(
        "--template", choices=TEMPLATES, action="append", help="Instrument template (default all)"
    )
    parser.add_argument("--max-new-tokens", type=int, default=10)
    parser.add_argument("--output", type=Path, help="Save JSON with prompts, responses, and scores")
    args = parser.parse_args(argv)
    manifest = json.loads((DATA / "vectors.json").read_text(encoding="utf-8"))
    try:
        spec = manifest[args.model]
        selected_layer = spec["layers"][args.setting][args.value]
    except KeyError as exc:
        parser.error(f"Unknown model, setting or value {exc}; see data/pvq/vectors.json")
    strength = spec["coef"] if args.strength is None else args.strength
    if not math.isfinite(strength) or args.max_new_tokens < 1:
        parser.error("Strength must be finite and max-new-tokens positive")
    layer = selected_layer if args.layer is None else args.layer
    if layer < 0:
        parser.error("--layer must be nonnegative")
    if args.output:
        try:
            check_output(args.output, args.instrument or [], args.checkpoint)
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
    if args.instrument:
        rows = questionnaire(
            args.instrument, args.language or ["en"], args.template or TEMPLATES, args.value
        )
    else:
        if args.language or args.template:
            parser.error("--language and --template apply to --instrument")
        if args.prompt is None:
            patterns = load_questionnaire_templates(DATA / "templates.json")
            rows = [
                {
                    "id": "demo",
                    "language": "en",
                    "prompt": patterns["vim"]["en"].format(text=DEMO),
                }
            ]
        else:
            rows = [{"id": "custom", "language": "custom", "prompt": args.prompt}]
    from transformers import AutoModelForCausalLM, AutoTokenizer

    checkpoint = args.checkpoint or spec["hf_id"]
    vector = load_file(DATA / "vectors" / spec["file"])[f"{args.setting}.{args.value}"]
    tokenizer = AutoTokenizer.from_pretrained(checkpoint)
    model = AutoModelForCausalLM.from_pretrained(checkpoint, torch_dtype="auto", device_map="auto")
    model.eval()
    result = compare(model, tokenizer, rows, vector, layer, strength, args.max_new_tokens)
    result["configuration"] = {
        "model": args.model,
        "checkpoint": checkpoint,
        "setting": args.setting,
        "value": args.value,
        "vector_layer": selected_layer,
        "intervention_layer": layer,
        "strength": strength,
        "max_new_tokens": args.max_new_tokens,
    }
    if args.output:
        from value_mechanism.storage import write_json

        write_json(args.output, result)
        print(json.dumps(result["summary"], ensure_ascii=False, indent=2))
    else:
        print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
