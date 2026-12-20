"""Unified ``value-mechanism`` command-line interface."""

from __future__ import annotations

import json
from collections.abc import Iterable
from itertools import islice
from pathlib import Path
from typing import Annotated, Literal

import numpy as np
import typer

from .activations import activation_samples_from_records
from .config import PathsConfig, ProfileName, RunConfig
from .data import (
    iter_generation_pairs,
    read_definition_bank,
    read_source_queries,
    select_balanced_queries,
)
from .evaluation import evaluate_suite_rows, require_suite
from .generation import TransformersGenerator, generate_records
from .judge import OpenAIJudge, estimate_cost, judge_records
from .neurons import hf_mlp_output_directions, identify_value_neurons, write_neuron_parquet
from .pipeline import expand_reproduction, materialize_reproduction_plan
from .records import Condition, Polarity, ValueRecord
from .runtime import configure_logging
from .storage import (
    read_records,
    save_vector_bundle,
    write_json,
    write_records_jsonl,
    write_records_parquet,
)
from .vectors import ActivationSample, estimate_value_vectors, load_vectors

app = typer.Typer(no_args_is_help=True, help="Reproduce intrinsic and prompted value mechanisms.")


@app.command("recover-archive")
def recover_archive_command(
    git_dir: Annotated[Path, typer.Option(exists=True, file_okay=False)],
    revision: Annotated[str, typer.Option()],
    output_dir: Annotated[Path, typer.Option()],
) -> None:
    """Recover exact generation blobs from a pinned LOCAL Git/LFS archive; no fetch."""
    from .recovery import recover_generation_archive

    result = recover_generation_archive(git_dir, revision, output_dir)
    typer.echo(f"recovery manifest: {result / 'recovery_manifest.json'}")


@app.command("label-local")
def label_local_command(
    records_path: Annotated[Path, typer.Option(exists=True, dir_okay=False)],
    checkpoint: Annotated[Path, typer.Option(exists=True, file_okay=False)],
    output_path: Annotated[Path, typer.Option()],
    calibrate: bool = False,
    limit: Annotated[int, typer.Option(min=1)] = 100,
    per_label: Annotated[int, typer.Option(min=1)] = 5,
    max_scan: Annotated[int, typer.Option(min=1)] = 100_000,
    cpu_threads: Annotated[int, typer.Option(min=1)] = 4,
    max_tokens: Annotated[int, typer.Option(min=1)] = 4096,
    device: Literal["cpu", "cuda"] = "cpu",
    batch_size: Annotated[int, typer.Option(min=1)] = 1,
) -> None:
    """Experimental local judging (CPU default) or agreement pilot; never uses paid APIs."""
    from .local_judge import (
        LocalTransformersJudge,
        calibrate_local_records,
        label_local_records,
    )

    if records_path.resolve() == output_path.resolve() or output_path.suffix != ".jsonl":
        raise typer.BadParameter("Use a separate .jsonl output path")
    backend = LocalTransformersJudge(
        checkpoint,
        cpu_threads=cpu_threads,
        max_tokens=max_tokens,
        device=device,
    )
    if calibrate:
        summary = calibrate_local_records(
            read_records(records_path),
            judge=backend,
            output=output_path,
            per_label=per_label,
            max_scan=max_scan,
        )
    else:
        summary = label_local_records(
            read_records(records_path),
            judge=backend,
            output=output_path,
            limit=limit,
            batch_size=batch_size,
        )
    typer.echo(json.dumps(summary, indent=2))


@app.command("reproduce-models")
def reproduce_models_command(
    config_path: Annotated[Path, typer.Option(exists=True, dir_okay=False)],
    output_dir: Annotated[Path, typer.Option()],
) -> None:
    """Reuse available multi-model archives; report missing stages without any API calls."""
    from .multi_offline import ReuseBatch, reproduce_models

    result = reproduce_models(ReuseBatch.from_file(config_path), output_dir)
    typer.echo(f"offline multi-model report: {result / 'report.md'}")


@app.command()
def data(
    input_path: Annotated[Path, typer.Option(exists=True, dir_okay=False)],
    output_path: Annotated[Path, typer.Option()],
    total: Annotated[int, typer.Option(min=1)] = 26_334,
    seed: int = 42,
    accept_lmsys_license: Annotated[bool, typer.Option()] = False,
    filter_sensitive: Annotated[
        bool,
        typer.Option(
            "--filter-sensitive/--no-filter-sensitive",
            help="Apply the conservative text screen before selecting source queries.",
        ),
    ] = True,
    definitions_path: Annotated[Path | None, typer.Option(exists=True, dir_okay=False)] = None,
    definitions_per_value: Annotated[int, typer.Option(min=1)] = 100,
) -> None:
    """Build deterministic, value-balanced matched extraction records."""

    selected = select_balanced_queries(
        read_source_queries(input_path),
        total=total,
        seed=seed,
        accept_lmsys_license=accept_lmsys_license,
        filter_sensitive=filter_sensitive,
    )
    definition_bank = (
        read_definition_bank(definitions_path, required_per_value=definitions_per_value)
        if definitions_path is not None
        else None
    )
    records = iter_generation_pairs(selected, seed=seed, definition_bank=definition_bank)
    count = (
        write_records_parquet(output_path, records)
        if output_path.suffix == ".parquet"
        else write_records_jsonl(output_path, records)
    )
    typer.echo(f"wrote {count} matched records to {output_path}")


@app.command()
def generate(
    records_path: Annotated[Path, typer.Option(exists=True, dir_okay=False)],
    output_path: Annotated[Path, typer.Option()],
    model: str = "Qwen/Qwen2.5-1.5B-Instruct",
    revision: str = "main",
    max_new_tokens: int = 256,
    temperature: float = 0.7,
    limit: int | None = None,
) -> None:
    """Generate matched responses using a local Hugging Face model."""

    from .storage import read_records

    if records_path.resolve() == output_path.resolve():
        raise typer.BadParameter("input and output paths must differ")
    backend = TransformersGenerator(
        model,
        revision=revision,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
    )
    generated, skipped = generate_records(
        read_records(records_path), backend, output_path, limit=limit
    )
    typer.echo(f"generated={generated} skipped={skipped} output={output_path}")


@app.command()
def label(
    generation_cache: Annotated[Path, typer.Option(exists=True, dir_okay=False)],
    output_path: Annotated[Path, typer.Option()],
    model: str = "gpt-4o-mini",
    limit: Annotated[int | None, typer.Option(min=1)] = None,
    max_estimated_usd: Annotated[float | None, typer.Option(min=0)] = None,
    input_usd_per_million: Annotated[float | None, typer.Option(min=0)] = None,
    output_usd_per_million: Annotated[float | None, typer.Option(min=0)] = None,
    allow_paid_api: Annotated[bool, typer.Option()] = False,
) -> None:
    """Reuse existing judgments offline; paid judging requires --allow-paid-api."""

    if generation_cache.resolve() == output_path.resolve():
        raise typer.BadParameter("input and output paths must differ")
    records = islice(read_records(generation_cache), limit)
    if not allow_paid_api:

        def labeled_records() -> Iterable[ValueRecord]:
            for record in records:
                if record.judge_label is None:
                    raise ValueError(
                        f"Missing saved judgment for {record.id}; paid API is disabled"
                    )
                yield record

        writer = write_records_parquet if output_path.suffix == ".parquet" else write_records_jsonl
        count = writer(output_path, labeled_records())
        typer.echo(f"reused={count} paid_api_calls=0 output={output_path}")
        return
    rows = list(records)
    if (input_usd_per_million is None) != (output_usd_per_million is None):
        raise typer.BadParameter("provide both input and output token rates, or neither")
    estimate = estimate_cost(
        rows,
        input_usd_per_million=input_usd_per_million,
        output_usd_per_million=output_usd_per_million,
    )
    typer.echo(json.dumps(estimate.__dict__, indent=2))
    if (
        max_estimated_usd is not None
        and estimate.estimated_usd is not None
        and estimate.estimated_usd > max_estimated_usd
    ):
        raise typer.BadParameter("estimated cost exceeds --max-estimated-usd")
    judge: OpenAIJudge | None = None

    def lazy_judge(prompt: str) -> str:
        nonlocal judge
        if judge is None:
            judge = OpenAIJudge(model=model)
        return judge(prompt)

    judged, skipped = judge_records(
        rows,
        judge=lazy_judge,
        model=model,
        output_path=output_path,
        limit=limit,
    )
    typer.echo(f"judged={judged} skipped={skipped} output={output_path}")


@app.command("extract-vectors")
def extract_vectors(
    output_path: Annotated[Path, typer.Option()],
    model: str,
    model_revision: str,
    source_manifest: str,
    config_hash: str,
    activation_npz: Annotated[Path | None, typer.Option(exists=True, dir_okay=False)] = None,
    records_path: Annotated[Path | None, typer.Option(exists=True, dir_okay=False)] = None,
    batch_size: Annotated[int, typer.Option(min=1)] = 4,
) -> None:
    """Compute streaming difference-in-means vectors from response-token means."""

    if (activation_npz is None) == (records_path is None):
        raise typer.BadParameter("provide exactly one of --activation-npz or --records-path")
    if activation_npz is not None:
        archive = np.load(activation_npz, allow_pickle=False)
        required = {"activations", "values", "conditions", "polarities"}
        if missing := required - set(archive.files):
            raise typer.BadParameter(f"activation NPZ missing keys: {sorted(missing)}")
        samples: Iterable[ActivationSample] = (
            ActivationSample(
                value=str(value),
                condition=Condition(str(condition)),
                polarity=Polarity(str(polarity)),
                activations=activation,
            )
            for activation, value, condition, polarity in zip(
                archive["activations"],
                archive["values"],
                archive["conditions"],
                archive["polarities"],
                strict=True,
            )
        )
    else:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        from .storage import read_records

        assert records_path is not None
        tokenizer = AutoTokenizer.from_pretrained(  # type: ignore[no-untyped-call]
            model, revision=model_revision
        )
        loaded_model = AutoModelForCausalLM.from_pretrained(
            model,
            revision=model_revision,
            device_map="auto",
            dtype="auto",
        )
        loaded_model.eval()  # type: ignore[no-untyped-call]
        samples = activation_samples_from_records(
            loaded_model,
            tokenizer,
            read_records(records_path),
            batch_size=batch_size,
        )
    estimates = estimate_value_vectors(samples)
    tensors = {
        f"{estimate.value}/{estimate.condition.value}": estimate.vectors.astype(np.float32)
        for estimate in estimates
    }
    counts = {
        f"{estimate.value}/{estimate.condition.value}": {
            "expressed": estimate.expressed_count,
            "unexpressed": estimate.unexpressed_count,
        }
        for estimate in estimates
    }
    save_vector_bundle(
        output_path,
        tensors,
        {
            "model": model,
            "model_revision": model_revision,
            "layer_convention": "decoder_block_residual_post_zero_based",
            "config_hash": config_hash,
            "source_manifest": source_manifest,
            "dtype": "float32",
            "extraction_counts": json.dumps(counts, sort_keys=True),
        },
    )
    typer.echo(f"wrote {len(tensors)} vector tensors to {output_path}")


@app.command("identify-neurons")
def identify_neurons(
    vector_path: Annotated[Path, typer.Option(exists=True, dir_okay=False)],
    output_path: Annotated[Path, typer.Option()],
    model: str,
    value: str,
    layer: int,
    top_fraction: float = 0.15,
    angle_degrees: float = 30.0,
    revision: str = "main",
) -> None:
    """Project MLP output directions and write neuron assignments as Parquet."""

    from transformers import AutoModelForCausalLM

    vectors = load_vectors(vector_path)
    intrinsic = vectors[value]["intrinsic"][layer].numpy()
    prompted = vectors[value]["prompted"][layer].numpy()
    loaded_model = AutoModelForCausalLM.from_pretrained(model, revision=revision, device_map="cpu")
    directions = hf_mlp_output_directions(loaded_model, layer)
    assignments = identify_value_neurons(
        output_directions=directions,
        intrinsic=intrinsic,
        prompted=prompted,
        value=value,
        layer=layer,
        top_fraction=top_fraction,
        angle_threshold_degrees=angle_degrees,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    write_neuron_parquet(output_path, assignments)
    typer.echo(f"wrote {len(assignments)} assignments to {output_path}")


@app.command()
def steer(
    vector_path: Annotated[Path, typer.Option(exists=True, dir_okay=False)],
    model: str,
    value: str,
    condition: Condition,
    layer: int,
    prompt: str,
    strength: float = 1.0,
    revision: str = "main",
) -> None:
    """Generate one response while steering every token at a selected layer."""

    from .steering import install_vector_steering

    vector = load_vectors(vector_path)[value][condition.value][layer]
    backend = TransformersGenerator(model, revision=revision, temperature=0.0)
    with install_vector_steering(backend.model, {layer: vector}, strength=strength):
        typer.echo(backend.generate(system_prompt="", question=prompt, seed=42))


@app.command()
def evaluate(
    input_path: Annotated[Path, typer.Option(exists=True, dir_okay=False)],
    suite: str,
    output_path: Annotated[Path, typer.Option()],
    numeric_field: str = "score_delta",
    allow_safety: Annotated[bool, typer.Option()] = False,
) -> None:
    """Aggregate a registered evaluation suite with confidence intervals."""

    specification = require_suite(suite, allow_safety=allow_safety)
    rows = json.loads(input_path.read_text(encoding="utf-8"))
    if not isinstance(rows, list):
        raise typer.BadParameter("evaluation input must be a JSON list")
    summary = evaluate_suite_rows(
        suite,
        rows,
        numeric_field=numeric_field,
        allow_safety=allow_safety,
    )
    if specification.publish_raw_outputs:
        summary["source"] = str(input_path)
    else:
        summary["raw_outputs"] = "intentionally omitted"
    write_json(output_path, summary)
    typer.echo(json.dumps(summary, indent=2))


@app.command()
def reproduce(
    existing_config: Annotated[Path, typer.Option(exists=True, dir_okay=False)],
    output_dir: Annotated[Path, typer.Option()],
) -> None:
    """Reproduce saved local artifacts and judgments offline; no paid API calls."""

    from .offline import OfflineConfig, reproduce_existing

    result = reproduce_existing(OfflineConfig.from_file(existing_config), output_dir)
    typer.echo(f"completed offline pipeline: {result}")


@app.command()
def plan(
    profile: ProfileName = ProfileName.SMOKE,
    config_path: Annotated[Path | None, typer.Option(exists=True, dir_okay=False)] = None,
    allow_safety: Annotated[bool, typer.Option()] = False,
    sample_limit: Annotated[int | None, typer.Option(min=1)] = None,
) -> None:
    """Write a new-experiment plan only; generation and evaluation are not executed."""

    config = RunConfig.from_yaml(config_path) if config_path else RunConfig(profile=profile)
    if allow_safety or sample_limit is not None:
        config = RunConfig(
            profile=config.profile,
            seed=config.seed,
            judge_model=config.judge_model,
            model_revisions=config.model_revisions,
            dataset_revisions=config.dataset_revisions,
            allow_safety=config.allow_safety or allow_safety,
            sample_limit=sample_limit if sample_limit is not None else config.sample_limit,
        )
    reproduction_plan = expand_reproduction(config)
    repository = Path(__file__).resolve().parents[2]
    directory = materialize_reproduction_plan(config, repository=repository, paths=PathsConfig())
    typer.echo(json.dumps(reproduction_plan.__dict__, indent=2))
    typer.echo(f"plan only (no experiment executed): {directory}")


def main() -> None:
    configure_logging()
    app()


if __name__ == "__main__":
    main()
