"""End-to-end, network-free reuse of author data, labels, vectors and weights."""

from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch
import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator
from safetensors import safe_open

from .constants import SCHWARTZ_VALUES
from .legacy import import_legacy_csv
from .neurons import identify_value_neurons, write_neuron_parquet
from .records import Condition
from .saved_evaluations import evaluate_saved_pvq, pvq_files
from .storage import load_vector_bundle, save_vector_bundle, sha256_file, write_json
from .vectors import FloatArray, cosine_similarity, orthogonal_component, shared_unique_axes


class VectorSource(BaseModel):
    model_config = ConfigDict(extra="forbid")
    vectors: Path
    statistics: Path | None = None


class ExistingSource(VectorSource):
    csv: Path


class VectorConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    model: str
    model_path: Path | None = None
    intrinsic: VectorSource
    prompted: VectorSource
    values: tuple[str, ...] = SCHWARTZ_VALUES
    layers: int = Field(gt=0)
    top_fraction: float = Field(default=0.15, gt=0, le=1)
    angle_degrees: float = Field(default=30.0, gt=0, le=180)
    cpu_threads: int = Field(default=4, gt=0)
    pvq: dict[Condition, Path] = Field(default_factory=dict)
    pvq_weights: tuple[float, ...] = tuple(-10.0 + index * 0.5 for index in range(41))

    @field_validator("values")
    @classmethod
    def valid_values(cls, values: tuple[str, ...]) -> tuple[str, ...]:
        if not values or len(set(values)) != len(values) or set(values) - set(SCHWARTZ_VALUES):
            raise ValueError("values must be unique canonical Schwartz values")
        return values


class OfflineConfig(VectorConfig):
    model_path: Path
    intrinsic: ExistingSource
    prompted: ExistingSource

    @classmethod
    def from_file(cls, path: Path) -> OfflineConfig:
        payload = yaml.safe_load(path.read_text())
        base = (path.parent / payload.pop("base_dir", ".")).resolve()
        config = cls.model_validate(payload)
        config.model_path = (base / config.model_path).resolve()
        config.pvq = {
            condition: (base / directory).resolve() for condition, directory in config.pvq.items()
        }
        for source in (config.intrinsic, config.prompted):
            source.csv = (base / source.csv).resolve()
            source.vectors = (base / source.vectors).resolve()
            if source.statistics is not None:
                source.statistics = (base / source.statistics).resolve()
        return config


def _digest(payload: Any) -> str:
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def _stage(
    directory: Path,
    name: str,
    inputs: dict[str, Any],
    produce: Callable[[], list[Path]],
) -> None:
    marker = directory / f"{name}.complete.json"
    fingerprint = _digest(inputs)
    if marker.exists():
        previous = json.loads(marker.read_text())
        if previous["fingerprint"] != fingerprint:
            raise ValueError(f"{name}: inputs changed; choose a new output directory")
        for relative, checksum in previous["outputs"].items():
            path = directory / relative
            if not path.is_file() or sha256_file(path) != checksum:
                raise ValueError(f"{name}: missing or modified artifact: {path}")
        print(f"{name}: verified existing artifacts", flush=True)
        return
    print(f"{name}: running (offline)", flush=True)
    outputs = produce()
    write_json(
        marker,
        {
            "fingerprint": fingerprint,
            "inputs": inputs,
            "outputs": {str(p.relative_to(directory)): sha256_file(p) for p in outputs},
            "paid_api_calls": 0,
        },
    )


def _legacy_plain_dict(*args: Any) -> dict[str, Any]:
    # Old torch files contain defaultdict(dict). Replace ONLY this allowlisted
    # constructor with an inert plain dict; never enable unsafe pickle loading.
    return {}


def _load_legacy(path: Path) -> Any:
    with torch.serialization.safe_globals([(_legacy_plain_dict, "collections.defaultdict"), dict]):
        return torch.load(path, map_location="cpu", weights_only=True)


def _tensor_array(tensor: Any, *, allow_zero: bool = False) -> FloatArray:
    if not isinstance(tensor, torch.Tensor) or tensor.ndim != 1:
        raise ValueError("legacy residual vector must be a one-dimensional tensor")
    array = tensor.detach().float().numpy()
    if not np.isfinite(array).all() or (not allow_zero and not np.linalg.norm(array)):
        raise ValueError("legacy vector is nonfinite or zero")
    return cast(FloatArray, array)


def _vector_paths(source: VectorSource, value: str, layer: int) -> list[Path]:
    directory = source.vectors / f"hook_resid_post_layer_{layer}_z_activation_prompt_base_{value}"
    paths = sorted(directory.glob("*.pt"))
    if not paths:
        raise ValueError(f"Missing saved residual-post vector: {directory}")
    return paths


def _vector_inputs(config: VectorConfig) -> dict[str, str]:
    paths: set[Path] = set()
    for source in (config.intrinsic, config.prompted):
        for value in config.values:
            for layer in range(config.layers):
                paths.update(_vector_paths(source, value, layer))
            if source.statistics is not None:
                paths.add(source.statistics / "final_statistics.json")
                for polarity in ("positive", "negative"):
                    paths.add(source.statistics / "vectors" / f"{value}_{polarity}_stats.pt")
    return {str(p): sha256_file(p) for p in sorted(paths)}


def _import_vectors(
    config: VectorConfig, directory: Path, fingerprint: str, *, verify_csv_counts: bool = True
) -> list[Path]:
    counts = (
        json.loads((directory / "data_summary.json").read_text()) if verify_csv_counts else None
    )
    tensors: dict[str, FloatArray] = {}
    audit: dict[str, Any] = {}
    expected_shape: tuple[int, ...] | None = None
    for condition in Condition:
        source = getattr(config, condition.value)
        statistics = (
            json.loads((source.statistics / "final_statistics.json").read_text())
            if source.statistics is not None
            else None
        )
        audit[condition.value] = {
            "csv_counts_verified_against_statistics": statistics is not None and counts is not None,
            "limitation": None
            if statistics is not None and counts is not None
            else (
                "Historical base vectors reused. Individual label counts were not checked "
                "against class statistics; CSV-to-vector membership is unverified."
            ),
            "values": {},
        }
        for value in config.values:
            saved = []
            for layer in range(config.layers):
                candidates = [
                    _tensor_array(_load_legacy(p)) for p in _vector_paths(source, value, layer)
                ]
                if any(not np.array_equal(candidates[0], other) for other in candidates[1:]):
                    raise ValueError(f"Ambiguous conflicting vectors: {condition}/{value}/{layer}")
                saved.append(candidates[0])
            vector = np.stack(saved)
            if expected_shape is None:
                expected_shape = vector.shape
            if vector.shape != expected_shape:
                raise ValueError("legacy vector dimensions differ")
            entry: dict[str, Any] = {"shape": list(vector.shape)}
            if statistics is not None:
                means = []
                for legacy_polarity, polarity in [
                    ("positive", "expressed"),
                    ("negative", "unexpressed"),
                ]:
                    expected = (
                        counts[condition.value]["counts"][f"{value}/{polarity}"]
                        if counts is not None
                        else None
                    )
                    if (
                        expected is not None
                        and statistics[value][legacy_polarity]["count"] != expected
                    ):
                        raise ValueError(
                            "Saved statistics do not match CSV labels: "
                            f"{condition}/{value}/{polarity}"
                        )
                    data = _load_legacy(
                        source.statistics / "vectors" / f"{value}_{legacy_polarity}_stats.pt"
                    )
                    means.append(
                        np.stack(
                            [
                                _tensor_array(
                                    data["hook_resid_post"][f"layer_{layer}_resid_post"][
                                        "activation_mean_prompt_based"
                                    ],
                                    allow_zero=True,
                                )
                                for layer in range(config.layers)
                            ]
                        )
                    )
                difference = means[0].astype(np.float64) - means[1].astype(np.float64)
                if not np.allclose(vector, difference, rtol=1e-5, atol=1e-6):
                    raise ValueError(
                        f"Saved vector disagrees with saved means: {condition}/{value}"
                    )
                entry["maximum_absolute_error_vs_saved_means"] = float(
                    np.max(abs(vector - difference))
                )
                entry["aggregate_class_counts"] = {
                    polarity: statistics[value][polarity]["count"]
                    for polarity in ("positive", "negative")
                }
                # Retain exact historical float32 vectors after independently
                # validating their calculation from stored class means.
            tensors[f"{value}__{condition.value}"] = vector
            audit[condition.value]["values"][value] = entry
    geometry = []
    for value in config.values:
        components: dict[str, list[FloatArray]] = {
            name: []
            for name in (
                "shared",
                "intrinsic_unique",
                "prompted_unique",
                "intrinsic_orthogonal",
                "prompted_orthogonal",
            )
        }
        for layer in range(config.layers):
            intrinsic = tensors[f"{value}__intrinsic"][layer]
            prompted = tensors[f"{value}__prompted"][layer]
            axes = shared_unique_axes(intrinsic, prompted)
            for name in ("shared", "intrinsic_unique", "prompted_unique"):
                components[name].append(getattr(axes, name))
            components["intrinsic_orthogonal"].append(orthogonal_component(intrinsic, prompted))
            components["prompted_orthogonal"].append(orthogonal_component(prompted, intrinsic))
            geometry.append(
                {
                    "value": value,
                    "layer": layer,
                    "cosine": cosine_similarity(intrinsic, prompted),
                    "intrinsic_norm": float(np.linalg.norm(intrinsic)),
                    "prompted_norm": float(np.linalg.norm(prompted)),
                }
            )
        for name, arrays in components.items():
            tensors[f"{value}__{name}"] = np.stack(arrays).astype(np.float32)
    save_vector_bundle(
        directory / "vectors.safetensors",
        tensors,
        {
            "model": config.model,
            "model_revision": "unrecorded-in-legacy-artifacts",
            "layer_convention": "decoder_block_residual_post_zero_based",
            "config_hash": fingerprint,
            "source_manifest": "vectors.complete.json",
            "origin": "local-author-artifacts; not newly extracted activations",
        },
    )
    write_json(directory / "vector_audit.json", audit)
    with (directory / "geometry.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(geometry[0]))
        writer.writeheader()
        writer.writerows(geometry)
    return [
        directory / name for name in ("vectors.safetensors", "vector_audit.json", "geometry.csv")
    ]


def _weight_files(config: VectorConfig) -> tuple[dict[str, str], list[Path]]:
    if config.model_path is None:
        raise ValueError("Local checkpoint is not configured")
    index = config.model_path / "model.safetensors.index.json"
    if index.exists():
        mapping = json.loads(index.read_text())["weight_map"]
    else:
        path = config.model_path / "model.safetensors"
        with safe_open(str(path), framework="pt", device="cpu") as reader:  # type: ignore[no-untyped-call]
            mapping = dict.fromkeys(reader.keys(), path.name)
    names = [f"model.layers.{layer}.mlp.down_proj.weight" for layer in range(config.layers)]
    if any(name not in mapping for name in names):
        raise ValueError("Local checkpoint is missing required MLP output weights")
    # HF snapshot files are normally symlinks into the sibling blobs directory.
    # Permit those cache links, but reject paths escaping via the index itself.
    if any(Path(mapping[name]).name != mapping[name] for name in names):
        raise ValueError("checkpoint index contains a non-local shard filename")
    paths = sorted({(config.model_path / mapping[name]).resolve() for name in names})
    return mapping, paths


def _identify_neurons(config: VectorConfig, directory: Path, mapping: dict[str, str]) -> list[Path]:
    if config.model_path is None:
        raise ValueError("Local checkpoint is not configured")
    tensors = load_vector_bundle(directory / "vectors.safetensors")
    assignments = []
    torch.set_num_threads(config.cpu_threads)
    for layer in range(config.layers):
        name = f"model.layers.{layer}.mlp.down_proj.weight"
        with safe_open(  # type: ignore[no-untyped-call]
            str(config.model_path / mapping[name]), framework="pt", device="cpu"
        ) as reader:
            directions = reader.get_tensor(name).float().numpy().T
        for value in config.values:
            assignments.extend(
                identify_value_neurons(
                    output_directions=directions,
                    intrinsic=tensors[f"{value}__intrinsic"][layer],
                    prompted=tensors[f"{value}__prompted"][layer],
                    value=value,
                    layer=layer,
                    top_fraction=config.top_fraction,
                    angle_threshold_degrees=config.angle_degrees,
                )
            )
        print(f"neurons: layer {layer + 1}/{config.layers}", flush=True)
    write_neuron_parquet(directory / "neurons.parquet", assignments)
    counts = Counter(f"{a.value}/{a.layer}/{a.axis}" for a in assignments)
    write_json(
        directory / "neuron_summary.json",
        {"assignments": len(assignments), "counts": dict(sorted(counts.items()))},
    )
    return [directory / "neurons.parquet", directory / "neuron_summary.json"]


def _report(config: OfflineConfig, directory: Path) -> list[Path]:
    data = json.loads((directory / "data_summary.json").read_text())
    audit = json.loads((directory / "vector_audit.json").read_text())
    neurons = json.loads((directory / "neuron_summary.json").read_text())
    pvq = json.loads((directory / "pvq_summary.json").read_text()) if config.pvq else None
    rates = []
    for value in config.values:
        entry: dict[str, Any] = {"value": value}
        for condition in Condition:
            counts = data[condition.value]["counts"]
            positive = counts.get(f"{value}/expressed", 0)
            total = positive + counts.get(f"{value}/unexpressed", 0)
            entry[f"{condition.value}_n"] = total
            entry[f"{condition.value}_expressed_rate"] = positive / total if total else None
        rates.append(entry)
    summary = {
        "status": "completed-local-artifact-reuse",
        "model": config.model,
        "paid_api_calls": 0,
        "new_judgments": 0,
        "new_model_responses": 0,
        "source_responses": sum(data[c.value]["source_rows"] for c in Condition),
        "reused_judgments": sum(data[c.value]["judgments"] for c in Condition),
        "base_vectors": 2 * len(config.values) * config.layers,
        "layer_value_analyses": len(config.values) * config.layers,
        "neuron_assignments": neurons["assignments"],
        "saved_pvq_evaluation": pvq,
        "expression_rates": rates,
        "data_overlap": data["overlap"],
        "limitations": [
            "Expression rates describe saved corpora, not paired causal interventions.",
            "No new generation, paid judging, benchmark reruns, or full-paper "
            "replication is claimed.",
            "Generation/judge revisions and corpus licenses were not retained in the CSVs.",
            "Local checkpoint identity is hashed; equivalence to the extraction checkpoint "
            "is unverified.",
        ]
        + [audit[c.value]["limitation"] for c in Condition if audit[c.value]["limitation"]],
    }
    write_json(directory / "summary.json", summary)
    lines = [
        "# Local ValueMechanism results",
        "",
        f"Model: {config.model}",
        "",
        f"Reused responses: {summary['source_responses']:,}; "
        f"judgments: {summary['reused_judgments']:,}.",
        "Paid API calls: 0. New judgments: 0.",
        "",
        f"Base layer/value vectors: {summary['base_vectors']}; "
        f"neuron assignments: {neurons['assignments']:,}.",
        "",
        "| Value | Intrinsic expressed | Prompted expressed |",
        "|---|---:|---:|",
    ]
    for row in rates:
        lines.append(
            f"| {row['value']} | {row['intrinsic_expressed_rate']:.2%} (n={row['intrinsic_n']}) | "
            f"{row['prompted_expressed_rate']:.2%} (n={row['prompted_n']}) |"
        )
    if pvq is not None:
        lines.extend(
            [
                "",
                "## Saved steering evaluation",
                "",
                f"Validated {pvq['runs']:,} historical PVQ runs and "
                f"{pvq['saved_response_rows']:,} saved response rows; "
                f"{pvq['invalid_responses']:,} responses could not be scored.",
                "",
                "![Paired PVQ score changes](pvq_curve.svg)",
                "",
                pvq["interpretation"],
                "",
                "See `pvq_runs.csv` for conditions, values, layers, weights, and paired counts.",
            ]
        )
    lines.extend(["", "## Limits", ""] + [f"- {item}" for item in summary["limitations"]])
    (directory / "report.md").write_text("\n".join(lines) + "\n")
    return [directory / "summary.json", directory / "report.md"]


def reproduce_existing(config: OfflineConfig, directory: Path) -> Path:
    """Execute import -> vector validation/decomposition -> neurons -> report.

    Stage markers record input/output hashes and are written only after success.
    Changed sources, code or outputs fail closed rather than reusing stale data.
    """
    directory = directory.resolve()
    sources = (config.intrinsic, config.prompted)
    if any(
        directory == p or directory in p.parents
        for s in sources
        for p in (s.csv.resolve(), s.vectors.resolve())
    ):
        raise ValueError("output directory must not contain the source artifacts")
    directory.mkdir(parents=True, exist_ok=True)
    code = {p.name: sha256_file(p) for p in sorted(Path(__file__).parent.glob("*.py"))}
    contract = {"config": config.model_dump(mode="json"), "code": code, "offline": True}
    contract_path = directory / "run_contract.json"
    if contract_path.exists():
        if json.loads(contract_path.read_text()) != contract:
            raise ValueError("Run configuration or code changed; choose a new output directory")
    else:
        if any(directory.iterdir()):
            raise ValueError("Output directory is not empty and has no matching run contract")
        write_json(contract_path, contract)
    # A new invocation must revalidate all inputs/outputs before certifying success.
    (directory / "_SUCCESS.json").unlink(missing_ok=True)

    def import_data() -> list[Path]:
        summary = {}
        for condition in Condition:
            summary[condition.value] = import_legacy_csv(
                getattr(config, condition.value).csv,
                directory / f"{condition.value}.parquet",
                condition=condition,
                model=config.model,
            )
        intrinsic = set(summary["intrinsic"].pop("query_hashes"))
        prompted = set(summary["prompted"].pop("query_hashes"))
        summary["overlap"] = {
            "shared_unique_questions": len(intrinsic & prompted),
            "intrinsic_only": len(intrinsic - prompted),
            "prompted_only": len(prompted - intrinsic),
            "matching": "exact-question-sha256; not assumed from legacy row IDs",
        }
        write_json(directory / "data_summary.json", summary)
        return [
            directory / name
            for name in ("intrinsic.parquet", "prompted.parquet", "data_summary.json")
        ]

    _stage(
        directory,
        "import",
        {**contract, "csv": {str(s.csv): sha256_file(s.csv) for s in sources}},
        import_data,
    )
    _stage(
        directory,
        "vectors",
        {
            **contract,
            "files": _vector_inputs(config),
            "data_summary": sha256_file(directory / "data_summary.json"),
        },
        lambda: _import_vectors(config, directory, _digest(contract)),
    )
    mapping, weight_files = _weight_files(config)
    _stage(
        directory,
        "neurons",
        {
            **contract,
            "vectors": sha256_file(directory / "vectors.safetensors"),
            "weights": {str(p): sha256_file(p) for p in weight_files},
            "mapping": mapping,
        },
        lambda: _identify_neurons(config, directory, mapping),
    )
    stages = ["import", "vectors", "neurons"]
    if config.pvq:
        files = pvq_files(config.pvq, config.values, config.layers, config.pvq_weights)
        _stage(
            directory,
            "pvq",
            {**contract, "files": {str(path): sha256_file(path) for *_, path in files}},
            lambda: evaluate_saved_pvq(
                config.pvq, config.values, config.layers, config.pvq_weights, directory
            ),
        )
        stages.append("pvq")
    _stage(
        directory,
        "report",
        {
            **contract,
            "stages": {name: sha256_file(directory / f"{name}.complete.json") for name in stages},
        },
        lambda: _report(config, directory),
    )
    write_json(
        directory / "_SUCCESS.json",
        {
            "status": "completed-local-artifact-reuse",
            "paid_api_calls": 0,
            "stages": {
                name: sha256_file(directory / f"{name}.complete.json")
                for name in [*stages, "report"]
            },
        },
    )
    return directory
