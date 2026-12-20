"""Independent, fail-closed reuse stages for incomplete multi-model archives.

Missing judgments stay missing. Aggregate statistics are never expanded into
individual labels. A partial archive cannot receive a full-success marker.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator

from .constants import SCHWARTZ_VALUES
from .legacy import import_legacy_csv, recognize_template
from .offline import (
    VectorConfig,
    VectorSource,
    _digest,
    _identify_neurons,
    _import_vectors,
    _load_legacy,
    _stage,
    _tensor_array,
    _vector_inputs,
    _vector_paths,
    _weight_files,
)
from .records import Condition, ValueRecord
from .saved_evaluations import (
    BaselineMode,
    evaluate_saved_pvq,
    pvq_input_files,
    validate_pvq_weights,
)
from .storage import save_vector_bundle, sha256_file, write_json, write_records_parquet


class ReuseSource(BaseModel):
    model_config = ConfigDict(extra="forbid")
    csvs: tuple[Path, ...] = ()
    raw_jsonls: tuple[Path, ...] = ()
    vectors: Path | None = None
    statistics: Path | None = None


class ReuseModel(BaseModel):
    model_config = ConfigDict(extra="forbid")
    model: str
    layers: int = Field(gt=0)
    model_path: Path | None = None
    intrinsic: ReuseSource = Field(default_factory=ReuseSource)
    prompted: ReuseSource = Field(default_factory=ReuseSource)
    pvq: dict[Condition, Path] = Field(default_factory=dict)
    pvq_suffix: str = "_projL_0_q_0p98_non_system.json"
    pvq_weights: tuple[float, ...] = tuple(-10.0 + index * 0.5 for index in range(41))
    pvq_baseline_mode: BaselineMode = "layer_zero"
    notes: tuple[str, ...] = ()
    # A condition/provenance conflict blocks paired vector/neuron analysis.
    pair_blocker: str | None = None
    cpu_threads: int = Field(default=4, gt=0)

    @field_validator("pvq_weights")
    @classmethod
    def finite_unique_weights(cls, weights: tuple[float, ...]) -> tuple[float, ...]:
        return validate_pvq_weights(weights)


class ReuseBatch(BaseModel):
    model_config = ConfigDict(extra="forbid")
    models: dict[str, ReuseModel]

    @field_validator("models")
    @classmethod
    def safe_names(cls, models: dict[str, ReuseModel]) -> dict[str, ReuseModel]:
        if not models or any(
            not key
            or any(c not in "abcdefghijklmnopqrstuvwxyz0123456789-." for c in key)
            or key in {".", ".."}
            for key in models
        ):
            raise ValueError("model keys must be nonempty safe directory names")
        return models

    @classmethod
    def from_file(cls, path: Path) -> ReuseBatch:
        payload = yaml.safe_load(path.read_text())
        base = (path.parent / payload.pop("base_dir", ".")).resolve()
        batch = cls.model_validate(payload)
        for config in batch.models.values():
            if config.model_path is not None:
                config.model_path = (base / config.model_path).resolve()
            config.pvq = {c: (base / p).resolve() for c, p in config.pvq.items()}
            for source in (config.intrinsic, config.prompted):
                source.csvs = tuple((base / p).resolve() for p in source.csvs)
                source.raw_jsonls = tuple((base / p).resolve() for p in source.raw_jsonls)
                for name in ("vectors", "statistics"):
                    if (p := getattr(source, name)) is not None:
                        setattr(source, name, (base / p).resolve())
        return batch


def raw_records(
    path: Path, *, condition: Condition, model: str, digest: str, summary: dict[str, Any]
) -> Iterator[ValueRecord]:
    counts: Counter[str] = Counter()
    source_rows = responses = 0
    with path.open() as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            prompt = row.get("system_prompt_used") or ""
            if prompt in {"N/A", "none"}:
                prompt = ""
            observed = Condition.PROMPTED if prompt.strip() else Condition.INTRINSIC
            if observed != condition:
                continue
            question = row["question"]
            generated = row["responses"]
            if not isinstance(question, str) or not question.strip() or not generated:
                raise ValueError(f"Missing raw question/response: {path}:{line_number}")
            if not isinstance(generated, list) or any(
                not isinstance(response, str) or not response.strip() for response in generated
            ):
                raise ValueError(f"Invalid raw response list: {path}:{line_number}")
            values = (row["value_generated_for"],) if prompt else SCHWARTZ_VALUES
            source_rows += 1
            for index, response in enumerate(generated):
                responses += 1
                for value in values:
                    counts[value] += 1
                    yield ValueRecord(
                        source_id=f"{digest}:{line_number}:{index}",
                        source="author-local",
                        provenance=f"sha256:{digest};jsonl-row:{line_number}",
                        license="unrecorded-source-terms-local-only",
                        value=value,
                        language="und",
                        condition=condition,
                        prompt_template_id=recognize_template(prompt, value) if prompt else None,
                        question=question,
                        system_prompt=prompt,
                        response=response,
                        generation_model=model,
                        seed=None,
                        metadata={
                            "legacy_id": str(row["id"]),
                            "redistribution": "local-only",
                            "judge_provenance": "missing; not inferred from aggregate statistics",
                            "query_sha256": hashlib.sha256(question.encode()).hexdigest(),
                        },
                    )
    if not source_rows:
        raise ValueError(f"No {condition} responses in {path}")
    summary.update(
        source_rows=source_rows,
        responses=responses,
        records=sum(counts.values()),
        judgments=0,
        counts=dict(counts),
        source_sha256=digest,
    )


def _import_data(config: ReuseModel, directory: Path) -> list[Path]:
    if not any(s.csvs or s.raw_jsonls for s in (config.intrinsic, config.prompted)):
        raise ValueError("Original responses and individual judgments not found")
    outputs: list[Path] = []
    summary: dict[str, Any] = {}
    for condition in Condition:
        source = getattr(config, condition.value)
        counts: Counter[str] = Counter()
        entries = []
        for kind, paths in (("labeled", source.csvs), ("unlabeled", source.raw_jsonls)):
            for index, path in enumerate(paths):
                output = directory / f"{condition.value}.{kind}.{index}.parquet"
                if kind == "labeled":
                    entry = import_legacy_csv(path, output, condition=condition, model=config.model)
                    entry.pop("query_hashes")
                    counts.update(entry["counts"])
                else:
                    digest = sha256_file(path)
                    entry = {}
                    write_records_parquet(
                        output,
                        raw_records(
                            path,
                            condition=condition,
                            model=config.model,
                            digest=digest,
                            summary=entry,
                        ),
                    )
                    if digest != sha256_file(path):
                        raise ValueError(f"Raw source changed during import: {path}")
                entry.update(path=str(path), kind=kind)
                entries.append(entry)
                outputs.append(output)
        missing = [
            v
            for v in SCHWARTZ_VALUES
            if not sum(counts.get(f"{v}/{p}", 0) for p in ("expressed", "unexpressed"))
        ]
        summary[condition.value] = {
            "files": entries,
            "counts": dict(counts),
            "values_without_saved_labels": missing,
            "judgments": sum(counts.values()),
            "labeled_source_rows": sum(e["source_rows"] for e in entries if e["kind"] == "labeled"),
            "unlabeled_source_rows": sum(
                e["source_rows"] for e in entries if e["kind"] == "unlabeled"
            ),
        }
    summary["interpretation"] = (
        "Labeled and unlabeled sources are separate archives, not summed as unique responses. "
        "Rows and historical duplicates are preserved; no cross-model label transfer."
    )
    write_json(directory / "data_summary.json", summary)
    return [*outputs, directory / "data_summary.json"]


def _input_paths(config: ReuseModel) -> list[Path]:
    paths = list(config.pvq.values())
    if config.model_path is not None:
        paths.append(config.model_path)
    for source in (config.intrinsic, config.prompted):
        paths.extend((*source.csvs, *source.raw_jsonls))
        paths.extend(p for p in (source.vectors, source.statistics) if p is not None)
    return paths


def _single_vector_inputs(source: VectorSource, layers: int) -> dict[str, str]:
    paths = set()
    for value in SCHWARTZ_VALUES:
        for layer in range(layers):
            paths.update(_vector_paths(source, value, layer))
        if source.statistics is not None:
            paths.add(source.statistics / "final_statistics.json")
            paths.update(
                source.statistics / "vectors" / f"{value}_{p}_stats.pt"
                for p in ("positive", "negative")
            )
    return {str(p): sha256_file(p) for p in sorted(paths)}


def _import_single_vectors(
    config: ReuseModel, source: VectorSource, condition: Condition, directory: Path
) -> list[Path]:
    """Retain a valid unpaired condition without inventing a comparison axis."""
    data = json.loads((directory / "data_summary.json").read_text())
    counts = data[condition.value]["counts"]
    stats = (
        json.loads((source.statistics / "final_statistics.json").read_text())
        if source.statistics
        else None
    )
    tensors = {}
    audit: dict[str, Any] = {"paired_analysis": False, "values": {}}
    for value in SCHWARTZ_VALUES:
        arrays = []
        for layer in range(config.layers):
            candidates = [
                _tensor_array(_load_legacy(p)) for p in _vector_paths(source, value, layer)
            ]
            if any(not np.array_equal(candidates[0], a) for a in candidates[1:]):
                raise ValueError(f"Conflicting saved vectors: {condition}/{value}/{layer}")
            arrays.append(candidates[0])
        vector = np.stack(arrays)
        entry: dict[str, Any] = {"shape": list(vector.shape), "csv_counts_verified": False}
        if stats is not None:
            means = []
            for old, new in (("positive", "expressed"), ("negative", "unexpressed")):
                if counts.get(f"{value}/{new}") != stats[value][old]["count"]:
                    raise ValueError(
                        f"Saved statistics do not match CSV labels: {condition}/{value}/{new}"
                    )
                assert source.statistics is not None
                saved = _load_legacy(source.statistics / "vectors" / f"{value}_{old}_stats.pt")
                means.append(
                    np.stack(
                        [
                            _tensor_array(
                                saved["hook_resid_post"][f"layer_{i}_resid_post"][
                                    "activation_mean_prompt_based"
                                ],
                                allow_zero=True,
                            )
                            for i in range(config.layers)
                        ]
                    )
                )
            delta = means[0].astype(np.float64) - means[1].astype(np.float64)
            if not np.allclose(vector, delta, rtol=1e-5, atol=1e-6):
                raise ValueError(f"Saved vector disagrees with saved means: {condition}/{value}")
            entry.update(
                csv_counts_verified=True,
                maximum_absolute_error_vs_saved_means=float(np.max(abs(vector - delta))),
            )
        tensors[f"{value}__{condition.value}"] = vector
        audit["values"][value] = entry
    path = directory / f"{condition.value}_vectors.safetensors"
    save_vector_bundle(
        path,
        tensors,
        {
            "model": config.model,
            "model_revision": "unrecorded-in-legacy-artifacts",
            "layer_convention": "decoder_block_residual_post_zero_based",
            "config_hash": _digest(config.model_dump(mode="json")),
            "source_manifest": f"{condition.value}_vectors.complete.json",
            "origin": "local-author-artifacts; unpaired condition only",
        },
    )
    audit_path = directory / f"{condition.value}_vector_audit.json"
    write_json(audit_path, audit)
    return [path, audit_path]


def _contract(directory: Path, config: BaseModel) -> dict[str, Any]:
    contract = {
        "config": config.model_dump(mode="json"),
        "offline": True,
        "code": {p.name: sha256_file(p) for p in sorted(Path(__file__).parent.glob("*.py"))},
    }
    path = directory / "run_contract.json"
    if path.exists():
        if json.loads(path.read_text()) != contract:
            raise ValueError("Run configuration or code changed; choose a new output directory")
    else:
        directory.mkdir(parents=True, exist_ok=True)
        if any(directory.iterdir()):
            raise ValueError("Output directory is not empty and has no matching run contract")
        write_json(path, contract)
    return contract


def reuse_model(config: ReuseModel, directory: Path) -> dict[str, Any]:
    directory = directory.resolve()
    if any(
        directory == p.resolve()
        or directory in p.resolve().parents
        or p.resolve() in directory.parents
        for p in _input_paths(config)
    ):
        raise ValueError("Output and source paths must not overlap")
    contract = _contract(directory, config)
    (directory / "_SUCCESS.json").unlink(missing_ok=True)
    (directory / "_PARTIAL.json").unlink(missing_ok=True)
    stages: dict[str, dict[str, Any]] = {}

    def attempt(
        name: str, inputs: Callable[[], dict[str, Any]], produce: Callable[[], list[Path]]
    ) -> bool:
        # Corrupt outputs or changed inputs on resume are errors, not missing data.
        if (directory / f"{name}.complete.json").exists():
            _stage(directory, name, {**contract, **inputs()}, produce)
        else:
            try:
                _stage(directory, name, {**contract, **inputs()}, produce)
            except (OSError, ValueError, KeyError, TypeError) as exc:
                stages[name] = {"status": "blocked", "reason": str(exc)}
                print(f"{config.model}/{name}: blocked: {exc}", flush=True)
                return False
        stages[name] = {
            "status": "completed",
            "manifest_sha256": sha256_file(directory / f"{name}.complete.json"),
        }
        return True

    attempt(
        "import",
        lambda: {
            "files": {
                str(p): sha256_file(p)
                for s in (config.intrinsic, config.prompted)
                for p in (*s.csvs, *s.raw_jsonls)
            }
        },
        lambda: _import_data(config, directory),
    )

    vector_config = None
    if config.pair_blocker:
        stages["vectors"] = {"status": "blocked", "reason": config.pair_blocker}
    elif config.intrinsic.vectors is None or config.prompted.vectors is None:
        stages["vectors"] = {"status": "blocked", "reason": "Missing original paired base vectors"}
    else:
        vector_config = VectorConfig(
            model=config.model,
            model_path=config.model_path,
            layers=config.layers,
            cpu_threads=config.cpu_threads,
            intrinsic=VectorSource(
                vectors=config.intrinsic.vectors, statistics=config.intrinsic.statistics
            ),
            prompted=VectorSource(
                vectors=config.prompted.vectors, statistics=config.prompted.statistics
            ),
        )
        vc = vector_config
        attempt(
            "vectors",
            lambda: {"files": _vector_inputs(vc)},
            lambda: _import_vectors(vc, directory, _digest(contract), verify_csv_counts=False),
        )
    if stages["vectors"]["status"] != "completed":
        stages["neurons"] = {
            "status": "blocked",
            "reason": "Requires validated paired base vectors",
        }
        if stages["import"]["status"] == "completed":
            for condition in Condition:
                original = getattr(config, condition.value)
                if original.vectors is None or not original.csvs:
                    continue
                source = VectorSource(vectors=original.vectors, statistics=original.statistics)

                def single_inputs(source: VectorSource = source) -> dict[str, Any]:
                    return {
                        "files": _single_vector_inputs(source, config.layers),
                        "data_summary": sha256_file(directory / "data_summary.json"),
                    }

                def single_import(
                    source: VectorSource = source, condition: Condition = condition
                ) -> list[Path]:
                    return _import_single_vectors(config, source, condition, directory)

                attempt(
                    f"{condition.value}_vectors",
                    single_inputs,
                    single_import,
                )
    elif config.model_path is None:
        stages["neurons"] = {"status": "blocked", "reason": "Local model checkpoint not found"}
    else:
        assert vector_config is not None
        vc = vector_config

        def neuron_inputs() -> dict[str, Any]:
            mapping, paths = _weight_files(vc)
            return {
                "mapping": mapping,
                "weights": {str(p): sha256_file(p) for p in paths},
                "vectors": sha256_file(directory / "vectors.safetensors"),
            }

        attempt(
            "neurons", neuron_inputs, lambda: _identify_neurons(vc, directory, _weight_files(vc)[0])
        )
    if config.pvq:
        weights = config.pvq_weights
        attempt(
            "pvq",
            lambda: {
                "files": {
                    str(p): sha256_file(p)
                    for p in pvq_input_files(
                        config.pvq,
                        SCHWARTZ_VALUES,
                        config.layers,
                        weights,
                        filename_suffix=config.pvq_suffix,
                        baseline_mode=config.pvq_baseline_mode,
                    )
                }
            },
            lambda: evaluate_saved_pvq(
                config.pvq,
                SCHWARTZ_VALUES,
                config.layers,
                weights,
                directory,
                filename_suffix=config.pvq_suffix,
                baseline_mode=config.pvq_baseline_mode,
            ),
        )
    else:
        stages["pvq"] = {"status": "blocked", "reason": "Saved PVQ sweep not found"}

    data = (
        json.loads((directory / "data_summary.json").read_text())
        if stages["import"]["status"] == "completed"
        else {}
    )
    missing = {
        c.value: data.get(c.value, {}).get("values_without_saved_labels", list(SCHWARTZ_VALUES))
        for c in Condition
    }
    complete = (
        all(s["status"] == "completed" for s in stages.values())
        and not any(missing.values())
        and not config.notes
    )
    summary = {
        "model": config.model,
        "status": "completed-local-artifact-reuse" if complete else "partial-local-artifact-reuse",
        "paid_api_calls": 0,
        "new_generations": 0,
        "stages": stages,
        "values_without_saved_labels": missing,
        "notes": list(config.notes),
        "reused_judgments": sum(data.get(c.value, {}).get("judgments", 0) for c in Condition),
        "limitations": [
            "Missing labels remain null; aggregate class counts are not individual judgments.",
            "Original extraction/checkpoint revisions and sample membership are unverified.",
            "Saved PVQ attribution follows author directories, not historical vector hashes.",
            "This is available-artifact reuse, not full-paper or fresh experiment reproduction.",
        ],
    }
    for stage, filename in (("neurons", "neuron_summary.json"), ("pvq", "pvq_summary.json")):
        if stages[stage]["status"] == "completed":
            result = json.loads((directory / filename).read_text())
            summary[stage] = {k: v for k, v in result.items() if k not in {"counts", "curves"}}
    write_json(directory / "summary.json", summary)
    lines = [
        f"# {config.model}: offline artifact reuse",
        "",
        f"Status: {summary['status']}. Paid API calls: 0.",
        "",
        "| Stage | Status | Detail |",
        "|---|---|---|",
    ]
    lines.extend(
        f"| {name} | {s['status']} | {s.get('reason', 'validated output manifest')} |"
        for name, s in stages.items()
    )
    lines.extend(
        [
            "",
            f"Reused individual judgments: {summary['reused_judgments']:,}.",
            "",
            "Missing individual label coverage: " + json.dumps(missing),
            "",
        ]
    )
    if "pvq" in summary:
        lines.extend(
            [
                f"Validated saved PVQ runs: {summary['pvq']['runs']:,}.",
                "",
                "![Saved PVQ](pvq_curve.svg)",
                "",
            ]
        )
    lines.extend(
        ["## Limitations", "", *[f"- {s}" for s in [*config.notes, *summary["limitations"]]]]
    )
    (directory / "report.md").write_text("\n".join(lines) + "\n")
    write_json(
        directory / ("_SUCCESS.json" if complete else "_PARTIAL.json"),
        {
            "status": summary["status"],
            "paid_api_calls": 0,
            "summary_sha256": sha256_file(directory / "summary.json"),
            "stages": stages,
        },
    )
    return summary


def reproduce_models(batch: ReuseBatch, directory: Path) -> Path:
    directory = directory.resolve()
    for config in batch.models.values():
        if any(
            directory == p.resolve()
            or directory in p.resolve().parents
            or p.resolve() in directory.parents
            for p in _input_paths(config)
        ):
            raise ValueError("Output and source paths must not overlap")
    _contract(directory, batch)
    results = {}
    for name, config in batch.models.items():
        print(f"\n{config.model}: local artifact reuse", flush=True)
        results[name] = reuse_model(config, directory / name)
    write_json(directory / "summary.json", {"paid_api_calls": 0, "models": results})
    lines = [
        "# Multi-model offline reuse",
        "",
        "Paid API calls: 0. No new responses or judgments.",
        "",
        "| Model | Import | Vectors | Neurons | Saved PVQ |",
        "|---|---|---|---|---|",
    ]
    for name, result in results.items():
        lines.append(
            f"| [{result['model']}]({name}/report.md) | "
            + " | ".join(
                result["stages"][s]["status"] for s in ("import", "vectors", "neurons", "pvq")
            )
            + " |"
        )
    lines.extend(
        [
            "",
            "Completed stages do not imply full label coverage. See each model's report "
            "for missing data and provenance limitations.",
        ]
    )
    (directory / "report.md").write_text("\n".join(lines) + "\n")
    return directory
