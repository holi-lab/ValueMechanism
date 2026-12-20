"""Shared plumbing for the steering scripts (06-09): settings -> interventions, caching, summaries.

Settings
--------
vector settings (§4): `intrinsic`, `prompted`, `intrinsic_orthogonal` (v_int with its v_prm
component removed), `prompted_orthogonal` (v_prm with its v_int component removed). Each is added
as alpha * v at the per-value layer of models.yaml (`steering.layers.<intrinsic|prompted>`; the
orthogonalized vectors use the layer of the vector they derive from, as in the original runs).

neuron settings (§5.1): `neuron_shared`, `neuron_intrinsic_unique`, `neuron_prompted_unique`.
As in the original runs (`projection_intervention`, scope "before"), neurons of ALL layers
0..L are projected onto the value plane of the neuron layer L, one global top-15% norm threshold
is applied, neurons within 30 deg of the group's axis are kept, and each selected neuron's
activation is scaled by beta at its own layer (0 = ablation).
"""

from __future__ import annotations

import fcntl
import json
import math
from collections import defaultdict
from collections.abc import Callable, Iterable, Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from ..constants import NEURON_GROUPS
from ..utils import (  # noqa: F401
    fingerprint,
    parse_jsonl,
    read_jsonl,
    sha256,
    write_json,
    write_jsonl,  # (re-exported)
)

VECTOR_SETTINGS: tuple[str, ...] = (
    "intrinsic",
    "prompted",
    "intrinsic_orthogonal",
    "prompted_orthogonal",
)
NEURON_SETTINGS: tuple[str, ...] = tuple(f"neuron_{g}" for g in NEURON_GROUPS)

# --------------------------------------------------------------------------------------------
# Config helpers
# --------------------------------------------------------------------------------------------


def vector_layer(cfg: dict[str, Any], value: str, setting: str) -> int:
    """Per-value steering layer; *_orthogonal settings reuse their source vector's layer."""
    cond = "intrinsic" if setting.startswith("intrinsic") else "prompted"
    return int(cfg["steering"]["layers"][cond][value])


def neuron_layer(
    cfg: dict[str, Any],
    value: str,
    group: str | None = None,
    mode: str | None = None,
    benchmark: str | None = None,
) -> int:
    """Neuron (projection) layer from models.yaml `neurons.layers` (int or {value: layer}).

    Shared by scripts 07-09. `neurons.layer_overrides` ("<benchmark>/<Value>/<group>/<mode>":
    layer, benchmark in {pvq, freeform, value_portrait, dilemmas}; `pvq` = the PVQ questionnaire)
    takes precedence for that exact cell. `mode` is "amplify" or "ablate" (see `neuron_mode`)."""
    over = (cfg.get("neurons") or {}).get("layer_overrides") or {}
    if f"{benchmark}/{value}/{group}/{mode}" in over:
        return int(over[f"{benchmark}/{value}/{group}/{mode}"])
    layers = (cfg.get("neurons") or {}).get("layers")
    if layers is None:
        raise KeyError(
            f"models.yaml has no neurons.layers for {cfg.get('key')!r}: pass --neuron_layer"
        )
    return int(layers) if isinstance(layers, int) else int(layers[value])


def neuron_mode(beta: float) -> str:
    """Intervention mode of a neuron scale: 0 ablates, anything else amplifies."""
    return "ablate" if float(beta) == 0.0 else "amplify"


def setting_vector(vectors: dict[str, dict[str, Any]], value: str, setting: str) -> Any:
    """[n_layers, d] direction for a vector setting (raw, unnormalized)."""
    from ..vectors import steering_directions

    v = vectors[value]
    return steering_directions(v["intrinsic"], v["prompted"])[setting]


def select_neurons(
    model: Any,
    vectors: dict[str, dict[str, Any]],
    value: str,
    proj_layer: int,
    top_frac: float = 0.15,
    max_angle_deg: float = 30.0,
) -> dict[str, list[tuple[int, Any]]]:
    """{group: [(layer, idx), ...]} over layers 0..proj_layer (see module docstring)."""
    from ..neurons import identify_value_neurons_upto

    v = vectors[value]
    return identify_value_neurons_upto(
        model,
        proj_layer,
        v["intrinsic"][proj_layer],
        v["prompted"][proj_layer],
        top_frac,
        max_angle_deg,
    )


def neuron_fingerprint(sel: dict[str, list[tuple[int, Any]]]) -> str:
    return fingerprint(
        {g: [(layer_id, [int(i) for i in idx]) for layer_id, idx in v] for g, v in sel.items()}
    )


@contextmanager
def intervention(
    model: Any,
    cfg: dict[str, Any],
    vectors: dict[str, dict[str, Any]] | None,
    value: str,
    setting: str,
    coef: float | None = None,
    beta: float | None = None,
    layer: int | None = None,
    neurons: dict[str, list[tuple[int, Any]]] | None = None,
) -> Iterator[dict[str, Any]]:
    """Apply one setting for one target value; yields a description dict (part of the cache key).
    `setting == "base"` applies nothing. For neuron settings pass `neurons` (from
    `select_neurons`) to avoid recomputing the selection."""
    from ..steering import add_vector, multi_intervention

    if setting == "base":
        yield {"setting": "base"}
        return
    if setting in VECTOR_SETTINGS:
        if vectors is None:
            raise ValueError("Vector steering requires vectors")
        layer = vector_layer(cfg, value, setting) if layer is None else layer
        coef = float(cfg["steering"]["coef"]) if coef is None else coef
        with add_vector(model, layer, setting_vector(vectors, value, setting)[layer], coef):
            yield {"setting": setting, "layer": layer, "coef": coef}
        return
    if setting in NEURON_SETTINGS:
        group = setting[len("neuron_") :]
        beta = float(cfg["neurons"]["beta"]) if beta is None else beta
        layer = neuron_layer(cfg, value, group, neuron_mode(beta)) if layer is None else layer
        if neurons is None:
            if vectors is None:
                raise ValueError("Neuron selection requires vectors")
            neurons = select_neurons(model, vectors, value, layer)
        pairs = neurons[group]
        with multi_intervention(model, neurons=[(layer_id, idx, beta) for layer_id, idx in pairs]):
            yield {
                "setting": setting,
                "proj_layer": layer,
                "beta": beta,
                "n_neurons": int(sum(len(i) for _, i in pairs)),
                "neurons_fp": neuron_fingerprint(neurons),
            }
        return
    raise ValueError(f"unknown setting {setting!r}")


def load_run(
    model_name: str, vectors_path: str | Path | None, dtype: str = "bfloat16"
) -> tuple[Any, Any, dict[str, Any], dict[str, dict[str, Any]] | None]:
    """(model, tokenizer, models.yaml entry + `vectors_sha`, vectors)."""
    from ..models import load_model, load_model_config
    from ..vectors import load_vectors_with_digest

    try:
        cfg = load_model_config(model_name)
    except KeyError:
        cfg = {"key": model_name.split("/")[-1], "hf_id": model_name}
    model, tok = load_model(cfg.get("hf_id", model_name), dtype=dtype)
    vectors = None
    if vectors_path and Path(vectors_path).exists():
        vectors, digest = load_vectors_with_digest(vectors_path)
        cfg["vectors_sha"] = digest[:16]
    return model, tok, cfg, vectors


# --------------------------------------------------------------------------------------------
# Caching keyed by a fingerprint of the full run configuration
# --------------------------------------------------------------------------------------------


@contextmanager
def _path_lock(path: Path) -> Iterator[None]:
    """Serialize read/compute/commit for each cache or manifest across workers."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.with_suffix(path.suffix + ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def _load_keyed(path: Path, fp: str) -> list[dict[str, Any]] | None:
    """Rows of `path` if its sidecar `<path>.key` records fingerprint `fp` AND the sha256 of the
    current data bytes (so a data file replaced after its key was written is never trusted)."""
    side = path.with_suffix(path.suffix + ".key")
    if not (path.exists() and side.exists()):
        return None
    try:
        meta = json.loads(side.read_text())
    except json.JSONDecodeError:  # pre-release plain-text sidecar
        return None
    data = path.read_bytes()
    if not isinstance(meta, dict) or meta.get("key") != fp or meta.get("sha256") != sha256(data):
        return None
    return parse_jsonl(data)


def _save_keyed(path: Path, rows: Sequence[dict[str, Any]], fp: str) -> None:
    """Write the data, then (atomically) the sidecar with the key and the data's sha256."""
    write_jsonl(path, rows)
    write_json(path.with_suffix(path.suffix + ".key"), {"key": fp, "sha256": sha256(path)})


def cached(
    path: str | Path, fn: Callable[[], list[dict[str, Any]]], key: Any, overwrite: bool = False
) -> list[dict[str, Any]]:
    """Rows from `path` if its sidecar `<path>.key` certifies fingerprint(key) for the current
    file contents; otherwise compute with `fn`, save, and record the fingerprint. `key` must cover
    everything that determines the rows (model, vectors, setting, generation parameters, the
    exact prompts / item ids)."""
    path = Path(path)
    fp = fingerprint(key)
    with _path_lock(path):
        if not overwrite and (rows := _load_keyed(path, fp)) is not None:
            return rows
        rows = fn()
        _save_keyed(path, rows, fp)
        return rows


def judged(
    path: str | Path,
    rows: Sequence[dict[str, Any]],
    judge: Callable[[list[dict[str, Any]]], list[dict[str, Any]]],
    key: Any,
    id_keys: Sequence[str],
    ok: Callable[[dict[str, Any]], bool],
    *,
    overwrite: bool = False,
) -> list[dict[str, Any]]:
    """Judge `rows`, reusing previous successful judgments stored at `path` (same fingerprint);
    failed judgments are never reused, so a rerun retries exactly those rows."""
    path = Path(path)
    fp = fingerprint({"config": key, "inputs": rows})
    with _path_lock(path):
        saved = [] if overwrite else (_load_keyed(path, fp) or [])
        prev = {tuple(r[k] for k in id_keys): r for r in saved if ok(r)}
        todo = [r for r in rows if tuple(r[k] for k in id_keys) not in prev]
        new = {tuple(r[k] for k in id_keys): r for r in (judge(todo) if todo else [])}
        found = [
            prev.get(tuple(r[k] for k in id_keys)) or new.get(tuple(r[k] for k in id_keys))
            for r in rows
        ]
        out = [r for r in found if r is not None]
        _save_keyed(path, out, fp)
        return out


def update_manifest(
    out: str | Path,
    key: Any,
    values: Sequence[str],
    item_ids: dict[str, list[str]],
    settings: dict[str, str],
) -> None:
    """Record in <out>/manifest.json which values, items and setting directories (name -> dir)
    belong to the current run. Settings from earlier runs with the same `key` (model, vectors,
    items, ...) are kept; any other key starts a new manifest. Scripts 11-12 read only these."""
    path = Path(out) / "manifest.json"
    fp = fingerprint(key)
    with _path_lock(path):
        old = json.loads(path.read_text()) if path.exists() else {}
        prev = old.get("settings", {}) if old.get("fingerprint") == fp else {}
        write_json(
            path,
            {
                "fingerprint": fp,
                "values": list(values),
                "item_ids": item_ids,
                "settings": {**prev, **settings},
            },
        )


def invalidate_manifest(out: str | Path, key: Any) -> None:
    """Remove <out>/manifest.json if it belongs to another run key. Call before (re)writing any
    file of a new run, so an interrupted run never leaves an old manifest over new files."""
    path = Path(out) / "manifest.json"
    with _path_lock(path):
        if path.exists() and json.loads(path.read_text()).get("fingerprint") != fingerprint(key):
            path.unlink()


def read_manifest(out: str | Path) -> dict[str, Any]:
    path = Path(out) / "manifest.json"
    try:
        parsed_data: dict[str, Any] = json.loads(path.read_text())
        return parsed_data
    except FileNotFoundError:
        raise SystemExit(
            f"{path} not found: rerun script 08 (or 11 generate), which writes it"
        ) from None


def check_ids(rows: Sequence[dict[str, Any]], expected: Sequence[str], what: str) -> None:
    """Abort unless the ids of `rows` are exactly the manifest's `expected` ids, each once."""
    ids = [str(r["id"]) for r in rows]
    if len(ids) != len(set(ids)) or set(ids) != {str(i) for i in expected}:
        raise SystemExit(
            f"{what}: item ids do not match manifest.json ({len(ids)} rows, "
            f"{len(expected)} expected): rerun the generating script"
        )


# --------------------------------------------------------------------------------------------
# Summaries
# --------------------------------------------------------------------------------------------


def coverage(
    rows: Sequence[dict[str, Any]], expected: int, score_key: str = "score", what: str = ""
) -> dict[str, int]:
    """{expected, valid}; raises if nothing could be scored (never report an empty mean)."""
    valid = sum(r.get(score_key) is not None for r in rows)
    if expected and valid == 0:
        raise RuntimeError(f"zero coverage for {what}: 0/{expected} rows scored")
    return {"expected": expected, "valid": valid}


def delta_table(
    steered: dict[str, dict[tuple[str, ...], float]],
    base: dict[tuple[str, ...], float],
    languages: Iterable[str],
) -> dict[str, dict[str, float]]:
    """{setting: {lang: mean over values of (steered - base), 'avg': mean over languages}}.

    `steered[setting]` and `base` map (value, language) -> mean score (Table 1 / 9 / 10)."""
    out: dict[str, dict[str, float]] = {}
    for setting, scores in steered.items():
        per_lang: dict[str, list[float]] = defaultdict(list)
        for (value, lang), s in scores.items():
            if (value, lang) in base:
                per_lang[lang].append(s - base[(value, lang)])
        row = {lang: sum(v) / len(v) for lang in languages if (v := per_lang.get(lang))}
        if row:
            row["avg"] = sum(row.values()) / len(row)
        out[setting] = row
    return out


def absolute_table(
    steered: dict[str, dict[tuple[str, ...], float]],
    base: dict[tuple[str, ...], float],
    languages: Iterable[str],
) -> dict[str, dict[str, float]]:
    """Absolute macro means over the SAME (value, language) cells: a `base` row plus one row per
    setting (e.g. Fig. 7 bars)."""
    langs = list(languages)
    cells = set(base).intersection(*steered.values()) if steered else set()
    out = {"base": _macro({k: base[k] for k in cells}, langs)}
    for setting, scores in steered.items():
        out[setting] = _macro({k: v for k, v in scores.items() if k in cells}, langs)
    return out


def _macro(scores: dict[tuple[str, ...], float], langs: list[str]) -> dict[str, float]:
    per: dict[str, list[float]] = defaultdict(list)
    for (_, lang), s in scores.items():
        per[lang].append(s)
    row = {
        language: sum(per[language]) / len(per[language]) for language in langs if per.get(language)
    }
    if row:
        row["avg"] = sum(row.values()) / len(row)
    return row


def baseline_effect_points(
    steered: dict[tuple[str, ...], float], base: dict[tuple[str, ...], float]
) -> list[dict[str, Any]]:
    """App. F.5 data points: per value, baseline and delta averaged over languages
    (the unit of the original `combine_baseline_delta.py`)."""
    by_value: dict[str, list[tuple[float, float]]] = defaultdict(list)
    for (value, lang), s in steered.items():
        if (value, lang) in base:
            by_value[value].append((base[(value, lang)], s - base[(value, lang)]))
    return [
        {
            "value": v,
            "baseline": sum(b for b, _ in xs) / len(xs),
            "delta": sum(d for _, d in xs) / len(xs),
        }
        for v, xs in sorted(by_value.items())
    ]


def pearson(points: Sequence[dict[str, float]]) -> dict[str, float]:
    """Pearson r (and two-sided p) between baseline and delta; pool points across models and
    values per mechanism to reproduce App. F.5."""
    xs = [p["baseline"] for p in points if not math.isnan(p["baseline"])]
    ys = [p["delta"] for p in points if not math.isnan(p["baseline"])]
    if len(xs) < 3:
        return {"n": len(xs), "r": float("nan"), "p": float("nan")}
    from scipy.stats import pearsonr

    r, p = pearsonr(xs, ys)
    return {"n": len(xs), "r": float(r), "p": float(p)}


def format_table(
    table: dict[str, dict[str, float]], columns: Iterable[str], signed: bool = True
) -> str:
    cols = list(columns) + ["avg"]
    fmt = "{:+8.2f}" if signed else "{:8.2f}"
    lines = ["setting".ljust(34) + "".join(c.rjust(8) for c in cols)]
    for setting, row in table.items():
        lines.append(
            setting.ljust(34) + "".join((fmt.format(row[c]) if c in row else " " * 8) for c in cols)
        )
    return "\n".join(lines)
