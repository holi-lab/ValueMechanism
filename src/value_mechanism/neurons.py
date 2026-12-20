"""MLP output-weight projection and paper-defined neuron classification."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any, cast

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch

from .constants import NEURON_GROUPS, NEURON_MAX_ANGLE_DEG, NEURON_TOP_FRAC
from .models import get_down_proj
from .vectors import FloatArray, shared_unique_axes


@dataclass(frozen=True)
class NeuronAssignment:
    value: str
    layer: int
    index: int
    score: float
    angle_degrees: float
    axis: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def orthonormal_span(left: FloatArray, right: FloatArray, *, eps: float = 1e-10) -> FloatArray:
    basis = span_basis(torch.as_tensor(left), torch.as_tensor(right), rtol=eps)
    return cast(FloatArray, basis.numpy())


def project_output_directions(
    output_directions: FloatArray,
    intrinsic: FloatArray,
    prompted: FloatArray,
) -> tuple[FloatArray, FloatArray]:
    """Project ``[d_mlp, d_model]`` neuron output directions onto the value span."""

    directions = np.asarray(output_directions, dtype=np.float64)
    if directions.ndim != 2 or directions.shape[1] != np.asarray(intrinsic).size:
        raise ValueError("output_directions must have shape [d_mlp, d_model]")
    basis = orthonormal_span(intrinsic, prompted)
    projected = directions @ basis @ basis.T
    scores = np.linalg.norm(projected, axis=1)
    return projected, cast(FloatArray, scores)


def identify_value_neurons(
    *,
    output_directions: FloatArray,
    intrinsic: FloatArray,
    prompted: FloatArray,
    value: str,
    layer: int,
    top_fraction: float = 0.15,
    angle_threshold_degrees: float = 30.0,
) -> list[NeuronAssignment]:
    """Apply the paper's relevance filter and shared/unique angular classifier."""

    if not 0 < top_fraction <= 1:
        raise ValueError("top_fraction must be in (0, 1]")
    if not 0 < angle_threshold_degrees <= 180:
        raise ValueError("angle threshold must be in (0, 180]")
    if output_directions.ndim != 2 or output_directions.shape[1] != intrinsic.size:
        raise ValueError("output_directions must have shape [d_mlp, d_model]")
    result = classify_neurons(
        torch.as_tensor(output_directions),
        torch.as_tensor(intrinsic),
        torch.as_tensor(prompted),
        top_fraction,
        angle_threshold_degrees,
    )
    labels = {idx: group for group in NEURON_GROUPS for idx in result[group].tolist()}
    return [
        NeuronAssignment(
            value=value,
            layer=layer,
            index=i,
            axis=labels[i],
            score=float(result["score"][i]),
            angle_degrees=float(result["angle"][i].min()),
        )
        for i in result["selected"].tolist()
        if i in labels
    ]


def hf_mlp_output_directions(model: Any, layer: int) -> FloatArray:
    return cast(FloatArray, output_directions(model, layer).numpy())


def write_neuron_parquet(path: Any, assignments: list[NeuronAssignment]) -> None:
    destination = str(path)
    rows = [assignment.to_dict() for assignment in assignments]
    schema = pa.schema(
        [
            ("value", pa.string()),
            ("layer", pa.int64()),
            ("index", pa.int64()),
            ("score", pa.float64()),
            ("angle_degrees", pa.float64()),
            ("axis", pa.string()),
        ]
    )
    pq.write_table(pa.Table.from_pylist(rows, schema=schema), destination, compression="zstd")


def output_directions(model: Any, layer: int) -> torch.Tensor:
    """[d_mlp, d_model] output direction w_out_i of every MLP neuron at `layer`."""
    return get_down_proj(model, layer).weight.detach().float().cpu().T


def span_basis(v_int: torch.Tensor, v_prm: torch.Tensor, rtol: float = 1e-6) -> torch.Tensor:
    """Orthonormal basis [d, 2] (float64) of span(v_int, v_prm). Raises ValueError if d < 2 or
    the rank is < 2: a zero vector, or (nearly) collinear vectors, i.e. the ratio of the smallest
    to the largest singular value of [v_int, v_prm] (computed in float32) is <= `rtol`."""
    m = torch.stack([v_int.flatten(), v_prm.flatten()], dim=1)
    if m.shape[0] < 2:
        raise ValueError("vectors must have dimension >= 2")
    sv = torch.linalg.svdvals(m.float())
    if not sv[0] > 0 or sv[1] <= rtol * sv[0]:
        raise ValueError("v_int and v_prm do not span a 2-D plane (zero or (nearly) collinear)")
    basis: torch.Tensor = torch.linalg.qr(m.double())[0]
    return basis


def _projection_angles(p: torch.Tensor, axis_coords: torch.Tensor) -> torch.Tensor:
    denominator = p.norm(dim=1, keepdim=True) * axis_coords.norm(dim=1)
    cos = (p @ axis_coords.T) / denominator.clamp_min(1e-12)
    return torch.rad2deg(torch.arccos(cos.clamp(-1.0, 1.0))).masked_fill(
        denominator <= 1e-12, torch.inf
    )


def classify_neurons(
    w_out: torch.Tensor,
    v_int: torch.Tensor,
    v_prm: torch.Tensor,
    top_frac: float = NEURON_TOP_FRAC,
    max_angle_deg: float = NEURON_MAX_ANGLE_DEG,
) -> dict[str, torch.Tensor]:
    """Full classification from output weights `w_out` [d_mlp, d] and vectors [d].

    Returns: groups (`shared`/`intrinsic_unique`/`prompted_unique` -> sorted LongTensor of
    neuron indices), plus `score` [d_mlp] (projection norms), `selected` (top-k% indices) and
    `angle` [d_mlp, 3] (degrees to each axis in NEURON_GROUPS order; NaN if not selected).
    """
    basis = span_basis(v_int, v_prm)  # [d, 2]
    coords = w_out.double() @ basis  # p_i in basis coordinates [d_mlp, 2]
    score = coords.norm(dim=1)
    k = max(1, math.ceil(top_frac * len(score)))
    selected = torch.argsort(score, descending=True, stable=True)[:k]

    axes = shared_unique_axes(v_int.double(), v_prm.double())
    axis_coords = torch.stack([axes[g] @ basis for g in NEURON_GROUPS])  # [3, 2]
    p = coords[selected]
    ang = _projection_angles(p, axis_coords)
    best_angle, best_axis = ang.min(dim=1)

    out: dict[str, torch.Tensor] = {}
    for gi, group in enumerate(NEURON_GROUPS):
        keep = (best_axis == gi) & (best_angle < max_angle_deg)
        out[group] = torch.sort(selected[keep]).values.long()
    angle = torch.full((len(score), 3), float("nan"), dtype=torch.float64)
    angle[selected] = ang
    dtype = torch.float64 if w_out.dtype == torch.float64 else torch.float32
    out.update(score=score.to(dtype), selected=selected.long(), angle=angle.to(dtype))
    return out


def identify_layer_neurons(
    model: Any,
    layer: int,
    v_int: torch.Tensor,
    v_prm: torch.Tensor,
    top_frac: float = NEURON_TOP_FRAC,
    max_angle_deg: float = NEURON_MAX_ANGLE_DEG,
) -> dict[str, torch.Tensor]:
    """Shared / intrinsic-unique / prompted-unique neuron indices at `layer` for one value.

    `v_int`, `v_prm` are the layer-`layer` value vectors ([d_model]).
    """
    res = classify_neurons(
        output_directions(model, layer),
        v_int.float().cpu(),
        v_prm.float().cpu(),
        top_frac,
        max_angle_deg,
    )
    return {g: res[g] for g in NEURON_GROUPS}


def identify_value_neurons_upto(
    model: Any,
    proj_layer: int,
    v_int: torch.Tensor,
    v_prm: torch.Tensor,
    top_frac: float = NEURON_TOP_FRAC,
    max_angle_deg: float = NEURON_MAX_ANGLE_DEG,
    index_below_d_model: bool = True,
) -> dict[str, list[tuple[int, torch.Tensor]]]:
    """Neuron selection used for the neuron-steering runs (§5.1, Table 9; original
    `projection_intervention` with `scope: before`).

    The output weights of the MLP neurons of every layer 0..`proj_layer` are projected onto the
    plane span(v_int, v_prm) of `proj_layer` (`v_int`, `v_prm` are the layer-`proj_layer`
    vectors). The top-`top_frac` neurons by projection norm are kept with ONE global threshold
    over all those layers (np.quantile(r, 1 - top_frac), r >= thr), then assigned to the axis
    whose angle is < `max_angle_deg`.

    `index_below_d_model=True` reproduces a quirk of the original runner, which dropped MLP
    neurons whose index is >= d_model (a bounds check written for residual-sized components);
    the archived runs (e.g. 2,669 shared neurons for Qwen2.5-7B Achievement, layer 14) used it.

    Returns {group: [(layer, LongTensor idx), ...]} for layers with at least one neuron.
    """
    basis = span_basis(v_int.float().cpu(), v_prm.float().cpu())  # [d, 2]
    axes = shared_unique_axes(v_int.double().cpu(), v_prm.double().cpu())
    axis_coords = torch.stack([axes[g] @ basis for g in NEURON_GROUPS])  # [3, 2]
    coords, owners = [], []
    for layer in range(proj_layer + 1):
        w = output_directions(model, layer)  # [d_mlp, d]
        coords.append(w.double() @ basis)
        owners.append(torch.full((w.shape[0],), layer, dtype=torch.long))
    coords_all, layer_of = torch.cat(coords), torch.cat(owners)
    index_of = torch.cat([torch.arange(c.shape[0]) for c in coords])
    r = coords_all.norm(dim=1)
    thr = (
        torch.quantile(r.float(), 1.0 - top_frac)
        if len(r) <= 16_000_000
        else torch.sort(r).values[int((1.0 - top_frac) * (len(r) - 1))]
    )
    keep = r >= thr
    if index_below_d_model:
        keep &= index_of < basis.shape[0]
    p = coords_all[keep]
    ang = _projection_angles(p, axis_coords)
    best_angle, best_axis = ang.min(dim=1)
    out: dict[str, list[tuple[int, torch.Tensor]]] = {}
    for gi, group in enumerate(NEURON_GROUPS):
        sel = (best_axis == gi) & (best_angle < max_angle_deg)
        lay, idx = layer_of[keep][sel], index_of[keep][sel]
        out[group] = [
            (int(layer_id), torch.sort(idx[lay == layer_id]).values)
            for layer_id in torch.unique(lay).tolist()
        ]
    return out
