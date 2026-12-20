"""Value-vector estimation and intrinsic/prompted decompositions."""

from __future__ import annotations

import hashlib
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any, TypeAlias, cast, overload

import numpy as np
import numpy.typing as npt
import torch

from .records import Condition, Polarity

FloatArray: TypeAlias = npt.NDArray[np.floating[Any]]


class StreamingMean:
    """Numerically stable batch-combinable mean accumulator."""

    def __init__(self) -> None:
        self.count = 0
        self.mean: FloatArray | None = None

    def update(self, values: FloatArray) -> None:
        values = np.asarray(values)
        if values.ndim < 1 or values.shape[0] == 0:
            raise ValueError("values must have a non-empty sample dimension")
        batch_mean = values.astype(np.float64, copy=False).mean(axis=0)
        batch_count = values.shape[0]
        if self.mean is None:
            self.mean = batch_mean.copy()
            self.count = batch_count
            return
        if batch_mean.shape != self.mean.shape:
            raise ValueError(f"shape changed from {self.mean.shape} to {batch_mean.shape}")
        total = self.count + batch_count
        self.mean += (batch_mean - self.mean) * (batch_count / total)
        self.count = total

    def result(self, *, dtype: str = "float32") -> FloatArray:
        if self.mean is None or self.count == 0:
            raise ValueError("cannot take the mean of an empty accumulator")
        return cast(FloatArray, self.mean.astype(dtype, copy=True))


def difference_in_means(expressed: FloatArray, unexpressed: FloatArray) -> FloatArray:
    if expressed.ndim < 2 or unexpressed.ndim < 2:
        raise ValueError("activation arrays require sample and feature dimensions")
    if expressed.shape[1:] != unexpressed.shape[1:]:
        raise ValueError("expressed and unexpressed activation shapes differ")
    if expressed.shape[0] == 0 or unexpressed.shape[0] == 0:
        raise ValueError("both expression classes require at least one sample")
    result = expressed.astype(np.float64).mean(0) - unexpressed.astype(np.float64).mean(0)
    return cast(FloatArray, result)


def orthogonal_component(
    target: FloatArray, basis: FloatArray, *, eps: float = 1e-12
) -> FloatArray:
    target = np.asarray(target, dtype=np.float64)
    basis = np.asarray(basis, dtype=np.float64)
    if target.shape != basis.shape:
        raise ValueError("target and basis must have identical shapes")
    denominator = float(np.dot(basis, basis))
    if denominator <= eps:
        raise ValueError("cannot orthogonalize against a zero vector")
    return cast(FloatArray, orthogonalize(torch.as_tensor(target), torch.as_tensor(basis)).numpy())


@dataclass(frozen=True)
class MechanismAxes:
    shared: FloatArray
    intrinsic_unique: FloatArray
    prompted_unique: FloatArray
    singular_values: FloatArray


@overload
def shared_unique_axes(
    intrinsic: torch.Tensor, prompted: torch.Tensor, *, eps: float = ...
) -> dict[str, torch.Tensor]: ...


@overload
def shared_unique_axes(
    intrinsic: FloatArray, prompted: FloatArray, *, eps: float = ...
) -> MechanismAxes: ...


def shared_unique_axes(intrinsic: Any, prompted: Any, *, eps: float = 1e-10) -> Any:
    """Orient the shared axis toward intrinsic and the difference toward intrinsic − prompted.

    PyTorch inputs may be batched over layers. The offline NumPy API returns a
    MechanismAxes record and requires two linearly independent directions.
    """
    array_input = not isinstance(intrinsic, torch.Tensor)
    a, b = torch.as_tensor(intrinsic).double(), torch.as_tensor(prompted).double()
    if a.shape != b.shape:
        raise ValueError("intrinsic and prompted vectors must have identical shapes")
    if array_input:
        a, b = a.flatten(), b.flatten()
    u, singular, _ = torch.linalg.svd(torch.stack([a, b], dim=-1), full_matrices=False)
    if singular.shape[-1] < 2 or (
        array_input and singular[1] <= eps * max(singular[0].item(), eps)
    ):
        raise ValueError("intrinsic/prompted vectors do not span a stable two-dimensional subspace")
    shared, diff = u[..., 0], u[..., 1]
    shared = torch.where((shared * a).sum(-1, keepdim=True) < 0, -shared, shared)
    unique = torch.where((diff * (a - b)).sum(-1, keepdim=True) > 0, diff, -diff)
    if array_input:
        return MechanismAxes(shared.numpy(), unique.numpy(), -unique.numpy(), singular.numpy())
    return {
        "shared": shared.to(intrinsic.dtype),
        "intrinsic_unique": unique.to(intrinsic.dtype),
        "prompted_unique": -unique.to(intrinsic.dtype),
    }


@overload
def cosine_similarity(
    left: torch.Tensor, right: torch.Tensor, *, eps: float = ...
) -> torch.Tensor: ...


@overload
def cosine_similarity(left: FloatArray, right: FloatArray, *, eps: float = ...) -> float: ...


def cosine_similarity(left: Any, right: Any, *, eps: float = 1e-12) -> Any:
    a, b = torch.as_tensor(left).double(), torch.as_tensor(right).double()
    if isinstance(left, torch.Tensor):
        denominator = a.norm(dim=-1) * b.norm(dim=-1)
        return ((a * b).sum(-1) / denominator.clamp_min(eps)).float()
    denominator = a.norm() * b.norm()
    if denominator <= eps:
        raise ValueError("cosine similarity is undefined for a zero vector")
    return float((a * b).sum() / denominator)


@dataclass(frozen=True)
class ActivationSample:
    value: str
    condition: Condition
    polarity: Polarity
    activations: FloatArray  # [layer, hidden]


@dataclass(frozen=True)
class VectorEstimate:
    value: str
    condition: Condition
    vectors: FloatArray
    expressed_count: int
    unexpressed_count: int


def estimate_value_vectors(samples: Iterable[ActivationSample]) -> list[VectorEstimate]:
    groups: dict[tuple[str, Condition, Polarity], StreamingMean] = defaultdict(StreamingMean)
    for sample in samples:
        groups[(sample.value, sample.condition, sample.polarity)].update(
            np.asarray(sample.activations)[None, ...]
        )
    estimates: list[VectorEstimate] = []
    identities = sorted({(value, condition) for value, condition, _ in groups})
    for value, condition in identities:
        expressed = groups.get((value, condition, Polarity.EXPRESSED))
        unexpressed = groups.get((value, condition, Polarity.UNEXPRESSED))
        if expressed is None or unexpressed is None:
            raise ValueError(f"{value}/{condition} is missing one judge polarity")
        estimates.append(
            VectorEstimate(
                value=value,
                condition=condition,
                vectors=expressed.result(dtype="float64") - unexpressed.result(dtype="float64"),
                expressed_count=expressed.count,
                unexpressed_count=unexpressed.count,
            )
        )
    return estimates


EPS = 1e-12


def diff_in_means(expressed_means: torch.Tensor, unexpressed_means: torch.Tensor) -> torch.Tensor:
    """v^l = mean_{r in R_exp} abar^l(r) - mean_{r in R_unexp} abar^l(r).

    Inputs are the already-averaged class means ([n_layers, d]); pass sample stacks
    ([N, n_layers, d]) to have them averaged here.
    """
    if expressed_means.shape[-1] != unexpressed_means.shape[-1]:
        raise ValueError("hidden sizes differ")
    if expressed_means.dim() == 3:
        expressed_means = expressed_means.double().mean(0)
    if unexpressed_means.dim() == 3:
        unexpressed_means = unexpressed_means.double().mean(0)
    return (expressed_means.double() - unexpressed_means.double()).float()


def orthogonalize(v: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """v_{perp w} = v - <v, w>/<w, w> * w  (Eq. 1 / Eq. 4), row-wise."""
    v64, w64 = v.double(), w.double()
    coef = (v64 * w64).sum(-1, keepdim=True) / (w64 * w64).sum(-1, keepdim=True).clamp_min(EPS)
    return (v64 - coef * w64).to(v.dtype)


def steering_directions(v_int: torch.Tensor, v_prm: torch.Tensor) -> dict[str, torch.Tensor]:
    """The four vector settings steered in §4 (raw, unnormalized directions)."""
    return {
        "intrinsic": v_int,
        "prompted": v_prm,
        "intrinsic_orthogonal": orthogonalize(v_int, v_prm),
        "prompted_orthogonal": orthogonalize(v_prm, v_int),
    }


def save_vectors(path: str | Path, vectors: dict[str, dict[str, torch.Tensor]]) -> None:
    """Save a [layers, width] tensor for each Value/condition pair."""
    from safetensors.torch import save_file

    flat = {
        f"{value}/{cond}": t.detach().float().cpu().contiguous()
        for value, conds in vectors.items()
        for cond, t in conds.items()
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        staged = Path(tmp.name)
    try:
        save_file(flat, str(staged), metadata={"format": "value_mechanism.vectors.v1"})
        staged.replace(path)
    finally:
        staged.unlink(missing_ok=True)


def load_vectors(path: str | Path) -> dict[str, dict[str, torch.Tensor]]:
    """Inverse of `save_vectors`."""
    return load_vectors_with_digest(path)[0]


def load_vectors_with_digest(path: str | Path) -> tuple[dict[str, dict[str, torch.Tensor]], str]:
    """Decode and hash one snapshot, even when another run replaces the file."""
    from safetensors.torch import load

    path = Path(path)
    pending = path.with_name(".extract_vectors.pending")
    data = path.read_bytes()
    if path.name == "vectors.safetensors" and pending.exists():
        raise RuntimeError(
            "Incomplete vector bundle. Finish or rerun extraction before evaluation."
        )
    out: dict[str, dict[str, torch.Tensor]] = {}
    for key, t in load(data).items():
        # Prior CLI releases used double underscores. PVQ files hold only
        # selected rows and cannot be indexed as if they were all-layer files.
        sep = "/" if "/" in key else "__"
        if sep not in key or t.ndim != 2:
            raise ValueError(f"Expected all-layer vectors (Value/condition), got {key!r}")
        value, cond = key.rsplit(sep, 1)
        if cond in out.setdefault(value, {}):
            raise ValueError(f"Duplicate vector for {value}/{cond}")
        out[value][cond] = t
    return out, hashlib.sha256(data).hexdigest()
