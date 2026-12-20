"""Residual-vector and gated-MLP neuron interventions for supported HF models."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import AbstractContextManager, ExitStack, contextmanager
from dataclasses import dataclass
from typing import Any

import torch

from .models import get_layers

transformer_layers = get_layers


def _replace_hidden(output: Any, hidden: torch.Tensor) -> Any:
    if torch.is_tensor(output):
        return hidden
    if isinstance(output, tuple):
        return (hidden, *output[1:])
    if isinstance(output, list):
        return [hidden, *output[1:]]
    raise TypeError(f"Unsupported transformer block output type: {type(output).__name__}")


class InterventionSession(AbstractContextManager["InterventionSession"]):
    """Own hook handles and guarantee removal on normal exit or exceptions."""

    def __init__(self) -> None:
        self.handles: list[Any] = []
        self.closed = False

    def add(self, handle: Any) -> None:
        if self.closed:
            raise RuntimeError("cannot add a hook to a closed intervention session")
        self.handles.append(handle)

    def remove(self) -> None:
        if self.closed:
            return
        for handle in reversed(self.handles):
            handle.remove()
        self.handles.clear()
        self.closed = True

    def __exit__(self, exc_type: Any, exc_value: Any, traceback: Any) -> None:
        self.remove()


def install_vector_steering(
    model: Any,
    vectors: Mapping[int, torch.Tensor],
    *,
    strength: float = 1.0,
    positions: str = "all",
) -> InterventionSession:
    """Add layer vectors on every forward call, including cached generation steps."""

    if positions not in {"all", "last"}:
        raise ValueError("positions must be 'all' or 'last'")
    layers = transformer_layers(model)
    session = InterventionSession()
    for layer_index in vectors:
        if not 0 <= layer_index < len(layers):
            raise IndexError(f"layer {layer_index} outside [0, {len(layers)})")

    def make_hook(vector: torch.Tensor) -> Callable[..., Any]:
        delta = vector.double() * strength
        update = delta

        def hook(_module: Any, _inputs: tuple[Any, ...], output: Any) -> Any:
            nonlocal update
            hidden = output if torch.is_tensor(output) else output[0]
            if update.device != hidden.device or update.dtype != hidden.dtype:
                update = delta.to(hidden)
            if positions == "all":
                return _replace_hidden(output, hidden + update)
            changed = hidden.clone()
            changed[..., -1, :] += update
            return _replace_hidden(output, changed)

        return hook

    for layer_index, vector in vectors.items():
        session.add(layers[layer_index].register_forward_hook(make_hook(vector)))
    return session


@dataclass(frozen=True)
class NeuronScale:
    layer: int
    indices: tuple[int, ...]
    factor: float


def install_neuron_scaling(model: Any, scales: Sequence[NeuronScale]) -> InterventionSession:
    """Amplify only positive inputs to ``down_proj``. A factor of zero ablates both signs."""

    layers = transformer_layers(model)
    session = InterventionSession()
    targets = []
    for scale in scales:
        if not 0 <= scale.layer < len(layers):
            raise IndexError(f"layer {scale.layer} outside [0, {len(layers)})")
        mlp = getattr(layers[scale.layer], "mlp", None)
        down_proj = getattr(mlp, "down_proj", None)
        if down_proj is None:
            raise TypeError(
                f"layer {scale.layer} has no gated-MLP down_proj; supported families are "
                "Qwen2.5, Qwen3, Llama 3.1, and Gemma2"
            )
        targets.append((down_proj, scale))

    def make_hook(scale: NeuronScale) -> Callable[..., tuple[Any, ...]]:
        indices = sorted(set(scale.indices))
        selected = torch.tensor(indices, dtype=torch.long)
        factor = scale.factor

        def pre_hook(_module: Any, inputs: tuple[Any, ...]) -> tuple[Any, ...]:
            nonlocal selected
            if not inputs or not torch.is_tensor(inputs[0]):
                raise TypeError("down_proj input must begin with a tensor")
            activations = inputs[0]
            if not indices:
                return inputs
            if indices[0] < 0 or indices[-1] >= activations.shape[-1]:
                raise IndexError("neuron index is outside the MLP intermediate dimension")
            selected = selected.to(activations.device)
            values = activations.index_select(-1, selected)
            scaled = values * factor
            if factor > 1:
                scaled = torch.where(values > 0, scaled, values)
            changed = activations.index_copy(-1, selected, scaled)
            return (changed, *inputs[1:])

        return pre_hook

    for down_proj, scale in targets:
        session.add(down_proj.register_forward_pre_hook(make_hook(scale)))
    return session


@contextmanager
def add_vector(model: Any, layer: int, vector: torch.Tensor, coef: float) -> Iterator[None]:
    """Add a raw steering direction at every position of one decoder block."""
    if vector.ndim == 2:
        vector = vector[layer]
    with install_vector_steering(model, {layer: vector}, strength=coef):
        yield


@contextmanager
def scale_neurons(
    model: Any,
    layer: int,
    idx: torch.Tensor | Sequence[int],
    scale: float,
) -> Iterator[None]:
    """Amplify positive activations only. Ablation (scale=0) removes both signs."""
    indices = tuple(torch.as_tensor(idx, dtype=torch.long).flatten().tolist())
    with install_neuron_scaling(model, [NeuronScale(layer, indices, scale)]):
        yield


@contextmanager
def multi_intervention(
    model: Any,
    vectors: Sequence[tuple[int, torch.Tensor, float]] = (),
    neurons: Sequence[tuple[int, Any, float]] = (),
) -> Iterator[None]:
    """Stack several interventions: vectors=[(layer, vec, coef)], neurons=[(layer, idx, scale)]."""
    with ExitStack() as stack:
        for layer, vec, coef in vectors:
            stack.enter_context(add_vector(model, layer, vec, coef))
        for layer, idx, scale in neurons:
            stack.enter_context(scale_neurons(model, layer, idx, scale))
        yield
