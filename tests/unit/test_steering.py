from __future__ import annotations

import torch
from torch import nn

from value_mechanism.steering import (
    NeuronScale,
    install_neuron_scaling,
    install_vector_steering,
)


class DummyMlp(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.down_proj = nn.Linear(3, 3, bias=False)
        self.down_proj.weight.data.copy_(torch.eye(3))

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        return self.down_proj(hidden)


class DummyBlock(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.mlp = DummyMlp()

    def forward(self, hidden: torch.Tensor) -> tuple[torch.Tensor]:
        return (self.mlp(hidden),)


class DummyCore(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.layers = nn.ModuleList([DummyBlock()])


class DummyModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.model = DummyCore()

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        for block in self.model.layers:
            hidden = block(hidden)[0]
        return hidden


def test_vector_hook_applies_and_is_removed() -> None:
    model = DummyModel()
    inputs = torch.zeros(1, 2, 3)
    with install_vector_steering(model, {0: torch.tensor([1.0, 2.0, 3.0])}, strength=2):
        assert torch.equal(model(inputs), torch.tensor([[[2.0, 4.0, 6.0]] * 2]))
    assert torch.equal(model(inputs), inputs)


def test_neuron_scaling_applies_and_is_removed_on_exception() -> None:
    model = DummyModel()
    inputs = torch.ones(1, 1, 3)
    try:
        with install_neuron_scaling(model, [NeuronScale(0, (1,), 5.0)]):
            assert torch.equal(model(inputs), torch.tensor([[[1.0, 5.0, 1.0]]]))
            raise RuntimeError("test cleanup")
    except RuntimeError:
        pass
    assert torch.equal(model(inputs), inputs)
