"""Integration contracts for the CLI, paper scripts and released data."""

from pathlib import Path

import numpy as np
import pytest
import torch
from safetensors.torch import save_file
from torch import nn

from value_mechanism.steering import (
    NeuronScale,
    install_neuron_scaling,
    multi_intervention,
    scale_neurons,
)
from value_mechanism.vectors import load_vectors, shared_unique_axes

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize(
    "factor,expected",
    [(4, [-2, 0, 12, 1]), (1, [-2, 0, 3, 1]), (0.5, [-1, 0, 1.5, 1]), (0, [0, 0, 0, 1])],
)
def test_neuron_hooks_match(factor, expected):
    model = nn.Module()
    block = nn.Module()
    block.mlp = nn.Module()
    block.mlp.down_proj = nn.Identity()
    model.layers = nn.ModuleList([block])
    x = torch.tensor([[[-2.0, 0.0, 3.0, 1.0]]])
    original = x.clone()
    indices = (0, 1, 2, 2)
    for hook in (
        lambda: install_neuron_scaling(model, [NeuronScale(0, indices, factor)]),
        lambda: scale_neurons(model, 0, indices, factor),
        lambda: multi_intervention(model, neurons=[(0, indices, factor)]),
    ):
        with hook():
            assert block.mlp.down_proj(x).tolist() == [[expected]]
        assert torch.equal(block.mlp.down_proj(x), original)


def test_vector_formats(tmp_path):
    tensor = torch.ones(2, 3)
    path = tmp_path / "vectors.safetensors"
    for key in ("Power__intrinsic", "Power/intrinsic"):
        save_file({key: tensor}, str(path))
        assert torch.equal(load_vectors(path)["Power"]["intrinsic"], tensor)
    save_file({"Power__intrinsic": tensor, "Power/intrinsic": tensor.clone()}, str(path))
    with pytest.raises(ValueError, match="Duplicate"):
        load_vectors(path)
    with pytest.raises(ValueError, match="all-layer"):
        load_vectors(ROOT / "data/pvq/vectors/qwen2.5-7b.safetensors")


def test_shared_axes_same_sign():
    a = torch.tensor([1.0, 0.0], dtype=torch.float64)
    b = torch.tensor([-3.0, 1.0], dtype=torch.float64)
    axes = shared_unique_axes(a, b)
    arrays = shared_unique_axes(a.numpy(), b.numpy())
    for key in axes:
        np.testing.assert_allclose(getattr(arrays, key), axes[key].numpy())


def test_cli_reads_released_vectors(monkeypatch, tmp_path):
    import pyarrow.parquet as pq
    from transformers import AutoModelForCausalLM

    from value_mechanism import cli

    path = ROOT / "data/analysis/qwen2.5-1.5b.safetensors"
    layer = 14
    vector = load_vectors(path)["Power"]["intrinsic"][layer]
    model = nn.Module()
    model.layers = nn.ModuleList(nn.Identity() for _ in range(layer + 1))
    model.layers[layer].mlp = nn.Module()
    model.layers[layer].mlp.down_proj = nn.Linear(16, vector.numel(), bias=False)
    monkeypatch.setattr(AutoModelForCausalLM, "from_pretrained", lambda *a, **kw: model)
    output = tmp_path / "neurons.parquet"
    cli.identify_neurons(path, output, "test", "Power", layer)
    assert pq.read_table(output).num_rows > 0

    class Generator:
        def __init__(self, *args, **kwargs):
            self.model = model

        def generate(self, **kwargs):
            actual = self.model.layers[layer](torch.zeros_like(vector))
            torch.testing.assert_close(actual, vector)
            return "done"

    monkeypatch.setattr(cli, "TransformersGenerator", Generator)
    cli.steer(path, "test", "Power", cli.Condition.INTRINSIC, layer, "test")
    assert not model.layers[layer]._forward_hooks
