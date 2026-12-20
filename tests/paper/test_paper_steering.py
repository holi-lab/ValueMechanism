import pytest
import torch

from value_mechanism.models import get_down_proj, get_layers
from value_mechanism.steering import add_vector, multi_intervention, scale_neurons


def _ids(model):
    torch.manual_seed(1)
    return torch.randint(2, model.config.vocab_size, (2, 7))


def _hidden(model, ids):
    """Logits and the residual stream entering each block (= output of the previous block).

    Captured with pre-hooks on the blocks: with transformers >= 5, `output_hidden_states` is
    recorded by internal hooks and may not reflect user forward hooks on decoder layers.
    """
    blocks, inputs = get_layers(model), {}

    def grab(i):
        def pre(_m, args, kwargs):
            inputs[i] = (args[0] if args else kwargs["hidden_states"]).detach().clone()

        return pre

    handles = [b.register_forward_pre_hook(grab(i), with_kwargs=True) for i, b in enumerate(blocks)]
    try:
        with torch.no_grad():
            logits = model(input_ids=ids).logits
    finally:
        for h in handles:
            h.remove()
    # hs[l + 1] = output of block l (for l < n_layers - 1), as in HF hidden_states
    return logits, [inputs[i] for i in range(len(blocks))]


def _n_hooks(model):
    return sum(len(m._forward_hooks) + len(m._forward_pre_hooks) for m in model.modules())


def test_add_vector_adds_to_layer_output_and_is_removed(tiny_model):
    ids = _ids(tiny_model)
    base_logits, base_hs = _hidden(tiny_model, ids)
    layer, coef = 1, 3.0
    vec = torch.randn(tiny_model.config.hidden_size)
    n0 = _n_hooks(tiny_model)
    with add_vector(tiny_model, layer, vec, coef):
        assert _n_hooks(tiny_model) == n0 + 1
        logits, hs = _hidden(tiny_model, ids)
    # hidden_states[l + 1] is the output of decoder block l (non-final layer)
    assert torch.allclose(hs[layer + 1], base_hs[layer + 1] + coef * vec, atol=1e-4)
    assert torch.allclose(hs[layer], base_hs[layer])  # earlier layers untouched
    assert not torch.allclose(logits, base_logits)
    assert _n_hooks(tiny_model) == n0
    after, _ = _hidden(tiny_model, ids)
    assert torch.allclose(after, base_logits)


def test_add_vector_accepts_layer_stack(tiny_model):
    ids = _ids(tiny_model)
    _, base_hs = _hidden(tiny_model, ids)
    stack = torch.randn(len(get_layers(tiny_model)), tiny_model.config.hidden_size)
    with add_vector(tiny_model, 0, stack, 1.0):
        _, hs = _hidden(tiny_model, ids)
    assert torch.allclose(hs[1], base_hs[1] + stack[0], atol=1e-4)


def test_hooks_removed_on_exception(tiny_model):
    n0 = _n_hooks(tiny_model)
    with (
        pytest.raises(RuntimeError),
        add_vector(tiny_model, 0, torch.ones(tiny_model.config.hidden_size), 1.0),
        scale_neurons(tiny_model, 0, [0, 1], 0.0),
    ):
        raise RuntimeError("boom")
    assert _n_hooks(tiny_model) == n0


def test_scale_neurons(tiny_model):
    ids = _ids(tiny_model)
    base_logits, _ = _hidden(tiny_model, ids)
    layer = 1
    down = get_down_proj(tiny_model, layer)
    d_mlp = down.weight.shape[1]
    captured = {}

    def grab(_m, args, out):
        captured["in"], captured["out"] = args[0].detach().clone(), out.detach().clone()

    h = down.register_forward_hook(grab)
    try:
        _hidden(tiny_model, ids)
        base_in = captured["in"]
        idx = torch.tensor([0, 3, 5])
        with scale_neurons(tiny_model, layer, idx, 4.0):
            logits, _ = _hidden(tiny_model, ids)
        # hook order: our pre-hook ran before the capture hook saw the input
        scaled_in = captured["in"]
        # amplification scales positive activations only (original implementation)
        b = base_in[..., idx]
        assert (b < 0).any() and (b > 0).any()
        assert torch.allclose(scaled_in[..., idx], torch.where(b > 0, 4.0 * b, b), atol=1e-5)
        rest = torch.ones(d_mlp, dtype=torch.bool)
        rest[idx] = False
        assert torch.allclose(scaled_in[..., rest], base_in[..., rest], atol=1e-6)
        assert not torch.allclose(logits, base_logits)
        # ablating every neuron zeroes the MLP output (down_proj has no bias)
        with scale_neurons(tiny_model, layer, torch.arange(d_mlp), 0.0):
            _hidden(tiny_model, ids)
        assert torch.allclose(captured["out"], torch.zeros_like(captured["out"]))
        # scale 1 is a no-op
        with scale_neurons(tiny_model, layer, idx, 1.0):
            same, _ = _hidden(tiny_model, ids)
        assert torch.allclose(same, base_logits, atol=1e-6)
    finally:
        h.remove()
    after, _ = _hidden(tiny_model, ids)
    assert torch.allclose(after, base_logits)


def test_multi_intervention(tiny_model):
    ids = _ids(tiny_model)
    base, _ = _hidden(tiny_model, ids)
    n0 = _n_hooks(tiny_model)
    vec = torch.randn(tiny_model.config.hidden_size)
    with multi_intervention(tiny_model, vectors=[(0, vec, 2.0)], neurons=[(1, [2], 3.0)]):
        assert _n_hooks(tiny_model) == n0 + 2
        out, _ = _hidden(tiny_model, ids)
    assert not torch.allclose(out, base)
    assert _n_hooks(tiny_model) == n0
