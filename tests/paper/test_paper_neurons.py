import math

import torch

from value_mechanism import identify_value_neurons
from value_mechanism.models import get_down_proj
from value_mechanism.neurons import classify_neurons
from value_mechanism.vectors import shared_unique_axes


def _rotate(u_s, u_i, deg):
    r = math.radians(deg)
    return math.cos(r) * u_s + math.sin(r) * u_i


def test_classify_neurons_synthetic():
    torch.manual_seed(0)
    d = 32
    v_int = torch.randn(d)
    v_prm = v_int + 0.8 * torch.randn(d)
    ax = shared_unique_axes(v_int, v_prm)
    u_s, u_i = ax["shared"], ax["intrinsic_unique"]
    # a direction orthogonal to the value span (tiny projection norm)
    ortho = torch.randn(d)
    ortho -= (ortho @ u_s) * u_s + (ortho @ u_i) * u_i
    ortho /= ortho.norm()

    rows = [
        10 * _rotate(u_s, u_i, 5),      # 0: shared
        10 * _rotate(u_s, u_i, -20),    # 1: shared (toward prompted side)
        10 * _rotate(u_s, u_i, 85),     # 2: intrinsic-unique (5 deg from u_int)
        10 * _rotate(u_s, u_i, -100),   # 3: prompted-unique (10 deg from u_prm)
        10 * _rotate(u_s, u_i, 45),     # 4: 45 deg from shared and u_int -> unassigned
        10 * _rotate(u_s, u_i, 180),    # 5: anti-shared -> 90 deg from unique axes, unassigned
    ]
    rows += [0.1 * ortho + 0.01 * torch.randn(d) for _ in range(34)]  # irrelevant neurons
    w_out = torch.stack(rows)
    res = classify_neurons(w_out, v_int, v_prm, top_frac=0.15, max_angle_deg=30.0)
    assert len(res["selected"]) == math.ceil(0.15 * 40)
    assert set(res["selected"][:6].tolist()) == set(range(6))
    assert res["shared"].tolist() == [0, 1]
    assert res["intrinsic_unique"].tolist() == [2]
    assert res["prompted_unique"].tolist() == [3]
    assert torch.isclose(res["score"][0], torch.tensor(10.0), atol=1e-4)
    # stricter cutoff drops neuron 1 (20 deg)
    strict = classify_neurons(w_out, v_int, v_prm, top_frac=0.15, max_angle_deg=15.0)
    assert strict["shared"].tolist() == [0]


def test_identify_value_neurons_on_model(tiny_model):
    torch.manual_seed(0)
    d = tiny_model.config.hidden_size
    v_int, v_prm = torch.randn(d), torch.randn(d)
    groups = identify_value_neurons(tiny_model, 1, v_int, v_prm)
    assert set(groups) == {"shared", "intrinsic_unique", "prompted_unique"}
    d_mlp = get_down_proj(tiny_model, 1).weight.shape[1]
    all_idx = torch.cat(list(groups.values()))
    assert len(all_idx) == len(set(all_idx.tolist())) <= math.ceil(0.15 * d_mlp)
    assert all(0 <= i < d_mlp for i in all_idx.tolist())


def test_span_basis_rejects_rank_below_two():
    import pytest

    from value_mechanism.neurons import span_basis

    torch.manual_seed(0)
    v = torch.randn(8)
    for a, b in [(torch.zeros(8), torch.zeros(8)), (torch.zeros(8), v), (v, 3 * v),
                 (v, v + 1e-13 * torch.randn(8)), (torch.ones(1), torch.ones(1))]:
        with pytest.raises(ValueError):
            span_basis(a, b)
    q = span_basis(v, torch.randn(8))
    assert torch.allclose(q.T @ q, torch.eye(2, dtype=q.dtype), atol=1e-10)
    for dtype in (torch.bfloat16, torch.float16):  # orthogonal low-precision vectors, large d
        e = torch.eye(4096, dtype=dtype)
        assert span_basis(e[0], e[1]).shape == (4096, 2)
