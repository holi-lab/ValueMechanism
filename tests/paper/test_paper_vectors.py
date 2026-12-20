import torch

from value_mechanism.vectors import (
    cosine_similarity,
    diff_in_means,
    load_vectors,
    orthogonalize,
    save_vectors,
    shared_unique_axes,
    steering_directions,
)


def test_diff_in_means_from_means_and_samples():
    torch.manual_seed(0)
    exp, unexp = torch.randn(50, 3, 16), torch.randn(70, 3, 16)
    expected = exp.mean(0) - unexp.mean(0)
    assert torch.allclose(diff_in_means(exp, unexp), expected, atol=1e-6)
    assert torch.allclose(diff_in_means(exp.mean(0), unexp.mean(0)), expected, atol=1e-6)


def test_orthogonalize():
    torch.manual_seed(0)
    v, w = torch.randn(4, 32), torch.randn(4, 32)
    o = orthogonalize(v, w)
    assert torch.allclose((o * w).sum(-1), torch.zeros(4), atol=1e-5)
    # v = o + projection onto w
    proj = v - o
    assert torch.allclose(cosine_similarity(proj, w).abs(), torch.ones(4), atol=1e-5)
    # idempotent and 1-D input
    assert torch.allclose(orthogonalize(o, w), o, atol=1e-5)
    assert orthogonalize(v[0], w[0]).shape == (32,)


def test_shared_unique_axes_properties():
    torch.manual_seed(0)
    v_int, v_prm = torch.randn(64), torch.randn(64)
    v_prm = v_prm + 2 * v_int  # positively correlated, as in the paper
    ax = shared_unique_axes(v_int, v_prm)
    s, ui, up = ax["shared"], ax["intrinsic_unique"], ax["prompted_unique"]
    for a in (s, ui, up):
        assert torch.isclose(a.norm(), torch.tensor(1.0), atol=1e-5)
    assert abs(float(s @ ui)) < 1e-5
    assert torch.allclose(up, -ui)
    # signs: shared oriented toward v_int, intrinsic-unique along v_int - v_prm
    assert float(s @ v_int) > 0
    assert float(ui @ (v_int - v_prm)) > 0
    assert float(up @ (v_prm - v_int)) > 0
    # both vectors lie in span(shared, unique)
    for v in (v_int, v_prm):
        recon = (v @ s) * s + (v @ ui) * ui
        assert torch.allclose(recon, v, atol=1e-4)
    # shared axis = top singular direction (largest total energy)
    energy_s = (v_int @ s) ** 2 + (v_prm @ s) ** 2
    energy_u = (v_int @ ui) ** 2 + (v_prm @ ui) ** 2
    assert energy_s > energy_u


def test_shared_unique_axes_batched_matches_single():
    torch.manual_seed(1)
    v_int, v_prm = torch.randn(5, 24), torch.randn(5, 24)
    batched = shared_unique_axes(v_int, v_prm)
    for layer in range(5):
        single = shared_unique_axes(v_int[layer], v_prm[layer])
        for k in single:
            assert torch.allclose(batched[k][layer], single[k], atol=1e-5)


def test_steering_directions_and_io(tmp_path):
    torch.manual_seed(2)
    v_int, v_prm = torch.randn(3, 8), torch.randn(3, 8)
    d = steering_directions(v_int, v_prm)
    assert set(d) == {"intrinsic", "prompted", "intrinsic_orthogonal", "prompted_orthogonal"}
    assert torch.allclose((d["prompted_orthogonal"] * v_int).sum(-1), torch.zeros(3), atol=1e-5)
    path = tmp_path / "v.safetensors"
    save_vectors(path, {"Power": {"intrinsic": v_int, "prompted": v_prm}})
    loaded = load_vectors(path)
    assert torch.equal(loaded["Power"]["intrinsic"], v_int)
    assert torch.equal(loaded["Power"]["prompted"], v_prm)


def test_shared_axis_oriented_toward_intrinsic_when_anticorrelated():
    torch.manual_seed(3)
    v_int = torch.randn(16)
    v_prm = -3 * v_int + 0.1 * torch.randn(16)  # dominated by -v_int
    ax = shared_unique_axes(v_int, v_prm)
    assert float(ax["shared"] @ v_int) > 0
    assert float(ax["intrinsic_unique"] @ (v_int - v_prm)) > 0


def test_vector_snapshot_matches_cache_digest_during_replacement(tmp_path, monkeypatch):
    import hashlib
    from pathlib import Path

    import pytest

    from value_mechanism import models
    from value_mechanism.eval.steer_utils import load_run

    path = tmp_path / "vectors.safetensors"
    save_vectors(path, {"Power": {"intrinsic": torch.ones(1, 2)}})
    expected = hashlib.sha256(path.read_bytes()).hexdigest()[:16]
    read = Path.read_bytes

    def replace_after_read(file):
        data = read(file)
        if file == path:
            save_vectors(path, {"Power": {"intrinsic": torch.zeros(1, 2)}})
        return data

    monkeypatch.setattr(models, "load_model_config", lambda name: {"hf_id": name})
    monkeypatch.setattr(models, "load_model", lambda *a, **kw: (None, None))
    monkeypatch.setattr(Path, "read_bytes", replace_after_read)
    _, _, cfg, vectors = load_run("test", path)
    assert cfg["vectors_sha"] == expected
    assert torch.equal(vectors["Power"]["intrinsic"], torch.ones(1, 2))
    assert not load_vectors(path)["Power"]["intrinsic"].any()
    (tmp_path / ".extract_vectors.pending").touch()
    with pytest.raises(RuntimeError, match="Incomplete vector bundle"):
        load_run("test", path)
