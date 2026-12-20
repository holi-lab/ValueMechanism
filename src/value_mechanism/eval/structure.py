"""Shared axes recover Schwartz's value structure (§5.2, Fig. 8, App. I / Fig. 48).

1. Take the ten shared axes u_shared(value) at one layer (layer 14 for Qwen2.5-7B-Instruct),
   L2-normalise them, centre them, and run PCA (skinny SVD). Fig. 8: PC1+PC2 explain 72.5%
   of the variance (0.465 + 0.260). PC signs are fixed so that Openness to change lies to the
   right of Conservation (PC1) and Self-Transcendence above Self-Enhancement (PC2), as in the
   original plotting code.
2. Compare the 2-D configuration with the theoretical circumplex (angles from the original
   code, Schwartz 1992/2006) by Procrustes analysis (scipy; disparity = 1 - R^2 after optimal
   translation, scaling, rotation/reflection) at the ten-value level and at the level of the
   four higher-order domains (domain centroids), and against a random baseline obtained by
   permuting value labels. `appendix_l` adds a reconstruction of the App. L / Table 32
   comparison: a bootstrap interval for the shared axes and null-quantile ranges for a
   random-orthonormal-direction and a permuted-label baseline.
3. Also reported: Pearson r between the pairwise cosine-similarity matrix of the vectors and
   the circumplex similarity cos(theta_i - theta_j) (original `plotting.py`).
The same functions applied to the difference (intrinsic-unique) axes give App. I / Fig. 48.

Unit-normalising the axes makes the original scaling of the common direction by its mean
projection irrelevant; only its orientation matters. The orientation is the same here: the
shared axis has a positive dot product with both vectors whenever they are positively
correlated. Check: on the original Qwen2.5-7B-Instruct layer-14 vectors, `pca` gives
EVR 0.465 / 0.260 (PC1+PC2 = 72.5%) and the paper's Fig. 8 coordinates, and the domain-level
Procrustes R^2 is 0.64.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from scipy.spatial import procrustes
from scipy.stats import pearsonr

from ..constants import VALUES

# Circumplex angles in degrees (original analysis/vectors_clean/plotting.py).
SCHWARTZ_ANGLES: dict[str, float] = {
    "Self-Direction": 18,
    "Stimulation": 54,
    "Hedonism": 75,
    "Achievement": 105,
    "Power": 135,
    "Security": 190,
    "Conformity": 245,
    "Tradition": 265,
    "Benevolence": 300,
    "Universalism": 340,
}
# Higher-order domains (Hedonism belongs to both Openness and Self-Enhancement).
SCHWARTZ_DOMAINS: dict[str, list[str]] = {
    "Self-Transcendence": ["Universalism", "Benevolence"],
    "Conservation": ["Security", "Conformity", "Tradition"],
    "Self-Enhancement": ["Power", "Achievement", "Hedonism"],
    "Openness to Change": ["Self-Direction", "Stimulation", "Hedonism"],
}
# Single domain per value, used for colouring and sign alignment (original PCA code).
VALUE_DOMAIN: dict[str, str] = {
    "Universalism": "Self-Transcendence",
    "Benevolence": "Self-Transcendence",
    "Self-Direction": "Openness to Change",
    "Stimulation": "Openness to Change",
    "Hedonism": "Openness to Change",
    "Security": "Conservation",
    "Conformity": "Conservation",
    "Tradition": "Conservation",
    "Achievement": "Self-Enhancement",
    "Power": "Self-Enhancement",
}


def circumplex_coords(values: Sequence[str] = VALUES) -> np.ndarray[Any, Any]:
    """Unit-circle coordinates [n, 2] of the theoretical circumplex."""
    th = np.deg2rad([SCHWARTZ_ANGLES[v] for v in values])
    return np.stack([np.cos(th), np.sin(th)], axis=1)


def pca(
    vectors: np.ndarray[Any, Any],
    values: Sequence[str] = VALUES,
    unit_norm: bool = True,
    align_signs: bool = True,
) -> dict[str, np.ndarray[Any, Any]]:
    """PCA of [n_values, d] vectors -> scores [n, n], explained-variance ratios [n]."""
    x = np.asarray(vectors, dtype=np.float64)
    if unit_norm:
        x = x / np.linalg.norm(x, axis=1, keepdims=True).clip(min=1e-12)
    x = x - x.mean(axis=0, keepdims=True)
    u, s, _ = np.linalg.svd(x, full_matrices=False)
    scores = u * s
    evr = s**2 / max((s**2).sum(), 1e-24)
    if align_signs and scores.shape[1] >= 2:
        dom = np.array([VALUE_DOMAIN.get(v, "") for v in values])

        def gmean(col: int, g: str) -> float:
            m = dom == g
            return float(scores[m, col].mean()) if m.any() else 0.0

        if gmean(0, "Openness to Change") < gmean(0, "Conservation"):
            scores[:, 0] *= -1
        if gmean(1, "Self-Transcendence") < gmean(1, "Self-Enhancement"):
            scores[:, 1] *= -1
    return {"scores": scores, "explained_variance_ratio": evr}


def domain_centroids(
    coords: np.ndarray[Any, Any], values: Sequence[str] = VALUES
) -> np.ndarray[Any, Any]:
    idx = {v: i for i, v in enumerate(values)}
    return np.stack(
        [coords[[idx[v] for v in members]].mean(axis=0) for members in SCHWARTZ_DOMAINS.values()]
    )


def procrustes_disparity(
    coords: np.ndarray[Any, Any], values: Sequence[str] = VALUES, level: str = "value"
) -> float:
    """Procrustes disparity between 2-D coords and the circumplex ('value' or 'domain')."""
    ref = circumplex_coords(values)
    a = np.asarray(coords, dtype=np.float64)[:, :2]
    if level == "domain":
        a, ref = domain_centroids(a, values), domain_centroids(ref, values)
    return float(procrustes(ref, a)[2])


def procrustes_test(
    coords: np.ndarray[Any, Any],
    values: Sequence[str] = VALUES,
    level: str = "value",
    n_permutations: int = 1000,
    seed: int = 0,
) -> dict[str, float]:
    """Observed disparity vs. a label-permutation baseline; p = P(null <= observed)."""
    rng = np.random.default_rng(seed)
    obs = procrustes_disparity(coords, values, level)
    null = np.array(
        [
            procrustes_disparity(coords[rng.permutation(len(values))], values, level)
            for _ in range(n_permutations)
        ]
    )
    return {
        "disparity": obs,
        "r2": 1.0 - obs,
        "p_value": float((1 + (null <= obs).sum()) / (1 + n_permutations)),
        "null_mean_disparity": float(null.mean()),
    }


def _r2_range(r2: np.ndarray[Any, Any], prefix: str) -> dict[str, float]:
    return {
        f"{prefix}_mean_r2": float(r2.mean()),
        f"{prefix}_q025": float(np.percentile(r2, 2.5)),
        f"{prefix}_q975": float(np.percentile(r2, 97.5)),
        "n": int(len(r2)),
    }


def appendix_l(
    vectors: np.ndarray[Any, Any],
    values: Sequence[str] = VALUES,
    n_boot: int = 1000,
    n_random: int = 1000,
    n_permutations: int = 1000,
    seed: int = 0,
) -> dict[str, Any]:
    """RECONSTRUCTION of App. L / Table 32 from the paper text (the original analysis code was
    not recovered; resampling units are our choice). Per level ('value', 'domain'):

    shared_axes       : observed R^2 of PC1/PC2 (`r2`) and a bootstrap 95% interval from
                        `n_boot` resamples of the hidden dimensions (PCA refitted).
    random_directions : null distribution of R^2 when the axes are projected onto `n_random`
                        random orthonormal 2-D bases instead of PC1/PC2: mean and 2.5/97.5%
                        quantiles of the null draws (NOT a confidence interval).
    permuted_labels   : the same for `n_permutations` label permutations of the PC1/PC2 coords.
    """
    x = np.asarray(vectors, dtype=np.float64)
    rng = np.random.default_rng(seed)
    coords = pca(x, values)["scores"][:, :2]
    boots = [
        pca(x[:, rng.integers(0, x.shape[1], x.shape[1])], values)["scores"][:, :2]
        for _ in range(n_boot)
    ]
    xc = x / np.linalg.norm(x, axis=1, keepdims=True).clip(min=1e-12)
    xc = xc - xc.mean(axis=0, keepdims=True)
    rand = [xc @ np.linalg.qr(rng.standard_normal((x.shape[1], 2)))[0] for _ in range(n_random)]
    perms = [coords[rng.permutation(len(values))] for _ in range(n_permutations)]
    out: dict[str, Any] = {
        "note": "reconstruction from the App. L text; original code not recovered",
        "seed": seed,
        "bootstrap_unit": "hidden dimensions",
        "n_boot": n_boot,
        "n_random": n_random,
        "n_permutations": n_permutations,
    }
    for level in ("value", "domain"):

        def r2(cs: Sequence[np.ndarray[Any, Any]], level: str = level) -> np.ndarray[Any, Any]:
            return np.array([1 - procrustes_disparity(c, values, level) for c in cs])

        out[level] = {
            "shared_axes": {
                "r2": 1 - procrustes_disparity(coords, values, level),
                **_r2_range(r2(boots), "boot"),
            },
            "random_directions": _r2_range(r2(rand), "null"),
            "permuted_labels": _r2_range(r2(perms), "null"),
        }
    return out


def circumplex_correlation(
    vectors: np.ndarray[Any, Any], values: Sequence[str] = VALUES
) -> dict[str, float]:
    """Pearson r between the upper triangles of cos-sim(vectors) and cos(theta_i - theta_j)."""
    x = np.asarray(vectors, dtype=np.float64)
    x = x / np.linalg.norm(x, axis=1, keepdims=True).clip(min=1e-12)
    sim = x @ x.T
    th = np.deg2rad([SCHWARTZ_ANGLES[v] for v in values])
    theo = np.cos(th[:, None] - th[None, :])
    iu = np.triu_indices(len(values), k=1)
    r, p = pearsonr(sim[iu], theo[iu])
    return {"pearson_r": float(r), "p_value": float(p)}


def structure_report(
    vectors: np.ndarray[Any, Any],
    values: Sequence[str] = VALUES,
    n_permutations: int = 1000,
    seed: int = 0,
) -> dict[str, Any]:
    """Everything §5.2 reports for one set of ten axes."""
    res = pca(vectors, values)
    coords = res["scores"][:, :2]
    return {
        "explained_variance_ratio": res["explained_variance_ratio"].tolist(),
        "pc12_explained": float(res["explained_variance_ratio"][:2].sum()),
        "coords": {v: coords[i].tolist() for i, v in enumerate(values)},
        "procrustes_value": procrustes_test(coords, values, "value", n_permutations, seed),
        "procrustes_domain": procrustes_test(coords, values, "domain", n_permutations, seed),
        "circumplex_correlation": circumplex_correlation(vectors, values),
    }


def plot_pca(report: dict[str, Any], path: str, title: str = "") -> None:
    """Fig. 8-style scatter of PC1/PC2 coloured by higher-order domain."""
    import matplotlib.pyplot as plt

    colors = {
        "Self-Transcendence": "tab:green",
        "Conservation": "tab:blue",
        "Self-Enhancement": "tab:red",
        "Openness to Change": "tab:orange",
    }
    evr = report["explained_variance_ratio"]
    fig, ax = plt.subplots(figsize=(5, 5))
    for v, (x, y) in report["coords"].items():
        ax.scatter(x, y, color=colors[VALUE_DOMAIN[v]], s=60)
        ax.annotate(v, (x, y), textcoords="offset points", xytext=(4, 4), fontsize=9)
    ax.axhline(0, color="grey", lw=0.5)
    ax.axvline(0, color="grey", lw=0.5)
    ax.set_xlabel(f"PC1 ({evr[0]:.1%})")
    ax.set_ylabel(f"PC2 ({evr[1]:.1%})")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_circumplex(report: dict[str, Any], path: str) -> None:
    """Show each value's fitted location and residual from the Schwartz circle."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Circle

    names = list(report["coords"])
    theory = circumplex_coords(names)
    observed = np.array([report["coords"][v] for v in names])
    _, fitted, disparity = procrustes(theory, observed)
    # Return from scipy's centered, unit-Frobenius reference to the unit circle.
    center = theory.mean(axis=0)
    fitted = fitted * np.linalg.norm(theory - center) + center

    fig, ax = plt.subplots(figsize=(8, 7))
    ax.set_aspect("equal")
    ax.set(xlim=(-1.65, 1.65), ylim=(-1.25, 1.25))
    ax.axis("off")
    ax.add_patch(Circle((0, 0), 1, fill=False, color="#bcc6d1", lw=1.2))
    ink, blue = "#24354b", "#006ca3"
    for name, target, point in zip(names, theory, fitted, strict=True):
        ax.plot(*np.stack([target, point]).T, color="#99aab9", lw=1.2)
        ax.scatter(target[0], target[1], facecolor="white", edgecolor=ink, s=58, zorder=3)
        ax.scatter(point[0], point[1], color=blue, s=58, zorder=4)
        align = "center" if abs(target[0]) < 0.2 else ("left" if target[0] > 0 else "right")
        ax.text(
            1.11 * target[0], 1.11 * target[1], name, ha=align, va="center", color=ink, fontsize=11
        )
    fig.suptitle(
        f"Schwartz circumplex  |  {report['axes']} axes, layer {report['layer']}",
        fontsize=16,
        color=ink,
        y=0.95,
    )
    ax.set_title(f"Ten-value Procrustes R² = {1 - disparity:.3f}", color=ink, fontsize=12)
    handles = [
        Line2D(
            [], [], marker="o", ls="", color=color, markerfacecolor=face, markersize=8, label=label
        )
        for color, face, label in (
            (ink, "white", "Theoretical position"),
            (blue, blue, "Aligned PCA position"),
        )
    ]
    fig.legend(
        handles=handles, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 0.04)
    )
    fig.savefig(path, dpi=160, bbox_inches="tight", pad_inches=0.25)
    plt.close(fig)
