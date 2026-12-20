"""Shared axes recover Schwartz's circumplex (§5.2, Fig. 8; difference axes: App. I, Fig. 48).

    python scripts/10_structure.py --out_dir runs/qwen2.5-7b --layer 14
    python scripts/10_structure.py --out_dir runs/qwen2.5-7b --layer 14 --axes intrinsic_unique

For every value the shared axis u_shared (first left singular vector of [v_int, v_prm], §3.2)
at `--layer` is computed from the step-4 vectors; the ten axes are unit-normalised, centred and
projected with PCA. Reports explained variance (Fig. 8: PC1+PC2 = 72.5% for Qwen2.5-7B, layer
14), Procrustes fit to the theoretical circumplex at the ten-value and four-domain level with a
label-permutation baseline, and the Pearson correlation between vector cosine similarities and
cos(theta_i - theta_j). --appendix_l adds a RECONSTRUCTION of the App. L / Table 32 statistics
(original code not recovered): observed shared-axes R^2 with a bootstrap interval over hidden
dimensions, and null-quantile ranges (2.5/97.5%) of random orthonormal 2-D directions and
permuted labels (not confidence intervals).
Writes structure_<axes>_layer<l>.{json,png} and a companion _circle.png under <out_dir>/analysis.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from value_mechanism.constants import VALUES
from value_mechanism.eval.steer_utils import write_json
from value_mechanism.eval.structure import appendix_l, plot_circumplex, plot_pca, structure_report
from value_mechanism.vectors import load_vectors, shared_unique_axes


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--vectors", default=None, help="default: <out_dir>/vectors.safetensors")
    ap.add_argument("--layer", type=int, default=14)
    ap.add_argument(
        "--axes",
        default="shared",
        choices=["shared", "intrinsic_unique", "prompted_unique", "intrinsic", "prompted"],
        help="shared (Fig. 8) or the difference axis (intrinsic_unique; App. I); "
        "raw vectors for reference",
    )
    ap.add_argument("--n_permutations", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--appendix_l",
        action="store_true",
        help="App. L / Table 32 reconstruction: shared-axes bootstrap interval and "
        "null-quantile ranges of random-direction and permuted-label baselines "
        "(stored under 'appendix_l')",
    )
    ap.add_argument("--n_boot", type=int, default=1000, help="bootstrap resamples (--appendix_l)")
    ap.add_argument(
        "--n_random", type=int, default=1000, help="random orthonormal 2-D bases (--appendix_l)"
    )
    args = ap.parse_args()

    vectors = load_vectors(args.vectors or Path(args.out_dir) / "vectors.safetensors")
    rows = []
    for v in VALUES:
        vi, vp = vectors[v]["intrinsic"][args.layer], vectors[v]["prompted"][args.layer]
        if args.axes in ("intrinsic", "prompted"):
            rows.append(vectors[v][args.axes][args.layer].float().numpy())
        else:
            rows.append(shared_unique_axes(vi, vp)[args.axes].float().numpy())
    report = structure_report(np.stack(rows), VALUES, args.n_permutations, args.seed)
    report.update(layer=args.layer, axes=args.axes)
    if args.appendix_l:
        report["appendix_l"] = appendix_l(
            np.stack(rows), VALUES, args.n_boot, args.n_random, args.n_permutations, args.seed
        )

    out = Path(args.out_dir) / "analysis"
    stem = f"structure_{args.axes}_layer{args.layer}"
    write_json(out / f"{stem}.json", report)
    try:
        plot_circumplex(report, str(out / f"{stem}_circle.png"))
        plot_pca(report, str(out / f"{stem}.png"), f"{args.axes} axes, layer {args.layer}")
    except ImportError:
        print("matplotlib not installed; skipping the plots")
    evr = report["explained_variance_ratio"]
    pv, pd = report["procrustes_value"], report["procrustes_domain"]
    print(f"PC1 {evr[0]:.3f}  PC2 {evr[1]:.3f}  (PC1+PC2 {report['pc12_explained']:.3f})")
    print(f"Procrustes 10 values : R^2 {pv['r2']:.3f}  p {pv['p_value']:.4f}")
    print(f"Procrustes 4 domains : R^2 {pd['r2']:.3f}  p {pd['p_value']:.4f}")
    cc = report["circumplex_correlation"]
    print(f"cos-sim vs circumplex: r {cc['pearson_r']:.3f}  p {cc['p_value']:.2e}")
    al = report.get("appendix_l")
    for level in ("value", "domain") if al else ():
        sh, rd, pl = (al[level][k] for k in ("shared_axes", "random_directions", "permuted_labels"))
        print(
            f"App. L {level:6s}: shared R^2 {sh['r2']:.3f} (bootstrap {sh['boot_q025']:.3f}-"
            f"{sh['boot_q975']:.3f})  random-dir null {rd['null_mean_r2']:.3f} "
            f"[{rd['null_q025']:.3f}, {rd['null_q975']:.3f}]  permuted null "
            f"{pl['null_mean_r2']:.3f} [{pl['null_q025']:.3f}, {pl['null_q975']:.3f}]"
        )


if __name__ == "__main__":
    main()
