"""Step 5: shared / intrinsic-unique / prompted-unique value neurons per layer (§3.3).

    python scripts/05_identify_neurons.py --model qwen2.5-7b --out_dir runs/qwen2.5-7b

Uses only the MLP output weights (down_proj) and the step-4 vectors of the same layer.
Defaults: top-15% by projection norm, 30 degree angular cutoff (App. A.4).
Outputs: neurons/layers/layer_<l>.pt ({value: {group: LongTensor, "score": FloatTensor}}) and
neurons/layers/summary.json (counts per value / layer / group, and a fingerprint of the model,
vectors file and thresholds; copied to neuron_summary.json). A rerun with --layers/--values
merges into existing results with the same fingerprint; a full run (all layers and values)
replaces results with another fingerprint (staged in neurons/layers.staging/ and swapped in when
complete; script 09's files in neurons/ are never touched); a partial run refuses to mix them.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import torch

from value_mechanism.constants import NEURON_GROUPS, NEURON_MAX_ANGLE_DEG, NEURON_TOP_FRAC
from value_mechanism.models import get_layers, load_model
from value_mechanism.neurons import classify_neurons, output_directions
from value_mechanism.utils import fingerprint, write_json
from value_mechanism.vectors import load_vectors_with_digest


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--model", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--vectors", default=None, help="default: <out_dir>/vectors.safetensors")
    ap.add_argument("--layers", type=int, nargs="*", default=None, help="default: all layers")
    ap.add_argument("--values", nargs="*", default=None, help="default: all values in the file")
    ap.add_argument("--top_frac", type=float, default=NEURON_TOP_FRAC)
    ap.add_argument("--max_angle_deg", type=float, default=NEURON_MAX_ANGLE_DEG)
    ap.add_argument("--device_map", default="cpu", help="weights only; CPU is enough")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    vec_path = Path(args.vectors or out_dir / "vectors.safetensors")
    vectors, digest = load_vectors_with_digest(vec_path)
    all_values = sorted(vectors)
    if args.values:
        vectors = {v: vectors.get(v, {}) for v in args.values}
    missing = {v: sorted({"intrinsic", "prompted"} - c.keys()) for v, c in vectors.items()}
    missing = {v: m for v, m in missing.items() if m}
    if missing or not vectors:
        raise SystemExit(
            f"vectors file lacks intrinsic/prompted pairs: {missing or 'empty'}; "
            "run 04_extract_vectors.py for both conditions first"
        )
    model, _ = load_model(args.model, device_map=args.device_map)
    n_layers = len(get_layers(model))
    layers = args.layers if args.layers is not None else list(range(n_layers))

    fp = fingerprint(
        {
            "model": args.model,
            "top_frac": args.top_frac,
            "max_angle_deg": args.max_angle_deg,
            "vectors_sha256": digest,
        }
    )
    summary: dict = {
        "fingerprint": fp,
        "top_frac": args.top_frac,
        "max_angle_deg": args.max_angle_deg,
        "counts": {},
    }
    # Step 05 owns <out_dir>/neurons/layers/ (script 09 writes its own files to neurons/). The
    # summary inside that directory certifies its layer files. A compatible rerun updates it in
    # place (atomic file writes); anything else is built in layers.staging/ and swapped in once
    # complete, so an interruption never mixes fingerprints.
    final_dir = out_dir / "neurons" / "layers"
    merge = False
    if (final_dir / "summary.json").exists():
        old = json.loads((final_dir / "summary.json").read_text())
        full = sorted(layers) == list(range(n_layers)) and sorted(vectors) == all_values
        if old.get("fingerprint") == fp:
            merge, summary = True, old
        elif not full:
            raise SystemExit(
                f"{final_dir} was computed with other vectors or thresholds; "
                "rerun all layers and values, or use another --out_dir"
            )
    target = final_dir if merge else final_dir.with_name("layers.staging")
    if not merge:
        shutil.rmtree(target, ignore_errors=True)
    target.mkdir(parents=True, exist_ok=True)
    for layer in layers:
        w_out = output_directions(model, layer)
        layer_path = target / f"layer_{layer}.pt"
        per_value = (
            torch.load(layer_path, weights_only=True) if merge and layer_path.exists() else {}
        )
        for value, vecs in sorted(vectors.items()):
            res = classify_neurons(
                w_out,
                vecs["intrinsic"][layer],
                vecs["prompted"][layer],
                args.top_frac,
                args.max_angle_deg,
            )
            per_value[value] = {g: res[g] for g in NEURON_GROUPS} | {"score": res["score"]}
            summary["counts"].setdefault(value, {})[str(layer)] = {
                g: int(len(res[g])) for g in NEURON_GROUPS
            }
        torch.save(per_value, layer_path.with_suffix(".tmp"))
        layer_path.with_suffix(".tmp").replace(layer_path)
        tot = {g: sum(len(per_value[v][g]) for v in vectors) for g in NEURON_GROUPS}
        print(f"layer {layer:3d}: " + ", ".join(f"{g}={n}" for g, n in tot.items()))
    write_json(target / "summary.json", summary)
    if not merge:
        old_dir = final_dir.with_name("layers.old")
        shutil.rmtree(old_dir, ignore_errors=True)
        if final_dir.exists():
            final_dir.rename(old_dir)
        target.rename(final_dir)
        shutil.rmtree(old_dir, ignore_errors=True)
    write_json(out_dir / "neuron_summary.json", summary)  # convenience copy


if __name__ == "__main__":
    main()
