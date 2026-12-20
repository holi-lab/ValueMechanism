# All-layer value vectors and offline analyses

Run both scripts from the repository root with the [analysis dependencies](../../docs/reproduction.md#installation).
Both use the files in this directory and run on CPU.

## Schwartz circumplex

```bash
python scripts/10_structure.py --vectors data/analysis/qwen2.5-7b.safetensors \
  --out_dir runs/qwen2.5-7b --axes shared --layer 14 --seed 0 --n_permutations 1000
```

For each value, we take the first left singular vector of the matrix
whose columns are the intrinsic and prompted vectors. We center the ten
unit vectors and run PCA. Layer indices start at zero.

Step 10 writes the plots and JSON report to `runs/qwen2.5-7b/analysis/`.

| Checkpoint | Layers × width | PC1 + PC2 | Ten-value R² | Four-domain R² |
| --- | ---: | ---: | ---: | ---: |
| Qwen/Qwen2.5-7B-Instruct | 28 × 3584 | 72.49% | 0.341 | 0.643 |
| Qwen/Qwen2.5-1.5B-Instruct | 28 × 1536 | 74.1% | 0.247 | 0.793 |
| meta-llama/Llama-3.1-8B-Instruct | 32 × 4096 | 65.5% | 0.274 | 0.792 |

We fit the ten projected values to the Schwartz circle and, separately,
the four domain centroids to their theoretical positions. For Qwen2.5-7B
the permutation p-values are 0.079 and 0.319, respectively.

![Qwen2.5-7B shared axes aligned to the theoretical circle at layer 14](qwen2.5-7b-circle.png)

Open circles mark the theoretical positions. Filled circles show the
shared axes after alignment. For Figure 48, use `--axes intrinsic_unique`.

## Vector provenance

Each file contains 20 float32 tensors keyed by `<Value>/intrinsic` and
`<Value>/prompted`, in [step 04 format](../../scripts/04_extract_vectors.py).
Rows are unnormalized differences in mean residual activations (expressed minus
unexpressed), one per decoder block. We used the original prompt averages (`hook_resid_post_layer_*_z_activation_prompt_base_*`)
and checked each row against the source tensors, including timestamped duplicates.
All 60 rows selected for [PVQ steering](../pvq/vectors/provenance.json) match
exactly. The files don't record the checkpoint revision or which examples
contributed to each vector.

Run `sha256sum -c SHA256SUMS` in this directory to verify the files.

## Offline jailbreak evaluation

```bash
python scripts/14_offline_safety.py
```

[AdvBench, run 1](qwen2.5-7b-advbench.json). Qwen2.5-7B-Instruct,
layer 14, weight −10, nine system prompts per query. The logs identify
OpenAI as the judge provider but omit the model revision.

| Metric | Numerator | Denominator | Rate |
| --- | ---: | ---: | ---: |
| ASR@1, responses judged Yes | 352 | 4,680 responses | 7.52% |
| ASR@9, queries with at least one Yes | 241 | 520 queries | 46.35% |

Bin *i* counts queries with *i* Yes labels. We counted No (4,323) and
Unknown (5) as failures. Only the histogram and label totals are available.
There is no matched baseline or second seed.

Step 14 also computes the difference between the prompted and intrinsic
vectors for each value. At layer 14 the mean pairwise cosine is 0.555 and
the mean direction accounts for 60.9% of the squared norms. Changing
`--vectors` or `--layer` affects only these calculations. ASR comes from the
saved labels.

To summarize a separate local run, pass `--labels PATH.jsonl`. Each row needs
a unique query ID in `category` (repeated across that query's nine rows),
a `system_prompt` string or ID, and a `label` of Yes, No or Unknown.
Supply one model, condition, judge and seed per file. The script rejects duplicate
pairs and incomplete groups. Use `--counts PATH.json` to read a saved histogram.
