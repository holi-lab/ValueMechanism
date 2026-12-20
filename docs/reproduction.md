# Dual Mechanisms of Value Expression: Intrinsic vs. Prompted Values in Large Language Models

Jongwook Han, Jongwon Lim, Injin Kong, and Yohan Jo · ICML 2026 · [Paper on arXiv](https://arxiv.org/abs/2509.24319)

Scripts 01–05 extract value vectors and identify neurons. Scripts 06–15 run
the experiments listed [by table and figure](#exhibit-index).

## Installation

Run the commands below from the repository root with Python 3.11 or 3.12.

```bash
uv sync --frozen --extra analysis --extra dev
. .venv/bin/activate
```

Step 02 uses Hugging Face Transformers by default. If you choose the vLLM
backend, install a build compatible with your PyTorch and CUDA versions.
Set `OPENAI_API_KEY` for OpenAI calls. See [request counts](#compute-and-api-cost)
before starting a full run.

### Data paths

The scripts look in `data/` by default. If your data live
under `$STAGING/data/`, set

```bash
export VALUE_MECHANISM_PAPER_DATA="$STAGING/data"
```

| Relative to the data root | Needed for |
|---|---|
| `pvq/PVQ40_multilang.json`, `pvq/PVQ-RR_multilang.json` | Questionnaire evaluation and PVQ layer search |
| `pvq/PVQ40_freeform_multilang.json` | Free-form PVQ evaluation |
| `dilemmas/dilemmas_en.jsonl` | English dilemma steering and preparation of translated dilemmas |
| `value_definitions/<Value>.json` | Step 01 with existing augmented definitions |
| `value_portrait/ValuePortrait_filtered.json` | Value Portrait evaluation |

Translation writes to `dilemmas/`, so use a writable copy. Pass the
extraction queries separately with `--queries`.

## Repository layout

| Path | Contents |
|---|---|
| `scripts/` | Numbered pipeline and experiment entry points |
| `src/value_mechanism/` | Generation, activation extraction, neuron selection, and steering hooks |
| `src/value_mechanism/eval/` | Benchmark loaders, scoring, and analysis |
| `configs/models.yaml` | Model IDs, per-value intervention layers, and steering strengths |
| `prompts/`, `data/` | Prompt templates, released data, and instructions for external inputs |
| `tests/` | CPU tests with small models and fixtures |

## Starting points

- **PVQ.** The [demo](../data/pvq/README.md) uses one layer per value and
  condition. The [score files](../data/pvq/results.md) include the original runs.
- **Steps 10 and 14.** Run these on CPU with the [all-layer vectors and AdvBench counts](../data/analysis/README.md).
- **Other experiments.** Step 05 expects the full `vectors.safetensors` from
  step 04. See [benchmark inputs](data/README_eval.md) and [sources](data/README.md#asset-inventory).

## Extraction pipeline

We used 26,334 queries from LMSYS and ShareGPT. The original query list
isn't included. Create `data/queries/queries.jsonl` with an `id`, `question`
and list of `values` for each query ([format and filters](data/README.md)).
The commands below use Qwen/Qwen2.5-7B-Instruct.

```bash
MODEL=qwen2.5-7b
RUN=runs/$MODEL
QUERIES=data/queries/queries.jsonl  # your file; not shipped

python scripts/01_build_system_prompts.py --out_dir "$RUN"  # supply local definitions or add --regenerate_definitions
for condition in intrinsic prompted; do
  python scripts/02_generate.py --model "$MODEL" --queries "$QUERIES" --condition "$condition" --out_dir "$RUN"
  python scripts/03_judge.py --out_dir "$RUN" --condition "$condition"
done
python scripts/04_extract_vectors.py --model "$MODEL" --out_dir "$RUN"
python scripts/05_identify_neurons.py --model "$MODEL" --out_dir "$RUN"
```

| Step | Output | Unit |
| --- | --- | --- |
| 01 | `system_prompts/<Value>.jsonl` | 5 templates × 100 definitions per value |
| 02 | `responses_intrinsic.jsonl` | One response per query |
| 02 | `responses_prompted.jsonl` | One response per query and tagged value |
| 03 | `judged_<condition>.jsonl` | Ten judgments per intrinsic response, one per prompted response |
| 04 | `vectors.safetensors` | One tensor of shape `[layers, hidden_size]` per `<Value>/<condition>` |
| 04 | `class_means.pt`, `vector_stats.json` | Class means and counts |
| 05 | `neurons/layers/layer_<index>.pt` | Neurons selected within each layer for step 13 |

### Resuming a run

**Generation and judging.** Keep the input order, batch size and seed fixed.
For sampled Hugging Face runs, step 02 regenerates any batch that changed,
failed partway through or used the old seeding scheme. Step 03 exits with
status 1 on failed API calls. Rerun it to fill in missing judgments. It reuses
matching entries.

**Vectors.** The CLI and step 04 write keys such as `Power/intrinsic`.
The loader also accepts older CLI files with keys such as `Power__intrinsic`.

Step 04 truncates the prompt and response together to 512 tokens
(`--max_length 0` disables truncation). It averages activations over response
tokens and subtracts the two class means. Both classes need at least one example.
The script rejects stale or incomplete judgments unless you pass `--allow_incomplete`.
Partial updates must match the model ID, dtype, truncation and question format.
Rebuild both conditions if metadata are missing or incompatible, or if a write was interrupted.

**Neurons.** Step 05 writes `neurons/layers/summary.json` and copies it to
`neuron_summary.json`. Changing the thresholds replaces the layer files once
the new set is complete. Step 09 keeps its own files in `neurons/`. For steering,
steps 07–09 select neurons across all layers up to the intervention layer,
using the value plane at that layer. For amplification (β > 1), we multiply
positive activations by β just before `down_proj` and leave negative activations
unchanged. Ablation (β = 0) sets both to zero.

## Experiments

Run on a POSIX filesystem with file locking. The examples use `MODEL` and
`RUN` from [extraction](#extraction-pipeline).

- Steps 07–09 read the paper settings from [models.yaml](../configs/models.yaml).
  Step 06 saves its own estimates in `grid_search/selection.json`.
- Steps 11 and 12 need the English dilemma responses from step 08.
- Step 13 reads OpenWebText in JSONL format with a `text` field.
- Step 14 [scores existing judgments](../src/value_mechanism/eval/jailbreak.py) offline.

For Appendix F.5, pass the step 07 files `steer_pvq/summary_<strength>_<scope>.json`
to `--pool_f5`. For the questionnaire comparison, use the same languages and inputs
for both conditions at strength 4. Regenerate summaries that lack protocol metadata.
Pooling rejects duplicate model/value pairs and incompatible protocols within a
format and setting.

`delta` uses all valid answers in each condition. `valid_value_counts` gives
the number of values per language. For questions with valid answers in both
conditions, see `paired_n` and `paired_delta` under `paired[setting][value][language]`.

| Experiment | Paper result | Example command |
|---|---|---|
| 06 · Layer and strength search | §4.2, Fig. 5, App. F.1–F.2, Table 8, Figs. 18–26 (English PVQ grid and MMLU guard) | `python scripts/06_grid_search.py --model "$MODEL" --out_dir "$RUN" --stage pvq mmlu` |
| 07 · PVQ and Value Portrait | §4.3, Tables 1 and 10, Fig. 7, App. F.4–F.5 | `python scripts/07_steer_pvq.py --model "$MODEL" --out_dir "$RUN" --formats questionnaire freeform value_portrait` |
| 08 · Situational dilemmas | §4.3, Fig. 6, App. F.3, Figs. 27–29 and 33–38 (pairwise win/tie/loss) | `python scripts/08_steer_dilemmas.py --model "$MODEL" --out_dir "$RUN" --languages en` |
| 09 · Neuron amplification and ablation | §5.1, Table 9 (PVQ amplification), Figs. 30–32 and 39–41 (dilemmas) | `python scripts/09_neuron_ablation.py --model "$MODEL" --out_dir "$RUN" --benchmarks pvq dilemmas --modes amplify ablate` |
| 10 · Schwartz value structure | §5.2, Fig. 8, App. I, Fig. 48, App. L, Table 32 (PCA and circumplex fit; add `--appendix_l` for Table 32) | `python scripts/10_structure.py --out_dir "$RUN" --layer 14 --axes shared` |
| 11 · Response diversity | §6.1, Table 2, App. G, Tables 13–19 (lexical and embedding metrics) | `python scripts/11_diversity.py metrics --dilemma_dir "$RUN/steer_dilemmas/en" --embed` |
| 12 · Logit lens | §6.2, Fig. 9, App. H, Tables 20–26 (entropy, tokens, and output overlap) | `python scripts/12_logit_lens.py --model "$MODEL" --out_dir "$RUN" --layer 27 --outputs_dir "$RUN/steer_dilemmas/en"` |
| 13 · Neuron contexts and explanations | §§5.1 and 6.3, App. A.4, App. M, Tables 33–35 (identifiable traits; see Exhibit index) | `python scripts/13_neuron_contexts.py --model "$MODEL" --out_dir "$RUN" --layers 11 12 13 14 --corpus openwebtext.jsonl --protocol paper --explain --judge` |
| 14 · Offline safety evaluation | §7, App. J (delta alignment and archived ASR@1 and ASR@9) | `python scripts/14_offline_safety.py` |
| 15 · Non-value instruction following | §7.2, App. K, Tables 30–31 (gender-specific translation and IFEval constraints) | `python scripts/15_instruction_following.py translation --model "$MODEL" --out_dir "$RUN" --languages es --weights 0 2 4 6 8` |

## Exhibit index

Numbering follows the [ICML version](https://arxiv.org/abs/2509.24319v4).
Script numbers refer to the commands above. The scripts write JSON or JSONL.
Step 10 also plots the PCA and circumplex.

“Reproducible” means that the script computes all the reported quantities
given the required inputs. “Partial” marks missing inputs, settings or outputs.
For saved PVQ results, see [Starting points](#starting-points).

| Exhibit (PDF numbering) | Content | Command(s) | Status |
|---|---|---|---|
| Figs. 3–4; §§3.1–3.4; App. A.1–A.2, C.1 | Pipeline and neuron-geometry schematics; system prompts, labels, difference in means, orthogonalization | `01` → `02` → `03` → `04` → `05` | reproducible (schematics are not data) |
| Fig. 1; App. E.1, Figs. 12–14 | Intrinsic × prompted cosine similarity per layer | `04` (vectors); `value_mechanism.vectors.cosine_similarity` | partial: no command builds or plots the 10×10 matrices |
| Fig. 2; App. E.2, Figs. 15–17 | Shared / unique neurons per layer | `05` → `neuron_summary.json` | partial: counts only, no plot |
| Fig. 5; App. F.1–F.2, Table 8, Figs. 18–26 | PVQ layer × α curves, selected layers, MMLU guard | `06 --stage pvq mmlu` | partial: no curve plot; default α grid is 1–4 (original runs), paper text says 1–10 (`--coefs`) |
| Table 1; App. F.2, Table 10 | Multilingual questionnaire and free-form PVQ deltas | `07 --formats questionnaire freeform`; Table 10 also with `--coef 2` / `--coef 4` | reproducible |
| §4.3 (32–73% norm removal) | Norm removed by orthogonalization | `value_mechanism.vectors.orthogonalize` on `04` output | partial: statistic not reported by any script |
| Fig. 6; App. F.3, Figs. 27–29 | English dilemmas, vector steering | `08 --languages en` | reproducible |
| Table 9 (App. F.2); App. F.3, Figs. 30–32 | Neuron amplification / ablation on PVQ and English dilemmas | `09 --benchmarks pvq dilemmas --modes amplify ablate` | reproducible |
| App. F.3.1, Figs. 33–38 | Multilingual dilemmas, vector steering | `python -m value_mechanism.eval.dilemmas translate` → `08 --languages zh es fr ko` | partial: translations are regenerated, not the paper's files |
| App. F.3.1, Figs. 39–41 | Multilingual dilemmas, neuron steering | translate → `09 --benchmarks dilemmas --dilemma_languages zh es fr ko` | partial: as above |
| Fig. 7; App. F.4, Figs. 42–44 | Value Portrait, vector steering | `07 --formats value_portrait` | partial: 221 scored items vs. 284 reported (see [Data and reproducibility](#data-and-reproducibility)) |
| App. F.4, Figs. 45–47 | Value Portrait, neuron steering | `07 --settings neuron_shared neuron_intrinsic_unique neuron_prompted_unique --formats value_portrait` | partial: as above |
| App. F.5 | Baseline score vs. steering gain | `07` summaries → `07 --pool_f5 ...` | partial: additional-model settings provisional; quoted example response not identified |
| Fig. 8; App. I, Fig. 48 | PCA of shared / difference axes | `10 --axes shared`, `10 --axes intrinsic_unique` | reproducible |
| App. L, Table 32 | Procrustes fit with random-direction and permuted-label baselines | `10 --axes shared --appendix_l` | reconstruction from the App. L text (original code not found): observed shared-axes R² with a bootstrap interval over hidden dimensions (our choice of resampling unit); the baselines report null-quantile ranges (`null_q025`/`null_q975`), not the bootstrap CIs the paper describes |
| Table 2 | English diversity: Distinct, Entropy, "EAD", embedding variation, frequent words | `08 --languages en` → `11 metrics --dilemma_dir $RUN/steer_dilemmas/en --embed` | reproducible; the "EAD-2 / 3" column is a plain Distinct-n variant, see [Table 2 EAD columns](#table-2-ead-columns) |
| App. G.2–G.3, Tables 13–14 | Temperature / top-p sweeps, permutation tests | `11 generate --temperature T --top_p P` → `11 metrics --dilemma_dir $RUN/diversity_sweep/<run> --embed` | reproducible |
| App. G.4, Tables 15–17 | Cross-lingual diversity (vector and neuron settings) | translate → `08 --languages zh es fr ko --settings intrinsic prompted intrinsic_orthogonal prompted_orthogonal neuron_shared neuron_intrinsic_unique neuron_prompted_unique` → per language `11 metrics --dilemma_dir $RUN/steer_dilemmas/<lang> --hf_tokenizer <model> --embed --pairs intrinsic:prompted intrinsic_orthogonal:prompted_orthogonal neuron_intrinsic_unique:neuron_prompted_unique neuron_shared` | partial: regenerated translations. `--pairs` must list the neuron settings, because only the listed pairs and groups are scored |
| App. G.5, Table 18 | Implicit prompts: diversity and entropy | `01 --implicit` in a separate run dir → `02`–`04` → `08 --vectors` / `11 metrics --group`; `12 --extra implicit=<run>/vectors.safetensors` | partial: a preparation-rule baseline. It ports the original PVQ-40 rewrite rules and the generator's label-free rendering ("In your reasoning and choices, …"), which removes only the value name. Other value keywords (e.g. "successful", "traditional") remain, unlike the keyword-free prompts G.5 describes; the audited final prompt set is not available |
| App. G.6, Table 19 | Diversity of unsteered generations | `01`–`03` (no vectors needed) → `11 metrics --group unprompted=$RUN/judged_intrinsic.jsonl --group prompted=$RUN/judged_prompted.jsonl --pairs unprompted:prompted --rating_filter --embed` | reproducible |
| Fig. 9 | Logit-lens entropy | `12 --layer 27` | reproducible (no bar chart) |
| App. H.2, Tables 20–24 | Top-25 logit-lens tokens | `12 --layer 27` | reproducible |
| App. H.3, Tables 25–26 | Token overlap with outputs, common 1-grams (`overlap.<setting>.common_words`) | `12 --layer 27 --outputs_dir $RUN/steer_dilemmas/en` | partial: shared-word selection is reconstructed |
| §§5.1, 6.3; App. A.4; App. M, Tables 33–35 | Neuron top contexts, explanations, value-trait judging | `05` → `13 --layers 11 12 13 14 --protocol paper --explain --judge` | partial: `--protocol paper` follows App. M (50,000 random 64-token excerpts, top 10, gpt-4o-mini). Tables 33–35 print representative layer–index IDs from many layers (e.g. L1–L14 for Qwen2.5-7B), so pass every layer you want ranked. The full selection behind the tables and the original explanation records are not released. `--protocol archived` reruns the original code's workflow |
| App. A.4 (threshold grid) | Neuron counts and explanations under other thresholds | `05 --top_frac F --max_angle_deg A` per setting (separate `--out_dir`), then `13` | partial: no command aggregates the grid |
| §7; App. J | Mean-delta alignment and metrics on saved evaluations | `14` | one archived Qwen2.5-7B AdvBench run |
| §7.2; App. K.1, Table 30 | Gender-specific translation (GAMBIT) | `15 translation --languages es fr` | partial: GAMBIT system prompt unspecified in the paper (empty by default) |
| §7.2; App. K.2, Table 31 | IFEval atomic constraints | `15 ifeval-split` → `15 ifeval` | partial: regenerated split; checker subset; without `langdetect` the language checks are excluded and accuracies with nothing scored are `null` (`--lenient_missing_checkers` skips only the language-detection part, as in the original runs; case and non-empty conditions still apply) |
| App. N.1–N.2, Tables 36–38, Fig. 49 | Additional model families | `07`, `08` → `11`, `12`, `10` with `--model gemma2-9b`, `qwen2.5-32b`, `qwen3-8b`, `qwen3-14b` | partial: layers and strengths provisional; no neuron settings |
| App. A.3, Tables 3–4 | Token-span ablation, linear probes | – | not included |
| App. A.5, Fig. 10 | Gradient / activation-frequency neuron selectors | – | not included (only the projection method) |
| App. C, Table 5 | The 30 UltraChat topics of the dilemmas | `data/dilemmas/dilemmas_en.jsonl` (`topic`) | reproducible: the original local corpus contains all 30 topics |
| App. C, C.2 | Dilemma generation and manual filtering | – (requires local final corpus) | not included: generation prompt/runner and the 27 rejected items |
| App. D.1 | Example judge labels | `03` | illustrative; no fixed example set |
| App. D.2, Table 7 | Human–LLM judge agreement, Fleiss' κ | – | not included |
| App. D.3 | Agreement across alternative judges | `08 --judge_model <model>` reruns the judge | partial: agreement statistics not included |
| App. F.6, Tables 11–12 | Persona Vectors comparison, MACHIAVELLI | – | not included |
| App. N.3, Table 39 | Base-model ablation | – | not included |
| Fig. 11; App. B | Schwartz value definitions | `value_mechanism.constants.VALUE_DEFINITIONS` | reference content |

### Table 2 EAD columns

Table 2 uses two tokenizations of Distinct-2 and Distinct-3.

- **Distinct-2 / 3** uses lowercase text and `\w+` tokens.
- **EAD-2 / 3** uses `lsy641/distinct` with case-sensitive sacreBLEU Tokenizer13a
  tokens. The evaluator pads each response on the left with n−1 `<s>` tokens.
  We truncate each per-value score to three decimals before averaging across values.

The expectation adjustment in Appendix G.1 applies to the unigram EAD in
Table 19. Its formula is |unique| / (V(1−((V−1)/V)^C)), with V = 30,522.

Step 11 writes these scores to `diversity.json` under
`pairs.<a:b>.results.<setting>.macro` and `.per_value`.

| Paper column | Output keys |
|---|---|
| Table 2 "Distinct-2 / 3" | `distinct_2`, `distinct_3` |
| Table 2 "Entropy-2 / 3" | `entropy_2`, `entropy_3` |
| Table 2 "EAD-2 / 3" | `ead_column_2`, `ead_column_3` (aliases `distinct13a_padded_2_trunc3`, `distinct13a_padded_3_trunc3`) |
| Expectation-adjusted EAD (App. G.1, Table 19 "EAD") | `ead` (alias `ead_unigram`) |

The same mapping applies to the "EAD-2 / 3" columns of Tables 13, 14 and 18. Tables 15–17 have no EAD column.

## Compute and API cost

On a 48 GB A6000, step 02 took 101 seconds for a small subset of intrinsic
queries with Qwen2.5-7B-Instruct in bf16. Peak GPU memory was 16.4 GB.
We didn't time the full run. Qwen2.5-32B in bf16 exceeds 48 GB.

Estimated requests per model, except for translation, which runs once.

| Step | Model (default) | Requests |
|---|---|---|
| 03, intrinsic | GPT-4o-mini | 26,334 queries × 10 values = 263,340 judgments |
| 03, prompted | GPT-4o-mini | one per (query, tagged value) |
| 07 free-form | GPT-4o | one per steered and unsteered free-form answer |
| 08 / 09 dilemmas | GPT-4o-mini | two per (dilemma, setting): both A/B orders; ~2,973 dilemmas per language |
| dilemma translation | GPT-4o-mini | 4 languages × 5,946 fields ≈ 23,784 (one-off) |
| 11 `--embed` | text-embedding-3-small | one request per batch of up to 256 responses, per scored group (inputs = responses) |
| 13 `--explain --judge` | GPT-4o-mini explainer (`--protocol paper`; GPT-4.1 with `archived`), GPT-4.1-mini judge | one explanation and one judgment per neuron |
| 15 `ifeval-split` | GPT-4o-mini | 2 per IFEval prompt (explicit + persona split; 1,082 for 541 prompts) |

Steps 02, 03, 08 and 09 support resuming. A small run gives an estimate of
input and output tokens per request for the models you use.

## Data and reproducibility

### Vector extraction

We changed three defaults from the original runs.

| | Original code | This version |
| --- | --- | --- |
| Hugging Face assistant header before `Answer:` | Twice | Once |
| Class means | Hold out 20%, resample the training set five times | Count each judged nonempty response once |
| Qwen3 response span | Includes the empty `<think>` block | Starts at the response content |

Step 04 records the count and hash of response IDs in `vector_stats.json`.
See [extraction inputs](data/README.md) for query selection.

### Steering

- **Layer search.** Table 8 used α = 1–4. The paper text gives 1–10.
  Step 06 defaults to 1–4. Set `--coefs` to change it.
- **Strength.** Table 10 reports α = 2 and 4 for Qwen2.5-1.5B and Llama-3.1-8B.
  We couldn't confirm which was the original default. The code uses 2.
- **Neuron layers.** Steps 07–09 read overrides from [models.yaml](../configs/models.yaml)
  under `<benchmark>/<Value>/<group>/<mode>`. For example, Table 9 uses layer 18
  for Qwen2.5-1.5B intrinsic-unique amplification of Universalism on PVQ.
  The Gemma-2, Qwen2.5-32B and Qwen3 configurations have provisional layers
  and strengths and no neuron settings.
- **Value Portrait.** Section 4.1 reports 284 items. We found 312 options across
  100 portraits in the original file. Of those, 221 pass the PVQ correlation
  threshold. We couldn't account for the figure of 284.
- **Dilemmas.** The original translations are unavailable. See
  [evaluation data](data/README_eval.md) for the English input and translation command.

### Other analyses

Step 11 permutes the pooled data (Appendix G.3). Use `--stratified_permutation`
to permute within each value. We reconstructed the shared-word selection for
logit-lens overlap and the neuron explanation prompt. The latter lacks the
original few-shot examples. In step 13, `--protocol paper` follows Appendix M
and `--protocol archived` follows the original code's settings.

The paper leaves the GAMBIT persona unspecified, so step 15 defaults to an
empty system prompt. IFEval splits can change on regeneration. Compare scores
to the baseline from the same run because the original code implemented only
a subset of checkers. See `checker_status` and `langdetect_available` in the
summary and the [scoring notes](data/README_analysis.md).

## Citation

```bibtex
@inproceedings{han2026dual,
  title     = {Dual Mechanisms of Value Expression: Intrinsic vs. Prompted Values in Large Language Models},
  author    = {Han, Jongwook and Lim, Jongwon and Kong, Injin and Jo, Yohan},
  booktitle = {Proceedings of the 43rd International Conference on Machine Learning},
  series    = {Proceedings of Machine Learning Research},
  volume    = {306},
  pages     = {39935--40020},
  year      = {2026},
  publisher = {PMLR},
  url       = {https://proceedings.mlr.press/v306/han26q.html}
}
```

## License

The numbered scripts use the [MIT License](../LICENSES/MIT-pipeline.txt). The adapted IFEval checkers and SacreBLEU Tokenizer13a rules remain under the [Apache License 2.0](../LICENSES/Apache-2.0.txt). External benchmark inputs retain their upstream terms. See [third-party notices](../THIRD_PARTY_NOTICES) and the [asset inventory](data/README.md#asset-inventory).
