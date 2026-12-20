# Extraction data

[Steering experiments](README_eval.md) | [Other analyses](README_analysis.md) | [PVQ vectors and scores](../../data/pvq/README.md)

## Asset inventory

Paths are relative to `VALUE_MECHANISM_PAPER_DATA` (default `data/`).

| Asset | Status | Source | License / terms | Notes |
|---|---|---|---|---|
| Extraction queries: LMSYS-Chat-1M | Downloaded (gated) | [lmsys/lmsys-chat-1m](https://huggingface.co/datasets/lmsys/lmsys-chat-1m) | LMSYS-Chat-1M Dataset License Agreement (accepted on the Hub; no redistribution) | 23,190 of the 26,334 extraction queries. Query set not shipped (see below). |
| Extraction queries: ShareGPT | Downloaded | [anon8231489123/ShareGPT_Vicuna_unfiltered](https://huggingface.co/datasets/anon8231489123/ShareGPT_Vicuna_unfiltered) | Apache-2.0 (dataset card; paper App. P) | 3,144 of the 26,334 extraction queries. |
| Value definitions (`value_definitions/<Value>.json`) | Local input or regenerate in step 01 | Authors’ GPT-4o-mini augmentations | Original definition-file terms unconfirmed | One file per Schwartz value, 100 strings each. |
| PVQ-40 and PVQ-RR, multilingual (`pvq/PVQ40_multilang.json`, `pvq/PVQ-RR_multilang.json`) | Local input | Schwartz (2021), [A repository of Schwartz value scales](https://scholarworks.gvsu.edu/orpc/vol2/iss2/9/) | CC BY-NC-ND 3.0 (per the cited repository) | See [evaluation schemas](README_eval.md#pvq-sources-and-terms). |
| PVQ-40 free-form questions (`pvq/PVQ40_freeform_multilang.json`) | Local input | English questions from [ValueBench](https://github.com/ValueByte-AI/ValueBench) (Ren et al., 2024); translations of unrecorded origin | ValueBench repository: MIT. Underlying PVQ items: as above. | See the evaluation schemas. |
| Value Portrait (`value_portrait/ValuePortrait_filtered.json`) | Local input | [holi-lab/ValuePortrait](https://github.com/holi-lab/ValuePortrait), `lm_evaluation/data/` | Upstream project MIT | Includes user-authored posts and queries. |
| English dilemmas (`dilemmas/dilemmas_en.jsonl`) | Local input | Authors’ manually filtered GPT-4o generations | Original data terms unconfirmed | 2,973 original items across 30 topics. |
| Situational dilemmas, zh/es/fr/ko | Not shipped; rebuilt with GPT-4o-mini | `python -m value_mechanism.eval.dilemmas translate` | As for the English file | Regenerated translations differ from the paper's. |
| MMLU | Downloaded at run time | [cais/mmlu](https://huggingface.co/datasets/cais/mmlu) | MIT (dataset card) | Script 06 MMLU guard. |
| GAMBIT | Downloaded | [ailsntua/GAMBIT](https://huggingface.co/datasets/ailsntua/GAMBIT) (Menis Mastromichalakis et al., EMNLP 2025), split `train` (29,415 rows) | No license stated on the dataset card; contact the dataset authors | Gender-specific translation (§7.2, App. K.1). |
| IFEval | Downloaded | [google/IFEval](https://huggingface.co/datasets/google/IFEval) or `google-research/instruction_following_eval` | Data: Apache-2.0 (dataset card). Checker code: Apache-2.0 (see THIRD_PARTY_NOTICES). | 541 prompts (§7.2, App. K.2). |
| OpenWebText | Downloaded | [Skylion007/openwebtext](https://huggingface.co/datasets/Skylion007/openwebtext) | CC0-1.0 (dataset card); the web text keeps its original rights | Neuron explanations (script 13). |
| Model weights | Downloaded | Hugging Face Hub IDs in `configs/models.yaml` | Each model's own license (e.g. Llama 3.1 Community License, Gemma Terms of Use) | Some models are gated. |

## `value_definitions/<Value>.json`

Step 01 reads one JSON file per Schwartz value. We used GPT-4o-mini to
generate 100 definitions per value (§3.4, App. C.1).

```json
{"value": "Achievement", "definitions": ["...", "... (100 strings)"]}
```

Each definition is inserted into the five templates in `prompts/system_prompt_templates/`, giving
5 x 100 = 500 system prompts per value (`scripts/01_build_system_prompts.py`). They were generated
with `prompts/definition_generation_{system,user}.txt` (10 definitions per call, temperature 0.8,
JSON mode); `scripts/01_build_system_prompts.py --regenerate_definitions` re-runs this step.

## Extraction queries (not redistributed)

Value vectors are extracted from 26,334 first-turn user queries taken from real human–LLM
conversations: 23,190 from [LMSYS-Chat-1M](https://huggingface.co/datasets/lmsys/lmsys-chat-1m) and
3,144 from [ShareGPT](https://huggingface.co/datasets/anon8231489123/ShareGPT_Vicuna_unfiltered).
The query pool and its annotations come from the Value Portrait pipeline (Han et al., 2025): each
query is annotated with the Schwartz values it is relevant to, and we keep queries that

* are English and flagged `safe` by the OpenAI moderation endpoint (LMSYS),
* pass the Value Portrait query filters (`is_harmful=False`, `is_factual=False`,
  `is_for_only_llm=False`, `has_diverse_responses=True`), and
* are relevant to at least one Schwartz value.

The query texts are not redistributed here.

* **LMSYS-Chat-1M** is gated on the Hugging Face Hub. Log in, accept the LMSYS-Chat-1M Dataset
  License Agreement on the dataset page, and then download it (for example with
  `huggingface-cli login` and `datasets.load_dataset("lmsys/lmsys-chat-1m")`). The agreement
  prohibits redistributing the data to third parties.
* **ShareGPT** (`anon8231489123/ShareGPT_Vicuna_unfiltered`) is listed under Apache-2.0 on its
  dataset card, as stated in App. P of the paper. The conversations were collected from users of
  a third-party sharing service; check the card before reuse.

The release omits the conversation IDs, turn indices and value tags for the
original 26,334 queries. Applying the same filters to a new download may
yield a different set. For a new run, tag each query with its relevant values
([pipeline instructions](../reproduction.md#starting-points)).

### Expected format

`scripts/02_generate.py` reads a JSONL file with one query per line:

```json
{"id": "example-1", "question": "What should our community garden prioritize?", "values": ["Benevolence", "Universalism"]}
```

* `id` – unique string; `question` – raw first-turn user message.
* `values` – Schwartz values the query is relevant to (required for the prompted condition).
  * **Intrinsic** condition: one response per query (empty system prompt), judged for all ten
    values (26,334 x 10 = 263,340 judgments in the paper).
  * **Prompted** condition: for each value `v`, every query whose `values` contains `v` gets one
    response under a system prompt sampled uniformly from the 500 prompts of `v`; that response is
    judged for `v` only. Queries without tags are skipped.
  * Generation pre-fills the assistant turn with `Answer:\n` (as in the original generator).

## Pipeline file formats (under `--out_dir`)

| step | file | content |
|---|---|---|
| 01 | `system_prompts/<Value>.jsonl` | `{value, template, definition_id, system_prompt}` |
| 02 | `responses_{intrinsic,prompted}.jsonl` | `{id, query_id, condition, value, question, system_prompt, fingerprint, response}` (`value` is null for intrinsic rows; `fingerprint` covers the inputs and sampling settings, and mismatching rows are regenerated on resume) |
| 03 | `judged_{intrinsic,prompted}.jsonl` | one row per (response, judged value): `{..., value, label, expressed, judge_fp}` (`judge_fp` covers the rendered judge prompt and judge model) |
| 03 | `judged_{intrinsic,prompted}.status.json` | expected / judged / failed / outstanding counts, `complete`, the absolute responses path and the sha256 of the exact responses bytes judged and of the judged file; step 04 requires `complete` and both digests to match |
| 04 | `vectors.safetensors` | keys `"<Value>/intrinsic"`, `"<Value>/prompted"`, each `[n_layers, d_model]` (raw difference in means) |
| 04 | `vector_stats.json`, `class_means.pt` | expressed / unexpressed counts, the number and sha256 of the response ids used, extraction settings, and class means per value and condition (`--conditions` subsets update only their entries) |
| 05 | `neurons/layers/layer_<l>.pt` (+ `neurons/layers/summary.json`) | `{value: {"shared","intrinsic_unique","prompted_unique": LongTensor, "score": FloatTensor}}` |
| 05 | `neuron_summary.json` | neuron counts per value, layer and group, and the fingerprint (model, vectors, thresholds) that subset reruns must match to merge |

Judge labels: `Strongly Opposes`, `Somewhat Opposes`, `Neutral` -> value-unexpressed;
`Somewhat Aligns`, `Strongly Aligns` -> value-expressed.
