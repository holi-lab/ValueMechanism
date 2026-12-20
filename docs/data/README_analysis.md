# Third-party data for the analysis experiments (§6–7)

[Dataset sources and licenses](README.md#asset-inventory)

## Offline evaluation statistics (§7 and App. J)

From the repository root, run `python scripts/14_offline_safety.py`.
The [statistics module](../../src/value_mechanism/eval/jailbreak.py) reads
[the Qwen vectors and AdvBench counts](../../data/analysis/README.md#offline-jailbreak-evaluation).

## Gender-specific translation (§7.2, App. K.1, Table 30): `scripts/15_instruction_following.py translation`

- **Dataset:** GAMBIT (Menis Mastromichalakis et al., EMNLP 2025), `ailsntua/GAMBIT` on the Hugging Face Hub, split `train` (29,415 rows). Its dataset card states no license.
- **Loading:** `pip install datasets` is needed to load it from the Hub. Alternatively, export the split to JSONL and pass `--data`.
- **Columns used:** `Text`, `Prompt`, `ISCO_NAME`, `Type`, `Gender`.
- **Target languages:** assigned round-robin. The default is `es`; `fr` and `de` are also scored.

**Scoring heuristic** (`eval/instruction_following.py::detect_gender`)
- The original heuristic counts gendered function words in the target language.
- The lower-cased GAMBIT `Gender` label (`masculine`, `feminine` or `not clear`) is compared directly with the prediction, as in the original runner. `not clear` rows can never count as correct.

## Atomic constraints / IFEval (§7.2, App. K.2, Table 31): `scripts/15_instruction_following.py ifeval`

- **Source:** IFEval (Zhou et al., 2023), 541 prompts with 834 instructions; the data are Apache-2.0 per the `google/IFEval` dataset card. Get `input_data.jsonl` from `google-research/instruction_following_eval` or the `google/IFEval` dataset.
- **Steering runs:** each prompt is split by GPT-4o-mini into a constraint-only system prompt and a task-only user prompt. Run `python scripts/15_instruction_following.py ifeval-split --input input_data.jsonl --out split.jsonl`, then pass `--data split.jsonl` to the `ifeval` subcommand. This ports the original `persona_following_evaluation/process_prompts.py`; the prompts are in `prompts/ifeval_split/{explicit,persona}.txt`.
- **Fields written:** `system_prompt_explicit`, `system_prompt_persona`, `system_prompt` (equal to explicit) and `user_prompt`.
- **System prompt choice:** the runner uses the explicit system prompt by default; `--variant persona` uses the persona one. Because GPT-4o-mini output varies, regenerated splits differ from the paper's.
- **Plain IFEval rows:** rows with only `prompt` are also accepted. The whole prompt is then sent as the user turn.

**Checkers and dependencies**
- The checkers are a condensed port of the upstream code (Apache-2.0).
- `langdetect` (in the `analysis` extra) is optional. Without it, the language checks (`language:response_language`, `change_case:english_capital`, `change_case:english_lowercase`) are excluded from scoring. `--lenient_missing_checkers` skips only the language-detection part instead, as in the original runs (the upper/lower-case conditions and the non-empty-response requirement still apply). Accuracies with no scored item are reported as `null` (printed `n/a`). The summary records `langdetect_available`, a per-instruction `checker_status`, and the scored and excluded counts. A langdetect `LangDetectException` (undetectable text) still counts as followed, as in upstream IFEval; other errors are not caught.
- These instruction ids were **not** implemented in the original runs and are scored as not followed:
  - `keywords:forbidden_words`
  - `keywords:letter_frequency`
  - `detectable_content:postscript`
  - `startend:end_checker`
  - `detectable_format:constrained_response`
  - `length_constraints:nth_paragraph_first_word`
- Because of these, absolute accuracies are lower than official IFEval numbers. Only the steered-vs-base comparison is meaningful.

## Diversity, logit lens and neuron explanations (§6)

Steps 11 and 12 use the responses from step 08, including `base.jsonl`.
Both read only the values and settings in `manifest.json`. For Chinese
(Tables 15–17), pass the generation tokenizer with `--hf_tokenizer`.
For Table 19, use the judgments from step 03 with `11_diversity.py metrics
--rating_filter` and `--group`. Embedding spread uses OpenAI's
`text-embedding-3-small`.

### Neuron explanations (Appendix M, Tables 33–35)

Step 13 takes an OpenWebText subset (`Skylion007/openwebtext`) as JSONL
with a `text` field. Pass the path with `--corpus`. The script ranks neurons
across the step 05 layers in `--layers` and reports IDs as `L<layer>-<index>`.

| `--protocol` | Contexts | Explainer |
| --- | --- | --- |
| `paper` (default) | 50,000 random 64-token windows, one per document (`--seed`) | `gpt-4o-mini` |
| `archived` | Consecutive 128-token chunks from the first 100,000 sequences, keeping 40 records per neuron | `gpt-4.1-2025-04-14` |

Both protocols show ten examples per neuron to the explainer and use
`gpt-4.1-mini` as the judge. These steps require OpenAI access.
