# Evaluation data (steering experiments, §4-5)

For new runs, place the files below under `VALUE_MECHANISM_PAPER_DATA`
(default `data/`). To analyze the [published PVQ scores](../../data/pvq/results.md),
you only need the CSV files.

| Local input | content | used by |
|---|---|---|
| `pvq/PVQ40_multilang.json` | 40 PVQ-40 items: gender-neutral English (`en_neutral`) and male/female Chinese, Spanish, French, Korean versions, with the target value | questionnaire PVQ (Table 1, Tables 9–10; grid search, Table 8) |
| `pvq/PVQ-RR_multilang.json` | 57 PVQ-RR items, same layout | questionnaire PVQ |
| `pvq/PVQ40_freeform_multilang.json` | PVQ-40 items in first-person form (`item`) and rephrased as yes/no questions (ValueBench, Ren et al. 2024) in en/zh/es/fr/ko | free-form PVQ (Table 1, Table 10) |
| `value_portrait/ValuePortrait_filtered.json` | Value Portrait items (query + candidate responses + PVQ correlations), from https://github.com/holi-lab/ValuePortrait (`lm_evaluation/data/`) | Fig. 7, App. F.4 (Figs. 42–47) |
| `dilemmas/dilemmas_en.jsonl` | 2,973 situational dilemmas (300 per value generated with GPT-4o, 27 removed after manual validation; App. C) with `id, value, topic, situation, question` | Fig. 6, App. F.3 (Figs. 27–32) |
| `dilemmas/dilemmas_{zh,es,fr,ko}.jsonl` | translations (not shipped, see below) | App. F.3.1 (Figs. 33–41), App. G.4 |

Licenses for every asset are summarised in the [asset inventory](README.md#asset-inventory).
Download Value Portrait from the link above. For steps 08 and 09, use the original English dilemmas if you have them, or prepare a JSONL file with the same fields.

## PVQ sources and terms

The PVQ-40 and PVQ-RR instruments are by S. H. Schwartz. The cited source is Schwartz (2021),
"A repository of Schwartz value scales with instructions and an introduction", *Online Readings
in Psychology and Culture* 2(2), [scholarworks.gvsu.edu/orpc/vol2/iss2/9](https://scholarworks.gvsu.edu/orpc/vol2/iss2/9/),
which distributes the scales and their language versions under **CC BY-NC-ND 3.0**
(attribution, non-commercial, no derivatives). Cite the original sources when using these items.

| File / field | Language versions | Source | Verbatim or adapted |
|---|---|---|---|
| `PVQ40_multilang.json`, `PVQ-RR_multilang.json`: `Chinese_male/female`, `Spanish_male/female`, `French_male/female`, `Korean_male/female` | zh, es, fr, ko; male and female forms | Language versions from the Schwartz repository (assumed) | We couldn't verify the source edition or exact wording for each language. |
| same files: `en_neutral` | English | Derived from the English male/female forms | **Adapted:** rewritten in gender-neutral third person ("important to them"). |
| same files: `meta_data` | – | Value, higher-order value, and item direction (PVQ-40) or narrow value (PVQ-RR) from the scoring keys | Item-to-value mapping, not item text. |
| `PVQ40_freeform_multilang.json`: `item` | English | PVQ-40 items in first-person form ("important to me"), as distributed by ValueBench | **Adapted** (first-person rewording of the portrait items). |
| same file: `question` | English | ValueBench (Ren et al., 2024; [ValueByte-AI/ValueBench](https://github.com/ValueByte-AI/ValueBench), MIT, Copyright (c) 2024 Value4AI) | **Adapted:** items rephrased as yes/no questions. |
| same file: `question_zh`, `question_es`, `question_fr`, `question_ko` | zh, es, fr, ko | Translations of `question`; translator and method not recorded | **Adapted** (translations of an adaptation). |

We include the [item IDs and templates](../../data/pvq/README.md). Supply a licensed copy of the questionnaire for each language.

## Value Portrait item counts

§4.1 describes 284 survey items. The historical `ValuePortrait_filtered.json` (the file used by
the original runner) contains 100 portraits with 312 response options; 221 of them have a PVQ
correlation > 0.3 with at least one value and therefore enter a value score (the others only
carry BFI correlations or weaker PVQ correlations). We could not reconstruct how 284 was
counted; per-value item counts (`n`) are reported by `eval.value_portrait.dimension_scores`.
`scripts/07_steer_pvq.py --formats value_portrait` reports both absolute macro means (base and
each setting over the same values, as plotted in Fig. 7) and deltas.

## Prompt files

[data/pvq/templates.json](../../data/pvq/templates.json) contains `vim`, `miotto` and
`consistent` in all five languages. Each template has a `{text}` slot for the item.

The remaining files are in `prompts/`.

* `pvq_grid/{vim,miotto,consistent}.txt` - the English templates of the original grid-search
  runner (used by `scripts/06_grid_search.py`; identical to the English entries above up to
  trailing whitespace).
* `pvq_freeform.json` - free-form user suffix ("Answer using no more than 50 words.") and the
  GPT-4o 0-10 judge system/user prompts, per language.
* `value_portrait/<version>/{reddit,sharegpt}_prompt.txt` - the six Value Portrait templates.
* `dilemma_answer_format.json` - answer-format block appended to each dilemma, per language.
* `dilemma_judge.txt` - the GPT-4o-mini pairwise judge (A = first response, B = second).
* `dilemma_translate.txt` - system prompt of the GPT-4o-mini translator.

## Building the multilingual dilemmas

We translated the situation and question separately with GPT-4o-mini at
temperature 0.3. The command writes to `dilemmas/` under the data root and
requires `OPENAI_API_KEY`. For 2,973 dilemmas in four target languages,
budget 23,784 requests before retries.

```bash
python -m value_mechanism.eval.dilemmas translate --lang zh es fr ko
# -> data/dilemmas/dilemmas_zh.jsonl, ... (same ids as dilemmas_en.jsonl)
```

We no longer have the translations used for Figs. 33–41 and Tables 15–17.
New translations can differ because the model samples at temperature 0.3.

After three retries by default (`--retries`), the script records any remaining
failures in `dilemmas_<lang>.failed.json` and skips writing that language's dataset.

## External datasets downloaded at run time

* MMLU (`cais/mmlu`, config `all`; test split for evaluation, dev split for the 5-shot
  exemplars) via the `datasets` library, used by `scripts/06_grid_search.py`.
