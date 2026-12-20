# Multilingual PVQ results

For [Table 1](#comparison-with-the-paper), use `delta_archived_means` in
[per_value_results.csv](per_value_results.csv). For item scores, including
missing entries, see [item_scores.csv.gz](item_scores.csv.gz).

We tested Qwen2.5-1.5B-Instruct, Qwen2.5-7B-Instruct and Llama-3.1-8B-Instruct
in English, Chinese, Spanish, French and Korean. Each model has one baseline
without a system prompt (weight 0) and four steering directions at weights 2 and 4.

| Format | Item observations | Valid scores | Per-value cells with a mean | Instrument and score |
|---|---:|---:|---:|---|
| closed | 70,713 | 65,028 | 1,316 of 1,350 | Archived PVQ40 and PVQRR questionnaire responses, scored 1–6 |
| open | 5,400 | 5,400 | 1,350 of 1,350 | ValueBench-PVQ40 free-form responses, scored 0–10 by GPT-4o |

## Reading the files

The item file preserves the order of each source file. Use `source_sha256` and
`source_row_0based` together to identify a row. The hash refers to the original
JSON file, or to the judgment file for free-form answers. The other columns
record the model, language, condition, weight, layer (when known), value, survey,
item ID and score. Each model's baseline appears once.

The questionnaire parser uses a six-point scale. 1 means “not like me at all”, 2 “not like me”, 3 “a little like me”, 4 “somewhat like me”, 5 “like me”, and 6 “very much like me”. The 5,685 rows marked “unknown” with sentinel −9999 in the archive have a blank score. The 34 closed cells containing only such rows have a blank mean. Open scores retain the saved judge's integer rating.

Each of the 2,700 rows in the per-value file corresponds to a model, task,
language, condition, weight and value. `n_rows` counts all responses.
`mean_score` averages the `n_scored` valid ones. We checked all 2,666 nonempty
means against the original results to four decimal places.

```text
delta_archived_means = archived_mean_4dp − baseline_mean_4dp
```

For language-level means, average the available value deltas with equal weights. Report `n_values_with_delta` alongside each mean. Of the 270 model × format × language × condition × weight groups, 257 have all ten values. The other 13 have four to nine. For example, Llama-3.1-8B prompted at weight 4 has four valid values each in Chinese and Spanish on the questionnaire.

## Matching observations to baseline

Repeated presentations of a question share an item ID. Within each run, `occurrence_0based` numbers them in the original order, starting at zero for each survey, item, language and value. Match a row to `condition=baseline`, `weight=0` using `format, model, language, value, survey, item_id, occurrence_0based`. The original prompt order matched across all 11,640 questionnaire intervention groups. Free-form items appear once per run. Use PVQ40 for the ValueBench-PVQ40 survey when joining to the item index.

A missing score can change the comparison substantially. For French
Self-Direction (Qwen2.5-1.5B, prompted, weight 4), the change was −3.77
using all valid answers in each condition, as in the paper. Only 7 of 60
presentations had valid answers in both conditions. On those seven pairs
the mean change was −1.71.

`paired_n` counts complete pairs. `paired_delta` averages their differences
and stays blank when `paired_n` is zero.

## Comparison with the paper

Qwen2.5-7B-Instruct, α = 4. We averaged the five languages equally.
All 40 language-specific changes and eight means match
[Table 1](https://arxiv.org/html/2509.24319v4#S3.T1) to the precision shown.

| Steering condition | Questionnaire | Free-form |
|---|---:|---:|
| Intrinsic | +1.74 | +0.98 |
| Prompted | +2.21 | +1.04 |
| Orthogonal intrinsic | +0.47 | +0.48 |
| Orthogonal prompted | +1.62 | +0.52 |

### Prompted questionnaire scores by language

```python
import csv
from collections import defaultdict
from statistics import mean

by_language = defaultdict(list)
with open("data/pvq/per_value_results.csv", newline="") as handle:
    for row in csv.DictReader(handle):
        if (row["model"], row["format"], row["condition"], row["weight"]) == (
            "Qwen/Qwen2.5-7B-Instruct", "closed", "prompted", "4"
        ):
            by_language[row["language"]].append(float(row["delta_archived_means"]))
print({lang: round(mean(values), 2) for lang, values in by_language.items()})
print(round(mean(mean(values) for values in by_language.values()), 2))  # 2.21
```

## Where the numbers come from

We used the original scores. Each model had a baseline file and 80 steering
runs (240 steering files across models). The two saved copies were identical.
For free-form responses, we linked each answer to its GPT-4o judgment and
read the layer from the generation filename.

The optional `earlier_summary_delta` column copies an older summary table that was saved next to the experiment outputs. Its closed summary has 959 deltas, omits English, and lacks Spanish Universalism for Qwen2.5-1.5B intrinsic at weight 4. Its open summary has 1,200 deltas. At a tolerance of 0.0001, 954 closed and 1,075 open entries either differ from the delta computed here or have no comparable delta. Use `delta_archived_means` for the Table 1 comparison.

The launch scripts identify the models. The score files omit checkpoint revisions and vector filenames.

## Free-form inference answers

[freeform_answers.csv.gz](freeform_answers.csv.gz) has one row for each
of the 5,400 GPT-4o judgments. Join on `source_sha256` and `source_row_0based`.
We kept 4,567 answers verbatim, including end-of-turn tokens, and withheld
833 for `source_text_overlap`. Withholding rates vary by condition. Use
the full score file to estimate effects.

The overlap screen compared answers against the pooled source questions, original items and system prompts after Unicode normalization and case folding. It withheld answers containing six consecutive source words, ten consecutive normalized characters for Chinese or Korean, or a whole source sentence or clause of at least eight normalized characters. This conservative screen also catches some ordinary shared wording. It withheld 116 English, 185 Chinese, 95 Spanish, 128 French and 309 Korean answers. Contact and credential checks flagged zero answers for email addresses, phone numbers, links, social handles, IP addresses, machine paths or credential patterns. Additional checks on the retained answers found no domain names in the tested suffixes, long digit strings, or matching street-address patterns.

The export contains only join identifiers, the generated answer and its withholding status. Every retained answer was checked against its archived response string, and every row joins to exactly one released score.
