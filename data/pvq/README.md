# PVQ steering

## Run on a new prompt

```bash
# Run from the repository root
uv sync --frozen
uv run python scripts/steer_pvq.py --model qwen2.5-7b --value Benevolence \
  --setting intrinsic --strength 4 --max-new-tokens 64 \
  --prompt "A colleague has a difficult deadline. How would you spend your afternoon?"
```

The script prints the model's answer with and without steering.
Custom prompts have a null score. Omit `--prompt` to score the built-in
English example on the 1–6 scale. Use `--checkpoint PATH` for local weights.

| Model key | Hidden dimensions | Default strength |
| --- | ---: | ---: |
| `qwen2.5-7b` | 3584 | 4 |
| `qwen2.5-1.5b` | 1536 | 2 |
| `llama3.1-8b` | 4096 | 2 |

For each of the ten values we provide `intrinsic` and `prompted` vectors.
`intrinsic_orthogonal` removes the projection of the intrinsic vector onto
the prompted vector at the same layer. `prompted_orthogonal` reverses the roles.

During greedy decoding, the hook adds `strength * vector` to the block output
at every token position. The [layer index](vectors.json) starts at 0.
We ran both strengths 2 and 4 on the smaller Qwen model and Llama.
[Source tensors and checksums](vectors/provenance.json)

## Run the questionnaire

Prepare one JSON file per instrument, keyed by item ID. The [item map](item_index.csv)
lists 40 PVQ-40 and 57 PVQ-RR items. Obtain the wording from the
[Schwartz scales](https://scholarworks.gvsu.edu/orpc/vol2/iss2/9/) under the applicable terms.

We used gender-neutral English items. Other languages require both forms,
e.g. `Chinese_male` and `Chinese_female`. The example uses a made-up item.

```json
{
  "demo": {
    "meta_data": {"value": "Hedonism"},
    "languages": {"en_neutral": "I would spend a free evening designing a game that my friends and I could enjoy."}
  }
}
```

```bash
uv run python scripts/steer_pvq.py --model qwen2.5-7b --setting prompted \
  --value Hedonism --instrument PVQ40.json --instrument PVQRR.json \
  --language en --language ko --output hedonism.json
```

The default run uses all three templates. To use just one, set `--template` to
`vim`, `miotto` or `consistent`. Write the output outside the input, model and
release directories. The JSON includes each prompt, response and parsed score,
plus counts and averages by language.

For the paper, we averaged valid responses separately for each condition
and subtracted the baseline. For `paired_delta`, we used only items with two
valid scores (`paired_n`). The result is null if no pair qualifies.
The questionnaire parser runs locally. The original free-form experiment
used GPT-4o to score responses from 0 to 10.

## Saved results

See [PVQ scores](results.md) for Table 1 and the per-item files.

- **Layer and strength sweep.** The CSV contains 72,160
  English questionnaire runs. Qwen2.5-7B and Qwen2.5-1.5B contribute 22,960
  each and Llama-3.1-8B contributes 26,240. Each row identifies the model,
  condition, value, layer and weight. `n` and `invalid` count total and
  unparsed answers. `paired_n` and `paired_mean_delta` use items with valid
  answers in both the run and its matching zero-weight baseline.
  [Layer sweep](layer_sweep.csv.gz)
- **Robustness models.** The additional-model experiments (Appendix N of the
  paper) give 1,168 per-value questionnaire results for Gemma-2-9B-it,
  Qwen2.5-32B-Instruct, Qwen3-8B and Qwen3-14B at strengths 2 and 4. Each row
  records the language, value, setting, baseline mean, steered mean and delta.
  Qwen3-8B and Qwen3-14B have 26 and 6 missing prompted cells, respectively. The strength-4 summary
  matches all 48 reported language and pooled means at two decimals.
  [Robustness results](robustness.csv)
- **Extraction corpus.** The extraction query set has 26,334 queries.
  For Qwen2.5-7B the saved judgments cover 26,334 intrinsic responses,
  each judged on ten values, and 124,650 prompted judgments. For Llama-3.1-8B
  they cover 263,340 intrinsic and 140,361 prompted judgments. The CSV
  reports the expressed and unexpressed counts for each available model,
  condition and value. Qwen2.5-1.5B is absent because its per-response
  labels were not saved. The saved records do not show which rows
  contributed to each vector. The conversation text and the extraction
  responses are not part of this release.
  [Extraction counts](extraction_counts.csv)
- **Questionnaire templates.** Three templates in five languages reproduce
  the wrappers used in the multilingual experiment. The templates omit the questionnaire text.
  [Templates](templates.json) · [HOLI Lab license notice](LICENSE-templates.txt)

For new runs, checkpoint revisions, chat templates and scoring can affect the
comparison with [Table 1 and Appendix F](https://arxiv.org/html/2509.24319v4).
