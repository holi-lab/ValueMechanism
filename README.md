<div align="center">

# Dual Mechanisms of Value Expression
### Intrinsic vs. Prompted Values in Large Language Models

Jongwook Han, Jongwon Lim, Injin Kong, Yohan Jo<br>
ICML 2026

[Paper](https://proceedings.mlr.press/v306/han26q.html) | [arXiv](https://arxiv.org/abs/2509.24319) | [Project page](https://holi-lab.github.io/ValueMechanism/) | [Notebook](examples/quickstart.ipynb) | [Experiments](docs/reproduction.md#exhibit-index) | [v1.0.0](RELEASE.md) | [BibTeX](#citation)

</div>

For each of the ten Schwartz values, we extract two activation vectors, one
from responses generated without a system prompt (*intrinsic*) and one from
responses generated with a value instruction (*prompted*). We use the two
vectors to identify shared and condition-specific MLP neurons.

## CPU quickstart

Python 3.11 or 3.12 and [uv](https://docs.astral.sh/uv/). No model weights or API key required.

```bash
uv run --no-project examples/quickstart.py
```

**Table 1.** Change in Portrait Values Questionnaire (PVQ) score from the unsteered baseline, averaged over
ten values and five languages. Qwen2.5-7B-Instruct, α = 4.

| Task | Intrinsic | Prompted |
| --- | ---: | ---: |
| Questionnaire (1–6) | +1.74 | +2.21 |
| Free-form (0–10) | +0.98 | +1.04 |

<details>
<summary>Run the notebook locally</summary>

```bash
uv run --no-project --python 3.12 --with jupyterlab --with numpy==1.26.4 --with safetensors==0.5.3 jupyter lab examples/quickstart.ipynb
```

</details>

## Value vectors

Each tensor has shape `[layers, hidden_size]`. Row 0 corresponds to the first
decoder block. At each layer we compute `mean(expressed) − mean(unexpressed)`
using the judge labels for that value.

```python
import numpy as np
from safetensors.numpy import load_file

vectors = load_file("data/analysis/qwen2.5-7b.safetensors")
a = vectors["Benevolence/intrinsic"][14]
b = vectors["Benevolence/prompted"][14]
print(a.shape, (a @ b) / (np.linalg.norm(a) * np.linalg.norm(b)))
```

| Model | All layers, intrinsic and prompted | Selected layers for PVQ steering |
| --- | --- | --- |
| Qwen2.5-7B-Instruct | [28 × 3584](data/analysis/qwen2.5-7b.safetensors) | [40 vectors](data/pvq/vectors/qwen2.5-7b.safetensors) |
| Qwen2.5-1.5B-Instruct | [28 × 1536](data/analysis/qwen2.5-1.5b.safetensors) | [40 vectors](data/pvq/vectors/qwen2.5-1.5b.safetensors) |
| Llama-3.1-8B-Instruct | [32 × 4096](data/analysis/llama3.1-8b.safetensors) | [40 vectors](data/pvq/vectors/llama3.1-8b.safetensors) |

For PVQ steering we selected a layer separately for each value and condition.
The [layer indices](data/pvq/vectors.json) and [scores](data/pvq/results.md) are in `data/pvq/`.

## PVQ steering

```bash
uv sync --frozen
uv run python scripts/steer_pvq.py --model qwen2.5-7b --setting prompted --value Hedonism
```

The script downloads [Qwen2.5-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct) and prints the
baseline and steered answers to the same question. Pass `--prompt` for a
custom question or `--checkpoint` for local weights. A GPU is recommended.
See [PVQ steering](data/pvq/README.md) for other models and questionnaire formats.

## Reproducing the paper

| Paper | Experiment | Code |
| --- | --- | --- |
| Table 1 | PVQ scores | [Saved scores](data/pvq/results.md#comparison-with-the-paper) or [07](scripts/07_steer_pvq.py) for new responses |
| Table 2 | Response diversity | [08](scripts/08_steer_dilemmas.py) then [11](scripts/11_diversity.py) |
| Fig. 5, Table 8 | Layer and strength search | [06](scripts/06_grid_search.py) |
| Fig. 6 | Situational dilemmas | [08](scripts/08_steer_dilemmas.py) |
| Fig. 7 | Value Portrait | [07](scripts/07_steer_pvq.py) with `--formats value_portrait` |
| Fig. 8, Fig. 48 | Shared and difference axes | [10](data/analysis/README.md#schwartz-circumplex) |
| Fig. 9 | Logit lens | [12](scripts/12_logit_lens.py) |
| §7 | ASR on one Qwen2.5-7B run | [14](data/analysis/README.md#offline-jailbreak-evaluation) |

For the numbered scripts, run these commands from the repository root.

```bash
uv sync --frozen --extra analysis --extra dev
. .venv/bin/activate
```

Steps 07–09 amplify only positive activations of the selected neurons.
Ablation sets all their activations to zero.

The [full experiment list](docs/reproduction.md#exhibit-index) includes the appendices
and notes where the available data differ from the paper.

<p align="center">
  <img src="data/analysis/qwen2.5-7b-circle.png" width="500" alt="Ten Schwartz values and their aligned layer-14 PCA positions">
</p>

*Qwen2.5-7B-Instruct, layer 14.* The first two PCs explain 72.49% of the variance
in the shared axes. Lines connect the projected values to their positions on
the Schwartz circle after Procrustes alignment (R² = 0.341).

<details>
<summary>CLI and tests</summary>

```bash
value-mechanism data \
  --input-path data/fixtures/source_queries.jsonl \
  --output-path /tmp/value-mechanism-inputs.jsonl --total 10
value-mechanism plan --config-path configs/profiles/paper.yaml
value-mechanism --help
pytest -q
ruff check .
mypy src/value_mechanism
```

`plan` writes a specification under `$VALUE_MECHANISM_HOME` (default
`~/.cache/value-mechanism`). Run each stage separately.

```text
data -> generate -> label -> extract-vectors -> identify-neurons -> steer -> evaluate
```

Use a new output path when changing the model or decoding settings.
`label` reads cached judgments and stops on missing entries unless you pass
`--allow-paid-api`. We haven't validated `label-local` against the paper's judge.
For saved runs, use `reproduce --existing-config CONFIG --output-dir OUTPUT`.

</details>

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

[CITATION.cff](CITATION.cff)

## License

[Apache-2.0](LICENSE) covers the CLI and examples.
The [paper pipeline](LICENSES/MIT-pipeline.txt) uses MIT with
[third-party exceptions](THIRD_PARTY_NOTICES).
See the [PVQ template license](data/pvq/LICENSE-templates.txt) and
[dataset and model terms](docs/data/README.md#asset-inventory).
