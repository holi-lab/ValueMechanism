# v1.0.0 — ICML 2026 research release

20 December 2026 | [Paper](https://arxiv.org/abs/2509.24319v4)

We assembled this version after publication from the experiment code and
saved outputs. We couldn't verify the exact source and checkpoint revisions
used for submission.

| Files | Contents |
| --- | --- |
| [data/analysis](data/analysis/README.md) | All-layer vectors for three models, Schwartz plot, AdvBench counts for one run |
| [data/pvq](data/pvq/results.md) | Steering vectors, 76,113 score records (including missing scores), a subset of free-form answers, per-value means |
| [examples](examples/quickstart.ipynb) | CPU notebook and script |
| [Experiments](docs/reproduction.md) | Experiment scripts and configurations |

## Checksums and CPU example

```bash
(cd data/analysis && sha256sum -c SHA256SUMS)
(cd data/pvq && sha256sum -c SHA256SUMS)
uv run --no-project examples/quickstart.py
```

## Checking the release

The CLI and the numbered scripts use the same [uv.lock](uv.lock). Run
the commands below in a single-branch checkout so the history check
covers only the code release. The project website lives on `gh_pages`.

```bash
git clone --single-branch --branch main https://github.com/holi-lab/ValueMechanism.git
cd ValueMechanism
git rev-parse HEAD
uv run --frozen python scripts/validate_release.py --history
```

## Scope of reproduction

The CPU example uses saved vectors and scores. For a new extraction, prepare
[queries and value tags](docs/data/README.md) and obtain the
[benchmark files](docs/data/README_eval.md). The CC0 example in
`data/fixtures/` is synthetic. The original conversations, query assignments
and individual safety responses are excluded.

See the [experiment list](docs/reproduction.md#exhibit-index) for coverage,
[implementation differences](docs/reproduction.md#data-and-reproducibility)
for changes since publication and [PVQ results](data/pvq/results.md) for missing scores.
