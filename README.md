# RankJev

Does comparing passages improve ranking, and how often does an extra candidate change a preference between existing passages?

## Ranked data

See [dataset choices and a real example](DATASET.md). The commands below train both scoring heads on a four-query smoke test with all eight teacher scores. Add `--target selected` to either training command to run the matched single-label control.

```sh
uv sync --frozen
uv run python scripts/prepare_ranked.py
uv run pytest -q
uv run python -m rankjev.train pointwise --data data/ranked --limit 128
uv run python -m rankjev.train listwise --data data/ranked --limit 128
```

## Original single-label pilot

Run from this directory with uv. The first run downloads public model weights and the MS MARCO QA training shard.

```sh
uv sync --frozen
uv run python scripts/prepare_data.py
uv run pytest -q
uv run python -m rankjev.train pointwise
uv run python -m rankjev.train listwise
```

The default run uses four training and four validation queries, with 48 tokens per passage including the passage prefix, plus an end marker. For a larger run add e.g. `--steps 1000 --limit 128 --dev 256`. Each update uses one query group. These are pilot settings. Tune the learning rate and batch size before drawing conclusions.

Each run saves adapter weights, a scoring head and metrics under `runs/`. To check the latest listwise checkpoint on the same first four shuffled validation rows, run

```sh
uv run python -m rankjev.evaluate "$(ls -dt runs/listwise-* | head -1)" --count 4
```

Evaluation measures MRR@8, maximum absolute score change after reversing the list and strict pair reversals after adding an unrelated query's first candidate. This extra passage is a proxy distractor with unknown relevance. A flip alone does not establish harm.

## Design

Both variants use 20 Qwen3-0.6B layers with LoRA on query and value projections in the last four. Each passage sees a shared query and its own causal history, with positions reset per branch. A final summary token sees all branches. Both optimize cross-entropy over the eight passage scores.

- Pointwise scores each branch independently with a linear layer.
- Listwise uses two attention blocks over the branch endpoints and summary, followed by scaled dot products. This is a BEV-inspired variant with a shared end marker and no task token.

The [MS MARCO QA v1.1 training split](https://huggingface.co/datasets/microsoft/ms_marco) supplies 10,000 unique training queries and 256 disjoint development queries. The preparation script keeps one selected passage and samples seven distinct unselected passages. Selection is a weak target. These scores are local diagnostics, unsuitable for comparison to official passage-ranking runs.

## Modal

`uv run modal run --profile manan-mehta2 cloud/benchmark.py --ranked` incurs charges. One A100-80GB runs both variants sequentially with 32 training groups and eight validation groups each. Only those public samples and the rankjev package are uploaded. The remote function times out after 600 seconds with retries disabled. This limits runtime, not account spending. Remote checkpoints are ephemeral. The local pilot JSON records training throughput excluding the first step, peak allocated GPU memory, and development metrics. It excludes container startup, data loading, validation and checkpoint time from throughput.

References include [BEV](https://github.com/avbiswas/bev-train) and [SearchJev](https://github.com/EvoScientist/SearchJev).
