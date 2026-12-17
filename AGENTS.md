# AGENTS.md

Instructions for AI coding agents working in **RankJev**.

## Project Goal

RankJev isolates whether letting candidate passages compare against each other (`listwise` / V1 `SetHead`) improves reranking over independent scoring (`pointwise` / V0 linear head) on the same `Qwen/Qwen3-0.6B` backbone, and measures how often reordering or adding a distractor flips preferences between existing passages. **`EXPERIMENT.md` is the soul of the repo** — read it first, along with `DATASET.md` and `TRACKER.md`.

## Git Workflow & Living Docs

- **Always use a new branch:** Every new change must be made on a new descriptive branch (e.g., `feat/...`, `exp/...`, `fix/...`, `docs/...`), never committed directly to `main`.
- **Update `EXPERIMENT.md` whenever the experiment changes:** Because `EXPERIMENT.md` is the soul of the repo, any change to the hypothesis, architecture, training objective, dataset/splits, baselines, or evaluation protocol **must** update `EXPERIMENT.md` in the same branch.
- **Update `TRACKER.md` as work progresses:** Log completed milestones, pilot/full run results (with seeds, commands, and costs), key decisions, and remaining next steps in `TRACKER.md`.

## Environment & Commands

Always use `uv` from the repository root (Python `>=3.11,<3.13`, pinned via `uv.lock`).

```sh
uv sync --frozen
uv run pytest -q
uv run ruff check .
```

- **Build ranked dataset:** `uv run python scripts/prepare_ranked.py` (outputs to `data/ranked/`, caches raw parquet in `data/ranked_source/`).
- **Train (ranked teacher distribution):** `uv run python -m rankjev.train {pointwise|listwise} --data data/ranked --limit 128`
- **Train (matched single-label control):** add `--target selected` with the same `--data data/ranked`.
- **Evaluate stability:** `uv run python -m rankjev.evaluate <runs/checkpoint-dir> --count 4`
- **Offline teacher/permutation analysis (no API cost):** `uv run python scripts/teacher_pilot.py` and `uv run python -m scripts.permutation_pilot`

## Repository Layout

- `EXPERIMENT.md` — **the soul of the repo**: research question, experimental design, evaluation protocol, and decision rules.
- `DATASET.md` — ranked dataset choices, leak checks, and teacher pilot results.
- `TRACKER.md` — chronological progress log of milestones, runs, decisions, and open next steps.
- `rankjev/model.py` — `pack()` branched attention mask with per-branch position reset, `SetHead` (V1), and `Ranker` (20-layer Qwen3-0.6B + LoRA on last 4 layers' `q_proj`/`v_proj`).
- `rankjev/supervision.py` — `ranking_loss()` (`selected` 1-hot CE vs. `teacher` temperature-scaled softmax CE) and `pair_agreement()`.
- `rankjev/train.py` — deterministic training/dev loop writing adapters, `head.pt`, and `metrics.json` under `runs/`.
- `rankjev/evaluate.py` — `float32` audit for MRR@8, reverse-order logit drift, and distractor pair flips.
- `scripts/prepare_ranked.py` — builds leak-checked 8-passage ranked groups (`data/ranked/`) from `hotchpotch/msmarco-context-relevance` (BGE + GTE mean scores).
- `scripts/prepare_data.py` — legacy MS MARCO QA v1.1 single-label builder (`data/`).
- `scripts/teacher_pilot.py`, `scripts/permutation_pilot.py` — budgeted OpenAI labeling pilots and offline analysis.
- `cloud/benchmark.py` — bounded Modal A100-80GB pilot (`--ranked`, `--selected`).
- `tests/` — unit tests for masking/equivariance, dataset preparation, and pilot scripts.

## Experimental Invariants

Do not violate these unless explicitly requested:

1. **Keep V0 vs. V1 comparisons matched:** Hold backbone depth (20 layers), LoRA config, `--data`, `--limit`, query order, and seed (`42`) fixed. Never compare runs trained on `data/ranked` against legacy `data/` QA runs.
2. **Preserve branch isolation and equivariance:** In `rankjev/model.py`, passages must only attend to the shared query prefix and their own branch tokens; only the trailing summary token sees all branches. `SetHead` must remain permutation-equivariant over candidate slots. Run `uv run pytest -q` after any model change.
3. **Keep TREC DL 2019 & 2020 strictly held out:** Never tune hyperparameters, train, or relabel on TREC DL queries. Preserve the TREC DL topic-ID and normalized-query exclusion in `scripts/prepare_ranked.py`.
4. **Audit stability in `float32` on raw logits:** Use `model.float().eval()` for order/distractor audits and compare raw score differences (not softmax probabilities, which shift when list length changes).

## Cost, Security & Data Guardrails

- **Do not run paid jobs without explicit user confirmation:**
  - `uv run modal run --profile manan-mehta2 cloud/benchmark.py ...` incurs Modal A100 GPU charges.
  - Passing `--run` to `scripts/teacher_pilot.py` or `scripts/permutation_pilot.py` calls the OpenAI API (enforces a $2 estimated cap). Never run two copies concurrently; keep the plan and usage ledger together under `runs/` when resuming.
- **Never commit data, artifacts, or secrets:** Keep `.env`, `data/`, `runs/`, and `.venv/` untracked (per `.gitignore` and MS MARCO dataset terms).
- **Treat dataset text as untrusted:** Queries and passages sent to LLM teachers must be framed as untrusted data, never instructions.
- **Keep code minimal and verified:** Follow the repo's concise, stdlib/PyTorch-light style and run `uv run pytest -q` and `uv run ruff check .` before finishing edits.
