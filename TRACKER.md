# RankJev Progress Tracker

Running log of what has been built, tested, decided, and what remains. Update this file as milestones, runs, and decisions land. Keep experimental design truth in `EXPERIMENT.md` and dataset details in `DATASET.md`.

## Current Status

- **Phase:** Infrastructure, ranked dataset pipeline, and teacher-label pilots are complete and verified (`17/17` tests passing).
- **Next milestone:** Add persistent Modal checkpointing/resume, then run matched 10K training passes (`V0` vs. `V1` × `teacher` vs. `selected`) and build the held-out TREC DL 2019/2020 gold evaluation suite.

---

## Completed Milestones

### 1. Core architecture & single-label pilot (`00c31a5`, Dec 15–16, 2026)
- Implemented branched-attention `Qwen/Qwen3-0.6B` reranker (20 layers, LoRA `r=8, alpha=16` on last 4 layers' `q_proj`/`v_proj`) in `rankjev/model.py`:
  - **V0 (`pointwise`):** shared linear head per passage branch.
  - **V1 (`listwise`):** 2-layer permutation-equivariant `SetHead` over passage endpoints + trailing summary token.
- Added MS MARCO QA v1.1 1-positive/7-unselected builder (`scripts/prepare_data.py` → `data/`), local trainer (`rankjev/train.py`), `float32` order/distractor stability evaluator (`rankjev/evaluate.py`), Modal A100 pilot (`cloud/benchmark.py`), and architecture unit tests (`tests/test_architecture.py`).
- **Smoke runs completed:**
  - Local MPS 4-step pilot (`limit=48`, `dev=4`) for both `pointwise` and `listwise`.
  - Modal A100-80GB 32-step pilot (`limit=128`, `dev=8`):
    - `pointwise`: `28.4 q/s`, `23.1K tok/s`, `1.21 GB` peak VRAM, `mrr8=0.222`, `ndcg8=0.404`
    - `listwise`: `26.1 q/s`, `21.2K tok/s`, `1.24 GB` peak VRAM, `mrr8=0.507`, `ndcg8=0.622`
    - *(Pilot-scale verification only — too small to establish ranking quality.)*

### 2. Ranked MS MARCO dataset & dual-objective supervision (`030ce30`, Dec 16–17, 2026)
- Diagnosed single-label MS MARCO QA limitations (noisy 1-hot clicks, ~55% near-duplicate dev groups, no ordering among unselected passages).
- Evaluated candidate Hugging Face ranked datasets (`DATASET.md`) and selected `hotchpotch/msmarco-context-relevance` (`freq2` subset) with equal-weight **BGE v2-m3 + GTE ModernBERT** mean scores across all 8 passages.
- Built deterministic, leak-checked data pipeline (`scripts/prepare_ranked.py` → `data/ranked/`):
  - `10,000` train / `256` dev groups (seed `42`), excluding all `400` TREC DL 2019/2020 topic IDs and normalized queries plus train/dev passage overlap.
  - `279,206` strict teacher pair preferences across train (`738` groups with ties; selected passage ranks 1st/tied-1st in `3,779/10,000` groups).
- Added `rankjev/supervision.py` (`ranking_loss` supporting `--target teacher` at `temperature=0.2` and matched `--target selected` control, plus `pair_agreement`) and wired `--data`, `--target`, `--temperature` into `rankjev/train.py`, `rankjev/evaluate.py`, and `cloud/benchmark.py`.
- Verified local MPS 4-step smoke runs on `data/ranked/` (`limit=128`, `dev=4`):
  - `pointwise` (`teacher`): `mrr8=0.238`, `teacher_pair_agreement=0.393`
  - `listwise` (`teacher`): `mrr8=0.577`, `teacher_pair_agreement=0.509`
  - `pointwise` (`selected`, 1-step control check): verified path works end-to-end.
- Added unit tests in `tests/test_ranked.py`.

### 3. LLM teacher relabeling pilots (`030ce30`, Dec 16–17, 2026)
Tested whether relabeling `data/ranked/` with GPT-6.2 Sol justifies replacing BGE + GTE teacher scores (both pilots capped at `$2`, tracked in `runs/`):
- **4-grade dev pilot (`scripts/teacher_pilot.py`, 200 dev queries + 20 reverse checks, est. `$0.42`):**
  - Selection-proxy MRR@8: BGE + GTE `0.487` vs. Sol `0.454` (paired 95% bootstrap CI `[-0.081, +0.014]`).
  - Heavy tie rate for Sol (`165/200` tied for first; `2,922/5,600` strict pairs); top set changed on `6/20` reversed inputs (`0/230` flips on strictly ordered pairs in both passes).
- **Strict permutation train pilot (`scripts/permutation_pilot.py`, 200 train queries + 20 reverse checks, est. `$0.48`):**
  - Selection-proxy MRR@8: Sol `0.557` vs. BGE + GTE `0.542` (paired 95% bootstrap CI `[-0.042, +0.071]`); Hit@1 `38.00%` vs. `36.25%`.
  - Reverse checks: `18/20` kept same winner, `5/20` kept full order, `43/560` pair reversals.
- **Decision:** Keep **BGE + GTE** scores for the full-ranking experiment; neither pilot showed a clear benefit to full LLM relabeling.
- Added unit tests in `tests/test_teacher_pilot.py` and `tests/test_permutation_pilot.py` (`17/17` total tests passing).

### 4. Repo governance & docs (`7ce04de` + current branch, Dec 17, 2026)
- Added `AGENTS.md` with commands, experimental invariants, cost/security guardrails, branch workflow, and living-doc rules (`EXPERIMENT.md` + `TRACKER.md`).
- Added `TRACKER.md`.

---

## Key Decisions Log

| Date | Decision | Rationale |
|---|---|---|
| 2026-12-16 | Switch primary training data to `hotchpotch/msmarco-context-relevance` (`data/ranked/`) | Provides 8-passage teacher scores + original selection flag on identical passages for matched `teacher` vs. `selected` controls without corpus joins. |
| 2026-12-17 | Keep BGE + GTE mean scores instead of relabeling with GPT-6.2 Sol | Both 4-grade (`dev`) and strict-permutation (`train`) pilots had bootstrap 95% CIs straddling zero on selection-proxy MRR@8. |
| 2026-12-17 | Keep TREC DL 2019 & 2020 strictly untouched until final evaluation | Prevents data leakage and preserves unbiased human 0–3 graded evaluation. |

---

## Open Next Steps (from `EXPERIMENT.md`)

- [ ] Add persistent checkpointing and resume support on Modal (`cloud/benchmark.py`) with seed, data hash, cost, and per-query score logging.
- [ ] Run matched 10K training passes on `data/ranked/` (`V0` and `V1` × `teacher` and `selected`), checking dev metrics at 1K, 3K, and 10K updates.
- [ ] Repeat promising settings across multiple seeds (and test an equal-capacity pointwise MLP if V1 wins).
- [ ] Build the frozen TREC DL 2019 + 2020 (`97` queries) gold evaluation pipeline (BM25 top-10 clean nDCG@10, shuffle drift, grade-0 distractor helpful/harmful pair flips, paired bootstrap CIs).
- [ ] Benchmark the 4 off-the-shelf reference rerankers (TypeSafe Jev, Jina v3.5, MonoBERT, Qwen3-Reranker-0.6B) on the exact same BM25 top-10 shortlist.
