# RankJev ranked training data

Each example has eight passages, a score and rank for every passage, and the source's selected passage. This lets us change the training target while holding the query, passages and input order fixed. The scores are model judgments. Human TREC grades remain reserved for final evaluation.

## Why this Hugging Face dataset?

I checked dataset cards, file schemas and sample rows. Two formats answer different questions. Ordered document IDs tell us which passage a teacher preferred. Scores also preserve the size of a preference, which matters when several passages answer a query.

| Source | What it provides | Decision |
|---|---|---|
| [hotchpotch/msmarco-context-relevance](https://huggingface.co/datasets/hotchpotch/msmarco-context-relevance/tree/f0f9b9fbd2c9090b7b342beaf6ca3b2860550509) | Eight texts, selection flags and five reranker score arrays. The frequency-filtered subset has 260,436 training rows. | Use this for the matched experiment. No text joins or teacher inference needed. |
| [Webis Rank-DistiLLM](https://huggingface.co/datasets/webis/rank-distillm) and [Sentence Transformers MS MARCO](https://huggingface.co/datasets/sentence-transformers/msmarco) | RankZephyr orders 100 ColBERT passages for 10,000 queries. Sentence Transformers also has 2,000 RankGPT4 lists. The inspected Webis file encodes rank 1 as score 100, rank 2 as 99, etc. | Good for testing longer lists. Join passage text by ID. Treat these as orderings, without interpreting rank gaps as teacher confidence. |
| [OpenSearch hard negatives](https://huggingface.co/datasets/opensearch-project/msmarco-hard-negatives-llm-scores) | Top-100 IDs and scores derived from multiple teachers. | Good for varying list length. Requires a corpus join. |
| [lgienapp Qwen3 groups](https://huggingface.co/datasets/lgienapp/msmarco-groups-qwen3-reranker) | Query, positive and negative texts, IDs and scores. The sampled row had 113 negatives. | Useful for larger candidate pools. Requires a sampling policy. |
| [tomaarsen Qwen3](https://huggingface.co/datasets/tomaarsen/msmarco-Qwen3-Reranker-0.6B) | One positive and eight negatives with nine scores. | Viable single-teacher option. Qwen3-Reranker is also an external baseline. |
| [Hyukkyu BEIR MS MARCO](https://huggingface.co/datasets/Hyukkyu/beir-msmarco) | The card documents 50.4 million Jina v3.5 pair scores with separate corpus and query tables. | Useful for Jina distillation. We want to compare against Jina without training on its scores. |

The chosen dataset card defers to [MS MARCO's terms](https://microsoft.github.io/msmarco/Datasets.html). Keep the source and derived files local. The repository tracks the builder and excludes the data directory.

## Build and inspect

From the repository root, run `uv run python scripts/prepare_ranked.py` and then `uv run pytest -q`. The pinned downloads are cached in `data/ranked_source/`. Rebuilding replaces only the generated files under `data/ranked/`.

- Sample 10,000 training groups across all three `freq2` training shards and 256 from its validation split using seed 42. Leave the test split untouched.
- Exclude all 400 TREC DL 2019/2020 topic IDs and normalized query texts. Reject duplicate queries, repeated passages within a group, invalid scores, flat lists, and training groups sharing a normalized passage with development. These checks do not detect paraphrases or prior teacher exposure.
- Shuffle candidates deterministically per query. Apply the same permutation to all scores and labels. Only the query and passage strings enter the backbone.
- Average the supplied BGE reranker v2-m3 and GTE reranker ModernBERT base scores with equal weight. This is an experimental choice. The teachers may have different calibration and correlated errors. Keep both original arrays for later analysis.

### Actual first training row, rounded for display

```text
Query    mystique meaning        ID   msmarco:486844
Index        0     1     2     3     4     5     6     7
Score     .711  .651  .813  .409  .993  .715  .473  .675
Rank         4     6     2     8     1     3     7     5

Original selection   4
Teacher preference   4 > 2 > 5 > 0 > 7 > 1 > 6 > 3
```

Each array aligns with `docs` in shuffled input order. `source_indices` maps back to the source row. `label` is a zero-based position. `ranks` start at one and equal scores share a rank. The training split has 738 groups with ties and 279,206 strict pair preferences. The selected passage ranks first or tied first in 3,779 groups. This disagreement merits manual review before a full run.

## How to interpret the experiment

Use `--data data/ranked` for both objectives. The default on scored data uses cross-entropy against `softmax(scores / 0.2)`. Temperature 0.2 is a starting value, tunable on development data. Close scores give similar targets. The ordinal ranks are for inspection. A soft distribution does not guarantee that the student gets every pair right.

Use `--target selected` on these same rows for the control. Comparing to the original QA files would change both inputs and labels. The trainer reports mean per-query agreement on strict teacher pairs, giving half credit for student ties. MRR@8 and nDCG@8 still use the single selection label. Neither diagnostic establishes which model best matches human relevance. Test that separately with TREC.

## Teacher pilot

Run `uv run python scripts/teacher_pilot.py` to reproduce the no-cost baseline. It selects 200 development queries with seed 42. The first query and every tenth thereafter are graded a second time in reverse order. The model sees only the query and the eight passages.

With OpenAI API access, `uv run --env-file .env python scripts/teacher_pilot.py --run` requests grades from GPT-6.2 Sol. This submits public MS MARCO text to OpenAI and incurs charges. Run only one copy at a time. Keep the plan and usage ledger in `runs/teacher-pilot/` together when resuming. Each call reserves a conservative token allowance before submission. The script stops before the total estimated spend would exceed $2 at the configured standard prices. Actual billing depends on the provider. Uncertain calls remain reserved to avoid duplicate charges.

- Hit@1 and MRR@8 measure agreement with the source's selected passage. Ties use the expected result under random tie-breaking.
- Pair agreement compares strict preferences shared by both teachers. Check the number of covered pairs because coarse grades create ties.
- Reverse-order tests align grades back to document IDs by position. Reversals can reflect sampling variation as well as input order.
- Use the same matched queries for comparisons. Bootstrap intervals resample queries. A gain on the single selection label is insufficient to establish better relevance. Inspect disagreements independently before committing to full relabeling. TREC remains untouched.

### Pilot result

All 200 original requests and 20 reverse-order checks completed with GPT-6.2 Sol. Estimated cost was $0.42 before cache discounts. On the single-selection proxy, BGE + GTE achieved MRR@8 of 0.487 and Sol achieved 0.454. The paired 95% bootstrap interval for Sol minus BGE + GTE was [-0.081, +0.014]. Breaking Sol ties with BGE + GTE gave 0.486 in a post-hoc check.

Sol tied for first on 165 of 200 lists, including 16 with all eight grades equal. It expressed a strict preference on 2,922 of 5,600 pairs. Reversing input order changed the top set for 6 of 20 queries, although no pair flipped among the 230 strictly ordered in both passes. Repeated sampling can contribute to these changes.

Keep BGE + GTE for the full-ranking experiment. These results apply to this four-grade prompt and a weak selection target. Independent human relevance judgments are still needed. See local outputs under `runs/teacher-pilot/` for the plan, grades, comparisons, summary and unfilled blind review set.

### Strict permutation pilot on training queries

Use `uv run python -m scripts.permutation_pilot` for offline analysis. Adding `--run` with the project environment loaded calls GPT-6.2 Sol for missing requests under a separate $2 cap. Run only one copy at a time and retain the existing plan and usage ledger in `runs/sol-permutation-train/`.

The pilot samples 200 unique groups from `data/ranked/train.jsonl` with seed 42. The model receives the query and eight numbered texts. For every tenth group, it also receives the passages in reverse order with fresh position IDs. We map those predictions back to the original IDs. A strict prediction must contain every ID from 0 through 7 exactly once.

In `rankings.jsonl`, `sol_order` lists zero-based passage IDs best first. The parallel array `sol_ranks` gives each passage's one-based position. For example, if the order starts with [5, 0], passage 5 ranks first and passage 0 ranks second. Rank gaps have no calibrated magnitude. This pilot leaves the training files unchanged.

Compare the permutation and BGE + GTE on the same 200 training queries. The previous four-grade pilot used a different development sample, so differences across the two pilots cannot isolate the effect of prompting. Agreement with the selected index is a proxy for ranking quality. Reversing the passages tests sensitivity to ordering plus API sampling variation.

**Observed results.** All 220 requests returned valid permutations. On the 200 original inputs, Sol's MRR@8 was 0.557 and the BGE + GTE mean scored 0.542. The paired bootstrap 95% interval for the difference was [-0.042, +0.071]. Sol ranked the selected passage higher by reciprocal rank on 77 queries, lower on 68 and equally on 55. Hit@1 was 38.00% versus 36.25% with fractional credit for ties.

Of 20 reversed inputs, 18 retained the same winner and five retained the entire order. There were 43 pair reversals out of 560 comparisons. The 220 responses used 206,894 input and 6,160 output tokens, about $0.48 before cache discounts. This pilot does not establish a clear benefit from relabeling the full training set.
