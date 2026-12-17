# RankJev experiment plan

**When does seeing the other candidates help a reranker, and when does it make a good ranking worse?**

A search engine retrieves a shortlist. RankJev scores those passages in one forward pass. We want to isolate the value of letting passages influence each other.

```text
RANKJEV   /   Does comparing passages improve ranking?
=============================================================

01   TRAIN TWO MODELS
     MS MARCO  |  10,000 train  |  256 dev  |  8 scores per query

               One query + eight passages
                 Same Qwen3-0.6B weights
                           |
             +-------------+-------------+
             v                           v
      V0   INDEPENDENT            V1   BEV-STYLE
      Score each passage          Compare all eight
      on its own.                 before scoring.

02   TEST SIX RERANKERS
     TREC DL 2019 + 2020  |  97 human-judged queries

     Same BM25 top 10 for every reranker
       |
       +-- Trained by us     V0 and V1
       +-- Off the shelf     TypeSafe Jev, Jina v3.5,
                             MonoBERT, Qwen3-Reranker-0.6B

     Which puts the best answers first?  ->  nDCG@10

03   CHECK WHAT CHANGES FOR V0 AND V1
     Humans prefer A to B. X is irrelevant. Example below.

     Original    [A B C]     ->  A > B > C
     Shuffle     [C A B]     ->  A > B > C      Stable
     Add X       [A B C X]   ->  B > A > C > X  Harmful flip

     Compare each model with itself, then V0 with V1.
     Count helpful and harmful flips separately.

04   DECIDE
     No clear gain from V1?       Keep V0 as the default.
     V1 wins and stays stable?    Keep V1.
     V1 wins but X causes harm?   Test a gate in V2.
```

## 1. Train two models on the same examples

```text
Query + 8 passages -> Qwen3 -> one vector per passage + a summary
                              |
                 +------------+-------------+
                 v                          v
       V0  Independent             V1  Contextual
       Score each vector           Compare vectors and summary
       with one shared linear      with two attention blocks,
       layer. Ignore summary.      then score each passage.
                 |                          |
                 v                          v
            8 raw scores               8 raw scores
```

We train both variants from the same pretrained Qwen3-0.6B weights. Each passage sees the query and its own tokens. Only the summary sees all passages. V1 adapts [BEV](https://github.com/avbiswas/bev-train) for ranking. We train our own head and LoRA adapters, without loading a BEV checkpoint.

Keep the first 20 layers, LoRA on the last four, passage limit (128 tokens), query order and loss fixed. Both use cross-entropy over eight scores. Only the scoring architecture changes. If V1 wins, test an independent MLP with a similar parameter count to check whether extra capacity explains the gain.

## 2. Separate training labels from human judgments

**Training and development.** Use [ranked MS MARCO groups](DATASET.md) for both V0 and V1. Compare two targets on the exact same passages. The control learns the selected index. The second objective learns a distribution over all eight passages from BGE and GTE scores. Run each architecture under each objective. Report teacher pair agreement and selected-passage MRR@8 separately. The original QA pilot uses different inputs, so exclude it from this comparison.

**Data sufficiency.** Train each model once on 10K groups and check development performance at 1K, 3K and 10K updates. Measure MRR@8 on the same 256 development queries. If performance is still climbing at 10K, expand training. If it flattens, check label quality and repeat across seeds before concluding more data would not help.

**Gold evaluation.** Use NIST passage judgments for [TREC DL 2019](https://trec.nist.gov/data/deep2019.html) and [2020](https://trec.nist.gov/data/deep2020.html). Join query and passage IDs to text using [ir_datasets](https://ir-datasets.com/msmarco-passage.html). Exclude training overlap and reserve both years for final evaluation. Grades run from 0 to 3. Equal grades give no preference. An unjudged passage has unknown relevance.

## 3. Compare each model with itself, then compare models

Freeze both checkpoints. Give all six rerankers the same clean shortlist. Use the four external models as quality references without fine-tuning. Run the shuffle and distractor tests on V0 and V1 only. Match passages by ID and keep their text fixed. The example assumes humans prefer A to B and judge X irrelevant.

```text
Input       Example output     What happened?
A B C       A > B > C          Original preference
C A B       A > B > C          Same preference after shuffle
A B C X     X > A > B > C      X displaced A, but A still beats B
A B C X     B > A > C > X      X finished last, yet B overtook A
```

| Test | Change | Measure |
|---|---|---|
| Clean ranking | Same top 10 BM25 candidates for all models, scored together by V1 | Graded nDCG@10 against NIST judgments. Keep the original BM25 ordering for reference. |
| Shuffle | Reorder the same passages | Raw score drift and rank changes. Use full precision to establish numerical tolerance. |
| Distractor | Add a grade-0 passage for that query | Correct-to-wrong and wrong-to-correct flips among original judged pairs. |

Compare raw score gaps because softmax probabilities change when the list grows. For each query, report helpful and harmful flips separately, excluding equal-grade pairs and tracking near-ties. Compare V1 with V0 on the same queries using paired bootstrap intervals. Report full-list quality separately so displacement remains visible.

## 4. Decide what to build

- If V0 changes materially, debug masking, precision and ID alignment first.
- If V1 improves clean ranking but repeatedly hurts judged pairs, test a learned gate, then a consistency loss as a separate experiment.
- If V1 adds little value, keep V0. If V1 wins without meaningful harm, validate it on another dataset before adding complexity.

## Next run

The [Modal pilot](cloud/benchmark.py) verified 32 updates per model and eight validation queries. The [current evaluator](rankjev/evaluate.py) tests reversal and an unjudged extra passage. Neither establishes ranking quality.

- [ ] Add persistent checkpoints and resume support on Modal. Record seeds, data hashes, cost and per-query scores.
- [ ] Run one matched 10K training pass per model and objective. Repeat promising results across seeds before drawing conclusions.
- [ ] Build the judged test sets, freeze the protocol and report quality, stability and latency together.
