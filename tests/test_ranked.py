import gzip
import json
import math

import pytest
import torch

from rankjev.supervision import pair_agreement, ranking_loss
from scripts.prepare_ranked import CACHE, OUT, TEACHERS, convert, digest, norm


def example():
    return {
        "id": "msmarco:5",
        "query": "sample",
        "texts": [f"passage {i}" for i in range(8)],
        "labels": [1] + [0] * 7,
        **{
            "teacher_scores." + name: [0.2, 0.9, 0.9, 0.5, 0.4, 0.3, 0.1, 0]
            for name in TEACHERS
        },
    }


def test_shuffle_keeps_scores_labels_and_ties():
    raw = example()
    row = convert(raw)
    assert row == convert(raw)
    assert row["docs"] != raw["texts"]
    assert row["docs"][row["label"]] == "passage 0"
    assert sorted(row["ranks"]) == [1, 1, 3, 4, 5, 6, 7, 8]
    for i, index in enumerate(row["source_indices"]):
        assert row["docs"][i] == raw["texts"][index]
        assert row["scores"][i] == raw["teacher_scores." + TEACHERS[0]][index]


def test_rejects_invalid_examples():
    for value in [math.nan, math.inf, -1, None]:
        raw = example()
        raw["teacher_scores." + TEACHERS[0]][0] = value
        assert convert(raw) is None
    raw = example()
    raw["texts"][2] = "  PASSAGE 1 "
    assert convert(raw) is None


def test_full_ranking_changes_loss_even_with_same_winner():
    row = {"scores": [0.9, 0.7, 0.1], "label": 0}
    good = torch.tensor([[3.0, 2.0, 0.0]])
    bad = torch.tensor([[3.0, 0.0, 2.0]])
    assert torch.isclose(
        ranking_loss(good, row, "selected", 0.2),
        ranking_loss(bad, row, "selected", 0.2),
    )
    assert ranking_loss(good, row, "teacher", 0.2) < ranking_loss(
        bad, row, "teacher", 0.2
    )
    assert pair_agreement([1, 3, 2], [1, 3, 3]) == 1
    assert pair_agreement([1, 1], [0, 1]) == 0.5
    with pytest.raises(ValueError):
        ranking_loss(good, {"label": 0}, "teacher", 0.2)


@pytest.mark.skipif(
    not (OUT / "manifest.json").exists(),
    reason="Run prepare_ranked.py to audit the local dataset",
)
def test_ranked_files():
    manifest = json.loads((OUT / "manifest.json").read_text())
    ids, questions, dev_texts = set(), set(), set()
    for year in (2019, 2020):
        with gzip.open(CACHE / f"{year}.gz", "rt") as f:
            for line in f:
                qid, q = line.split("\t", 1)
                ids.add("msmarco:" + qid)
                questions.add(norm(q))
    assert len(ids) == 400
    for split, n in [("dev", 256), ("train", 10000)]:
        path = OUT / f"{split}.jsonl"
        assert digest(path) == manifest["splits"][split]["sha256"]
        with path.open() as f:
            count = 0
            for row in map(json.loads, f):
                count += 1
                assert (
                    row["query_id"] not in ids and norm(row["query"]) not in questions
                )
                ids.add(row["query_id"])
                questions.add(norm(row["query"]))
                docs = set(map(norm, row["docs"]))
                assert len(docs) == len(row["docs"]) == 8 and "" not in docs
                if split == "dev":
                    dev_texts.update(docs)
                else:
                    assert docs.isdisjoint(dev_texts)
                assert 0 <= row["label"] < 8
                assert sorted(row["source_indices"]) == list(range(8))
                scores = [
                    (a + b) / 2
                    for a, b in zip(
                        *(row["teacher_scores"][t] for t in TEACHERS), strict=True
                    )
                ]
                assert (
                    len(scores) == 8
                    and scores == row["scores"]
                    and all(0 <= s <= 1 for s in scores)
                )
                order = sorted(scores, reverse=True)
                assert row["ranks"] == [order.index(s) + 1 for s in scores]
            assert count == n
