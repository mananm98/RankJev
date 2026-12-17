import json

import pytest

from scripts import permutation_pilot as strict


def test_permutation_prompt_and_reversal():
    docs = list("abcdefgh")
    row = {"query": "test", "docs": docs, "scores": [0] * 8, "label": 1}
    body = json.loads(strict.payload(row, reverse=True)["input"])
    assert body == {
        "query": "test",
        "passages": [{"id": i, "text": d} for i, d in enumerate(reversed(docs))],
    }
    order = [1, 7, 2, 5, 0, 6, 4, 3]
    answer = {
        "output": [
            {
                "type": "message",
                "content": [
                    {"type": "output_text", "text": json.dumps({"order": order})}
                ],
            }
        ]
    }
    assert strict.decode(answer, False) == order
    assert strict.decode(answer, True) == [6, 0, 5, 2, 7, 1, 3, 4]
    assert strict.ranks(order) == [5, 1, 3, 8, 7, 4, 6, 2]


@pytest.mark.parametrize(
    "order",
    [
        [1, 1, 2, 3, 4, 5, 6, 7],
        list(range(7)),
        list(range(1, 9)),
        [False, 1, 2, 3, 4, 5, 6, 7],
        ["0", 1, 2, 3, 4, 5, 6, 7],
    ],
)
def test_bad_output(order):
    with pytest.raises(ValueError):
        strict.validate(order)


def test_comparison_uses_best_first_direction(tmp_path, monkeypatch):
    monkeypatch.setattr(strict, "OUT", tmp_path)
    row = {
        "query_id": "q",
        "query": "test",
        "docs": list("abcdefgh"),
        "label": 7,
        "scores": list(range(8)),
        "ranks": list(range(8, 0, -1)),
        "teacher_scores": {},
        "source_indices": list(range(8)),
    }
    ledger = {
        "q": {"order": list(range(7, -1, -1)), "cost": 1},
        "q/reverse": {"order": list(range(8)), "cost": 1},
    }
    strict.report([row], ledger)
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert summary["sol"]["mrr8"] == 1
    assert summary["comparison"]["strict_reversals"] == 0
    assert summary["order_check"]["strict_reversals"] == 28
    assert summary["order_check"]["same_winner"] == 0
