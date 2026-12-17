import json
from types import SimpleNamespace

import pytest

from scripts import teacher_pilot as pilot


def example():
    return {
        "query_id": "q",
        "query": "test",
        "docs": list("abcdefgh"),
        "scores": list(range(8)),
        "label": 0,
        "teacher_scores": {},
    }


def test_blind_and_realign():
    row = example()
    body = json.loads(pilot.payload(row, True)["input"])
    assert body == {"query": "test", "passages": list("hgfedcba")}
    answer = {
        "output": [
            {
                "type": "message",
                "content": [
                    {"type": "output_text", "text": '{"grades":[0,1,2,3,0,1,2,3]}'}
                ],
            }
        ]
    }
    assert pilot.decode(answer, True) == [3, 2, 1, 0] * 2
    answer["output"][0]["content"][0]["text"] = '{"grades":[0]}'
    with pytest.raises(ValueError):
        pilot.decode(answer, False)


def test_tie_and_direction():
    metric = pilot.selected_metrics([3, 1, 3], 2)
    assert metric["hit1"] == 0.5 and metric["mrr8"] == 0.75
    assert pilot.pairs([3, 2, 1], [2, 3, 1])[-2:] == (1, 3)
    assert pilot.pairs([3, 2, 1], [3, 3, 1])[-2:] == (0, 2)


def test_budget_and_resume(monkeypatch, tmp_path):
    monkeypatch.setattr(pilot, "OUT", tmp_path)
    monkeypatch.setattr(
        pilot.requests, "get", lambda *a, **kw: SimpleNamespace(status_code=200)
    )

    def post(*args, **kwargs):
        body = {
            "usage": {"input_tokens": 900, "output_tokens": 100},
            "status": "completed",
            "model": pilot.MODEL,
            "output": [
                {
                    "type": "message",
                    "content": [
                        {"type": "output_text", "text": '{"grades":[3,2,1,0,1,2,3,0]}'}
                    ],
                }
            ],
        }
        return SimpleNamespace(status_code=200, json=lambda: body)

    monkeypatch.setattr(pilot.requests, "post", post)
    ledger = {}
    monkeypatch.setattr(pilot, "BUDGET", 1)
    pilot.run([example()], ledger, "dummy")
    assert not ledger
    monkeypatch.setattr(pilot, "BUDGET", 2000000)
    pilot.run([example()], ledger, "dummy")
    assert sum(v["cost"] for v in ledger.values()) == 5600
    monkeypatch.setattr(
        pilot.requests, "post", lambda *a, **kw: pytest.fail("duplicate charge")
    )
    pilot.run([example()], ledger, "dummy")
    assert pilot.summarize([example()], ledger)["reversed"] == 1


def test_exhausted_credit_stops_immediately(monkeypatch, tmp_path):
    monkeypatch.setattr(pilot, "OUT", tmp_path)
    monkeypatch.setattr(
        pilot.requests, "get", lambda *a, **kw: SimpleNamespace(status_code=200)
    )

    def exhausted(*args, **kwargs):
        return SimpleNamespace(
            status_code=429,
            json=lambda: {"error": {"code": "credit_balance_exhausted"}},
        )

    monkeypatch.setattr(pilot.requests, "post", exhausted)
    monkeypatch.setattr(
        pilot.time, "sleep", lambda *a: pytest.fail("No retry on exhausted balance")
    )
    ledger = {}
    with pytest.raises(RuntimeError, match="credit_balance_exhausted"):
        pilot.run([example()], ledger, "dummy")
    assert ledger == {}
