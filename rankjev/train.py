import argparse
import json
import math
import random
import time
from pathlib import Path

import torch
from transformers import AutoTokenizer

from .model import Ranker, pack
from .supervision import pair_agreement, ranking_loss


def run(
    mode,
    steps=4,
    limit=48,
    dev=4,
    layers=20,
    out="runs",
    data="data",
    target="auto",
    temperature=0.2,
):
    assert mode in ("pointwise", "listwise") and steps > 0 and dev > 0

    def load(split, n):
        with open(Path(data) / f"{split}.jsonl") as f:
            rows = f.readlines()
        if n > len(rows):
            raise ValueError("Requested more rows than available")
        random.Random(42).shuffle(rows)
        return list(map(json.loads, rows[:n]))

    train = load("train", steps)
    val = load("dev", dev)
    if target == "auto":
        target = "teacher" if "scores" in train[0] else "selected"
    if target == "teacher" and "scores" not in train[0]:
        raise ValueError("Run scripts/prepare_ranked.py and pass --data data/ranked")
    if any(("scores" in r) != ("scores" in train[0]) for r in train + val):
        raise ValueError("Mixed scored and unscored records")
    torch.manual_seed(42)
    device = (
        "cuda"
        if torch.cuda.is_available()
        else "mps"
        if torch.backends.mps.is_available()
        else "cpu"
    )
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")
    model = Ranker(mode, layers).to(device)
    opt = torch.optim.AdamW(
        [
            {"params": model.head.parameters(), "lr": 0.0002},
            {
                "params": [p for p in model.encoder.parameters() if p.requires_grad],
                "lr": 0.00005,
            },
        ]
    )

    def forward(row):
        batch = tuple(t.to(device) for t in pack(row, tok, limit))
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
            scores = model(batch)
        return scores.float(), len(batch[0])

    total = 0
    start = time.monotonic()
    for i, row in enumerate(train):
        if i == 1:
            start = time.monotonic()
        opt.zero_grad(set_to_none=True)
        scores, n = forward(row)
        loss = ranking_loss(scores, row, target, temperature)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        value = loss.item()
        if i or steps == 1:
            total += n
        if i % 10 == 0:
            print(mode, i, value, flush=True)
    duration = time.monotonic() - start
    model.eval()
    ranks = []
    agreement = []
    with torch.no_grad():
        for row in val:
            scores, _ = forward(row)
            if "scores" in row:
                agreement.append(pair_agreement(scores[0].tolist(), row["scores"]))
            ranks.append(
                scores[0].argsort(descending=True).tolist().index(row["label"]) + 1
            )
    metrics = {
        "mode": mode,
        "data": str(data),
        "target": target,
        "temperature": temperature if target == "teacher" else None,
        "steps": steps,
        "device": device,
        "layers": layers,
        "limit": limit,
        "dev": dev,
        "last_loss": value,
        "queries_sec": max(1, steps - 1) / duration,
        "tokens_sec": total / duration,
        "peak_gb": torch.cuda.max_memory_allocated() / 1e9
        if device == "cuda"
        else None,
        "mrr8": sum(1 / r for r in ranks) / dev,
        "ndcg8": sum(1 / math.log2(r + 1) for r in ranks) / dev,
    }
    if agreement:
        metrics["teacher_pair_agreement"] = sum(agreement) / len(agreement)
    dest = Path(out) / f"{mode}-{time.time_ns()}"
    dest.mkdir(parents=True)
    model.encoder.save_pretrained(dest / "adapter")
    torch.save(model.head.state_dict(), dest / "head.pt")
    (dest / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(metrics, flush=True)
    return metrics


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["pointwise", "listwise"])
    for name, default in {"steps": 4, "limit": 48, "dev": 4, "layers": 20}.items():
        p.add_argument("--" + name, type=int, default=default)
    p.add_argument("--data", default="data")
    p.add_argument("--target", choices=["auto", "selected", "teacher"], default="auto")
    p.add_argument("--temperature", type=float, default=0.2)
    run(**vars(p.parse_args()))
