import argparse
import json
import math
import random
import time
from pathlib import Path

import torch
from transformers import AutoTokenizer

from .model import Ranker, pack


def run(mode, steps=4, limit=48, dev=4, layers=20, out="runs", data="data"):
    assert mode in ("pointwise", "listwise") and steps > 0 and dev > 0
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

    def load(split, n):
        with open(Path(data) / f"{split}.jsonl") as f:
            rows = f.readlines()
        if n > len(rows):
            raise ValueError("Requested more rows than available")
        random.Random(42).shuffle(rows)
        return list(map(json.loads, rows[:n]))

    def forward(row):
        batch = tuple(t.to(device) for t in pack(row, tok, limit))
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
            scores = model(batch)
        return scores.float(), len(batch[0])

    train = load("train", steps)
    val = load("dev", dev)
    total = 0
    start = time.monotonic()
    for i, row in enumerate(train):
        if i == 1:
            start = time.monotonic()
        opt.zero_grad(set_to_none=True)
        scores, n = forward(row)
        loss = torch.nn.functional.cross_entropy(
            scores, torch.tensor([row["label"]], device=device)
        )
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
    with torch.no_grad():
        for row in val:
            scores, _ = forward(row)
            ranks.append(
                scores[0].argsort(descending=True).tolist().index(row["label"]) + 1
            )
    metrics = {
        "mode": mode,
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
    run(**vars(p.parse_args()))
