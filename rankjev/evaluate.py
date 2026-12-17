"""Reload a saved adapter and check ranking stability on held-out queries."""

import argparse
import json
import random
from pathlib import Path

import torch
from peft import set_peft_model_state_dict
from safetensors.torch import load_file
from transformers import AutoTokenizer

from .model import Ranker, pack


@torch.no_grad()
def check(path, count):
    cfg = json.loads((path / "metrics.json").read_text())
    model = Ranker(cfg["mode"], cfg["layers"])
    weights = load_file(path / "adapter/adapter_model.safetensors")
    report = set_peft_model_state_dict(model.encoder, weights)
    if report.unexpected_keys or any("lora_" in k for k in report.missing_keys):
        raise RuntimeError("Adapter mismatch")
    model.head.load_state_dict(
        torch.load(path / "head.pt", map_location="cpu", weights_only=True)
    )
    # Audit order sensitivity without low-precision attention rounding.
    model.float().eval()
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")
    rows = (
        (Path(cfg.get("data", "data")) / "dev.jsonl")
        .read_text()
        .rstrip("\n")
        .split("\n")
    )
    random.Random(42).shuffle(rows)
    if not 1 <= count < len(rows):
        raise ValueError("Reserve one row for a distractor")
    worst = 0
    flips = pairs = 0
    rr = 0
    for i in range(count):
        row = json.loads(rows[i])

        def scores(docs, query=row["query"]):
            return model(pack({"query": query, "docs": docs}, tok, cfg["limit"]))[0]

        docs = row["docs"]
        base = scores(docs)
        rr += 1 / (1 + base.argsort(descending=True).tolist().index(row["label"]))
        reverse = scores(docs[::-1]).flip(0)
        worst = max(worst, (base - reverse).abs().max().item())
        extra = json.loads(rows[i + 1])["docs"][0]
        changed = scores(docs + [extra])[:-1]
        a, b = torch.triu_indices(len(docs), len(docs), 1)
        flips += int(((base[a] - base[b]) * (changed[a] - changed[b]) < 0).sum())
        pairs += len(a)
    print(
        {
            "queries": count,
            "mrr8": rr / count,
            "max_reverse_logit_delta": worst,
            "flips": flips,
            "pairs": pairs,
        }
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("path", type=Path)
    p.add_argument("--count", type=int, default=4)
    check(**vars(p.parse_args()))
