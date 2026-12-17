"""Build deterministic 1-positive, 7-unselected passage groups from MS MARCO QA."""

import json
import random
from pathlib import Path

import pyarrow.parquet as pq
import requests


def prepare():
    p = Path("data/train.parquet")
    p.parent.mkdir(exist_ok=True)
    if not p.exists():
        url = "https://huggingface.co/api/datasets/microsoft/ms_marco/parquet/v1.1/train/0.parquet"
        with (
            requests.get(url, stream=True, timeout=120) as r,
            p.with_suffix(".part").open("wb") as f,
        ):
            r.raise_for_status()
            for chunk in r.iter_content(1024**2):
                f.write(chunk)
        Path(f.name).replace(p)
    rng = random.Random(42)
    seen = set()
    examples = []
    for batch in pq.ParquetFile(p).iter_batches(1024, columns=["query", "passages"]):
        for row in batch.to_pylist():
            q = row["query"].strip()
            ps = row["passages"]
            if not q or q.casefold() in seen or sum(ps["is_selected"]) != 1:
                continue
            pos = ps["passage_text"][ps["is_selected"].index(1)].strip()
            neg = list(
                dict.fromkeys(
                    t.strip()
                    for t in ps["passage_text"]
                    if t.strip() and t.strip() != pos
                )
            )
            if not pos or len(neg) < 7:
                continue
            docs = rng.sample(neg, 7)
            label = rng.randrange(8)
            docs.insert(label, pos)
            examples.append(json.dumps({"query": q, "docs": docs, "label": label}))
            seen.add(q.casefold())
            if len(examples) == 10256:
                for name, rows in [
                    ("train", examples[:10000]),
                    ("dev", examples[10000:]),
                ]:
                    Path(f"data/{name}.jsonl").write_text("\n".join(rows) + "\n")
                    print(name, len(rows))
                return
    raise ValueError("Too few eligible queries")


if __name__ == "__main__":
    prepare()
