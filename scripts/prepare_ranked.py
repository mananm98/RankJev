"""Build matched single-label and full-ranking examples from MS MARCO teacher scores."""

import gzip
import hashlib
import json
import math
import random
import unicodedata
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq
import requests

SOURCE = "hotchpotch/msmarco-context-relevance"
REVISION = "f0f9b9fbd2c9090b7b342beaf6ca3b2860550509"
TEACHERS = ("bge-reranker-v2-m3", "gte-reranker-modernbert-base")
SEED = 42
CACHE = Path("data/ranked_source")
OUT = Path("data/ranked")
FILES = {
    "freq2/train-00000-of-00003.parquet": "9151029999521d0a1af50e0dd22b92bb3362c31af3d1d79c5582c8e090a512ab",
    "freq2/train-00001-of-00003.parquet": "ae2d494f366bc603e0b5ce55863994d9c99ed13534cd5eacba3f4d8a9ec5dbce",
    "freq2/train-00002-of-00003.parquet": "37a80c2f89277c0063188fa963c5fc4341765d91d6f9e40bbd4d8e2533319d14",
    "freq2/validation-00000-of-00001.parquet": "b1d154be7183e9d410a38c23a4d1e11f1b0f9a9843d69923de6b01ce57cd16b7",
    "2019.gz": "d66f01dfa8a3e60fe375ba645efc004f97ff4dd2a424536b8d5810c16182a3b5",
    "2020.gz": "0c749b29fd8ca0ccbf129a1bdd283e4081d6c49e96d6bf6290ba554d5d71f7f1",
}


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def fetch(name):
    dest = CACHE / name.replace("/", "_")
    if dest.exists() and digest(dest) == FILES[name]:
        return dest
    url = (
        f"https://huggingface.co/datasets/{SOURCE}/resolve/{REVISION}/{name}"
        if name.endswith("parquet")
        else f"https://msmarco.z22.web.core.windows.net/msmarcoranking/msmarco-test{name[:4]}-queries.tsv.gz"
    )
    tmp = dest.with_suffix(".part")
    with requests.get(url, stream=True, timeout=120) as r, tmp.open("wb") as f:
        r.raise_for_status()
        for block in r.iter_content(1024**2):
            f.write(block)
    if digest(tmp) != FILES[name]:
        raise ValueError(f"Checksum mismatch for {name}")
    tmp.replace(dest)
    return dest


def norm(s):
    return " ".join(unicodedata.normalize("NFKC", s).casefold().split())


def convert(row):
    """Return all arrays in input order. Rank 1 is best. Ties share a rank."""
    docs = row["texts"]
    labels = row["labels"]
    scores = [row["teacher_scores." + t] for t in TEACHERS]
    if (
        not row["query"].strip()
        or not row["id"]
        or any(len(x) != 8 for x in [docs, labels, *scores])
        or any(not s.strip() for s in docs)
        or len(set(map(norm, docs))) != 8
        or sorted(labels) != [0] * 7 + [1]
        or any(
            v is None or not math.isfinite(v) or not 0 <= v <= 1
            for vs in scores
            for v in vs
        )
    ):
        return None
    means = [(x + y) / 2 for x, y in zip(*scores, strict=True)]
    if max(means) == min(means):
        return None
    idx = list(range(8))
    random.Random(f"{SEED}:{row['id']}").shuffle(idx)

    def permute(a):
        return [a[i] for i in idx]

    return {
        "query_id": row["id"],
        "query": row["query"].strip(),
        "docs": permute(docs),
        "source_indices": idx,
        "label": idx.index(labels.index(1)),
        "teacher_scores": {
            t: permute(s) for t, s in zip(TEACHERS, scores, strict=True)
        },
        "scores": permute(means),
        "ranks": permute([1 + sum(y > x for y in means) for x in means]),
    }


def sample(paths, n):
    # Draw uniformly over shards without decoding the full text corpus into Python.
    files = [pq.ParquetFile(p) for p in paths]
    size = sum(f.metadata.num_rows for f in files)
    ids = random.Random(SEED).sample(range(size), min(size, n * 2))
    wanted = set(ids)
    rows = {}
    offset = 0
    columns = [
        "id",
        "query",
        "texts",
        "labels",
        *["teacher_scores." + t for t in TEACHERS],
    ]
    for f in files:
        for batch in f.iter_batches(2048, columns=columns):
            local = [i for i in range(len(batch)) if offset + i in wanted]
            for i, row in zip(local, batch.take(local).to_pylist(), strict=True):
                rows[offset + i] = row
            offset += len(batch)
    for i in ids:
        yield rows.pop(i)


def prepare():
    CACHE.mkdir(exist_ok=True, parents=True)
    files = {name: fetch(name) for name in FILES}
    ids, queries, dev_docs = set(), set(), set()
    for name, path in files.items():
        if name.endswith(".gz"):
            with gzip.open(path, "rt") as f:
                for line in f:
                    qid, q = line.split("\t", 1)
                    ids.add("msmarco:" + qid)
                    queries.add(norm(q))
    manifest = {
        "source": SOURCE,
        "revision": REVISION,
        "sha256": FILES,
        "teachers": TEACHERS,
        "seed": SEED,
        "score": "arithmetic mean",
        "excluded_trec_query_ids": len(ids),
        "splits": {},
    }
    OUT.mkdir(parents=True, exist_ok=True)
    for source, split, n in [("validation", "dev", 256), ("train", "train", 10000)]:
        paths = [v for k, v in files.items() if k.startswith("freq2/" + source)]
        rows = []
        skipped = Counter()
        for raw in sample(paths, n):
            row = convert(raw)
            if row is None:
                skipped["invalid_or_flat"] += 1
                continue
            q = norm(row["query"])
            if q in queries or row["query_id"] in ids:
                skipped["excluded_or_duplicate_query"] += 1
                continue
            if split == "train" and dev_docs.intersection(map(norm, row["docs"])):
                skipped["shared_dev_text"] += 1
                continue
            queries.add(q)
            ids.add(row["query_id"])
            if split == "dev":
                dev_docs.update(map(norm, row["docs"]))
            rows.append(row)
            if len(rows) == n:
                break
        if len(rows) != n:
            raise ValueError(f"Insufficient {split} examples")
        output = OUT / f"{split}.jsonl"
        tmp = output.with_suffix(".tmp")
        with tmp.open("w") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
        tmp.replace(output)
        stats = {
            "rows": n,
            "sha256": digest(output),
            "skipped": skipped,
            "selected_at_top": sum(r["ranks"][r["label"]] == 1 for r in rows),
            "groups_with_ties": sum(len(set(r["ranks"])) < 8 for r in rows),
            "selected_positions": Counter(r["label"] for r in rows),
        }
        manifest["splits"][split] = stats
        print(split, stats, flush=True)
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    prepare()
