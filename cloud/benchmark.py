"""Run one bounded pilot on public data only. Run from the project root."""

import modal

app = modal.App("rankjev-pilot")
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch==2.15.0", "transformers==5.27.1", "peft==0.22.0")
    .add_local_dir("rankjev", remote_path="/root/rankjev", ignore=["**/__pycache__/**"])
)


@app.function(
    image=image,
    gpu="A100-80GB",
    timeout=600,
    retries=0,
    max_containers=1,
    scaledown_window=2,
    cpu=(2, 4),
    memory=(8192, 16384),
)
def pilot(samples):
    from pathlib import Path

    import torch

    from rankjev.train import run

    Path("data").mkdir(exist_ok=True)
    for name, s in samples.items():
        Path("data", name + ".jsonl").write_text(s)
    results = []
    for mode in ["pointwise", "listwise"]:
        torch.cuda.reset_peak_memory_stats()
        results.append(run(mode, steps=32, limit=128, dev=8))
        torch.cuda.empty_cache()
    return results


@app.local_entrypoint()
def main():
    import itertools
    import json
    import time
    from pathlib import Path

    samples = {}
    for name, n in [("train", 32), ("dev", 8)]:
        with open(f"data/{name}.jsonl") as f:
            samples[name] = "".join(itertools.islice(f, n))
    results = pilot.remote(samples)
    Path("runs").mkdir(exist_ok=True)
    Path(f"runs/pilot-{time.time_ns()}.json").write_text(json.dumps(results, indent=2))
