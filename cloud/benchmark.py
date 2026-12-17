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
def pilot(samples, data, target):
    from pathlib import Path

    import torch

    from rankjev.train import run

    Path(data).mkdir(exist_ok=True, parents=True)
    for name, s in samples.items():
        Path(data, name + ".jsonl").write_text(s)
    results = []
    for mode in ["pointwise", "listwise"]:
        torch.cuda.reset_peak_memory_stats()
        results.append(run(mode, steps=32, limit=128, dev=8, data=data, target=target))
        torch.cuda.empty_cache()
    return results


@app.local_entrypoint()
def main(ranked: bool = False, selected: bool = False):
    import itertools
    import json
    import time
    from pathlib import Path

    data = "data/ranked" if ranked else "data"
    samples = {}
    for name, n in [("train", 32), ("dev", 8)]:
        with open(f"{data}/{name}.jsonl") as f:
            samples[name] = "".join(itertools.islice(f, n))
    results = pilot.remote(samples, data, "selected" if selected else "auto")
    Path("runs").mkdir(exist_ok=True)
    Path(f"runs/pilot-{time.time_ns()}.json").write_text(json.dumps(results, indent=2))
