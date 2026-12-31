"""Opt-in offline PyTorch oracle for truncated SFT, full Llama and LoRA studies."""
import argparse
from datetime import datetime, timezone
import json
import subprocess
import sys

import numpy as np
import torch

from check_interop import ROOT, targets
from experiments.spec import BINARY
from interop_reference import load, miniature


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metal", action="store_true")
    parser.add_argument("--model", type=str, default="build/smollm2")
    args = parser.parse_args()
    torch.set_num_threads(4)
    root = ROOT / "private/validation" / datetime.now(timezone.utc).strftime("study-%Y%m%dT%H%M%S.%fZ")
    root.mkdir()
    print(root, flush=True)
    src, corpus = root / "mini", root / "data"
    miniature(src, ROOT / args.model, True)
    _, model = load(src)
    sample = root / "single.jsonl"
    sample.write_text('{"prompt":"A fox","completion":" ran across the road."}\n')
    subprocess.run([BINARY, "prepare", "--input", sample, "--task", "sft", "--validation",
                    ROOT / "examples/corpus/fixtures/sft-valid.jsonl", "--sequence", "16",
                    "--tokenizer-from-model", src, "--output", corpus], check=True)
    (ids, skip), = targets(corpus)
    assert skip > 0 and ids.size(1) > skip + 4
    scores = model(ids[:, :-1]).logits[0]
    loss = torch.nn.functional.cross_entropy(scores[skip:skip+3], ids[0, skip+1:skip+4])
    loss.backward()
    norm = sum(x.grad.double().square().sum() for x in model.parameters()).sqrt()
    expected = [loss.item(), norm.item()]
    print("PyTorch loss and gradient norm", expected, flush=True)
    for device in (["cpu", "metal"] if args.metal else ["cpu"]):
        spec = root / f"{device}.toml"
        spec.write_text(f'''version = 1
name = "{device}"
seeds = [7]
[datasets.dialog]
path = "data"
[training]
device = "{device}"
model = "mini"
batch = 2
max_tokens = 3
dataset = "dialog"
[variants.full]
baseline = true
[variants.lora]
lora_rank = 2
[evaluation]
primary = "mixed.minimal_pair.sum.accuracy"
[evaluation.suites.mixed]
input = "{ROOT / 'examples/corpus/fixtures/eval.jsonl'}"
boundary = "separate"
[benchmark]
warmup = 1
repetitions = 2
generation = true
max_new_tokens = 3
''')
        subprocess.run([sys.executable, "-B", ROOT / "scripts/experiment", "run", spec,
                        "--root", root], check=True)
        study = root / device
        full = study / "full/seed-07"
        rows = (full / "metrics.jsonl").read_text().splitlines()
        update, = [r for r in map(json.loads, rows) if r["event"] == "update"]
        actual = [update["loss"], update["gradient_norm"]]
        print(device, actual, flush=True)
        np.testing.assert_allclose(actual, expected, atol=1e-4, rtol=1e-4)
        report = json.loads((study / "report.json").read_text())
        assert all(r["status"] == "complete" and r["tokens"] == 3 for r in report["runs"])
        base, lora = [r["metrics"] for r in report["runs"]]
        assert base["model.parameters"] == sum(p.numel() for p in model.parameters())
        assert base["model.parameters"] == lora["model.frozen"] and lora["model.trainable"] == 224
        assert lora["training.estimated_flops"] < base["training.estimated_flops"]
        for metrics in [base, lora]:
            assert metrics["generation.first.median_ms"] > 0 and metrics["forward.median_ms"] > 0
        assert all(r["sd"] is None and r["low"] is None for r in report["paired"])
    print("Imported experiment reference checks passed.")


if __name__ == "__main__":
    main()
