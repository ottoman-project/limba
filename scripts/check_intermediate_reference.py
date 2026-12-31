"""Check masked intermediate supervision against independent PyTorch forward passes."""
import argparse
import json
import math
import subprocess
from pathlib import Path

import torch
from toolchain import ROOT
from check_generation_reference import logits
from check_trainer import events, snapshot


def read_weights(folder):
    raw = bytearray((folder / "model.safetensors").read_bytes())
    n = int.from_bytes(raw[:8], 'little')
    weights = {}
    for key, meta in json.loads(raw[8:8+n]).items():
        if key == "__metadata__":
            continue
        assert meta["dtype"] == "F32"
        start, stop = meta["data_offsets"]
        value = torch.frombuffer(raw, dtype=torch.float32, offset=8+n+start, count=(stop-start)//4)
        weights[key] = value.reshape(meta["shape"]).double().requires_grad_()
    return weights


def check(dest, device):
    def run(*args):
        subprocess.run([ROOT / "scripts/model", *args], check=True)

    data = dest / "data"
    pair = dest / "sample.jsonl"
    dest.mkdir(parents=True)
    pair.write_text('{"prompt":"X","completion":"ab"}\n')
    run("prepare", "--task", "sft", "--input", pair, "--validation", pair,
        "--sequence", "8", "--tokenizer", "bytes", "--output", data)
    whole, split, first = dest / "whole", dest / "split", dest / "first"
    args = ["train", "--data", data, "--architecture", "looped-transformer",
            "--layers", "2", "--iterations", "4", "--width", "8", "--heads", "2",
            "--batch", "1", "--lr", "0.01", "--max-steps", "2", "--eval-every", "1",
            "--save-every", "1", "--device", device, "--intermediate-weight", "0.3"]
    run(*args, "--run-dir", whole)
    run(*args, "--run-dir", split, "--steps", "1")
    run("train", "--run-dir", split, "--resume-latest")
    assert snapshot(whole, 2).read_bytes() == snapshot(split, 2).read_bytes()
    run("export", "--run-dir", whole, "--step", "1", "--format", "limba", "--output", first)

    config = json.loads((first / "config.json").read_text())
    w = read_weights(first)
    ids = [config["bos"], ord("X"), ord("a"), ord("b"), config["eos"]]
    labels = torch.tensor(ids[2:])
    losses = []
    for passes in range(1, 5):
        cfg = dict(config, iterations=passes)
        scores = torch.stack([logits(w, cfg, ids[:end]) for end in range(2, 5)])
        losses.append(torch.nn.functional.cross_entropy(scores, labels))
    objective = 0.7 * losses[-1] + 0.1 * sum(losses[:-1])
    objective.backward()
    norm = sum(p.grad.square().sum() for p in w.values()).sqrt()
    train = events(whole, "update")[1]
    valid = events(whole, "validation")[0]
    assert train["weight"] == valid["weight"] == 3
    expected = [losses[-1].item(), objective.item(), norm.item()]
    actual = [valid["loss"], train["loss"], train["gradient_norm"]]
    print(device, "validation loss, training loss, gradient norm", actual, "reference", expected)
    assert abs(expected[0] - expected[1]) > 0.001
    for x, y in zip(actual, expected):
        assert math.isclose(x, y, rel_tol=3e-5, abs_tol=3e-5), (x, y)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New output directory")
    parser.add_argument("--device", choices=("cpu", "metal"), default="cpu")
    args = parser.parse_args()
    torch.set_num_threads(1)
    check(args.output, args.device)
