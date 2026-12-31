"""Compare exported local models with unpadded, full-window PyTorch inference."""
import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import struct
import subprocess

import torch
import torch.nn.functional as F

from toolchain import ROOT


def tokenize(path, prompt):
    merges = {pair: rank for rank, pair in
              enumerate(struct.iter_unpack("<HH", path.read_bytes()[48:-8]), 256)}
    ids = list(prompt.encode())
    while len(ids) > 1:
        rank, i = min((merges.get(pair, 65536), i) for i, pair in enumerate(zip(ids, ids[1:])))
        if rank == 65536:
            break
        ids[i:i+2] = [rank]
    return [256 + len(merges), *ids]


def logits(weights, c, ids, *, capture=None, replace=None, lens=None):
    width, heads = c["width"], c["heads"]
    ids = ids[-c["sequence"]:]
    n = len(ids)
    x = weights["token"][ids] + weights["position"][:n]
    mask = torch.ones(n, n, dtype=torch.bool).triu(1)

    def norm(t, name):
        return F.layer_norm(t, (width,), weights[name+".weight"], weights[name+".bias"])

    def project(t, name):
        return t @ weights[name+".weight"] + weights[name+".bias"]

    def visit(name, tensor):
        site = f"layers.{index}.{name}"
        if capture is not None:
            capture[site] = tensor
        if replace and site == replace[0]:
            tensor = tensor.clone()
            tensor[replace[1]] = replace[2]
        return tensor

    for index in range(c["layers"] * c.get("iterations", 1)):
        layer = index % c["layers"]
        key = f"layers.{layer}."
        x = visit("residual", x)
        y = norm(x, key+"ln1")
        q, k, v = (project(y, key+name).view(n, heads, -1).transpose(0, 1) for name in "qkv")
        scores = (q @ k.transpose(1, 2)) / math.sqrt(width // heads)
        attn = scores.masked_fill(mask, -math.inf).softmax(-1) @ v
        x = x + visit("attention", project(attn.transpose(0, 1).reshape(n, width), key+"o"))
        hidden = F.gelu(project(norm(x, key+"ln2"), key+"up"), approximate="tanh")
        x = x + visit("mlp", project(hidden, key+"down"))
        if lens is not None:
            lens.append(norm(x[-1], "final") @ weights["token"].T)
    return (norm(x, "final") @ weights["token"].T)[-1]


def uniforms(seed):
    """Match Limba's SplitMix64 draws, including its 24-bit float conversion."""
    mask = (1 << 64) - 1
    while True:
        seed = (seed + 0x9E3779B97F4A7C15) & mask
        z = seed
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & mask
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & mask
        yield ((z ^ (z >> 31)) >> 40) / 2**24


def sample(scores, draw, top_k=20, top_p=0.9):
    values, ids = scores.double().topk(top_k)
    cumulative = (values / 0.8).softmax(0).cumsum(0)
    end = int(torch.searchsorted(cumulative, top_p))
    return int(ids[torch.searchsorted(cumulative, cumulative[end] * draw, right=True)])


def verify_inspection(run, root, model, device, weights, config):
    """Replay every intervention on an independent, unpadded PyTorch graph."""
    from safetensors.torch import load_file

    root.mkdir()
    flags = ["--model", model, "--device", device]
    c = config.copy()
    if c.get("iterations", 1) > 1:
        c["iterations"] = 2
        flags += ["--iterations", 2]
    clean, corrupt = "X", "Y"
    pair = ["--clean", clean, "--corrupt", corrupt, "--positive", "!", "--negative", "?"]
    prompt = ["--prompt", clean]
    tokens = tokenize(model/"tokenizer", clean)
    other = tokenize(model/"tokenizer", corrupt)
    capture, lens = {}, []
    logits(weights, c, tokens, capture=capture, lens=lens)
    run("activations", *flags, *prompt, "--verify", "--output", root/"capture")
    stored = load_file(root/"capture/activations.safetensors")
    assert stored.keys() == capture.keys()
    for name, matrix in capture.items():
        torch.testing.assert_close(stored[name], matrix.unsqueeze(0), rtol=3e-5, atol=3e-5)
    run("lens", *flags, *prompt, "--positive", "!", "--output", root/"lens")
    metadata = json.loads((root/"lens/manifest.json").read_text())
    assert metadata["readout"] == "post_block_layernorm" and metadata["tokens"] == tokens
    rows = (root/"lens/lens.jsonl").read_text().splitlines()
    assert len(rows) == len(lens)
    for expected, row in zip(lens, map(json.loads, rows)):
        assert row["top_id"] == int(expected.argmax())
        assert abs(row["positive_logit"] - float(expected[33])) < 3e-5
    run("patch", *flags, *pair, "--output", root/"patch")
    patches = (root/"patch/results.jsonl").read_text().splitlines()
    assert len(patches) == len(tokens) * len(capture)
    for row in map(json.loads, patches):
        name, i = row["site"], row["position"]
        scores = logits(weights, c, other, replace=(name, i, capture[name][i]))
        assert abs(row["patched"] - float(scores[33] - scores[63])) < 3e-5
    run("trace", *flags, *pair, "--receiver", "layers.1.residual", "--output", root/"trace")
    run("discover", *flags, *pair, "--top-k", 2, "--output", root/"discover")
    texts = root/"prompts.txt"
    texts.write_text("X\nYY\nZ\n")
    run("sae", "collect", *flags, "--site", "layers.1.residual", "--input", texts, "--output", root/"data")
    run("sae", "train", "--device", device, "--data", root/"data", "--features", 8,
        "--steps", 3, "--batch", 2, "--output", root/"dictionary")
    run("sae", "edit", *flags, *prompt, "--positive", "!", "--negative", "?", "--feature", 0,
        "--scale", 0, "--sae", root/"dictionary", "--output", root/"edit")
    for split, a, b in [("select", "X", "Y"), ("eval", "A", "B")]:
        (root/split).write_text(json.dumps(dict(clean=a, corrupt=b, positive="!", negative="?"))+"\n")
    run("sae", "discover", *flags, "--sae", root/"dictionary", "--select", root/"select",
        "--eval", root/"eval", "--top-k", 2, "--output", root/"features")
    print(root.name, len(capture), "sites", len(lens), "lens rows", len(patches), "patches matched", flush=True)


def verify(binary, root, metal):
    from safetensors.torch import load_file

    def run(*args, cache_bytes=None):
        cmd = [str(binary), *map(str, args)]
        result = subprocess.run(cmd, cwd=ROOT, text=True, capture_output=True, timeout=180)
        with (root/"commands.log").open("a") as log:
            print(cmd, result.stdout, result.stderr, file=log)
        result.check_returncode()
        if cache_bytes is not None:
            reported = [int(line.split()[1]) for line in result.stderr.splitlines()
                        if line.startswith("cache_bytes ")]
            assert reported == ([cache_bytes] if cache_bytes else []), (reported, cache_bytes)
        return result.stdout

    for kind, width, context in [("bytes", 32, 8), ("bpe", 128, 8), ("looped", 32, 8),
                                 ("cached", 32, 64), ("cached-looped", 128, 64)]:
        folder = root/kind
        run("prepare", "--input", ROOT/"examples/corpus/fixtures/train.txt", "--tokenizer", "bytes" if kind == "bytes" else "bpe",
            "--separator", "<|endoftext|>", "--sequence", context, "--output", folder)
        source = root/f"{kind}-run"
        extra = (["--architecture", "looped-transformer", "--iterations", 3, "--dropout", 0.1]
                 if kind.endswith("looped") else [])
        run("train", *extra, "--data", folder, "--run-dir", source, "--width", width, "--heads", 2,
            "--layers", 2, "--batch", 2, "--max-steps", 3)
        model = root/f"{kind}-model"
        run("export", "--run-dir", source, "--output", model)
        c = json.loads((model/"config.json").read_text())
        weights = load_file(model/"model.safetensors")
        prompts = ["", "A fox", "A fox ran to the hill. 猫 ✓", "é"]
        if context == 64:
            prompts[2] = "猫" * 19
            assert context - 13 < len(tokenize(model/"tokenizer", prompts[2])) < context
        for device in (["cpu", "metal"] if metal else ["cpu"]):
            options = ["--model", model, "--device", device]
            if kind in ("bytes", "looped"):
                verify_inspection(run, root/f"inspect-{kind}-{device}", model, device, weights, c)
            generate = ["generate", *options, "--stream", "--ignore-eos", "--max-new-tokens", 14,
                        "--batch", 2, *(arg for text in prompts for arg in ("--prompt", text))]
            cache = 2 * context * width * c["layers"] * c.get("iterations", 1) * 8 if context >= 64 else 0
            output = run(*generate, cache_bytes=cache)
            rows = list(map(json.loads, output.splitlines()))
            if cache:
                control = run(*generate, "--no-cache", cache_bytes=0)
                assert rows == list(map(json.loads, control.splitlines()))
            seeded = run(*generate, "--temperature", 0.8, "--top-k", 20, "--top-p", 0.9, "--seed", 42,
                         cache_bytes=cache)
            sampled = list(map(json.loads, seeded.splitlines()))
            error = 0
            for i, text in enumerate(prompts):
                ids = tokenize(model/"tokenizer", text)
                if kind == "bpe" and i == 1:
                    assert max(ids[1:]) >= 256
                path = root/f"{kind}-{device}-{i}.bin"
                run("logits", *options, "--prompt", text, "--output", path)
                actual = torch.frombuffer(bytearray(path.read_bytes()), dtype=torch.float32)
                expected = logits(weights, c, ids)
                torch.testing.assert_close(actual, expected, atol=3e-5, rtol=3e-5)
                error = max(error, (actual - expected).abs().max().item())
                for stream, greedy in [(rows, True), (sampled, False)]:
                    history = ids.copy()
                    draws = uniforms(42)
                    tokens = [row["token"] for row in stream if row["index"] == i]
                    assert len(tokens) == 14
                    for token in tokens:
                        expected = logits(weights, c, history)
                        expected[c["bos"]] = -math.inf
                        prediction = expected.argmax().item() if greedy else sample(expected, next(draws))
                        assert token == prediction, (kind, device, history, token, prediction)
                        history.append(token)
            print(kind, device, "max_logit_error", error, "greedy_matches", len(rows),
                  "sampled_matches", len(sampled), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, default=ROOT/"examples/corpus/build/release/corpus")
    parser.add_argument("--metal", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    folder = ROOT/"private/validation"/datetime.now(timezone.utc).strftime("generation-ref-%Y%m%dT%H%M%S.%fZ")
    folder.mkdir()
    print(folder, flush=True)
    verify(args.binary, folder, args.metal)
