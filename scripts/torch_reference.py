"""Optional external comparison. Recreate the seed-67 fixture with PyTorch primitives."""
import argparse
import math
import os
import time

os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "0"
import numpy as np
import torch
import torch.nn.functional as F

WIDTH = 192
HEADS = 4
SEQ = 256


class Initializer:
    def __init__(self, device):
        self.device = device
        self.draws = 0
        self.parameters = []

    def parameter(self, value):
        p = torch.nn.Parameter(torch.as_tensor(value, device=self.device))
        self.parameters.append(p)
        return p

    def weight(self, rows, cols, scale=None):
        count = rows * cols
        z = np.arange(self.draws + 1, self.draws + count + 1, dtype=np.uint64)
        self.draws += count
        z = 67 + z * np.uint64(0x9E3779B97F4A7C15)
        z = (z ^ (z >> 30)) * np.uint64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> 27)) * np.uint64(0x94D049BB133111EB)
        u = ((z ^ (z >> 31)) >> 40).astype(np.float32) / np.float32(2**24)
        if scale is None:
            scale = np.sqrt(np.float32(3) / np.float32(rows))
        return self.parameter(((u * 2 - 1) * np.float32(scale)).reshape(rows, cols))

    def projection(self, source, target):
        return self.weight(source, target), self.parameter(np.zeros(target, dtype=np.float32))

    def norm(self, width=WIDTH):
        return (self.parameter(np.ones(width, dtype=np.float32)),
                self.parameter(np.zeros(width, dtype=np.float32)))


def run(device, threads=4):
    if device == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS unavailable")
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    init = Initializer(device)
    token, position = init.weight(256, WIDTH, 0.05), init.weight(SEQ, WIDTH, 0.05)
    blocks = [(init.norm(), [init.projection(WIDTH, WIDTH) for _ in range(4)], init.norm(),
               init.projection(WIDTH, WIDTH * 4), init.projection(WIDTH * 4, WIDTH)) for _ in range(4)]
    norm = init.norm()
    assert sum(p.numel() for p in init.parameters) == 1878144
    optimizer = torch.optim.AdamW(init.parameters, lr=0.0003, weight_decay=0.01, foreach=(device == "cpu"))
    mask = torch.ones(SEQ, SEQ, dtype=torch.bool, device=device).triu(1)
    print("reference", torch.__version__, device, "params", 1878144, "threads", torch.get_num_threads())
    for step in range(40):
        start = time.perf_counter_ns()
        data = torch.tensor([97 + i % 4 for i in range(SEQ + 1)], device=device)
        optimizer.zero_grad(set_to_none=True)
        x = F.embedding(data[:-1], token) + position
        for first, projections, second, up, down in blocks:
            y = F.layer_norm(x, (WIDTH,), *first, eps=1e-5)
            q, k, v = [(y @ w + b).reshape(SEQ, HEADS, -1).transpose(0, 1)
                       for w, b in projections[:3]]
            scores = (q @ k.transpose(-2, -1)) / math.sqrt(WIDTH // HEADS)
            pattern = scores.masked_fill(mask, float("-inf")).softmax(-1)
            out = (pattern @ v).transpose(0, 1).reshape(SEQ, WIDTH)
            x = x + (out @ projections[3][0] + projections[3][1])
            y = F.layer_norm(x, (WIDTH,), *second, eps=1e-5)
            y = F.gelu(y @ up[0] + up[1], approximate="tanh")
            x = x + (y @ down[0] + down[1])
        logits = F.layer_norm(x, (WIDTH,), *norm, eps=1e-5) @ token.T
        loss = F.cross_entropy(logits, data[1:])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(init.parameters, 1.0, foreach=(device == "cpu"))
        optimizer.step()
        if device == "mps":
            torch.mps.synchronize()
        value = loss.item()
        ms = (time.perf_counter_ns() - start) / 1e6
        if not math.isfinite(value):
            raise ValueError("non-finite loss")
        print("step", step + 1, "loss", value, "ms", ms)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["mps", "cpu"], default="mps")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if not 1 <= args.threads <= 64:
        parser.error("--threads must be between 1 and 64")
    run(args.device, args.threads)
