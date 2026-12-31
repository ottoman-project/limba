"""Optional independent MPS comparison. Print the same timing fields as the Yugo probe."""
import os
import time

os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "0"
import torch


def fill(rows, cols, seed):
    values = (torch.arange(rows * cols) * seed + 1) % 31 - 15
    return (values.float() / 32).view(rows, cols).to("mps")


def probe(m, k, n, count):
    a, b = fill(m, k, 7), fill(k, n, 11)
    y = torch.empty((m, n), device="mps")
    torch.mps.synchronize()
    for sample in range(11):
        start = time.perf_counter_ns()
        for _ in range(count):
            torch.mm(a, b, out=y)
        torch.mps.synchronize()
        us = (time.perf_counter_ns() - start) / (1000 * count)
        if sample >= 2:
            print("gemm", m, k, n, "batch", count, "us", us)
    for r, c in [(0, 0), (m // 2, n // 2), (m - 1, n - 1)]:
        expected = a[r].cpu().double() @ b[:, c].cpu().double()
        assert y[r, c].item() == expected.item()


if __name__ == "__main__":
    for shape in [(256, 192, 192, 1), (256, 192, 192, 64), (256, 192, 768, 64),
                  (256, 768, 192, 64), (256, 48, 256, 64), (256, 256, 48, 64),
                  (255, 191, 193, 64), (512, 512, 512, 64)]:
        probe(*shape)
