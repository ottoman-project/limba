"""Rebuild the small transformation experiments in float64 on PyTorch CPU."""
import argparse
import json
from pathlib import Path

import torch
from torch.nn import functional as F


def attend(q, k, v, packed=False):
    q, k, v = (a.transpose(0, 1) for a in (q, k, v))
    score = q @ k.transpose(-1, -2) / q.shape[-1]**0.5
    mask = torch.ones(3, 3, dtype=torch.bool).tril()
    if packed:
        mask[2, :2] = False
    p = score.masked_fill(~mask, -torch.inf).softmax(-1)
    return (p @ v).transpose(0, 1).flatten(1)


def loss(logits):
    return F.cross_entropy(logits, torch.tensor([2, 1, -1]), ignore_index=-1)


def local(w, passes):
    token = w[-1, "token"].requires_grad_()
    x = token[[1, 2, 1]] + w[-1, "position"]

    def norm(x, name, layer=0):
        return F.layer_norm(x, (4,), w[layer, name+".weight"].flatten(), w[layer, name+".bias"].flatten())

    def project(x, name):
        return x @ w[0, name+".weight"] + w[0, name+".bias"]

    losses = []
    for _ in range(passes):
        a = norm(x, "ln1")
        z = attend(*(project(a, name).reshape(3, 2, 2) for name in "qkv"))
        x = x + project(z, "o")
        x = x + project(F.gelu(project(norm(x, "ln2"), "up"), approximate="tanh"), "down")
        losses.append(loss(norm(x, "final", 1) @ token.T))
    return (losses[0] if passes == 1 else .3*losses[0] + .7*losses[1]), token


def llama(w, adapter):
    embedding = w[-1, "embed_tokens.weight"]
    target = (w[0, "self_attn.q_proj.lora_B.weight"] if adapter else embedding).requires_grad_()

    def norm(x, name, layer=0):
        return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-5) * w[layer, name+".weight"]

    def project(x, name):
        weight = w[0, name+".weight"]
        if adapter:
            weight = weight + w[0, name+".lora_B.weight"] @ w[0, name+".lora_A.weight"]
        return x @ weight.T

    def rotate(x):
        angle = torch.arange(3)[:, None, None] * 100000.0 ** (-torch.arange(2)/2)
        a, b = x.chunk(2, -1)
        return torch.cat((a*angle.cos() - b*angle.sin(), b*angle.cos() + a*angle.sin()), -1)

    x = embedding[[1, 2, 1]]
    a = norm(x, "input_layernorm")
    q, k, v = (project(a, f"self_attn.{name}_proj").reshape(3, -1, 4) for name in "qkv")
    x = x + project(attend(rotate(q), rotate(k), v), "self_attn.o_proj")
    a = norm(x, "post_attention_layernorm")
    x = x + project(F.silu(project(a, "mlp.gate_proj")) * project(a, "mlp.up_proj"), "mlp.down_proj")
    return loss(norm(x, "norm", 1) @ embedding.T), target


def check(path):
    weights, arrays, seen = {}, {}, set()
    for line in path.read_text().splitlines():
        if line.startswith("weight "):
            _, layer, name, m, n, data = line.split(maxsplit=5)
            weights[int(layer), name] = torch.tensor(json.loads(data)).reshape(int(m), int(n))
        elif line.startswith(("gradient ", "direction ", "product ", "input ")):
            key, data = line.split(maxsplit=1)
            arrays[key] = torch.tensor(json.loads(data))
        elif line.startswith("probe "):
            _, name, _, value, _, slope, _, _ = line.split()
            if name == "grouped":
                target = arrays["input"].reshape(3, 256).requires_grad_()
                q, k, v = (a.reshape(3, -1, 64) for a in target.split([128, 64, 64], 1))
                y = attend(q, k, v, packed=True).square().sum()
            elif name in ("local", "looped"):
                y, target = local(weights, 1 if name == "local" else 2)
            else:
                y, target = llama(weights, name == "lora")
            g, = torch.autograd.grad(y, target, create_graph=True)
            dot = g.flatten() @ arrays["direction"]
            h, = torch.autograd.grad(dot, target)
            errors = {}
            for key, actual, expected in [
                ("loss", torch.tensor(float(value)), y),
                ("jvp", torch.tensor(float(slope)), dot),
                ("gradient", arrays["gradient"], g.flatten()),
                ("product", arrays["product"], h.flatten()),
            ]:
                expected = expected.detach()
                errors[key] = float(((actual - expected).abs() / (1+expected.abs())).max())
                torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-5)
            print(path.name, name, errors)
            weights, arrays = {}, {}
            seen.add(name)
    assert seen == {"grouped", "llama", "lora", "local", "looped"}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", type=Path, nargs="+")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float64)
    for log in args.logs:
        check(log)
