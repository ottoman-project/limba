"""Eager MPS counterpart to benchmarks/decoder/src/balkan.yugo."""
import os
import time

os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "0"
import numpy as np
import torch
import torch.nn.functional as F

from check_generation_reference import sample, uniforms
from torch_reference import Initializer

DEVICE = "mps"
WIDTH = 256
HEADS = 4
VOCAB = 4096


def ms(start):
    torch.mps.synchronize()
    return (time.perf_counter_ns() - start) / 1e6


def fingerprint(name, reverse, tensor):
    x = tensor.detach().cpu().numpy().reshape(-1).astype(np.float64)
    n = x.size
    print("check", name, str(reverse).lower(), n, x.mean(), np.sqrt(np.mean(x*x)),
          x[0], x[n//7], x[n//3], x[n//2], x[-1])


def part(name, reverse, shapes, fn, count=1, parameters=()):
    init = Initializer(DEVICE)

    def matrix(shape):
        x = init.weight(int(np.prod(shape[:-1])), shape[-1], 0.5)
        return x.detach().view(shape).requires_grad_(reverse)

    inputs = [matrix(shape) for shape in shapes]
    if reverse:
        dy = matrix(fn(*inputs).shape).detach()
    torch.mps.synchronize()
    for i in range(12):
        start = time.perf_counter_ns()
        if count > 1:
            outputs = [fn(*inputs) for _ in range(count)]
            y = outputs[-1]
        else:
            y = fn(*inputs)
        if reverse:
            gradients = torch.autograd.grad(y, [*inputs, *parameters], dy)
        elapsed = ms(start)
        if i >= 3:
            print("time", name, str(reverse).lower(), elapsed / count)
        if count > 1:
            del outputs
    fingerprint(name, reverse, y)
    if reverse:
        for grad in gradients:
            fingerprint(name, reverse, grad)


def heads(x):
    return x.view(*x.shape[:2], HEADS, WIDTH // HEADS).transpose(1, 2)


def attend(q, k, v, mask=None, causal=False):
    out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=causal)
    return out.transpose(1, 2).reshape(q.shape[0], q.shape[2], WIDTH)


def visibility(starts):
    j = torch.arange(starts.shape[1], device=DEVICE, dtype=torch.int32)
    return ((j >= starts.unsqueeze(-1)) & (j <= j[:, None])).unsqueeze(1)


def attention_part(name, length, reverse, packed=True, cached=False):
    batch = 1 if cached else 1024 // length
    rows = 1 if cached else length
    shape = (batch, length, WIDTH)
    if packed and not cached:
        starts = (np.arange(length, dtype=np.int32) // 37 * 37)
        mask = visibility(torch.tensor(np.tile(starts, (batch, 1)), device=DEVICE))
    else:
        mask = None
    part(name, reverse, [(batch, rows, WIDTH), shape, shape],
         lambda q, k, v: attend(heads(q), heads(k), heads(v), mask, not packed and not cached))


def projection(name, rows, k, n, reverse, tied=False):
    if tied:
        part(name, reverse, [(rows, k), (n, k)], F.linear)
    else:
        part(name, reverse, [(rows, k), (k, n), (n,)],
             lambda x, w, b: F.linear(x, w.T, b))


def adamw(parameters):
    return torch.optim.AdamW(parameters, lr=0.0003, weight_decay=0.01, fused=True)


def optimizer_part():
    init = Initializer(DEVICE)
    weight = init.weight(VOCAB, WIDTH, 0.5)
    weight.grad = init.weight(VOCAB, WIDTH, 0.5).detach()
    opt = adamw([weight])
    torch.mps.synchronize()
    for i in range(12):
        start = time.perf_counter_ns()
        opt.step()
        elapsed = ms(start)
        if i >= 3:
            print("time adamw false", elapsed)
    for value in [weight, opt.state[weight]["exp_avg"], opt.state[weight]["exp_avg_sq"]]:
        fingerprint("adamw", False, value)


def parts():
    ids = torch.arange(1024).view(4, 256)
    tokens = (ids * 53 % 701).to(DEVICE, dtype=torch.int32)
    labels = (ids * 53 % VOCAB).masked_fill(ids % 11 == 0, -1).flatten().to(DEVICE)
    for reverse in (False, True):
        part("embedding", reverse, [(VOCAB, WIDTH)], lambda w: F.embedding(tokens, w))
        part("cross_entropy", reverse, [(4, 256, VOCAB)],
             lambda x: F.cross_entropy(x.flatten(0, 1), labels, ignore_index=-1, reduction="none").view(4, 256))
        part("layer_norm", reverse, [(1024, WIDTH), (WIDTH,), (WIDTH,)],
             lambda x, w, b: F.layer_norm(x, (WIDTH,), w, b))
        part("bias_gelu", reverse, [(1024, 1024), (1024,)],
             lambda x, b: F.gelu(x + b, approximate="tanh"))
        if not reverse:
            part("residual", False, [(1024, WIDTH)]*2, torch.add)
            part("squared_norm", False, [(VOCAB, WIDTH)], lambda x: x.square().sum())
        projection("hidden", 1024, WIDTH, WIDTH, reverse)
        projection("up", 1024, WIDTH, 1024, reverse)
        projection("down", 1024, 1024, WIDTH, reverse)
        projection("vocab", 1024, WIDTH, VOCAB, reverse, tied=True)
        attention_part("causal256", 256, reverse, packed=False)
        attention_part("stable256", 256, reverse)
        for length in [256, 512, 1024]:
            attention_part(f"packed{length}", length, reverse)
        block_part(reverse)
    projection("decode_hidden", 1, WIDTH, WIDTH, False)
    projection("decode_up", 1, WIDTH, 1024, False)
    projection("decode_down", 1, 1024, WIDTH, False)
    projection("decode_vocab", 1, WIDTH, VOCAB, False, tied=True)
    attention_part("decode_kv", 128, False, cached=True)
    for name, k, n in [("hidden", 256, 256), ("up", 256, 1024), ("down", 1024, 256)]:
        part("mm_" + name, False, [(1024, k), (k, n)], torch.mm, 8)
    part("mm_vocab", False, [(1024, 256), (4096, 256)], lambda a, b: a @ b.T, 8)
    part("mm_dx", False, [(1024, 1024), (256, 1024)], lambda a, b: a @ b.T, 8)
    part("mm_dw", False, [(1024, 256), (1024, 1024)], lambda a, b: a.T @ b, 8)
    part("mm_decode", False, [(1, 256), (256, 256)], torch.mm, 32)
    optimizer_part()


def new_block(init):
    return (init.norm(WIDTH), [init.projection(WIDTH, WIDTH) for _ in range(4)],
            init.norm(WIDTH), init.projection(WIDTH, WIDTH*4), init.projection(WIDTH*4, WIDTH))


def block(x, params, mask, cache=None, offset=0):
    def linear(x, pair):
        return F.linear(x, pair[0].T, pair[1])

    first, projections, second, up, down = params
    y = F.layer_norm(x, (WIDTH,), *first)
    q, k, v = (heads(linear(y, p)) for p in projections[:3])
    if cache is not None:
        end = offset + x.shape[1]
        keys, values = cache
        keys[:, :, offset:end].copy_(k)
        values[:, :, offset:end].copy_(v)
        k, v = keys[:, :, :end], values[:, :, :end]
    x = x + linear(attend(q, k, v, mask, mask is None and offset == 0), projections[3])
    y = F.layer_norm(x, (WIDTH,), *second)
    return x + linear(F.gelu(linear(y, up), approximate="tanh"), down)


def block_part(reverse):
    init = Initializer(DEVICE)
    params = new_block(init)
    mask = visibility(story_inputs(256, 1)[2].to(DEVICE))
    with torch.set_grad_enabled(reverse):
        part("block", reverse, [(4, 256, WIDTH)], lambda x: block(x, params, mask),
             parameters=init.parameters)


class Decoder:
    def __init__(self, length, layers, iterations):
        init = Initializer(DEVICE)
        self.token = init.weight(VOCAB, WIDTH, 0.05)
        self.position = init.weight(length, WIDTH, 0.05)
        self.blocks = [new_block(init) for _ in range(layers)]
        self.iterations = iterations
        self.norm = init.norm(WIDTH)
        self.parameters = init.parameters

    def forward(self, ids, positions, mask=None, cache=None, offset=0):
        x = F.embedding(ids, self.token) + F.embedding(positions, self.position)
        for i, params in enumerate(self.blocks * self.iterations):
            x = block(x, params, mask, cache[i] if cache is not None else None, offset)
        x = F.layer_norm(x, (WIDTH,), *self.norm)
        return F.linear(x if cache is None else x[:, -1], self.token)


def story_inputs(length, step):
    i = torch.arange(1024).view(-1, length)
    j = i % length
    span = 37 + 11 * (i // length)
    pos = j % span
    x = (i * 53 + step * 211) % 3000
    labels = ((x + 53) % 3000).masked_fill((pos + 1 == span) | (j + 1 == length), -1)
    return x.int(), pos.int(), (j - pos).int(), labels


def story_model(name, length, layers, iterations):
    model = Decoder(length, layers, iterations)
    training = name.startswith("train")
    print("parameters", name, sum(p.numel() for p in model.parameters))
    if training:
        opt = adamw(model.parameters)
    torch.mps.synchronize()
    with torch.set_grad_enabled(training):
        for step in range(1, 13):
            inputs = story_inputs(length, step)
            start = time.perf_counter_ns()
            if training:
                opt.zero_grad(set_to_none=True)
            ids, positions, starts, targets = (x.to(DEVICE) for x in inputs)
            scores = model.forward(ids, positions, visibility(starts))
            loss = F.cross_entropy(scores.flatten(0, 1), targets.flatten(), ignore_index=-1)
            if training:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters, 1.0)
                opt.step()
            value = loss.item()
            elapsed = ms(start)
            print("step", name, step, value, elapsed)
    if training:
        fingerprint(name, False, model.token)


@torch.inference_mode()
def generate(batch, sampled):
    model = Decoder(256, 2, 4)
    shape = (batch, HEADS, 256, WIDTH//HEADS)
    cache = [(torch.empty(shape, device=DEVICE), torch.empty(shape, device=DEVICE)) for _ in range(8)]
    prompt = [[4094] + [(j*53+b*211) % 3000 for j in range(1, 128)] for b in range(batch)]
    positions = torch.arange(256, device=DEVICE, dtype=torch.int32).expand(batch, -1)
    torch.mps.synchronize()
    for rep in range(9):
        ids = []
        start = time.perf_counter_ns()
        draws = uniforms(67)
        x = torch.tensor(prompt, dtype=torch.int32, device=DEVICE)
        offset = 0
        for j in range(32):
            end = offset + x.shape[1]
            scores = model.forward(x, positions[:, offset:end], cache=cache, offset=offset).cpu()
            scores[:, -2] = -torch.inf  # exclude BOS
            if sampled:
                chosen = [sample(scores[0], next(draws), 40, 0.95)]
            else:
                chosen = scores.argmax(-1).tolist()
            ids.extend(chosen)
            if j == 0:
                first = (time.perf_counter_ns() - start) / 1e6
            if j < 31:
                x = torch.tensor(chosen, dtype=torch.int32, device=DEVICE).view(batch, 1)
                offset = end
        total = ms(start)
        print("generate", batch, str(sampled).lower(), rep, first, total)
        for token in ids:
            print("id", token)


if __name__ == "__main__":
    if not torch.backends.mps.is_available():
        raise RuntimeError("A physical MPS device is required")
    torch.set_num_threads(1)
    print("torch", torch.__version__, torch.backends.mps.get_name())
    parts()
    story_model("eval256", 256, 2, 4)
    story_model("train_stable", 256, 2, 4)
    story_model("train_loop", 256, 2, 4)
    story_model("train_shallow", 256, 2, 1)
    story_model("train_dense", 256, 8, 1)
    story_model("train_long", 512, 2, 4)
    generate(1, False)
    generate(4, False)
    generate(1, True)
