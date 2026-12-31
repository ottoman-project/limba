"""Offline autograd and exact intervention checks for model discover."""
import argparse
from collections import defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
from unittest.mock import patch
from xml.etree import ElementTree

import numpy as np
import torch
from transformers.models.llama import modeling_llama

from check_circuits import reference
from check_interp import ROOT, PAIR, add_adapter, encoded, flags, hook
from interop_reference import load, miniature


def gradients(model, blocks, pair, sites, receiver, row):
    """Differentiate the corrupt margin, optionally through one receiver row."""
    keys = set(sites)
    if receiver:
        keys.add(receiver)
    explicit = {int(name.split(".")[1]) for name in keys if name.count(".") == 3}
    eager = modeling_llama.eager_attention_forward
    values = {}

    def observe(key, x):
        if key in keys:
            # Cloning preserves the upstream graph and splits shared V consumers.
            x = x.clone().requires_grad_(torch.is_grad_enabled())
            values[key] = x
        return x

    def attention(module, query, key, value, *args, **kwargs):
        if module.layer_idx not in explicit:
            return eager(module, query, key, value, *args, **kwargs)
        prefix = f"layers.{module.layer_idx}."
        _, probs = eager(module, query, key, value, *args, **kwargs)
        shared = [observe(prefix+f"kv_value.{i}", v) for i, v in enumerate(value.unbind(1))]
        group = query.shape[1] // len(shared)
        heads = []
        for i, p in enumerate(probs.unbind(1)):
            v = observe(prefix+f"value.{i}", shared[i // group])
            pattern = observe(prefix+f"pattern.{i}", p)
            heads.append(observe(prefix+f"head.{i}", pattern.bmm(v)))
        return torch.stack(heads, dim=2), probs

    handles = []
    try:
        for name in keys:
            parts = name.split(".")
            if len(parts) == 3:
                handles.append(hook(blocks[int(parts[1])], parts[2], lambda x, k=name: observe(k, x)))
        with patch.object(modeling_llama, "eager_attention_forward", attention):
            with torch.no_grad():
                model(torch.tensor([pair["clean"]]), use_cache=False)
            clean, values = values, {}
            logits = model(torch.tensor([pair["corrupt"]]), use_cache=False).logits[0, -1]
            objective = logits[pair["positive"]] - logits[pair["negative"]]
            inputs = [values[name] for name in sites]
            if receiver:
                endpoint = values[receiver]
                downstream, = torch.autograd.grad(objective, endpoint, retain_graph=True)
                derivs = torch.autograd.grad(endpoint[:, row], inputs, grad_outputs=downstream[:, row])
            else:
                derivs = torch.autograd.grad(objective, inputs)
            with torch.no_grad():
                return {(name, pos): float(score)
                        for name, grad in zip(sites, derivs)
                        for pos, score in enumerate(((clean[name].double() - values[name].double())
                                                     * grad.double()).sum(-1)[0])}
    finally:
        for handle in handles:
            handle.remove()


def verify(folder, pairs, sites, k, model, blocks, tol, receiver=None, row=None):
    manifest = json.loads((folder/"manifest.json").read_text())
    assert manifest["attribution"] == "gradient_times_difference" and manifest["top_k"] == k
    assert manifest.get("receiver") == receiver and manifest["sites"] == sites
    assert manifest["pairs"] == [dict(index=i, line=i+1, **p) for i, p in enumerate(pairs)]
    groups = json.loads((folder/"summary.json").read_text())["groups"]
    rows, cells = defaultdict(list), defaultdict(list)
    for line in (folder/"results.jsonl").read_text().splitlines():
        r = json.loads(line)
        rows[r["index"]].append(r)
        cells[r["length"], r["site"], r["position"]].append(r)
    assert set(rows) == set(range(len(pairs)))
    errors, deltas = [], []
    for i, pair in enumerate(pairs):
        pos = len(pair["clean"])-1 if row is None else row
        expected = gradients(model, blocks, pair, sites, receiver, pos)
        actual = rows[i]
        order = {s: j for j, s in enumerate(sites)}
        assert actual == sorted(actual, key=lambda r: (-abs(r["estimate"]), order[r["site"]], r["position"]))
        for rank, r in enumerate(actual, 1):
            assert r["rank"] == rank and r["length"] == len(pair["clean"])
            pred = expected.pop((r["site"], r["position"]))
            errors.append(abs(pred-r["estimate"]))
            assert np.isclose(pred, r["estimate"], atol=tol, rtol=tol), (r, pred)
            if receiver and r["position"] > pos:
                assert r["estimate"] == 0
            if rank > k:
                assert all(r[key] is None for key in ("verified_rank", "delta", "patched", "recovery"))
        assert not expected
        chosen = {(r["site"], r["position"]) for r in actual[:k]}
        _, scores, controls = reference(model, blocks, pair, sorted({s for s, _ in chosen}),
                                        receiver, pos, only=chosen)
        for rank, r in enumerate(sorted(actual[:k], key=lambda x: -abs(x["delta"])), 1):
            key = r["site"], r["position"]
            assert r["verified_rank"] == rank and r["patched"]-r["corrupt"] == r["delta"]
            exact = scores[key]
            deltas.append(abs(exact[-1] - r["delta"]))
            np.testing.assert_allclose([r[k] for k in ("clean", "corrupt", "patched", "delta")],
                                       exact, rtol=2*tol, atol=2*tol)
            gap = r["clean"] - r["corrupt"]
            defined = abs(gap) > 1e-6 * max(1, abs(r["clean"]), abs(r["corrupt"]))
            assert r["recovery"] == (r["delta"]/gap if defined else None)
            if receiver:
                assert r["receiver_position"] == pos
                np.testing.assert_allclose([r[k] for k in ("sender_patched", "sender_delta",
                                                           "receiver_patched", "receiver_delta")],
                                           controls[key], rtol=2*tol, atol=2*tol)
    for g in groups:
        n = g["length"]
        checked = []
        for effect in g["effects"]:
            members = cells.pop((n, effect["site"], effect["position"]))
            assert g["count"] == len(members)
            assert np.isclose(effect["mean_estimate"], np.mean([r["estimate"] for r in members]))
            measured = [r for r in members if r["delta"] is not None]
            checked.extend(measured)
            assert effect["verified_count"] == len(measured)
            if measured:
                assert np.isclose(effect["mean_delta"], np.mean([r["delta"] for r in measured]))
            else:
                assert effect["mean_delta"] is None
        assert g["verified_count"] == len(checked)
        assert np.isclose(g["mean_absolute_error"], np.mean([abs(r["delta"]-r["estimate"]) for r in checked]))
    assert not cells
    maps = list(folder.glob("heatmap-*.svg"))
    assert len(maps) == len({s.split(".")[2] for s in sites})*len(groups)
    for svg in maps:
        ElementTree.parse(svg)
        assert "Mean estimate" in svg.read_text()
    print(folder.name, len(errors), "estimates, max error", max(errors),
          len(deltas), "interventions, max delta error", max(deltas), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, default=ROOT/"examples/corpus/build/release/corpus")
    parser.add_argument("--model", type=Path, default=ROOT/"build/smollm2")
    parser.add_argument("--metal", action="store_true")
    parser.add_argument("--real", action="store_true")
    parser.add_argument("--lora", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    root = ROOT/"private/validation"/datetime.now(timezone.utc).strftime("discover-%Y%m%dT%H%M%S.%fZ")
    root.mkdir(parents=True)
    print(root, flush=True)

    def run(*args_, bad=False):
        cmd = list(map(str, [args.binary, "discover", *args_]))
        p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=300)
        with (root/"commands.jsonl").open("a") as f:
            print(json.dumps(dict(cmd=cmd, code=p.returncode, out=p.stdout, err=p.stderr)), file=f)
        if p.returncode != int(bad):
            raise ValueError(cmd, p.stdout, p.stderr)

    for real in ([False, True] if args.real else [False]):
        src = args.model if real else root/"tiny"
        if not real:
            miniature(src, args.model, False)
            for invalid in [("--top-k", "0"), ("--receiver-position", 1),
                            ("--receiver", "layers.0.mlp"), ("--top-k", "3", "--top-k", "1")]:
                run("--model", src, *flags(PAIR), *invalid, "--output", root/"invalid", bad=True)
            assert not (root/"invalid").exists()
        tok, model = load(src)
        model.requires_grad_(False)
        blocks = model.model.layers
        n = len(blocks)
        layer = 23 if real else 1
        receiver = f"layers.{layer}.value.{4 if real else 2}"
        heads = model.config.num_attention_heads
        pair = encoded(tok, PAIR)
        for lora in ([False, True] if args.lora else [False]):
            name = ("real" if real else "tiny")+("-lora" if lora else "")
            adapter = root/(name+"-adapter")
            if lora:
                model = add_adapter(model, adapter)
                model.requires_grad_(False)
            for device in (["cpu", "metal"] if args.metal else ["cpu"]):
                common = ["--model", src, "--device", device]
                if device == "cpu":
                    common += ["--workers", 4]
                if lora:
                    common += ["--adapter", adapter]

                def study(label, sites, *opts, k=10, via=None, row=None, dataset=None):
                    dest = root/f"{name}-{device}-{label}"
                    flags_ = list(flags(PAIR)) if dataset is None else ["--pairs", dataset, "--repeat", "2"]
                    if k != 10:
                        flags_ += ["--top-k", k]
                    if via:
                        flags_ += ["--receiver", via]
                    if row is not None:
                        flags_ += ["--receiver-position", row]
                    run(*common, *flags_, *opts, "--output", dest)
                    pairs = [pair] if dataset is None else [
                        encoded(tok, json.loads(line)) for line in dataset.read_text().splitlines()]
                    verify(dest, pairs, sites, k, model, blocks, 1e-3 if real else 1e-5, via, row)

                block_sites = [f"layers.{i}.{kind}" for i in range(n) for kind in ("attention", "mlp")]
                study("route", block_sites[:2*layer], via=receiver, row=3, k=4 if lora else 10)
                if real:
                    if not lora:
                        study("block", block_sites)
                    sites = [f"layers.{i}.{kind}.{h}" for i in range(n)
                             for h in range(heads) for kind in ("value", "head")]
                    study("heads", sites, "--sites", "head,value", k=4 if lora else 10)
                else:
                    sites = [f"layers.{i}.{kind}.{h}" for i in range(n)
                             for h in range(heads) for kind in ("value", "pattern", "head")]
                    study("mixed", sites, "--sites", "head,pattern,value", k=8)
                    if not lora:
                        file = root/"pairs.jsonl"
                        inputs = [PAIR, PAIR | dict(clean="<", corrupt="&"), PAIR | dict(clean=PAIR["corrupt"])]
                        file.write_text("".join(json.dumps(p)+"\n" for p in inputs))
                        study("kv", ["layers.0.kv_value.0", "layers.0.kv_value.1"],
                              "--sites", "kv_value", k=3, via="layers.1.head.2", dataset=file)
                        study("residual", ["layers.0.residual"], "--sites", "residual", "--layers", "0:1", k=20)
    print("Discovery checks passed.", flush=True)


if __name__ == "__main__":
    main()
