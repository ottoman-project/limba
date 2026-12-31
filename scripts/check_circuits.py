"""Compare local and shared value edits and receiver replay with offline PyTorch."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
from unittest.mock import patch

import numpy as np
import torch
from transformers.models.llama import modeling_llama

from check_interp import (ROOT, PAIR, add_adapter, encoded, flags, hook, verify_archive,
                          verify_reports)
from interop_reference import load, miniature


@torch.no_grad()
def reference(model, blocks, pair, sites, receiver=None, row=None, *, only=None):
    """Run individual forwards with exactly one edit. Capture before editing."""
    keys = set(sites)
    if receiver:
        keys.add(receiver)
    captured = {}
    edit = None
    eager = modeling_llama.eager_attention_forward

    def change(name, x):
        if name not in keys:
            return x
        captured[name] = x.clone()
        if edit is None or name != edit[0]:
            return x
        y = x.clone()
        y[:, edit[1]] = edit[2]
        return y

    def attention(module, query, key, value, *args, **kw):
        prefix = f"layers.{module.layer_idx}."
        if not any(k.startswith(prefix) and k.count(".") == 3 for k in keys):
            return eager(module, query, key, value, *args, **kw)
        v = torch.stack([change(prefix+f"kv_value.{j}", x)
                         for j, x in enumerate(value.unbind(1))], dim=1)
        out, probs = eager(module, query, key, v, *args, **kw)
        group = query.shape[1] // v.shape[1]
        result = out.clone()
        for h in range(query.shape[1]):
            name = prefix+f"value.{h}"
            local = change(name, v[:, h // group])
            pattern = change(prefix+f"pattern.{h}", probs[:, h])
            if edit and edit[0] in (name, prefix+f"pattern.{h}"):
                result[:, :, h] = pattern.bmm(local)
            result[:, :, h] = change(prefix+f"head.{h}", result[:, :, h])
        return result, probs

    def forward(ids, replacement=None):
        nonlocal edit, captured
        captured, edit = {}, replacement
        logits = model(torch.tensor([ids]), use_cache=False).logits[0, -1]
        assert captured.keys() == keys
        return float(logits[pair["positive"]])-float(logits[pair["negative"]]), captured

    handles, results, controls = [], {}, {}
    try:
        for name in keys:
            parts = name.split(".")
            if len(parts) == 3:
                handles.append(hook(blocks[int(parts[1])], parts[2], lambda x, k=name: change(k, x)))
        with patch.object(modeling_llama, "eager_attention_forward", attention):
            clean, source = forward(pair["clean"])
            base, _ = forward(pair["corrupt"])
            if receiver:
                row = len(pair["clean"])-1 if row is None else row
                control, _ = forward(pair["corrupt"], (receiver, row, source[receiver][:, row]))
            for site in sites:
                for pos in range(len(pair["clean"])):
                    if only is not None and (site, pos) not in only:
                        continue
                    donor = source[site][:, pos]
                    score, induced = forward(pair["corrupt"], (site, pos, donor))
                    if receiver:
                        controls[site, pos] = [score, score-base, control, control-base]
                        score, _ = forward(pair["corrupt"], (receiver, row, induced[receiver][:, row]))
                    results[site, pos] = [clean, base, score, score-base]
    finally:
        for handle in handles:
            handle.remove()
    return source, results, controls


def verify_trace(folder, pairs, refs, receiver, row, tol):
    meta = verify_reports(folder, pairs, [ref[1] for ref in refs], tol)
    assert meta["method"] == "receiver_replay" and meta["receiver"] == receiver
    received = {}
    for line in (folder/"results.jsonl").read_text().splitlines():
        r = json.loads(line)
        i, key, pos = r["index"], r["site"], r["position"]
        actual = [r[k] for k in ("sender_patched", "sender_delta", "receiver_patched", "receiver_delta")]
        np.testing.assert_allclose(actual, refs[i][2][key, pos], atol=2*tol, rtol=2*tol)
        assert r["sender_delta"] == r["sender_patched"]-r["corrupt"]
        assert r["receiver_delta"] == r["receiver_patched"]-r["corrupt"]
        assert r["receiver_position"] == (r["length"]-1 if row is None else row)
        if pos > r["receiver_position"]:
            assert r["delta"] == 0
        received[i, key, pos] = r
    for group in json.loads((folder/"summary.json").read_text())["groups"]:
        n = group["length"]
        assert group["receiver_position"] == (n-1 if row is None else row)
        idx = [i for i, pair in enumerate(pairs) if len(pair["clean"]) == n]
        for effect in group["effects"]:
            cells = [received[i, effect["site"], effect["position"]] for i in idx]
            assert effect["mean_sender_delta"] == np.mean([r["sender_delta"] for r in cells])
            assert group["mean_receiver_delta"] == np.mean([r["receiver_delta"] for r in cells])
        top = max(group["effects"], key=lambda r: abs(r["mean_delta"]))
        assert group["strongest"] == {k: top[k] for k in ("site", "position", "mean_delta")}
    return meta


def invalid(run, src, root):
    dest = root/"invalid"
    for opts in [[], ["--receiver", "layers.0.value.1"], ["--receiver", "layers.1.value"],
                 ["--receiver", "layers.2.head.1"], ["--receiver", "layers.1.value.4"],
                 ["--receiver", "layers.1.kv_value.2"], ["--receiver", "layers.1.value.01"],
                 ["--receiver", "layers.1.value.1", "--receiver-position", 5],
                 ["--receiver", "layers.1.value.1", "--layers", "0:2"]]:
        run("trace", "--model", src, *flags(PAIR), *opts, "--output", dest, bad=True)
    for opts in [["--sites", "kv_value,value"], ["--sites", "kv_value", "--heads", 2],
                 ["--sites", "value", "--heads", 4], ["--receiver", "layers.1.value.1"]]:
        run("patch", "--model", src, *flags(PAIR), *opts, "--output", dest, bad=True)
    assert not dest.exists()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=ROOT/"build/smollm2")
    parser.add_argument("--binary", type=Path, default=ROOT/"examples/corpus/build/release/corpus")
    parser.add_argument("--metal", action="store_true")
    parser.add_argument("--real", action="store_true")
    parser.add_argument("--lora", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    root = ROOT/"private/validation"/datetime.now(timezone.utc).strftime("circuits-%Y%m%dT%H%M%S.%fZ")
    root.mkdir(parents=True)
    print(root, flush=True)

    def run(*argv, bad=False):
        cmd = list(map(str, [args.binary, *argv]))
        p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=600)
        with (root/"commands.jsonl").open("a") as f:
            print(json.dumps(dict(cmd=cmd, code=p.returncode, out=p.stdout, err=p.stderr)), file=f)
        if p.returncode != int(bad):
            raise ValueError(cmd, p.stdout, p.stderr)

    for real in ([False, True] if args.real else [False]):
        src = args.model if real else root/"tiny"
        if not real:
            miniature(src, args.model, False)
            invalid(run, src, root)
        tok, model = load(src)
        blocks = model.model.layers
        layer, head = (23, 4) if real else (1, 2)
        cfg = model.config
        kv = head // (cfg.num_attention_heads // cfg.num_key_value_heads)
        tol = 1e-3 if real else 1e-4
        pair = encoded(tok, PAIR)
        for lora in ([False, True] if args.lora else [False]):
            name = ("real" if real else "tiny")+("-lora" if lora else "")
            adapter = root/(name+"-adapter")
            if lora:
                model = add_adapter(model, adapter)
            values = {}
            for kind, count in [("value", cfg.num_attention_heads), ("kv_value", cfg.num_key_value_heads)]:
                sites = [f"layers.{layer}.{kind}.{h}" for h in range(count)]
                values[kind] = reference(model, blocks, pair, sites)
            end = 1 if lora else layer
            senders = [f"layers.{i}.{k}" for i in range(end) for k in ("attention", "mlp")]
            receiver = f"layers.{layer}.value.{head}"
            trace = reference(model, blocks, pair, senders, receiver, 3)
            if real and not lora:
                template_file = ROOT/"examples/corpus/fixtures/circuits.jsonl"
                templates = [encoded(tok, json.loads(line)) for line in template_file.read_text().splitlines()]
                template_refs = [reference(model, blocks, p, ["layers.0.mlp"], receiver, 3)
                                 for p in templates]
            for dev in (["cpu", "metal"] if args.metal else ["cpu"]):
                label = name+"-"+dev
                opts = ["--model", src, "--device", dev]
                if dev == "cpu":
                    opts += ["--workers", 4]
                if lora:
                    opts += ["--adapter", adapter]
                for kind, (source, patches, _) in values.items():
                    common = [*opts, "--layers", f"{layer}:{layer+1}", "--sites", kind]
                    folder = root/(label+"-"+kind+"-archive")
                    run("activations", *common, "--prompt", PAIR["clean"], "--verify", "--output", folder)
                    meta = verify_archive(folder, pair["clean"], dev, source, tol)
                    assert meta[kind+"_bytes"] == meta["capture_bytes"]
                    assert meta["kv_heads"] == cfg.num_key_value_heads
                    assert meta["query_heads"] == cfg.num_attention_heads
                    assert bool(meta["adapter"]) == lora
                    dest = root/(label+"-"+kind)
                    run("patch", *common, *flags(PAIR), "--output", dest)
                    assert verify_reports(dest, [pair], [patches], tol)["sites"] == list(source)
                folder = root/(label+"-trace")
                run("trace", *opts, *flags(PAIR), "--receiver", receiver, "--receiver-position", 3,
                    "--layers", f"0:{end}", "--output", folder)
                doc = verify_trace(folder, [pair], [trace], receiver, 3, tol)
                assert doc["sites"] == senders
                assert doc["adapter"] == meta["adapter"] and doc["base"] == meta["base"]
                if real and not lora:
                    dest = root/(label+"-templates")
                    run("trace", *opts, "--pairs", template_file, "--receiver", receiver,
                        "--receiver-position", 3, "--layers", "0:1", "--sites", "mlp", "--output", dest)
                    verify_trace(dest, templates, template_refs, receiver, 3, tol)
                if not real and not lora:
                    inputs = [PAIR, PAIR | dict(clean="<", corrupt="&"), PAIR | dict(clean=PAIR["corrupt"])]
                    file = root/"pairs.jsonl"
                    file.write_text("".join(json.dumps(p)+"\n" for p in inputs))
                    pairs = [encoded(tok, p) for p in inputs]
                    for target in [f"layers.1.kv_value.{kv}", "layers.1.head.1"]:
                        dest = root/(label+"-"+target)
                        refs = [reference(model, blocks, p, ["layers.0.value.1"], target) for p in pairs]
                        run("trace", *opts, "--pairs", file, "--receiver", target, "--sites", "value",
                            "--heads", 1, "--repeat", 2, "--output", dest)
                        verify_trace(dest, pairs, refs, target, None, tol)
    print("Circuit checks passed.", flush=True)


if __name__ == "__main__":
    main()
