"""Offline PyTorch checks for Limba's sparse autoencoder commands."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import subprocess
from unittest.mock import patch

import numpy as np
import torch
from safetensors.torch import load_file
from transformers.models.llama import modeling_llama

from check_interp import ROOT, PAIR, add_adapter, encoded, hook
from interop_reference import load, miniature


def read(folder, name="manifest.json"):
    return json.loads((folder/name).read_text())


def lines(folder, name):
    return [json.loads(line) for line in (folder/name).read_text().splitlines()]


def close(actual, expected, tol=1e-5):
    np.testing.assert_allclose(actual, expected, rtol=tol, atol=tol)


def coefficients(x, state):
    z = torch.relu(x @ state["encoder"] + state["bias"])
    w = state["dictionary"]
    d = w * torch.rsqrt(w.square().sum(1, keepdim=True) + 1e-12)
    return z, d


def initial(width, features, seed):
    mask = 2**64-1

    def matrix(rows, cols, scale):
        nonlocal seed
        data = []
        for _ in range(rows*cols):
            seed = (seed + 0x9e3779b97f4a7c15) & mask
            z = seed
            z = ((z ^ (z >> 30)) * 0xbf58476d1ce4e5b9) & mask
            z = ((z ^ (z >> 27)) * 0x94d049bb133111eb) & mask
            data.append((z ^ (z >> 31)) >> 40)
        return (torch.tensor(data).float().reshape(rows, cols)/2**23 - 1) * scale

    return dict(encoder=matrix(width, features, np.sqrt(np.float32(3/width))),
                bias=torch.zeros(features), dictionary=matrix(features, width, .25))


def verify_training(folder, data):
    meta = read(folder)
    state = initial(meta["width"], meta["features"], meta["seed"])
    params = [p.requires_grad_() for p in state.values()]
    opt = torch.optim.AdamW(params, lr=meta["lr"], weight_decay=0)
    history = lines(folder, "training.jsonl")
    assert len(history) == meta["steps"]
    batch = meta["batch"]
    for i, step in enumerate(history):
        assert step["step"] == i+1
        x = data[(i*batch + torch.arange(batch)) % len(data)]
        z, d = coefficients(x, state)
        objective = (z@d-x).square().mean() + meta["penalty"] * z.sum()/batch
        close(step["loss"], float(objective.detach()), 1e-4)
        opt.zero_grad()
        objective.backward()
        torch.nn.utils.clip_grad_norm_(params, 1)
        opt.step()
    actual = load_file(folder/"sae.safetensors")
    assert actual.keys() == state.keys()
    errors = []
    for name, tensor in actual.items():
        close(tensor, state[name].detach(), 1e-4)
        errors.append(float((tensor-state[name].detach()).abs().max()))
    print(folder.name, len(history), "steps, max parameter error", max(errors), flush=True)
    return actual


@torch.no_grad()
def forward(model, blocks, ids, site, edit=None):
    """Edit a block projection or just one consumer of a shared V projection."""
    _, layer, kind, *index = site.split(".")
    layer = int(layer)
    eager = modeling_llama.eager_attention_forward
    saved = []

    def change(x):
        saved.append(x.clone())
        if edit is None:
            return x
        row, direction = edit
        y = x.clone()
        y[:, row] += direction
        return y

    def attention(module, query, key, value, *args, **kwargs):
        out, probs = eager(module, query, key, value, *args, **kwargs)
        if module.layer_idx == layer:
            head = int(index[0])
            kv = head // (query.shape[1] // value.shape[1])
            v = change(value[:, kv])
            if edit is not None:
                out = out.clone()
                out[:, :, head] = probs[:, head].bmm(v)
        return out, probs

    def logits():
        return model(torch.tensor([ids]), use_cache=False).logits[0, -1]

    if kind == "value":
        with patch.object(modeling_llama, "eager_attention_forward", attention):
            result = logits()
    else:
        with hook(blocks[layer], kind, change):
            result = logits()
    assert len(saved) == 1
    return saved[0][0], result


def verify_dataset(folder, texts, tok, model, blocks, site, tol):
    meta = read(folder)
    assert meta["shards"] == len(texts) and meta["site"] == site
    rows, locations = [], []
    for i, text in enumerate(texts):
        shard = folder/f"shard-{i}"
        ids = tok.encode(text)
        info = read(shard)
        assert info["tokens"] == ids and info["shard"] == i
        assert all(info[k] == meta[k] for k in ("site", "width", "base", "adapter_id"))
        x = load_file(shard/"activations.safetensors")[site]
        assert x.shape == (1, len(ids), meta["width"])
        expected, _ = forward(model, blocks, ids, site)
        close(x[0], expected, tol)
        rows.append(x[0])
        locations.extend((i, pos, token) for pos, token in enumerate(ids))
    assert meta["rows"] == len(locations)
    return torch.cat(rows), locations


def verify_profile(folder, state, data, locations):
    meta = read(folder)
    summary = read(folder, "summary.json")
    z, d = coefficients(data, state)
    sq = (z@d - data).double().square()
    centered = data.double()-data.double().mean(0)
    assert summary["rows"] == len(data)
    close(summary["mse"], float(sq.mean()))
    close(summary["fraction_variance_explained"], float(1-sq.sum()/centered.square().sum()))
    assert summary["dead"] == int((z.max(0).values == 0).sum())
    close(summary["active_per_row"], int((z > 0).sum())/len(data))
    records = lines(folder, "features.jsonl")
    assert len(records) == z.shape[1]
    for j, item in enumerate(records):
        fires = int((z[:, j] > 0).sum())
        assert item["feature"] == j and item["fires"] == fires
        close(item["frequency"], fires/len(data))
        close(item["mean"], float(z[:, j].mean()))
        examples = item["examples"]
        assert len(examples) == min(meta["top_k"], fires)
        top = torch.topk(z[:, j], len(examples)).values
        close([e["activation"] for e in examples], top)
        for e in examples:
            idx = locations.index((e["shard"], e["position"], e["token"]))
            close(e["activation"], float(z[idx, j]))
    print(folder.name, "matched statistics for", len(records), "features on", len(data), "rows", flush=True)


def verify_edit(folder, model, blocks, pair, state, site, feature, scale, add, tol):
    ids = pair["clean"]
    meta = read(folder)
    assert meta["feature"] == feature and meta["position"] == 3 and meta["tokens"] == ids
    close([meta["scale"], meta["add"]], [scale, add])
    x, baseline = forward(model, blocks, ids, site)
    z, d = coefficients(x, state)
    close(load_file(folder/"codes.safetensors")["codes"], z, tol)
    shift = (scale-1)*z[3, feature]+add
    changed = z.clone()
    changed[3, feature] += shift
    restored = (x-z@d) + changed@d
    actual = load_file(folder/"activations.safetensors")[site][0]
    close(actual, restored, tol)
    _, edited = forward(model, blocks, ids, site, (3, shift*d[feature]))
    doc = read(folder, "summary.json")
    assert doc["identity_verified"]
    close(doc["activation"], float(z[3, feature]), tol)
    close(doc["coefficient_delta"], float(shift), tol)
    p, q = pair["positive"], pair["negative"]
    for name, logits in [("baseline", baseline), ("edited", edited)]:
        r = doc[name]
        close(r["margin"], float(logits[p])-float(logits[q]), 2*tol)
        close(logits[r["top"]], logits.max(), tol)
        ordered = logits.sort(descending=True).values
        for key, target in [("positive", p), ("negative", q)]:
            close(r[key+"_logit"], logits[target], tol)
            close(ordered[r[key+"_rank"]-1], logits[target], tol)
    delta = float(edited[p])-float(edited[q])-float(baseline[p])+float(baseline[q])
    close(doc["delta"], delta, 4*tol)
    if scale == 1 and add == 0:
        assert doc["delta"] == 0 and doc["baseline"] == doc["edited"]
    print(folder.name, "max target margin change error", abs(doc["delta"]-delta), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=ROOT/"build/smollm2")
    parser.add_argument("--binary", type=Path, default=ROOT/"examples/corpus/build/release/corpus")
    parser.add_argument("--metal", action="store_true")
    parser.add_argument("--lora", action="store_true")
    parser.add_argument("--real", action="store_true")
    args = parser.parse_args()
    root = ROOT/"private/validation"/datetime.now(timezone.utc).strftime("sae-%Y%m%dT%H%M%S.%fZ")
    root.mkdir(parents=True)
    print(root, flush=True)
    torch.set_num_threads(4)

    def run(*argv, bad=False):
        cmd = list(map(str, [args.binary, *argv]))
        p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=300)
        with (root/"commands.jsonl").open("a") as f:
            print(json.dumps(dict(cmd=cmd, code=p.returncode, out=p.stdout, err=p.stderr)), file=f)
        if p.returncode != int(bad):
            raise ValueError(cmd, p.stdout, p.stderr)

    texts = ["The capital of Italy is", "The capital of France is", "The country of Canada has its capital in"]
    prompts = root/"prompts.txt"
    prompts.write_text("\n".join(texts)+"\n")
    for real in ([False, True] if args.real else [False]):
        src = args.model if real else root/"tiny"
        if not real:
            miniature(src, args.model, False)
        tok, model = load(src)
        pair = encoded(tok, PAIR)
        blocks = model.model.layers
        site = "layers.23.value.4" if real else "layers.0.residual"
        for lora in ([False, True] if args.lora else [False]):
            label = ("real" if real else "tiny")+("-lora" if lora else "")
            adapter = root/(label+"-adapter")
            if lora:
                model = add_adapter(model, adapter)
            for dev in (["cpu", "metal"] if args.metal else ["cpu"]):
                name = label+"-"+dev
                device = ["--device", dev]
                opts = ["--model", src, *device]
                if dev == "cpu":
                    opts += ["--workers", 4]
                if lora:
                    opts += ["--adapter", adapter]
                dataset, fitted, archive = (root/(name+s) for s in ("-data", "-fit", "-archive"))
                tol = 1e-3 if real else 1e-5
                run("sae", "collect", *opts, "--site", site, "--input", prompts, "--output", dataset)
                data, locations = verify_dataset(dataset, texts, tok, model, blocks, site, tol)
                run("sae", "train", *device, "--data", dataset, "--batch", 7, "--steps", 6,
                    "--features", 24, "--seed", 31, "--lr", .002, "--penalty", .0005, "--output", fitted)
                state = verify_training(fitted, data)
                verify_profile(fitted, state, data, locations)
                run("activations", *opts, "--prompt", PAIR["clean"], "--layers", "23:24" if real else "0:1",
                    "--sites", "value" if real else "residual,attention", "--output", archive)
                analysis = root/(name+"-heldout")
                run("sae", "analyze", *device, "--data", archive, "--sae", fitted, "--batch", 3,
                    "--top-k", 2, "--output", analysis)
                x = load_file(archive/"activations.safetensors")[site][0]
                verify_profile(analysis, state, x, [(0, i, t) for i, t in enumerate(pair["clean"])])
                z, _ = coefficients(x, state)
                feature = int(z[3].argmax())
                assert z[3, feature] > 0
                edit = ["sae", "edit", *opts, "--sae", fitted, "--prompt", PAIR["clean"],
                        "--positive", PAIR["positive"], "--negative", PAIR["negative"], "--position", 3]
                for suffix, option, value in [("ablate", "--scale", 0), ("add", "--add", -.25),
                                               ("identity", "--scale", 1)]:
                    target = root/(name+"-"+suffix)
                    run(*edit, "--feature", feature, option, value, "--repeat", 2, "--output", target)
                    verify_edit(target, model, blocks, pair, state, site, feature,
                                value if option=="--scale" else 1, value if option=="--add" else 0, tol)
                if not real and dev == "cpu":
                    failed = root/"invalid"
                    for bad in [["--feature", 24, "--scale", 0], ["--feature", 1, "--add", "nan"],
                                ["--feature", 0, "--scale", 0, "--add", 1]]:
                        run(*edit, *bad, "--output", failed, bad=True)
                    if lora:
                        run("sae", "edit", "--model", src, "--sae", fitted, "--prompt", PAIR["clean"],
                            "--positive", PAIR["positive"], "--negative", PAIR["negative"],
                            "--feature", 0, "--scale", 0, "--output", failed, bad=True)
                    else:
                        run("sae", "train", "--data", archive, "--output", failed, bad=True)
                        run("sae", "train", "--data", archive, "--site", site, "--features", 16,
                            "--steps", 1, "--output", root/"from-archive")
                        run("sae", "collect", *opts, "--site", "layers.1.pattern.0",
                            "--input", prompts, "--output", failed, bad=True)
                        run("sae", "train", "--data", dataset, "--max-capture-mib", 1,
                            "--features", 100000, "--output", failed, bad=True)
                        damaged = root/"damaged"
                        shutil.copytree(fitted, damaged)
                        weights = damaged/"sae.safetensors"
                        content = bytearray(weights.read_bytes())
                        content[-1] ^= 1
                        weights.write_bytes(content)
                        run("sae", "analyze", "--sae", damaged, "--data", dataset,
                            "--output", root/"corrupt-analysis", bad=True)
                    assert not failed.exists()
    print("SAE checks passed.", flush=True)


if __name__ == "__main__":
    main()
