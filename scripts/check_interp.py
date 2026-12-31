"""Offline PyTorch hook reference for Limba interpretability."""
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
from safetensors.numpy import load_file

from interop_reference import load, miniature

ROOT = Path(__file__).resolve().parents[1]
CLEAN = "The capital of Japan is"
CORRUPT = "The capital of Italy is"
PAIR = dict(clean=CLEAN, corrupt=CORRUPT, positive=" Tokyo", negative=" Rome")
KINDS = ("residual", "attention", "mlp")


def hook(block, kind, transform):
    if kind == "residual":
        return block.register_forward_pre_hook(lambda m, args: (transform(args[0]), *args[1:]))
    if kind == "attention":
        return block.self_attn.register_forward_hook(
            lambda m, args, result: (transform(result[0]), *result[1:]))
    return block.mlp.register_forward_hook(lambda m, args, result: transform(result))


@torch.no_grad()
def capture(model, blocks, ids):
    values, handles = {}, []

    def save(key, tensor):
        values[key] = tensor.clone()
        return tensor

    try:
        for i, block in enumerate(blocks):
            for kind in KINDS:
                key = f"layers.{i}.{kind}"
                handles.append(hook(block, kind, lambda x, k=key: save(k, x)))
        logits = model(torch.tensor([ids]), use_cache=False).logits[0, -1]
    finally:
        for handle in handles:
            handle.remove()
    return values, logits


def encoded(tok, pair):
    out = {k: tok.encode(v) for k, v in pair.items()}
    for key in ("positive", "negative"):
        assert len(out[key]) == 1
        out[key] = out[key][0]
        for prompt in ("clean", "corrupt"):
            assert tok.encode(pair[prompt] + pair[key]) == [*out[prompt], out[key]]
    return out


@torch.no_grad()
def reference(model, blocks, pair, sites=None):
    values, clean = capture(model, blocks, pair["clean"])
    inputs = torch.tensor([pair["corrupt"]])

    def score(logits):
        return float(logits[pair["positive"]]) - float(logits[pair["negative"]])

    def forward():
        return score(model(inputs, use_cache=False).logits[0, -1])

    baseline = forward()
    results = {}
    for key in sites or values:
        _, layer, kind = key.split(".")
        for pos in range(inputs.shape[1]):
            def replace(x):
                y = x.clone()
                y[:, pos] = values[key][:, pos]
                return y

            handle = hook(blocks[int(layer)], kind, replace)
            try:
                patched = forward()
            finally:
                handle.remove()
            results[key, pos] = [score(clean), baseline, patched, patched - baseline]
    return values, results


def verify_archive(folder, ids, device, values, tol):
    manifest = json.loads((folder/"manifest.json").read_text())
    actual = load_file(folder/"activations.safetensors")
    assert manifest["sites"] == list(values) and actual.keys() == values.keys()
    assert manifest["tokens"] == ids and manifest["positions"] == list(range(len(ids)))
    assert manifest["capture_bytes"] == sum(x.nbytes for x in actual.values())
    assert manifest["backend"] == device
    for key, x in actual.items():
        assert manifest["shapes"][key] == list(x.shape) and x.dtype == np.float32
        np.testing.assert_allclose(x, values[key].numpy(), rtol=tol, atol=tol, err_msg=key)
    return manifest


def verify_reports(folder, pairs, references, tol):
    manifest = json.loads((folder/"manifest.json").read_text())
    assert manifest["pairs"] == [dict(index=i, line=i+1, **p) for i, p in enumerate(pairs)]
    assert manifest["metric"] == "positive_minus_negative"
    sites = manifest["sites"]
    summary = json.loads((folder/"summary.json").read_text())
    assert summary["pairs"] == len(pairs)
    expected = {(i, *key): ref for i, table in enumerate(references) for key, ref in table.items()}
    grouped = defaultdict(list)
    errors = []
    for line in (folder/"results.jsonl").read_text().splitlines():
        r = json.loads(line)
        i, key, pos = r["index"], r["site"], r["position"]
        assert r["length"] == len(pairs[i]["clean"])
        ref = expected.pop((i, key, pos))
        actual = [r[k] for k in ("clean", "corrupt", "patched", "delta")]
        np.testing.assert_allclose(actual[:3], ref[:3], rtol=tol, atol=tol, err_msg=str((i, key, pos)))
        np.testing.assert_allclose(actual[3], ref[3], rtol=2*tol, atol=2*tol)
        errors.append(abs(actual[3]-ref[3]))
        c, b, p, d = actual
        assert d == p-b
        if abs(c-b) <= 1e-6 * max(1, abs(c), abs(b)):
            assert r["recovery"] is None
        else:
            assert r["recovery"] == d/(c-b)
        grouped[r["length"], key, pos].append(r)
    assert not expected
    lengths = {len(p["clean"]) for p in pairs}
    assert len(summary["groups"]) == len(lengths)
    maps = set()
    for g in summary["groups"]:
        n = g["length"]
        assert g["count"] == sum(len(p["clean"]) == n for p in pairs)
        assert g["total_ms"] >= g["sweep_ms"] >= 0
        assert g["capture_bytes"] > 0 and g["plan_bytes"] > 0
        rows = grouped[n, sites[0], 0]
        for k in ("clean", "corrupt"):
            assert g["mean_"+k] == np.mean([r[k] for r in rows])
        for effect in g["effects"]:
            rows = grouped.pop((n, effect["site"], effect["position"]))
            assert len(rows) == g["count"]
            assert effect["mean_delta"] == np.mean([r["delta"] for r in rows])
            valid = [r["recovery"] for r in rows if r["recovery"] is not None]
            assert effect["recovery_count"] == len(valid)
            assert effect["mean_recovery"] == (np.mean(valid) if valid else None)
        suffix = f"-length-{n}" if len(lengths) > 1 else ""
        for kind in {key.split(".")[2] for key in sites}:
            file = folder/f"heatmap-{kind}{suffix}.svg"
            maps.add(file)
            svg = ElementTree.parse(file)
            titles = svg.findall(".//{*}g/{*}title")
            cells = [c for c in g["effects"] if c["site"].split(".")[2] == kind]
            assert len(titles) == len(cells)
            for title, cell in zip(titles, cells):
                assert float(title.text.split()[-1]) == cell["mean_delta"]
            if len(pairs) == 1:
                assert "CLEAN" in file.read_text() and "CORRUPT" in file.read_text()
    assert not grouped and set(folder.glob("*.svg")) == maps
    print(folder.name, len(errors), "patches matched, max absolute delta error", max(errors), flush=True)
    return manifest


def flags(pair):
    return [s for k, v in pair.items() for s in ("--"+k, v)]


def check_inputs(run, root, src):
    for options in [["--layers", "0:3"], ["--layers", "1:1"], ["--sites", "query"],
                    ["--heads", "0:1"], ["--sites", "head", "--heads", "4"],
                    ["--sites", "pattern", "--heads", "0:5"], ["--sites", "head", "--heads", "1:1"],
                    ["--sites", "pattern", "--heads", "-1"], ["--sites", "head,head"],
                    ["--sites", "mlp,mlp"], ["--max-capture-mib", "0"], ["--layers", "0:"]]:
        run("activations", "--model", src, "--prompt", CLEAN, *options,
            "--output", root/"invalid", bad=True)
    for changes in [dict(corrupt="Hello"), dict(positive=" Tokyo city"), dict(negative=" Tokyo"),
                    dict(clean="T", corrupt="T", positive="he")]:
        run("patch", "--model", src, *flags(PAIR | changes), "--output", root/"invalid", bad=True)
    bad = root/"invalid.jsonl"
    for content in ["", json.dumps(PAIR)+'\n{"clean":true}\n', "{"]:
        bad.write_text(content)
        run("patch", "--model", src, "--pairs", bad, "--output", root/"invalid", bad=True)
    run("patch", "--model", src, "--pairs", bad, *flags(PAIR), "--output", root/"invalid", bad=True)
    run("activations", "--model", src, "--sites", "pattern", "--prompt", " a"*201,
        "--max-capture-mib", 1, "--output", root/"invalid", bad=True)
    for options in [[], ["--positive", " Tokyo city"], ["--positive", " Rome", "--negative", " Rome"],
                    ["--positive", " Tokyo", "--sites", "head"]]:
        run("lens", "--model", src, "--prompt", CLEAN, *options, "--output", root/"invalid", bad=True)
    assert not (root/"invalid").exists()


def check_groups(run, root, model, blocks, tok, common, label, tol):
    inputs = [PAIR, PAIR | dict(clean="<", corrupt="&"), PAIR | dict(corrupt=CLEAN)]
    file = root/"pairs.jsonl"
    file.write_text("".join(json.dumps(p)+"\n" for p in inputs))
    sites = ["layers.1.residual", "layers.1.mlp"]
    pairs = [encoded(tok, pair) for pair in inputs]
    tables = [reference(model, blocks, pair, sites)[1] for pair in pairs]
    dest = root/(label+"-mixed")
    run("patch", *common, "--pairs", file, "--layers", "1:2", "--sites", "residual,mlp",
        "--output", dest, "--repeat", 2)
    assert verify_reports(dest, pairs, tables, tol)["sites"] == sites
    dest = root/(label+"-xml")
    run("patch", *common, *flags(inputs[1]), "--layers", "1:2", "--sites", "residual,mlp",
        "--output", dest)
    verify_reports(dest, pairs[1:2], tables[1:2], tol)
    svg = (dest/"heatmap-mlp.svg").read_text()
    assert "&amp;" in svg and "&lt;" in svg


def add_adapter(model, folder):
    from peft import LoraConfig, get_peft_model
    torch.manual_seed(1234)
    config = LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM")
    adapted = get_peft_model(model, config)
    for name, value in adapted.named_parameters():
        if "lora_B" in name:
            torch.nn.init.normal_(value, std=0.02)
    adapted.save_pretrained(folder, save_embedding_layers=False)
    return adapted.eval()


@torch.no_grad()
def head_reference(model, blocks, pair, layer):
    from transformers.models.llama import modeling_llama

    eager = modeling_llama.eager_attention_forward
    clean = {}
    target = blocks[layer].self_attn
    intervention = None

    def edit(module, query, key, value, *args, **kwargs):
        out, probs = eager(module, query, key, value, *args, **kwargs)
        if module is not target:
            return out, probs
        if intervention is None:
            for h in range(out.shape[2]):
                clean[f"layers.{layer}.pattern.{h}"] = probs[:, h].clone()
                clean[f"layers.{layer}.head.{h}"] = out[:, :, h].clone()
        else:
            site, pos = intervention
            h = int(site.split(".")[-1])
            out = out.clone()
            if ".head." in site:
                out[:, pos, h] = clean[site][:, pos]
            else:
                kv = h // (query.shape[1] // value.shape[1])
                out[:, pos, h] = clean[site][:, pos:pos+1].bmm(value[:, kv]).squeeze(1)
        return out, probs

    def score(ids):
        y = model(torch.tensor([ids]), use_cache=False).logits[0, -1]
        return float(y[pair["positive"]]) - float(y[pair["negative"]])

    corrupt = score(pair["corrupt"])
    results = {}
    with patch.object(modeling_llama, "eager_attention_forward", edit):
        baseline = score(pair["clean"])
        for site in clean:
            for pos in range(len(pair["clean"])):
                intervention = site, pos
                patched = score(pair["corrupt"])
                results[intervention] = [baseline, corrupt, patched, patched-corrupt]
    return clean, results


@torch.no_grad()
def lens_reference(model, blocks, norm, output, ids):
    # Capture raw post-block states. The last hidden state returned by
    # Transformers already includes the final norm, so avoid applying it twice.
    layers = []

    def readout(module, args, hidden):
        layers.append(output(norm(hidden[:, -1:]))[0, 0].numpy())

    handles = [block.register_forward_hook(readout) for block in blocks]
    try:
        last = model(torch.tensor([ids]), use_cache=False).logits[0, -1].numpy()
    finally:
        for handle in handles:
            handle.remove()
    np.testing.assert_allclose(layers[-1], last, atol=1e-4, rtol=1e-4)
    return layers


def verify_lens(dest, pair, reference, tol, first=0, contrast=True):
    doc = json.loads((dest/"manifest.json").read_text())
    assert doc["readout"] == "post_block_rmsnorm" and doc["tokens"] == pair["clean"]
    assert doc["first_layer"] == first and doc["end_layer"] == len(reference)
    assert doc["position"] == len(pair["clean"])-1
    assert doc["positive"] == pair["positive"]
    assert doc["negative"] == (pair["negative"] if contrast else None)
    assert doc["readout_bytes"] == (len(reference)-first)*len(reference[0])*4
    rows = [json.loads(s) for s in (dest/"lens.jsonl").read_text().splitlines()]
    assert [r["layer"] for r in rows] == list(range(first, len(reference)))
    svg = ElementTree.parse(dest/"lens.svg")
    assert len(svg.findall(".//{*}circle")) == len(rows)*(2 if contrast else 1)
    exact = 0
    for row in rows:
        logits = reference[row["layer"]]
        assert row["position"] == doc["position"]
        assert row["top_id"] == int(logits.argmax())
        np.testing.assert_allclose(row["top_logit"], logits.max(), atol=tol, rtol=tol)
        for name in (["positive", "negative"] if contrast else ["positive"]):
            target = pair[name]
            np.testing.assert_allclose(row[name+"_logit"], logits[target], atol=tol, rtol=tol)
            rank = row[name+"_rank"]
            assert 1 <= rank <= len(logits)
            ordered = np.argsort(-logits, kind="stable")
            exact += int(ordered[rank-1] == target)
            np.testing.assert_allclose(logits[ordered[rank-1]], logits[target], atol=tol, rtol=0)
        if contrast:
            assert row["margin"] == row["positive_logit"] - row["negative_logit"]
        else:
            assert "margin" not in row and "negative_rank" not in row
    print(dest.name, len(rows), "lens rows matched,", exact, "exact target ranks", flush=True)
    return doc


def check_heads(run, root, common, device, label, pair, layer, heads, scores, projections,
                base_bytes, tol):
    flags_head = ["--layers", f"{layer}:{layer+1}", "--sites", "head,pattern"]
    folder = root/(label+"-heads")
    run("activations", *common, *flags_head, "--prompt", CLEAN, "--output", folder, "--verify")
    meta = verify_archive(folder, pair["clean"], device, heads, tol)
    dest = root/(label+"-head-patch")
    run("patch", *common, *flags_head, *flags(PAIR), "--output", dest)
    patch_meta = verify_reports(dest, [pair], [scores], tol)
    assert patch_meta["sites"] == list(heads)
    g = json.loads((dest/"summary.json").read_text())["groups"][0]
    for kind in ("head", "pattern"):
        size = sum(x.numel()*4 for key, x in heads.items() if f".{kind}." in key)
        assert meta[kind+"_bytes"] == g[kind+"_bytes"] == size
    folder = root/(label+"-lens")
    run("lens", *common, "--prompt", CLEAN, "--positive", PAIR["positive"],
        "--negative", PAIR["negative"], "--output", folder)
    lens = verify_lens(folder, pair, projections, tol)
    assert lens["shared_weight_bytes"] == base_bytes
    for key in ("base", "adapter", "backend"):
        assert meta[key] == patch_meta[key] == lens[key]
    if label == "tiny-cpu":
        folder = root/"one-target"
        run("lens", *common, "--prompt", CLEAN, "--positive", PAIR["positive"],
            "--layers", "1:2", "--repeat", 2, "--output", folder)
        verify_lens(folder, pair, projections, tol, first=1, contrast=False)
        for spec in ["2", "1:3"]:
            prefix = root/("subset-"+spec.replace(":", "-"))
            selected = [2] if spec == "2" else [1, 2]
            subset = {k: v for k, v in heads.items() if int(k.split(".")[-1]) in selected}
            run("activations", *common, *flags_head, "--heads", spec, "--prompt", CLEAN,
                "--output", prefix, "--verify")
            verify_archive(prefix, pair["clean"], device, subset, tol)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=ROOT/"build/smollm2")
    parser.add_argument("--binary", type=Path, default=ROOT/"examples/corpus/build/release/corpus")
    parser.add_argument("--metal", action="store_true")
    parser.add_argument("--real", action="store_true")
    parser.add_argument("--lora", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    root = ROOT/"private/validation"/datetime.now(timezone.utc).strftime("interpret-%Y%m%dT%H%M%S.%fZ")
    root.mkdir()
    print(root, flush=True)

    def run(*argv, bad=False):
        cmd = list(map(str, [args.binary, *argv]))
        p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=600)
        with (root/"commands.jsonl").open("a") as file:
            print(json.dumps(dict(cmd=cmd, code=p.returncode, out=p.stdout, err=p.stderr)), file=file)
        if p.returncode != int(bad):
            raise ValueError(cmd, p.stdout, p.stderr)
        return p.stdout

    for name in ["tiny"] + (["real"] if args.real else []):
        src = args.model if name == "real" else root/name
        if name == "tiny":
            miniature(src, args.model, False)
        tok, model = load(src)
        blocks = model.model.layers
        norm, output = model.model.norm, model.get_output_embeddings()
        layer = 23 if name == "real" else 1
        base_bytes = 4 * sum(p.numel() for p in model.parameters())
        pair = encoded(tok, PAIR)
        tol = 1e-3 if name == "real" else 1e-4
        if name == "tiny":
            check_inputs(run, root, src)
        else:
            run("activations", "--model", src, "--prompt", " a"*6, "--max-capture-mib", 1,
                "--output", root/"invalid", bad=True)
        identities = set()
        for adapter in [None] + ([root/(name+"-adapter")] if args.lora else []):
            if adapter:
                model = add_adapter(model, adapter)
            heads, scores = head_reference(model, blocks, pair, layer)
            projections = lens_reference(model, blocks, norm, output, pair["clean"])
            values, expected = reference(model, blocks, pair)
            for device in (["cpu", "metal"] if args.metal else ["cpu"]):
                common = ["--model", src, "--device", device]
                if device == "cpu":
                    common += ["--workers", 4]
                if adapter:
                    common += ["--adapter", adapter]
                label = f"{name}-{device}" + ("-lora" if adapter else "")
                check_heads(run, root, common, device, label, pair, layer, heads, scores,
                            projections, base_bytes, tol)
                folder = root/(label+"-capture")
                run("activations", *common, "--prompt", CLEAN, "--verify", "--output", folder)
                manifest = verify_archive(folder, pair["clean"], device, values, tol)
                assert manifest["shared_weight_bytes"] == base_bytes
                identities.add(manifest["base"])
                assert bool(manifest["adapter"]) == bool(adapter)
                print(label, len(values), "activations matched", flush=True)
                dest = root/(label+"-patch")
                run("patch", *common, *flags(PAIR), "--output", dest)
                patch = verify_reports(dest, [pair], [expected], tol)
                assert json.loads((dest/"summary.json").read_text())["shared_weight_bytes"] == base_bytes
                for k in ("sites", "base", "backend", "adapter"):
                    assert manifest[k] == patch[k]
                if name == "tiny":
                    check_groups(run, root, model, blocks, tok, common, label, tol)
        assert len(identities) == 1
    print("Interpretability checks passed.", flush=True)


if __name__ == "__main__":
    main()
