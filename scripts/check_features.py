"""Offline PyTorch checks for SAE selection and held-out coefficient transfers."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess

import numpy as np
from safetensors.torch import load_file
import torch

from check_interp import ROOT, PAIR, add_adapter, encoded
from check_sae import coefficients, forward, lines, read
from interop_reference import load, miniature


def verify(folder, dictionary, sets, tok, model, blocks, site, k, tol):
    meta = read(folder)
    state = load_file(dictionary/"sae.safetensors")
    features = len(state["bias"])
    k = min(k, features)
    assert meta["site"] == site and meta["weights"] == read(dictionary)["weights"]
    assert meta["top_k"] == k
    selected = lines(folder, "selection.jsonl")
    summary = read(folder, "summary.json")
    results = lines(folder, "results.jsonl")
    rows = {(r["index"], r["feature"]): r for r in results}
    assert len(selected) == features
    assert len(summary["ranking"]) == k and summary["identity_verified"]
    assert len(meta["pairs"]) == sum(map(len, sets.values()))
    assert len(results) == len(rows) == k*(len(sets["eval"])+len(sets["controls"]))
    assert summary["selection_pairs"] == len(sets["select"])
    assert summary["eval_pairs"] == len(sets["eval"])
    assert summary["control_pairs"] == len(sets["controls"])
    errors, gaps, data = [], [], []
    order = [r["feature"] for r in selected]
    assert sorted(order) == list(range(features))

    def check(actual, expected, epsilon=tol):
        np.testing.assert_allclose(actual, expected, rtol=epsilon, atol=epsilon)

    idx = -1
    for split, cases in sets.items():
        for line, text in enumerate(cases, 1):
            idx += 1
            info = meta["pairs"][idx]
            pair = encoded(tok, {key: text[key] for key in PAIR})
            assert all(info[key] == pair[key] for key in pair)
            assert info["clean_text"] == text["clean"] and info["corrupt_text"] == text["corrupt"]
            assert (info["index"], info["split"], info["line"]) == (idx, split, line)
            diffs = [i for i, (a, b) in enumerate(zip(pair["clean"], pair["corrupt"])) if a != b]
            pos = text.get("position", diffs[0])
            assert info["position"] == pos
            x, clean = forward(model, blocks, pair["clean"], site)
            y, corrupt = forward(model, blocks, pair["corrupt"], site)
            a, directions = coefficients(x, state)
            b, _ = coefficients(y, state)
            if split == "select":
                data.append(torch.stack([a[pos], b[pos]]).double().numpy())
                continue

            def margin(logits):
                return float(logits[pair["positive"]])-float(logits[pair["negative"]])

            left, right = margin(clean), margin(corrupt)
            _, full = forward(model, blocks, pair["corrupt"], site, (pos, x[pos]-y[pos]))
            for j in order[:k]:
                r = rows[idx, j]
                assert r["position"] == pos and r["split"] == split
                check([r["clean_activation"], r["corrupt_activation"]], [a[pos, j], b[pos, j]])
                check([r["clean"], r["corrupt"], r["full_delta"]], [left, right, margin(full)-right])
                edited = b[pos].double().clone()
                edited[j] = a[pos, j]
                change = edited @ directions.double() - b[pos].double() @ directions.double()
                _, logits = forward(model, blocks, pair["corrupt"], site, (pos, change.float()))
                delta = margin(logits)-right
                errors.append(abs(delta-r["delta"]))
                check([r["patched"], r["delta"]], [margin(logits), delta])
                if a[pos, j] == b[pos, j] == 0:
                    assert r["delta"] == 0
                gap = r["clean"] - r["corrupt"]
                if abs(gap) <= 1e-6*max(1, abs(r["clean"]), abs(r["corrupt"])):
                    assert r["recovery"] is None
                else:
                    check(r["recovery"], r["delta"]/gap, 1e-10)

    data = np.stack(data)
    contrasts = np.abs(data[:, 0]-data[:, 1]).mean(0)
    assert selected == sorted(selected, key=lambda r: (-r["mean_abs_gap"], r["feature"]))
    for i, r in enumerate(selected):
        j = r["feature"]
        assert r["rank"] == i+1
        gaps.append(abs(contrasts[j]-r["mean_abs_gap"]))
        check(r["mean_abs_gap"], contrasts[j])
        check(r["mean_abs_gap"], sorted(contrasts, reverse=True)[i])
        for side, name in enumerate(["clean", "corrupt"]):
            z = data[:, side, j]
            peak = r[name]["peak"]
            assert r[name]["fires"] == int((z > 0).sum())
            check(r[name]["mean"], z.mean())
            if z.max() == 0:
                assert peak is None
            else:
                check(peak["activation"], z.max())
                check(z[peak["index"]], z.max())

    def aggregate(j, split):
        subset = [r for r in results if r["split"] == split and r["feature"] == j]
        if not subset:
            return None
        effects = np.array([r["delta"] for r in subset])
        ratios = [r["recovery"] for r in subset if r["recovery"] is not None]
        differences = [abs(r["clean_activation"]-r["corrupt_activation"]) for r in subset]
        return dict(pairs=len(subset), mean_abs_gap=np.mean(differences), mean_delta=effects.mean(),
                    mean_abs_delta=np.abs(effects).mean(), positive=sum(effects > 0),
                    negative=sum(effects < 0), valid_recoveries=len(ratios),
                    mean_recovery=np.mean(ratios) if ratios else None)

    expected = {j: aggregate(j, "eval") for j in order[:k]}
    ranked = sorted(expected, key=lambda j: (-expected[j]["mean_abs_delta"], j))
    for i, item in enumerate(summary["ranking"]):
        j = ranked[i]
        assert (item["feature"], item["rank"], item["selection_rank"]) == (j, i+1, order.index(j)+1)
        for split in ["eval", "controls"]:
            stats = aggregate(j, split)
            if stats is None:
                assert item[split] is None and item["specificity"] is None
                continue
            for key, value in stats.items():
                if value is None:
                    assert item[split][key] is None
                else:
                    check(item[split][key], value, 1e-6)
            if split == "controls":
                check(item["specificity"], expected[j]["mean_abs_delta"]-stats["mean_abs_delta"], 1e-9)
    print(folder.name, features, "contrasts, max error", max(gaps),
          len(errors), "transfers, max delta error", max(errors), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=ROOT/"build/smollm2")
    parser.add_argument("--binary", type=Path, default=ROOT/"examples/corpus/build/release/corpus")
    parser.add_argument("--metal", action="store_true")
    parser.add_argument("--lora", action="store_true")
    parser.add_argument("--real", action="store_true")
    args = parser.parse_args()
    root = ROOT/"private/validation"/datetime.now(timezone.utc).strftime("features-%Y%m%dT%H%M%S.%fZ")
    root.mkdir(parents=True)
    print(root, flush=True)
    torch.set_num_threads(4)

    def run(*argv, bad=False):
        cmd = list(map(str, [args.binary, "sae", *argv]))
        p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=300)
        with (root/"commands.jsonl").open("a") as f:
            print(json.dumps(dict(cmd=cmd, code=p.returncode, out=p.stdout, err=p.stderr)), file=f)
        if p.returncode != int(bad):
            raise ValueError(cmd, p.stdout, p.stderr)

    def write(name, cases):
        path = root/(name+".jsonl")
        path.write_text("".join(json.dumps(c)+"\n" for c in cases))
        return path

    fixtures = ROOT/"examples/corpus/fixtures"
    sets = {"select": lines(fixtures, "sae-select.jsonl")[:3],
            "eval": lines(fixtures, "sae-test.jsonl")[:2],
            "controls": lines(fixtures, "sae-controls.jsonl")[:1]}
    sets["eval"][0]["position"] = 4
    split = {name: write(name, cases) for name, cases in sets.items()}
    for real in ([False, True] if args.real else [False]):
        src = args.model if real else root/"tiny"
        if not real:
            miniature(src, args.model, False)
        tok, model = load(src)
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
                dataset, fitted = root/(name+"-data"), root/(name+"-fit")
                run("collect", *opts, "--site", site, "--input", fixtures/"sae-train.txt", "--output", dataset)
                run("train", *device, "--data", dataset, "--features", 16, "--steps", 12, "--output", fitted)
                study = ["discover", *opts, "--sae", fitted, "--select", split["select"]]
                dest = root/(name+"-study")
                run(*study, "--eval", split["eval"], "--controls", split["controls"], "--top-k", 4,
                    "--repeat", 2, "--output", dest)
                tol = 1e-3 if real else 1e-5
                verify(dest, fitted, sets, tok, model, blocks, site, 4, tol)
                if real or dev != "cpu":
                    continue
                failed = root/"invalid"
                if lora:
                    run("discover", "--model", src, "--sae", fitted, "--select", split["select"],
                        "--eval", split["eval"], "--output", failed, bad=True)
                    continue
                other = dict(PAIR, clean="The language of Japan is", corrupt="The currency of France is")
                invalid = [[], [dict(PAIR, clean=PAIR["corrupt"], corrupt=PAIR["clean"])],
                           [dict(PAIR, corrupt="The capital of China is")], [other],
                           [dict(other, position=5)], [dict(other, corrupt=other["clean"])]]
                for i, cases in enumerate(invalid):
                    run(*study, "--eval", write("bad-"+str(i), cases), "--output", failed, bad=True)
                run(*study, "--eval", split["eval"], "--controls", split["eval"],
                    "--output", failed, bad=True)
                assert not failed.exists()
                extra = root/"exhaustive"
                test = [dict(other, position=3)]
                run(*study, "--eval", write("explicit", test), "--top-k", 100, "--output", extra)
                verify(extra, fitted, dict(sets, eval=test, controls=[]), tok, model, blocks, site, 100, tol)
                assert (extra/"selection.jsonl").read_bytes() == (dest/"selection.jsonl").read_bytes()
    print("Feature checks passed.", flush=True)


if __name__ == "__main__":
    main()
