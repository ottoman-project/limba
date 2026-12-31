"""Opt-in SmolLM2 release benchmarks. Build both binaries first. No downloads."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import re
from statistics import median
import subprocess
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
BINARY = ROOT/"examples/corpus/build/release/corpus"
GQA = ROOT/"benchmarks/gqa/build/release/limba_gqa"
SHAPES = (32, 128, 512, 1024)


def execute(folder, label, binary, argv):
    cmd = [str(binary), *map(str, argv)]
    out = subprocess.run(["/usr/bin/time", "-lp", *cmd], cwd=ROOT, stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, timeout=1200, text=True)
    (folder/(label+".log")).write_text(json.dumps(cmd)+"\n"+out.stdout)
    if out.returncode:
        raise RuntimeError(out.stdout[:1000])
    return out.stdout


def attention(root, device):
    out = execute(root, device+"-attention", GQA, [] if device == "cpu" else ["--metal"])
    rows = {}
    for n in SHAPES:
        matches = re.findall(rf"rows {n} grouped_us (\S+) explicit_us (\S+)", out)
        assert len(matches) == 5
        group, explicit = [median(map(float, x)) for x in zip(*matches)]
        g, e = map(int, re.search(rf"rows {n} grouped_bytes (\d+) explicit_bytes (\d+)", out).groups())
        rows[n] = dict(grouped_us=group, explicit_us=explicit, speedup=explicit/group,
                       grouped_bytes=g, explicit_bytes=e)
    return rows


def inference(root, model, device):
    data = {}
    for n in SHAPES:
        def trial(label, cached, repeat):
            cmd = ["generate", "--model", model, "--device", device, "--prompt", " a"*n,
                   "--ignore-eos", "--max-new-tokens", 3, "--repeat", repeat]
            if device == "cpu":
                cmd += ["--workers", 4]
            if not cached:
                cmd += ["--no-cache"]
            out = execute(root, f"{device}-{n}-{label}", BINARY, cmd)
            ids = list(map(int, re.findall(r"^generated (\d+)$", out, re.M)))
            assert len(ids) == 3
            prefill = list(map(float, re.findall(r"^prefill \d+ ms (\S+)", out, re.M)))
            decode = list(map(float, re.findall(r"^decode \d+ ms (\S+)", out, re.M)))
            assert len(prefill) == repeat and len(decode) == 2*repeat
            rss = int(re.search(r"(\d+)\s+peak memory footprint", out)[1])
            return dict(prefill_ms=median(prefill[1:]), decode_ms=median(decode[2:]), ids=ids, footprint=rss)
        if n == 512:
            pairs = []
            for i in range(5):
                pair = {}
                for cached in (i % 2 == 0, i % 2 == 1):
                    pair[cached] = trial(f"{i}-{cached}", cached, 2)
                assert pair[True]["ids"] == pair[False]["ids"]
                pairs.append(pair)
            keys = ("prefill_ms", "decode_ms", "footprint")
            data[n] = {k: median(p[True][k] for p in pairs) for k in keys}
            data[n].update(ids=pairs[0][True]["ids"],
                           uncached_ms=median(p[False]["decode_ms"] for p in pairs),
                           speedup=median(p[False]["decode_ms"]/p[True]["decode_ms"] for p in pairs))
        else:
            data[n] = trial("cached", True, 6)
        print(device, n, data[n], flush=True)
    return data


def train_trial(root, label, binary, cmd):
    out = execute(root, label, binary, cmd)
    rows = re.findall(r"^step (\d+) loss (\S+) .*?gradient_norm (\S+) .*? ms (\S+)", out, re.M)
    if [int(r[0]) for r in rows] != list(range(1, 7)):
        raise ValueError(f"{label} expected six training steps")
    return dict(ms=median(float(r[3]) for r in rows[1:]), losses=[float(r[1]) for r in rows],
                norms=[float(r[2]) for r in rows],
                plan_bytes=int(re.search(r"training_plan_bytes (\d+)", out)[1]),
                footprint=int(re.search(r"(\d+)\s+peak memory footprint", out)[1]))


def train_pairs(root, label, baseline, cmd):
    """Alternate complete processes, resetting weights and AdamW for every trial."""
    pairs = []
    for i in range(5):
        order = [("before", baseline), ("after", BINARY)]
        if i % 2:
            order.reverse()
        pair = {name: train_trial(root, f"{label}-{i}-{name}", binary, cmd) for name, binary in order}
        if pairs:
            for key in ("losses", "norms", "plan_bytes"):
                if pair["after"][key] != pairs[0]["after"][key]:
                    raise ValueError(f"{label} changed {key} across trials")
        for key in ("losses", "norms"):
            if pair["before"][key] != pair["after"][key]:
                raise ValueError(f"{label} changed {key} against baseline")
        pair["speedup"] = pair["before"]["ms"] / pair["after"]["ms"]
        pairs.append(pair)
        print(label, i, pair["before"]["ms"], pair["after"]["ms"], pair["speedup"], flush=True)
    result = pairs[0]["after"].copy()
    for key in ("ms", "footprint"):
        result[key] = median(p["after"][key] for p in pairs)
        result["before_" + key] = median(p["before"][key] for p in pairs)
    result.update(pairs=pairs, speedup=median(p["speedup"] for p in pairs),
                  wins=sum(p["speedup"] > 1 for p in pairs))
    return result


def train(root, model, device, baseline=None):
    data = {}
    for n in (32, 128):
        with tempfile.TemporaryDirectory(dir=root) as tmp:
            src = Path(tmp)/"input.txt"
            src.write_text(" a"*(n-1))
            corpus = Path(tmp)/"train"
            execute(root, f"{device}-prepare-{n}", BINARY, ["prepare", "--input", src, "--output",
                    corpus, "--sequence", n, "--tokenizer-from-model", model])
            cmd = ["train", "--data", corpus, "--model", model, "--device", device,
                   "--max-steps", 6, "--batch", 1, "--lr", "0.00001"]
            if device == "cpu":
                cmd += ["--workers", 4]
            label = f"{device}-train-{n}"
            if baseline is None:
                data[n] = train_trial(root, label, BINARY, cmd)
            else:
                data[n] = train_pairs(root, label, baseline, cmd)
            print(device, "train", n, {k: v for k, v in data[n].items() if k != "pairs"}, flush=True)
    return data


def pytorch(path, device):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    torch.set_num_threads(4)
    if device == "mps" and not torch.backends.mps.is_available():
        return dict(unavailable=True)
    model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.float32,
                                                attn_implementation="sdpa", local_files_only=True).eval().to(device)
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
    def tick():
        if device == "mps":
            torch.mps.synchronize()
        return time.perf_counter()*1000
    rows = {}
    with torch.no_grad():
        for n in SHAPES:
            input_ids = tok(" a"*n, return_tensors="pt").input_ids.to(device)
            assert input_ids.shape[1] == n
            pre, steps = [], []
            for i in range(6):
                start = tick()
                out = model(input_ids, use_cache=True, logits_to_keep=1)
                scores = out.logits[0, -1].cpu()
                pre.append(tick()-start)
                ids = [scores.argmax().item()]
                for _ in range(2):
                    token = torch.tensor([[ids[-1]]], device=device)
                    start = tick()
                    out = model(token, past_key_values=out.past_key_values, use_cache=True, logits_to_keep=1)
                    scores = out.logits[0, -1].cpu()
                    steps.append(tick()-start)
                    ids.append(scores.argmax().item())
            rows[n] = dict(prefill_ms=median(pre[1:]), decode_ms=median(steps[2:]), ids=ids)
            print("PyTorch", device, n, rows[n], flush=True)
    training = {}
    for n in (32, 128):
        seq = [tok.bos_token_id] + tok.encode(" a"*(n-1), add_special_tokens=False) + [tok.eos_token_id]
        batch = torch.tensor([seq], device=device)
        assert batch.shape[1] == n+1
        learner = AutoModelForCausalLM.from_pretrained(path, dtype=torch.float32,
                attn_implementation="sdpa", local_files_only=True).train().to(device)
        opt = torch.optim.AdamW(learner.parameters(), lr=1e-5, weight_decay=0.01)
        ms = []
        losses = []
        for _ in range(6):
            begin = tick()
            opt.zero_grad(set_to_none=True)
            logits = learner(batch[:, :-1], use_cache=False).logits
            loss = torch.nn.functional.cross_entropy(logits[0], batch[0, 1:])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(learner.parameters(), 1.0)
            opt.step()
            losses.append(loss.item())
            ms.append(tick()-begin)
        training[n] = dict(ms=median(ms[1:]), losses=losses)
        print("PyTorch", device, "train", n, training[n], flush=True)
        del opt, learner, logits, loss
    return dict(version=torch.__version__, rows=rows, training=training)


def check_targets(data):
    for label, rows in data.items():
        if label.startswith("attention-"):
            for length in (512, 1024):
                row = rows[str(length)]
                if row["speedup"] <= 1 or row["grouped_bytes"] >= row["explicit_bytes"]:
                    raise ValueError(f"{label} missed time or slot target at {length}")
        elif label.startswith("generate-"):
            if rows["512"]["speedup"] < 2:
                raise ValueError(f"{label} cached decode below 2x")
        elif label.startswith("pytorch-") and "rows" in rows:
            device = label.removeprefix("pytorch-")
            if "generate-"+device in data:
                for length, row in rows["rows"].items():
                    if row["ids"] != data["generate-"+device][length]["ids"]:
                        raise ValueError(f"{label} output IDs differ at {length}")
            if "train-"+device in data:
                for length, row in rows["training"].items():
                    actual = data["train-"+device][length]["losses"]
                    if len(actual) != 6 or not all(abs(x-y) < 0.001 for x, y in zip(actual, row["losses"], strict=True)):
                        raise ValueError(f"{label} training loss mismatch at {length}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--metal", action="store_true")
    p.add_argument("--train-baseline", type=Path,
                   help="compare training with a saved corpus binary over five pairs with exact losses and norms")
    p.add_argument("--model", type=Path, default=ROOT/"build/smollm2")
    p.add_argument("--parts", nargs="+", choices=["attention", "generate", "train", "pytorch"],
                   default=["attention", "generate", "train"])
    p.add_argument("--check", action="store_true", help="require faster, smaller long attention, 2x decode and matching reference IDs")
    args = p.parse_args()
    root = ROOT/"private/validation"/datetime.now(timezone.utc).strftime("bench-hf-%Y%m%dT%H%M%S.%fZ")
    root.mkdir()
    print(root, flush=True)
    result = dict(host=platform.platform(), revision=(ROOT/"scripts/revision").read_text().strip(),
                  binaries={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in [BINARY, GQA]})
    if args.train_baseline:
        if "train" not in args.parts:
            p.error("--train-baseline requires train in --parts")
        result["binaries"]["baseline"] = hashlib.sha256(args.train_baseline.read_bytes()).hexdigest()
    for part in args.parts:
        for device in ["cpu", "metal"] if args.metal else ["cpu"]:
            key = f"{part}-{device}"
            if part == "attention":
                result[key] = attention(root, device)
                print(key, result[key], flush=True)
            elif part == "generate":
                result[key] = inference(root, args.model, device)
            elif part == "train":
                result[key] = train(root, args.model, device, args.train_baseline)
            else:
                result[key] = pytorch(args.model, "cpu" if device == "cpu" else "mps")
                if "generate-"+device in result and "rows" in result[key]:
                    for n in SHAPES:
                        result[key]["rows"][n]["same_ids"] = (
                            result[key]["rows"][n]["ids"] == result["generate-"+device][n]["ids"])
            (root/"summary.json").write_text(json.dumps(result, indent=2))
    if args.check:
        check_targets(json.loads((root/"summary.json").read_text()))


if __name__ == "__main__":
    main()
