"""Alternate process pairs on matching Limba builds. No downloads."""
import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
import re
from statistics import median

from benchmark_interop import ROOT, GQA, BINARY, execute, train_trial

def trial(root, label, exe, job, backend, data, model):
    gpu = backend in ("metal", "metal-online", "metal-tiled")
    if job == "train" or job == "batch":
        cmd = ["train", "--data", data, "--model", model, "--device", backend, "--max-steps", 6,
               "--lr", "0.00001", "--batch", 1 if job == "train" else 2]
        row = train_trial(root, label, exe, cmd + ([] if gpu else ["--workers", 4]))
        row["tokens_per_second"] = (128 if job == "train" else 256)*1000/row["ms"]
        return {"step_ms": row["ms"]}, row["losses"] + row["norms"], row
    cmds = {"attention": ["--windows"] + (["--metal"] if gpu else []),
            "projections": ["--projections"] + (["--metal"] if gpu else []),
            "decoder": ["--benchmark"] + ([] if gpu else ["--parallel"]),
            "generate": ["generate", "--model", model, "--device", backend,
                         "--prompt", " a"*512, "--ignore-eos", "--max-new-tokens", 3,
                         "--repeat", 6] + ([] if gpu else ["--workers", 4]),
            "gemm": []}
    out = execute(root, label, exe, cmds[job])
    def collect(expr, count, skip=0):
        samples = [float(x) for x in re.findall(expr, out, re.M)]
        if len(samples) != count or min(samples) <= 0:
            raise ValueError((label, expr, samples))
        return median(samples[skip:])
    if job == "attention":
        return {key: collect(rf"windows 8 128 packed {kind} bytes \d+ us (\S+)", 5)
                for kind, key in [("false", "regular_us"), ("true", "packed_us")]}, [], {
                    "plan_bytes":int(re.search(r"packed false bytes (\d+)",out)[1])}
    if job == "decoder":
        loss = list(map(float, re.findall(r"^step \d+ loss (\S+)", out, re.M)))
        return {"step_ms": collect(r"^step \d+ loss \S+ ms (\S+)", 40, 8)}, loss, {}
    if job == "generate":
        ids = list(map(int, re.findall(r"^generated (\d+)$", out, re.M)))
        if len(ids) != 3:
            raise ValueError(label)
        return {"prefill_ms": collect(r"^prefill \d+ ms (\S+)", 6, 1),
                "decode_ms": collect(r"^decode \d+ ms (\S+)", 12, 2)}, ids, {}
    rows = {}
    if job == "projections":
        pattern = r"^projection (.*?) calls \d+ bytes \d+ us (\S+)"
        for shape, value in re.findall(pattern, out, re.M):
            rows.setdefault(shape, []).append(float(value))
        if len(rows) != 16 or any(len(v) != 5 for v in rows.values()):
            raise ValueError(label)
        return {k: median(v) for k, v in rows.items()}, [], {}
    for shape, value in re.findall(r"^gemm (.*?) us (\S+)", out, re.M):
        rows.setdefault(shape, []).append(float(value))
    if len(rows) != 22 or any(len(v) != 7 for v in rows.values()):
        raise ValueError(label)
    return {k: median(v) for k, v in rows.items()}, [], {}

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--baseline", type=Path, required=True)
    p.add_argument("--model", type=Path, default=ROOT/"build/smollm2")
    p.add_argument("--metal", action="store_true")
    p.add_argument("--only-metal", action="store_true")
    p.add_argument("--parts", nargs="+", default=["attention"],
                   choices=["attention", "projections", "gemm", "decoder", "train", "generate", "batch"])
    p.add_argument("--check", action="store_true")
    p.add_argument("--match-online", action="store_true",
                   help="match the older multi-window Metal reduction and report tiled drift separately")
    args = p.parse_args()
    if args.match_online and ("batch" not in args.parts or not (args.metal or args.only_metal)):
        p.error("--match-online requires --parts batch with Metal")
    root = ROOT / "private/validation" / datetime.now(timezone.utc).strftime("rank-bench-%Y%m%dT%H%M%S.%fZ")
    root.mkdir()
    print(root, flush=True)
    data = root/"train128"
    if any(part in args.parts for part in ["train", "batch"]):
        text = root/"text"
        text.write_text(" a"*127 + "\n\n" + " a"*127)
        execute(root, "prepare", BINARY, ["prepare", "--input", text, "--output", data, "--sequence", 128,
                                          "--separator", "\n\n", "--tokenizer-from-model", args.model])
    result = {"host": platform.platform(), "yugo": (ROOT/"scripts/revision").read_text().strip(),
              "match_online": args.match_online, "start_load": os.getloadavg(), "binaries": {}, "rows": {}}
    failures = []
    for job in args.parts:
        aggregate = job in ("projections", "gemm")
        name = {"attention":"windows", "projections":"windows", "generate":"corpus", "train":"corpus", "batch":"corpus"}.get(job, job)
        new = {"windows": GQA, "corpus": BINARY}.get(name, ROOT/f"benchmarks/{name}/build/release/limba_{name}")
        old = args.baseline.resolve()/(name+"-base")
        binaries = {"before": old, "after": new}
        result["binaries"][name] = {k: sha256(v.read_bytes()).hexdigest() for k,v in binaries.items()}
        for backend in (["metal"] if args.only_metal else ["cpu","metal"] if args.metal else ["cpu"]):
            if backend == "metal" and job == "gemm":
                continue
            label = job+"-"+backend
            match = args.match_online and job == "batch" and backend == "metal"
            if match:
                label += "-online"
            pairs = []
            for i in range(5):
                pair = {}
                for version in (["after","before"] if i%2 else ["before","after"]):
                    device = "metal-online" if match and version == "after" else backend
                    pair[version] = trial(root, f"{label}-{i}-{version}", binaries[version],
                                          job, device, data, args.model)
                av, bv = pair["before"][1], pair["after"][1]
                if (job == "generate" and av != bv) or len(av) != len(bv) or any(not abs(a-b) <= 1e-4*(1+abs(a)) for a,b in zip(av,bv)):
                    raise ValueError((label,av,bv))
                if match:
                    pair["tiled"] = trial(root, f"{label}-{i}-tiled", new, job, "metal-tiled", data, args.model)
                pairs.append(pair)
            summary = {}
            for metric in pairs[0]["before"][0]:
                a, b = [[p[k][0][metric] for p in pairs] for k in ["before","after"]]
                ratios = [x/y for x,y in zip(a,b)]
                summary[metric] = dict(before=median(a), after=median(b), speedup=median(ratios),
                                       wins=sum(x>1 for x in ratios))
                if not aggregate and median(ratios) < (1.05 if metric=="regular_us" else 1/1.05):
                    failures.append((label, metric))
            if aggregate and median(row["speedup"] for row in summary.values()) < 1/1.05:
                failures.append((label, "median"))
            result["rows"][label] = dict(summary=summary, pairs=pairs, load=os.getloadavg())
            if match:
                diffs = {key: max(abs(a-b) for pair in pairs for a,b in
                                  zip(pair["before"][2][key], pair["tiled"][2][key]))
                         for key in ("losses", "norms")}
                diffs["step_ms"] = median(pair["tiled"][2]["ms"] for pair in pairs)
                result["rows"][label]["tiled_diagnostic"] = diffs
                print("Tiled Metal outside matched gate, max absolute changes and time", diffs, flush=True)
            result["regressions"] = failures
            (root/"summary.json").write_text(json.dumps(result, indent=2))
            print(label, summary if not aggregate else median(v["speedup"] for v in summary.values()), flush=True)
    if failures and args.check:
        raise SystemExit(f"Review performance gates {failures}")

if __name__ == "__main__":
    main()
