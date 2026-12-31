"""Paired completed-update timings. All output lives in the current project's ignored directories."""
import argparse
from collections import Counter
from datetime import datetime, timezone
from hashlib import sha256
import json
import math
import platform
from pathlib import Path
import re
from statistics import median
import struct
import subprocess

from toolchain import ROOT, compiler

BIN = ROOT / "benchmarks/decoder/build/release/limba_decoder"
STAMP = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
LOG = ROOT / "private/validation" / ("benchmark-" + STAMP)
WORK = ROOT / "build" / ("benchmark-" + STAMP)
OLD = ROOT.parent / "limba/examples/tinystories/build/release/limba_tinystories"


def execute(name, args, cwd=ROOT):
    print("Running", name, flush=True)
    if platform.system() == "Darwin":
        args = ["/usr/bin/time", "-lp", *args]
    result = subprocess.run(args, cwd=cwd, text=True, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, timeout=300)
    (LOG / (name + ".txt")).write_text(result.stdout)
    (LOG / (name + ".json")).write_text(json.dumps(dict(argv=list(map(str, args)), cwd=str(cwd),
                                                          code=result.returncode)))
    if result.returncode:
        raise RuntimeError(result.stdout[-1500:])
    return result.stdout


def stats(times):
    if len(times) != 40 or min(times) <= 0:
        raise ValueError("expected 40 positive step times")
    values = sorted(times[8:])
    return dict(median_ms=median(values), p95_ms=values[30],
                tokens_per_second=256000 * len(values) / sum(values))


def measure(name, flags, reference=None):
    output = execute(name, reference or [BIN, "--benchmark", *flags])
    if not re.search(r"\bparams 1878144\b", output):
        raise ValueError("unexpected decoder parameter count")
    data = re.findall(r"step (\d+) loss (\S+) ms (\S+)", output)
    if [int(x[0]) for x in data] != list(range(1, 41)):
        raise ValueError("incomplete step log")
    if not all(math.isfinite(float(x[1])) and math.isfinite(float(x[2])) for x in data):
        raise ValueError("non-finite measurement")
    numbers = stats([float(x[2]) for x in data])
    if footprint := re.search(r"(\d+)\s+peak memory footprint", output):
        numbers["peak_footprint_bytes"] = int(footprint[1])
    if plan := re.search(r"slots (\d+) bytes (\d+) calls (\d+) prepare_ms (\S+)", output):
        numbers.update(slots=int(plan[1]), payload_bytes=int(plan[2]), graph_calls=int(plan[3]),
                       preparation_ms=float(plan[4]))
    return numbers, [x[1] for x in data]


def compare_baseline(binary, device, flags, *, after_flags=(), atol=0.0):
    """Alternate two release executables. Require identical printed losses by default."""
    pairs = []
    for i in range(5):
        order = [("before", binary), ("after", BIN)]
        if i % 2:
            order.reverse()
        runs, traces = {}, {}
        for label, exe in order:
            extra = after_flags if label == "after" else ()
            runs[label], traces[label] = measure(f"{device}-{label}-{i}", [],
                                                 [exe, "--benchmark", *flags, *extra])
        delta = max(abs(float(a) - float(b)) for a, b in zip(traces["before"], traces["after"]))
        if delta > atol or (atol == 0 and traces["before"] != traces["after"]):
            raise ValueError(f"{device} loss sequence changed from baseline")
        runs["max_loss_difference"] = delta
        runs["speedup"] = runs["before"]["median_ms"] / runs["after"]["median_ms"]
        pairs.append(runs)
    return {
        "pairs": pairs,
        "loss_atol": atol,
        "max_loss_difference": max(pair["max_loss_difference"] for pair in pairs),
        "wins": sum(pair["speedup"] > 1 for pair in pairs),
        "median_speedup": median(pair["speedup"] for pair in pairs),
    }


def compare_torch(python, device):
    """Pair completed updates including host inputs and synchronized scalar readback."""
    key = "torch-" + device
    runs = []
    flags = ["--parallel"] if device == "cpu" else []
    reference = [python, "-B", "scripts/torch_reference.py", "--device", device, "--threads", "4"]
    for i in range(5):
        pair, losses = {}, {}
        for which in (["torch", "limba"] if i % 2 == 0 else ["limba", "torch"]):
            pair[which], losses[which] = measure(
                f"{key}-{which}-{i}", flags, reference if which == "torch" else None)
        pair["max_loss_difference"] = max(abs(float(x) - float(y))
                                           for x, y in zip(losses["torch"], losses["limba"]))
        pair["speedup"] = pair["torch"]["median_ms"] / pair["limba"]["median_ms"]
        runs.append(pair)
    result = {name: median(pair["torch"][name] for pair in runs)
              for name in ("median_ms", "p95_ms", "tokens_per_second")}
    result.update(pairs=runs, limba_ms=median(p["limba"]["median_ms"] for p in runs),
                  max_loss_difference=max(p["max_loss_difference"] for p in runs),
                  median_speedup=median(p["speedup"] for p in runs),
                  wins=sum(p["speedup"] > 1 for p in runs))
    return result


def original():
    directory = WORK / "build/tinystories/data"
    directory.mkdir(parents=True)
    document = b"abcd" * 64 + b"a"
    for file in ("train.limba", "valid.limba"):
        (directory / file).write_bytes(b"LIMBATX1" + struct.pack("<Q", 64) +
            (struct.pack("<Q", len(document)) + document) * 64)
    (WORK / "result").mkdir()
    output = execute("original", [OLD, "--steps", "40", "--seconds", "240", "--output", "result",
        "--profile", "--compound", "--compound-layer-norm", "--compound-gelu", "--replay"], WORK)
    rows = [json.loads(line) for line in output.splitlines() if line.startswith("{")]
    steps = [row for row in rows if row["kind"] == "step"]
    if not all(row["tokens"] == 256 for row in steps):
        raise ValueError("original workload mismatch")
    return stats([row["seconds"] * 1000 for row in steps])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--torch-python", type=Path)
    parser.add_argument("--baseline", type=Path, help="saved Limba release decoder for paired comparisons")
    parser.add_argument("--pre-subgroup", action="store_true",
                        help="old Metal sums: require exact ordered replay, compare parallel sums within 1e-5")
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--original", action="store_true")
    args = parser.parse_args()
    if args.pre_subgroup and not args.baseline:
        parser.error("--pre-subgroup requires --baseline")
    if args.baseline and (not args.baseline.is_file() or args.baseline.resolve() == BIN.resolve()):
        parser.error("--baseline must name a separate saved executable")
    LOG.mkdir(parents=True)
    print(LOG, flush=True)
    execute("build", [compiler(), "build", "--release", "--frozen", "decoder"])
    summary = {"machine": platform.platform(), "binary": sha256(BIN.read_bytes()).hexdigest(),
               "compiler": (ROOT / "scripts/revision").read_text().strip(), "pairs": []}
    for kind, flags in (("fused", []), ("unfused", ["--unfused"])):
        raw = execute("inspect-" + kind, [BIN, "--benchmark", "--inspect", "--json", *flags])
        records = [json.loads(line) for line in raw.splitlines() if line.startswith("{")]
        kernels = [r["kernel"] for r in records if r["kind"] == "dispatch"]
        if records[0]["backend"] != "metal" or records[0]["dispatches"] != len(kernels):
            raise ValueError("invalid Metal schedule")
        summary[kind + "_plan"] = dict(records[0], kernels=dict(Counter(kernels)))
    for index in range(5):
        pair = {}
        losses = {}
        for key in (["eager", "replay"] if index % 2 == 0 else ["replay", "eager"]):
            pair[key], losses[key] = measure(key + str(index), ["--eager"] if key == "eager" else [])
        if losses["eager"] != losses["replay"]:
            raise ValueError("different loss sequence")
        pair["speedup"] = pair["eager"]["median_ms"] / pair["replay"]["median_ms"]
        print(pair, flush=True)
        summary["pairs"].append(pair)
    summary["wins"] = sum(row["speedup"] > 1.0 for row in summary["pairs"])
    summary["median_speedup"] = median(row["speedup"] for row in summary["pairs"])
    summary["reference_losses"] = list(map(float, losses["replay"]))
    execute("metal-kernels", [BIN, "--kernels"])
    if args.cpu:
        execute("cpu-kernels", [BIN, "--parallel", "--kernels"])
        summary["cpu"], cpu_losses = measure("cpu", ["--parallel"])
        summary["cpu_max_difference"] = max(abs(float(x) - y) for x, y in zip(cpu_losses, summary["reference_losses"]))
    if args.baseline:
        binary = args.baseline.resolve()
        summary["baseline_binary"] = sha256(binary.read_bytes()).hexdigest()
        if args.pre_subgroup:
            summary["ordered_comparison"] = compare_baseline(
                binary, "ordered", [], after_flags=("--ordered-sums",))
        summary["metal_comparison"] = compare_baseline(
            binary, "metal", [], atol=1e-5 if args.pre_subgroup else 0.0)
        if args.cpu:
            summary["cpu_comparison"] = compare_baseline(binary, "cpu", ["--parallel"])
    if args.torch_python:
        for device in (["mps", "cpu"] if args.cpu else ["mps"]):
            summary["torch-" + device] = compare_torch(args.torch_python, device)
    if args.original and OLD.is_file():
        try:
            summary["original"] = original()
            summary["original_binary"] = sha256(OLD.read_bytes()).hexdigest()
        except (ValueError, RuntimeError, subprocess.TimeoutExpired) as error:
            summary["original_error"] = str(error)
    (LOG / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    for key in ["torch-mps", "torch-cpu"]:
        if key in summary and summary[key]["max_loss_difference"] > 1e-3:
            raise SystemExit("reference loss difference exceeded 1e-3")
    if summary.get("cpu_max_difference", 0) > 1e-3:
        raise SystemExit("CPU reference loss difference exceeded 1e-3")
    if summary["wins"] < 4:
        raise SystemExit("replay performance gate failed")


if __name__ == "__main__":
    main()
