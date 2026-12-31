"""Run package checks, training and reproducibility tests with bounded deadlines."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import platform
import re
import subprocess
import sys
from pathlib import Path

from toolchain import ROOT, PIN, compiler
from check_corpus import verify_corpus
from check_trainer import verify_profile

LOG = ROOT / "private/validation" / datetime.now(timezone.utc).strftime("check-%Y%m%dT%H%M%S.%fZ")
FLAGS = ["--frozen", "--overflow-checks=on", "--borrow-check=on"]
PACKAGES = {"data": "packages/limba_data", "corpus": "examples/corpus",
            "quickstart": "examples/quickstart", "cpu": "packages/limba_cpu", "extensions": "examples/extensions",
            "simulator": "packages/limba_metal", "workflows": "examples/workflows",
            "accelerate": "packages/limba_accelerate", "metal": "packages/limba_metal", "parity": "benchmarks/decoder",
            "research": "examples/research", "transforms": "examples/transforms", "gemm": "benchmarks/gemm"}


def check(name, args, timeout=240):
    cmd = [str(compiler()), *args]
    receipt = {"argv": cmd, "timeout": timeout, "revision": PIN, "host": platform.platform()}
    print(name, flush=True)
    try:
        result = subprocess.run(cmd, cwd=ROOT, timeout=timeout, text=True,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        receipt.update(output=result.stdout, code=result.returncode)
    except subprocess.TimeoutExpired as error:
        receipt.update(output=(error.output or b"").decode(errors="replace"), timeout_hit=True)
        raise
    finally:
        (LOG / (name + ".json")).write_text(json.dumps(receipt, indent=2))
    if result.returncode:
        sys.exit(result.stdout[-3000:])
    return result.stdout


def suite(name, mode):
    args = ["--interpret"] if mode == "interpreter" else ["-" + mode]
    if mode == "interpreter" and name not in ("workflows", "research", "transforms"):
        args += ["--test-steps", "200000000"]
    output = check(name + "-" + mode, ["test", "--manifest-path", PACKAGES[name] + "/yugo.toml",
                   *FLAGS, *args, "--leaks=fail"], 720)
    results = re.findall(r"(\d+) passed; (\d+) failed; (\d+) skipped", output)
    if not results or not sum(int(r[0]) for r in results) or any(int(r[1]) + int(r[2]) for r in results):
        sys.exit(output)
    print("  passed", sum(int(r[0]) for r in results), flush=True)


def decoder(device, mode, extra):
    output = check(device + "-" + mode, ["run", "--manifest-path", "benchmarks/decoder/yugo.toml",
                   *FLAGS, "--release" if mode == "O2" else "-O0", "--", *extra])
    losses = list(map(float, re.findall(r"step \d+ loss (\S+)", output)))
    if len(losses) != 8 or "exact resume verified" not in output or not all(map(math.isfinite, losses)):
        sys.exit(output)
    trace_args = ["run", "--manifest-path", "benchmarks/decoder/yugo.toml",
                  *FLAGS, "--release" if mode == "O2" else "-O0", "--", *extra, "--profile"]
    table = check(device + "-table-" + mode, trace_args)
    captured = re.search(r"^step 2 loss (\S+)", table, re.M)
    if not captured or float(captured[1]) != losses[1]:
        sys.exit(table)
    raw = check(device + "-trace-" + mode, [*trace_args, "--json"])
    doc = json.loads(next(line for line in raw.splitlines() if line.startswith('{"traceEvents"')))
    verify_profile(doc, "metal" if device == "decoder-metal" else "cpu", "replay", 1)
    return losses


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--accelerate", action="store_true", help="include Apple Accelerate CPU tests")
    parser.add_argument("--metal", action="store_true", help="include actual Metal device tests")
    parser.add_argument("--mode", choices=["all", "interpreter", "native", "O0", "O2"], default="all")
    args = parser.parse_args()
    LOG.mkdir(parents=True)
    print(LOG, flush=True)
    binary = compiler()
    (LOG / "identity.json").write_text(json.dumps({
        "compiler": hashlib.sha256(binary.read_bytes()).hexdigest(), "pin": PIN,
        "sources": {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                    for path in ["src", "packages", "benchmarks", "examples"]
                    for p in (ROOT / path).rglob("*.yugo") if "build" not in p.parts}}, indent=2))
    if args.mode in ("all", "interpreter"):
        for package in ("data", "corpus", "quickstart", "cpu", "extensions", "simulator", "workflows", "research", "transforms"):
            suite(package, "interpreter")
    for mode in ("O0", "O2"):
        if args.mode not in ("all", "native", mode):
            continue
        for package in ("data", "corpus", "quickstart", "cpu", "extensions", "workflows", "research", "transforms", "gemm"):
            suite(package, mode)
        profile = "release" if mode == "O2" else "debug"
        check("build-corpus-" + mode, ["build", "--manifest-path", PACKAGES["corpus"] + "/yugo.toml",
              *FLAGS, "--profile=" + profile, "-" + mode])
        verify_corpus(ROOT / PACKAGES["corpus"] / "build" / profile / "corpus",
                      LOG / ("corpus-" + mode), args.metal)
        for device in (["cpu", "metal"] if args.metal else ["cpu"]):
            flags = ["--metal"] if device == "metal" else []
            check("transform-probes-" + device + "-" + mode, ["run", "--manifest-path",
                  PACKAGES["transforms"] + "/yugo.toml", *FLAGS, "--profile=" + profile, "-" + mode,
                  "--", "--" + device])
            report = check("gqa-" + device + "-" + mode, ["run", "--manifest-path",
                           "benchmarks/gqa/yugo.toml", *FLAGS, "--release" if mode == "O2" else "-O0",
                           "--", "--verify", *flags])
            if re.findall(r"^rows (\d+) segmented_max_error ", report, re.M) != ["32", "65", "128"]:
                sys.exit(report)
            windows = [(str(b), str(t), packed) for b,t in
                       [(2,31), (4,65), (8,128), (16,96), (2,224), (4,256), (2,257), (1,512), (1,1024)]
                       for packed in ("false", "true")]
            if "ranked values passed" not in report or re.findall(
                    r"^independent windows (\d+) (\d+) packed (\w+) max_error ", report, re.M) != windows:
                sys.exit(report)
            inspection = check("inspection-" + device + "-" + mode, ["run", "--manifest-path",
                               "benchmarks/gqa/yugo.toml", *FLAGS, "--release" if mode == "O2" else "-O0",
                               "--", "--inspect", "--json", *flags])
            records = [json.loads(line) for line in inspection.splitlines() if line.startswith("{")]
            if (not records or records[0]["backend"] != device or
                not any(r.get("view") and len(r["shape"]) == 4 for r in records) or
                not any(r.get("copy") for r in records) or
                records[0]["plan_bytes"] + records[0]["eliminated_bytes"] != records[0]["logical_bytes"] or
                records[0]["plan_bytes"] + records[0]["workspace_bytes"] != records[0]["total_bytes"] or
                any(r["materialized"] != (0 <= r["slot"] < records[0]["slots"])
                    for r in records if r["kind"] == "value") or
                any(not 0 <= r["out"] < records[0]["slots"]
                    for r in records if r["kind"] == "dispatch") or
                sum(r["kind"] == "dispatch" for r in records) != records[0]["dispatches"]):
                sys.exit(inspection)
            expected = [(str(n), packed) for n in (32, 65, 96, 128, 256) for packed in ("false", "true")]
            if re.findall(r"^backward (\d+) packed (\w+) calls ", report, re.M) != expected:
                sys.exit(report)
        cpu = decoder("decoder-cpu", mode, ["--cpu"])
        if args.accelerate:
            suite("accelerate", mode)
            native = decoder("decoder-accelerate", mode, ["--accelerate", "--parallel"])
            if max(abs(a - b) for a, b in zip(cpu, native)) > 1e-4:
                sys.exit("Accelerate training loss difference exceeded 1e-4")
        if args.metal:
            for package in ("metal", "parity"):
                suite(package, mode)
            gpu = decoder("decoder-metal", mode, [])
            if max(abs(a - b) for a, b in zip(cpu, gpu)) > 1e-4:
                sys.exit("CPU/Metal training loss difference exceeded 1e-4")
    print("All requested checks passed.", flush=True)


if __name__ == "__main__":
    main()
