"""Compare the same checked Yugo matrix benchmark across two CPU releases."""
import argparse
from collections import defaultdict
from datetime import datetime, timezone
from hashlib import sha256
import math
from pathlib import Path
from statistics import median
import subprocess

from toolchain import ROOT, PIN, compiler

PROJECT = ROOT / "benchmarks/gemm"
CURRENT = PROJECT / "build/release/limba_gemm"


def measure(binary, log, structured):
    command = [binary, "--structured"] if structured else [binary]
    with log.open("w") as stream:
        subprocess.run(command, stdout=stream, check=True, timeout=120)
    samples = defaultdict(list)
    digests = {}
    for line in log.read_text().splitlines():
        if structured:
            tag, workers, name, digest, unit, time = line.split()
            shape = workers, name
            if digests.setdefault(name, int(digest)) != int(digest):
                raise ValueError(f"Output or gradient changed for {name} in {log}")
        else:
            tag, workers, m, k, n, left, right, unit, time = line.split()
            flags = {"false": "N", "true": "T"}
            shape = workers, m, k, n, flags[left] + flags[right]
        us = float(time)
        if tag != ("vjp" if structured else "gemm") or unit != "us" or not math.isfinite(us) or us <= 0:
            raise ValueError(f"Invalid measurement in {log}")
        samples[shape].append(us)
    if len(samples) != (8 if structured else 22) or any(len(group) != 7 for group in samples.values()):
        raise ValueError(f"Incomplete measurements in {log}")
    return {shape: median(group) for shape, group in samples.items()}, digests


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True, help="previous limba_gemm binary")
    parser.add_argument("--structured", action="store_true", help="measure forward and backward together")
    args = parser.parse_args()
    baseline = args.baseline.resolve()
    if not baseline.is_file() or baseline == CURRENT.resolve():
        parser.error("Supply a separate baseline executable")
    subprocess.run([compiler(), "build", "--release", "--frozen", "gemm"], cwd=ROOT, check=True)
    stamp = datetime.now(timezone.utc).strftime("gemm-%Y%m%dT%H%M%S.%fZ")
    folder = ROOT / "private/validation" / stamp
    folder.mkdir(parents=True)
    print(folder, flush=True)
    binaries = {"baseline": baseline, "current": CURRENT}
    identity = [PIN, *(f"{name} {sha256(path.read_bytes()).hexdigest()}" for name, path in binaries.items())]
    (folder / "identity.txt").write_text("\n".join(identity) + "\n")
    runs = defaultdict(list)
    reference = None
    for i in range(5):
        for name in (binaries if i % 2 == 0 else reversed(binaries)):
            result, digests = measure(binaries[name], folder / f"{name}-{i}.txt", args.structured)
            if reference is None:
                reference = digests
            elif digests != reference:
                raise ValueError(f"Output or gradient mismatch in {name} round {i}")
            if runs and result.keys() != runs["baseline"][0].keys():
                raise ValueError("The two programs must measure the same shapes and layouts")
            runs[name].append(result)

    columns = "operation" if args.structured else "M K N layout"
    lines = [f"workers {columns} baseline_us current_us speedup wins"]
    for shape in runs["baseline"][0]:
        old = [r[shape] for r in runs["baseline"]]
        new = [r[shape] for r in runs["current"]]
        ratios = [a / b for a, b in zip(old, new)]
        lines.append(f"{' '.join(shape)} {median(old):.2f} {median(new):.2f} "
                     f"{median(ratios):.2f} {sum(x > 1 for x in ratios)}/5")
    report = "\n".join(lines)
    (folder / "summary.txt").write_text(report + "\n")
    print(report)


if __name__ == "__main__":
    main()
