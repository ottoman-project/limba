"""Paired warm steps on identical packed data, without validation or checkpoint I/O."""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import platform
import re
from statistics import median
from tempfile import TemporaryDirectory
import sys

from benchmark import LOG, execute
from benchmark_corpus import BINARY
from toolchain import PIN, ROOT, compiler


def trace(name, binary, data, device, trainer):
    flags = ["--max-steps", "104"] if trainer else ["--steps", "104"]
    out = execute(name, [binary, "train", "--data", data, "--device", device,
                         "--batch", "2", *flags])
    rows = re.findall(r"^step (\d+) loss (\S+) .*? ms (\S+)", out, re.M)
    if [int(i) for i, _, _ in rows] != list(range(1, 105)):
        raise ValueError(out[-500:])
    losses = [float(row[1]) for row in rows]
    times = [float(row[2]) for row in rows[8:]]
    if not all(map(math.isfinite, losses + times)) or min(times) <= 0:
        raise ValueError("invalid step measurements")
    return losses, median(times)


def compare(data, manual, device):
    pairs = []
    for i in range(5):
        trials = {}
        for trainer in (i % 2 == 1, i % 2 == 0):
            label = f"{device}-{i}-" + ("trainer" if trainer else "manual")
            trials[trainer] = trace(label, BINARY if trainer else manual, data, device, trainer)
        left, right = trials[False], trials[True]
        pairs.append(dict(manual_ms=left[1], trainer_ms=right[1],
                          ratio=right[1]/left[1],
                          error=max(abs(a-b) for a, b in zip(left[0], right[0]))))
    summary = dict(manual_ms=median(p["manual_ms"] for p in pairs),
                   trainer_ms=median(p["trainer_ms"] for p in pairs),
                   ratio=median(p["ratio"] for p in pairs),
                   error=max(p["error"] for p in pairs))
    print(device, summary, flush=True)
    return dict(**summary, pairs=pairs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metal", action="store_true")
    parser.add_argument("--manual", type=Path, default=BINARY,
                        help="optional previously built corpus driver for the manual loop")
    args = parser.parse_args()
    LOG.mkdir(parents=True)
    print(LOG, flush=True)
    execute("build", [compiler(), "build", "--release", "--frozen", "corpus"])
    manual = (ROOT/args.manual).resolve()
    report = dict(pin=PIN, host=platform.platform(), trainer=sha256(BINARY.read_bytes()).hexdigest(),
                  manual=sha256(manual.read_bytes()).hexdigest(), results={})
    with TemporaryDirectory(dir=LOG) as tmp:
        source, data = Path(tmp)/"train.txt", Path(tmp)/"data"
        source.write_text("".join(f"Record {i:06d} ".ljust(127, chr(65 + i % 26)) + "\n"
                                  for i in range(1024)))
        execute("prepare", [BINARY, "prepare", "--input", source, "--tokenizer", "bytes",
                            "--sequence", "128", "--output", data])
        for device in (["cpu", "metal"] if args.metal else ["cpu"]):
            report["results"][device] = compare(data, manual, device)
            (LOG/"summary.json").write_text(json.dumps(report, indent=2))
    for device, row in report["results"].items():
        if row["error"] > 1e-6 or row["ratio"] > 1.05:
            sys.exit(f"{device} exceeded 1e-6 loss difference or 5% overhead")


if __name__ == "__main__":
    main()
