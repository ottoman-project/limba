"""Measure bounded corpus preparation, shuffled reads and full CPU training steps."""
import hashlib
import json
from pathlib import Path
import platform
import re
from statistics import median
import subprocess
import sys
from tempfile import TemporaryDirectory

from benchmark import LOG
from toolchain import PIN, ROOT, compiler

BINARY = ROOT / "examples/corpus/build/release/corpus"


def measure(label, *args):
    command = [str(BINARY), *map(str, args)]
    if sys.platform == "darwin":
        command = ["/usr/bin/time", "-lp", *command]
    result = subprocess.run(command, cwd=ROOT, text=True, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, timeout=300)
    (LOG / f"{label}.log").write_text(f"{command}\n{result.stdout}")
    result.check_returncode()
    match = re.search(r"(\d+)\s+maximum resident set size", result.stdout)
    return result.stdout, int(match[1]) if match else None


def main():
    LOG.mkdir(parents=True)
    print(LOG, flush=True)
    subprocess.run([compiler(), "build", "--release", "--frozen", "corpus"], cwd=ROOT, check=True)
    report = dict(pin=PIN, platform=platform.platform(),
                  binary=hashlib.sha256(BINARY.read_bytes()).hexdigest(), sizes=[])
    with TemporaryDirectory(dir=LOG) as tmp:
        source = Path(tmp) / "input.txt"
        for mib in (1, 8):
            with source.open("wb") as f:
                i = 0
                while f.tell() < mib * 1048576:
                    f.write(f"Entry {i}. The fox saw {i * 37} birds in the meadow near the old oak. "
                            f"How many flew home before the moon rose on day {i % 365}?\n".encode())
                    i += 1
            corpus = Path(tmp) / str(mib)
            prep, prep_rss = measure(f"prepare-{mib}", "prepare", "--input", source,
                                     "--sequence", 128, "--shard-bytes", 65536, "--output", corpus)
            scan, scan_rss = measure(f"scan-{mib}", "inspect", "--data", corpus, "--scan-epochs", 4)
            rates = re.findall(r"tokens_per_second (\S+)", scan)
            size = source.stat().st_size
            row = dict(bytes=size, prepare_peak_bytes=prep_rss, scan_peak_bytes=scan_rss,
                       prepare_bytes_s=size*1000/float(re.search(r" ms (\S+)", prep)[1]),
                       prepare_tokens_s=float(re.search(r"tokens_per_second (\S+)", prep)[1]),
                       read_tokens_s=median(map(float, rates[1:])),
                       shards=int(re.search(r"train .*? shards (\d+)", scan)[1]),
                       utilization=float(re.search(r"utilization (\S+)", scan)[1]))
            if len(rates) != 4 or row["shards"] < 2:
                raise ValueError(scan)
            report["sizes"].append(row)
            print(row)

        training, _ = measure("cpu", "train", "--data", corpus, "--batch", 2, "--steps", 104)
        rows = re.findall(r"supervised (\d+) loader_ms (\S+) ms (\S+)", training)
        if len(rows) != 104:
            raise ValueError(training)
        samples = rows[8:]
        total = sum(float(ms) for _, _, ms in samples)
        report["cpu"] = dict(steps=len(samples), median_ms=median(float(ms) for _, _, ms in samples),
                             tokens_s=1000*sum(int(n) for n, _, _ in samples)/total,
                             loader_fraction=sum(float(load) for _, load, _ in samples)/total)
        print(report["cpu"])
        (LOG / "summary.json").write_text(json.dumps(report, indent=2))
        if report["cpu"]["loader_fraction"] >= 0.1:
            raise ValueError("Loader exceeded 10% of warmed CPU step time")


if __name__ == "__main__":
    main()
