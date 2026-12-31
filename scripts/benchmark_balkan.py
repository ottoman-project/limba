"""Compare warmed packed training and local decoding on the same synthetic stories."""
import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
import math
from pathlib import Path
import platform
import random
import re
from statistics import median
import subprocess

from toolchain import PIN, ROOT


def training(log, steps, warmup):
    rows = re.findall(r"^step (\d+) loss (\S+) .*?gradient_norm (\S+) .*?tokens (\d+) ms (\S+)$", log, re.M)
    if [int(row[0]) for row in rows] != list(range(1, steps + 1)):
        raise ValueError("incomplete training run")
    elapsed = [float(row[-1]) for row in rows[warmup:]]
    tokens = int(rows[-1][3]) - int(rows[warmup - 1][3])
    return dict(step_ms=median(elapsed), targets_s=1000 * tokens / sum(elapsed)), [r[:-1] for r in rows]


def generation(log, count, repeats):
    events = [json.loads(line) for line in log.splitlines() if line.startswith('{"event":"generation"')]
    ids = list(map(int, re.findall(r"^generated (\d+)$", log, re.M)))
    if len(ids) != count or len(events) != repeats or any(e["tokens"] != count for e in events):
        raise ValueError("incomplete generation run")
    warm = events[1:]
    return dict(first_ms=median(e["first_ms"] for e in warm),
                decode_ms=median((e["ms"] - e["first_ms"]) / (count - 1) for e in warm),
                total_ms=median(e["ms"] for e in warm)), ids


def summarize(pairs):
    stats = {}
    for key in pairs[0]["candidate"]:
        old = [row["baseline"][key] for row in pairs]
        new = [row["candidate"][key] for row in pairs]
        speedups = [b/a if key == "targets_s" else a/b for a, b in zip(old, new)]
        stats[key] = dict(baseline=median(old), candidate=median(new),
                          paired_speedup=median(speedups), wins=sum(s > 1 for s in speedups))
    return stats


def flash_drift(baseline, candidate):
    left, ids = baseline
    right, actual = candidate
    if ids != actual or [(r[0], r[3]) for r in left] != [(r[0], r[3]) for r in right]:
        raise ValueError("flash changed the sample or training inputs")
    drift = {}
    for col, key in [(1, "loss"), (2, "gradient_norm")]:
        differences = [abs(float(a[col]) - float(b[col])) for a, b in zip(left, right)]
        if not all(math.isfinite(d) and d <= 1e-5 for d in differences):
            raise ValueError(f"flash {key} exceeded the absolute tolerance of 1e-5")
        drift[key] = max(differences)
    return drift


def benchmark(args, folder):
    def run(binary, *argv):
        cmd = list(map(str, [binary, *argv]))
        result = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=300)
        with (folder/"commands.jsonl").open("a") as log:
            print(json.dumps(dict(argv=cmd, code=result.returncode, stdout=result.stdout,
                                  stderr=result.stderr)), file=log)
        result.check_returncode()
        return result.stdout

    binaries = dict(baseline=args.baseline.resolve(), candidate=args.binary.resolve())
    report = dict(pin=PIN, host=platform.platform(), options=vars(args),
                  sha256={k: sha256(p.read_bytes()).hexdigest() for k, p in binaries.items()})
    base = binaries["baseline"]
    rng = random.Random(67)
    data, source = folder/"data", folder/"train.txt"
    with source.open("w", encoding="utf-8") as out:
        for _ in range(2048):
            print(" ".join("reč" + str(rng.randrange(3000)) for _ in range(rng.randrange(18, 76))), file=out)
    run(base, "prepare", "--input", source, "--output", data, "--sequence", args.sequence, "--vocab-size", 4096)
    report["corpus"] = run(base, "inspect", "--data", data)
    if not report["corpus"].startswith(f"vocabulary 4096 sequence {args.sequence} "):
        raise ValueError("unexpected prepared shape")
    train = ["train", "--data", data, "--batch", args.batch, "--width", args.width,
             "--heads", args.heads, "--layers", args.layers]
    if args.iterations > 1:
        train.extend(["--architecture", "looped-transformer", "--iterations", args.iterations])
    if not args.train_only:
        model = folder/"model"
        run(base, *train, "--run-dir", folder/"run", "--device", "cpu", "--workers", args.workers, "--max-steps", 2)
        run(base, "export", "--run-dir", folder/"run", "--output", model)
    for device in (["cpu", "metal"] if args.device == "both" else [args.device]):
        options = ["--device", device]
        if device == "cpu":
            options.extend(["--workers", args.workers])
        pairs = []
        reference = {}
        for i in range(args.pairs):
            pair = {}
            for tag in (list(binaries) if i % 2 == 0 else reversed(binaries)):
                binary = binaries[tag]
                flags = ["--device", "metal-flash"] if args.flash and tag == "candidate" else options
                log = run(binary, *train, *flags, "--max-steps", args.steps)
                metrics, trace = training(log, args.steps, args.warmup)
                ids = []
                if not args.train_only:
                    log = run(binary, "generate", "--model", model, *flags, "--prompt", "reč15 reč18",
                              "--temperature", 0.8, "--top-k", 20, "--top-p", 0.9, "--seed", 42,
                              "--ignore-eos", "--max-new-tokens", args.tokens, "--repeat", args.repeats, "--timings")
                    times, ids = generation(log, args.tokens, args.repeats)
                    metrics.update(times)
                policy = tag if args.flash else "same"
                if reference.setdefault(policy, (trace, ids)) != (trace, ids):
                    raise ValueError(f"{device} pair {i+1} {tag} changed training metrics or sampled IDs")
                pair[tag] = metrics
            pairs.append(pair)
            print(device, i + 1, pair, flush=True)
            report[device] = dict(pairs=pairs, metrics=summarize(pairs))
            if args.flash:
                report[device]["max_absolute_error"] = flash_drift(reference["baseline"], reference["candidate"])
            (folder/"summary.json").write_text(json.dumps(report, default=str, indent=2) + "\n")
        print(device, report[device]["metrics"], flush=True)
        if args.flash:
            print("metal-flash max_absolute_error", report[device]["max_absolute_error"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True, help="previous checked release corpus binary")
    parser.add_argument("--binary", type=Path, default=ROOT/"examples/corpus/build/release/corpus")
    parser.add_argument("--device", choices=["cpu", "metal", "metal-flash", "both"], default="cpu",
                        help="run both builds on the same backend (both selects CPU and default Metal)")
    parser.add_argument("--train-only", action="store_true", help="skip the CPU export and generation benchmarks")
    parser.add_argument("--flash", action="store_true",
                        help="compare the metal baseline with metal-flash (1e-5 absolute loss and norm tolerance)")
    for name, value in dict(workers=4, batch=4, width=256, heads=4, layers=2, iterations=4,
                            sequence=256, steps=12, warmup=3, pairs=5, tokens=12, repeats=6).items():
        parser.add_argument("--" + name, type=int, default=value)
    args = parser.parse_args()
    if args.flash and args.device != "metal":
        parser.error("--flash requires --device metal")
    if (min(args.warmup, args.pairs, args.workers, args.batch, args.width, args.heads, args.layers,
            args.iterations, args.sequence) < 1 or args.steps <= args.warmup or args.width % args.heads
            or (not args.train_only and (args.tokens < 2 or args.repeats < 2)) or args.sequence * args.batch > 4096):
        parser.error("invalid shape, steps or warmup")
    folder = ROOT/"private/validation"/datetime.now(timezone.utc).strftime("balkan-%Y%m%dT%H%M%S.%fZ")
    folder.mkdir(parents=True)
    print(folder, flush=True)
    benchmark(args, folder)
