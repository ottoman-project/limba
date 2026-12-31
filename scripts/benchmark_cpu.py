"""CPU-only comparisons. Uses the decoder benchmark's 8 warm-up and 32 timed updates."""
import argparse
import hashlib
import json
from pathlib import Path
import platform
from statistics import median

from benchmark import BIN, ROOT, LOG, execute, measure
from toolchain import compiler


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, help="a saved pre-change release decoder")
    parser.add_argument("--pre-fma", action="store_true",
                        help="compare to a portable CPU build from before fused multiply-add (atol 1e-5)")
    parser.add_argument("--baseline-accelerate", action="store_true",
                        help="also compare Accelerate against --accelerate in the saved binary")
    parser.add_argument("--accelerate", action="store_true", help="include Apple Accelerate products")
    parser.add_argument("--torch-python", type=Path, help="Python with torch and numpy installed")
    pool = parser.add_mutually_exclusive_group()
    pool.add_argument("--serial", action="store_true", help="one Yugo worker instead of four")
    pool.add_argument("--workers", type=int, default=4, help="Yugo workers and PyTorch CPU threads (1-64)")
    args = parser.parse_args()
    if args.pre_fma and not args.baseline:
        parser.error("--pre-fma requires --baseline")
    if args.baseline_accelerate and not (args.baseline and args.accelerate):
        parser.error("--baseline-accelerate requires --baseline and --accelerate")
    workers = 1 if args.serial else args.workers
    if not 1 <= workers <= 64:
        parser.error("--workers must be between 1 and 64")
    device = {1: ["--cpu"], 4: ["--parallel"]}.get(workers, ["--workers", str(workers)])
    flags = ["--benchmark", *device]
    names = []
    if args.baseline:
        if not args.baseline.is_file() or args.baseline.resolve() == BIN.resolve():
            parser.error("--baseline must be a separate executable")
        names.append(("baseline", [args.baseline.resolve(), *flags]))
    names.append(("portable", [BIN, *flags]))
    if args.baseline_accelerate:
        names.append(("baseline_accelerate", [args.baseline.resolve(), *flags, "--accelerate"]))
    if args.accelerate:
        names.append(("accelerate", [BIN, *flags, "--accelerate"]))
    if args.torch_python:
        names.append(("torch", [args.torch_python, "-B", "scripts/torch_reference.py", "--device", "cpu",
                                "--threads", str(workers)]))

    LOG.mkdir(parents=True)
    print(LOG, flush=True)
    execute("build", [compiler(), "build", "--release", "--frozen", "decoder"])
    summary = dict(host=platform.platform(), revision=(ROOT / "scripts/revision").read_text().strip(),
                   yugo_workers=workers, binary=digest(BIN), runs=[])
    if args.baseline:
        summary["baseline_binary"] = digest(args.baseline)
        summary["baseline_loss_check"] = "absolute 1e-5" if args.pre_fma else "exact"
    for i in range(5):
        run = {}
        traces = {}
        for name, argv in (names if i % 2 == 0 else reversed(names)):
            numbers, traces[name] = measure(f"{name}-{i}", [], argv)
            run[name] = numbers
        if args.baseline and not args.pre_fma and traces["baseline"] != traces["portable"]:
            raise ValueError("portable loss trace differs from the saved baseline")
        if args.baseline_accelerate and traces["baseline_accelerate"] != traces["accelerate"]:
            raise ValueError("Accelerate loss trace differs from the saved baseline")
        for name in traces:
            delta = max(abs(float(x) - float(y)) for x, y in zip(traces[name], traces["portable"]))
            limit = 1e-5 if name == "baseline" else 1e-4
            if delta > limit:
                raise ValueError(f"{name} loss difference {delta} exceeds {limit}")
            run[name]["max_loss_difference"] = delta
        summary["runs"].append(run)
        print({k: v["median_ms"] for k, v in run.items()}, flush=True)

    for name, _ in names:
        runs = summary["runs"]
        stats = {key: median(r[name][key] for r in runs)
                 for key in ["median_ms", "p95_ms", "tokens_per_second"]}
        stats["max_loss_difference"] = max(r[name]["max_loss_difference"] for r in runs)
        if args.baseline and not name.startswith("baseline"):
            ref = "baseline_accelerate" if name == "accelerate" and args.baseline_accelerate else "baseline"
            stats["compared_to"] = ref
            ratios = [r[ref]["median_ms"] / r[name]["median_ms"] for r in runs]
            stats["median_speedup"] = median(ratios)
            stats["wins"] = sum(x > 1 for x in ratios)
        summary[name] = stats
        print(name, stats)
    (LOG / "summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
