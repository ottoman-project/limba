"""Time warmed local decoding and interval samples in the release executable."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import re
from statistics import median
import subprocess

from toolchain import PIN, ROOT


def measure(folder, device, context, rounds):
    def run(*args):
        cmd = list(map(str, ["/usr/bin/time", "-l", ROOT/"scripts/model", *args]))
        result = subprocess.run(cmd, text=True, cwd=ROOT, capture_output=True, timeout=240)
        with (folder/"commands.jsonl").open("a") as log:
            print(json.dumps(dict(command=cmd, stdout=result.stdout, stderr=result.stderr)), file=log)
        result.check_returncode()
        rss = int(re.search(r"(\d+)\s+maximum resident set size", result.stderr)[1])
        return result.stdout, rss

    folder.mkdir()
    data, run_dir, model = folder/"data", folder/"run", folder/"model"
    run("prepare", "--input", ROOT/"examples/corpus/fixtures/train.txt", "--sequence", context,
        "--separator", "<|endoftext|>", "--output", data)
    log, _ = run("train", "--data", data, "--device", device, "--run-dir", run_dir, "--batch", 1,
                 "--max-steps", rounds + 1, "--width", 64, "--heads", 1, "--layers", 2,
                 "--sample-every", 1, "--sample-prompt", "A fox", "--sample-max-new-tokens", 8)
    costs = [float(x) for x in re.findall(r"^sampling step \d+ ms (\S+)", log, re.M)][1:]
    steps = [float(x) for x in re.findall(r"^step \d+ loss .*? ms (\S+)", log, re.M)][1:]
    assert len(costs) == len(steps) == rounds
    lengths = [len(json.loads(path.read_text())["tokens"]) for path in sorted((run_dir/"samples").glob("*.jsonl"))][1:]
    train = dict(sample_ms=costs, sample_lengths=lengths, step_ms=steps)
    print(device, context, "training_ms", median(steps), "sampling_ms", median(costs),
          "sample_lengths", lengths, flush=True)
    run("export", "--run-dir", run_dir, "--output", model)
    results = []
    for batch in [1, 4]:
        log, rss = run("generate", "--model", model, "--device", device, "--repeat", rounds + 1,
                       "--ignore-eos", "--max-new-tokens", 16, "--batch", batch,
                       *(arg for p in ("A fox", "Hello", "Go", "Hi")[:batch] for arg in ("--prompt", p)))
        times = [float(x) for x in re.findall(r"^generation \d+ ms (\S+) tokens \d+", log, re.M)][1:]
        assert len(times) == rounds
        row = dict(batch=batch, ms=times, ms_per_step=median(times)/16, tokens_s=batch*16000/median(times),
                   peak_rss_mib=rss/2**20)
        print(device, context, row, flush=True)
        results.append(row)
    report = dict(device=device, context=context, yugo=PIN, training=train, generation=results)
    (folder/"results.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metal", action="store_true")
    parser.add_argument("--rounds", type=int, default=5)
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("positive round count required")
    root = ROOT/"private/validation"/datetime.now(timezone.utc).strftime("generation-perf-%Y%m%dT%H%M%S.%fZ")
    root.mkdir(parents=True)
    print(root, flush=True)
    for device in (["cpu", "metal"] if args.metal else ["cpu"]):
        for context in (16, 64):
            measure(root/f"{device}-{context}", device, context, args.rounds)
