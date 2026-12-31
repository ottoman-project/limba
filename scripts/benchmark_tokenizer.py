"""Measure release BPE fit and encoding on synthetic, repeatable inputs."""
import argparse
from datetime import datetime, timezone
import json
import platform
import random
import re
from statistics import median
import string
import subprocess

from toolchain import PIN, ROOT


def benchmark(root, rounds):
    def run(*args):
        command = ["/usr/bin/time", "-l", str(ROOT / "scripts/model"), "tokenizer", *map(str, args)]
        result = subprocess.run(command, text=True, cwd=ROOT, capture_output=True, timeout=240)
        with (root / "commands.jsonl").open("a") as log:
            print(json.dumps(dict(command=command, stdout=result.stdout, stderr=result.stderr)), file=log)
        result.check_returncode()
        rss = int(re.search(r"(\d+)\s+maximum resident set size", result.stderr)[1])
        return result.stdout, rss / 2**20

    rng = random.Random(71)
    alphabet = string.ascii_letters + string.digits + " :!_"

    def line():
        return "".join(rng.choices(alphabet, k=1023))

    train, held = root / "train.txt", root / "held.jsonl"
    train.write_text("".join(line() + "\n" for _ in range(512)) * 2)
    held.write_text("".join(json.dumps({"text": line()}) + "\n" for _ in range(256)))
    measurements = []
    for vocabulary in (32768, 65536, 131072):
        trials = []
        fingerprint = None
        for i in range(rounds + 1):
            path = root / f"bpe-{vocabulary}-{i}"
            log, train_rss = run("train", "--input", train, "--vocab-size", vocabulary, "--output", path)
            match = re.fullmatch(r"vocabulary (\d+) merges \d+ fingerprint (\d+) ms (\S+)\s*", log)
            assert int(match[1]) == vocabulary and fingerprint in (None, match[2])
            fingerprint = match[2]
            output, eval_rss = run("evaluate", "--tokenizer", path, "--input", held)
            report = json.loads(output)["results"][0]
            group = report["groups"][0]
            assert group["round_trips"] == group["targets"] == 256
            trials.append(dict(train_ms=float(match[3]), train_rss_mib=train_rss, eval_rss_mib=eval_rss,
                               encode_ms=group["encode_ms"], tokens_s=group["tokens_per_second"],
                               mib_s=group["bytes_per_second"] / 2**20))
        summary = {key: median(t[key] for t in trials[1:]) for key in trials[0]}
        print(vocabulary, summary, flush=True)
        measurements.append(dict(vocabulary=vocabulary, fingerprint=fingerprint, summary=summary,
                                 payload_bytes=report["payload_bytes"], warmup=trials[0], trials=trials[1:]))
    report = dict(yugo=PIN, host=platform.platform(), results=measurements)
    (root / "results.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, default=5)
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("positive round count required")
    root = ROOT / "private/validation" / datetime.now(timezone.utc).strftime("tokenizer-perf-%Y%m%dT%H%M%S.%fZ")
    root.mkdir(parents=True)
    print(root, flush=True)
    benchmark(root, args.rounds)
