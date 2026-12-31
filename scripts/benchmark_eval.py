"""Warmed end-to-end throughput of the release eval command, without token traces."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import statistics
import subprocess
import time

from toolchain import PIN, ROOT
from check_eval import SUITE, lines, verify_results


def measure(root, model, device, copies):
    rows = lines(SUITE)
    source = root / "suite.jsonl"
    with source.open("w") as out:
        for n in range(copies):
            for row in rows:
                print(json.dumps(dict(row, id=f"{n}-{row['id']}"), ensure_ascii=False), file=out)
    dest = root/device
    command = ["/usr/bin/time", "-l", ROOT/"scripts/model", "eval", "--model", model,
               "--device", device, "--batch", 1, "--sequence", 16, "--input", source,
               "--output", dest]
    if device == "cpu":
        command.extend(["--workers", 4])
    command = list(map(str, command))
    path = dest/"results.jsonl"
    stamps, counts = [], []
    with (root/f"{device}.log").open("w") as log:
        with subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=log) as process:
            while not path.exists() and process.poll() is None:
                time.sleep(0.001)
            with path.open("rb") as results:
                pending = b""
                for _ in range(copies):
                    count = 0
                    for _ in rows:
                        while b"\n" not in pending:
                            part = results.read(65536)
                            if part:
                                pending += part
                            elif process.poll() is not None:
                                raise RuntimeError("eval exited before writing a complete suite")
                            else:
                                time.sleep(0.001)
                        line, pending = pending.split(b"\n", 1)
                        count += sum(c["tokens"] for c in json.loads(line)["candidates"])
                    stamps.append(time.monotonic())
                    counts.append(count)
            assert process.wait(timeout=120) == 0
    meta = verify_results(dest, source)
    assert len(set(counts)) == 1 and meta["yugo"] == PIN
    rss = int(re.search(r"(\d+)\s+maximum resident set size", (root/f"{device}.log").read_text())[1])
    seconds = [b-a for a, b in zip(stamps, stamps[1:])]
    result = dict(command=command, scored_tokens=counts[0], seconds=seconds,
                  median_tokens_s=counts[0]/statistics.median(seconds), peak_rss_mib=rss/2**20)
    (root/f"{device}.json").write_text(json.dumps(result, indent=2))
    print(device, result, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=ROOT/"build/smollm2")
    parser.add_argument("--metal", action="store_true")
    parser.add_argument("--rounds", type=int, default=5)
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("positive round count required")
    root = ROOT/"private/validation"/datetime.now(timezone.utc).strftime("eval-perf-%Y%m%dT%H%M%S.%fZ")
    root.mkdir(parents=True)
    print(root, flush=True)
    for device in (["cpu", "metal"] if args.metal else ["cpu"]):
        measure(root, args.model, device, args.rounds + 1)
