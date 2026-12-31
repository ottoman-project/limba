"""Summarize raw Yugo and optional PyTorch tile logs in microseconds per product."""
import argparse
import collections
import math
import statistics
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--device", action="store_true", help="show GPU timestamps separately from host times")
modes = parser.add_mutually_exclusive_group()
modes.add_argument("--transpose", action="store_true", help="compare ordinary and transposed right tiles")
modes.add_argument("--edges", action="store_true", help="compare 32x32x32 with alternate tiles")
parser.add_argument("logs", nargs="+", type=Path)
args = parser.parse_args()
names = ["inline16", "inline32", "named32"]
if args.edges or args.transpose:
    names += ["narrow", "short", "large"]
if args.transpose:
    names += ["transposed32", "transposed64"]
torch_index = len(names)
if not args.device:
    names.append("torch")
tag = "device" if args.device else "variant"
samples = collections.defaultdict(lambda: collections.defaultdict(list))
for path in args.logs:
    for line in path.read_text().splitlines():
        fields = line.split()
        if fields[:1] == [tag]:
            index, fields = int(fields[1]), fields[2:]
        elif not args.device:
            index = torch_index
        else:
            continue
        if fields[:1] != ["gemm"]:
            continue
        _, m, k, n, _, count, _, us = fields
        value = float(us)
        if not math.isfinite(value) or value <= 0:
            parser.error(f"Invalid timing in {path}")
        samples[m, k, n, count][index].append(value)

if not samples:
    parser.error(f"No {tag} measurements found")
if args.transpose:
    print("M K N batch tile ordinary_us transposed_us ratio")
elif args.edges:
    print("M K N batch inline32 alternate us speedup" + ("" if args.device else " torch"))
else:
    print("M K N batch", *names)
measured = 0
for shape, runs in samples.items():
    if args.transpose:
        size = len(runs[1])
        if set(runs) != {1, 5, 6, 7} or size < 9 or size % 9 or any(len(a) != size for a in runs.values()):
            parser.error(f"Missing transpose samples for {shape}")
        for tile, normal, transposed in [(32, 1, 6), (64, 5, 7)]:
            base = statistics.median(runs[normal])
            alt = statistics.median(runs[transposed])
            print(*shape, tile, f"{base:.2f}", f"{alt:.2f}", f"{alt/base:.2f}")
        measured += 1
        continue
    if args.edges:
        if set(runs) == {torch_index}:
            continue
        others = set(runs) - {1, torch_index}
        if len(others) != 1 or 1 not in runs or not others <= {0, 3, 4, 5}:
            parser.error(f"Expected an edge probe for {shape}")
        other = others.pop()
        size = len(runs[1])
        if size < 9 or size % 9 or size != len(runs[other]):
            parser.error(f"Missing edge samples for {shape}")
        base, alt = statistics.median(runs[1]), statistics.median(runs[other])
        reference = []
        if not args.device:
            ref = runs.get(torch_index)
            reference.append(f"{statistics.median(ref):.2f}" if ref else "-")
        print(*shape, f"{base:.2f}", names[other], f"{alt:.2f}", f"{base/alt:.2f}", *reference)
        measured += 1
        continue
    if any(len(runs[i]) < 9 or len(runs[i]) % 9 for i in range(3)):
        parser.error("Missing or incomplete measurements")
    print(*shape, *(f"{statistics.median(runs[i]):.2f}" if runs[i] else "-" for i in range(len(names))))
if args.transpose and measured != 2:
    parser.error("Expected both transpose shapes")
if args.edges and measured != 8:
    parser.error("Expected all eight edge-probe shapes")
