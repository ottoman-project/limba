"""Alternate physical Metal and eager PyTorch MPS runs of the packed decoder."""
import argparse
from collections import defaultdict
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import platform
from statistics import median
import subprocess

from toolchain import PIN, ROOT, digest, compiler


VJP = dict(embedding=1, cross_entropy=1, layer_norm=3, bias_gelu=2,
           hidden=3, up=3, down=3, vocab=2, causal256=3, stable256=3,
           packed256=3, packed512=3, packed1024=3, block=17)
FORWARD = ("residual", "squared_norm", "decode_hidden", "decode_up", "decode_down",
           "decode_vocab", "decode_kv", "mm_hidden", "mm_up", "mm_down", "mm_vocab",
           "mm_dx", "mm_dw", "mm_decode", "adamw")
MODELS = dict(eval256=2694144, train_shallow=2694144, train_loop=2694144,
              train_stable=2694144, train_dense=7432704, train_long=2759680)
REQUESTS = {("1", "false"): "greedy1", ("4", "false"): "greedy4", ("1", "true"): "sample1"}


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


def number(s):
    value = float(s)
    require(math.isfinite(value), s)
    return value


def case(name, reverse):
    return name + {"true": "+", "false": ""}[reverse]


def read(path):
    timings = defaultdict(list)
    checks = defaultdict(list)
    losses = defaultdict(list)
    parameters, tokens, device = {}, {}, None
    remaining = 0
    for line in path.read_text().splitlines():
        kind, *fields = line.split()
        require((kind == "id") == (remaining > 0), f"invalid token stream at {line}")
        if kind == "torch":
            device = " ".join(fields)
        elif kind == "time":
            name, reverse, ms = fields
            timings[case(name, reverse)].append(number(ms))
        elif kind == "check":
            name, reverse, size, *values = fields
            require(int(size) > 0 and len(values) == 7, line)
            checks[case(name, reverse)].append((int(size), list(map(number, values))))
        elif kind == "parameters":
            name, n = fields
            require(name not in parameters, line)
            parameters[name] = int(n)
        elif kind == "step":
            name, step, loss, ms = fields
            require(int(step) == len(losses[name]) + 1 and number(ms) > 0, line)
            losses[name].append(number(loss))
            if int(step) > 3:
                timings[name].append(number(ms))
        elif kind == "generate":
            batch, sampled, rep, first, total = fields
            name = REQUESTS[batch, sampled]
            first, total = number(first), number(total)
            run = name, int(rep)
            require(run not in tokens and 0 < first < total, line)
            tokens[run] = []
            remaining = 32 * int(batch)
            if int(rep) >= 2:
                timings[name + "_first"].append(first)
                timings[name + "_next"].append((total - first) / 31)
                # Preserve each observed request. Medians of its parts need
                # not come from the same repetition.
                timings[name + "_total"].append(total)
        elif kind == "id":
            token, = fields
            require(0 <= int(token) < 4096, line)
            tokens[run].append(int(token))
            remaining -= 1
        else:
            raise ValueError(line)
    require(parameters == MODELS and losses.keys() == MODELS.keys(), "missing or changed model")
    require(all(len(v) == 12 for v in losses.values()), "incomplete losses")
    requests = set(REQUESTS.values())
    require(not remaining and tokens.keys() == {(n, i) for n in requests for i in range(9)},
            "incomplete generation")
    expected = dict.fromkeys([*VJP, *FORWARD], 1)
    expected["adamw"] = 3
    expected.update({name + "+": count + 1 for name, count in VJP.items()})
    counts = dict.fromkeys([*expected, *MODELS], 9)
    counts.update({n + suffix: 7 for n in requests for suffix in ("_first", "_next", "_total")})
    expected.update({name: 1 for name in MODELS if name.startswith("train")})
    require({k: len(v) for k, v in checks.items()} == expected, "missing or extra tensor checks")
    require({k: len(v) for k, v in timings.items()} == counts, "missing or extra timings")
    require(all(min(v) > 0 for v in timings.values()), "nonpositive duration")
    return dict(ms={k: median(v) for k, v in timings.items()}, checks=checks, losses=losses,
                tokens=tokens, device=device)


def compare(limba, torch):
    require(torch["device"], "missing MPS identity")
    require(limba["tokens"] == torch["tokens"], "generated token mismatch")
    loss_error = 0
    for name in MODELS:
        for i, (a, b) in enumerate(zip(limba["losses"][name], torch["losses"][name]), 1):
            loss_error = max(loss_error, abs(a - b))
            require(abs(a - b) <= 1e-5, f"{name} step {i} loss {a} vs {b}")
    scaled_error = 0
    for name, outputs in limba["checks"].items():
        for i, ((n, actual), (m, reference)) in enumerate(zip(outputs, torch["checks"][name])):
            require(n == m, f"{name} output {i} size {n} vs {m}")
            for a, b in zip(actual, reference):
                error = abs(a - b) / (1 + abs(b))
                scaled_error = max(scaled_error, error)
                require(error <= 1e-5, f"{name} output {i} fingerprint {a} vs {b}")
    return dict(limba=limba["ms"], torch=torch["ms"], max_loss_error=loss_error,
                max_scaled_error=scaled_error, token_ids=sum(map(len, torch["tokens"].values())))


def summarize(pairs):
    metrics = {}
    for name in pairs[0]["limba"]:
        a = [p["limba"][name] for p in pairs]
        b = [p["torch"][name] for p in pairs]
        ratios = [x / y for x, y in zip(a, b)]
        metrics[name] = dict(limba_ms=median(a), torch_ms=median(b), ratio=median(ratios),
                             low=min(ratios), high=max(ratios), wins=sum(r < 1 for r in ratios))
    return metrics


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--binary", type=Path, default=ROOT / "benchmarks/decoder/build/release/limba_decoder")
    ap.add_argument("--torch-python", type=Path, default=ROOT / "build/torch-reference/bin/python")
    ap.add_argument("--pairs", type=int, default=5)
    args = ap.parse_args()
    if args.pairs < 1:
        ap.error("need at least one pair")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    out = ROOT / "private/validation" / ("balkan-torch-" + stamp)
    out.mkdir(parents=True)
    print(out, flush=True)
    commands = {"limba": [str(args.binary.resolve()), "--balkan"],
                "torch": [str(args.torch_python.absolute()), "-B", "-u", "scripts/torch_balkan.py"]}
    sources = [compiler(), args.binary, Path(__file__), *(ROOT / "scripts" / f for f in
               ("torch_balkan.py", "torch_reference.py", "check_generation_reference.py"))]
    hashes = {str(p): digest(p) for p in sources}
    pairs = []
    report = dict(pin=PIN, platform=platform.platform(), commands=commands, sha256=hashes, pairs=pairs)
    for i in range(args.pairs):
        order = ["limba", "torch"] if i % 2 == 0 else ["torch", "limba"]
        runs = {}
        for backend in order:
            print(i + 1, backend, flush=True)
            path = out / f"{i + 1}-{backend}.log"
            with path.open("w") as log, path.with_suffix(".err").open("w") as err:
                subprocess.run(commands[backend], cwd=ROOT, stdout=log, stderr=err, check=True, timeout=600)
            runs[backend] = read(path)
        result = compare(**runs)
        result["order"] = order
        pairs.append(result)
        require(report.setdefault("torch", runs["torch"]["device"]) == runs["torch"]["device"],
                "MPS device changed")
        require(all(digest(p) == hashes[str(p)] for p in sources), "benchmark changed during run")
        report["metrics"] = summarize(pairs)
        (out / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print("| Case | Limba ms | PyTorch ms | L/P | Range | Limba faster |")
    print("| --- | ---: | ---: | ---: | ---: | ---: |")
    for name, m in report["metrics"].items():
        print(f"| {name} | {m['limba_ms']:.3f} | {m['torch_ms']:.3f} | {m['ratio']:.2f}× "
              f"| {m['low']:.2f}–{m['high']:.2f} | {m['wins']}/{len(pairs)} |")


if __name__ == "__main__":
    main()
