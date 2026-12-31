"""Compare two checked release binaries with alternating, warmed measurements."""
import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import platform
import re
from statistics import median
import subprocess

from toolchain import PIN, ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", required=True, type=Path)
    parser.add_argument("--binary", type=Path, default=ROOT/"examples/corpus/build/release/corpus")
    parser.add_argument("--model", type=Path, help="Optional local Llama directory")
    parser.add_argument("--metal", action="store_true")
    parser.add_argument("--inspection", action="store_true", help="Time activation capture and compare the saved tensors")
    args = parser.parse_args()
    if args.inspection and not args.model:
        parser.error("--inspection requires --model")
    dest = ROOT / "private/validation" / datetime.now(timezone.utc).strftime("modules-perf-%Y%m%dT%H%M%S.%fZ")
    dest.mkdir()
    print(dest, flush=True)
    binaries = [args.baseline.resolve(), args.binary.resolve()]
    report = dict(host=platform.platform(), pin=PIN, binaries=[sha256(b.read_bytes()).hexdigest() for b in binaries],
                  results={})

    def run(index, *flags):
        cmd = list(map(str, [binaries[index], *flags]))
        result = subprocess.run(cmd, cwd=ROOT, capture_output=True, timeout=240, text=True)
        with (dest / "commands.jsonl").open("a") as log:
            print(json.dumps(dict(cmd=cmd, code=result.returncode, out=result.stdout, err=result.stderr)), file=log)
        result.check_returncode()
        return result.stdout

    data, text = dest / "data", dest / "input.txt"
    text.write_text("".join(f"Record {i:06d} ".ljust(127, chr(65+i % 26))+"\n" for i in range(1024)))
    run(1, "prepare", "--input", text, "--tokenizer", "bytes", "--sequence", 128, "--output", data)

    def local(index, device):
        output = run(index, "train", "--device", device, "--data", data, "--batch", 2, "--max-steps", 104)
        rows = re.findall(r"^step (\d+) loss (\S+) .*? ms (\S+)", output, re.M)
        assert len(rows) == 104
        return {"train": median(float(t) for _, _, t in rows[8:])}, [float(v) for _, v, _ in rows]

    def llama(index, device):
        output = run(index, "generate", "--model", args.model, "--device", device, "--prompt", " a"*64,
                     "--ignore-eos", "--max-new-tokens", 5, "--repeat", 7, "--workers", 4)
        values = {}
        for phase, warm in (("prefill", 1), ("decode", 4)):
            times = re.findall(fr"^{phase} \d+ ms (\S+)", output, re.M)
            assert len(times) == 7*warm
            values[phase] = median(map(float, times[warm:]))
        ids = re.findall(r"^generated (\d+)$", output, re.M)
        assert len(ids) == 5
        return values, ids

    def inspection(index, device):
        folder = dest / f"capture-{device}-{i}-{index}"
        workers = ["--workers", 4] if device == "cpu" else []
        output = run(index, "activations", "--device", device, "--model", args.model, "--prompt", " a"*16,
                     "--repeat", 7, "--output", folder, *workers)
        times = re.findall(r"^capture \d+ ms (\S+)", output, re.M)
        assert len(times) == 7
        digest = sha256((folder/"activations.safetensors").read_bytes()).hexdigest()
        return {"capture": median(map(float, times[1:]))}, digest

    trials = [local, llama] if args.model else [local]
    if args.inspection:
        trials.append(inspection)
    for device in (["cpu", "metal"] if args.metal else ["cpu"]):
        for trial in trials:
            pairs = []
            for i in range(5):
                pair = {j: trial(j, device) for j in (i % 2, 1-i % 2)}
                assert pair[0][1] == pair[1][1]
                pairs.append([pair[0][0], pair[1][0]])
            for name in pairs[0][0]:
                row = dict(before_ms=median(a[name] for a, b in pairs),
                           after_ms=median(b[name] for a, b in pairs),
                           ratio=median(b[name]/a[name] for a, b in pairs))
                print(device, name, row, flush=True)
                report["results"][device+"-"+name] = dict(**row, pairs=pairs)
            (dest/"summary.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
