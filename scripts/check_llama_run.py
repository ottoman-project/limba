"""Full-parameter SFT and exact restart. Use --stream to retain only one disk checkpoint."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
BINARY = ROOT / "examples/corpus/build/release/corpus"
PROMPT = "The capital of France is"


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=ROOT/"build/smollm2")
    parser.add_argument("--metal", action="store_true")
    parser.add_argument("--only-metal", action="store_true")
    parser.add_argument("--scratch", type=Path)
    parser.add_argument("--stream", action="store_true")
    parser.add_argument("--binary", type=Path, default=BINARY)
    args = parser.parse_args()
    root = ROOT/"private/validation"/datetime.now(timezone.utc).strftime("llama-%Y%m%dT%H%M%S.%fZ")
    root.mkdir()
    print(root, flush=True)
    fixtures = ROOT/"examples/corpus/fixtures"
    corpus = root/"sft"

    def run(name, *argv):
        cmd = [str(args.binary), *map(str, argv)]
        print(name, flush=True)
        proc = subprocess.run(["/usr/bin/time", "-lp", *cmd], stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, text=True, cwd=ROOT, timeout=1200)
        (root/(name+".log")).write_text(json.dumps(cmd)+"\n"+proc.stdout)
        if proc.returncode:
            raise RuntimeError(proc.stdout[:1200])
        return proc.stdout

    def stream(name, *argv):
        cmd = [str(args.binary), *map(str, argv), "--stream-final"]
        print(name, flush=True)
        with (root/(name+".log")).open("wb") as log, subprocess.Popen(
                ["/usr/bin/time", "-lp", *cmd], stdout=subprocess.PIPE, stderr=log, cwd=ROOT) as proc:
            log.write(json.dumps(cmd).encode()+b"\n")
            log.flush()
            lines = []
            for line in proc.stdout:
                lines.append(line)
                log.write(line)
                if line.startswith(b"archive_bytes "):
                    size = int(line.split()[1])
                    break
            else:
                raise RuntimeError(b"".join(lines))
            log.flush()
            hasher = hashlib.sha256()
            seen = 0
            while block := proc.stdout.read(1048576):
                hasher.update(block)
                seen += len(block)
            if proc.wait(timeout=1200) or seen != size:
                raise ValueError("streamed size mismatch")
        return hasher.hexdigest(), size, b"".join(lines).decode()

    run("prepare", "prepare", "--input", fixtures/"sft.jsonl", "--validation",
        fixtures/"sft-valid.jsonl", "--task", "sft", "--tokenizer-from-model", args.model,
        "--sequence", 32, "--output", corpus)
    result = {}
    devices = ["metal"] if args.only_metal else (["cpu", "metal"] if args.metal else ["cpu"])
    for device in devices:
        opts = ["train", "--device", device, "--model", args.model, "--batch", 1, "--data", corpus,
                "--lr", "0.00001", "--max-steps", 2, "--keep-last", 1, "--eval-every", 2]
        if device == "cpu":
            opts += ["--workers", 4]
        ckpt = Path("checkpoints/step-00000002.lmba")
        with tempfile.TemporaryDirectory(dir=args.scratch or root) as tmp:
            work = Path(tmp)/"run"
            exported = Path(tmp)/"export"
            if args.stream:
                expected, size, whole = stream(device+"-whole", *opts, "--export-final", exported)
            else:
                whole = run(device+"-whole", *opts, "--run-dir", work)
                expected, size = digest(work/ckpt), (work/ckpt).stat().st_size
                run(device+"-export", "export", "--run-dir", work, "--best", "--output", exported,
                    "--format", "huggingface", "--shard-bytes", 200000000)
            if "validation step 2" not in whole or "tokens 18 " not in whole or "nonfinite" in whole:
                raise ValueError(whole)
            scores = root/f"{device}.f32"
            run(device+"-reload", "logits", "--device", device, "--model", exported, "--prompt",
                PROMPT, "--output", scores)
            error = float(subprocess.check_output([sys.executable, "-B", "scripts/interop_reference.py",
                          exported, scores, PROMPT], cwd=ROOT, text=True, timeout=180))
            row = dict(archive_sha256=expected, bytes=size, max_abs=error, binary=digest(args.binary),
                       steps=list(map(float, re.findall(r"^step \d+ loss (\S+)", whole, re.M))),
                       resume=False)
            result[device] = row
            print(device, row, flush=True)
            (root/"summary.json").write_text(json.dumps(result, indent=2))
        with tempfile.TemporaryDirectory(dir=args.scratch or root) as tmp:
            required = size * (1 if args.stream else 2) + 400000000
            if shutil.disk_usage(tmp).free < required:
                raise RuntimeError(f"need {required} scratch bytes for restart")
            work = Path(tmp)/"split"
            run(device+"-first", *opts, "--run-dir", work, "--steps", 1)
            resume = ["train", "--run-dir", work, "--resume-latest"]
            if args.stream:
                actual, length, resumed = stream(device+"-resume", *resume)
                assert length == size
            else:
                resumed = run(device+"-resume", *resume)
                actual = digest(work/ckpt)
            summary = json.loads((work/"summary.json").read_text())
            if actual != expected or summary["step"] != (1 if args.stream else 2):
                raise ValueError(f"resume SHA256 {actual} != {expected} or modified state")
            if len(list((work/"checkpoints").glob("*.lmba"))) != 1:
                raise ValueError("retention")
            row["resume"] = True
            print(device, "exact resume", flush=True)
            (root/"summary.json").write_text(json.dumps(result, indent=2))
    if len(devices) == 2:
        import numpy as np
        np.testing.assert_allclose(result["cpu"]["steps"], result["metal"]["steps"], rtol=1e-3, atol=1e-3)


if __name__ == "__main__":
    main()
