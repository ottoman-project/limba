"""Compare all scored tokens to local Transformers and PEFT, including managed runs."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np
import torch

from toolchain import ROOT
from check_eval import SUITE, compare_step, lines, run_hashes, targets, verify_results
from check_interp import add_adapter
from interop_reference import load, miniature


@torch.no_grad()
def oracle(tok, model, suite, width, stride, separate=False):
    """Derive each target's left context independently. Use unpadded HF forwards."""
    expected = []
    for item in lines(suite):
        prompt = item.get("prompt", "")
        prefix = tok.encode(prompt, add_special_tokens=False)
        for i, target in enumerate(targets(item)):
            if separate:
                text = prefix + tok.encode(target, add_special_tokens=False)
            else:
                text = tok.encode(prompt + target, add_special_tokens=False)
                assert text[:len(prefix)] == prefix
            seq = [tok.bos_token_id, *text]
            start = -1
            for pos in range(len(prefix), len(text)):
                left = max(0, (pos - width) // stride + 1) * stride
                if left != start:
                    start = left
                    ids = torch.tensor([seq[left:min(len(text), left + width)]])
                    logits = model(ids, use_cache=False).logits[0]
                    logp = logits.double().log_softmax(dim=-1)
                expected.append((item["id"], i, pos - len(prefix), text[pos], float(logp[pos-left, text[pos]])))
    return expected


def compare(folder, step, reference, tol):
    actual = [r for r in lines(folder/"tokens.jsonl") if r["step"] == step]
    assert len(reference) == len(actual)
    assert [(r["id"], r["candidate"], r["position"], r["token"]) for r in actual] == [
        row[:4] for row in reference]
    x = np.array([r["logp"] for r in actual])
    y = np.array([r[-1] for r in reference])
    np.testing.assert_allclose(x, y, atol=tol, rtol=tol)
    error = float(np.max(abs(x-y)))
    print(folder.name, "step", step, "tokens", len(actual), "max logp error", error, flush=True)
    return error


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, default=ROOT/"examples/corpus/build/release/corpus")
    parser.add_argument("--model", type=Path, default=ROOT/"build/smollm2")
    parser.add_argument("--metal", action="store_true")
    parser.add_argument("--real", action="store_true")
    parser.add_argument("--lora", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    root = ROOT/"private/validation"/datetime.now(timezone.utc).strftime("eval-%Y%m%dT%H%M%S.%fZ")
    root.mkdir(parents=True)
    print(root, flush=True)
    devices = ["cpu", "metal"] if args.metal else ["cpu"]

    def run(*argv, reject=False):
        cmd = list(map(str, [args.binary, *argv]))
        p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=300)
        with (root/"commands.jsonl").open("a") as log:
            print(json.dumps(dict(cmd=cmd, code=p.returncode, out=p.stdout, err=p.stderr)), file=log)
        assert p.returncode == int(reject), (cmd, p.stdout, p.stderr)
        return p.stderr

    with tempfile.TemporaryDirectory(dir=root) as tmp:
        work = Path(tmp)
        tiny = work/"miniature"
        miniature(tiny, args.model, False)
        data = work/"sft"
        run("prepare", "--task", "sft", "--input", SUITE.parent/"sft.jsonl",
            "--tokenizer-from-model", tiny, "--sequence", 16, "--output", data)
        ambiguous = root/"boundary.jsonl"
        ambiguous.write_text(json.dumps(dict(id='a"\n', task="continuation", prompt="The capital is ",
                                             continuation="Paris", category="A\tB")) + "\n")
        options = ["eval", "--model", tiny, "--input", ambiguous, "--output", root/"separate", "--tokens"]
        assert "line 1" in run(*options, reject=True)
        run(*options, "--boundary", "separate")
        assert verify_results(root/"separate", ambiguous)["boundary"] == "separate"
        tok, model = load(tiny)
        compare(root/"separate", 0, oracle(tok, model, ambiguous, 128, 64, True), 1e-4)
        for invalid in (["--stride", 129], ["--sequence", 1025], ["--batch", 0], ["--best"]):
            run("eval", "--model", tiny, "--input", SUITE, "--output", root/"invalid", *invalid, reject=True)
        for src in ([tiny, args.model] if args.real else [tiny]):
            real = src == args.model
            tol = 1e-3 if real else 1e-4
            tok, model = load(src)
            for lora in ([False, True] if args.lora else [False]):
                name = ("smol" if real else "tiny") + ("-lora" if lora else "-full")
                flags = []
                if lora:
                    initial = work/name
                    model = add_adapter(model, initial)
                    flags = ["--adapter", initial]
                expected = oracle(tok, model, SUITE, 16, 7)
                for device in devices:
                    dest = root/f"{name}-{device}"
                    run("eval", "--input", SUITE, "--model", src, *flags, "--device", device,
                        "--sequence", 16, "--stride", 7, "--batch", 2, "--tokens", "--output", dest)
                    meta = verify_results(dest)
                    assert bool(meta["adapter_id"]) == lora and meta["steps"] == [0]
                    compare(dest, 0, expected, tol)
                    if real:
                        continue
                    train = work/f"run-{name}-{device}"
                    run("train", "--data", data, "--model", src, *flags, "--device", device, "--batch", 2,
                        "--lr", 0.001, "--max-steps", 2, "--steps", 1, "--save-every", 1, "--run-dir", train)
                    references = []
                    for step in (1, 2):
                        if step == 2:
                            run("train", "--run-dir", train, "--resume-latest")
                        export = work/f"export-{name}-{device}-{step}"
                        run("export", "--run-dir", train, "--output", export,
                            "--format", "peft" if lora else "huggingface")
                        if lora:
                            from peft import PeftModel
                            _, base = load(src)
                            updated = PeftModel.from_pretrained(base, export, local_files_only=True).eval()
                        else:
                            _, updated = load(export)
                        references.append(oracle(tok, updated, SUITE, 16, 8))
                    before = run_hashes(train)
                    sweep = root/f"sweep-{name}-{device}"
                    opts = ["eval", "--input", SUITE, "--run-dir", train, "--tokens"]
                    run(*opts, "--all-checkpoints", "--output", sweep)
                    assert verify_results(sweep)["steps"] == [1, 2]
                    for step, ref in enumerate(references, 1):
                        single = root/f"single-{name}-{device}-{step}"
                        run(*opts, "--step", step, "--output", single)
                        compare_step(sweep, single, step)
                        compare(sweep, step, ref, tol)
                    assert before == run_hashes(train)
    print("All evaluation references passed.", flush=True)


if __name__ == "__main__":
    main()
