"""Offline acceptance for the compiled corpus example, called from check.py."""
import json
import math
import re
import struct
import subprocess

from toolchain import ROOT
from check_trainer import verify_trainer
from check_eval import verify_eval
from check_generation import verify_generation
from check_modules import verify_modules
from check_experiments import verify_experiments
from check_tokenizer import verify_tokenizer

FIXTURES = ROOT / "examples/corpus/fixtures"


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def files(folder):
    return {f.relative_to(folder): f.read_bytes() for f in folder.rglob("*") if f.is_file()}


def byte_segments(folder, sequence):
    """Read v1 shard boundaries independently of the Yugo loader for the byte fixtures."""
    for shard in sorted(folder.glob("*.lmb")):
        data = shard.read_bytes()
        pos = 56
        while pos < len(data):
            length, = struct.unpack_from("<I", data, pos)
            pos += 4
            end = pos + length
            pairs = 0
            while pos < end:
                count, skip = struct.unpack_from("<HH", data, pos)
                pos += 4
                ids = struct.unpack_from(f"<{count + 1}H", data, pos)
                pos += 2 * (count + 1)
                pairs += count
                yield skip, ids
            require(pos == end and 0 < pairs <= sequence, "invalid packed window")
        require(pos == len(data), "invalid shard boundary")


def verify_corpus(binary, output, metal):
    output.mkdir(parents=True)

    def run(*args, reject=False):
        cmd = [str(binary), *map(str, args)]
        process = subprocess.run(cmd, cwd=ROOT, text=True, stdout=subprocess.PIPE,
                                 stderr=subprocess.STDOUT, timeout=180)
        with (output / "commands.log").open("a") as log:
            print(cmd, process.returncode, process.stdout, file=log)
        require(process.returncode == (1 if reject else 0), f"{cmd}\n{process.stdout}")
        return process.stdout

    train = FIXTURES / "train.txt"
    valid = FIXTURES / "valid.txt"
    common = ["--input", train, "--validation", valid, "--separator", "<|endoftext|>",
              "--sequence", 16, "--shard-bytes", 185]
    stories = output / "stories"
    duplicate = output / "duplicate"
    for folder in (stories, duplicate):
        run("prepare", *common, "--output", folder)
    require(files(stories) == files(duplicate), "non-reproducible prepared corpus")
    require(len(list((stories / "train").glob("*.lmb"))) > 1, "expected multiple shards")
    summary = run("inspect", "--data", stories, "--scan-epochs", 3)
    require("epoch 3 windows 5 tokens 66 supervised 66" in summary, summary)
    require("train documents 9" in summary and "validation documents 3" in summary
            and "A fox\nran." in summary, summary)

    sft = output / "sft"
    pairs = FIXTURES / "sft.jsonl"
    run("prepare", "--task", "sft", "--input", pairs, "--validation", FIXTURES / "sft-valid.jsonl",
        "--sequence", 16, "--tokenizer", "bytes", "--output", sft)
    summary = run("inspect", "--data", sft)
    require("train documents 9" in summary and "supervised 25 " in summary
            and "validation documents 2" in summary and "supervised 5 " in summary, summary)

    expected_pairs = []
    for line in pairs.read_text().splitlines():
        record = json.loads(line)
        prompt = record["prompt"].encode()
        expected_pairs.append((len(prompt), (256, *prompt, *record["completion"].encode(), 257)))
    require(list(byte_segments(sft / "train", 16)) == expected_pairs, "SFT prompt boundaries")

    for corpus in (stories, sft):
        traces = []
        for device in (["cpu", "metal"] if metal else ["cpu"]):
            opts = ["--data", corpus, "--batch", 2, "--device", device]
            base = output / f"{corpus.name}-{device}.ckpt"
            resumed = base.with_suffix(".resumed")
            whole = run("train", *opts, "--steps", 7, "--checkpoint", base)
            first = run("train", *opts, "--steps", 1, "--checkpoint", resumed)
            rest = run("train", *opts, "--steps", 6, "--resume", resumed, "--eval-every", 2)
            require(base.read_bytes() == resumed.read_bytes(), "resume or evaluation changed training")
            pattern = r"^step (\d+) loss (\S+) windows (\d+) supervised (\d+)"
            steps = re.findall(pattern, whole, re.M)
            require(len(steps) == 7 and steps == re.findall(pattern, first + rest, re.M), whole)
            eval_log = run("evaluate", *opts, "--checkpoint", base)
            require("validation step 7" in eval_log and "perplexity" in eval_log, eval_log)
            losses = [float(row[1]) for row in steps] + [float(re.search(r"loss (\S+)", eval_log)[1])]
            require(all(map(math.isfinite, losses)), "non-finite training or evaluation loss")
            traces.append(losses)
            run("train", *opts, "--resume", base, "--seed", 123, reject=True)
        if metal:
            require(max(abs(x-y) for x, y in zip(*traces)) < 1e-4, str(traces))

    transfer = output / "transfer"
    run("prepare", "--task", "sft", "--input", pairs, "--sequence", 16,
        "--tokenizer-from", stories, "--output", transfer)
    require((transfer/"tokenizer").read_bytes() == (stories/"tokenizer").read_bytes(), "transfer")
    for device in (["cpu", "metal"] if metal else ["cpu"]):
        arguments = ["--batch", 2, "--device", device, "--steps", 1]
        source = ["--source-data", stories, "--init-from", output/f"stories-{device}.ckpt"]
        result = run("train", "--data", transfer, *arguments, *source)
        scratch = run("train", "--data", transfer, *arguments)
        require("step 1 loss" in result and result.split(" windows")[0] != scratch.split(" windows")[0],
                "weights were not transferred")
        run("train", "--data", sft, *arguments, *source, reject=True)

    long = output / "long.txt"
    long.write_bytes((b"abcdefghijklmnop"*4096) + b"x\r\ny")
    raw = output / "raw"
    run("prepare", "--input", long, "--input", valid, "--sequence", 64, "--tokenizer", "bytes",
        "--output", raw)
    summary = run("inspect", "--data", raw)
    expected = 65540 + sum(len(line)+1 for line in valid.read_bytes().splitlines())
    require(f"tokens {expected} supervised {expected}" in summary, summary)
    expected_edges = []
    for record in long.read_bytes().splitlines() + valid.read_bytes().splitlines():
        ids = (256, *record, 257)
        expected_edges.extend(zip(ids, ids[1:]))
    observed_edges = []
    for skip, ids in byte_segments(raw / "train", 64):
        require(skip == 0, "unexpected pretraining prompt")
        observed_edges.extend(zip(ids, ids[1:]))
    require(expected_edges == observed_edges, "missing or duplicated long-document targets")
    bad = output / "bad"
    for i, contents in enumerate([b"", b"good\n\xff", b'{"text":2}', b'{"field":"x"}']):
        bad.write_bytes(contents)
        dest = output / f"bad-{i}"
        run("prepare", "--input", bad, "--format", "jsonl" if i > 1 else "text",
            "--output", dest, reject=True)
        require(not (dest/"manifest").exists(), "failed preparation published manifest")
    diagnostic = run("prepare", "--input", pairs, "--task", "sft", "--sequence", 3,
                     "--tokenizer", "bytes", "--output", output/"oversize", reject=True)
    require("line 1" in diagnostic and "required 6" in diagnostic, diagnostic)

    other = output / "other"
    run("prepare", "--input", train, "--separator", "<|endoftext|>", "--validation", long,
        "--sequence", 16, "--output", other)
    require((stories/"tokenizer").read_bytes() == (other/"tokenizer").read_bytes(), "BPE leakage")
    run("train", "--data", other, "--batch", 2, "--resume", output/"stories-cpu.ckpt", reject=True)
    records = output / "records.jsonl"
    records.write_text("".join('{"value":"story %d"}\n' % i for i in range(100)))
    for name in ("split-1", "split-2"):
        run("prepare", "--input", records, "--text-field", "value", "--tokenizer", "bytes",
            "--validation-fraction", "0.2", "--seed", 9, "--output", output/name)
    require(files(output/"split-1") == files(output/"split-2"), "unstable split")
    partitions = [{bytes(ids[1:-1]).decode() for _, ids in byte_segments(output/"split-1"/part, 256)}
                  for part in ("train", "validation")]
    require(not partitions[0].intersection(partitions[1]) and
            set.union(*partitions) == {f"story {i}" for i in range(100)}, "split correctness")
    for name in ("manifest", "tokenizer", "train/00000.lmb"):
        artifact = duplicate / name
        original = artifact.read_bytes()
        for changed in (original[:20], original[:-1] + bytes([original[-1] ^ 1])):
            artifact.write_bytes(changed)
            run("inspect", "--data", duplicate, reject=True)
        artifact.write_bytes(original)
    print("  corpus preparation, isolation, corruption, evaluation and exact resume passed", flush=True)
    verify_trainer(run, output, stories, sft, transfer, metal)
    verify_eval(run, output, metal)
    verify_generation(run, output, stories, sft, metal)
    verify_modules(run, output, stories, metal)
    verify_experiments(binary, run, output, stories, sft, metal)
    verify_tokenizer(run, output)
