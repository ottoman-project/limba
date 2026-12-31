"""End-to-end local generation checks for the corpus acceptance suite."""
import json
import re
import shutil
import struct

from check_eval import SUITE, lines, run_hashes, verify_results
from check_trainer import snapshot


def events(log):
    return [json.loads(line) for line in log.splitlines() if line.startswith("{")]


def verify_generation(run, output, stories, sft, metal):
    root = output/"generation"
    root.mkdir()
    prompts = ["A fox", "", "A red sun.\nПривет 猫 " * 3]
    sampling = ["--temperature", "0.78", "--top-p", "0.9", "--top-k", 25, "--seed", 78,
                "--max-new-tokens", 9]
    options = [item for flag, value in zip(sampling[::2], sampling[1::2])
               for item in ("--sample-" + flag[2:], value)]
    options += ["--sample-every", 2, "--sample-prompt", prompts[0], "--sample-prompt", prompts[-1]]

    def stream(*args):
        result = events(run("generate", "--stream", *args))
        assert result and result[-1]["finish_reason"] in ("length", "eos")
        return result

    for device in (["cpu", "metal"] if metal else ["cpu"]):
        sampled, control = root/f"sampled-{device}", root/f"control-{device}"
        args = ["train", "--data", stories, "--batch", 2, "--device", device, "--max-steps", 4,
                "--accumulate", 2, "--save-every", 3, "--keep-last", 4, "--eval-every", 3]
        normal = run(*args, "--run-dir", control, "--plan-only")
        plan = run(*args, "--run-dir", sampled, *options, "--plan-only")
        size = lambda log: int(re.search(r"planned_bytes (\d+)", log)[1])
        assert size(plan) - size(normal) == int(re.search(r"sampling_bytes (\d+)", plan)[1]) > 0
        assert not sampled.exists()
        run(*args, "--run-dir", control)
        part = run(*args, "--run-dir", sampled, *options, "--steps", 3)
        assert "sampling step 2 ms" in part and not snapshot(sampled, 2).exists()
        run("train", "--resume-latest", "--run-dir", sampled)
        before = run_hashes(sampled/"samples")
        run("train", "--resume-latest", "--run-dir", sampled)
        assert before == run_hashes(sampled/"samples") and len(before) == 2
        assert not (control/"samples").exists()
        assert snapshot(sampled, 4).read_bytes() == snapshot(control, 4).read_bytes()
        conf = json.loads((sampled/"config.json").read_text())
        assert conf["sample_prompts"] == [prompts[0], prompts[-1]] and conf["sampling"]["every"] == 2
        for step in (2, 4):
            records = lines(sampled/"samples"/f"step-{step:08}.jsonl")
            assert [row["prompt"] for row in records] == conf["sample_prompts"]
            assert all(r["step"] == step and r["sampling"] == conf["sampling"] for r in records)
        source = ["--run-dir", sampled]
        original = run_hashes(sampled)
        for row in records:
            result = stream(*source, "--prompt", row["prompt"], *sampling)
            assert row["tokens"] == [e["token"] for e in result]
            assert row["text"] == "".join(e["text"] for e in result)
            assert row["finish_reason"] == result[-1]["finish_reason"]

        model = root/f"bundle-{device}"
        run("export", *source, "--best", "--format", "limba", "--output", model)
        assert {p.name for p in model.iterdir()} == {"model.safetensors", "config.json", "tokenizer"}
        standalone = ["--model", model, "--device", device]
        expected = stream(*source, "--step", 3, "--prompt", prompts[0], *sampling)
        assert expected == stream(*standalone, "--prompt", prompts[0], *sampling, "--repeat", 2)
        assert expected == stream(*source, "--best", "--prompt", prompts[0], *sampling)
        assert run_hashes(sampled) == original
        dest = root/f"eval-{device}"
        run("eval", *standalone, "--input", SUITE, "--boundary", "separate", "--output", dest)
        verify_results(dest)
        if device == "metal":
            assert stream("--model", model, "--prompt", "A fox") == stream(*standalone, "--prompt", "A fox")

    bundle = (root/"bundle-cpu").rename(root/"moved")
    args = ["--model", bundle]
    parked = stories.rename(root/"parked")
    try:
        out = root/"completions.jsonl"
        batch = stream(*args, "--batch", 2, *sampling, "--output", out,
                       *(item for p in prompts for item in ["--prompt", p]))
        ordered = lines(out)
        assert [r["index"] for r in ordered] == list(range(len(prompts)))
        for i, prompt in enumerate(prompts):
            single = stream(*args, "--prompt", prompt, *sampling)
            assert [dict(e, index=0) for e in batch if e["index"] == i] == single
            assert ordered[i]["tokens"] == [e["token"] for e in single]
            assert [e["position"] for e in single] == list(range(len(single)))
            assert all(e["finish_reason"] is None for e in single[:-1])
        assert stream(*args, "--prompt", "", "--ignore-eos", "--max-new-tokens", 20) == stream(
            *args, "--temperature", 1, "--top-k", 1, "--ignore-eos", "--max-new-tokens", 20)
        assert stream(*args, "--seed", 81, "--temperature", 1) != stream(*args, "--seed", 82, "--temperature", 1)
        prepared = root/"prepared"
        run("prepare", "--input", SUITE, "--format", "text", "--tokenizer-from-model", bundle, "--output", prepared)
        assert (prepared/"tokenizer").read_bytes() == (bundle/"tokenizer").read_bytes()
    finally:
        parked.rename(stories)

    for corpus in (stories, sft):
        ckpt = output/f"{corpus.name}-cpu.ckpt"
        old = ["--data", corpus, "--checkpoint", ckpt, "--checkpoint-batch", 2]
        exported = root/f"file-{corpus.name}"
        run("export", *old, "--output", exported)
        actual = stream(*old, "--prompt", "fox", *sampling)
        assert actual == stream("--model", exported, "--prompt", "fox", *sampling)
        run("generate", *old, "--checkpoint-seed", 1, reject=True)
        run("generate", *old, "--model", exported, reject=True)
        if corpus == sft:
            path = root/"bytes"
            trace = stream(*old, "--output", path, "--max-new-tokens", 32, "--ignore-eos")
            assert path.read_bytes() == bytes(e["token"] for e in trace if e["token"] != 257)
            assert "".join(e["text"] for e in trace) == path.read_bytes().decode(errors="replace")

    assert struct.unpack_from("<Q", (bundle/"tokenizer").read_bytes(), 8)[0] > 256
    for option in (["--top-p", 0], ["--temperature", -1], ["--top-k", 100000], ["--step", 3],
                   ["--max-new-tokens", 0], ["--adapter", bundle], ["--batch", 0]):
        run("generate", *args, *option, reject=True)
    for selection in (["--step", 2], ["--step", 4, "--best"]):
        run("generate", "--run-dir", root/"control-cpu", *selection, reject=True)
    run("train", "--data", stories, "--sample-every", 1, reject=True)
    run("train", "--data", stories, "--run-dir", root/"bad", "--sample-prompt", "abc", reject=True)
    for name in ("config.json", "tokenizer", "model.safetensors"):
        dest = root/f"broken-{name}"
        shutil.copytree(bundle, dest)
        file = dest/name
        if name == "config.json":
            file.write_text(json.dumps(dict(json.loads(file.read_text()), heads=1)))
        else:
            buf = bytearray(file.read_bytes())
            buf[-1] ^= 1
            file.write_bytes(buf)
        run("generate", "--model", dest, reject=True)
    print("  local BPE and byte generation, streaming, interval samples and standalone export passed", flush=True)
