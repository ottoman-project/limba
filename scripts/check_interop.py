"""Local, opt-in Transformers oracle. No hub access or remote code."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import shutil
import struct
import subprocess
import tempfile

import numpy as np
import torch

from interop_reference import load, miniature

ROOT = Path(__file__).resolve().parents[1]
PROMPT = "The capital of France is"
TEXT = "  It's  123.45\n\n\tZürich — 你好! Привет ١٢٣ 🐈 e\u0301 <|endoftext|><|im_start|>   "


def targets(folder):
    for shard in sorted((folder / "train").glob("*.lmb")):
        data = shard.read_bytes()
        assert data.startswith(b"SHARD\x02")
        pos = 56
        while pos < len(data):
            end = pos + 4 + struct.unpack_from("<I", data, pos)[0]
            pos += 4
            while pos < end:
                n, skip = struct.unpack_from("<HH", data, pos)
                seq = struct.unpack_from(f"<{n+1}I", data, pos+4)
                yield torch.tensor([seq]), skip
                pos += 4 + (n + 1)*4
            assert pos == end


def gradient(m, corpus):
    m.zero_grad()
    losses = []
    for ids, skip in targets(corpus):
        scores = m(ids[:, :-1]).logits[0]
        losses.append(torch.nn.functional.cross_entropy(scores[skip:], ids[0, skip+1:], reduction="none"))
    loss = torch.cat(losses).mean()
    loss.backward()
    norm = sum(x.grad.double().square().sum() for x in m.parameters()).sqrt()
    m.zero_grad()
    return [loss.item(), norm.item()]


@torch.no_grad()
def completions(tokenizer, model, prompts, steps):
    """Independent unpadded forwards for every stream, including the empty prompt."""
    results = []
    for prompt in prompts:
        prefix = tokenizer.encode(prompt) or [tokenizer.bos_token_id]
        sequence = torch.tensor([prefix])
        for _ in range(steps):
            token = model(sequence).logits[:, -1].argmax(dim=-1, keepdim=True)
            sequence = torch.cat((sequence, token), dim=1)
        results.append(sequence[0, len(prefix):].tolist())
    return results


def batch_result(run, options, prompts, steps, *flags, output=None, schedule=None):
    args = [item for prompt in prompts for item in ("--prompt", prompt)]
    target = ["--output", output] if output else []
    out = run("generate", *options, *args, "--max-new-tokens", steps, *flags, *target)
    records = [line for line in out.split("\n") if line.startswith("{")]
    if output:
        assert output.read_text() == "".join(line+"\n" for line in records)
    rows = [json.loads(line) for line in records]
    assert [r["index"] for r in rows] == list(range(len(prompts))), out
    assert all(r["text"] is None or isinstance(r["text"], str) for r in rows)
    width = len(prompts)
    if "--batch" in flags:
        width = min(width, int(flags[flags.index("--batch") + 1]))
        repeats = int(flags[flags.index("--repeat") + 1]) if "--repeat" in flags else 1
        stats = re.findall(r"^continuous (\d+) ms \S+ requests (\d+) prefills (\d+) "
                           r"steps (\d+) refills (\d+)$", out, re.M)
        assert len(stats) == repeats, out
        for i, values in enumerate(stats):
            rep, n, pre, decode, refills = map(int, values)
            assert rep == i and n == len(prompts)
            if schedule is not None:
                assert (pre, decode, refills) == schedule, out
    assert f"batch {width} prompt_rows " in out
    if "--no-cache" not in flags:
        params = int(re.search(r"parameters (\d+)", out)[1])
        assert f"shared_weight_bytes {4 * params}\n" in out and out.count("cache_bytes ") == 1
    return [r["tokens"] for r in rows]


def stream_result(run, tokenizer, options, prompts, expected, steps, *flags, eos=None, output=None):
    """Check every stdout record, including interleaved completion boundaries."""
    args = [item for prompt in prompts for item in ("--prompt", prompt)]
    target = ["--output", output] if output else []
    out = run("generate", *options, *args, "--stream", "--max-new-tokens", steps, *flags, *target)
    assert out.endswith("\n")
    events = [json.loads(line) for line in out[:-1].split("\n")]
    assert len(events) == sum(map(len, expected))
    assert all(0 <= event["index"] < len(prompts) for event in events)
    stop = tokenizer.eos_token_id if eos is None else eos
    for i, ids in enumerate(expected):
        row = [event for event in events if event["index"] == i]
        assert [e["position"] for e in row] == list(range(len(ids)))
        assert [e["token"] for e in row] == ids
        reason = "eos" if ids[-1] == stop and "--ignore-eos" not in flags else "length"
        assert reason == "eos" or len(ids) == steps
        assert [e["finish_reason"] for e in row] == [None] * (len(ids) - 1) + [reason]
        decoded = tokenizer.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        assert "".join(e["text"] for e in row) == decoded, (row, decoded)
    return events


@torch.no_grad()
def byte_fixture(folder, src, tokenizer, model):
    """Force a split scalar, JSON escapes, a truncated scalar and special EOS."""
    prefix = tokenizer.encode("Hello")
    ids = [tokenizer.convert_tokens_to_ids(c) for c in 'ðŁĲĪĊ"\\âĤ'] + [tokenizer.eos_token_id]
    assert len(prefix) == 1 and tokenizer.decode(ids, skip_special_tokens=True) == '🐈\n"\\�'
    for param in model.parameters():
        param.zero_()
    model.model.norm.weight.fill_(1)
    for i, (previous, token) in enumerate(zip(prefix + ids, ids)):
        model.model.embed_tokens.weight[previous, i] = 1
        model.lm_head.weight[token, i] = 1
    assert completions(tokenizer, model, ["Hello"], len(ids)) == [ids]
    model.save_pretrained(folder)
    for file in ["tokenizer.json", "tokenizer_config.json"]:
        shutil.copyfile(src/file, folder/file)
    return ids


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, default=ROOT / "examples/corpus/build/release/corpus")
    parser.add_argument("--model", type=Path, default=ROOT / "build/smollm2")
    parser.add_argument("--metal", action="store_true")
    parser.add_argument("--real", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    root = ROOT / "private/validation" / datetime.now(timezone.utc).strftime("interop-%Y%m%dT%H%M%S.%fZ")
    root.mkdir()
    print(root, flush=True)
    log = root / "commands.jsonl"

    def run(*argv, bad=False):
        cmd = list(map(str, [args.binary, *argv]))
        result = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=300)
        with log.open("a") as f:
            print(json.dumps(dict(cmd=cmd, code=result.returncode, out=result.stdout, err=result.stderr)), file=f)
        if (result.returncode != 0) != bad or result.returncode < 0:
            raise ValueError((cmd, result.stdout, result.stderr))
        return result.stdout

    def integers(out, key):
        return list(map(int, re.findall(r"^" + key + r" (\d+)$", out, re.M)))

    devices = ["cpu", "metal"] if args.metal else ["cpu"]
    fixtures = ROOT / "examples/corpus/fixtures"
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        base = Path(tmp)
        corpus = base / "sft"
        run("prepare", "--input", fixtures/"sft.jsonl", "--validation", fixtures/"sft-valid.jsonl",
            "--task", "sft", "--tokenizer-from-model", args.model, "--sequence", 32, "--output", corpus)
        for name in ["tied", "untied"] + (["real"] if args.real else []):
            real = name == "real"
            tol = 1e-3 if real else 1e-4
            src = args.model if real else base/name
            if not real:
                miniature(src, args.model, name == "tied")
            tokenizer, model = load(src)
            ids = tokenizer(PROMPT, return_tensors="pt").input_ids
            out = run("inspect", "--model", src, "--prompt", TEXT)
            assert integers(out, "token") == tokenizer.encode(TEXT), (integers(out, "token"), tokenizer.encode(TEXT))
            with torch.no_grad():
                expected = model(ids).logits[0].numpy()
                seq = ids
                for _ in range(5):
                    seq = torch.cat((seq, model(seq).logits[:, -1].argmax(dim=-1, keepdim=True)), dim=1)
                greedy = seq[0, ids.size(1):].tolist()
            prompts = [PROMPT, "Hello", "", "The capital of Japan is", PROMPT]
            expected_batch = completions(tokenizer, model, prompts, 4)
            if real:
                prompt = " a b c d"*32
                long_ids = tokenizer(prompt, return_tensors="pt").input_ids
                assert long_ids.shape == (1, 128)
                with torch.no_grad():
                    long_scores = model(long_ids).logits[0].numpy()
                    tokens = long_ids
                    for _ in range(3):
                        nxt = model(tokens).logits[:, -1].argmax(dim=-1, keepdim=True)
                        tokens = torch.cat((tokens, nxt), dim=1)
                    completion = tokens[0, 128:].tolist()
                for device in devices:
                    common = ["--model", src, "--device", device]
                    if device == "cpu":
                        common += ["--workers", 4]
                    long_opts = [*common, "--prompt", prompt]
                    result = run("generate", *long_opts, "--max-new-tokens", 3, "--ignore-eos")
                    assert integers(result, "generated") == completion, (completion, result)
                    pair = batch_result(run, common, [prompt, PROMPT], 3, "--ignore-eos")
                    assert pair == [completion, greedy[:3]], pair
                    output = base/f"long-{device}.f32"
                    run("logits", *long_opts, "--output", output)
                    actual = np.fromfile(output, dtype="<f4").reshape(long_scores.shape)
                    np.testing.assert_allclose(actual, long_scores, atol=tol, rtol=tol)
                    print("128 tokens", device, "max abs", float(abs(actual-long_scores).max()), flush=True)
            if not real:
                dest = base/(name+"-export")
                run("export", "--model", src, "--output", dest, "--format", "huggingface")
                tok, exported = load(dest)
                assert tok.encode(TEXT) == tokenizer.encode(TEXT)
                for key, value in model.state_dict().items():
                    assert torch.equal(value, exported.state_dict()[key]), key
                grad = gradient(model, corpus)
                print(name, "reference loss and gradient norm", grad, flush=True)
            for device in devices:
                common = ["--model", src, "--device", device]
                if real and device == "cpu":
                    common.extend(["--workers", 4])
                for extra in [[], ["--no-cache"]]:
                    target = base/f"{name}-{device}-batch-{len(extra)}.jsonl"
                    actual = batch_result(run, common, prompts, 4, "--ignore-eos", "--repeat", 2,
                                          *extra, output=target)
                    assert actual == expected_batch, (actual, expected_batch)
                target = base/f"{name}-{device}-queue.jsonl"
                queued = batch_result(run, common, prompts, 4, "--ignore-eos", "--repeat", 2,
                                      "--batch", 2, output=target, schedule=(3, 9, 0))
                assert queued == expected_batch, (queued, expected_batch)
                streamed = base/f"{name}-{device}-stream.jsonl"
                stream_result(run, tokenizer, common, prompts, expected_batch, 4, "--ignore-eos",
                              "--batch", 2, "--repeat", 2, output=streamed)
                assert streamed.read_bytes() == target.read_bytes()
                print(name, device, "fixed and continuous batches matched Transformers", flush=True)
                opts = [*common, "--prompt", PROMPT]
                for mode in ([[]] if real else [[], ["--reference"]]):
                    dest = base/f"{device}-{name}-{len(mode)}.f32"
                    run("logits", *opts, *mode, "--output", dest)
                    logits = np.fromfile(dest, dtype="<f4").reshape(expected.shape)
                    np.testing.assert_allclose(logits, expected, atol=tol, rtol=tol)
                    print(name, device, mode or "fused", "max abs", float(abs(logits-expected).max()), flush=True)
                for mode in [[], ["--no-cache"]]:
                    result = run("generate", *opts, *mode, "--max-new-tokens", 5, "--ignore-eos")
                    assert integers(result, "generated") == greedy, (greedy, result)
                if real:
                    continue
                sample = ["--max-new-tokens", 4, "--temperature", 0.7, "--top-p", 0.9, "--top-k", 10, "--seed", 234]
                assert integers(run("generate", *opts, *sample), "generated") == integers(
                    run("generate", *opts, *sample, "--no-cache"), "generated")
                sampled = [integers(run("generate", *common, "--prompt", text, *sample), "generated")
                           for text in prompts[:2]]
                assert batch_result(run, common, prompts[:2], 4, *sample[2:]) == sampled
                for mode in [[], ["--no-cache"]]:
                    stream_result(run, tokenizer, common, prompts[:2], sampled, 4, *sample[2:], *mode)
                assert batch_result(run, common, prompts[:2][::-1], 4, *sample[2:],
                                    "--no-cache") == sampled[::-1]
                for width in (1, 2, 8):
                    assert batch_result(run, common, prompts[:2] * 2, 4, *sample[2:],
                                        "--batch", width, "--repeat", 2) == sampled * 2
                job = ["train", "--device", device, "--model", src, "--batch", 2, "--data", corpus,
                       "--lr", "0.00001", "--max-steps", 2, "--eval-every", 2, "--keep-last", 1]
                def losses(text):
                    return np.array(re.findall(r"^step \d+ loss (\S+) lr \S+ gradient_norm (\S+)", text, re.M), float)
                full = base/f"{name}-{device}-full"
                result = losses(run(*job, "--run-dir", full))
                np.testing.assert_allclose(result[0], grad, atol=tol, rtol=tol)
                np.testing.assert_allclose(losses(run(*job, "--recompute")), result, atol=tol, rtol=tol)
                trained = base/f"{name}-{device}-trained"
                run("export", "--run-dir", full, "--best", "--format", "huggingface",
                    "--output", trained, "--shard-bytes", 2000000)
                _, updated = load(trained)
                assert not torch.equal(model.model.embed_tokens.weight, updated.model.embed_tokens.weight)
                split = base/f"{name}-{device}-split"
                run(*job, "--run-dir", split, "--steps", 1)
                run("train", "--run-dir", split, "--resume-latest")
                ckpt = Path("checkpoints/step-00000002.lmba")
                archive = (split/ckpt).read_bytes()
                assert archive == (full/ckpt).read_bytes()
                assert sorted((split/"checkpoints").glob("*.lmba")) == [split/ckpt]
                (split/ckpt).write_bytes(archive[:-1]+bytes([archive[-1]^1]))
                run("evaluate", "--run-dir", split, bad=True)
                print(name, device, "resume sha256", hashlib.sha256(archive).hexdigest(), flush=True)
            if name == "untied":
                early = base/"early"
                shutil.copytree(src, early)
                eos = expected_batch[0][0]
                assert eos not in expected_batch[1]
                for file, key, value in [("config.json", "eos_token_id", eos),
                                         ("tokenizer_config.json", "eos_token", tokenizer.decode([eos]))]:
                    path = early/file
                    doc = json.loads(path.read_text())
                    doc[key] = value
                    path.write_text(json.dumps(doc, ensure_ascii=False))
                for device in devices:
                    common = ["--model", early, "--device", device]
                    for mode in [[], ["--no-cache"]]:
                        assert batch_result(run, common, prompts[:2], 4, *mode) == [[eos], expected_batch[1]]
                    assert batch_result(run, common, prompts[:2], 4, "--ignore-eos") == expected_batch[:2]
                    assert len(tokenizer.encode(PROMPT)) == 5 and len(tokenizer.encode("Hello")) == 1
                    mixed = batch_result(run, common, prompts[:2] * 2, 4, "--batch", 2,
                                         "--repeat", 2, schedule=(1, 7, 2))
                    assert mixed == [[eos], expected_batch[1]] * 2, mixed
                    events = stream_result(run, tokenizer, common, prompts[:2] * 2, mixed, 4,
                                           "--batch", 2, "--repeat", 2, eos=eos)
                    assert [e["index"] for e in events] == [0, 1, 1, 1, 1, 3, 2, 3, 3, 3]
                byte_model = base/"byte-model"
                sequence = byte_fixture(byte_model, src, tokenizer, model)
                for device in devices:
                    common = ["--model", byte_model, "--device", device]
                    output = base/f"bytes-{device}.txt"
                    events = stream_result(run, tokenizer, common, ["Hello"], [sequence], 12,
                                           output=output)
                    assert [e["text"] for e in events] == ["", "", "", "🐈", "\n", '"', "\\", "", "", "�"]
                    assert output.read_bytes() == '🐈\n"\\'.encode() + b"\xe2\x82"
                assert not run("generate", "--model", src, "--stream", "--batch", 0, bad=True)
                assert not run("logits", "--model", src, "--stream", bad=True)
                run("generate", "--model", src, "--batch", 0, bad=True)
                run("generate", "--model", src, "--batch", 2, "--no-cache", bad=True)
                run("logits", "--model", src, "--batch", 2, bad=True)
                run("generate", "--model", src, "--prompt", "A", "--prompt", PROMPT,
                    "--max-new-tokens", 1023, bad=True)
        malformed = base/"broken"
        shutil.copytree(base/"tied-export", malformed)
        def reject():
            run("inspect", "--model", malformed, bad=True)
        file = malformed/"model.safetensors"
        good = file.read_bytes()
        n = struct.unpack_from("<Q", good)[0]
        header = json.loads(good[8:8+n])
        key = "model.embed_tokens.weight"
        for entry in [dict(dtype="U8"), dict(shape=[2**62, 4]), dict(shape=[49152, 16.0]),
                      dict(data_offsets=[1, 1+49152*16*4]), dict(shape=[16, 49152])]:
            body = json.dumps({**header, key: {**header[key], **entry}}).encode()
            file.write_bytes(struct.pack("<Q", len(body))+body+good[8+n:])
            reject()
        for blob in [good[:7], good[:-1], good+b"!", good[:8]+good[8:].replace(b'"model.norm.weight"', b'"model.nomx.weight"', 1)]:
            file.write_bytes(blob)
            reject()
        duplicate = b'{"model.norm.weight":'+json.dumps(header["model.norm.weight"]).encode()+b','+good[9:8+n]
        file.write_bytes(struct.pack("<Q", len(duplicate))+duplicate+good[8+n:])
        reject()
        start, end = header[key]["data_offsets"]
        payload = good[8+n:]
        alias = {**header[key], "data_offsets": [len(payload), len(payload)+end-start]}
        body = json.dumps({**header, "lm_head.weight": alias}).encode()
        redundant = struct.pack("<Q", len(body))+body+payload+payload[start:end]
        file.write_bytes(redundant)
        run("inspect", "--model", malformed)
        file.write_bytes(redundant[:-1]+bytes([redundant[-1]^1]))
        reject()
        file.write_bytes(good)
        run("train", "--model", malformed, "--data", corpus, "--batch", 1, "--max-steps", 1,
            "--plan-only", "--memory-limit-mib", 1, bad=True)
        (malformed/"model.safetensors.index.json").write_text(json.dumps({"weight_map": {key: "../tied-export/model.safetensors"}}))
        reject()
    print("Reference checks passed.", flush=True)


if __name__ == "__main__":
    main()
