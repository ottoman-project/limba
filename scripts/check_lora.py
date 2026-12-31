"""Offline LoRA acceptance against PEFT and Transformers, using a local tokenizer."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

import numpy as np
import torch
from peft import LoraConfig, PeftModel, get_peft_model
from peft.utils import get_peft_model_state_dict
from safetensors.torch import load_file, save_file

from check_interop import PROMPT, ROOT, batch_result, completions, stream_result, targets
from check_trainer import verify_profile
from interop_reference import load, miniature


def update(model, data, lr):
    parameters = [p for p in model.parameters() if p.requires_grad]
    assert parameters and all("lora_" in k for k, p in model.named_parameters() if p.requires_grad)
    optimizer = torch.optim.AdamW(parameters, lr=lr)
    losses = []
    for ids, skip in targets(data):
        scores = model(ids[:, :-1]).logits[0]
        losses.append(torch.nn.functional.cross_entropy(scores[skip:], ids[0, skip+1:], reduction="none"))
    loss = torch.cat(losses).mean()
    loss.backward()
    norm = sum(p.grad.double().square().sum() for p in parameters).sqrt()
    assert norm > 0
    optimizer.step()
    return [loss.item(), norm.item()]


def expected(model, ids):
    with torch.no_grad():
        scores = model(ids).logits[0].numpy()
        seq = ids
        for _ in range(4):
            seq = torch.cat((seq, model(seq).logits[:, -1].argmax(dim=-1, keepdim=True)), dim=1)
        return scores, seq[0, ids.size(1):].tolist()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, default=ROOT/"examples/corpus/build/release/corpus")
    parser.add_argument("--model", type=Path, default=ROOT/"build/smollm2")
    parser.add_argument("--metal", action="store_true")
    parser.add_argument("--real", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    root = ROOT/"private/validation"/datetime.now(timezone.utc).strftime("lora-%Y%m%dT%H%M%S.%fZ")
    root.mkdir(parents=True)
    print(root, flush=True)

    def run(*argv, bad=False):
        cmd = list(map(str, [args.binary, *argv]))
        result = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=300)
        with (root/"commands.jsonl").open("a") as f:
            print(json.dumps(dict(cmd=cmd, code=result.returncode, out=result.stdout, err=result.stderr)), file=f)
        if (result.returncode != 0) != bad or result.returncode < 0:
            raise ValueError((cmd, result.stdout, result.stderr))
        return result.stdout

    def scores(out):
        return np.array(re.findall(r"^step \d+ loss (\S+) lr \S+ gradient_norm (\S+)", out, re.M), float)

    def check_predictions(model, device, adapter, logits, tokens, tol):
        opts = ["--model", model, "--device", device, "--prompt", PROMPT]
        if adapter:
            opts.extend(["--adapter", adapter])
        path = folder/"out.f32"
        run("logits", *opts, "--output", path)
        actual = np.fromfile(path, dtype="<f4").reshape(logits.shape)
        path.unlink()
        np.testing.assert_allclose(actual, logits, atol=tol, rtol=tol)
        for cache in [[], ["--no-cache"]]:
            result = run("generate", *opts, *cache, "--max-new-tokens", 4, "--ignore-eos")
            if not cache:
                params = int(re.search(r"parameters (\d+)", result)[1])
                assert f"shared_weight_bytes {params * 4}\n" in result, result
            assert list(map(int, re.findall(r"^generated (\d+)$", result, re.M))) == tokens, result
        print(device, model.name, "max logit error", float(abs(actual-logits).max()), "tokens", tokens, flush=True)

    fixtures = ROOT/"examples/corpus/fixtures"
    devices = ["cpu", "metal"] if args.metal else ["cpu"]
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        folder = Path(tmp)
        data = folder/"data"
        run("prepare", "--input", fixtures/"sft.jsonl", "--validation", fixtures/"sft-valid.jsonl",
            "--task", "sft", "--tokenizer-from-model", args.model, "--sequence", 32, "--output", data)
        src = folder/"tiny"
        miniature(src, args.model, False)
        tokenizer, base = load(src)
        ids = tokenizer(PROMPT, return_tensors="pt").input_ids
        names = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
        config = LoraConfig(r=3, lora_alpha=5, target_modules=names, task_type="CAUSAL_LM")
        torch.manual_seed(1234)
        adapted = get_peft_model(base, config)
        for key, value in adapted.named_parameters():
            if "lora_B" in key:
                torch.nn.init.normal_(value, std=0.035)
        initial = folder/"initial"
        adapted.save_pretrained(initial, save_embedding_layers=False)
        logits, tokens = expected(adapted, ids)
        prompts = [PROMPT, "Hello", ""]
        expected_batch = completions(tokenizer, adapted, prompts, 4)
        gradient = update(adapted, data, 0.0003)
        updated = get_peft_model_state_dict(adapted, save_embedding_layers=False)
        print("PEFT reference loss and gradient norm", gradient, flush=True)
        for device in devices:
            check_predictions(src, device, initial, logits, tokens, 2e-5)
            options = ["--model", src, "--device", device, "--adapter", initial]
            for flags in [[], ["--no-cache"], ["--batch", 2]]:
                assert batch_result(run, options, prompts, 4, "--ignore-eos", *flags) == expected_batch
            stream_result(run, tokenizer, options, prompts, expected_batch, 4, "--ignore-eos", "--batch", 2)
            dest = folder/f"step-{device}"
            job = ["train", "--model", src, "--data", data, "--device", device, "--adapter", initial,
                   "--batch", 1, "--accumulate", 2, "--lr", 0.0003, "--clip", 100, "--max-steps", 2,
                   "--eval-every", 2, "--keep-last", 1]
            estimate = run(*job, "--plan-only")
            sizes = {k: int(v) for k, v in re.findall(r"(\w+) (\d+)", estimate)}
            frozen = sum(p.numel() * 4 for p in adapted.parameters() if not p.requires_grad)
            assert sizes["shared_weight_bytes"] == sizes["frozen_parameters"] * 4 == frozen
            assert sizes["shared_host_bytes"] == (frozen if device == "cpu" else 0)
            assert sizes["planned_bytes"] == (sizes["training_slot_bytes"] + sizes["validation_slot_bytes"]
                                              + sizes["weights_bytes"] - frozen - sizes["shared_host_bytes"])
            profile = folder/f"profile-{device}.json"
            out = run(*job, "--steps", 1, "--export-final", dest, "--profile", profile)
            capture = json.loads(profile.read_text())
            verify_profile(capture, device, "replay", 2)
            assert all(p["plan_bytes"] == sizes["training_slot_bytes"] and p["shared_bytes"] == frozen
                       for p in capture["limba"])
            np.testing.assert_allclose(scores(out)[0], gradient, atol=2e-5, rtol=2e-5)
            actual = load_file(dest/"adapter_model.safetensors")
            assert actual.keys() == updated.keys() and len(actual) == 28
            for name, value in updated.items():
                torch.testing.assert_close(actual[name], value, atol=2e-5, rtol=2e-5, msg=name)
            full, split = folder/f"full-{device}", folder/f"split-{device}"
            trace = scores(run(*job, "--run-dir", full))
            assert trace.shape == (2, 2)
            np.testing.assert_allclose(scores(run(*job, "--recompute")), trace, atol=2e-5, rtol=2e-5)
            run(*job, "--run-dir", split, "--steps", 1)
            hold = folder/"hold"
            initial.rename(hold)
            run("train", "--run-dir", split, "--resume-latest")
            hold.rename(initial)
            run("evaluate", "--run-dir", split, "--best")
            ckpt = Path("checkpoints/step-00000002.lmba")
            archive = (split/ckpt).read_bytes()
            assert archive == (full/ckpt).read_bytes() and len(archive) < 50000
            print(device, "exact resume", hashlib.sha256(archive).hexdigest(), flush=True)
            adapter, merged = folder/f"adapter-{device}", folder/f"merged-{device}"
            run("export", "--run-dir", full, "--best", "--format", "peft", "--output", adapter)
            run("export", "--run-dir", full, "--best", "--format", "huggingface",
                "--output", merged, "--shard-bytes", 2000000)
            _, ref = load(src)
            peft = PeftModel.from_pretrained(ref, adapter, local_files_only=True)
            result, completion = expected(peft, ids)
            check_predictions(src, device, adapter, result, completion, 2e-5)
            check_predictions(merged, device, None, result, completion, 2e-5)
            _, exported = load(merged)
            combined = peft.merge_and_unload()
            for name, value in combined.state_dict().items():
                torch.testing.assert_close(exported.state_dict()[name], value, atol=2e-7, rtol=2e-7, msg=name)
            standalone = folder/f"standalone-{device}"
            run("export", "--model", src, "--adapter", adapter, "--device", device, "--output", standalone)
            _, loaded = load(standalone)
            for name, value in exported.state_dict().items():
                assert torch.equal(value, loaded.state_dict()[name]), name
            sparse = folder/f"single-{device}"
            run("train", "--model", src, "--data", data, "--device", device, "--lora-rank", 1,
                "--lora-targets", "down_proj", "--max-steps", 1, "--batch", 2, "--export-final", sparse)
            one = json.loads((sparse/"adapter_config.json").read_text())
            assert one["r"] == one["lora_alpha"] == 1 and one["target_modules"] == ["down_proj"]
            factors = load_file(sparse/"adapter_model.safetensors")
            assert len(factors) == 4 and all(torch.count_nonzero(t) > 0 for t in factors.values())
            shard = next(src.glob("*.safetensors"))
            original = shard.read_bytes()
            shard.write_bytes(original[:-1] + bytes([original[-1] ^ 1]))
            run("evaluate", "--run-dir", full, bad=True)
            run("logits", "--model", src, "--adapter", adapter, bad=True)
            shard.write_bytes(original)
            (split/ckpt).write_bytes(archive[:-1] + bytes([archive[-1] ^ 1]))
            run("evaluate", "--run-dir", split, bad=True)
        for extra in [["--lora-rank", 0], ["--lora-rank", 9], ["--lora-alpha", 4],
                      ["--lora-rank", 2, "--lora-targets", "q_proj,q_proj"],
                      ["--lora-rank", 2, "--lora-targets", "lm_head"],
                      ["--lora-rank", 2, "--adapter", initial], ["--lora-rank", 1, "--lora-alpha", 0]]:
            run("train", "--model", src, "--data", data, "--plan-only", *extra, bad=True)
        bad = folder/"bad"
        shutil.copytree(initial, bad)
        cfg = json.loads((bad/"adapter_config.json").read_text())
        for change in [dict(use_dora=True), dict(alpha_pattern={"v_proj": 3}), dict(r=4), dict(bias="all")]:
            (bad/"adapter_config.json").write_text(json.dumps({**cfg, **change}))
            run("logits", "--model", src, "--adapter", bad, bad=True)
        (bad/"adapter_config.json").write_text(json.dumps(cfg))
        matrices = load_file(initial/"adapter_model.safetensors")
        first = next(iter(matrices))
        matrices[first] = torch.full_like(matrices[first], float("nan"))
        save_file(matrices, bad/"adapter_model.safetensors")
        run("logits", "--model", src, "--adapter", bad, bad=True)
        matrices.pop(first)
        save_file(matrices, bad/"adapter_model.safetensors")
        run("logits", "--model", src, "--adapter", bad, bad=True)
        if args.real:
            for device in devices:
                job = ["train", "--model", args.model, "--data", data, "--device", device, "--batch", 2,
                       "--lora-rank", 8, "--lora-alpha", 16, "--lr", 0.0001, "--max-steps", 2]
                if device == "cpu":
                    job.extend(["--workers", 4])
                full, split = folder/f"real-{device}", folder/f"restart-{device}"
                out = run(*job, "--run-dir", full)
                assert "trainable_parameters 460800 frozen_parameters 134515008" in out
                run(*job, "--steps", 1, "--run-dir", split)
                run("train", "--run-dir", split, "--resume-latest")
                archive = (full/ckpt).read_bytes()
                assert archive == (split/ckpt).read_bytes() and len(archive) < 5600000
                print(device, "SmolLM2 exact resume", len(archive), hashlib.sha256(archive).hexdigest(), flush=True)
                adapter = folder/f"real-adapter-{device}"
                run("export", "--run-dir", full, "--output", adapter)
                _, model = load(args.model)
                peft = PeftModel.from_pretrained(model, adapter, local_files_only=True)
                check_predictions(args.model, device, adapter, *expected(peft, ids), 1e-3)
                options = ["--model", args.model, "--device", device, "--adapter", adapter]
                reference = completions(tokenizer, peft, prompts, 4)
                for flags in [[], ["--batch", 2]]:
                    assert batch_result(run, options, prompts, 4, "--ignore-eos", *flags) == reference
                stream_result(run, tokenizer, options, prompts, reference, 4, "--ignore-eos", "--batch", 2)
    print("LoRA checks passed.", flush=True)


if __name__ == "__main__":
    main()
