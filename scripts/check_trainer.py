"""Offline acceptance for the Yugo trainer. Reuse check_corpus's packed fixtures."""
import json
import math
import re
import struct

from toolchain import PIN


def require(ok, why):
    if not ok:
        raise RuntimeError(why)


def events(folder, phase):
    rows = [json.loads(line) for line in (folder/"metrics.jsonl").read_text().splitlines()]
    return [row for row in rows if row["event"] == phase]


def summary(folder):
    return json.loads((folder/"summary.json").read_text())


def snapshot(folder, step):
    return folder/"checkpoints"/f"step-{step:08}.lmba"


def tensors(path):
    """Independent decode of the v2 envelope and ranked f32 tensor list."""
    raw = path.read_bytes()
    require(raw[:8] == b"LMBTRNR\x02" and raw[88:94] == b"LIMBA\x02", "expected v2")
    count, = struct.unpack_from("<Q", raw, 128)
    start = 136
    values = []
    for _ in range(count):
        kind, rank = struct.unpack_from("<QQ", raw, start)
        require(kind == 1 and rank <= len(raw) // 8, "bad tensor header")
        dims = struct.unpack_from(f"<{rank}Q", raw, start + 16)
        start += 16 + 8*rank
        size = math.prod(dims)
        require(size > 0, "bad dimension")
        values.append(struct.unpack_from(f"<{size}f", raw, start))
        start += size*4
    require(start == len(raw)-16, "unexpected tensor archive length")
    return values


def close(xs, ys, tolerance):
    require(len(xs) == len(ys), "different trace lengths")
    error = max(abs(x-y) for x, y in zip(xs, ys))
    require(math.isfinite(error) and error < tolerance, f"error {error} exceeds {tolerance}")


def verify_profile(doc, device, mode, count):
    """Validate the trace independently of Yugo's text report."""
    events_ = doc["traceEvents"]
    passes = [e for e in events_ if e.get("cat") == "pass"]
    require(len(passes) == len(doc["limba"]) == count, "profile pass count")
    require(passes[0]["ts"] == 0, "trace origin")
    require(len([e for e in events_ if e["ph"] == "C" and e["name"] == "Reserved bytes"]) == count,
            "reserved byte counters")
    end = 0
    for i, (p, memory) in enumerate(zip(passes, doc["limba"])):
        meta = p["args"]
        require(p["name"] == f"{device}.{mode}" and meta["pass"] == i, p)
        require(p["ts"] >= end - 1e-5 and p["dur"] >= 0, p)
        end = p["ts"] + p["dur"]
        require(sum(s["bytes"] for s in memory["slots"]) == memory["plan_bytes"], memory)
        require(memory["logical_bytes"] == memory["plan_bytes"] + memory["eliminated_bytes"]
                and memory["eliminated_bytes"] >= 0 and memory["folded_values"] >= 0,
                "memory planning totals")
        reserved = [e["args"] for e in events_ if e["name"] == "Reserved bytes"][i]
        require(reserved["persistent"] + reserved["scratch"] == memory["plan_bytes"]
                and reserved["workspace"] == memory["workspace_bytes"], "reserved allocations")
        require(sum(s["bytes"] for s in memory["slots"] if s["persistent"]) ==
                memory["persistent_bytes"], "persistent bytes")
        shared = [s for s in memory["slots"] if s["shared"]]
        require(sum(s["bytes"] for s in shared) == memory["shared_bytes"]
                and all(s["persistent"] and s["assignments"] == 1 for s in shared), "shared weights")
        require(sum(s["assignments"] - 1 for s in memory["slots"]) == memory["reused"], "slot reuse")
        require(0 < memory["peak_live_bytes"] <= memory["plan_bytes"] and
                memory["peak_live_bytes"] == meta["peak_live_bytes"], "live bytes")
        batched = device == "metal" and mode == "replay" and meta["dispatches"] > 1
        samples = [e for e in events_ if e.get("cat") == "execution" and e["args"]["pass"] == i]
        require(len(samples) == (1 if batched else meta["dispatches"]), "sample count")
        last = p["ts"]
        for sample in samples:
            args = sample["args"]
            require(sample["ph"] == "X" and sample["ts"] >= last - 1e-5 and sample["dur"] >= 0, sample)
            last = sample["ts"] + sample["dur"]
            require(last <= end + 1e-5, "sample outside pass")
            if device == "metal":
                require(math.isfinite(args["device_us"]) and args["device_us"] >= 0, sample)
            else:
                require("device_us" not in args, sample)
            if batched:
                require(args["op"] == args["slot"] == -1 and args["kernel"] == "replay", sample)
            else:
                require(0 <= args["index"] < meta["calls"] and args["op"] > 0, sample)
                require(0 <= args["slot"] < len(memory["slots"]), sample)
                require(memory["slots"][args["slot"]]["bytes"] == args["rows"]*args["cols"]*4, sample)
    if count > 1:
        require(all(p["args"]["calls"] < passes[-1]["args"]["calls"] for p in passes[:-1]),
                "accumulation stopped at the wrong call")


def verify_trainer(run, output, stories, sft, transfer, metal):
    for corpus in (stories, sft):
        traces = []
        for device in (["cpu", "metal"] if metal else ["cpu"]):
            name = f"managed-{corpus.name}-{device}"
            whole, split = output/name, output/(name+"-split")
            args = ["train", "--data", corpus, "--device", device, "--batch", 1,
                    "--accumulate", 3, "--max-steps", 6, "--eval-every", 2, "--save-every", 1,
                    "--keep-last", 2, "--schedule", "cosine", "--warmup-steps", 1,
                    "--lr", 0.005, "--freeze-embeddings", "--no-decay-bias-norm"]
            preview = output/(name + "-preflight")
            estimate = run(*args, "--plan-only", "--run-dir", preview)
            require(not preview.exists(), "plan-only created a training run")
            match = re.search(r"training_slot_bytes (\d+) validation_slot_bytes (\d+) "
                              r"eliminated_bytes (\d+) workspace_bytes (\d+)", estimate)
            require(match and int(match[2]) > 0, estimate)
            run(*args, "--run-dir", whole)
            profile = output / (name + "-profile.json")
            run(*args, "--run-dir", split, "--steps", 3, "--profile", profile,
                "--profile-step", 2, "--profile-eager")
            capture = json.loads(profile.read_text())
            require(all(p["plan_bytes"] == int(match[1]) for p in capture["limba"]),
                    "preflight differs from the prepared training session")
            verify_profile(capture, device, "eager",
                           events(split, "update")[1]["effective_batch"])
            require((whole/"run.bin").read_bytes() == (split/"run.bin").read_bytes(),
                    "profiling leaked into the run recipe")
            before = tensors(snapshot(split, 3))
            unrelated = split/"checkpoints"/"notes"
            unrelated.write_text("keep")
            continued = output / (name + "-resume.json")
            run("train", "--run-dir", split, "--resume-latest", "--profile", continued)
            verify_profile(json.loads(continued.read_text()), device, "replay",
                           events(split, "update")[3]["effective_batch"])
            require(unrelated.read_text() == "keep", "pruned unrelated files")
            require(snapshot(whole, 6).read_bytes() == snapshot(split, 6).read_bytes(),
                    "resumed model, optimizer, cursor or training state changed")
            info = json.loads((whole/"config.json").read_text())
            require(info["device"] == device and info["sft"] == (corpus == sft)
                    and info["yugo"] == PIN and info["accumulate"] == 3, info)
            result = summary(whole)
            require(result == summary(split) and result["step"] == 6, result)
            best = result["best_step"]
            require(best in (2, 4, 6), result)
            require(set((split/"checkpoints").glob("*.lmba")) ==
                    {snapshot(split, n) for n in (5, 6, best)}, "retention")
            require((split/"checkpoints"/"best").read_text() == snapshot(split, best).name,
                    "stale best marker")
            after = tensors(snapshot(split, 6))
            require(before[:2] == after[:2] and before[2:] != after[2:], "frozen embeddings")
            checked = run("evaluate", "--run-dir", split, "--best")
            require(f"validation step {best} " in checked and
                    "supervised " + ("5" if corpus == sft else "23") in checked, checked)
            close([float(checked.split(" loss ")[1].split()[0])], [result["best_loss"]], 1e-6)
            updates = events(split, "update")
            valid = events(split, "validation")
            require([e["step"] for e in updates] == list(range(1, 7)) and
                    [e["step"] for e in valid] == [2, 4, 6], "event cadence")
            require(all(e["gradient_norm"] > 0 and e["perplexity"] > 0 and
                        e["weight"] > 0 and e["step_ms"] > 0 for e in updates), updates)
            if corpus == stories:
                require([e["effective_batch"] for e in updates] == [3, 2]*3 and
                        result["epochs"] == 3 and result["supervised_tokens"] == 198, result)
            else:
                require(result["input_tokens"] > result["supervised_tokens"], result)
            traces.append([e["loss"] for e in updates + valid] +
                          [e["gradient_norm"] for e in updates])

            states = []
            for k in (1, 3):
                target = output/f"{name}-k{k}"
                run("train", "--data", corpus, "--device", device, "--batch", 3//k,
                    "--accumulate", k, "--steps", 1, "--clip", 0.1, "--run-dir", target)
                event, = events(target, "update")
                require(event["clipped"], "expected global clipping")
                states.append(([event["loss"], event["gradient_norm"]], tensors(snapshot(target, 1))))
            close(states[0][0], states[1][0], 1e-5)
            require(len(states[0][1]) == len(states[1][1]), "optimizer state count")
            for left, right in zip(states[0][1], states[1][1]):
                close(left, right, 1e-5)
        if metal:
            close(*traces, 1e-4)

    epochs, tokens, early = (output/x for x in ("epochs", "tokens", "early"))
    run("train", "--data", stories, "--run-dir", epochs, "--epochs", 2, "--batch", 1,
        "--accumulate", 3, "--save-every", 2, "--log-every", 3, "--schedule", "linear")
    require(summary(epochs)["step"] == 4 and summary(epochs)["supervised_tokens"] == 132
            and [e["step"] for e in events(epochs, "update")] == [3]
            and [e["step"] for e in events(epochs, "checkpoint")] == [2, 4], "epoch limits")
    run("train", "--data", sft, "--max-tokens", 26, "--run-dir", tokens,
        "--warmup-tokens", 10, "--batch", 1, "--accumulate", 2, "--schedule", "linear")
    rows = events(tokens, "update")
    require(rows[-2]["tokens"] == 25 and rows[-1]["tokens"] >= 26, rows)
    run("train", "--data", stories, "--run-dir", early, "--max-steps", 7, "--steps", 1,
        "--patience", 1, "--min-delta", 100, "--eval-every", 1, "--keep-last", 1)
    run("train", "--run-dir", early, "--resume-latest")
    require(summary(early)["step"] == 2 and summary(early)["stale"] == 1, "early stop")
    retained = output/"retained"
    run("train", "--data", stories, "--run-dir", retained, "--max-steps", 7,
        "--batch", 1, "--lr", 0.1, "--eval-every", 1, "--save-every", 1, "--keep-last", 1)
    best = min(events(retained, "validation"), key=lambda row: row["loss"])["step"]
    require(best < 7 and set((retained/"checkpoints").glob("*.lmba")) ==
            {snapshot(retained, best), snapshot(retained, 7)}, "best outside retention window")
    require(f"validation step {best} " in run("evaluate", "--run-dir", retained, "--best")
            and "validation step 7 " in run("evaluate", "--run-dir", retained), "best vs latest")
    run("train", "--run-dir", early, "--resume-latest", "--seed", 33, reject=True)
    run("train", "--data", stories, "--run-dir", early, "--steps", 1, reject=True)
    for invalid in (["--profile-step", 1], ["--profile-eager"], ["--profile", "test", "--profile-step", 0],
                    ["--epochs", 1, "--max-steps", 1], ["--max-tokens", 2, "--warmup-steps", 1],
                    ["--max-steps", 3, "--patience", 2], ["--accumulate", 0], ["--lr", "nan"]):
        run("train", "--data", stories, *invalid, reject=True)
    source = output/"managed-stories-cpu-k1"
    args = ["train", "--data", transfer, "--max-steps", 1]
    fine = run(*args, "--init-from", source)
    scratch = run(*args)
    require(fine.split(" lr ")[0] != scratch.split(" lr ")[0], "managed transfer")
    run("train", "--data", sft, "--max-steps", 1, "--init-from", source, reject=True)
    run("train", "--data", transfer, "--max-steps", 1, "--eval-every", 1, reject=True)
    for path in (early/"run.bin", early/"checkpoints"/"latest", snapshot(early, 2)):
        original = path.read_bytes()
        for changed in (original[:16], original[:-1] + bytes([original[-1] ^ 1])):
            path.write_bytes(changed)
            run("train", "--run-dir", early, "--resume-latest", reject=True)
        path.write_bytes(original)
    print("  trainer accumulation, schedules, events, transfer and managed resume passed", flush=True)
