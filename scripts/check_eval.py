"""Offline eval acceptance shared by the corpus and Transformers checks."""
from collections import defaultdict
import hashlib
import json
import math
import shutil

from toolchain import PIN, ROOT

SUITE = ROOT / "examples/corpus/fixtures/eval.jsonl"


def lines(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def targets(row):
    if "choices" in row:
        return row["choices"]
    if "good" in row:
        return [row["good"], row["bad"]]
    return [row[row["task"]]]


def close(a, b):
    assert math.isclose(a, b, abs_tol=1e-10, rel_tol=1e-10), (a, b)


def verify_results(folder, suite=SUITE):
    """Rebuild every summary group from the per-example file and original UTF-8."""
    manifest = json.loads((folder / "manifest.json").read_text())
    assert manifest["version"] == 1 and manifest["yugo"] == PIN
    assert not manifest["add_eos"] and manifest["primary"] == "sum"
    rows = lines(folder / "results.jsonl")
    checkpoints = json.loads((folder / "summary.json").read_text())["checkpoints"]
    trajectory = lines(folder / "trajectory.jsonl")
    cases = lines(suite)
    assert [entry["step"] for entry in checkpoints] == manifest["steps"]
    assert len(rows) == len(cases) * len(checkpoints) and len(trajectory) == len(checkpoints)
    assert manifest["tokens"] == (folder / "tokens.jsonl").exists()
    details = defaultdict(list)
    if manifest["tokens"]:
        for t in lines(folder / "tokens.jsonl"):
            key = (t["step"], t["id"], t["candidate"])
            assert t["position"] == len(details[key])
            details[key].append(t)
    for entry, trend in zip(checkpoints, trajectory):
        step = entry["step"]
        assert len(cases) == entry["examples"] == trend["examples"]
        assert step == trend["step"]
        results = [r for r in rows if r["step"] == step]
        assert [r["id"] for r in results] == [c["id"] for c in cases]
        expected = defaultdict(list)
        for row, case in zip(results, cases):
            for label in ("language", "category", "task"):
                assert row.get(label) == case.get(label)
            for lang in {None, case.get("language")}:
                for cat in {None, case.get("category")}:
                    expected[case["task"], lang, cat].append(row)
            scores = row["candidates"]
            assert len(scores) == len(targets(case))
            for i, (candidate, target) in enumerate(zip(scores, targets(case))):
                assert candidate["bytes"] == len(target.encode()) and candidate["tokens"] > 0
                close(candidate["mean_logp"], candidate["logp"] / candidate["tokens"])
                if manifest["tokens"]:
                    tokens = details.pop((step, row["id"], i))
                    assert len(tokens) == candidate["tokens"]
                    close(candidate["logp"], sum(t["logp"] for t in tokens))
                    if manifest["bos"] == 256 and manifest["managed"]:
                        assert bytes(t["token"] for t in tokens) == target.encode()
            if len(scores) > 1:
                answer = case.get("answer", 0)
                assert row["answer"] == answer
                for kind, key in (("sum", "logp"), ("mean", "mean_logp")):
                    values = [s[key] for s in scores]
                    best = max(values)
                    win = values.index(best) if values.count(best) == 1 else None
                    result = row[kind]
                    assert result["prediction"] == win and result["tie"] == (win is None)
                    assert result["correct"] == (win == answer)
                    close(result["margin"], values[answer] - max(values[:answer] + values[answer+1:]))
        assert trend["groups"] == [g for g in entry["groups"] if "language" not in g and "category" not in g]
        for group in entry["groups"]:
            cases_ = expected.pop((group["task"], group.get("language"), group.get("category")))
            items = [c for r in cases_ for c in r["candidates"]]
            assert group["examples"] == len(cases_)
            for field in ("tokens", "bytes"):
                assert group[field] == sum(c[field] for c in items)
            if "answer" in cases_[0]:
                assert "perplexity" not in group and "bits_per_byte" not in group
                for kind in ("sum", "mean"):
                    value = group[kind]
                    assert value["wins"] == sum(r[kind]["correct"] for r in cases_)
                    assert value["ties"] == sum(r[kind]["tie"] for r in cases_)
                    close(value["accuracy"], value["wins"] / len(cases_))
                    close(value["mean_margin"], sum(r[kind]["margin"] for r in cases_) / len(cases_))
            else:
                nll = -sum(c["logp"] for c in items)
                close(group["nll"], nll)
                close(group["mean_nll"], nll / group["tokens"])
                close(group["perplexity"], math.exp(nll / group["tokens"]))
                close(group["bits_per_byte"], nll / math.log(2) / group["bytes"])
        assert not expected
    assert not details
    return manifest


def run_hashes(folder):
    return {p.relative_to(folder): hashlib.sha256(p.read_bytes()).digest()
            for p in folder.rglob("*") if p.is_file()}


def compare_step(folder, single, step):
    for name in ("results.jsonl", "tokens.jsonl", "trajectory.jsonl"):
        expected = [r for r in lines(folder/name) if r["step"] == step]
        assert expected and lines(single/name) == expected
    summary = json.loads((folder/"summary.json").read_text())["checkpoints"]
    assert json.loads((single/"summary.json").read_text())["checkpoints"] == [
        r for r in summary if r["step"] == step]


def verify_eval(run, output, metal):
    source = output / "retained"
    folder = output / "eval"
    before = run_hashes(source)
    best = json.loads((source/"summary.json").read_text())["best_step"]
    cmd = ["eval", "--input", SUITE, "--run-dir", source, "--tokens", "--stride", 5]
    run(*cmd, "--all-checkpoints", "--output", folder)
    meta = verify_results(folder)
    assert meta["steps"] == [best, 7] and meta["stride"] == 5
    assert [a["step"] for a in meta["archives"]] == [best, 7]
    for archive in meta["archives"]:
        path = source/"checkpoints"/f"step-{archive['step']:08d}.lmba"
        assert int(archive["checksum"]) == int.from_bytes(path.read_bytes()[-8:], "little")
    for name, step, flags in (("best", best, ["--best"]), ("latest", 7, []),
                              ("explicit", best, ["--step", best])):
        single = output / ("eval-" + name)
        run(*cmd, *flags, "--output", single)
        compare_step(folder, single, step)
    for flags in (["--step", 6 if best != 6 else 5], ["--step", 0], ["--best", "--all-checkpoints"],
                  ["--device", "cpu"], ["--boundary", "guess"], ["--batch", 2]):
        run(*cmd, *flags, "--output", output/"invalid-eval", reject=True)
    run(*cmd, "--output", folder, reject=True)
    assert before == run_hashes(source)
    for reason in ("missing", "checksum", "incompatible"):
        copy = output / ("copy-" + reason)
        dest = output / ("failed-" + reason)
        shutil.copytree(source, copy)
        path = copy / "checkpoints/step-00000007.lmba"
        if reason == "missing":
            path.unlink()
        elif reason == "checksum":
            path.write_bytes(path.read_bytes()[:-1] + bytes([path.read_bytes()[-1] ^ 1]))
        else:
            shutil.copyfile(output/"epochs/checkpoints/step-00000004.lmba", path)
        run("eval", "--run-dir", copy, "--all-checkpoints", "--input", SUITE, "--output", dest, reject=True)
        assert not (dest / "manifest.json").exists()
    good = '{"task":"text","id":"a","text":"ok"}'
    bad = output / "bad-eval.jsonl"
    for line in (good, "{", '{"id":"x","task":"text","text":""}',
                 '{"id":"x","task":"multiple_choice","prompt":"p","choices":["a","b"],"answer":2}',
                 '{"id":"x","task":"minimal_pair","good":"a","bad":"a"}',
                 '{"id":"x","task":"other"}', '{"id":"x","id":"y","task":"text","text":"a"}'):
        bad.write_text(good + "\n" + line)
        message = run("eval", "--run-dir", source, "--input", bad, "--output", output/"invalid-eval", reject=True)
        assert "line 2" in message and not (output/"invalid-eval").exists()
    for device in (["cpu", "metal"] if metal else ["cpu"]):
        byte_run = output / f"managed-sft-{device}-k1"
        dest = output / f"eval-bytes-{device}"
        run("eval", "--run-dir", byte_run, "--input", SUITE, "--tokens", "--output", dest)
        assert verify_results(dest)["bos"] == 256
    print("  evaluation scores, groups, read-only sweeps and failure handling passed", flush=True)
