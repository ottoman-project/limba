"""Offline acceptance for paired studies, token horizons and recovery."""
import csv
import fcntl
import json
import math
import subprocess
import sys

from toolchain import ROOT
from check_eval import SUITE
from check_trainer import close, events, snapshot, summary, tensors
from experiments.report import critical95, summary as stats
from experiments.runner import read
from experiments.spec import seed_streams


def verify_experiments(binary, run, output, stories, sft, metal):
    for df, reference in [(1, 12.7062047364), (2, 4.3026527297), (4, 2.7764451052), (30, 2.0422724563)]:
        assert math.isclose(critical95(df), reference, abs_tol=1e-9)
    assert stats([])["mean"] is None and stats([1])["low"] is None
    assert stats([1, 2, 3])["sd"] == 1
    assert len(set(seed_streams(5, {}).values())) == 4
    assert seed_streams(5, {"data_seed": 2}) == seed_streams(5, {}) | {"data_seed": 2}
    root = output / "studies"
    root.mkdir()
    for device in (["cpu", "metal"] if metal else ["cpu"]):
        states = []
        for batch in (1, 3):
            dest = root / f"exact-{device}-{batch}"
            run("train", "--data", sft, "--run-dir", dest, "--max-tokens", 9, "--exact-tokens",
                "--device", device, "--batch", batch, "--accumulate", 3//batch,
                "--clip", 0.1, "--warmup-tokens", 2, "--schedule", "linear")
            update, = events(dest, "update")
            assert update["weight"] == update["tokens"] == 9 < update["input_tokens"]
            states.append(([update["loss"], update["gradient_norm"]], tensors(snapshot(dest, 1))))
            run("measure", "--run-dir", dest, "--warmup", 1, "--repetitions", 2)
        close(states[0][0], states[1][0], 1e-5)
        for a, b in zip(states[0][1], states[1][1], strict=True):
            close(a, b, 1e-5)
    run("train", "--data", stories, "--exact-tokens", "--max-steps", 2, reject=True)
    suite = root / "mixed.jsonl"
    suite.write_bytes(SUITE.read_bytes())
    spec = root / "test.toml"
    study = root / "paired"
    text = f'''version = 1
name = "paired"
seeds = [1, 2]
[datasets.stories]
path = "../stories"
[datasets.dialogue]
path = "../sft"
[training]
dataset = "stories"
max_tokens = 81
width = 16
batch = 2
accumulate = 2
dropout = 0.1
eval_every = 2
save_every = 1
sample_every = 2
sample_prompts = ["A fox"]
sample_max_new_tokens = 2
[variants.base]
baseline = true
[variants.loop]
architecture = "looped-transformer"
iterations = 2
[variants.other]
dataset = "dialogue"
data_seed = 17
[evaluation.suites.mixed]
input = "{suite}"
[benchmark]
warmup = 1
repetitions = 2
generation = true
max_new_tokens = 3
'''

    def experiment(action, *args, reject=False):
        cmd = [sys.executable, "-B", str(ROOT / "scripts/experiment"), action]
        if action in ("plan", "run"):
            cmd += [spec, "--root", root]
        else:
            cmd += [study]
        if action in ("plan", "run", "benchmark"):
            cmd += ["--binary", binary]
        result = subprocess.run([*cmd, *args], text=True, capture_output=True, timeout=180)
        with (root / "commands.log").open("a") as f:
            print(cmd, args, result.returncode, result.stdout, result.stderr, file=f)
        assert result.returncode == int(reject), (result.stdout, result.stderr)
        return result.stdout

    for old, new in [("[1, 2]", "[1, 1]"), ("base]", '"../escape"]'), ("width", "widht"),
                     ("81", "true"), ("iterations = 2", "grid.iterations = []"),
                     ("iterations = 2", "grid.iterations = [2, 2]")]:
        spec.write_text(text.replace(old, new))
        experiment("plan", reject=True)
    spec.write_text(text.replace("iterations = 2", "[variants.loop.grid]\niterations=[2,3]\nbatch=[1,2]"))
    grid = json.loads(experiment("plan", "--json", "--variant", "loop"))["jobs"]
    assert len(grid) == len({r["path"] for r in grid}) == 8
    spec.write_text(text)
    plan = json.loads(experiment("plan", "--json"))["jobs"]
    assert not study.exists() and len(plan) == 6
    base, loop, other = plan[::2]
    assert base["streams"] == loop["streams"] and other["streams"]["data_seed"] == 17
    assert base["group"] == loop["group"] != other["group"]
    assert base["plan"]["parameters"] == loop["plan"]["parameters"]
    for job in [base, loop]:
        p = job["plan"]
        n, d, v = p["sequence"], p["width"], p["vocabulary"]
        forward = 2 * 2 * n * (d*v + p["iterations"] * (12*d*d + 2*n*d))
        assert p["forward_flops"] == forward and p["train_flops"] == 3 * forward
    experiment("run", "--steps", "1", "--variant", "base", "--seed", "1")
    path = study / base["path"]
    assert read(study / "report.json")["runs"][0]["status"] == "partial"
    assert summary(path)["step"] == 1
    with (study / "curves.csv").open() as f:
        partial, = csv.DictReader(f)
        assert partial["step"] == "1" and partial["path"] == base["path"]
    with (path / "metrics.jsonl").open("a") as f:
        f.write('{"step":2,"event":"update"}\n{"step":3')
    with (study / ".lock").open("a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        experiment("run", reject=True)
    experiment("run")
    report = read(study / "report.json")
    assert all(r["status"] == "complete" and r["tokens"] == 81 for r in report["runs"])
    assert all(r["metrics"]["training.peak_rss_bytes"] > 0 for r in report["runs"])
    assert events(path, "sampling")[0]["duration_ms"] > 0
    assert read(path / "validation.json")["step"] == 3
    assert read(path / "experiment.json") == {k: v for k, v in base.items()
                                                 if k not in ("error", "tokens", "status")}
    diffs = [p for p in report["paired"] if p["metric"] == "validation.loss"]
    assert len(diffs) == 1 and diffs[0]["matched"] == [1, 2]
    with (study / "paired.csv").open() as f:
        assert any(row["metric"] == "mixed.minimal_pair.sum.accuracy" for row in csv.DictReader(f))
    with (study / "curves.csv").open() as f:
        assert len([row for row in csv.DictReader(f) if row["path"] == base["path"]]) == 3
    direct = root / "direct"
    run("train", "--run-dir", direct, "--data", stories, "--batch", 2, "--accumulate", 2,
        "--width", 16, "--dropout", 0.1, "--eval-every", 2, "--save-every", 1,
        "--init-seed", base["streams"]["init_seed"], "--data-seed", base["streams"]["data_seed"],
        "--dropout-seed", base["streams"]["dropout_seed"], "--max-tokens", 81, "--exact-tokens")
    assert snapshot(direct, 3).read_bytes() == snapshot(path, 3).read_bytes()
    assert experiment("run").count("skipped") == 6
    experiment("compare")
    assert read(study / "report.json") == report
    before = read(study / ".control" / base["path"] / "state.json")
    results = path / "evaluations/mixed/summary.json"
    results.write_bytes(b"incomplete")
    experiment("run", "--variant", "base", "--seed", "1")
    after = read(study / ".control" / base["path"] / "state.json")
    phases = [a["phase"] for a in after["attempts"][len(before["attempts"]):]]
    assert phases == ["verify", "eval-mixed"] and read(results)["checkpoints"][0]["step"] == 3
    suite.write_bytes(b" " + SUITE.read_bytes())
    experiment("run", reject=True)
    suite.write_bytes(SUITE.read_bytes())
    experiment("benchmark", "--variant", "base", "--seed", "1")
    assert len(list((path / "benchmarks").glob("*.json"))) == 2
    spec.write_text(text.replace("81", "82"))
    experiment("run", reject=True)
    spec.write_text(text.replace("[1, 2]", "[1, 2, 3]"))
    experiment("run", "--seed", "3", "--variant", "base")
    assert len(json.loads(experiment("status", "--json"))["jobs"]) == 9
    assert any(r["rank"] is None for r in read(study / "report.json")["overview"])
    checkpoint = snapshot(path, 3)
    raw = checkpoint.read_bytes()
    checkpoint.write_bytes(raw[:-1])
    experiment("run", "--seed", "1", "--variant", "base", reject=True)
    checkpoint.write_bytes(raw)
    experiment("run", "--seed", "1", "--variant", "base", reject=True)
    experiment("run", "--seed", "1", "--variant", "base", "--retry-failed")
    print("  exact supervised budgets, paired studies, checkpoints and reports passed", flush=True)
