"""Managed shared-depth training, restore and inference acceptance checks."""
import json
import re

from check_eval import SUITE, lines
from check_trainer import snapshot


def verify_modules(run, output, stories, metal):
    root = output / "modules"
    root.mkdir()
    settings = ["--data", stories, "--batch", 2, "--width", 16, "--heads", 2, "--layers", 2,
                "--architecture", "looped-transformer", "--dropout", "0.1", "--accumulate", 2,
                "--max-steps", 3, "--save-every", 1, "--eval-every", 1, "--recompute"]
    for device in (["cpu", "metal"] if metal else ["cpu"]):
        full, split = root / device, root / (device + "-resumed")
        args = ["train", *settings, "--device", device]
        plans = [run(*args, "--iterations", n, "--run-dir", full, "--plan-only") for n in (1, 3)]
        for field in ("parameters", "planned_bytes"):
            a, b = [int(re.search(fr"{field} (\d+)", line)[1]) for line in plans]
            assert (a == b if field == "parameters" else a < b), plans
        run(*args, "--iterations", 3, "--run-dir", full)
        run(*args, "--iterations", 3, "--run-dir", split, "--steps", 1,
            "--sample-every", 1, "--sample-prompt", "A fox", "--sample-max-new-tokens", 3)
        run("train", "--run-dir", split, "--resume-latest")
        for step in (1, 2, 3):
            archive = snapshot(full, step).read_bytes()
            assert archive[:8] == b"LMBTRNR\x03" and b"layers.1.q.weight" in archive
            assert archive == snapshot(split, step).read_bytes()
        config = json.loads((full / "config.json").read_text())
        assert config["effective_depth"] == 6 and config["dropout"] == 0.1
        bundle = root / (device + "-model")
        run("export", "--run-dir", full, "--output", bundle)
        exported = json.loads((bundle / "config.json").read_text())
        assert exported["iterations"] == 3 and exported["architecture"] == "looped-transformer"
        sources = [("--run-dir", full), ("--model", bundle, "--device", device)]
        for depth in ([], ["--iterations", 2]):
            replies = [run("generate", *args, *depth, "--prompt", "A fox", "--stream",
                           "--ignore-eos", "--max-new-tokens", 4) for args in sources]
            tokens = [[json.loads(line) for line in text.splitlines() if line.startswith("{")] for text in replies]
            assert tokens[0] and tokens[0] == tokens[1]
        results = []
        for i, source in enumerate(sources):
            folder = root / f"{device}-eval-{i}"
            opts = ["--all-checkpoints"] if not i else ["--batch", 2]
            run("eval", *source, *opts, "--iterations", 2, "--input", SUITE, "--output", folder)
            meta = json.loads((folder / "manifest.json").read_text())
            assert meta["iterations"] == 2 and meta["effective_depth"] == 4
            rows = lines(folder / "results.jsonl")
            assert {r["step"] for r in rows} == ({1, 2, 3} if not i else {0})
            results.append([r["candidates"] for r in rows if r["step"] in (0, 3)])
        assert results[0] == results[1]
    for bad in (["--iterations", 0], ["--iterations", 2], ["--architecture", "bad"],
                ["--dropout", 1], ["--architecture", "looped-transformer", "--iterations", 4097]):
        run("train", "--data", stories, "--max-steps", 1, *bad, reject=True)
