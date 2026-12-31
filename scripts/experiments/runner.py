"""Sequential execution. The trainer's committed index owns training progress."""
import json
import math
import os
import platform
import statistics
import subprocess
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

from .spec import digest, fingerprint, flags, require, sha


def read(file):
    return json.loads(file.read_bytes())


def publish(path, contents):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        f.write(contents)
        f.flush()
        os.fsync(f.fileno())
    os.replace(f.name, path)


def write(file, data):
    publish(file, (json.dumps(data, allow_nan=False, indent=2, sort_keys=True) + "\n").encode())


def records(output, event):
    prefix = '{"event":"' + event + '",'
    return [json.loads(line) for line in output.splitlines() if line.startswith(prefix)]


def single(output, event):
    hits = records(output, event)
    require(len(hits) == 1, f"Expected one {event} record")
    return hits[0]


def preflight(binary, root, jobs):
    baselines, checked = {}, set()
    for job in jobs:
        settings = job["training"]
        for key in job["inputs"].keys() & settings.keys():
            require(not root.is_relative_to(settings[key]), f"Study output inside {key} input")
        cmd = [binary, "train", "--run-dir", root / job["path"], "--plan-only", *flags(settings)]
        result = subprocess.run(cmd, capture_output=True, text=True)
        require(not result.returncode, f"{job['path']} planning failed\n{result.stdout}{result.stderr}")
        plan = single(result.stdout, "plan")
        require(plan["validation_windows"], f"{job['path']} requires prepared validation data")
        require(job["benchmark"]["batch"] * plan["sequence"] <= 4096, "Benchmark batch too large")
        for suite in job["evaluation"]["suites"].values():
            check = (job["inputs"]["data"], digest(suite))
            if check not in checked:
                options = {k: v for k, v in suite.items() if k != "sha256"}
                result = subprocess.run([binary, "eval", "--validate-data", settings["data"],
                                         *flags(options)], capture_output=True, text=True)
                require(not result.returncode, f"Invalid suite {suite['input']}\n{result.stdout}{result.stderr}")
                checked.add(check)
        budget = settings["max_tokens"]
        epochs, tail = divmod(budget, plan["supervised"])
        batches = math.ceil(plan["windows"] / settings["batch"])
        estimated = epochs * batches + math.ceil(tail * batches / plan["supervised"])
        plan["estimated_training_flops"] = estimated * plan["train_flops"]
        job["plan"] = plan
        policy = {key: {k: v for k, v in suite.items() if k != "input"}
                  for key, suite in job["evaluation"]["suites"].items()}
        group = digest([job["inputs"]["data"], plan["dataset"], plan["tokenizer"], plan["sft"],
                        plan["sequence"], budget, job["evaluation"]["primary"], policy])[:16]
        job["group"] = group
        job["performance_group"] = digest([group, job["source"]["hardware"], plan["backend"],
                                            settings["workers"], job["benchmark"]])[:16]
        if job["baseline"]:
            require(baselines.setdefault(group, job["variant"]) == job["variant"],
                    "Only one baseline per comparison group")
        source = {k: v for k, v in job["source"].items() if k not in {"revision", "dirty"}}
        job["variant_id"] = digest([job["recipe"], job["inputs"], job["evaluation"],
                                    job["benchmark"], source, job["baseline"]])
        job["id"] = digest(job | dict(source=source))


def state_file(root, job):
    return root / ".control" / job["path"] / "state.json"


def status(root, job):
    file = state_file(root, job)
    if not file.is_file():
        return dict(status="pending", attempts=[], id=job["id"])
    state = read(file)
    require(state["id"] == job["id"], f"Different run at {job['path']}")
    return state


def merge(root, study, jobs):
    old = root / "manifest.json"
    known = {}
    if old.exists():
        saved = read(old)
        require(saved["version"] == 1 and saved["name"] == study, "Incompatible study")
        known = {j["path"]: j for j in saved["jobs"]}
    elif root.exists():
        require(all(p.name == ".lock" for p in root.iterdir()), f"Unmanaged directory {root}")
    for job in jobs:
        key = job["path"]
        if key in known:
            require(known[key]["id"] == job["id"],
                    f"Conflicting recipe at {key}. Use a new study or variant name.")
            job.update(known[key])
        else:
            require(not (root / key).exists() and not state_file(root, job).exists(),
                    f"Refusing to overwrite {root / key}")
            known[key] = job
    seen, identities = {}, {}
    for job in known.values():
        key = job["variant"].lower()
        require(identities.setdefault(key, job["variant_id"]) == job["variant_id"],
                f"Changed definition of {key}. Use a new study or variant name.")
        if job["baseline"]:
            require(seen.setdefault(job["group"], job["variant"]) == job["variant"],
                    "Another baseline already exists in this comparison group")
    return dict(version=1, name=study, jobs=list(known.values()))


def training_files(run, checkpoint):
    names = ["run.bin", "config.json", "metrics.jsonl", "checkpoints/latest",
             f"checkpoints/step-{checkpoint['step']:08}.lmba", "experiment.json"]
    if (run / "summary.json").exists():
        names.append("summary.json")
    return {n: sha(run / n) for n in names}


def intact(run, state):
    """Read-only verification also works offline without the trainer or original data."""
    try:
        return (training_files(run, state["checkpoint"]) == state["training_files"] and
                all(fingerprint(run / name) == receipt for name, receipt in state.get("outputs", {}).items()))
    except (KeyError, OSError, ValueError):
        return False


def committed(run, checkpoint):
    """Discard abandoned updates when a new invocation resumes an older snapshot."""
    rows = {}
    with (run / "metrics.jsonl").open("rb") as f:
        for line in f:
            if not line.strip():
                continue
            event = json.loads(line)
            step = event["step"]
            if event["event"] == "start":
                rows = {i: row for i, row in rows.items() if i <= step}
            elif event["event"] == "update":
                rows[step] = event
            elif event["event"] in {"validation", "checkpoint", "sampling"} and step in rows:
                rows[step][event["event"] + "_ms"] = event["duration_ms"]
                if event["event"] == "validation":
                    rows[step]["validation_loss"] = event["loss"]
    events = [rows[i] for i in range(1, checkpoint["step"] + 1)]
    require(events[-1]["tokens"] == checkpoint["tokens"] and
            events[-1]["microbatches"] == checkpoint["microbatches"] and
            events[-1]["input_tokens"] == checkpoint["inputs"], "Incomplete metrics history")
    return events


def training_metrics(run, job, state):
    checkpoint = state["checkpoint"]
    events = committed(run, checkpoint)
    costs = {k: sum(e.get(k, 0) for e in events)
             for k in ("step_ms", "loader_ms", "validation_ms", "checkpoint_ms", "sampling_ms")}
    attempts = [a for a in state["attempts"] if a["phase"] == "train"]
    peak = max((a.get("rss_bytes", 0) for a in attempts), default=0)
    plan = job["plan"]
    arrays = checkpoint["microbatches"] * job["training"]["batch"] * plan["sequence"]
    return dict(**costs, wall_ms=sum(a.get("wall_ms", 0) for a in attempts), peak_rss_bytes=peak or None,
                peak_device_bytes=None, input_tokens=checkpoint["inputs"], tokens=checkpoint["tokens"],
                padded_tokens=arrays - checkpoint["inputs"], steps=checkpoint["step"],
                microbatches=checkpoint["microbatches"], estimated_flops=plan["train_flops"] *
                checkpoint["microbatches"], tokens_per_second=checkpoint["tokens"] * 1000 / costs["step_ms"])


def latency(samples):
    ordered = sorted(samples)
    return dict(samples_ms=samples, median_ms=statistics.median(samples),
                p95_ms=ordered[math.ceil(0.95 * len(samples)) - 1])


class Run:
    def __init__(self, root, job, binary):
        self.job = job
        self.run = root / job["path"]
        self.file = state_file(root, job)
        self.binary = binary
        self.state = status(root, job)
        self.budget = job["training"]["max_tokens"]

    def save(self):
        write(self.file, self.state)

    def invoke(self, phase, *args):
        attempts = self.state["attempts"]
        log = self.file.parent / f"{len(attempts)+1:04}-{phase}.log"
        command = [str(self.binary), *map(str, args)]
        attempt = dict(phase=phase, command=command, log=log.name,
                       started=datetime.now(timezone.utc).isoformat())
        attempts.append(attempt)
        self.save()
        start = time.monotonic()
        with log.open("xb") as f, subprocess.Popen(command, stdout=f, stderr=subprocess.STDOUT) as child:
            try:
                # RUSAGE_CHILDREN would report the high-water mark across the
                # entire sweep.
                _, code, usage = os.wait4(child.pid, 0)
                child.returncode = os.waitstatus_to_exitcode(code)
                scale = 1 if platform.system() == "Darwin" else 1024
                attempt.update(code=child.returncode, rss_bytes=usage.ru_maxrss * scale)
            except BaseException:
                child.terminate()
                child.wait()
                raise
            finally:
                attempt["wall_ms"] = 1000 * (time.monotonic() - start)
                self.save()
        if child.returncode:
            with log.open("rb") as f:
                f.seek(max(0, log.stat().st_size - 800))
                raise ValueError(f"{phase} failed, see {log}\n{f.read().decode(errors='replace')}")
        if phase in {"train", "generation-export"}:
            return ""
        return log.read_text(errors="replace")

    def inspect(self):
        out = self.invoke("verify", "measure", "--run-dir", self.run, "--verify-only")
        snap = single(out, "checkpoint")
        require(snap["identity"] == self.job["plan"]["identity"] and snap["tokens"] <= self.budget,
                "Checkpoint incompatible with experiment plan")
        if "checkpoint" in self.state:
            old = self.state["checkpoint"]
            require(snap["step"] > old["step"] or old == snap, "Checkpoint changed or rolled back")
        self.state["checkpoint"] = snap
        self.save()
        return snap

    def train(self, steps):
        run = self.run
        latest = run / "checkpoints/latest"
        if run.exists():
            require(self.state.get("owned"), f"Unmanaged directory {run}")
            if (run / "experiment.json").exists():
                require(read(run / "experiment.json") == self.job, "Changed experiment record")
            if "training_files" in self.state:
                for file in ("config.json", "run.bin", "experiment.json"):
                    require(sha(run / file) == self.state["training_files"][file], f"Changed {file}")
        if not latest.exists():
            require("checkpoint" not in self.state, "Missing committed index")
            if run.exists():
                run.rename(self.file.parent / f"uncommitted-{len(self.state['attempts'])}")
            run.parent.mkdir(parents=True, exist_ok=True)
            self.state["owned"] = True
            args = flags(self.job["training"])
        else:
            done = self.inspect()["tokens"] == self.budget
            if self.state.get("trained"):
                require(done, "Previously completed run lost its final checkpoint")
                return
            # A killed write can leave one unterminated JSON record.
            log = run / "metrics.jsonl"
            with log.open("rb+") as f:
                f.seek(-1, os.SEEK_END)
                if f.read(1) != b"\n":
                    f.seek(0)
                    while line := f.readline():
                        if not line.endswith(b"\n"):
                            f.truncate(f.tell() - len(line))
                            break
            if done:
                return
            args = ["--resume-latest"]
        if steps:
            args += ["--steps", steps]
        self.invoke("train", "train", "--run-dir", run, *args)
        self.inspect()

    def cached(self, name):
        receipt = self.state.get("outputs", {}).get(name)
        path = self.run / name
        try:
            return receipt and path.exists() and fingerprint(path) == receipt
        except ValueError:
            return False

    def record(self, name):
        self.state.setdefault("outputs", {})[name] = fingerprint(self.run / name)
        self.save()

    def evaluate(self):
        run = self.run
        snap = self.state["checkpoint"]
        if not self.cached("validation.json"):
            result = single(self.invoke("validation", "evaluate", "--run-dir", run), "validation")
            require(result["step"] == snap["step"], "Validation step mismatch")
            result["perplexity"] = math.exp(result["loss"]) if result["loss"] < 709 else None
            write(run / "validation.json", result)
            self.record("validation.json")
        for suite, cfg in self.job["evaluation"]["suites"].items():
            name = "evaluations/" + suite
            if self.cached(name):
                continue
            require(sha(Path(cfg["input"])) == cfg["sha256"], f"Changed suite {suite}")
            dest = run / name
            dest.parent.mkdir(exist_ok=True)
            options = {k: v for k, v in cfg.items() if k != "sha256"}
            with tempfile.TemporaryDirectory(dir=dest.parent) as scratch:
                tmp = Path(scratch) / "eval"
                self.invoke("eval-" + suite, "eval", "--run-dir", run, "--output", tmp, *flags(options))
                require(read(tmp / "manifest.json")["archives"] == [
                    dict(step=snap["step"], checksum=snap["checksum"], training_tokens=self.budget)],
                    "Suite did not evaluate the final checkpoint")
                if dest.exists():
                    dest.rename(self.file.parent / f"{suite}-{len(self.state['attempts'])}")
                tmp.rename(dest)
            self.record(name)

    def generation(self, cfg):
        opts = self.job["training"]
        with tempfile.TemporaryDirectory(dir=self.file.parent) as scratch:
            source = ["--run-dir", self.run]
            if "model" in opts:
                export = Path(scratch) / "export"
                self.invoke("generation-export", "export", *source, "--output", export)
                source = (["--model", opts["model"], "--adapter", export]
                          if "adapter" in opts or "lora_rank" in opts else ["--model", export])
                source += ["--device", opts["device"], "--workers", opts["workers"]]
            out = self.invoke("generation", "generate", *source, "--prompt", cfg["prompt"],
                              "--repeat", cfg["warmup"] + cfg["repetitions"], "--ignore-eos",
                              "--timings", "--max-new-tokens", cfg["max_new_tokens"],
                              "--seed", opts["sample_seed"])
        rows = records(out, "generation")[cfg["warmup"]:]
        n = cfg["max_new_tokens"]
        require(len(rows) == cfg["repetitions"] and all(r["tokens"] == n for r in rows),
                "Incomplete generation timings")
        result = dict(total=latency([r["ms"] for r in rows]), first=latency([r["first_ms"] for r in rows]))
        if n > 1:
            result["decode"] = latency([(r["ms"] - r["first_ms"]) / (n-1) for r in rows])
        return result

    def benchmark(self):
        cfg = self.job["benchmark"]
        out = self.invoke("forward", "measure", "--run-dir", self.run,
                          *flags({k: cfg[k] for k in ("warmup", "batch", "repetitions")}))
        require(single(out, "checkpoint") == self.state["checkpoint"], "Stale benchmark")
        rows = records(out, "forward")
        require(len(rows) == cfg["repetitions"], "Incomplete forward timings")
        result = dict(version=1, config=cfg, checkpoint=self.state["checkpoint"],
                      backend=rows[0]["backend"], inputs=rows[0]["inputs"], forward_flops=rows[0]["flops"],
                      forward=latency([r["ms"] for r in rows]))
        if cfg["generation"]:
            result["generation"] = self.generation(cfg)
        name = f"benchmarks/measurement-{len(self.state['attempts']):04}.json"
        write(self.run / name, result)
        previous = self.state.get("benchmark")
        self.state["benchmark"] = name
        if previous:
            self.state["outputs"].pop(previous, None)
        self.record(name)

    def execute(self, steps, repeat=False):
        state = self.state
        run = self.run
        if state["status"] == "complete" and intact(run, state) and not repeat:
            return "skipped"
        if repeat:
            require(state["status"] == "complete" and intact(run, state), "Benchmark needs a verified run")
        state.update(status="running", error=None)
        self.save()
        try:
            if repeat:
                self.inspect()
            else:
                self.train(steps)
                if not (run / "experiment.json").exists():
                    write(run / "experiment.json", self.job)
                snap = state["checkpoint"]
                receipts = training_files(run, snap)
                if "training_files" in state and state.get("trained"):
                    require(receipts == state["training_files"], "Changed training artifacts")
                state["training_files"] = receipts
                state["trained"] = snap["tokens"] == self.budget
                state["training"] = training_metrics(run, self.job, state)
                self.save()
                if not state["trained"]:
                    require(steps, "Trainer stopped before the requested budget")
                    state["status"] = "partial"
                    return "partial"
                self.evaluate()
            if repeat or not state.get("benchmark") or not self.cached(state["benchmark"]):
                self.benchmark()
            measurement = dict(version=1, id=self.job["id"], checkpoint=state["checkpoint"],
                               training=state["training"], validation=read(run / "validation.json"),
                               benchmark=state["benchmark"], plan=self.job["plan"])
            write(run / "measurement.json", measurement)
            self.record("measurement.json")
            state["status"] = "complete"
            return "complete"
        except Exception as exc:
            state.update(status="complete" if repeat else "failed", error=str(exc))
            raise
        finally:
            self.save()
