"""Command line interface for local studies."""
import argparse
import fcntl
import hashlib
import json
import sys
from contextlib import contextmanager
from pathlib import Path

from .report import compare
from .runner import Run, intact, merge, preflight, publish, read, status, write
from .spec import BINARY, ROOT, expand, fingerprint, provenance, require


def arguments():
    parser = argparse.ArgumentParser(prog="scripts/experiment", description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    for name, help_text in [
        ("plan", "validate and expand TOML without creating a study"),
        ("run", "start or resume a local TOML study"),
        ("status", "inspect saved runs without modifying them"),
        ("compare", "rebuild JSON, CSV and Markdown reports offline"),
        ("benchmark", "remeasure verified final checkpoints"),
    ]:
        sub = commands.add_parser(name, help=help_text)
        if name in {"plan", "run"}:
            sub.add_argument("config", type=Path)
            sub.add_argument("--root", type=Path, default=ROOT / "experiments",
                             help="parent directory for studies")
        else:
            sub.add_argument("directory", type=Path)
        if name in {"plan", "run", "benchmark"}:
            sub.add_argument("--binary", type=Path, default=BINARY)
        if name != "compare":
            sub.add_argument("--seed", type=int, action="append")
            sub.add_argument("--variant", action="append", help="variant or expanded name")
        if name in {"plan", "status"}:
            sub.add_argument("--json", action="store_true")
        if name == "run":
            sub.add_argument("--retry-failed", action="store_true")
            sub.add_argument("--dry-run", action="store_true")
            sub.add_argument("--steps", type=int, help="cap additional updates per selected job")
    args = parser.parse_args()
    if hasattr(args, "binary"):
        args.binary = args.binary.resolve()
    if args.action == "run" and args.steps is not None and args.steps < 1:
        parser.error("--steps must be positive")
    return args


@contextmanager
def lock(root):
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".lock").open("a") as file:
        try:
            fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError(f"Study is busy {root}") from None
        yield


def selected(args, jobs):
    seeds, names = set(args.seed or []), set(args.variant or [])
    require(seeds <= {j["seed"] for j in jobs}, "Unknown replicate")
    require(names <= {j[k] for j in jobs for k in ("variant", "label")}, "Unknown variant")
    matched = [j for j in jobs if (not seeds or j["seed"] in seeds) and
               (not names or names.intersection([j["variant"], j["label"]]))]
    require(matched, "No matching runs")
    return matched


def show(root, jobs, as_json):
    rows = []
    for job in jobs:
        state = status(root, job)
        current = state["status"]
        if current == "complete" and not intact(root / job["path"], state):
            current = "invalid"
        tokens = state.get("checkpoint", {}).get("tokens", 0)
        rows.append(job | dict(status=current, tokens=tokens, error=state.get("error")))
        if not as_json:
            plan = job["plan"]
            print(f"{job['path']}  {current}  {tokens}/{job['training']['max_tokens']} tokens  "
                  f"{plan['trainable']}/{plan['parameters']} trainable  "
                  f"~{plan['estimated_training_flops']:.4g} FLOPs  {plan['planned_bytes']} bytes")
    if as_json:
        print(json.dumps(dict(version=1, jobs=rows), allow_nan=False))


def launch(args, root, jobs, manifest):
    repeat = args.action == "benchmark"
    if repeat:
        source = provenance(args.binary)
        for job in jobs:
            require(all(job["source"][k] == source[k] for k in ("executable_sha256", "hardware",
                                                                "source_sha256")),
                    f"Changed benchmark environment for {job['path']}")
            for k in ("data", "model"):
                if k in job["inputs"]:
                    require(fingerprint(Path(job["training"][k])) == job["inputs"][k], f"Changed {k}")
    failures = 0
    for job in jobs:
        work = Run(root, job, args.binary)
        if work.state["status"] == "failed" and not getattr(args, "retry_failed", False):
            print(job["path"], "failed previously, use --retry-failed", file=sys.stderr)
            failures += 1
            continue
        try:
            outcome = work.execute(getattr(args, "steps", None), repeat)
            print(job["path"], outcome, flush=True)
        except (OSError, ValueError, KeyError, ArithmeticError) as exc:
            print(job["path"], exc, file=sys.stderr)
            failures += 1
    compare(root, manifest)
    print(root / "report.md")
    return int(bool(failures))


def dispatch(args):
    if args.action in {"run", "plan"}:
        study, document, jobs = expand(args.config, args.binary)
        root = args.root.resolve() / study
        subset = selected(args, jobs)
        preflight(args.binary, root, jobs)
        if args.action == "plan" or args.dry_run:
            merge(root, study, jobs)
            show(root, subset, getattr(args, "json", False))
            return 0
        with lock(root):
            manifest = merge(root, study, jobs)
            publish(root / "configs" / (hashlib.sha256(document).hexdigest() + ".toml"), document)
            publish(root / "experiment.toml", document)
            write(root / "manifest.json", manifest)
            return launch(args, root, subset, manifest)
    root = args.directory.resolve()
    require((root / "manifest.json").is_file(), f"Missing study manifest at {root}")
    if args.action == "status":
        show(root, selected(args, read(root / "manifest.json")["jobs"]), args.json)
        return 0
    with lock(root):
        manifest = read(root / "manifest.json")
        if args.action == "benchmark":
            return launch(args, root, selected(args, manifest["jobs"]), manifest)
        compare(root, manifest)
        print(root / "report.md")
        return 0


def main():
    try:
        sys.exit(dispatch(arguments()))
    except (ValueError, OSError, KeyError, ArithmeticError) as exc:
        sys.exit(f"experiment failed\n{exc}")
    except KeyboardInterrupt:
        sys.exit("Interrupted. Rerun the study to resume committed work.")
