"""Expand TOML into stable, content-addressed managed training recipes."""
import hashlib
import itertools
import json
import math
import os
import platform
import re
import subprocess
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BINARY = ROOT / "examples/corpus/build/release/corpus"
STREAMS = ("init_seed", "data_seed", "dropout_seed", "sample_seed")
PATHS = {"model", "adapter", "init_from", "source_data"}
BOOL = {"freeze_embeddings", "no_decay_bias_norm", "recompute"}
INT = set("""max_tokens batch accumulate workers width heads layers iterations eval_every save_every
             keep_last warmup_tokens freeze_layers lora_rank sample_every sample_top_k
             sample_max_new_tokens memory_limit_mib""".split()) | set(STREAMS)
FLOAT = set("""lr min_lr weight_decay clip dropout intermediate_weight embedding_lr_multiplier lora_alpha
               sample_temperature sample_top_p""".split())
STR = PATHS | {"dataset", "device", "architecture", "schedule", "lora_targets"}
FIELDS = BOOL | INT | FLOAT | STR | {"sample_prompts"}
DEFAULTS = dict(batch=4, accumulate=1, device="cpu", workers=1, lr=0.001, min_lr=0.0,
                weight_decay=0.01, clip=1.0, warmup_tokens=0, schedule="constant",
                eval_every=0, save_every=0, keep_last=3, recompute=False)
LOCAL = dict(architecture="transformer", width=32, heads=2, layers=1, iterations=1, dropout=0.0)
BENCH = dict(batch=1, warmup=5, repetitions=20, generation=False, prompt="", max_new_tokens=8)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(value):
    data = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(data).hexdigest()


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def fingerprint(path):
    if path.is_file():
        return sha(path)
    files = {str(p.relative_to(path)): sha(p) for p in path.rglob("*") if p.is_file()}
    require(files, f"Missing or empty input {path}")
    return digest(files)


def provenance(binary):
    require(binary.is_file(), f"Build examples/corpus first. Missing {binary}")
    sources = [ROOT / n for n in ("yugo.toml", "scripts/revision", "scripts/experiment")]
    for folder in ("src", "packages", "examples/corpus", "scripts/experiments"):
        for path in (ROOT / folder).rglob("*"):
            if not set(path.relative_to(ROOT).parts) & {"build", ".yugo", "tests"} and (
                path.suffix in {".py", ".yugo", ".metal", ".c", ".h"} or
                path.name in {"yugo.toml", "yugo.lock"}
            ):
                sources.append(path)
    tree = digest({str(p.relative_to(ROOT)): sha(p) for p in sources})
    try:
        def git(*args):
            return subprocess.check_output(["git", *args], cwd=ROOT, text=True,
                                           stderr=subprocess.DEVNULL).strip()
        revision, dirty = git("rev-parse", "HEAD"), bool(git("status", "--porcelain"))
    except (FileNotFoundError, subprocess.CalledProcessError):
        revision, dirty = None, None
    chip = platform.processor()
    if platform.system() == "Darwin":
        result = subprocess.run(["/usr/sbin/sysctl", "-n", "machdep.cpu.brand_string"],
                                capture_output=True, text=True)
        chip = result.stdout.strip() or chip
    elif Path("/proc/cpuinfo").exists():
        chip = next((s.split(":")[-1].strip() for s in Path("/proc/cpuinfo").read_text().splitlines()
                     if s.startswith("model name")), chip)
    return dict(revision=revision, dirty=dirty, source_sha256=tree, executable_sha256=sha(binary),
                hardware=dict(os=platform.platform(), machine=platform.machine(),
                              processor=chip, cpus=os.cpu_count()))


def table(value, allowed, where):
    require(type(value) is dict, f"Expected [{where}]")
    unknown = value.keys() - set(allowed)
    require(not unknown, f"Unknown keys in {where} {sorted(unknown)}")
    return value


def name(value):
    require(type(value) is str and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}", value),
            f"Invalid name {value!r}")
    return value


def integer(value, field, minimum=0, maximum=2**63-1):
    require(type(value) is int and minimum <= value <= maximum,
            f"{field} must be an integer in [{minimum}, {maximum}]")


def string(value):
    return type(value) is str and "\0" not in value


def validate(options):
    for field, value in options.items():
        if field in BOOL:
            require(type(value) is bool, f"{field} must be boolean")
        elif field in INT:
            integer(value, field)
        elif field in FLOAT:
            require(type(value) in (int, float) and math.isfinite(value) and value >= 0,
                    f"Invalid {field}")
        elif field in STR:
            require(string(value) and value, f"Invalid {field}")
        else:
            require(type(value) is list and value and all(map(string, value)), "Invalid sample_prompts")


def training(options, datasets):
    validate(options)
    require(options.get("dataset") in datasets, "Specify a declared training dataset")
    integer(options.get("max_tokens"), "max_tokens", 1)
    options = DEFAULTS | options
    integer(options["workers"], "workers", 1, 64)
    for k in ("batch", "accumulate", "keep_last"):
        integer(options[k], k, 1)
    if "sample_every" in options:
        integer(options["sample_every"], "sample_every", 1)
    if "intermediate_weight" in options:
        require(options["intermediate_weight"] < 1 and
                options.get("architecture") == "looped-transformer" and
                options.get("iterations", 1) > 1 and "model" not in options,
                "intermediate_weight must be in [0, 1) with at least two looped passes")
    if "model" in options:
        require(not (options.keys() & (LOCAL.keys() | {"init_from", "source_data", "sample_every"})),
                "Imported models cannot use local layout, transfer or interval samples")
        require(not ("adapter" in options and any(k.startswith("lora_") for k in options)),
                "Use adapter or a fresh LoRA recipe")
    else:
        require("adapter" not in options and not any(k.startswith("lora_") for k in options),
                "LoRA requires model")
        require("source_data" not in options or "init_from" in options, "source_data needs init_from")
        options = LOCAL | options
    return {k: float(v) if k in FLOAT else v for k, v in options.items()}


def seed_streams(rep, options):
    def derive(field):
        key = f"limba-experiment-v1/{field}/{rep}".encode()
        return int.from_bytes(hashlib.sha256(key).digest()[:8], "big") & (2**63-1)
    return {k: options.get(k, derive(k)) for k in STREAMS}


def flags(options):
    args = []
    for key, value in sorted(options.items()):
        flag = "--" + key.replace("_", "-")
        if key == "sample_prompts":
            for prompt in value:
                args.extend(["--sample-prompt", prompt])
        elif type(value) is bool:
            if value:
                args.append(flag)
        elif key != "sample_seed" or "sample_every" in options:
            args.extend([flag, str(value)])
    return args


def evaluation(cfg, base):
    table(cfg, {"primary", "suites"}, "evaluation")
    suites = {}
    metrics = {"validation.loss", "validation.perplexity"}
    definitions = cfg.get("suites", {})
    require(type(definitions) is dict, "Expected evaluation.suites")
    for key, item in sorted(definitions.items()):
        name(key)
        require(key.lower() not in {s.lower() for s in suites}, "Duplicate suite")
        table(item, {"input", "boundary", "stride", "tokens"}, key)
        require(string(item.get("input")), f"Specify input for suite {key}")
        path = (base / item["input"]).resolve(strict=True)
        suite = dict(boundary="strict", tokens=False) | item | dict(input=str(path), sha256=sha(path))
        require(suite["boundary"] in ("strict", "separate") and type(suite["tokens"]) is bool,
                f"Invalid evaluation settings for {key}")
        if "stride" in suite:
            integer(suite["stride"], "stride", 1)
        suites[key] = suite
        tasks = set()
        with path.open(encoding="utf-8") as f:
            for i, line in enumerate(f, 1):
                obj = json.loads(line)
                require(type(obj) is dict and obj.get("task") in (
                    "text", "continuation", "multiple_choice", "minimal_pair"), f"{path} line {i}")
                tasks.add(obj["task"])
        require(tasks, f"Empty suite {key}")
        for task in tasks:
            fields = (["mean_nll", "bits_per_byte", "perplexity"] if task in ("text", "continuation")
                      else [f"{kind}.{stat}" for kind in ("sum", "mean")
                            for stat in ("accuracy", "mean_margin")])
            metrics.update(f"{key}.{task}.{field}" for field in fields)
    primary = cfg.get("primary", "validation.loss")
    require(string(primary) and primary in metrics, f"Unknown primary metric {primary!r}")
    return dict(primary=primary, suites=suites)


def expand(path, binary):
    base = path.resolve().parent
    doc = path.read_bytes()
    cfg = table(tomllib.loads(doc.decode()), {"version", "name", "seeds", "datasets", "training",
                                            "variants", "evaluation", "benchmark"}, "study")
    integer(cfg.get("version"), "version", 1, 1)
    study = name(cfg.get("name"))
    reps = cfg.get("seeds")
    require(type(reps) is list and reps, "Specify a nonempty seeds array")
    for rep in reps:
        integer(rep, "seed")
    require(len(set(reps)) == len(reps), "Duplicate seed")
    datasets = {}
    require(type(cfg.get("datasets")) is dict, "Specify datasets")
    for key, item in cfg["datasets"].items():
        table(item, {"path"}, name(key))
        require(string(item.get("path")), f"Missing dataset path for {key}")
        datasets[key] = str((base / item["path"]).resolve(strict=True))
    common = table(cfg.get("training", {}), FIELDS, "training")
    validate(common)
    ev = evaluation(cfg.get("evaluation", {}), base)
    bench = BENCH | table(cfg.get("benchmark", {}), BENCH, "benchmark")
    for field in ("batch", "warmup", "repetitions", "max_new_tokens"):
        integer(bench[field], field, 1, 100000)
    require(type(bench["generation"]) is bool and string(bench["prompt"]), "Invalid benchmark")
    source = provenance(binary)
    variants = cfg.get("variants")
    require(type(variants) is dict and variants, "Specify variants")
    used, recipes, contents, jobs = set(), set(), {}, []
    for label, variant in sorted(variants.items()):
        table(variant, FIELDS | {"baseline", "grid"}, name(label))
        baseline = variant.pop("baseline", False)
        require(type(baseline) is bool, f"Invalid baseline for {label}")
        grid = table(variant.pop("grid", {}), FIELDS - {"sample_prompts"}, f"{label}.grid")
        validate(variant)
        keys = sorted(grid)
        for k in keys:
            require(type(grid[k]) is list and grid[k] and k not in variant, f"Invalid grid axis {k}")
        for values in itertools.product(*(grid[k] for k in keys)):
            point = dict(zip(keys, values))
            opts = training(common | variant | point, datasets)
            dataset = opts.pop("dataset")
            opts["data"] = datasets[dataset]
            inputs = {}
            for k in sorted((PATHS | {"data"}) & opts.keys()):
                file = (base / opts[k]).resolve(strict=True)
                require(not (k == "data" and not (file / "manifest").is_file()),
                        f"Expected a prepared corpus at {file}")
                opts[k] = str(file)
                if file not in contents:
                    contents[file] = fingerprint(file)
                inputs[k] = contents[file]
            inputs["tokenizer"] = sha(Path(opts["data"]) / "tokenizer")
            tag = label
            if point:
                suffix = "-".join(f"{k}-{v}" for k, v in point.items())
                tag += "-" + re.sub(r"[^a-zA-Z0-9_-]", "_", suffix)[:70] + "-" + digest(point)[:10]
            require(tag.lower() not in used, f"Duplicate variant {tag}")
            used.add(tag.lower())
            recipe = digest(opts)
            require(recipe not in recipes, f"Duplicate expanded settings for {tag}")
            recipes.add(recipe)
            for rep in sorted(reps):
                streams = seed_streams(rep, opts)
                settings = opts | streams | dict(exact_tokens=True, log_every=1)
                jobs.append(dict(version=1, study=study, variant=tag, label=label, seed=rep,
                                 path=f"{tag}/seed-{rep:02}", baseline=baseline, dataset=dataset,
                                 inputs=inputs, training=settings, streams=streams, grid=point, recipe=recipe,
                                 evaluation=ev, benchmark=bench, source=source))
    return study, doc, jobs
