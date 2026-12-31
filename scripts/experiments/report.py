"""Offline reports. Each independent observation is a replicate, never a batch."""
import csv
import io
import json
import math
import statistics
from collections import defaultdict
from functools import cache
from urllib.parse import quote

from .runner import committed, intact, publish, read, status, write


@cache
def critical95(df):
    """Invert the central Student t probability after t = sqrt(df) tan(theta)."""
    def integral(angle):
        # Integral from 0 to angle of cos(x) ** (df - 1), by parts.
        sine, cosine = math.sin(angle), math.cos(angle)
        value = angle if df % 2 else sine
        for n in range(2 if df % 2 else 3, df, 2):
            value = (sine * cosine ** (n-1) + (n-1) * value) / n
        return value

    lo, hi = 0.0, math.pi / 2
    target = 0.95 * integral(hi)
    for _ in range(54):
        mid = (lo + hi) / 2
        if integral(mid) < target:
            lo = mid
        else:
            hi = mid
    return math.sqrt(df) * math.tan(hi)


def summary(values):
    n = len(values)
    mean = statistics.fmean(values) if n else None
    sd = statistics.stdev(values) if n > 1 else None
    radius = critical95(n-1) * sd / math.sqrt(n) if sd is not None else None
    return dict(n=n, mean=mean, median=statistics.median(values) if n else None, sd=sd,
                low=mean-radius if radius is not None else None,
                high=mean+radius if radius is not None else None)


def higher(metric):
    return metric.endswith((".accuracy", ".mean_margin", ".tokens_per_second"))


def performance(metric):
    return metric.endswith(("_ms", "_bytes", ".tokens_per_second"))


def suite_metrics(run, suites):
    for key in suites:
        data = read(run / "evaluations" / key / "summary.json")["checkpoints"][0]
        for group in data["groups"]:
            suffix = "".join(f"/{k}={quote(group[k], safe='')}"
                             for k in ("language", "category") if k in group)
            prefix = f"{key}.{group['task']}{suffix}"
            for field in ("mean_nll", "bits_per_byte", "perplexity"):
                if group.get(field) is not None:
                    yield f"{prefix}.{field}", group[field]
            for part in ("sum", "mean"):
                for field in ("accuracy", "mean_margin"):
                    if group.get(part, {}).get(field) is not None:
                        yield f"{prefix}.{part}.{field}", group[part][field]


def collect(root, job):
    run = root / job["path"]
    state = status(root, job)
    plan, opts = job["plan"], job["training"]
    label = state["status"]
    if label in ("complete", "partial") and not intact(run, state):
        label = "invalid"
    row = {k: job[k] for k in ("group", "performance_group", "variant", "seed", "path",
                              "baseline", "dataset", "id")}
    row.update(job["streams"], status=label, error=state.get("error"), device=opts["device"],
               primary=job["evaluation"]["primary"], max_tokens=opts["max_tokens"],
               tokens=state.get("checkpoint", {}).get("tokens"), revision=job["source"]["revision"],
               source_sha256=job["source"]["source_sha256"], dataset_id=plan["dataset"],
               tokenizer_id=plan["tokenizer"], sequence=plan["sequence"], sft=plan["sft"],
               architecture=opts.get("architecture", "lora" if plan["frozen"] and
                                     ("lora_rank" in opts or "adapter" in opts) else "llama"))
    row["metrics"] = {}
    curves = []
    if label not in ("complete", "partial"):
        return row, curves
    elapsed = 0
    for event in committed(run, state["checkpoint"]):
        elapsed += event["step_ms"]
        curves.append(dict(path=row["path"], group=row["group"], step=event["step"],
                           tokens=event["tokens"], input_tokens=event["input_tokens"],
                           training_ms=elapsed, estimated_flops=event["microbatches"] * plan["train_flops"],
                           train_loss=event["loss"], lr=event["lr"],
                           validation_loss=event.get("validation_loss")))
    if label == "partial":
        return row, curves
    validation = read(run / "validation.json")
    bench = read(run / state["benchmark"])
    metrics = row["metrics"]
    for field in ("loss", "perplexity", "duration_ms"):
        metrics["validation." + field] = validation[field]
    if state["checkpoint"]["best_step"]:
        metrics["validation.best_loss"] = state["checkpoint"]["best_loss"]
        metrics["validation.best_step"] = state["checkpoint"]["best_step"]
    metrics.update(suite_metrics(run, job["evaluation"]["suites"]))
    for field in ("parameters", "frozen", "trainable", "effective_depth", "layers", "planned_bytes",
                  "workspace_bytes", "checkpoint_bytes"):
        metrics["model." + field] = plan[field]
    metrics.update({"training." + key: value for key, value in state["training"].items()})
    metrics["forward.flops"] = bench["forward_flops"]
    if "generation" in bench and bench["generation"]["total"]["median_ms"] > 0:
        metrics["generation.tokens_per_second"] = (bench["config"]["max_new_tokens"] * 1000 /
                                                   bench["generation"]["total"]["median_ms"])
    for key in ("median_ms", "p95_ms"):
        metrics["forward." + key] = bench["forward"][key]
        for metric, times in bench.get("generation", {}).items():
            metrics[f"generation.{metric}.{key}"] = times[key]
    curves[-1]["validation_loss"] = validation["loss"]
    return row, curves


def value(row, metric):
    return row["metrics"].get(metric)


def pair(metric, candidates, baseline):
    ref = {r["seed"]: r for r in baseline}
    delta, relative, matched = [], [], []
    for r in candidates:
        b = ref.get(r["seed"])
        if b is None or any(b[k] != r[k] for k in ("init_seed", "data_seed", "dropout_seed", "sample_seed")):
            continue
        if performance(metric) and b["performance_group"] != r["performance_group"]:
            continue
        x, y = value(r, metric), value(b, metric)
        if x is None or y is None:
            continue
        matched.append(r["seed"])
        delta.append(x-y)
        if y != 0:
            relative.append(100 * (x-y) / abs(y))
    sign = 1 if higher(metric) else -1
    return dict(**summary(delta), baseline=baseline[0]["variant"], matched=matched,
                wins=sum(sign*d > 0 for d in delta), ties=delta.count(0),
                mean_percent=statistics.fmean(relative) if relative else None, percent_n=len(relative))


def aggregate(runs):
    groups = defaultdict(lambda: defaultdict(list))
    for row in runs:
        groups[row["group"]][row["variant"]].append(row)
    aggregates, paired, overview = [], [], []
    for group, variants in sorted(groups.items()):
        baseline = next((v for v in variants.values() if v[0]["baseline"]), next(iter(variants.values())))
        for row in baseline:
            row["baseline"] = True
        primary = next(iter(variants.values()))[0]["primary"]
        sign = -1 if higher(primary) else 1
        seeds = {r["seed"] for rows in variants.values() for r in rows}
        leaders = []
        for variant, rows in sorted(variants.items()):
            first = rows[0]
            key = dict(group=group, variant=variant, planned=len(rows))
            metrics = {primary}.union(*(r["metrics"] for r in rows))
            results = {}
            for metric in sorted(metrics):
                nums = [value(r, metric) for r in rows if value(r, metric) is not None]
                stats = summary(nums)
                results[metric] = stats
                label = dict(**key, metric=metric, direction="max" if higher(metric) else "min",
                             performance_group=first["performance_group"] if performance(metric) else None)
                aggregates.append(label | stats)
                if baseline and not first["baseline"]:
                    paired.append(label | pair(metric, rows, baseline))
            leaders.append(dict(**key, dataset=first["dataset"], primary=primary,
                                performance_group=first["performance_group"], **results[primary],
                                baseline=first["baseline"], rank=None, pareto=None,
                                missing_seeds=sorted(seeds - {r["seed"] for r in rows
                                                             if value(r, primary) is not None}),
                                means={k: stat["mean"] for k, stat in results.items()}))
        eligible = [r for r in leaders if not r["missing_seeds"]]
        for r in eligible:
            r["rank"] = 1 + sum(sign*q["mean"] < sign*r["mean"] for q in eligible)
            def costs(item):
                return [sign*item["mean"], *(item["means"][k] for k in
                        ("training.estimated_flops", "training.peak_rss_bytes", "forward.median_ms"))]
            if None not in costs(r):
                r["pareto"] = not any(
                    all(x <= y for x, y in zip(costs(q), costs(r))) and costs(q) != costs(r)
                    for q in eligible if q["performance_group"] == r["performance_group"]
                    and None not in costs(q))
        overview.extend(sorted(leaders, key=lambda r: r["rank"] or math.inf))
    return overview, aggregates, paired


def fmt(x):
    return "—" if x is None else f"{x:.6g}"


def interval(row):
    return "—" if row["low"] is None else f"[{fmt(row['low'])}, {fmt(row['high'])}]"


def markdown(report):
    lines = [f"# {report['name']}", "",
             "Each observation is one replicate. Intervals use Student’s t with 95% confidence. "
             "Fewer than five replicates give especially uncertain estimates. "
             "Only complete seed sets are ranked. A dash indicates unavailable data.", ""]
    for group in sorted({r["group"] for r in report["overview"]}):
        rows = [r for r in report["overview"] if r["group"] == group]
        job = next(r for r in report["runs"] if r["group"] == group)
        metric = job["primary"]
        direction = "higher" if higher(metric) else "lower"
        lines += [f"## {job['dataset']} · {job['max_tokens']:,} supervised tokens · {group}", "",
                  f"Tokenizer {job['tokenizer_id']} · context {job['sequence']} · "
                  f"{metric} ({direction} is better)", "",
                  "| Rank | Variant | n / planned | Mean | SD | 95% CI | Parameters | Trainable | "
                  "Training FLOPs | Update ms | Peak RSS bytes | Forward ms | Pareto |",
                  "|---:|:---|---:|---:|---:|:---|---:|---:|---:|---:|---:|---:|:---|"]
        for r in rows:
            columns = [fmt(r["rank"]), r["variant"], f"{r['n']} / {r['planned']}", fmt(r["mean"]),
                       fmt(r["sd"]), interval(r)]
            columns += [fmt(r["means"].get(key)) for key in
                        ("model.parameters", "model.trainable", "training.estimated_flops",
                         "training.step_ms", "training.peak_rss_bytes", "forward.median_ms")]
            columns.append({None: "—", True: "yes", False: "no"}[r["pareto"]])
            lines.append("| " + " | ".join(columns) + " |")
        lines += ["", "Training FLOPs are estimated. Forward latency averages the warmed median "
                  "for each run. Pareto comparisons use quality, FLOPs, peak RSS and latency "
                  "within the same hardware and workload group.", ""]
        for r in rows:
            if r["missing_seeds"]:
                lines.append(f"- {r['variant']} is missing seeds {r['missing_seeds']}.")
        if any("generation.total.median_ms" in r["means"] for r in rows):
            lines += ["", "### Warm generation", "",
                      "| Variant | Workload group | First token ms | Decode ms per token | Total ms | Tokens/s |",
                      "|:---|:---|---:|---:|---:|---:|"]
            for r in rows:
                timings = [fmt(r["means"].get("generation." + field)) for field in
                           ("first.median_ms", "decode.median_ms", "total.median_ms", "tokens_per_second")]
                lines.append("| " + " | ".join([r["variant"], r["performance_group"], *timings]) + " |")
        diffs = [p for p in report["paired"] if p["group"] == group and p["metric"] == metric]
        if diffs:
            lines += ["", f"### Paired differences from {diffs[0]['baseline']}", "",
                      "Differences subtract the baseline from the variant. Only matching seed streams "
                      "contribute.", "", "| Variant | Pairs | Wins | Mean difference | SD | 95% CI | Mean % |",
                      "|:---|---:|---:|---:|---:|:---|---:|"]
            for r in diffs:
                lines.append(f"| {r['variant']} | {r['n']} | {r['wins']} | {fmt(r['mean'])} | "
                             f"{fmt(r['sd'])} | {interval(r)} | {fmt(r['mean_percent'])} |")
        lines.append("")
    incomplete = [r for r in report["runs"] if r["status"] != "complete"]
    if incomplete:
        lines += ["## Unavailable runs", ""]
        lines += [f"- {r['path']} ({r['status']})" for r in incomplete]
    return "\n".join(lines) + "\n"


def write_csv(path, rows, fallback):
    fields = list(dict.fromkeys(k for row in rows for k in row)) or fallback
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=fields)
    writer.writeheader()
    for row in rows:
        writer.writerow({k: json.dumps(v) if isinstance(v, list) else v for k, v in row.items()})
    publish(path, stream.getvalue().encode())


def compare(root, manifest):
    runs, curves = [], []
    for job in manifest["jobs"]:
        row, events = collect(root, job)
        runs.append(row)
        curves.extend(events)
    overview, aggregates, paired = aggregate(runs)
    report = dict(version=1, name=manifest["name"], runs=runs, overview=overview,
                  aggregates=aggregates, paired=paired)
    write(root / "report.json", report)
    publish(root / "report.md", markdown(report).encode())
    flat = [{k: v for k, v in r.items() if k != "metrics"} | r["metrics"] for r in runs]
    write_csv(root / "runs.csv", flat, ["path", "status"])
    write_csv(root / "aggregates.csv", aggregates, ["group", "variant", "metric"])
    write_csv(root / "paired.csv", paired, ["group", "variant", "baseline", "metric", "n"])
    write_csv(root / "curves.csv", curves, ["path", "step", "tokens"])
    return report
