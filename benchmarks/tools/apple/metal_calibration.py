#!/usr/bin/env python3
"""Capture Metal placement samples and fit conservative, versioned costs.

    metal_calibration.py capture BINARY OUTPUT   # one shape per fresh process, then fit
    metal_calibration.py fit CAPTURE.jsonl (--output-dir DIR | --install)

Build the selected workload's BINARY against the packaged provider being
calibrated. Records come from dataframe_metal.calibration_capture, which
verifies CPU and direct GPU
answers before timing. Publish to a new content-addressed filename; the CPU
placement cache deliberately retains a file's first models.
"""
import argparse
from collections import defaultdict
import hashlib
from itertools import product
import json
import math
import os
from pathlib import Path
import random
from statistics import median
import subprocess
import sys
from tempfile import NamedTemporaryFile

SCHEMA_VERSION = 2
IDENTITY_FIELDS = {"runtime_build_id", "device", "host", "workers"}


def _positive(value):
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
        and value > 0
    )


def _envelope(points, upper):
    slopes = [
        (y2 - y1) / (x2 - x1)
        for i, (x1, y1) in enumerate(points)
        for x2, y2 in points[i + 1 :]
        if x2 != x1
    ]
    slope = max(0.0, median(slopes))
    if not upper:
        slope = min(slope, min(y / x for x, y in points))
    residuals = [y - slope * x for x, y in points]
    fixed = max(0.0, max(residuals) if upper else min(residuals))
    # Reserve extra headroom beyond the observed envelopes.
    margin = 1.1 if upper else 0.9
    return {"fixed_ns": fixed * margin, "row_ns": slope * margin}


def _typical(points):
    """Robust affine fit with nonnegative coefficients, including boundary refits."""
    slopes = [
        (y2 - y1) / (x2 - x1)
        for i, (x1, y1) in enumerate(points)
        for x2, y2 in points[i + 1 :]
        if x2 != x1
    ]
    slope = max(0.0, median(slopes))
    fixed = median(y - slope * x for x, y in points)
    if fixed < 0:
        fixed = 0.0
        slope = median(y / x for x, y in points)
    return {"fixed_ns": fixed, "row_ns": slope}


def _relative_upper_bound(points):
    """Least average relative excess for a nonnegative affine upper bound.

    Sum((fixed + slope * x) / y) is proportional to the line's height at
    the mean x weighted by 1/y. A supporting line of the upper hull at
    that point minimizes the objective while covering every training cost.
    Including (0, 0) enforces a nonnegative intercept.
    """
    hull = [(0, 0.0)]
    for x, y in points:
        while len(hull) >= 2:
            x0, y0 = hull[-2]
            x1, y1 = hull[-1]
            if (y1 - y0) * (x - x1) > (y - y1) * (x1 - x0):
                break
            hull.pop()
        hull.append((x, y))
    pivot = sum(x / y for x, y in points) / sum(1 / y for _, y in points)
    for (x0, y0), (x1, y1) in zip(hull, hull[1:]):
        if x1 >= pivot:
            slope = max(0.0, (y1 - y0) / (x1 - x0))
            break
    fixed = max(0.0, max(y - slope * x for x, y in points))
    return {"fixed_ns": fixed, "row_ns": slope}


def _ns(model, rows):
    return model["fixed_ns"] + model["row_ns"] * rows


def _materialized_cpu_ranges(pipelines):
    """An executor preference, valid only where every contributing layout was measured."""
    ranges = {}
    for pipeline, entries in pipelines.items():
        # A legacy capture could be contrary evidence for any family.
        if any(
            not isinstance(e.get("cpu_layout_family"), str) or not e["cpu_layout_family"]
            for e in entries
        ):
            continue
        families = defaultdict(list)
        for entry in entries:
            families[entry["cpu_layout_family"]].append(entry)
        for family, members in families.items():
            layouts = defaultdict(list)
            for entry in members:
                layouts[entry["key"]].append(entry["rows"])
            if len(layouts) < 2 or not all(
                "cpu_materialized_ns" in e
                and all(m < s for m, s in zip(e["cpu_materialized_ns"], e["cpu_ns"]))
                for e in members
            ):
                continue
            first = max(min(scales) for scales in layouts.values())
            last = min(max(scales) for scales in layouts.values())
            if first <= last:
                ranges[pipeline + "|" + family] = {
                    "min_rows": first, "max_rows": last
                }
    return ranges


def fit(records, *, allow_sparse_density=False):
    identity = None
    grouped = defaultdict(list)
    skipped = []
    for record in records:
        if record.get("schema_version") != SCHEMA_VERSION:
            raise ValueError("unsupported capture schema")
        current = record.get("identity", {})
        if set(current) != IDENTITY_FIELDS or not all(
            current.get(k) for k in IDENTITY_FIELDS
        ):
            raise ValueError("missing calibration identity")
        runtime = current["runtime_build_id"]
        if (
            not isinstance(runtime, str)
            or not runtime.startswith("dataframe-mojo-metal-v2;cpu=")
            or ";metal=" not in runtime
            or "development" in runtime
        ):
            raise ValueError("capture requires identified CPU and Metal builds")
        if (
            not isinstance(current["workers"], int)
            or isinstance(current["workers"], bool)
            or current["workers"] < 1
        ):
            raise ValueError("invalid CPU worker budget")
        if identity is None:
            identity = current
        elif current != identity:
            raise ValueError(
                "mixed build, hardware, power state or thread identities"
            )
        if record.get("status") != "measured":
            skipped.append(record)
            continue
        if (
            record.get("verified") is not True
            or record.get("direct_gpu") is not True
        ):
            raise ValueError(
                "timing requires independently checked direct GPU completion"
            )
        rows = record.get("rows")
        key = record.get("key")
        pipeline = record.get("pipeline_key")
        if not isinstance(pipeline, str) or not pipeline.startswith(
            "pipeline:"
        ):
            raise ValueError("capture requires a CPU pipeline key")
        if (
            not isinstance(rows, int)
            or isinstance(rows, bool)
            or rows < 1
            or not isinstance(key, str)
            or not key
        ):
            raise ValueError("invalid row count or operator key")
        for engine in ("cpu_ns", "accel_ns"):
            samples = record.get(engine, [])
            if len(samples) < 3 or not all(_positive(n) for n in samples):
                raise ValueError(
                    "at least three positive finite samples per engine required"
                )
        if "cpu_materialized_ns" in record:
            samples = record["cpu_materialized_ns"]
            if (
                not isinstance(samples, list)
                or len(samples) != len(record["cpu_ns"])
                or len(samples) != len(record["accel_ns"])
                or not all(_positive(n) for n in samples)
            ):
                raise ValueError("invalid paired materialized CPU samples")
        if "first_accel_ns" in record and not _positive(record["first_accel_ns"]):
            raise ValueError("invalid first Metal execution time")
        grouped[key].append(record)
    if identity is None or not grouped:
        raise ValueError("no measured operators")
    operators = {}
    pipelines = defaultdict(list)
    for entries in grouped.values():
        for entry in entries:
            pipelines[entry["pipeline_key"]].append(entry)
    for key, entries in sorted(pipelines.items()):
        points = []
        for n in sorted({e["rows"] for e in entries}):
            points.append(
                (
                    n,
                    min(
                        t
                        for e in entries
                        if e["rows"] == n
                        for t in e["cpu_ns"]
                    ),
                )
            )
        # An isolated density group can also be the only observation
        # for its pipeline. Do not extrapolate from one or two scales.
        if len(points) >= 3:
            operators[key] = {"cpu": _envelope(points, False)}
    regions = {}
    unpriced = {}
    for key, entries in sorted(grouped.items()):
        pipeline_keys = {e["pipeline_key"] for e in entries}
        if len(pipeline_keys) != 1:
            raise ValueError(
                "one region cannot have multiple pipeline identities"
            )
        pipeline = next(iter(pipeline_keys))
        rows = sorted({e["rows"] for e in entries})
        if len(rows) < 3:
            # Sampling the same predicate at different sizes can yield
            # adjacent density buckets. Never merge their timings. Keep
            # every observation for the CPU envelope and evidence file.
            if allow_sparse_density and key.startswith("stable_topk:") and ":density=" in key:
                unpriced[key] = rows
                continue
            raise ValueError(f"{key}: measure at least three distinct scales")
        cpu, accel, materialized = [], [], []
        paired_cpu = all("cpu_materialized_ns" in e for e in entries)
        for n in rows:
            same = [e for e in entries if e["rows"] == n]
            cpu.append((n, median(t for e in same for t in e["cpu_ns"])))
            accel.append((n, median(t for e in same for t in e["accel_ns"])))
            if paired_cpu:
                times = [t for e in same for t in e["cpu_materialized_ns"]]
                materialized.append((n, median(times)))
        cpu_model = _typical(cpu)
        accel_model = _typical(accel)
        materialized_model = _typical(materialized) if paired_cpu else None
        # Separate within-scale timing noise from systematic fit optimism.
        # Robust scale medians protect against individual timing outliers;
        # no consistently slower measured scale may be fitted as a GPU win.
        errors = []
        required = []
        for n in rows:
            sample_key = "cpu_ns"
            cpu_ns = _ns(cpu_model, n)
            if materialized_model and _ns(materialized_model, n) < cpu_ns:
                cpu_ns = _ns(materialized_model, n)
                sample_key = "cpu_materialized_ns"
            paired = [
                c / a
                for e in entries
                if e["rows"] == n
                for c, a in zip(e[sample_key], e["accel_ns"])
            ]
            observed = median(paired)
            required.append((n, cpu_ns / observed))
            errors.extend(abs(r / observed - 1) for r in paired)
        # A localized residual need not multiply both startup and per-row
        # cost. Bound every observed paired ratio, then apply timing noise.
        guarded = _relative_upper_bound(required)
        margin = max(0.05, 2 * median(errors))
        if key.startswith("pipeline:"):
            raise ValueError(
                "region key uses the reserved CPU pipeline namespace"
            )
        operators[key] = {"cpu": cpu_model}
        regions[key] = {
            "pipeline_key": pipeline,
            "cpu_key": key,
            "cpu": cpu_model,
            "accel_typical": accel_model,
            "switch_margin": margin,
            "accel": {k: v * (1 + margin) for k, v in guarded.items()},
            "min_rows": rows[0],
            "max_rows": rows[-1],
            "measured_rows": rows,
            "samples_per_engine": sum(len(e["cpu_ns"]) for e in entries),
        }
        if paired_cpu:
            regions[key]["cpu_materialized"] = materialized_model
        # Compare within the same capture so differences in row count or
        # layout do not get charged as initialization. Older captures contain
        # only warm samples and keep their previous placement behavior.
        startup = [
            e["first_accel_ns"] - median(e["accel_ns"])
            for e in entries
            if "first_accel_ns" in e
        ]
        if startup:
            regions[key]["startup_ns"] = max(0.0, median(startup))
    if not regions:
        raise ValueError("No layout has at least three distinct scales")
    return {
        **({"unpriced_density_scales": unpriced} if unpriced else {}),
        "schema_version": SCHEMA_VERSION,
        "identity": identity,
        "operators": operators,
        "regions": regions,
        "materialized_cpu_ranges": _materialized_cpu_ranges(pipelines),
        "skipped": skipped,
        "capture_records": records,
    }


def publish(profile, directory):
    payload = (
        json.dumps(profile, sort_keys=True, indent=2, allow_nan=False) + "\n"
    ).encode()
    name = "metal-calibration-" + hashlib.sha256(payload).hexdigest() + ".json"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / name
    with NamedTemporaryFile(dir=directory, delete=False) as target:
        target.write(payload)
    try:
        try:
            os.link(target.name, path)
        except FileExistsError:
            if path.read_bytes() != payload:
                raise ValueError("calibration filename collision")
    finally:
        Path(target.name).unlink(missing_ok=True)
    return path


def publish_runtime(profile, directory):
    """Keep raw timings reproducible without indexing them on every cold start."""
    if "capture_records" not in profile:
        return publish(profile, directory)
    evidence = publish(profile, directory / "evidence")
    runtime = dict(profile)
    del runtime["capture_records"]
    runtime["evidence_file"] = "evidence/" + evidence.name
    return publish(runtime, directory)


def install(profile, cache):
    identity = profile["identity"]
    cpu = identity["runtime_build_id"].split(";cpu=", 1)[1].split(";", 1)[0]
    if len(cpu) != 64 or any(c not in "0123456789abcdef" for c in cpu):
        raise ValueError("installation requires a packaged CPU build identity")
    directory = cache / "dataframe-mojo" / "calibration" / cpu / str(identity["workers"])
    path = publish_runtime(profile, directory)
    with NamedTemporaryFile(mode="w", dir=directory, delete=False) as tmp:
        tmp.write(path.name + "\n")
    try:
        os.replace(tmp.name, directory / "active")
    finally:
        Path(tmp.name).unlink(missing_ok=True)
    return path


# --- capture: one shape and scale per fresh process --------------------------

RELATIONAL_SIZES = (8191, 16381, 32771, 65537, 131101)
WORKLOADS = {
    "reductions": (
        32, 100_000_000, (50_000_000, 75_000_000, 100_000_000), (1, 8), range(11)
    ),
    "topk": (1556, 1_000_000, RELATIONAL_SIZES, (1, 4), range(1)),
    "equijoin": (4097, 1_000_000, RELATIONAL_SIZES, (1, 4), range(2)),
}


# Additional modes reuse the existing binaries. Local calibration
# builds one binary per workload in WORKLOADS and must keep its original grid.
CAPTURE_WORKLOADS = {
    **WORKLOADS,
    "filtered-topk": (1556, 1_000_000, RELATIONAL_SIZES, (1, 4), range(1, 4)),
    "classification": (
        32, 100_000_000, (10_000_000, 20_000_000, 30_000_000), (1, 8), (11,)
    ),
}


def validate_capture(record, rows):
    if not isinstance(record, dict):
        raise ValueError("Capture record must be a JSON object")
    if record.get("status") == "skipped" and "rows" not in record:
        return
    if record.get("rows") != rows:
        raise ValueError("Single-case capture returned an unexpected row count")
    if record.get("status") == "skipped":
        return
    if (
        record.get("status") != "measured"
        or record.get("verified") is not True
        or record.get("direct_gpu") is not True
    ):
        raise ValueError("Capture must verify completed direct GPU work")
    cold = record.get("first_accel_ns")
    if isinstance(cold, bool) or not isinstance(cold, (int, float)) or not 0 < cold < float("inf"):
        raise ValueError("Fresh-process capture lacks a positive finite first Metal sample")


def invoke(binary, case, repetitions, environment, timeout):
    rows, nulls, chunks, mode = case
    command = [str(binary), "capture", str(rows), str(int(nulls)), str(chunks), str(mode), str(repetitions)]
    child = subprocess.run(command, env=environment, text=True, capture_output=True, timeout=timeout)
    if child.returncode:
        raise RuntimeError(f"Capture {case} exited {child.returncode}: {child.stderr}{child.stdout}")
    lines = [line for line in child.stdout.splitlines() if line.strip()]
    if len(lines) != 1:
        raise ValueError(f"Capture {case} must return exactly one JSON record")
    record = json.loads(lines[0])
    validate_capture(record, rows)
    return record


def checked_profile(records, *, allow_sparse_density=False):
    for record in records:
        if not isinstance(record, dict):
            raise ValueError("Capture record must be a JSON object")
        validate_capture(record, record.get("rows"))
    profile = fit(records, allow_sparse_density=allow_sparse_density)
    if any("startup_ns" not in region for region in profile["regions"].values()):
        raise ValueError("Every published region must have paired first and warm samples")
    return profile


def _repeatable_warm_win(trials, margin):
    if any(record["status"] != "measured" for record in trials):
        return False
    if len({record["capture_round"] for record in trials}) < 2:
        return False
    for record in trials:
        cpu = min(
            median(record[engine])
            for engine in ("cpu_ns", "cpu_materialized_ns")
            if engine in record
        )
        if median(record["accel_ns"]) * (1 + margin) >= cpu:
            return False
    return True


def fit_warm_windows(records):
    """Fit one contiguous, repeatably faster interval per exact layout."""
    full = checked_profile(records)
    layouts = defaultdict(lambda: defaultdict(list))
    for record in records:
        if record["status"] == "measured":
            round_id = record.get("capture_round")
            if type(round_id) is not int or round_id < 0:
                raise ValueError("Warm windows require fresh captures with round IDs")
        if record.get("key") in full["regions"] and "rows" in record:
            layouts[record["key"]][record["rows"]].append(record)

    selected = []
    windows = {}
    for key, sizes in sorted(layouts.items()):
        margin = full["regions"][key]["switch_margin"]
        intervals = []
        current = []
        for rows, trials in sorted(sizes.items()):
            if _repeatable_warm_win(trials, margin):
                current.append(rows)
            else:
                if len(current) >= 3:
                    intervals.append(current)
                current = []
        if len(current) >= 3:
            intervals.append(current)
        if not intervals:
            continue
        # Placement profiles hold one interval per key. Prefer the interval
        # measured at more scales, then the larger proportional row range.
        window = max(intervals, key=lambda r: (len(r), r[-1] / r[0], -r[0]))
        selected.extend(record for rows in window for record in sizes[rows])
        windows[key] = {
            "measured_rows": window,
            "all_observed_rows": sorted(sizes),
            "training_switch_margin": margin,
        }
    if not selected:
        raise ValueError(
            "No layout won in two fresh rounds at three consecutive scales"
        )
    profile = checked_profile(selected)
    profile["warm_windows"] = windows
    return profile


def capture_main(argv):
    """Capture every built-in Metal shape in a fresh process, then fit its profile."""
    parser = argparse.ArgumentParser(prog="metal_calibration.py capture")
    parser.add_argument("binary", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workload", choices=CAPTURE_WORKLOADS, default="reductions")
    parser.add_argument("--sizes", nargs="+", type=int)
    parser.add_argument("--repetitions", type=int, default=5)
    parser.add_argument("--rounds", type=int, default=1)
    parser.add_argument("--timeout", type=float, default=600)
    args = parser.parse_args(argv)
    minimum, maximum, defaults, chunks, modes = CAPTURE_WORKLOADS[args.workload]
    sizes = sorted(set(args.sizes if args.sizes is not None else defaults))
    if len(sizes) < 3 or any(n < minimum or n > maximum for n in sizes):
        parser.error(
            f"Use at least three distinct sizes between {minimum:,} and {maximum:,} rows"
        )
    if args.repetitions < 3 or args.rounds < 1 or not 0 < args.timeout < float("inf"):
        parser.error("Use at least three repetitions, one round and a finite positive timeout")
    binary = args.binary.resolve(strict=True)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    environment = dict(os.environ, DATAFRAME_HANDOFF_CALIBRATION="")
    records = []
    with (output / "capture.jsonl").open("w") as capture:
        for round_id in range(args.rounds):
            cases = list(product(sizes, (False, True), chunks, modes))
            random.Random(1729 + round_id).shuffle(cases)
            for case in cases:
                record = invoke(binary, case, args.repetitions, environment, args.timeout)
                record["capture_case"] = dict(zip(("rows", "nulls", "chunks", "mode"), case))
                record["capture_round"] = round_id
                records.append(record)
                capture.write(json.dumps(record, allow_nan=False) + "\n")
                capture.flush()
                print(f"round={round_id} case={case} status={record['status']}", file=sys.stderr, flush=True)
    profile = checked_profile(records, allow_sparse_density=args.workload == "filtered-topk")
    for key, scales in profile.get("unpriced_density_scales", {}).items():
        print(f"Unpriced density layout at {scales}: {key}", file=sys.stderr)
    profile["capture_strategy"] = {
        "process_isolation": "one_shape_and_scale_per_process",
        "binary_sha256": hashlib.sha256(binary.read_bytes()).hexdigest(),
        "rounds": args.rounds,
        "workload": args.workload,
        "paired_cold_regions": len(profile["regions"]),
    }
    path = publish_runtime(profile, output / "profiles")
    print(path)
    return path


def fit_main(argv):
    parser = argparse.ArgumentParser(prog="metal_calibration.py fit")
    parser.add_argument("capture", type=Path)
    parser.add_argument(
        "--warm-windows",
        action="store_true",
        help="fit contiguous row ranges with repeatable warm GPU wins",
    )
    dest = parser.add_mutually_exclusive_group(required=True)
    dest.add_argument("--output-dir", type=Path)
    dest.add_argument("--install", action="store_true", help="use this profile for local auto placement")
    args = parser.parse_args(argv)
    payload = args.capture.read_bytes()
    records = [json.loads(line) for line in payload.splitlines() if line.strip()]
    if args.warm_windows:
        profile = fit_warm_windows(records)
        profile["full_capture_sha256"] = hashlib.sha256(payload).hexdigest()
    else:
        profile = fit(records)
    if args.install:
        cache = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
        print(install(profile, cache))
    else:
        print(publish_runtime(profile, args.output_dir))


if __name__ == "__main__":
    commands = {"capture": capture_main, "fit": fit_main}
    if len(sys.argv) < 2 or sys.argv[1] not in commands:
        sys.exit("usage: metal_calibration.py {capture,fit} ...")
    commands[sys.argv[1]](sys.argv[2:])
