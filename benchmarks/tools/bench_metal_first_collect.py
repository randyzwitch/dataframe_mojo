"""Compare cold-complete and legacy startup coverage on held-out public collects."""
import argparse
from copy import deepcopy
import hashlib
from itertools import product
import json
import os
from pathlib import Path
import random
from statistics import median
import subprocess

from bench_metal_calibration import checked_profile, publish

SHAPES = list(product((False, True), (1, 8), range(11)))
TIMINGS = ("cpu", "materialized", "metal", "legacy", "complete")
PROFILES = ("metal", "legacy", "complete")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def atomic_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def json_lines(text):
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def clean_env():
    env = os.environ.copy()
    env.pop("DATAFRAME_METAL_PLACEMENT_TRACE", None)
    env.pop("DATAFRAME_TRACE_PATHS", None)
    return env


def captures_by_case(records):
    by_case = {}
    for record in records:
        case = record["capture_case"]
        identity = (case["rows"], case["nulls"], case["chunks"], case["mode"])
        by_case.setdefault(identity, []).append(record)
    return by_case


def published_capture(capture, fitted, binary_sha):
    """The generating driver's published content identifies the capture binary."""
    for path in sorted((capture.parent / "profiles").glob("metal-calibration-*.json")):
        if path.name != f"metal-calibration-{digest(path)}.json":
            raise ValueError(f"Published profile content hash mismatch: {path}")
        profile = json.loads(path.read_text())
        strategy = profile.pop("capture_strategy", {})
        if profile == fitted and strategy.get("binary_sha256") == binary_sha and (
            strategy.get("process_isolation") == "one_shape_and_scale_per_process"
        ):
            return path
    raise ValueError("No matching published fresh capture from this native binary")


def legacy_coverage(profile, training, bulk):
    """Keep the same fits; remove startup for keys the real legacy bulk missed."""
    by_case = captures_by_case(training)
    sizes = sorted({key[0] for key in by_case})
    expected = [(rows, *shape) for rows in sizes for shape in SHAPES]
    if set(by_case) != set(expected) or len(bulk) != len(expected):
        raise ValueError("Expected the entire built-in shape and scale matrix")
    cold = set()
    for case, record in zip(expected, bulk):
        if record.get("identity") != profile["identity"]:
            raise ValueError(f"Legacy bulk identity mismatch at {case}")
        measured = [r for r in by_case[case] if r["status"] == "measured"]
        if record["status"] == "skipped" and not measured:
            continue
        if (
            not measured
            or len(measured) != len(by_case[case])
            or (
                record["status"] != "measured"
                or record["rows"] != case[0]
                or {r["key"] for r in measured} != {record["key"]}
                or not record.get("verified")
                or not record.get("direct_gpu")
            )
        ):
            raise ValueError(f"Incomparable real bulk capture at {case}")
        if "first_accel_ns" in record:
            if record["first_accel_ns"] <= 0 or cold:
                raise ValueError("Invalid cold coverage for one legacy bulk process")
            cold.add(record["key"])
    legacy = deepcopy(profile)
    for key, region in legacy["regions"].items():
        if key not in cold:
            region.pop("startup_ns")
    return legacy, sorted(cold)


def child(binary, case, command, policy, path, identity, timeout):
    rows, nulls, chunks, mode = case
    engine = "auto" if policy in ("complete", "legacy") else policy
    args = [str(binary), command, str(rows), str(int(nulls)), str(chunks), str(mode), "4", engine]
    env = dict(clean_env(), DATAFRAME_HANDOFF_CALIBRATION=str(path))
    result = subprocess.run(args, env=env, text=True, capture_output=True, timeout=timeout)
    if result.returncode:
        raise RuntimeError(f"{args} exited {result.returncode}: {result.stderr}{result.stdout}")
    reports = json_lines(result.stdout)
    if not reports or reports[-1] != {"identity": identity}:
        raise ValueError(f"Invalid timing count or changed identity: {args}, {reports[-1:]}")
    if policy == "materialized" and len(reports) >= 2 and reports[-2].get("materialized_error"):
        return {"error": reports[-2]["materialized_error"], "verified_reps": reports[:-2]}
    if len(reports) != 5:
        raise ValueError(f"Expected four verified results and identity from {args}")
    for rep, record in enumerate(reports[:-1]):
        if record.get("rep") != rep or record.get("verified") is not True:
            raise ValueError(f"Unverified collect in {args}")
        if command == "measure":
            if type(record.get("ns")) is not int or record["ns"] <= 0:
                raise ValueError(f"Invalid timing in {args}")
        else:
            if not record.get("operators"):
                raise ValueError(f"Missing operator observations in {args}")
            for op in record["operators"]:
                if op["launches"] != op["completed"] or op["completed"] < 0:
                    raise ValueError(f"Unfinished GPU work in {args}")
    return reports[:-1]


def phases(series):
    return {"first": series[0], "fourth": series[3], "four_collects": sum(series)}


def device(report):
    return "metal" if any(
        op["device"] == "metal" and op["completed"] > 0 for op in report["operators"]
    ) else "cpu"


def run_case(args, case, round_id, paths, identity, directory):
    base = SHAPES.index(case[1:])
    policies = list(TIMINGS)
    random.Random(173 + base + case[0]).shuffle(policies)
    start = round_id % len(policies)
    policies = policies[start:] + policies[:start]
    records = {}
    for policy in policies:
        records[policy] = child(
            args.binary, case, "measure", policy, paths[policy], identity, args.timeout
        )
    profiled = {}
    # Separate processes keep profile timings and launch instrumentation out of public collects.
    if round_id == 0:
        for policy in PROFILES:
            profiled[policy] = child(
                args.binary, case, "profile", policy, paths[policy], identity, args.timeout
            )
    receipt = {
        "case": case,
        "round": round_id,
        "policy_order": policies,
        "timings": records,
        "profiles": profiled,
    }
    atomic_json(directory / trial_name(case, round_id), receipt)
    return receipt


def trial_name(case, round_id):
    rows, nulls, chunks, mode = case
    return f"{rows}-{int(nulls)}-{chunks}-{mode}-{round_id}.json"


def summarize(case, trials, eligible, materialized_error):
    observed = trials[0]["profiles"]
    timed = {}
    errors = [
        t["timings"]["materialized"]["error"]
        for t in trials
        if isinstance(t["timings"]["materialized"], dict)
    ]
    if errors and len(errors) != len(trials):
        raise ValueError(f"Inconsistent public materialized CPU result on {case}: {errors}")
    if errors and eligible and not materialized_error:
        raise ValueError(f"New materialized CPU error at held-out {case}: {errors}")
    for policy in trials[0]["timings"]:
        if policy == "materialized" and errors:
            continue
        values = [phases([rep["ns"] for rep in trial["timings"][policy]]) for trial in trials]
        timed[policy] = {phase: median(item[phase] for item in values) for phase in values[0]}
    phases_out = {}
    direct = all(
        device(rep) == "metal"
        and not any(op["reason"] for op in rep["operators"] if op["status"] == "cpu_fallback")
        for rep in observed["metal"]
    )
    for phase in timed["cpu"]:
        cpu = min(timed["cpu"][phase], timed.get("materialized", {}).get(phase, float("inf")))
        best = min(cpu, timed["metal"][phase]) if direct else cpu
        phases_out[phase] = {
            "best_cpu_ns": cpu,
            "best_control_ns": best,
            "legacy_ns": timed["legacy"][phase],
            "complete_ns": timed["complete"][phase],
            "legacy_regret_ns": timed["legacy"][phase] - best,
            "complete_regret_ns": timed["complete"][phase] - best,
            "legacy_minus_complete_ns": timed["legacy"][phase] - timed["complete"][phase],
        }
    return {
        "case": case,
        "calibrated": eligible,
        "materialized_error_from_capture": materialized_error,
        "held_out_materialized_errors": sorted(set(errors)),
        "controls_ns": timed,
        "forced_metal_direct_all_four": direct,
        "devices": {p: [device(rep) for rep in series] for p, series in observed.items()},
        "phases": phases_out,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("capture", type=Path, help="fresh-process capture.jsonl")
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--legacy-bulk", type=Path, help="reuse JSONL from one actual bulk invocation"
    )
    parser.add_argument("--holdout", type=int, nargs="+", required=True)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--timeout", type=float, default=600)
    args = parser.parse_args()
    args.binary = args.binary.resolve(strict=True)
    args.output.mkdir(parents=True, exist_ok=True)
    training = json_lines(args.capture.read_text())
    by_case = captures_by_case(training)
    sizes = sorted({case[0] for case in by_case})
    if (
        len(set(args.holdout)) != len(args.holdout)
        or set(sizes) & set(args.holdout)
        or any(n <= sizes[0] or n >= sizes[-1] for n in args.holdout)
        or args.rounds < 1
        or not 0 < args.timeout < float("inf")
    ):
        parser.error("Choose disjoint in-range holdouts, positive rounds and a finite timeout")
    profile = checked_profile(training)
    directory = args.output.resolve()
    binary_sha = digest(args.binary)
    published = published_capture(args.capture, profile, binary_sha)
    manifest = {
        "binary_sha256": binary_sha,
        "published_training_profile_sha256": digest(published),
        "capture_sha256": digest(args.capture),
        "training_sizes": sizes,
        "holdout": args.holdout,
        "rounds": args.rounds,
        "identity": profile["identity"],
        "source_driver_sha256": digest(Path(__file__)),
    }
    manifest_path = directory / "manifest.json"
    if manifest_path.exists() and json.loads(manifest_path.read_text()) != manifest:
        raise ValueError("Existing study inputs differ")
    atomic_json(manifest_path, manifest)
    bulk_path = args.legacy_bulk or directory / "legacy-bulk.jsonl"
    if not bulk_path.exists():
        if args.legacy_bulk:
            raise FileNotFoundError(bulk_path)
        with (directory / "legacy-bulk.tmp").open("w") as output:
            subprocess.run(
                [str(args.binary), "3", *map(str, sizes)],
                check=True,
                stdout=output,
                timeout=args.timeout * len(by_case),
                env=dict(clean_env(), DATAFRAME_HANDOFF_CALIBRATION=""),
            )
        (directory / "legacy-bulk.tmp").replace(bulk_path)
    legacy, cold = legacy_coverage(profile, training, json_lines(bulk_path.read_text()))
    full_path = publish(profile, directory / "profiles")
    old_path = publish(legacy, directory / "profiles")
    provenance = {
        "actual_bulk_sha256": digest(bulk_path),
        "legacy_cold_keys": cold,
        "legacy_coverage_only": True,
        "complete_profile": full_path.name,
        "legacy_profile": old_path.name,
    }
    provenance_path = directory / "coverage.json"
    if provenance_path.exists() and json.loads(provenance_path.read_text()) != provenance:
        raise ValueError("Existing profile/legacy-bulk provenance differs")
    atomic_json(provenance_path, provenance)
    paths = {p: (old_path if p == "legacy" else full_path) for p in TIMINGS}
    cases = [(n, *shape) for n in args.holdout for shape in SHAPES]
    shape_info = {}
    for shape in SHAPES:
        matched = [r for n in sizes for r in by_case[(n, *shape)] if r["status"] == "measured"]
        errors = [r["cpu_materialized_error"] for r in matched if "cpu_materialized_error" in r]
        shape_info[shape] = (bool(matched), sorted(set(errors)))
    trials_dir = directory / "trials"
    trials_dir.mkdir(exist_ok=True)
    for round_id in range(args.rounds):
        order = cases.copy()
        random.Random(1729 + round_id).shuffle(order)
        for case in order:
            path = trials_dir / trial_name(case, round_id)
            if not path.exists():
                run_case(args, case, round_id, paths, profile["identity"], trials_dir)
    summaries = []
    for case in cases:
        trials = [
            json.loads((trials_dir / trial_name(case, i)).read_text()) for i in range(args.rounds)
        ]
        summaries.append(summarize(case, trials, *shape_info[case[1:]]))
    atomic_json(directory / "summary.json", summaries)
    calibrated = [s for s in summaries if s["calibrated"]]
    aggregate = {}
    for phase in ("first", "fourth", "four_collects"):
        deltas = [s["phases"][phase]["legacy_minus_complete_ns"] for s in calibrated]
        if not deltas:
            raise ValueError("No calibrated held-out cells")
        aggregate[phase] = {
            "cells": len(deltas),
            "faster_cells": sum(x > 0 for x in deltas),
            "slower_cells": sum(x < 0 for x in deltas),
            "median_legacy_minus_complete_ns": median(deltas),
            "total_legacy_ns": sum(s["phases"][phase]["legacy_ns"] for s in calibrated),
            "total_complete_ns": sum(s["phases"][phase]["complete_ns"] for s in calibrated),
        }
    atomic_json(
        directory / "completed.json",
        {
            "manifest": manifest,
            "coverage": provenance,
            "aggregate": aggregate,
            "summary_sha256": digest(directory / "summary.json"),
            "held_out_cells": len(summaries),
        },
    )
    print(json.dumps(aggregate, indent=2))


if __name__ == "__main__":
    main()
