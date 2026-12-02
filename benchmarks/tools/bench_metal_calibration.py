"""Capture every built-in Metal shape in a fresh process, then fit its profile."""
import argparse
import hashlib
from itertools import product
import json
import os
from pathlib import Path
import random
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from metal_calibration import fit, publish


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


def checked_profile(records):
    for record in records:
        if not isinstance(record, dict):
            raise ValueError("Capture record must be a JSON object")
        validate_capture(record, record.get("rows"))
    profile = fit(records)
    if any("startup_ns" not in region for region in profile["regions"].values()):
        raise ValueError("Every published region must have paired first and warm samples")
    return profile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--sizes", nargs="+", type=int, default=[50_000_000, 75_000_000, 100_000_000])
    parser.add_argument("--repetitions", type=int, default=5)
    parser.add_argument("--rounds", type=int, default=1)
    parser.add_argument("--timeout", type=float, default=600)
    args = parser.parse_args()
    if len(set(args.sizes)) < 3 or any(n < 32 or n > 100_000_000 for n in args.sizes):
        parser.error("Use at least three distinct sizes between 32 and 100M rows")
    if args.repetitions < 3 or args.rounds < 1 or not 0 < args.timeout < float("inf"):
        parser.error("Use at least three repetitions, one round and a finite positive timeout")
    binary = args.binary.resolve(strict=True)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    environment = dict(os.environ, DATAFRAME_HANDOFF_CALIBRATION="")
    records = []
    with (output / "capture.jsonl").open("w") as capture:
        for round_id in range(args.rounds):
            cases = list(product(sorted(set(args.sizes)), (False, True), (1, 8), range(11)))
            random.Random(1729 + round_id).shuffle(cases)
            for case in cases:
                record = invoke(binary, case, args.repetitions, environment, args.timeout)
                record["capture_case"] = dict(zip(("rows", "nulls", "chunks", "mode"), case))
                record["capture_round"] = round_id
                records.append(record)
                capture.write(json.dumps(record, allow_nan=False) + "\n")
                capture.flush()
                print(f"round={round_id} case={case} status={record['status']}", file=sys.stderr, flush=True)
    profile = checked_profile(records)
    profile["capture_strategy"] = {
        "process_isolation": "one_shape_and_scale_per_process",
        "binary_sha256": hashlib.sha256(binary.read_bytes()).hexdigest(),
        "rounds": args.rounds,
        "paired_cold_regions": len(profile["regions"]),
    }
    path = publish(profile, output / "profiles")
    print(path)


if __name__ == "__main__":
    main()
