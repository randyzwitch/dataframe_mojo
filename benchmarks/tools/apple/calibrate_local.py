"""Build, measure, and audit a local Metal placement profile under Pixi."""

import argparse
import json
import os
from pathlib import Path
import platform
import shlex
import subprocess
import sys
import tempfile

from metal_calibration import WORKLOADS, capture_main, checked_profile, publish_runtime

ROOT = Path(__file__).resolve().parents[3]


def probe_device(directory):
    probe = directory / "metal-available"
    subprocess.run(
        ["mojo", "build", "-I", str(ROOT),
         str(ROOT / "tests/tooling/metal_available.mojo"), "-o", str(probe)],
        cwd=directory, check=True,
    )
    result = subprocess.check_output([probe], cwd=directory, text=True).strip()
    if result != "available":
        raise ValueError("Mojo cannot access an Apple GPU on this machine.")


def audit_case(binary, profile, rows, nulls, chunks, mode, repetitions, timeout):
    command = [binary, "profile", str(rows), str(nulls), str(chunks), str(mode),
               str(repetitions), "auto"]
    output = subprocess.check_output(
        command, cwd=binary.parent, timeout=timeout, text=True,
        env=dict(os.environ, DATAFRAME_HANDOFF_CALIBRATION=str(profile)),
    )
    records = [json.loads(line) for line in output.splitlines() if line]
    if len(records) != repetitions + 2:
        raise ValueError("Automatic placement audit returned incomplete results.")
    samples, status, identity = records[:-2], records[-2], records[-1]["identity"]
    if status["calibration_status"] != "Metal calibration identity matches":
        raise ValueError(status["calibration_status"])
    fitted = json.loads(profile.read_text())
    if identity != fitted["identity"]:
        raise ValueError("Audit used a different build, device or CPU worker count.")
    for sample in samples:
        if sample["verified"] is not True or sample["ns"] <= 0:
            raise ValueError("Automatic placement audit requires verified timings.")
    return dict(rows=rows, nulls=bool(nulls), chunks=chunks, mode=mode,
                identity=identity, **status, cold=samples[0], warm=samples[1:])


def training_grid(memory, sizes=None, audit_size=None, relational_sizes=None):
    """Bound fixtures by physical memory and keep audit rows out of the fit."""
    # Reserve most unified memory for the OS, allocator caches and GPU workspace.
    # Estimated conservative fixture + result + temporary budgets per input row.
    budget = memory // 8
    reduction_cap = min(100_000_000, budget // 192)
    relational_cap = min(1_000_000, budget // 512)
    if sizes is None:
        sizes = sorted({65539, 262147, 1048583, max(1048584, reduction_cap // 4), reduction_cap})
        sizes = [n for n in sizes if n <= reduction_cap]
    sizes = sorted(set(sizes))
    if len(sizes) < 3:
        raise ValueError("The memory budget requires at least three reduction sizes.")
    if audit_size is None:
        audit_size = (sizes[-1] + sizes[-2]) // 2
    minimum, maximum, *_ = WORKLOADS["reductions"]
    maximum = min(maximum, reduction_cap)
    relational_sizes = (
        sorted(set(relational_sizes))
        if relational_sizes is not None
        else sorted(n for n in {8191, 32771, 131101, relational_cap // 2, relational_cap}
                    if 8191 <= n <= relational_cap)
    )
    if any(n < 4097 or n > relational_cap for n in relational_sizes):
        raise ValueError(f"Relational training sizes must be between 4,097 and {relational_cap:,} rows.")
    if len(relational_sizes) < 3:
        raise ValueError("The memory budget requires at least three relational sizes.")
    heldout = (relational_sizes[-1] + relational_sizes[-2]) // 2
    if heldout in relational_sizes:
        raise ValueError("Choose relational training sizes with a distinct heldout size between the two largest.")
    if any(not minimum <= n <= maximum for n in sizes):
        raise ValueError(f"Use three distinct sizes between {minimum:,} and {maximum:,} rows.")
    if not min(sizes) < audit_size < max(sizes) or audit_size in sizes:
        raise ValueError("Choose an audit size between the smallest and largest capture sizes that was not measured.")
    return sizes, audit_size, relational_sizes, heldout, budget


def check_relational_audit(observations, profile, repetitions):
    if not observations or observations[-1].get("identity") != profile["identity"] or (
        observations[-1].get("calibration_status") != "Metal calibration identity matches"
    ):
        raise ValueError("Relational audit used a different calibration identity")
    rows = observations[:-1]
    if {row.get("rep") for row in rows} != set(range(repetitions)):
        raise ValueError("Relational audit did not observe every repetition")
    for row in rows:
        if row.get("used") == 1 and row.get("device") == "metal":
            if row.get("status") != "completed" or row.get("completed", 0) <= 0:
                raise ValueError("Relational audit reported an unverified Metal result")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="new directory for all artifacts")
    parser.add_argument("--sizes", nargs="+", type=int, default=None)
    parser.add_argument("--audit-size", type=int, default=None)
    parser.add_argument("--relational-sizes", nargs="+", type=int, help="Optional top-k and equijoin training sizes")
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument("--timeout", type=float, default=600, help="seconds per capture or audit case")
    args = parser.parse_args(argv)
    if (platform.system(), platform.machine()) != ("Darwin", "arm64"):
        parser.error("Metal calibration requires an Apple silicon Mac.")
    memory = int(subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True))
    args.sizes, args.audit_size, relational_sizes, heldout, budget = training_grid(
        memory, args.sizes, args.audit_size, args.relational_sizes
    )
    if args.repetitions < 3 or args.rounds < 2 or not 0 < args.timeout < float("inf"):
        parser.error("Use at least three repetitions, two rounds and a finite positive timeout.")
    if args.output is None:
        base = ROOT / "build/metal-calibration"
        base.mkdir(parents=True, exist_ok=True)
        directory = Path(tempfile.mkdtemp(prefix="run-", dir=base))
    else:
        directory = args.output.resolve()
        directory.mkdir(parents=True, exist_ok=False)
    print(f"Calibration artifacts will be written to {directory}", flush=True)

    probe_device(directory)
    packages = directory / "packages"
    subprocess.run(
        [sys.executable, ROOT / "scripts/build_package.py", "--output", packages],
        cwd=directory, check=True,
    )
    binary = directory / "metal-calibration"
    subprocess.run(
        ["mojo", "build", "-j", "1", "-O3", "-I", packages,
         ROOT / "benchmarks/metal/bench_metal_calibration.mojo", "-o", binary],
        cwd=directory, check=True,
    )
    records = []
    strategies = {}
    relational = {}
    for workload in WORKLOADS:
        executable = binary
        sizes = args.sizes
        if workload != "reductions":
            executable = directory / ("metal-" + workload)
            subprocess.run(
                ["mojo", "build", "-j", "1", "-O3", "-I", packages,
                 "-I", ROOT / "benchmarks/metal",
                 ROOT / f"benchmarks/metal/bench_metal_{workload}_calibration.mojo", "-o", executable],
                cwd=directory, check=True,
            )
            relational[workload] = executable
            sizes = relational_sizes
        capture = directory / workload
        path = capture_main([
            str(executable), str(capture), "--workload", workload, "--sizes", *map(str, sizes),
            "--rounds", str(args.rounds), "--repetitions", str(args.repetitions),
            "--timeout", str(args.timeout),
        ])
        strategies[workload] = json.loads(path.read_text())["capture_strategy"]
        records.extend(json.loads(line) for line in (capture / "capture.jsonl").read_text().splitlines())
    fitted = checked_profile(records)
    fitted["capture_strategy"] = dict(workloads=list(WORKLOADS), captures=strategies,
                                      repetitions=args.repetitions, reduction_sizes=args.sizes,
                                      relational_sizes=relational_sizes, physical_memory_bytes=memory,
                                      estimated_fixture_budget_bytes=budget)
    profile = publish_runtime(fitted, directory / "profiles")
    # Audit independent inputs for an integer sum and nullable mixed reductions.
    audit = [audit_case(binary, profile, args.audit_size, *case, args.repetitions, args.timeout)
             for case in ((0, 1, 0), (1, 8, 7))]
    for workload, executable in relational.items():
        for nullable in (0, 1):
            for mode in WORKLOADS[workload][-1]:
                output = subprocess.check_output(
                    [executable, "audit", str(heldout), str(nullable), "4", str(mode), str(args.repetitions)],
                    cwd=directory, timeout=args.timeout, text=True,
                    env=dict(os.environ, DATAFRAME_HANDOFF_CALIBRATION=str(profile)),
                )
                observations = [json.loads(line) for line in output.splitlines()]
                check_relational_audit(observations, fitted, args.repetitions)
                audit.append(dict(workload=workload, rows=heldout, mode=mode, nulls=bool(nullable),
                                  observations=observations))
    (directory / "audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    for case in audit:
        print(json.dumps(case))
    print(f"Build your application with -O3 -I {shlex.quote(str(packages))}")
    print(f"Activate this profile explicitly in the application environment:")
    print(f"export DATAFRAME_HANDOFF_CALIBRATION={shlex.quote(str(profile))}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
        sys.exit(str(error))
