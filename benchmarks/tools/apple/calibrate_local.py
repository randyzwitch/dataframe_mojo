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

from metal_calibration import WORKLOADS, capture_main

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


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="new directory for all artifacts")
    parser.add_argument("--sizes", nargs="+", type=int, default=[65539, 131101, 262147])
    parser.add_argument("--audit-size", type=int, default=196613)
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument("--timeout", type=float, default=600, help="seconds per capture or audit case")
    args = parser.parse_args(argv)
    minimum, maximum, *_ = WORKLOADS["reductions"]
    if len(set(args.sizes)) < 3 or any(not minimum <= n <= maximum for n in args.sizes):
        parser.error(f"Use three distinct sizes between {minimum:,} and {maximum:,} rows.")
    if not min(args.sizes) < args.audit_size < max(args.sizes) or args.audit_size in args.sizes:
        parser.error("Choose an audit size between the smallest and largest capture sizes that was not measured.")
    if args.repetitions < 3 or args.rounds < 2 or not 0 < args.timeout < float("inf"):
        parser.error("Use at least three repetitions, two rounds and a finite positive timeout.")
    if (platform.system(), platform.machine()) != ("Darwin", "arm64"):
        parser.error("Metal calibration requires an Apple silicon Mac.")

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
    capture = directory / "measurements"
    profile = capture_main([
        str(binary), str(capture), "--sizes", *map(str, args.sizes),
        "--rounds", str(args.rounds), "--repetitions", str(args.repetitions),
        "--timeout", str(args.timeout),
    ])
    # Audit independent inputs for an integer sum and nullable mixed reductions.
    audit = [audit_case(binary, profile, args.audit_size, *case, args.repetitions, args.timeout)
             for case in ((0, 1, 0), (1, 8, 7))]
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
