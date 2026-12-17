"""Write a revision-specific receipt after release-critical Apple GPU tests pass."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import shlex
import shutil
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
CONTRACTS = [
    "missing and calibrated placement with completed launches",
    "mismatched calibration identities",
    "memory budget and completed native work",
    "numeric replay and completed discarded launches",
]


def contract_results(output):
    lines = output.splitlines()
    if len(lines) != 1 + len(CONTRACTS) or not lines[0].startswith("Identity "):
        raise ValueError("Metal contract output is missing required results.")
    if lines[1:] != [f"PASS {contract}" for contract in CONTRACTS]:
        raise ValueError("A required Metal contract failed or was skipped.")
    return json.loads(lines[0].removeprefix("Identity "))


def git(*args):
    return subprocess.check_output(["git", "-C", ROOT, *args], text=True).strip()


def committed_revision():
    if git("status", "--porcelain"):
        raise ValueError("Commit the validation inputs and use a clean checkout.")
    return git("rev-parse", "HEAD")


def run_logged(log, directory, name, *command):
    log.write(f"\n== {name}\n")
    log.write(shlex.join(map(str, command)) + "\n")
    log.flush()
    completed = subprocess.run(command, cwd=directory, text=True,
                               stdout=subprocess.PIPE, stderr=log)
    log.write(completed.stdout)
    log.flush()
    completed.check_returncode()
    return completed.stdout.strip()


def validate(directory):
    if (platform.system(), platform.machine()) != ("Darwin", "arm64"):
        raise ValueError("Metal validation requires an Apple silicon Mac.")
    revision = committed_revision()
    directory.mkdir(parents=True, exist_ok=False)
    (directory / "build").mkdir()
    logfile = directory / "validation.log"
    print(f"Metal validation log will be written to {logfile}", flush=True)
    stage = directory / "packages"
    with logfile.open("w") as log:
        run = lambda name, *cmd: run_logged(log, directory, name, *cmd)

        compiler = run("Mojo compiler", "mojo", "--version")
        sdk = run("macOS SDK", "xcrun", "--sdk", "macosx", "--show-sdk-version")
        prefix = Path(os.environ["CONDA_PREFIX"])
        candidates = [
            json.loads(path.read_text())
            for path in (prefix / "conda-meta").glob("max-core-*.json")
        ]
        max_core, = (value for value in candidates if value["name"] == "max-core")
        max_sdk = {key: max_core[key] for key in ("name", "version", "build")}
        log.write(json.dumps(max_sdk) + "\n")
        probe = directory / "metal-available"
        run("Build Metal device probe", "mojo", "build", "-j", "1", "-I", ROOT,
            ROOT / "tests/tooling/metal_available.mojo", "-o", probe)
        if run("Metal device", probe) != "available":
            raise ValueError("Mojo reports no usable Metal device.")

        run("Build identified packages", sys.executable, ROOT / "scripts/build_package.py",
            "--output", stage)
        provider = json.loads((stage / "provider.json").read_text())
        if provider["engine_revision"] != revision or provider["engine_dirty"]:
            raise ValueError("Packaged validation inputs do not match the receipt revision.")
        # Keep the checkout off the contract compiler's search path. Mojo
        # can otherwise resolve transitive test imports to source modules,
        # bypassing the identified packages selected by the entry point.
        harness = directory / "harness"
        shutil.copytree(ROOT / "tests", harness / "tests")
        driver = directory / "metal-release-validation"
        run("Build Metal release contracts", "mojo", "build", "-j", "1", "-O1",
            "-I", stage, "-I", harness,
            harness / "tests/tooling/metal_release_validation.mojo", "-o", driver)
        identity = contract_results(run("Metal release contracts", driver))
        if identity["runtime_build_id"] != provider["runtime_build_id"]:
            raise ValueError("Metal contracts used a different provider build.")

        oracle = directory / "division-oracle"
        run("Exact Fraction oracle", sys.executable,
            ROOT / "scripts/check_metal_numeric_accuracy.py", "--output", oracle)
        division = directory / "metal-float-division-device"
        division_source = harness / "check_metal_float_division_device.mojo"
        shutil.copyfile(ROOT / "scripts" / division_source.name, division_source)
        run("Build actual-device Float32 division check", "mojo", "build",
            "-j", "1", "-O3", "-I", stage, "-I", harness,
            division_source, "-o", division)
        fixtures = oracle / "fixtures.csv"
        fixture_count = len(fixtures.read_bytes().splitlines())
        answer = run("Actual-device Float32 division", division, fixtures)
        if fixture_count == 0 or answer != (
            f"PASS actual Metal Float32 division against the exact oracle: {fixture_count}"
        ):
            raise ValueError("Independent device check did not verify every fixture.")

    if committed_revision() != revision:
        raise ValueError("Checkout revision changed during Metal validation.")
    receipt = {
        "schema_version": 1,
        "revision": revision,
        "verified_utc": datetime.now(timezone.utc).isoformat(),
        "compiler": compiler,
        "macos_sdk": sdk,
        "max_sdk": max_sdk,
        "identity": identity,
        "capability_skips": 0,
        "passed_contracts": CONTRACTS,
        "independent_float32_division_fixtures": fixture_count,
        "validation_log_sha256": hashlib.sha256(logfile.read_bytes()).hexdigest(),
    }
    pending = directory / "receipt.json.tmp"
    pending.write_text(json.dumps(receipt, indent=2) + "\n")
    pending.replace(directory / "receipt.json")
    print(f"Apple GPU validation passed. Receipt written to {directory / 'receipt.json'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="new directory for the receipt and log")
    args = parser.parse_args()
    try:
        validate(args.output.resolve())
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        sys.exit(str(error))


if __name__ == "__main__":
    main()
