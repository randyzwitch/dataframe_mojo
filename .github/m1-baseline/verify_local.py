"""Run a downloaded baseline in the M1 GPU environment with the established DuckDB oracle."""
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys



def load(path):
    return json.loads(path.read_text())


def parquet_library_identity(configured):
    path = Path(configured).resolve(strict=True)
    return {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def csv_rows(path):
    with path.open(newline="") as file:
        return list(csv.reader(file))


def profile_device(path, engine):
    with path.open(newline="") as file:
        rows = list(csv.DictReader(file))
    assert rows, f"Empty profile for {engine}"
    gpu = []
    for row in rows:
        submitted = int(row["gpu_launches"] or 0)
        completed = int(row["gpu_completed_launches"] or 0)
        assert submitted == completed and completed >= 0, row
        if completed:
            assert row["device_status"] == "completed" and row["result_device"] == "metal", row
            assert not row["fallback_reason"], row
            gpu.append(completed)
        else:
            assert row["result_device"] != "metal", row
    assert len(gpu) == (1 if engine == "metal" else 0), (engine, rows)
    return dict(result_device="metal" if gpu else "cpu", launches=sum(gpu))


def verify_modes(invoke, fixture, receipts, oracle):
    reports = {}
    for engine in ("cpu", "metal", "auto"):
        normalized = "accel" if engine == "metal" else engine
        for mode in (engine, "profile-" + engine):
            prefix = receipts / mode
            proc = invoke(mode, "mixed", fixture, prefix)
            proc.check_returncode()
            lines = [line.split() for line in proc.stdout.splitlines()]
            dispatch = [line for line in lines if line[:1] == ["DISPATCH"]]
            assert dispatch == [["DISPATCH", mode, normalized, "mixed", "13"]], mode
            timings = [line for line in lines if line[:1] == ["TIMING"]]
            count = 4 if mode == engine else 1
            if mode == engine:
                assert [t[1] for t in timings] == ["0", "1", "2", "3"]
                assert all(len(t) == 3 and int(t[2]) > 0 for t in timings)
            else:
                assert not timings
            for i in range(count):
                assert csv_rows(receipts / f"{mode}.{i}.csv") == oracle, (mode, i)
            reports[mode] = dict(dispatch=dispatch[0], oracle_outputs=count)
            if mode != engine:
                reports[mode]["profile"] = profile_device(receipts / f"{mode}.profile.csv", engine)
    return reports


def main():
    import duckdb

    artifact, wt, receipts = map(lambda s: Path(s).resolve(), sys.argv[1:])
    assert not sys.flags.optimize
    assert subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip() == "Apple M1"
    subprocess.run(["shasum", "-a", "256", "-c", "SHA256SUMS"], cwd=artifact, check=True)
    completed = load(artifact / "build-complete.json")
    rev = "58fd81ea0ea8d9810f75a342b730e59f04ac3d77"
    assert completed["product"] == rev and load(artifact / "workflow.json")["BUILD_OUTCOME"] == "success"
    trusted_driver = Path(__file__).resolve().parent / "src/public_worker.mojo"
    assert completed["driver_sha256"] == hashlib.sha256(trusted_driver.read_bytes()).hexdigest()
    dist = load(artifact / "dist/provider.json")
    baseline = wt / "m10-evidence/skew/base/dist.path"
    installed = load(Path(baseline.read_text().strip()) / "provider.json")
    assert dist["core_revision"] == installed["core_revision"] == rev
    assert installed["runtime_build_id"] == completed["runtime_build_id"] == dist["runtime_build_id"]
    compiler = subprocess.check_output(["mojo", "--version"], text=True).strip()
    assert compiler == installed["mojo"] == dist["mojo"]
    worker = artifact / "worker"
    assert hashlib.sha256(worker.read_bytes()).hexdigest() == completed["worker_sha256"]
    fixture = wt / "m9-evidence/mixed/release/results/balanced-13-171023.parquet"
    prior = wt / "m9-evidence/mixed-partials"
    assert hashlib.sha256((prior / "verified.sha256").read_bytes()).hexdigest() == "4f3fe59b2b22c7da91ea50eee147b67ec0a11486dffbb6edfc0aad758b13ae94"
    subprocess.run(["shasum", "-a", "256", "-c", "verified.sha256"], cwd=prior, check=True)
    assert hashlib.sha256(fixture.read_bytes()).hexdigest() == load(prior / "results/manifest.json")["files"]["shared-fragmented"]
    env = dict(os.environ, DATAFRAME_FINAL_RUNTIME_BUILD_ID=dist["runtime_build_id"], DATAFRAME_THREADS="8")
    # Empty explicitly disables the default calibration file lookup.
    env["DATAFRAME_HANDOFF_CALIBRATION"] = ""
    for name in ("DATAFRAME_EXECUTION_TRACE", "DATAFRAME_METAL_PLACEMENT_TRACE", "DATAFRAME_TRACE_PATHS",
                 "DATAFRAME_ACCEL_DEVICE", "DATAFRAME_ACCEL_MEMORY_LIMIT"):
        env.pop(name, None)
    configured_library = env["DATAFRAME_PARQUET_LIBRARY"]
    native_parquet_library = parquet_library_identity(configured_library)
    env["DATAFRAME_PARQUET_LIBRARY"] = native_parquet_library["path"]
    receipts.mkdir(parents=True, exist_ok=False)
    (receipts / "parquet-library-before.json").write_text(json.dumps(native_parquet_library, indent=2) + "\n")
    env["DYLD_LIBRARY_PATH"] = os.pathsep.join(p for p in [str(Path(env["CONDA_PREFIX"]) / "lib"), env.get("DYLD_LIBRARY_PATH")] if p)
    def invoke(*args):
        command = [worker, *args]
        proc = subprocess.run(command, capture_output=True, text=True, env=env, timeout=300)
        (receipts / (str(args[0]) + ".log")).write_text(proc.stdout + proc.stderr)
        return proc

    identity = invoke("identity")
    identity.check_returncode()
    assert identity.stdout.strip() == dist["runtime_build_id"]
    rejected = invoke("unknown", "mixed", receipts / "missing-file.parquet", receipts / "bad")
    assert rejected.returncode and "Unknown public engine" in rejected.stdout + rejected.stderr
    assert not any(line.startswith("DISPATCH ") for line in rejected.stdout.splitlines())

    oracle = [["k", "all", "nonnull", "net", "rows", "masked"]]
    db = duckdb.connect(config={"threads": 1})
    query = """SELECT k, count(DISTINCT v) + CAST(count(v)<count(*) AS BIGINT), count(DISTINCT v),
                      sum(s::HUGEINT), count(*), NULL FROM read_parquet(?, file_row_number=true)
               GROUP BY k ORDER BY min(file_row_number)"""
    oracle += [["" if v is None else str(v) for v in row] for row in db.execute(query, [str(fixture)]).fetchall()]
    reports = verify_modes(invoke, fixture, receipts, oracle)
    final_library = parquet_library_identity(configured_library)
    (receipts / "parquet-library-after.json").write_text(json.dumps(final_library, indent=2) + "\n")
    if final_library != native_parquet_library:
        raise ValueError("The native Parquet library path or SHA-256 changed during validation")
    (receipts / "verified.json").write_text(json.dumps(dict(product=rev, worker=completed["worker_sha256"],
        driver=completed["driver_sha256"], runtime=dist["runtime_build_id"], groups=len(oracle)-1,
        native_parquet_library=native_parquet_library, calibration="", results=reports), indent=2) + "\n")


if __name__ == "__main__":
    main()
