"""Run a downloaded baseline in the M1 GPU environment with the established DuckDB oracle."""
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import duckdb


def load(path):
    return json.loads(path.read_text())


def csv_rows(path):
    with path.open(newline="") as file:
        return list(csv.reader(file))


def main():
    artifact, wt, receipts = map(lambda s: Path(s).resolve(), sys.argv[1:])
    assert not sys.flags.optimize
    assert subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip() == "Apple M1"
    subprocess.run(["shasum", "-a", "256", "-c", "SHA256SUMS"], cwd=artifact, check=True)
    completed = load(artifact / "build-complete.json")
    rev = "58fd81ea0ea8d9810f75a342b730e59f04ac3d77"
    assert completed["product"] == rev and load(artifact / "workflow.json")["BUILD_OUTCOME"] == "success"
    dist = load(artifact / "dist/provider.json")
    baseline = wt / "m10-evidence/skew/base/dist.path"
    installed = load(Path(baseline.read_text().strip()) / "provider.json")
    assert dist["core_revision"] == installed["core_revision"] == rev
    assert installed["runtime_build_id"] == completed["runtime_build_id"] == dist["runtime_build_id"]
    compiler = subprocess.check_output(["mojo", "--version"], text=True).strip()
    assert compiler == installed["mojo"] == dist["mojo"]
    worker = artifact / "worker"
    fixture = wt / "m9-evidence/mixed/release/results/balanced-13-171023.parquet"
    prior = wt / "m9-evidence/mixed-partials"
    assert hashlib.sha256((prior / "verified.sha256").read_bytes()).hexdigest() == "4f3fe59b2b22c7da91ea50eee147b67ec0a11486dffbb6edfc0aad758b13ae94"
    subprocess.run(["shasum", "-a", "256", "-c", "verified.sha256"], cwd=prior, check=True)
    assert hashlib.sha256(fixture.read_bytes()).hexdigest() == load(prior / "results/manifest.json")["files"]["shared-fragmented"]
    env = dict(os.environ, DATAFRAME_FINAL_RUNTIME_BUILD_ID=dist["runtime_build_id"], DATAFRAME_THREADS="8")
    for name in ("DATAFRAME_HANDOFF_CALIBRATION", "DATAFRAME_EXECUTION_TRACE", "DATAFRAME_METAL_PLACEMENT_TRACE"):
        env.pop(name, None)
    assert Path(env["DATAFRAME_PARQUET_LIBRARY"]).is_file()
    receipts.mkdir(parents=True, exist_ok=False)
    env["DYLD_LIBRARY_PATH"] = os.pathsep.join(p for p in [str(Path(env["CONDA_PREFIX"]) / "lib"), env.get("DYLD_LIBRARY_PATH")] if p)
    for mode in ("identity", "cpu", "profile"):
        prefix = receipts / mode
        command = [worker, mode] if mode == "identity" else [worker, mode, "mixed", fixture, prefix]
        proc = subprocess.run(command, capture_output=True, text=True, env=env)
        prefix.with_suffix(".log").write_text(proc.stdout + proc.stderr)
        proc.check_returncode()
        if mode == "identity":
            assert proc.stdout.strip() == dist["runtime_build_id"]
        else:
            assert [r for r in proc.stdout.splitlines() if r.startswith("LAYOUT ")] == ["LAYOUT 1 13"]

    oracle = [["k", "all", "nonnull", "net", "rows", "masked"]]
    db = duckdb.connect(config={"threads": 1})
    query = """SELECT k, count(DISTINCT v) + CAST(count(v)<count(*) AS BIGINT), count(DISTINCT v),
                      sum(s::HUGEINT), count(*), NULL FROM read_parquet(?, file_row_number=true)
               GROUP BY k ORDER BY min(file_row_number)"""
    oracle += [["" if v is None else str(v) for v in row] for row in db.execute(query, [str(fixture)]).fetchall()]
    for name in ["cpu.0.csv", "cpu.1.csv", "cpu.2.csv", "cpu.3.csv", "profile.0.csv"]:
        assert csv_rows(receipts / name) == oracle, name
    with (receipts / "profile.profile.csv").open(newline="") as file:
        launched = [row for row in csv.DictReader(file) if int(row["gpu_launches"] or 0) > 0]
    assert len(launched) == 1
    row = launched[0]
    assert row["device_status"] == "completed" and not row["fallback_reason"]
    assert int(row["gpu_completed_launches"]) == int(row["gpu_launches"])
    (receipts / "verified.json").write_text(json.dumps(dict(product=rev, worker=completed["worker_sha256"],
        runtime=dist["runtime_build_id"], cpu_outputs=4, gpu_outputs=1, groups=len(oracle)-1,
        launches=int(row["gpu_completed_launches"])), indent=2) + "\n")


if __name__ == "__main__":
    main()
