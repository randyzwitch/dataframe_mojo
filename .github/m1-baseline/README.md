# Public M1 baseline compile pilot

This helper branch changes the existing Examples workflow to manual dispatch only. A single standard macos-26 runner checks out product revision 58fd81ea separately and compiles the public-only baseline worker. The build uses the repository lock, Mojo 1.3.0.dev2026113005, Xcode 26.6 (17F113), SDK 26.5 (25F70), and the target flags recorded on the M1. It requests the runner's normal VM settings. Its 7 GB of RAM might be insufficient.

After publishing the helper, dispatch `gh workflow run examples.yml --ref ci/m1-public-worker-baseline-58fd`. Download the artifact from that run with `gh run download RUN_ID -n m1-baseline-58fd-RUN_ID-ATTEMPT`. Unpack `baseline-evidence.tar` into a fresh directory and check `shasum -a 256 -c SHA256SUMS` there. The workflow records tool versions, source digests, command lines, compilation exit status, memory samples, binary hashes and Mach-O link metadata. A runner lost to an OS kill can leave only the Actions log. A usable artifact contains `build-complete.json`, an arm64 executable, three Mojo packages and their provider manifest.

On the local M1, inspect `otool-L.txt`, `otool-l.txt` and `load-commands.txt` for SDK, deployment version, library commands and rpaths. The acceptance script runs through the established GPU Pixi environment and its normal library directory, using the previously verified local native reader. The verifier records the reader’s resolved path and SHA-256 before opening the fixture and checks both again after the 15 output comparisons. It checks the worker hash and embedded build identity, confirms an unknown engine is rejected before input is opened, and checks four ordinary collects plus a separate profile for each of CPU, Metal and uncalibrated auto. All 15 answers match the DuckDB oracle when validation passes. The CPU and uncalibrated auto profiles must report zero GPU launches; the forced Metal profile must show completed Metal execution without fallback. The ordinary collects have separate dispatch receipts. Actual device placement is measured in the profiles. Retrieve the helper at the workflow's recorded commit for the verification command. Run this through the exclusive M1 queue. Supply fresh absolute artifact and receipt directories.

```bash
wt="$HOME/github/dataframe_mojo-ports-wt"
export DATAFRAME_PARQUET_LIBRARY="$wt/five-final/build/dfparquet/libdfparquet.dylib"
"$wt/nov24-toolchain-validation/bin/pixi" run --locked -e gpu \
  --manifest-path "$wt/m10-evidence/skew/src-base/pixi.toml" \
  "$HOME/github/dataframe_mojo-ports/.pixi/envs/oracle/bin/python" \
  /path/to/helper/.github/m1-baseline/verify_local.py /path/to/artifact "$wt" /path/to/new-receipts
```

Only the local M1 receipts establish that the transported baseline loads and reaches Metal. The pilot builds one baseline; it yields no candidate speedup comparison.
