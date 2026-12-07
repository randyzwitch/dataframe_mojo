# Dataframe contract suite

Tests start from observable dataframe behavior and independent reference
semantics. The [coverage guide](../docs/dev/design/test-coverage-plan.md) describes the
contracts, adversarial dimensions and evidence to maintain.

| Directory | Responsibility |
| --- | --- |
| `public_contracts/` | API values, schema, ordering, nulls and errors |
| `storage_ownership/` | Views, aliases, chunks and resource lifetime |
| `kernel_equivalence/` | Specialized implementations versus scalar semantics |
| `planner_correctness/` | Rewrites with execution settings fixed |
| `execution_modes/` | Batches, workers and backends with optimization fixed |
| `interchange/` | Format compatibility, metadata and foreign ownership |
| `support/` | Logical generators, production adapters and typed comparisons |
| `tooling/` | Suite orchestration, runtime policy and runner checks |

Tests import and exercise the production dataframe library. Independent models
compute expected values; adapters materialize the same logical inputs into
different physical layouts.

Build the native Parquet dependency once with
`pixi run -e native build-dfparquet`, then run `pixi run test`.
Select areas with `pixi run test --areas public storage`, or related modules with
`pixi run test --contracts types.cast`.
The runner discovers test functions automatically; named groups, strict known
failures and capability gates live in
[tooling/suite_policy.mojo](tooling/suite_policy.mojo).

Default `--packaging areas` builds one ordinary executable per contract area and
continues after area build or process failures. `--packaging combined` explicitly
shares one ordinary executable and can require substantially more compiler memory.
Both modes compile one fatal dispatcher and launch a fresh process for each
selected full case ID. A full default run therefore builds seven executables
instead of sixteen, while retaining contract areas, canonical IDs and fixtures.
Run metadata and logs are stored under `build/contract-tests/`. Shared builds cut compile time
well: ten fatal cases took 1,364 s built separately and 143 s in one dispatcher,
and eight ordinary cases took 375 s against 217 s (one Linux run, Oct 2026).

An unrelated error or unexpected pass fails a strict expected-failure check.
Fatal defects run in isolated processes and must match both the recorded
platform-specific exit status and diagnostic. An XFAIL establishes the first reached defect; later
combinations in that test remain unvalidated.

Hardware omissions are recorded as `SKIP(capability)`. Enable actual Metal checks
with `--capabilities metal` after probing the native device. An enabled test fails
if its prerequisites are absent. Hosted macOS CI has no usable Metal device;
`scripts/test_metal_local.sh` runs the native contracts on an Apple silicon
Mac. Extreme Date fields are checked against an independent Int128
Gregorian model across the signed day-storage domain.
Global FIRST/LAST/ARGMIN/ARGMAX are checked on several workers against the
eager answer (`planner_correctness/test_positional_reductions.mojo`).

Semantic tests, generators, comparisons and runner checks use Mojo. Python is
limited to independent external format adapters and tests of Python benchmark,
calibration and diagram tools. After the full suite,
`pixi run -e oracle test-interchange-oracles` checks actual writer artifacts with
independent consumers; CI runs this separately.

Every program under `tests/` must be run by the contract runner, CI, a pixi task
or a documented script. `scripts/check_test_reachability.py` fails CI for any
file in `tooling/`, `support/` or `tests/*.mojo` that nothing runs or imports.
