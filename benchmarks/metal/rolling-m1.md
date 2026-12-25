# Wide rolling profiles on Apple M1

These measurements cover single-column, trailing, unweighted Int32 windows on
the M1 Mac mini with Mojo 1.3.0 (421b1046), four CPU workers and identified
provider packages from db86d6c. Each workload uses a deterministic input with
repeated keys and roughly one null per 17 rows. It warms each engine once,
then alternates which engine runs first in each of six pairs. Times below
are medians of end-to-end public `profile` calls in milliseconds. Each call
must match the CPU answer, use the requested terminal device and report a
completed launch for every Metal submission. Validation is outside the
timer. The workloads ran serially with other builds and tests idle.

The average rank over 524,288 rows took about 56 ms on Metal and 71 ms on
CPU at both widths. At 131,072 rows the difference was small. The CPU won
on every median, dense rank and maximum in this sample and all operations
at 4,096 rows. These observations do not set placement thresholds. Run
local calibration with the relevant data shape before relying on automatic
placement.

## Reproduce

From a checkout containing the corresponding engine and benchmark, run

```sh
mkdir -p build
pixi run --locked python scripts/native_build.py build -I . benchmarks/metal/bench_rolling.mojo -o build/bench_rolling
DATAFRAME_THREADS=4 DATAFRAME_HANDOFF_CALIBRATION="" pixi run --locked build/bench_rolling
```

The recorded run compiled the benchmark functions into the public comparison
driver against the isolated release packages, with a dedicated entry point.
The command above builds them on their own. The raw output has one record
per timed call. Divide its nanoseconds by 1,000,000 for milliseconds.
The ratio is CPU time divided by Metal time. The remaining columns refer
to the terminal Metal operation. Peak bytes are the provider's reservation,
including staging. They exclude unrelated process memory.

| Operation | Rows | Width | CPU ms | Metal ms | CPU / Metal | Launches | Download bytes | Waits | Peak bytes |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| median | 4096 | 257 | 0.385 | 5.082 | 0.08 | 100 | 49152 | 1 | 199901 |
| average | 4096 | 257 | 0.487 | 4.947 | 0.10 | 100 | 49152 | 1 | 197845 |
| dense | 4096 | 257 | 0.484 | 5.508 | 0.09 | 108 | 49152 | 1 | 331093 |
| max | 4096 | 257 | 0.343 | 4.072 | 0.08 | 100 | 49152 | 1 | 197845 |
| median | 4096 | 4096 | 0.384 | 4.288 | 0.09 | 100 | 49152 | 1 | 230613 |
| average | 4096 | 4096 | 0.495 | 4.944 | 0.10 | 100 | 49152 | 1 | 197845 |
| dense | 4096 | 4096 | 0.464 | 5.676 | 0.08 | 108 | 49152 | 1 | 331093 |
| max | 4096 | 4096 | 0.265 | 4.136 | 0.06 | 100 | 49152 | 1 | 197845 |
| median | 131072 | 257 | 9.505 | 20.843 | 0.46 | 100 | 1572864 | 1 | 5820573 |
| average | 131072 | 257 | 18.555 | 17.474 | 1.06 | 100 | 1572864 | 1 | 5818517 |
| dense | 131072 | 257 | 15.465 | 26.346 | 0.59 | 113 | 1572864 | 1 | 10082453 |
| max | 131072 | 257 | 5.762 | 15.934 | 0.36 | 100 | 1572864 | 1 | 5818517 |
| median | 131072 | 4096 | 9.601 | 20.713 | 0.46 | 100 | 1572864 | 1 | 5851285 |
| average | 131072 | 4096 | 18.617 | 17.939 | 1.04 | 100 | 1572864 | 1 | 5818517 |
| dense | 131072 | 4096 | 15.947 | 26.373 | 0.60 | 113 | 1572864 | 1 | 10082453 |
| max | 131072 | 4096 | 6.274 | 15.736 | 0.40 | 100 | 1572864 | 1 | 5818517 |
| median | 524288 | 257 | 34.220 | 79.992 | 0.43 | 100 | 6291456 | 1 | 23275677 |
| average | 524288 | 257 | 71.763 | 56.605 | 1.27 | 100 | 6291456 | 1 | 23273621 |
| dense | 524288 | 257 | 57.678 | 113.758 | 0.51 | 115 | 6291456 | 1 | 40329365 |
| max | 524288 | 257 | 22.945 | 54.364 | 0.42 | 100 | 6291456 | 1 | 23273621 |
| median | 524288 | 4096 | 34.831 | 79.078 | 0.44 | 100 | 6291456 | 1 | 23306389 |
| average | 524288 | 4096 | 71.397 | 56.265 | 1.27 | 100 | 6291456 | 1 | 23273621 |
| dense | 524288 | 4096 | 60.276 | 113.471 | 0.53 | 115 | 6291456 | 1 | 40329365 |
| max | 524288 | 4096 | 26.096 | 55.843 | 0.47 | 100 | 6291456 | 1 | 23273621 |
