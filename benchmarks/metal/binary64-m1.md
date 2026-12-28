# Float64 projections on Apple M1

The CPU was faster than forced Metal in all 15 comparisons. At 524,288
rows a ratio took 0.838 ms on CPU and 24.453 ms on Metal. Even the
weighted expression took 1.610 ms on CPU and 24.492 ms on Metal.
Automatic placement reported `missing_calibration` and used CPU every
time. These measurements give no reason to install a Metal threshold
for these materialized projections.

## Method

The Mac mini ran Mojo 1.3.0 (421b1046) with four CPU workers, optimization
level 2 and identified packages built at 8294887. The driver used the
same benchmark functions as [bench_binary64.mojo](bench_binary64.mojo)
in a combined executable compiled against the release packages with
`-j 1 --target-accelerator=metal:1`. The CPU build ID begins with
`540460a009cb` and the Metal ID with `faedb14e58e1`. Calibration discovery
was disabled. No other tests, benchmarks or compilation ran during timing.

The nullable Float64 inputs have a null every 17 rows in x and every 29
in y. The five expressions are `x + y`, `x * y`, `x / y`, `(x - 1.25) / 0.5`
and `abs(2 * x + 0.25 * y)`. Each mode ran once to warm up. The starting
mode rotated across six timed rounds. Each engine ran twice in each
position. The medians below include the public `profile` call through
materialization. Outside the timer the driver checked output names, row
counts, validity, exact result bits, terminal device and launch completion
for all 270 timed calls.

## Results

Times are in milliseconds. The ratio divides CPU time by forced Metal
time. The remaining columns are for forced Metal. Bytes are logical
transfers. A zero upload can mean a mapped input. The peak is the
largest observed reservation across trials and excludes process memory
outside the provider. Every submitted launch completed. CPU and auto
reported zero launches, transfers and device waits.

| Expression | Rows | CPU ms | Metal ms | Auto ms | CPU / Metal | Launches | Upload bytes | Download bytes | Waits | Peak bytes |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| add | 4096 | 0.084 | 0.718 | 0.090 | 0.12 | 1 | 0 | 32768 | 1 | 163840 |
| product | 4096 | 0.073 | 0.618 | 0.087 | 0.12 | 1 | 0 | 32768 | 1 | 163840 |
| ratio | 4096 | 0.070 | 0.607 | 0.083 | 0.12 | 1 | 0 | 32768 | 1 | 163840 |
| scale | 4096 | 0.097 | 0.603 | 0.101 | 0.16 | 1 | 80 | 32768 | 1 | 114848 |
| weighted | 4096 | 0.122 | 0.633 | 0.125 | 0.19 | 1 | 128 | 32768 | 1 | 164096 |
| add | 131072 | 0.248 | 6.120 | 0.274 | 0.04 | 2 | 0 | 1048576 | 2 | 2129920 |
| product | 131072 | 0.247 | 6.111 | 0.262 | 0.04 | 2 | 0 | 1048576 | 2 | 2129920 |
| ratio | 131072 | 0.229 | 6.333 | 0.261 | 0.04 | 2 | 0 | 1048576 | 2 | 2129920 |
| scale | 131072 | 0.282 | 6.517 | 0.289 | 0.04 | 2 | 160 | 1048576 | 2 | 1589408 |
| weighted | 131072 | 0.349 | 6.597 | 0.377 | 0.05 | 2 | 256 | 1048576 | 2 | 2130176 |
| add | 524288 | 1.085 | 22.880 | 0.967 | 0.05 | 8 | 0 | 4194304 | 8 | 2129920 |
| product | 524288 | 0.893 | 23.785 | 0.885 | 0.04 | 8 | 0 | 4194304 | 8 | 2129920 |
| ratio | 524288 | 0.838 | 24.453 | 0.847 | 0.03 | 8 | 0 | 4194304 | 8 | 2129920 |
| scale | 524288 | 0.943 | 25.442 | 1.117 | 0.04 | 8 | 640 | 4194304 | 8 | 1589408 |
| weighted | 524288 | 1.610 | 24.492 | 1.786 | 0.07 | 8 | 1024 | 4194304 | 8 | 2130176 |

The eight waits and 4 MiB of output for each large projection make this
a measurement of complete queries. These timings alone cannot isolate
the cost of the integer arithmetic, host processing or synchronization.
They do not cover a downstream consumer that could keep results on the GPU.

## Reproduce the workload in a checkout

```sh
mkdir -p build
pixi run --locked python scripts/native_build.py build -I . \
  benchmarks/metal/bench_binary64.mojo -o build/bench_binary64
DATAFRAME_THREADS=4 DATAFRAME_HANDOFF_CALIBRATION="" \
  pixi run --locked build/bench_binary64
```

A source checkout can report a different build identity from a packaged
provider. Record that identity and the fallback reason with local results.
