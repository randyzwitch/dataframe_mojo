# Metal paired moments and fixed-width vector similarity

Issues [#1836](https://github.com/randyzwitch/dataframe_mojo/issues/1836)
and [#1837](https://github.com/randyzwitch/dataframe_mojo/issues/1837)
are evaluated by the standalone packed-input experiment
`benchmarks/metal/bench_analytics.mojo`.

For repeated queries against a dataframe array column, use the
[resident embedding search](metal-resident.md#search-a-fixed-width-array-column).

## Implementation and eligibility

Paired moments use two packed Float32 planes and one byte per row for
the conjunction of both validity masks and the optional filter. The device
prototype initially accepts integral Float32 values in [-128, 128] in
the included rows and at most 8,388,608 rows. One device thread emits the
six integer partials for 256 rows: count, sums, squared sums and cross
sum. The bounded partials fit Int32. The host builds exact Int64 centered
numerators before converting to Float64 and finishing Pearson correlation
and covariance with the requested nonnegative ddof. Constants and fewer
than two valid pairs produce NaN correlation. Covariance needs a positive
denominator. The CPU baseline uses the existing CoMomentState, including
its scaling logic, for the same mask. All other numeric values need the
CPU path. A production integration would also need the existing
chunk-alignment and predicate machinery to produce these packed planes.

The vector experiment accepts one packed, non-null Float32 candidate
matrix and one query vector of matching positive width up to 4096.
Zero and finite magnitudes in [1e-6, 1e6] are eligible, keeping Float32
norm products in range. One thread walks a row and returns inner
product, cosine and Euclidean distance. It shares the single device
query buffer across rows. The CPU packed baseline fuses the same
three results and reuses the query norm, with a Float64 cosine fallback
for extreme Float32 values. The independent check uses a Float64 cosine
reference and known analytic vectors. NaN cosine is expected for zero
and non-finite directions. An actual array integration must check
both outer and child validity, dtype, shape and offsets, and use the
existing CPU array/list path for unsupported layouts, including
child-null and length errors.

## Reproduction

Run CPU correctness and Metal compilation independently.

```sh
pixi run mojo build --target-accelerator=unknown -I . benchmarks/metal/bench_analytics.mojo -o build/analytics-cpu
build/analytics-cpu --check
pixi run -e gpu mojo build -I . benchmarks/metal/bench_analytics.mojo -o build/bench_analytics
build/bench_analytics 5
```

The benchmark is single-worker CPU and runs device submissions serially.
Record the host and GPU model, operating system, compiler version and
commit along with the output. Pair cases cover 4,097, 65,536 and 1,048,576
rows, dense and masked. Embedding cases cover 1,024, 16,384 and 65,536 rows
at widths 31, 32, 33, 128 and 768. All samples are validated;
the first kernel sample can include startup costs. The first upload
allocates and uploads inputs and allocates device output. Subsequent
repetitions reuse these buffers. Each sample measures CPU computation,
kernel submission and synchronization, readback (with host result
allocation), and host finishing for paired moments. Eligibility is
measured once for each case. The full-latency estimate sums the measured
phases, while resident latency omits the one-time eligibility and upload.
The timing does not include context creation, DataFrame planning,
chunk/mask preparation, public API output construction or independent
benchmark answer validation. In particular, these measurements cannot
be used as the full public-query calibration.

The Linux CPU check exercises the same tile and row computation bodies
with host memory, plus independent centered two-pass moments, constants,
one and zero valid pairs, ddof 0/1/2, masked rows, unequal extreme scales,
NaN, vector widths around 32/64/128, zero and reversed vectors, extreme
magnitudes and invalid widths.

Automatic placement is disabled for both experiments. The initial
integer-valued paired-moment subset and packed vector path are
intentionally limited, and the prototype timings need to be compared
with actual public CPU query costs before considering integration.
