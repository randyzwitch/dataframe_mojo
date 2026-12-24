# Numeric features for model input

Use `FeatureMatrix[DType.float32]` or `FeatureMatrix[DType.float64]` to export
a frame as a contiguous CPU matrix. Select the columns in model order first.
The [runnable example](../../examples/feature_matrix.mojo) packs an Int32
quantity and a Float32 weight into three rows.

```sh
pixi run --locked mojo run -I providers/cpu -I . examples/feature_matrix.mojo
```

| Storage order | Shape | Element strides | Values in memory |
|---|---|---|---|
| `"C"` (default) | 3 × 2 | (2, 1) | 2, 0.25, 3, 0.5, 5, 1.5 |
| `"F"` | 3 × 2 | (1, 3) | 2, 3, 5, 0.25, 0.5, 1.5 |

Both layouts address a value at `row * row_stride + column * column_stride`.
Multiply strides by the element size for a byte-oriented consumer.
`matrix.values()` returns an immutable column retaining the storage. Keep
that column alive while a native reader uses its `unsafe_values()` pointer.
Use `value(row, column)` for checked access. An empty dimension means
there are no elements to read.

A single contiguous, non-repeating column with matching precision and
no nulls can share its storage, including a slice. This can retain the
entire source allocation. `copy=True` forces independent storage.
Multiple columns, chunks and type conversion require packing. The
implementation traverses typed buffers and allocates one output payload.
`shares_input()` identifies a shared payload and `packed_bytes()` reports
new logical payload bytes, excluding allocator overhead, input storage
and metadata. The example packs 24 bytes in either layout.

Integer and floating inputs through 64 bits are supported. Integer values
must be exactly representable at the requested precision. Float64 values
must round-trip when converted to Float32, except that a NaN stays a NaN
without a payload guarantee. Infinities and signed zeros are valid values.
A null raises unless `null_as_nan=True`, which removes the distinction
between missing values and valid NaNs. Encode category labels and choose
temporal units explicitly before constructing the matrix. Object, Boolean,
decimal, nested and logical temporal columns are rejected.
