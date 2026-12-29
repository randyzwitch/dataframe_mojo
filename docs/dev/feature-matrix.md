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

## DLPack for a CPU tensor consumer

`export_dlpack(matrix)` returns the address of a read-only
[DLManagedTensorVersioned](https://github.com/dmlc/dlpack/blob/v1.0/include/dlpack/dlpack.h)
using the 64-bit DLPack 1.0 C ABI. Use a consumer that supports the versioned
descriptor and honors its read-only flag. The descriptor owns a reference to
the storage and its own shape and strides. It remains valid when the frame
and matrix go out of scope. **Transfer it once**. The recipient calls
`tensor->deleter(tensor)` exactly once after its last access. If no consumer
accepts it, the sender must do this instead. Do not free the data separately,
reuse the pointer, or unload the producing library while a tensor is live.

This is a synchronous two-dimensional CPU export on device 0. The data pointer
already includes any slice offset, the byte offset is zero, and strides are
in scalar elements. Empty tensors have a null data pointer. Matrix construction
handles layout conversion and the explicit null policy described above.
Export shares the resulting Float32 or Float64 buffer without another copy.
Only C and F dense layouts are supported. No validity bitmap is transferred.

Passing `device="metal"` raises. A future device export would need a Metal
buffer handle and byte offset, device identity, agreement on queue ordering
and completion, and a lease retaining the buffer and its memory reservation
until the last consumer command completes. A host address alone cannot
provide that contract.

The optional [consumer check](../../scripts/check_dlpack.py) uses NumPy 2.x
to read a shared slice, a forced copy, packed C and F matrices and an empty
two-column matrix. It checks both null policies on a slice containing a
valid NaN. Two simultaneous exports survive destruction of their producer.
Each is released exactly once after its last view dies. The check also
covers an unclaimed capsule and a dtype rejected by NumPy. On macOS, run

```sh
mkdir -p build
pixi run --locked mojo build -I providers/cpu -I . --emit shared-lib examples/dlpack.mojo -o build/dlpack.dylib
pixi run --locked -e oracle python scripts/check_dlpack.py build/dlpack.dylib
```
