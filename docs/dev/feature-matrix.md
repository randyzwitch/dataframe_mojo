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

Passing `device="metal"` to the CPU exporter raises. Use the
[Metal exporter](#metal-dlpack-export) to request a device copy.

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

## Metal DLPack export

A native consumer that accepts a Metal buffer can take ownership of a
[versioned DLPack tensor](https://github.com/dmlc/dlpack/blob/v1.2/include/dlpack/dlpack.h)
from the Metal provider. The [example](../../examples/metal_dlpack.mojo)
exposes a C function. The producer call in Mojo is

```mojo
from dataframe import FeatureMatrix
from dataframe_metal.dlpack import export_metal_dlpack

var matrix = FeatureMatrix[DType.float32](frame)
var handle = export_metal_dlpack(matrix, memory_limit_bytes=64 * 1024 * 1024)
```

Transfer `handle` as a `DLManagedTensorVersioned *`. The consumer must
call `handle->deleter(handle)` exactly once, even on rejection. Keep the
producer library loaded through that call. The producer can drop its
matrix immediately. The consumer must wait for all commands using the
buffer to finish before releasing the tensor.

- On Apple silicon, build for Metal and use device zero. The returned
  tensor has two dimensions, element strides, zero byte offset and
  `kDLMetal` storage. It preserves dense C or F order and Float32 or Float64
  bits. Float64 storage does not imply native Float64 arithmetic.
- The exporter copies the values into an independent shared-storage
  `MTLBuffer` synchronously. The data field is the Objective-C buffer
  handle. A consumer can use its own queue and modify the copy. An empty
  tensor has a null data field and retains its shape and strides.
- The smaller of the explicit and configured device limits applies to
  each export. The reservation lives until release. Simultaneous exports
  have separate budgets. The CPU matrix and packing costs are additional.
- Choose the matrix's null policy before exporting. A dense DLPack
  tensor has no validity bitmap.

Run the [native consumer](../../tests/tooling/metal_dlpack.m) on a Mac
with the Apple command line tools installed. The check reads the buffer
using a Metal blit on a separate queue and compares the bytes. It also
exercises empty matrices, slices, independent copies, rejection and
the CPU-only build. To test a built Metal package, pass the directory
containing `dataframe_metal.mojoc` as the script's first argument.

```sh
pixi run --locked bash scripts/check_metal_dlpack.sh
```

## Exporting resident columns

For an existing [snapshot](metal-resident.md), select non-null Float32
or Float64 columns of the same type in the desired order. For example,

```mojo
from dataframe_metal.dlpack import export_resident_dlpack

var handle = export_resident_dlpack(snapshot, ["height", "weight"])
```

The result uses the same ownership and device contract as the matrix
export above. It is a dense, column-major copy. The provider copies each
column into the shared Metal buffer and waits before returning. These
copies count as downloads because the destination is accessible to the
host. No intermediate CPU dataframe or feature matrix is created.

The snapshot's memory limit covers all outstanding exports together
with the original columns. Each copy counts as retained output until
the consumer calls its deleter. The consumer may outlive the snapshot.
A missing column, mixed types or an empty name list raises an error.
A selection with no matches is a valid zero-row tensor.

To remove incomplete observations before exporting, filter the snapshot
using its [supported predicates](metal-resident.md).

```mojo
from dataframe import col

var complete = snapshot.filter(
    col("height").is_not_null() & col("weight").is_not_null()
)
var handle = export_resident_dlpack(complete, ["height", "weight"])
```

The first pass counts matching rows so the output allocation has exactly
the required shape. The second pass retains positions on the GPU and
gathers columns in input order. Both passes use pages of up to 65,536
rows. The snapshot budget must fit the output and a working page.
A selected null causes an error because the tensor carries no validity
bitmap. Nulls on excluded rows are harmless.

## Metal DLPack import

To read a result from a native Metal producer, first wait for the producer's
last write to finish. Then transfer ownership of its
`DLManagedTensorVersioned *` to the provider. In this example `handle` is a
mutable Mojo `Int` containing that pointer.

```mojo
from dataframe_metal.dlpack import import_metal_dlpack

var frame = import_metal_dlpack(handle, ["prediction", "score"])
```

Use only a trusted native producer. The descriptor, layout pointers,
Objective-C buffer and any release function must remain valid until the
call releases them. Never pass the address of a Python capsule, a legacy
`DLManagedTensor`, a CPU data pointer or a handle you have already consumed.
The call clears `handle` and calls the supplied deleter once on success or
failure. The dataframe owns a copy of each column after the call returns.

The importer accepts version 1, two-dimensional Float32 or Float64 tensors
in dense C or F order. Supply a unique name per column. It accepts an
aligned byte offset within a shared-storage buffer on the default device.
An empty input can omit its data pointer. Before DLPack 1.2 a missing
stride array implies C order. Later descriptors must supply strides.

There is no implicit device synchronization. Private GPU storage, arbitrary
strides, missing-value masks and direct adoption of the original buffer
are outside this interface. The copy uses host memory for the result.
The [native check](../../tests/tooling/metal_dlpack.m) writes to a buffer
on the GPU, waits for completion and overwrites the original bytes in the
producer's deleter to check that the dataframe has its own storage.
