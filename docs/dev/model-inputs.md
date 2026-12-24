# Model-ready numeric features

This example keeps preprocessing state on the training side of the split. It
uses training rows to fit a mean for missing area values and a bounded,
first-seen category mapping. Null and unseen neighborhood labels use code
zero. The holdout split never adds labels or changes the imputation mean.

The example checks row and feature counts, the output column dtypes, and sample
values after the numeric frames cross an IPC boundary. The category map has a
fixed maximum of two labels, so the example does not create a dense one-hot
column for every observed value. Keep the integer category code for a model
that supports categorical inputs. Use a deliberately bounded one-hot expansion
only when the model requires it.

Build the native IPC library and run the example from the repository root.

```sh
pixi run --locked prepare-native
mkdir -p build/model-inputs
pixi run --locked mojo run -I providers/cpu -I . examples/model_inputs.mojo
```

The example has no ML dependency. `FeatureMatrix[DType.float32]` is the numeric
model boundary. It checks exact conversion of integer columns and rejects
nulls unless explicitly imputed. The values, feature order and layout are
visible before they reach a model library. The same validated matrix can be
passed to a native CPU model consumer. Apple Metal embeddings can consume a
query matrix through the optional `dataframe_metal` embedding API.

For dense matrices, one-hot encoding can multiply memory by the number of
distinct labels. Prefer a small stable code map, a selected bounded set of
labels, or a sparse representation when the category domain is large. The
[Arrow guide](arrow.md) documents the interchange used here, and the
[FeatureMatrix guide](feature-matrix.md) describes shape, strides, precision
and null behavior.
