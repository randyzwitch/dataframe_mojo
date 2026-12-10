"""Mojo functions run inside expressions: `Expr.map_batches` calls one on
a whole Series, `Expr.map_elements` on each value.

An expression is a flat list of plain nodes, so a function rides in its
node as an address. A thin function pointer is one machine word with no
captured state: it copies, compares and survives every plan rewrite like
any other integer field, and the node's other fields say how to call it.

A per-value function also needs a loop that reads its argument type from a
column and writes its result type to another. `Expr.map_elements` builds
that loop (`map_values`) for the function's own argument and result types
when the expression is made, and stores the loop's address next to the
function's, so the evaluator calls one compiled loop per column and the
function's argument is read straight from the column's buffer.

The engine calls a node's function at most once at a time, from whichever
thread evaluates the node: windows that call functions evaluate their
partitions one after another rather than in parallel.
"""
from std.memory import Pointer
from std.reflection import reflect
from std.builtin.rebind import rebind, rebind_var
from dataframe.dtype import DataType, NUMERIC_DTYPES
from dataframe.series import Series
from dataframe.storage.boolean import BoolColumn
from dataframe.storage.column import Column
from dataframe.storage.string import StringColumn
from dataframe.value import AnyValue

comptime BatchFunction = def(Series) raises thin -> Series
"""The function `Expr.map_batches` calls: values in, values out."""

comptime RollingFunction = def(Series) raises thin -> AnyValue
"""The function `Expr.rolling_map` calls on each window: values in, one
value out."""

comptime _ElementLoop = def(Int, Series, Bool) raises thin -> Series

# MAP_BATCHES flags (Node.min_count).
comptime BATCH_ELEMENTWISE = 1
comptime BATCH_SCALAR = 2
# The function is a RollingFunction called on each row's window (text2
# holds the window); with weights, the window's values are weighted
# Float64.
comptime BATCH_ROLLING = 8
comptime BATCH_ROLLING_WEIGHTED = 16
# MAP_ELEMENTS flags (Node.min_count).
comptime ELEMENTS_SKIP_NULLS = 1
comptime ELEMENTS_SEES_NULLS = 2
# Either: return empty values of the result type without calling the
# function (`LazyFrame.collect_schema`).
comptime UDF_SCHEMA_ONLY = 4


def _same[A: AnyType, B: AnyType]() -> Bool:
    return reflect[A].name() == reflect[B].name()


def _numeric_kind[T: AnyType]() -> Int:
    """The position of T in NUMERIC_DTYPES when T is that Scalar, else -1."""
    comptime for k in range(len(NUMERIC_DTYPES)):
        comptime if _same[T, Scalar[NUMERIC_DTYPES[k]]]():
            return k
    return -1


def _optional_numeric_kind[T: AnyType]() -> Int:
    """The position in NUMERIC_DTYPES of the Scalar T is an Optional of,
    else -1."""
    comptime for k in range(len(NUMERIC_DTYPES)):
        comptime if _same[T, Optional[Scalar[NUMERIC_DTYPES[k]]]]():
            return k
    return -1


def _any_numeric_kind[T: AnyType]() -> Int:
    """The position in NUMERIC_DTYPES of T or of the Scalar T is an
    Optional of, else -1."""
    comptime if _numeric_kind[T]() >= 0:
        return _numeric_kind[T]()
    return _optional_numeric_kind[T]()


def element_optional[T: AnyType]() -> Bool:
    """Whether a per-value function's argument or result type T is an
    Optional, which carries nulls."""
    return (
        _optional_numeric_kind[T]() >= 0
        or _same[T, Optional[Bool]]()
        or _same[T, Optional[String]]()
    )


def element_supported[T: AnyType]() -> Bool:
    """Whether T can be a per-value function's argument or result: a
    numeric Scalar (Int64, Float64, UInt8, ...), Bool or String, or an
    Optional of one."""
    return (
        _numeric_kind[T]() >= 0
        or _same[T, Bool]()
        or _same[T, String]()
        or element_optional[T]()
    )


def element_dtype[T: AnyType]() -> DataType:
    """The column type holding values of T (Optional or not); Null for an
    unsupported T."""
    comptime k = _any_numeric_kind[T]()
    comptime if k >= 0:
        comptime D = NUMERIC_DTYPES[k]
        return DataType.of(D)
    comptime if _same[T, Bool]() or _same[T, Optional[Bool]]():
        return DataType.BOOL
    comptime if _same[T, String]() or _same[T, Optional[String]]():
        return DataType.STRING
    return DataType.NULL


def batch_address(function: BatchFunction) -> Int64:
    """`function` as the integer a node stores."""
    var held = function
    return Pointer(to=held).unsafe_bitcast[Int64]()[]


def rolling_address(function: RollingFunction) -> Int64:
    """A rolling_map `function` as the integer a node stores."""
    var held = function
    return Pointer(to=held).unsafe_bitcast[Int64]()[]


def rolling_window_text(
    window_size: Int, min_samples: Int, center: Bool, weights: List[Float64]
) -> String:
    """A rolling_map window as node text: size, minimum valid values,
    centering, then the weights, comma-separated."""
    var text = (
        String(window_size)
        + ","
        + String(min_samples)
        + ","
        + String(Int(center))
    )
    for weight in weights:
        text += "," + String(weight)
    return text^


def element_address[
    In: Copyable & Deinitable, Out: Copyable & Deinitable
](function: def(In) raises thin -> Out) -> Int64:
    """A per-value `function` as the integer a node stores."""
    var held = function
    return Pointer(to=held).unsafe_bitcast[Int64]()[]


def element_loop_address[
    In: Copyable & Deinitable, Out: Copyable & Deinitable
]() -> Int64:
    """The address of the loop that calls a `def(In) -> Out` per value."""
    var loop: _ElementLoop = map_values[In, Out]
    return Pointer(to=loop).unsafe_bitcast[Int64]()[]


def batch_result_dtype(
    function: Int64, name: String, input: DataType, flags: Int = 0
) raises -> DataType:
    """The type a map_batches function returns for input of type `input`,
    when the call gave no `return_dtype`: the type of its result on two
    sample values of the input type (1 for numbers, so a function that
    divides by its input still runs; empty text; false; null for other
    types). Plans need the type before any data flows, and a function is
    never called on zero rows, so a small sample stands in for the data."""
    if (flags & BATCH_ROLLING_WEIGHTED) != 0:
        return DataType.FLOAT64
    if (flags & BATCH_ROLLING) != 0:
        return input
    var sample: Series
    if input.is_numeric() or input.is_decimal() or input.is_temporal():
        sample = Series.from_iterable(name, [Int64(1), Int64(1)]).cast(input)
    elif input == DataType.STRING:
        sample = Series.from_iterable(name, [String(""), String("")])
    elif input == DataType.BOOL:
        sample = Series.from_iterable(name, [False, False])
    else:
        sample = Series.full_null(name, input, 2)
    var held = function
    var call = Pointer(to=held).unsafe_bitcast[BatchFunction]()[]
    try:
        return call(sample).dtype()
    except e:
        raise Error(
            "map_batches without return_dtype could not find its result"
            " type: calling the function on sample "
            + input.name()
            + " values raised: "
            + String(e)
            + ". Pass return_dtype."
        )


def call_rolling(
    function: Int64, flags: Int, window: String, input: Series
) raises -> Series:
    """The rolling_map function at address `function` on each row's
    window of `input`: the window_size rows ending at the row, or centered
    on it (the extra row of an even window before it), cut short at the
    ends. A window with fewer valid values than the minimum is null without
    a call. Results take the input's type (Float64 with weights)."""
    from dataframe.constructors import new_series
    from dataframe.kernels.binary import validity

    var parts = window.split(",")
    var size = Int(String(parts[0]))
    var needed = Int(String(parts[1]))
    if needed < 0:
        needed = size
    var center = Int(String(parts[2])) != 0
    var weights = List[Float64]()
    for k in range(3, len(parts)):
        weights.append(Float64(String(parts[k])))
    var weighted = (flags & BATCH_ROLLING_WEIGHTED) != 0
    var target = DataType.FLOAT64 if weighted else input.dtype()
    var n = len(input)
    var valid = validity(input)
    # counts[i]: valid values before row i.
    var counts = List[Int](capacity=n + 1)
    counts.append(0)
    for i in range(n):
        counts.append(counts[i] + Int(valid[i]))
    var base = input.rechunk() if input.is_chunked() else input.copy()
    if weighted:
        base = base.cast(DataType.FLOAT64)
    var held = function
    var call = Pointer(to=held).unsafe_bitcast[RollingFunction]()[]
    var after = (size + 1) // 2 if center else 1
    var before = size - after
    var results = List[AnyValue](capacity=n)
    for j in range(n):
        var lo = max(0, j - before)
        var hi = min(n, j + after)
        if counts[hi] - counts[lo] < needed or hi <= lo:
            results.append(AnyValue.null(target))
            continue
        var frame = base.slice(lo, hi - lo)
        if weighted:
            # The weights line up with a full window; one cut short at the
            # start drops its first weights.
            ref floats = frame._data[Column[Float64]]
            var first = lo - (j - before)
            var scaled = List[Float64](capacity=hi - lo)
            var kept = List[Bool](capacity=hi - lo)
            for k in range(hi - lo):
                scaled.append(floats._get(k) * weights[first + k])
                kept.append(floats._valid(k))
            frame = Series(input.name(), Column[Float64](scaled^, kept^))
        results.append(call(frame))
    return new_series(input.name(), results, target)


def call_batches(
    function: Int64, flags: Int, input: Series, dtype: Optional[DataType]
) raises -> Series:
    """Call the function at address `function` on `input` and check that
    it kept its promises: values of `dtype` (when the call named one), one
    value with BATCH_SCALAR, and one value per input value with
    BATCH_ELEMENTWISE."""
    var held = function
    var call = Pointer(to=held).unsafe_bitcast[BatchFunction]()[]
    var output = call(input)
    if dtype and output.dtype() != dtype.value():
        raise Error(
            "map_batches: the function returned "
            + output.dtype().name()
            + " values, but return_dtype is "
            + dtype.value().name()
        )
    if (flags & BATCH_SCALAR) != 0 and len(output) != 1:
        raise Error(
            "map_batches with returns_scalar=True must return one value, got "
            + String(len(output))
        )
    if (flags & BATCH_ELEMENTWISE) != 0 and len(output) != len(input):
        raise Error(
            "map_batches with is_elementwise=True must return one value per"
            " input value: got "
            + String(len(output))
            + " for "
            + String(len(input))
        )
    return output^


def call_elements(
    function: Int64, loop: Int64, flags: Int, input: Series
) raises -> Series:
    """Run the per-value loop at address `loop` with the function at
    `function` over `input` (already of the function's argument type)."""
    var held = loop
    var run = Pointer(to=held).unsafe_bitcast[_ElementLoop]()[]
    return run(Int(function), input, (flags & ELEMENTS_SKIP_NULLS) != 0)


struct _Arguments[In: Copyable & Deinitable](Movable):
    """Reads row i of a contiguous column of the argument's type as an
    `In`: the value itself, or for an Optional argument, the value or None
    for a null."""

    var column: Series
    var values: Int

    def __init__(out self, var column: Series):
        self.values = 0
        comptime k = _any_numeric_kind[Self.In]()
        comptime if k >= 0:
            comptime D = NUMERIC_DTYPES[k]
            self.values = Int(column._data[Column[Scalar[D]]].unsafe_values())
        self.column = column^

    def valid(self, i: Int) -> Bool:
        comptime k = _any_numeric_kind[Self.In]()
        comptime if k >= 0:
            return self.column._data[Column[Scalar[NUMERIC_DTYPES[k]]]]._valid(
                i
            )
        elif _same[Self.In, Bool]() or _same[Self.In, Optional[Bool]]():
            return self.column._data[BoolColumn]._valid(i)
        else:
            return self.column._data[StringColumn]._valid(i)

    def get(self, i: Int) -> Self.In:
        """Row i, which is valid."""
        comptime k = _numeric_kind[Self.In]()
        comptime if k >= 0:
            comptime D = NUMERIC_DTYPES[k]
            return rebind_var[Self.In](
                Pointer[Scalar[D], MutAnyOrigin](
                    unsafe_from_address=self.values
                )[unsafe_offset=i]
            )
        comptime o = _optional_numeric_kind[Self.In]()
        comptime if o >= 0:
            comptime D = NUMERIC_DTYPES[o]
            return rebind_var[Self.In](
                Optional(
                    Pointer[Scalar[D], MutAnyOrigin](
                        unsafe_from_address=self.values
                    )[unsafe_offset=i]
                )
            )
        comptime if _same[Self.In, Bool]():
            return rebind_var[Self.In](self.column._data[BoolColumn]._get(i))
        comptime if _same[Self.In, Optional[Bool]]():
            return rebind_var[Self.In](
                Optional(self.column._data[BoolColumn]._get(i))
            )
        comptime if _same[Self.In, String]():
            return rebind_var[Self.In](
                String(self.column._data[StringColumn]._get(i))
            )
        return rebind_var[Self.In](
            Optional(String(self.column._data[StringColumn]._get(i)))
        )

    def null(self) -> Self.In:
        """None, for a null row; only for an Optional argument."""
        comptime o = _optional_numeric_kind[Self.In]()
        comptime if o >= 0:
            return rebind_var[Self.In](
                Optional[Scalar[NUMERIC_DTYPES[o]]](None)
            )
        comptime if _same[Self.In, Optional[Bool]]():
            return rebind_var[Self.In](Optional[Bool](None))
        return rebind_var[Self.In](Optional[String](None))


def _placeholder[Out: Copyable & Deinitable]() -> Out:
    """Any value of Out, held at a null row."""
    comptime k = _numeric_kind[Out]()
    comptime if k >= 0:
        return rebind_var[Out](Scalar[NUMERIC_DTYPES[k]](0))
    comptime if _same[Out, Bool]():
        return rebind_var[Out](False)
    comptime if _same[Out, String]():
        return rebind_var[Out](String())
    comptime o = _optional_numeric_kind[Out]()
    comptime if o >= 0:
        return rebind_var[Out](Optional[Scalar[NUMERIC_DTYPES[o]]](None))
    comptime if _same[Out, Optional[Bool]]():
        return rebind_var[Out](Optional[Bool](None))
    return rebind_var[Out](Optional[String](None))


def _finish[
    Out: Copyable & Deinitable
](var results: List[Out], var valid: List[Bool], nulls: Bool) raises -> Series:
    """The results as a column: plain values with `valid` marking the
    nulls (when `nulls`), or Optionals whose None rows are null."""
    comptime k = _numeric_kind[Out]()
    comptime if k >= 0:
        comptime D = NUMERIC_DTYPES[k]
        var values = rebind_var[List[Scalar[D]]](results^)
        if nulls:
            return Series("", Column[Scalar[D]](values^, valid))
        return Series("", Column[Scalar[D]](values^))
    comptime if _same[Out, Bool]():
        var values = rebind_var[List[Bool]](results^)
        if nulls:
            return Series("", BoolColumn(values, valid))
        return Series("", BoolColumn(values))
    comptime if _same[Out, String]():
        var values = rebind_var[List[String]](results^)
        if nulls:
            return Series("", StringColumn(values, valid))
        return Series("", StringColumn(values))
    var n = len(results)
    comptime o = _optional_numeric_kind[Out]()
    comptime if o >= 0:
        comptime D = NUMERIC_DTYPES[o]
        ref options = rebind[List[Optional[Scalar[D]]]](results)
        var values = List[Scalar[D]](capacity=n)
        for i in range(n):
            valid[i] = Bool(options[i])
            values.append(options[i].value() if valid[i] else Scalar[D](0))
        return Series("", Column[Scalar[D]](values^, valid))
    comptime if _same[Out, Optional[Bool]]():
        ref options = rebind[List[Optional[Bool]]](results)
        var values = List[Bool](capacity=n)
        for i in range(n):
            valid[i] = Bool(options[i])
            values.append(options[i].value() if valid[i] else False)
        return Series("", BoolColumn(values, valid))
    ref options = rebind[List[Optional[String]]](results)
    var values = List[String](capacity=n)
    for i in range(n):
        valid[i] = Bool(options[i])
        values.append(options[i].value() if valid[i] else String())
    return Series("", StringColumn(values, valid))


def map_values[
    In: Copyable & Deinitable, Out: Copyable & Deinitable
](address: Int, input: Series, skip_nulls: Bool) raises -> Series:
    """Call the `def(In) -> Out` at `address` on each value of `input`, a
    column of In's type. A null row stays null without a call when
    `skip_nulls`; otherwise the function sees None there (In is then an
    Optional). An Optional result's None is a null."""
    comptime assert element_supported[In](), (
        "map_elements functions take a numeric Scalar (Int64, Float64, ...),"
        " Bool or String, or an Optional of one"
    )
    comptime assert element_supported[Out](), (
        "map_elements functions return a numeric Scalar (Int64, Float64,"
        " ...), Bool or String, or an Optional of one"
    )
    var held = address
    var function = Pointer(to=held).unsafe_bitcast[
        def(In) raises thin -> Out
    ]()[]
    var n = len(input)
    var arguments = _Arguments[In](
        input.rechunk() if input.is_chunked() else input.copy()
    )
    var results = List[Out](capacity=n)
    var nulls = input.null_count() > 0
    var valid = List[Bool](
        length=n if nulls or element_optional[Out]() else 0, fill=True
    )
    if not nulls:
        for i in range(n):
            results.append(function(arguments.get(i)))
    else:
        for i in range(n):
            if arguments.valid(i):
                results.append(function(arguments.get(i)))
            elif skip_nulls:
                results.append(_placeholder[Out]())
                valid[i] = False
            else:
                comptime if element_optional[In]():
                    results.append(function(arguments.null()))
                else:
                    raise Error(
                        "map_elements with skip_nulls=False needs a function"
                        " that takes an Optional"
                    )
    return _finish[Out](results^, valid^, nulls)
