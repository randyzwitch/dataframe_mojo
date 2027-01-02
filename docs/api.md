# API reference

Generated from `mojo doc` by `scripts/api_docs.py`; covers every name
exported by `dataframe/__init__.mojo`. Contracts live in the guides:
[semantics](dev/semantics.md), [expressions](dev/expressions.md),
[csv](dev/csv.md).

## `all`

Every column, in schema order.

```mojo
def all() -> Expr
```

## `all_horizontal`

Kleene AND across the inputs in each row: false if any is false, else null if any is null, else true. Numeric inputs read nonzero as true. ignore_nulls=True reads nulls as true, so the result is never null. A selector matching no columns gives a literal true.

```mojo
def all_horizontal(*exprs: Expr, *, ignore_nulls: Bool = False) -> Expr
```

```mojo
def all_horizontal(*names: String, *, ignore_nulls: Bool = False) -> Expr
```

```mojo
def all_horizontal(exprs: List[Expr], *, ignore_nulls: Bool = False) -> Expr
```

## `any_horizontal`

Kleene OR across the inputs in each row: true if any is true, else null if any is null, else false. Numeric inputs read nonzero as true. ignore_nulls=True reads nulls as false, so the result is never null. A selector matching no columns gives a literal false.

```mojo
def any_horizontal(*exprs: Expr, *, ignore_nulls: Bool = False) -> Expr
```

```mojo
def any_horizontal(*names: String, *, ignore_nulls: Bool = False) -> Expr
```

```mojo
def any_horizontal(exprs: List[Expr], *, ignore_nulls: Bool = False) -> Expr
```

## `AnyValue`

One nullable cell of a supported dtype.

Only the payload field matching `dtype` is meaningful. Equality is
structural: nulls equal nulls of the same dtype and NaN equals NaN.

- `def __init__(out self, dtype: DataType, valid: Bool, integer: Int64, floating: Float64, boolean: Bool, var string: String)`
- `def __init__(out self, value: Bool)`
- `def __init__(out self, value: String)`
- `def __init__[D: DType](out self, value: Scalar[D])`
  A numeric value, preserving integer precision including UInt64, Int128 and UInt128, and floating-point precision.
- `def __eq__(self, other: Self) -> Bool`
- `def nested(dtype: DataType, var series: Series) -> Self`
  A list value (its elements as a series) or a struct value (a one-row series of the struct column).
- `def binary(var row: Series) -> Self`
  A binary value, held as a one-row binary series so its bytes never pass through a String.
- `def bytes(self) -> List[UInt8]`
  A binary value's bytes.
- `def list(self) -> Series`
  A list value's elements.
- `def struct_field(self, name: String) -> Self`
  One field of a struct value.
- `def null(dtype: DataType) -> Self`
- `def null(dtype: String) -> Self`
- `def decimal(dtype: DataType, value: Int128) -> Self`
- `def temporal(dtype: DataType, value: Int64) -> Self`
  A date, datetime, duration, or time from its stored Int64.
- `def to_physical(self) -> Int64`
  The stored Int64 of an Int64 or temporal value.
- `def dtype(self) -> DataType`
- `def is_null(self) -> Bool`
- `def numeric[D: DType](self) -> Scalar[D]`
  The value as Scalar[D]; the dtype must match exactly.
- `def int64(self) -> Int64`
- `def float64(self) -> Float64`
- `def int8(self) -> Int8`
- `def int16(self) -> Int16`
- `def int32(self) -> Int32`
- `def uint8(self) -> UInt8`
- `def uint16(self) -> UInt16`
- `def uint32(self) -> UInt32`
- `def uint64(self) -> UInt64`
- `def float32(self) -> Float32`
- `def float16(self) -> Float16`
- `def int128(self) -> Int128`
- `def uint128(self) -> UInt128`
- `def bool(self) -> Bool`
- `def string(self) -> String`
- `def write_to(self, mut writer: T)`

## `arctan2`

The angle of the point (x, y) in radians, in [-pi, pi], as Float64, or Float32 when y is Float32 (x is cast to y's float type).

```mojo
def arctan2(y: Expr, x: Expr) -> Expr
```

## `array_cosine_similarity`

The cosine of the angle between two arrays of the same width, per row: their inner product over the product of their lengths, clamped to [-1, 1]. A zero, infinite or NaN vector has no direction and gives NaN. Types, nulls and errors as array_inner_product.

```mojo
def array_cosine_similarity(left: Expr, right: Expr) -> Expr
```

## `array_distance`

The Euclidean distance between two arrays of the same width, per row. Types, nulls and errors as array_inner_product.

```mojo
def array_distance(left: Expr, right: Expr) -> Expr
```

## `array_inner_product`

The sum of the pairwise products of two arrays of the same width, per row. The elements are computed as Float64 when either side holds Float64, else as Float32 (one side must hold floats; cast integer arrays first). Different widths raise when the expression is bound, and a null element in a row raises; a null array gives null.

```mojo
def array_inner_product(left: Expr, right: Expr) -> Expr
```

## `ArrNamespace`

Expressions on array (fixed-size list) columns: every valid row holds the same number of elements, the type's width. Each operation is the list operation of the same name over the array's rows, so results (types, null handling) match `.list()`. A null array gives a null result.

- `def to_list(self) -> Expr`
  Each array as a list of the same elements.
- `def len(self) -> Expr`
  Elements per array (the width) as Int64; null for a null array.
- `def get(self, index: Int, *, null_on_oob: Bool = False) -> Expr`
  Element at index (negative counts from the end). An index outside the width raises when the expression is bound, unless null_on_oob, which gives null instead.
- `def first(self) -> Expr`
  The first element; null for a zero-width array.
- `def last(self) -> Expr`
  The last element; null for a zero-width array.
- `def contains(self, item: Expr) -> Expr`
  Whether each array holds the row's value of item; a null item matches a null element.
- `def contains(self, value: Bool) -> Expr`
- `def contains(self, value: Float64) -> Expr`
- `def contains(self, value: Int) -> Expr`
- `def contains(self, value: Int64) -> Expr`
- `def contains(self, value: String) -> Expr`
- `def count_matches(self, item: Expr) -> Expr`
  How many elements equal the row's value of item, as UInt32.
- `def count_matches(self, value: String) -> Expr`
- `def join(self, separator: String, ignore_nulls: Bool = True) -> Expr`
  Join a string array's elements, skipping null elements; with ignore_nulls=False a null element makes the row null.
- `def dot(self, other: Expr) -> Expr`
  The dot product of each row's array with other's array of the same width: the sum of the pairwise products, computed in the arrays' common element type and summed as `sum` sums (Int64 for smaller integers). A pair with a null element adds nothing; a null array on either side gives null. Integer or float elements only. A one-row other is a query vector for every row.
- `def sort(self, descending: Bool = False, nulls_last: Bool = False) -> Expr`
  Sort each array's elements, keeping the array type. NaN is the largest value; nulls go first unless nulls_last.
- `def reverse(self) -> Expr`
  Each array's elements in reverse order, keeping the array type.
- `def shift(self, n: Int = Int(1)) -> Expr`
  Move each array's elements n positions later (earlier when n is negative), keeping the array type; vacated positions are null.
- `def sum(self) -> Expr`
  The sum of each array's valid elements (0 when none is valid), widened as Expr.sum widens.
- `def min(self) -> Expr`
- `def max(self) -> Expr`
- `def mean(self) -> Expr`
- `def median(self) -> Expr`
- `def std(self, ddof: Int = Int(1)) -> Expr`
- `def var(self, ddof: Int = Int(1)) -> Expr`
- `def any(self) -> Expr`
- `def all(self) -> Expr`
- `def arg_min(self) -> Expr`
- `def arg_max(self) -> Expr`
- `def unique(self, maintain_order: Bool = False) -> Expr`
  The distinct elements of each array, as a list (the count varies by row).
- `def n_unique(self) -> Expr`
  Distinct elements per array as Int64, a null element counting as one value.
- `def to_struct(self, fields: List[String]) -> Expr`
  A struct with one field per name holding the element at that position.
- `def explode(self, *, empty_as_null: Bool = False, keep_nulls: Bool = True) -> Expr`
  One row per element; see Expr.explode.

## `ArrowArray`

`struct ArrowArray` from the C Data Interface (80 bytes).

- `def __init__(out self)`
  A released (empty) struct, ready to be filled by a producer.

## `ArrowSchema`

`struct ArrowSchema` from the C Data Interface (72 bytes).

- `def __init__(out self)`
  A released (empty) struct, ready to be filled by a producer.

## `as_struct`

Pack expressions into one struct column; each field takes its expression's output name. The result is named after the first field unless `name` is given. Scalars broadcast to the row count.

```mojo
def as_struct(fields: List[Expr], name: String = "") -> Expr
```

## `BinNamespace`

Binary expressions over raw bytes. Patterns are bytes, or a String standing for its UTF-8 bytes. Nulls propagate.

- `def contains(self, literal: List[UInt8]) -> Expr`
  Whether the bytes contain `literal`.
- `def contains(self, literal: String) -> Expr`
- `def starts_with(self, prefix: List[UInt8]) -> Expr`
- `def starts_with(self, prefix: String) -> Expr`
- `def ends_with(self, suffix: List[UInt8]) -> Expr`
- `def ends_with(self, suffix: String) -> Expr`
- `def size(self, unit: String = "b") -> Expr`
  Bytes per value as UInt32; with unit "kb", "mb", "gb" or "tb" (powers of 1024) as Float64.
- `def slice(self, offset: Int, length: Int = Int(-1)) -> Expr`
  Bytes [offset, offset + length); a negative offset counts from the end, length=-1 takes the rest, and parts out of range clip.
- `def head(self, n: Int = Int(5)) -> Expr`
- `def tail(self, n: Int = Int(5)) -> Expr`
- `def get(self, index: Int, *, null_on_oob: Bool = False) -> Expr`
  Byte `index` as UInt8 (negative counts from the end). An index outside a value raises, or is null with `null_on_oob`.
- `def encode(self, encoding: String) -> Expr`
  The bytes as "hex" (lowercase) or "base64" text.
- `def decode(self, encoding: String, strict: Bool = True) -> Expr`
  Bytes holding "hex" or "base64" text, decoded. Invalid text raises when strict, or is null otherwise.

## `BoolColumn`

A window onto shared, bit-packed values and validity.

- `def __init__(out self, *, var values: List[UInt8], var bits: List[UInt8], length: Int)`
  Adopt finished value and validity bitmaps.
- `def __init__(out self, column: Column[Bool])`
  Pack a byte-per-value Boolean column.
- `def __init__(out self, values: List[Bool])`
- `def __init__(out self, values: List[Bool], valid: List[Bool])`
- `def is_constant(self) -> Bool`
  Whether every row holds one value, or every row is null, kept as that value (`_repeated`).
- `def constant_valid(self) -> Bool`
  Whether a constant column's rows are valid; only when `is_constant()`.
- `def constant_value(self) -> Bool`
  A constant column's value; only when `is_constant()`.
- `def __len__(self) -> Int`
- `def to_list(self) -> List[Bool]`
- `def is_null(self, index: Int) -> Bool`
- `def unsafe_values(self) -> Pointer[UInt8, MutAnyOrigin]`
  Arrow's values buffer: a bitmap, LSB-first, one bit per row.
- `def is_valid(self, index: Int) -> Bool`
  Whether row index holds a value: one validity bit, no bounds check, for reading a window in bulk. Skip it when `null_count()` is 0.
- `def unsafe_validity(self) -> Pointer[UInt8, MutAnyOrigin]`
  Arrow's validity bitmap, LSB-first, 1 = present.
- `def validity_offset(self) -> Int`
  Row 0's bit index within `unsafe_validity`.
- `def value(self, index: Int) -> Bool`
- `def null_count(self) -> Int`
- `def true_count(self) -> Int`
  Rows whose value bit is set (including null rows).
- `def take(self, indices: List[Int]) -> Self`
- `def take_or_null(self, indices: List[Int], fill: Bool) -> Self`
  Gather rows, treating only -1 as a missing row (for outer joins).
- `def slice(self, offset: Int, length: Int) -> Self`
  A zero-copy window sharing this column's buffers.

## `bounding_box`

Per-row XY bounds as nullable xmin, ymin, xmax, ymax Float64 columns.

```mojo
def bounding_box(series: Series) -> DataFrame
```

## `business_day_count`

Count business dates, excluding end in either direction.

```mojo
def business_day_count(start: Expr, end: Expr, week_mask: List[Bool] = List(True, True, True, True, True, False, False, __list_literal__=NoneType(None)), holidays: List[String] = List()) -> Expr
```

## `by_dtype`

Columns whose dtype is listed, in schema order.

```mojo
def by_dtype(dtypes: List[DataType]) -> Expr
```

```mojo
def by_dtype(dtypes: List[String]) -> Expr
```

## `CatNamespace`

Categorical and enum expressions. The text operations read each row's label (computed once per distinct label) and give what the same `str()` operation gives on the labels.

- `def physical(self) -> Expr`
  The codes that index the categories. An enum's codes are the positions of its categories as declared, as UInt8 for fewer than 256 categories, UInt16 for fewer than 65,536, else UInt32. A categorical's codes are UInt32.
- `def get_categories(self) -> Expr`
  The distinct non-null labels present, as String, in order of first appearance (not every declared enum category).
- `def len_bytes(self) -> Expr`
  UTF-8 bytes of each label, as Int64.
- `def len_chars(self) -> Expr`
  Unicode code points of each label, as Int64.
- `def starts_with(self, prefix: String) -> Expr`
- `def ends_with(self, suffix: String) -> Expr`
- `def slice(self, offset: Int, length: Int = Int(-1)) -> Expr`
  Code points [offset, offset + length) of each label, as String; a negative offset counts from the end.

## `coalesce`

First non-null value per row, left to right. Numeric inputs of different types promote to the type that holds all of them; other types must match.

```mojo
def coalesce(*exprs: Expr) -> Expr
```

```mojo
def coalesce(*names: String) -> Expr
```

```mojo
def coalesce(exprs: List[Expr]) -> Expr
```

## `col`

One column, or a regex selector when name starts with ^ and ends with $.

```mojo
def col(*names: String) -> Expr
```

```mojo
def col(name: String) -> Expr
```

```mojo
def col(names: List[String]) -> Expr
```

## `Column`

A window onto a shared payload buffer and validity bitmap.

Underscored storage is internal. Public operations return new columns;
no mutable buffers or implicit negative indexing are exposed.

- `def __init__(out self, *, var values: List[T], var bits: List[UInt8])`
  Adopt typed values and a prepacked validity bitmap without copying.
- `def __init__(out self, var values: List[T])`
- `def __init__(out self, var values: List[T], valid: List[Bool])`
- `def is_constant(self) -> Bool`
  Whether every row holds one value, or every row is null, kept as that value (`_repeated`).
- `def constant_valid(self) -> Bool`
  Whether a constant column's rows are valid; only when `is_constant()`.
- `def constant_value(self) -> ref[ImmUnsafeAnyOrigin] T`
  A constant column's value (undefined when its rows are null); only when `is_constant()`.
- `def __len__(self) -> Int`
- `def to_list(self) -> List[T]`
  An owned copy of this window's payloads, null slots included.
- `def unsafe_values(self) -> Pointer[T, MutAnyOrigin]`
  Row 0 of this window, for reading the payload in bulk.
- `def unsafe_validity(self) -> Pointer[UInt8, MutAnyOrigin]`
  Arrow's validity bitmap, LSB-first, 1 = present.
- `def validity_offset(self) -> Int`
  Row 0's bit index within `unsafe_validity`.
- `def is_null(self, index: Int) -> Bool`
- `def is_valid(self, index: Int) -> Bool`
  Whether row index holds a value: one validity bit, no bounds check, for reading a window in bulk. Skip it when `null_count()` is 0.
- `def value(self, index: Int) -> T`
- `def null_count(self) -> Int`
- `def take(self, indices: List[Int]) -> Self`
- `def take_or_null(self, indices: List[Int], fill: T) -> Self`
  Gather rows, treating only -1 as a missing row (for outer joins).
- `def slice(self, offset: Int, length: Int) -> Self`
  A zero-copy window sharing this column's buffers.

## `ColumnIterator`

Yield owned Series in schema order, with no value-buffer copies.

- `def __init__(out self, frame: DataFrame)`
- `def __iter__(var self) -> Self`
- `def __next__(mut self) -> Series`
- `def bounds(self) -> Tuple[Int, Optional[Int]]`

## `columns`

Columns matching a regular expression, in schema order.

```mojo
def columns(pattern: String) -> Expr
```

## `concat`

Combine frames: 'vertical', 'diagonal', or 'horizontal'.

```mojo
def concat(items: List[DataFrame], *, how: String = "vertical") -> DataFrame
```

```mojo
def concat(items: List[LazyFrame], *, how: String = "vertical") -> LazyFrame
```

## `concat_list`

One list per row: the elements of every expression's list, in order. A non-list expression adds its value as one element, and any null list makes the row null.

```mojo
def concat_list(exprs: List[Expr]) -> Expr
```

## `concat_str`

Join String expressions row-wise; any null input makes the row null. With ignore_nulls, null inputs are skipped along with their separator; a row whose inputs are all null is an empty string.

```mojo
def concat_str(*exprs: Expr, *, separator: String = "", ignore_nulls: Bool = False) -> Expr
```

```mojo
def concat_str(*names: String, *, separator: String = "", ignore_nulls: Bool = False) -> Expr
```

```mojo
def concat_str(exprs: List[Expr], separator: String = "", ignore_nulls: Bool = False) -> Expr
```

## `corr`

Correlation of the pairs (a, b), Float64, named after a. Rows where either side is null are dropped; method is "pearson" or "spearman" (Pearson on average ranks). NaN below two pairs.

```mojo
def corr(a: Expr, b: Expr, method: String = "pearson") -> Expr
```

## `cov`

Covariance of the pairs (a, b), Float64, named after a. Rows where either side is null are dropped; null with no pairs.

```mojo
def cov(a: Expr, b: Expr, ddof: Int = Int(1)) -> Expr
```

## `crs`

Return canonical CRS JSON (object or string), or `null` if unknown.

```mojo
def crs(series: Series) -> String
```

## `CsvBuffer`

Reusable CSV bytes. A String constructor treats its text as CSV data.

Byte lists convert implicitly; String paths remain unambiguous because
the String constructor requires an explicit CsvBuffer(...). Copies share
immutable bytes. Readers borrow them only while decoding; output columns
own their values independently.

- `def __init__(out self, bytes: List[UInt8])`
- `def __init__(out self, text: String)`
- `def __len__(self) -> Int`

## `CsvField`

One CSV output field. Names and dtypes are always explicit.

Temporal fields take an optional strftime-style format; an empty format
means ISO 8601 (see dataframe/time/temporal.mojo).

- `def __init__(out self, name: String, dtype: DataType, nullable: Bool = True, format: String = "")`
- `def int64(name: String, nullable: Bool = True) -> Self`
- `def float64(name: String, nullable: Bool = True) -> Self`
- `def bool(name: String, nullable: Bool = True) -> Self`
- `def string(name: String, nullable: Bool = True) -> Self`
- `def categorical(name: String, nullable: Bool = True) -> Self`
  Decode text directly into dictionary codes; never inferred.
- `def date(name: String, format: String = "", nullable: Bool = True) -> Self`
- `def datetime(name: String, unit: String = "us", format: String = "", nullable: Bool = True, time_zone: String = "") -> Self`
  A datetime field. With `time_zone`, text without a UTC offset is local time in that zone; text with one is converted.
- `def time(name: String, format: String = "", nullable: Bool = True) -> Self`

## `CsvOptions`

Validated reader options; see read_csv for their meaning.

- `def validate(self)`

## `CsvSchema`

An ordered, non-empty set of uniquely named CSV fields.

- `def __init__(out self, var fields: List[CsvField])`
- `def __len__(self) -> Int`
- `def of(frame: DataFrame) -> Self`
  A nullable schema matching a frame's names and dtypes.
- `def field(self, index: Int) -> CsvField`

## `DataFrame`

Own equal-length, uniquely named columns; transformations copy storage.

- `def __init__(out self, var columns: List[Series], *, height: Int = Int(-1))`
- `def __getitem__(self, name: String) -> Series`
- `def rechunk(self) -> Self`
  Return one contiguous array per column, copying only chunked data; chunked columns merge in parallel, one job each (a 159K-row join build with five string columns: 1 ms serial).
- `def height(self) -> Int`
- `def write_to(self, mut writer: T)`
- `def to_string(self, *, max_rows: Int = Int(10), max_columns: Int = Int(12), max_string_length: Int = Int(32)) -> String`
  Render a bounded table. Negative limits mean unlimited.
- `def glimpse(self, *, max_width: Int = Int(100), max_string_length: Int = Int(32)) -> String`
  Transposed summary: one line per column with leading values.
- `def width(self) -> Int`
- `def schema(self) -> Schema`
  Column names and dtypes, in order.
- `def shape(self) -> Tuple[Int, Int]`
- `def __len__(self) -> Int`
- `def is_empty(self) -> Bool`
- `def columns(self) -> List[String]`
- `def dtypes(self) -> List[DataType]`
- `def column(self, name: String) -> Series`
  Return an owned copy. Column lookup is linear in the schema width.
- `def lazy(self) -> LazyFrame`
  Start a lazy query over this frame; see LazyFrame.
- `def collect_schema(self) -> Schema`
  Column names and dtypes, in order (as `schema`).
- `def clone(self) -> Self`
  A copy of this frame; columns share their immutable buffers.
- `def pipe[R: Copyable & Deinitable](self, function: def(Self) raises thin -> R) -> R`
  Call `function` on this frame and return its result.
- `def write_csv(self, *, has_header: Bool = True, separator: String = ",", quote_style: String = "necessary", null_value: String = "", line_terminator: String = "\n") -> String`
  The frame as CSV text, as write_csv(file) would write it.
- `def write_csv(self, file: String, *, has_header: Bool = True, separator: String = ",", quote_style: String = "necessary", null_value: String = "", line_terminator: String = "\n", buffer_size: Int = Int(65536))`
  Write a UTF-8 CSV file; see the write_csv function.
- `def write_parquet(self, file: String, *, compression: String = "zstd", row_group_size: Int = Int(1000000), partition_by: List[String] = List())`
  Write a local Parquet file; see the write_parquet function.
- `def from_dict(data: Dict[String, Series], schema: Schema = Schema()) -> Self`
  See the from_dict function.
- `def from_dicts(data: List[Dict[String, AnyValue]], schema: Schema = Schema()) -> Self`
  See the from_dicts function.
- `def from_arrow(mut array: ArrowArray, mut schema: ArrowSchema, *, copy: Bool = True) -> Self`
  See the from_arrow function.
- `def to_arrow(self, mut array: ArrowArray, mut schema: ArrowSchema)`
  Export as an Arrow C Data Interface record batch; see `export_arrow`. The consumer owns both structs afterwards and must call each `release` once.
- `def get_column(self, name: String) -> Series`
- `def null_count(self) -> Self`
  One row holding each column's null count as Int64.
- `def row(self, index: Int) -> List[AnyValue]`
  Return one row as tagged values, in schema order.
- `def rows[named: Bool = False](self) -> List[List[AnyValue]] where not named`
  Materialize every row; intended for small frames and tests. `rows[named=True]()` gives each row as a name-to-value dictionary (a compile-time parameter, since it changes the result's type).
- `def rows[named: Bool](self) -> List[Dict[String, AnyValue]] where named`
  Every row as a name-to-value dictionary, as `to_dicts`.
- `def to_dict[as_series: Bool = True](self) -> Dict[String, Series] where as_series`
  Map column names to owned Series sharing their immutable buffers. `to_dict[as_series=False]()` maps them to lists of values instead (a compile-time parameter, since it changes the result's type).
- `def to_dict[as_series: Bool](self) -> Dict[String, List[AnyValue]] where not as_series`
  Map column names to their values as lists of tagged values.
- `def to_dicts(self) -> List[Dict[String, AnyValue]]`
  Materialize every row as a name-to-value dictionary.
- `def iter_rows[named: Bool = False](self, *, buffer_size: Int = Int(512)) -> RowIterator where not named`
  Iterate owned row views, converting cells only when accessed.
- `def iter_rows[named: Bool](self, *, buffer_size: Int = Int(512)) -> NamedRowIterator where named`
  Iterate rows as name-to-value dictionaries, converted up front (so a cell that cannot convert raises here). `buffer_size` changes nothing: every row is converted before the first is returned, so a conversion error cannot surface midway through the iteration.
- `def iter_columns(self) -> ColumnIterator`
  Yield one owned Series at a time, sharing immutable buffers.
- `def iter_slices(self, n: Int = Int(10000)) -> SliceIterator`
  Yield frames of at most n rows without materializing all slices.
- `def estimated_size(self, unit: String = "b") -> Float64`
  Estimate visible data-buffer bytes in b/kb/mb/gb/tb (powers of 1024).
- `def item(self) -> AnyValue`
  Return the only cell of a 1x1 dataframe.
- `def item(self, row: Int, column: String) -> AnyValue`
- `def equals(self, other: Self, *, null_equal: Bool = True) -> Bool`
  Same names, dtypes, order, height, and cells (NaN equals NaN).
- `def slice(self, offset: Int, length: Int = Int(-1)) -> Self`
  Rows [offset, offset + length), clipped to the frame.
- `def head(self, n: Int = Int(5)) -> Self`
  First n rows; a negative n drops the last -n rows.
- `def tail(self, n: Int = Int(5)) -> Self`
  Last n rows; a negative n drops the first -n rows.
- `def limit(self, n: Int = Int(5)) -> Self`
- `def reverse(self) -> Self`
  The rows in reverse order.
- `def shift(self, n: Int = Int(1), *, fill_value: Optional[Expr] = None) -> Self`
  Every column's values moved n rows later (earlier when n is negative). Height and schema stay the same. The min(|n|, height) rows left empty at the start (or, for a negative n, the end) are null, or `fill_value` cast to each column's type. `fill_value` is a scalar expression evaluated against this frame: a literal, or a reduction such as `col("a").max()`.
- `def vstack(self, other: Self) -> Self`
  Append other's rows; schemas must match exactly.
- `def extend(mut self, other: Self)`
  Append `other`'s rows to this frame in place.
- `def hash_rows(self, seed: Int = Int(0)) -> Series`
  One UInt64 hash per row over every column, never null, in a series named "".
- `def corr(self, *, label: Optional[String] = None, method: String = "pearson") -> Self`
  The correlation matrix of the columns, which must all be numeric (select them first, for example with `cs.numeric()`): one Float64 column per input column, and one row per input column in the same order. `label` names an added first column holding the input names; without it the rows are unnamed.
- `def merge_sorted(self, other: Self, key: List[String], *, maintain_order: Bool = False) -> Self`
  Interleave two frames that are each sorted by `key` (ascending, nulls first) into one frame sorted by `key`, such as a new day of rows into a sorted history. The schemas must match exactly. Rows with equal keys keep this frame's rows first, each side in its own order. Input that is not sorted comes out sorted by `key`; see LazyFrame.merge_sorted for how it runs.
- `def merge_sorted(self, other: Self, key: String, *, maintain_order: Bool = False) -> Self`
  `merge_sorted` on one key column.
- `def update(self, other: Self, *, left_on: List[String], right_on: List[String], how: String = "left", include_nulls: Bool = False, maintain_order: String = "left") -> Self`
  `update` matching left_on[i] here to right_on[i] in `other`.
- `def update(self, other: Self, on: List[String] = List(), how: String = "left", *, include_nulls: Bool = False, maintain_order: String = "left") -> Self`
  Overwrite values with `other`'s non-null values (pandas' `DataFrame.update`, SQL `UPDATE ... FROM`).
- `def update(self, other: Self, on: String, how: String = "left", *, include_nulls: Bool = False, maintain_order: String = "left") -> Self`
  `update` on one key column.
- `def hstack(self, columns: List[Series]) -> Self`
- `def hstack(self, other: Self) -> Self`
  Append other's columns; heights must match, names stay unique.
- `def clear(self, n: Int = Int(0)) -> Self`
  The same schema with n rows of nulls (zero rows by default).
- `def drop(self, *names: String, *, strict: Bool = True) -> Self`
  `drop` with the names as separate arguments.
- `def drop(self, columns: Expr) -> Self`
  Remove the columns a selector (or `col`) names.
- `def drop(self, name: String, *, strict: Bool = True) -> Self`
- `def drop(self, names: List[String], *, strict: Bool = True) -> Self`
  Remove columns; every name must appear once, and exist unless strict=False, which ignores names this frame lacks.
- `def rename(self, function: def(String) raises thin -> String) -> Self`
  Rename every column using a Mojo function; reject duplicate outputs.
- `def rename(self, function: def(String) thin -> String) -> Self`
  Rename every column using a Mojo function; reject duplicate outputs.
- `def rename(self, mapping: Dict[String, String], *, strict: Bool = True) -> Self`
  Rename columns by old name; all names are validated first. With strict=False, names this frame lacks are ignored.
- `def map_rows(self, function: def(RowView) raises thin -> AnyValue, return_dtype: DataType) -> Self`
  Call a Mojo function on each row: `def(RowView) raises -> AnyValue`, giving one column named "map" of `return_dtype`.
- `def map_rows(self, function: def(RowView) raises thin -> List[AnyValue], return_dtypes: List[DataType]) -> Self`
  Call a Mojo function on each row: `def(RowView) raises -> List[AnyValue]`, giving one column per value, named "column_0", "column_1", ..., of `return_dtypes`.
- `def insert_column(self, index: Int, column: Series) -> Self`
  Insert a column by position, returning a frame with shared buffers.
- `def gather_every(self, n: Int, offset: Int = Int(0)) -> Self`
  Take every nth row from a nonnegative offset; n must be positive.
- `def upsample(self, time_column: String, *, every: String, group_by: List[String] = List(), maintain_order: Bool = False) -> Self`
  Insert rows for missing time steps: one row per step of a regular grid from the first time through the last, every `every` ("1d", "6h", "1mo"; "2i" for an integer time column). With `group_by`, each group gets its own grid from its own first and last time.
- `def upsample(self, time_column: String, *, every: String, group_by: String, maintain_order: Bool = False) -> Self`
- `def with_row_index(self, name: String = "index", offset: Int64 = Int64(0)) -> Self`
  Prepend an Int64 row index starting at offset.
- `def with_row_index(self, name: String = "index", offset: Int64 = Int64(0), *, order_by: List[String]) -> Self`
  Prepend each row's Int64 position in `order_by` order (ascending, nulls first, ties in input order), plus offset; rows stay where they are.
- `def with_row_index(self, name: String = "index", offset: Int64 = Int64(0), *, order_by: String) -> Self`
- `def select(self, *exprs: Expr, *, batch_size: Int = Int(8192)) -> Self`
  `select_exprs` with the expressions as separate arguments.
- `def select(self, *names: String) -> Self`
  `select` with the column names as separate arguments.
- `def select(self, expression: Expr, *, batch_size: Int = Int(8192)) -> Self`
- `def select(self, names: List[String]) -> Self`
- `def sample(self, n: Optional[Int] = None, *, fraction: Optional[Float64] = None, with_replacement: Bool = False, shuffle: Bool = False, seed: Optional[Int] = None) -> Self`
  A random sample of rows: n of them, or floor(fraction * height), or one row when neither is given.
- `def sum(self) -> Self`
  Sum each numeric column; unsupported columns are null.
- `def mean(self) -> Self`
  Mean each numeric column; unsupported columns are null.
- `def min(self) -> Self`
  Minimum of each ordered column; nested columns are null.
- `def max(self) -> Self`
  Maximum of each ordered column; nested columns are null.
- `def median(self) -> Self`
  Median of each numeric column; unsupported columns are null.
- `def count(self) -> Self`
  Count non-null values in every column, as UInt32.
- `def product(self) -> Self`
  Product of each numeric column; unsupported columns are null.
- `def std(self, ddof: Int = Int(1)) -> Self`
  Column-wise standard deviation, with nonnegative ddof.
- `def var(self, ddof: Int = Int(1)) -> Self`
  Column-wise variance, with nonnegative ddof.
- `def quantile(self, quantile: Float64, interpolation: String = "nearest") -> Self`
  Numeric column quantiles; interpolation defaults to nearest.
- `def describe(self, percentiles: List[Float64] = List(SIMD(0.25), SIMD(0.5), SIMD(0.75), __list_literal__=NoneType(None)), interpolation: String = "nearest") -> Self`
  Summary statistics per column.
- `def gather(self, indices: List[Int], *, null_on_oob: Bool = False) -> Self`
  The rows at `indices`, in that order: a negative index counts from the end. An index out of range raises, or with null_on_oob=True gives a row of nulls.
- `def take(self, indices: List[Int]) -> Self`
- `def filter(self, *predicates: Expr, *, batch_size: Int = Int(8192), keep: List[String] = List()) -> Self`
  The rows every predicate keeps (they are combined with `&`).
- `def filter(self, mask: BoolColumn) -> Self`
  Keep true rows, dropping false and null mask entries, in input order.
- `def filter(self, mask: Column[Bool]) -> Self`
  Filter with a byte-per-value Boolean column (packed first).
- `def filter(self, predicate: Expr, *, batch_size: Int = Int(8192), keep: List[String] = List()) -> Self`
  The rows `predicate` keeps. Given `keep`, only those columns are returned: the predicate still reads any column, but columns only it reads are never copied (a lazy filter whose later steps read fewer columns than it does).
- `def explode(self, *columns: String, *, empty_as_null: Bool = True, keep_nulls: Bool = True) -> Self`
  `explode` with the column names as separate arguments.
- `def explode(self, column: String, *, empty_as_null: Bool = True, keep_nulls: Bool = True) -> Self`
- `def explode(self, columns: List[String], *, empty_as_null: Bool = True, keep_nulls: Bool = True) -> Self`
  One output row per list element; other columns repeat. An empty list gives one row holding null, or no row with empty_as_null=False; a null list gives one null row, or no row with keep_nulls=False. Several columns explode together and must have the same element count in every row; the first column decides whether a row with an empty or null list is kept.
- `def unnest(self, column: String) -> Self`
  Replace a struct column with its fields as top-level columns, in its position. Field names must not clash with other columns.
- `def pack_struct(self, name: String, columns: List[String]) -> Self`
  Add a struct column built from existing columns (kept as they are); unnest(name) gives them back.
- `def with_column(self, var column: Series) -> Self`
  Replace by name or append; the input dataframe is unchanged.
- `def sort(self, by: Expr, *more_by: Expr, *, descending: Bool = False, nulls_last: Bool = False, maintain_order: Bool = False) -> Self`
  Sort by several keys given as separate arguments, one direction.
- `def sort(self, by: Expr, *more_by: Expr, *, descending: List[Bool], nulls_last: Bool = False, maintain_order: Bool = False) -> Self`
  Sort by several keys given as separate arguments, with a direction per key.
- `def sort(self, by: Expr, descending: Bool = False, nulls_last: Bool = False, *, maintain_order: Bool = False) -> Self`
  Sort by an expression, evaluated once before sorting.
- `def sort(self, by: List[Expr], *, descending: List[Bool], nulls_last: List[Bool], maintain_order: Bool = False) -> Self`
  Sort by expression keys with a direction and null placement each.
- `def sort(self, by: List[Expr], descending: Bool = False, nulls_last: Bool = False, *, maintain_order: Bool = False) -> Self`
  Sort by expression keys with common direction and null placement.
- `def sort(self, by: List[String], *, descending: List[Bool], nulls_last: List[Bool], maintain_order: Bool = False) -> Self`
  Per-column direction and null placement; list lengths match by. Equal keys in no particular order unless `maintain_order`.
- `def sort(self, by: List[String], descending: Bool = False, nulls_last: Bool = False, *, maintain_order: Bool = False) -> Self`
  Lexicographic sort by several columns, one direction; equal keys in no particular order unless `maintain_order`.
- `def sort(self, by: String, *more_by: String, *, descending: Bool = False, nulls_last: Bool = False, maintain_order: Bool = False) -> Self`
  Sort by several keys given as separate arguments, one direction.
- `def sort(self, by: String, *more_by: String, *, descending: List[Bool], nulls_last: Bool = False, maintain_order: Bool = False) -> Self`
  Sort by several keys given as separate arguments, with a direction per key.
- `def sort(self, by: String, descending: Bool = False, nulls_last: Bool = False, *, maintain_order: Bool = False) -> Self`
  Single-column sort. Nulls come first unless `nulls_last`; NaNs follow non-null numbers. Rows with equal keys come out in no particular order unless `maintain_order` keeps their input order.
- `def arg_sort(self, by: List[String], *, descending: List[Bool], nulls_last: List[Bool], maintain_order: Bool = False) -> List[Int]`
  Return row indices ordered by normalized sort keys. Equal keys come in no particular order unless `maintain_order` keeps their input order.
- `def arg_sort(self, by: List[String], descending: Bool = False, nulls_last: Bool = True, *, maintain_order: Bool = False) -> List[Int]`
- `def top_k(self, k: Int, by: List[String], *, reverse: Bool = False) -> Self`
  The k rows with greatest values by `by` (ascending when `reverse=True`).
- `def top_k(self, k: Int, by: String, *, reverse: Bool = False) -> Self`
- `def bottom_k(self, k: Int, by: List[String], *, reverse: Bool = False) -> Self`
  The k rows that sort(by) would put first (sort(by, descending=True) with reverse=True); nulls rank last, and equal keys keep input order.
- `def bottom_k(self, k: Int, by: String, *, reverse: Bool = False) -> Self`
- `def join_asof(self, other: Self, on: String = "", *, left_on: String = "", right_on: String = "", by: List[String] = List(), by_left: List[String] = List(), by_right: List[String] = List(), strategy: String = "backward", tolerance: Float64, suffix: String = "_right", allow_exact_matches: Bool = True) -> Self`
- `def join_asof(self, other: Self, on: String = "", *, left_on: String = "", right_on: String = "", by: List[String] = List(), by_left: List[String] = List(), by_right: List[String] = List(), strategy: String = "backward", tolerance: Int, suffix: String = "_right", allow_exact_matches: Bool = True) -> Self`
- `def join_asof(self, other: Self, on: String = "", *, left_on: String = "", right_on: String = "", by: List[String] = List(), by_left: List[String] = List(), by_right: List[String] = List(), strategy: String = "backward", tolerance: Optional[AnyValue] = None, suffix: String = "_right", allow_exact_matches: Bool = True) -> Self`
  Match each left row to an ordered right key, optionally within `by`.
- `def join_asof(self, other: Self, on: String = "", *, left_on: String = "", right_on: String = "", by: NoneType, by_left: List[String] = List(), by_right: List[String] = List(), strategy: String = "backward", tolerance: Float64, suffix: String = "_right", allow_exact_matches: Bool = True) -> Self`
- `def join_asof(self, other: Self, on: String = "", *, left_on: String = "", right_on: String = "", by: NoneType, by_left: List[String] = List(), by_right: List[String] = List(), strategy: String = "backward", tolerance: Int, suffix: String = "_right", allow_exact_matches: Bool = True) -> Self`
- `def join_asof(self, other: Self, on: String = "", *, left_on: String = "", right_on: String = "", by: NoneType, by_left: List[String] = List(), by_right: List[String] = List(), strategy: String = "backward", tolerance: Optional[AnyValue] = None, suffix: String = "_right", allow_exact_matches: Bool = True) -> Self`
- `def join_asof(self, other: Self, on: String = "", *, left_on: String = "", right_on: String = "", by: String, by_left: List[String] = List(), by_right: List[String] = List(), strategy: String = "backward", tolerance: Float64, suffix: String = "_right", allow_exact_matches: Bool = True) -> Self`
- `def join_asof(self, other: Self, on: String = "", *, left_on: String = "", right_on: String = "", by: String, by_left: List[String] = List(), by_right: List[String] = List(), strategy: String = "backward", tolerance: Int, suffix: String = "_right", allow_exact_matches: Bool = True) -> Self`
- `def join_asof(self, other: Self, on: String = "", *, left_on: String = "", right_on: String = "", by: String, by_left: List[String] = List(), by_right: List[String] = List(), strategy: String = "backward", tolerance: Optional[AnyValue] = None, suffix: String = "_right", allow_exact_matches: Bool = True) -> Self`
- `def join(self, other: Self, *, how: String, suffix: String = "_right") -> Self`
  Cross join: every left row paired with every right row, in an unspecified order.
- `def join(self, other: Self, *, left_on: List[Expr], right_on: List[Expr], how: String = "inner", suffix: String = "_right", coalesce: Bool = True, validate: String = "m:m") -> Self`
  Join on key expressions, as `left.join(other, left_on=[col("email").str().to_lowercase()], right_on=[col("email").str().to_lowercase()])`: left_on[i], computed over this frame's rows, matches right_on[i], computed over `other`'s. Each key is computed once per side and the output keeps the inputs' columns, not the computed keys. When any key is more than a plain column, both sides' columns are all kept (the keys do not coalesce, so `coalesce` applies only to keys that are all plain columns); see `join` on key names for the rest.
- `def join(self, other: Self, *, left_on: List[String], right_on: List[String], how: String = "inner", suffix: String = "_right", coalesce: Bool = True, validate: String = "m:m") -> Self`
  Hash join on key columns of any dtype; null keys never match.
- `def join(self, other: Self, on: List[String], how: String = "inner", suffix: String = "_right", coalesce: Bool = True, validate: String = "m:m") -> Self`
- `def join(self, other: Self, on: String, how: String = "inner", suffix: String = "_right", coalesce: Bool = True, validate: String = "m:m") -> Self`
- `def join_where(self, other: Self, predicates: List[Expr], suffix: String = "_right") -> Self`
  Inner join on arbitrary predicates over both frames' columns: every pair of a left and a right row for which all predicates hold; see `LazyFrame.join_where`. Right columns whose names the left side has are named with `suffix`, in the predicates as in the output.
- `def select_exprs(self, expressions: List[Expr], *, batch_size: Int = Int(8192)) -> Self`
  Evaluate against the original frame. Scalar-only output has one row.
- `def with_columns(self, *exprs: Expr, *, batch_size: Int = Int(8192)) -> Self`
  `with_columns` with the expressions as separate arguments.
- `def with_columns(self, expression: Expr, *, batch_size: Int = Int(8192)) -> Self`
- `def with_columns(self, expressions: List[Expr], *, batch_size: Int = Int(8192)) -> Self`
  All siblings see the original schema and data; aliases are outputs.
- `def unpivot(self, on: Expr, index: List[String] = List(), *, variable_name: String = "variable", value_name: String = "value") -> Self`
  Unpivot the columns a selector (or `col`) names; it must match at least one column.
- `def unpivot(self, on: List[String] = List(), index: List[String] = List(), *, variable_name: String = "variable", value_name: String = "value") -> Self`
  Wide to long: one row per (input row, `on` column).
- `def pivot(self, on: List[String], *, index: List[String], aggregate_function: String = "", maintain_order: Bool = True, sort_columns: Bool = False, separator: String = "_", margins: Bool = False, margins_name: String = "All") -> Self`
- `def pivot(self, on: List[String], *, index: List[String], values: List[String], aggregate_function: String = "", maintain_order: Bool = True, sort_columns: Bool = False, separator: String = "_", margins: Bool = False, margins_name: String = "All") -> Self`
  Long to wide: one row per distinct index key (first-appearance order), one column per distinct `on` value (first-appearance order unless sort_columns) and `values` column.
- `def pivot(self, on: List[String], *, index: List[String], values: String, aggregate_function: String = "", maintain_order: Bool = True, sort_columns: Bool = False, separator: String = "_", margins: Bool = False, margins_name: String = "All") -> Self`
- `def pivot(self, on: List[String], *, values: List[String], aggregate_function: String = "", maintain_order: Bool = True, sort_columns: Bool = False, separator: String = "_", margins: Bool = False, margins_name: String = "All") -> Self`
- `def pivot(self, on: List[String], *, values: String, aggregate_function: String = "", maintain_order: Bool = True, sort_columns: Bool = False, separator: String = "_", margins: Bool = False, margins_name: String = "All") -> Self`
- `def pivot(self, on: String, *, index: List[String], aggregate_function: String = "", maintain_order: Bool = True, sort_columns: Bool = False, separator: String = "_", margins: Bool = False, margins_name: String = "All") -> Self`
- `def pivot(self, on: String, *, index: List[String], values: List[String], aggregate_function: String = "", maintain_order: Bool = True, sort_columns: Bool = False, separator: String = "_", margins: Bool = False, margins_name: String = "All") -> Self`
- `def pivot(self, on: String, *, index: List[String], values: String, aggregate_function: String = "", maintain_order: Bool = True, sort_columns: Bool = False, separator: String = "_", margins: Bool = False, margins_name: String = "All") -> Self`
- `def pivot(self, on: String, *, values: List[String], aggregate_function: String = "", maintain_order: Bool = True, sort_columns: Bool = False, separator: String = "_", margins: Bool = False, margins_name: String = "All") -> Self`
- `def pivot(self, on: String, *, values: String, aggregate_function: String = "", maintain_order: Bool = True, sort_columns: Bool = False, separator: String = "_", margins: Bool = False, margins_name: String = "All") -> Self`
- `def crosstab(self, index: String, columns: String, *, values: String = "", aggfunc: String = "", margins: Bool = False, margins_name: String = "All", dropna: Bool = True, normalize: String = "") -> Self`
  A table of how often each pair of `index` and `columns` values occurs, as pandas `crosstab`: one row per `index` value and one column per `columns` value (named by its text), both sorted, nulls last. The first column is `index`; a pair no row has counts 0.
- `def unstack(self, *, step: Int, how: String = "vertical", columns: List[String] = List(), fill_values: Expr) -> Self`
  `unstack` filling every column with one value.
- `def unstack(self, *, step: Int, how: String = "vertical", columns: List[String] = List(), fill_values: List[Expr] = List()) -> Self`
  Long to wide by position, with no key lookup: each column is cut into pieces of `step` rows (`how="vertical"`: piece `k` is rows `k*step` on) or dealt into `step` columns (`"horizontal"`: column `k` is rows `k`, `k+step`, ...), named `{name}_{k}` with `k` zero-padded to the digits of the column count. `columns` limits it to those columns (all when empty). The last piece is filled to full length with nulls, or with `fill_values`, one per column, cast to the column's type. A frame with no rows gives no columns.
- `def to_dummies(self, *, separator: String = "_", drop_first: Bool = False, drop_nulls: Bool = False) -> Self`
  `to_dummies` of every column.
- `def to_dummies(self, column: String, *, separator: String = "_", drop_first: Bool = False, drop_nulls: Bool = False) -> Self`
- `def to_dummies(self, columns: List[String], *, separator: String = "_", drop_first: Bool = False, drop_nulls: Bool = False) -> Self`
  One-hot encode `columns`: each is replaced, in its position, by one UInt8 column per distinct value, holding 1 where the row has that value and 0 elsewhere. The new columns are named `{column}{separator}{value}` and come in byte order of those names (so 10 sorts before 2); a null value gets a `{column}{separator}null` column. Other columns are kept as they are; an empty `columns` list changes nothing.
- `def transpose(self, *, include_header: Bool = False, header_name: String = "column") -> Self`
  Rows become columns: input row r is output column `column_{r}`, whose cell c is input column c's cell r.
- `def transpose(self, column_names: List[String], *, include_header: Bool = False, header_name: String = "column") -> Self`
  `transpose` with the output columns named by `column_names`, one name per input row.
- `def transpose(self, column_names: String, *, include_header: Bool = False, header_name: String = "column") -> Self`
  `transpose` with the output columns named by the values of the String column `column_names`, which must hold no nulls and is not transposed itself.
- `def cast(self, columns: Expr, dtype: DataType, *, strict: Bool = True) -> Self`
  Cast the columns a selector (or `col`) names to `dtype`, in place of the originals.
- `def cast(self, columns: Expr, dtype: String, *, strict: Bool = True) -> Self`
  Cast the columns a selector (or `col`) names to `dtype`, in place of the originals.
- `def cast(self, dtypes: Dict[String, DataType], *, strict: Bool = True) -> Self`
  Cast named columns in place of the originals; order is kept.
- `def cast(self, dtypes: Dict[String, String], *, strict: Bool = True) -> Self`
  Cast named columns in place of the originals; order is kept.
- `def unique(self, subset: List[String] = List(), *, keep: String = "any", maintain_order: Bool = False, order_by: List[String] = List()) -> Self`
  Drop duplicate rows compared on subset (default: every column).
- `def unique(self, subset: List[String] = List(), *, keep: String = "any", maintain_order: Bool = False, order_by: String) -> Self`
- `def n_unique(self, subset: List[String] = List()) -> Int`
  Number of distinct rows on subset (default: every column).
- `def is_duplicated(self, subset: List[String] = List()) -> Series`
  True for every row whose key occurs more than once.
- `def is_unique(self, subset: List[String] = List()) -> Series`
  True for every row whose key occurs exactly once.
- `def drop_nulls(self, subset: List[String] = List()) -> Self`
  Keep rows with no null in subset (default: every column).
- `def fill_null(self, *, strategy: String, limit: Optional[Int] = None, subset: List[String] = List()) -> Self`
  Fill nulls with forward/backward, min/max/mean, zero, or one.
- `def fill_null(self, value: Expr, subset: Expr) -> Self`
  Fill nulls in the columns a selector (or `col`) names, as a listed subset fills. A selector matching nothing changes nothing.
- `def fill_null(self, value: Expr, subset: List[String] = List()) -> Self`
  Fill nulls with a scalar value.
- `def fill_null(self, value: String, subset: Expr) -> Self`
  Fill nulls in the selected string columns with a string.
- `def fill_null(self, value: String, subset: List[String] = List()) -> Self`
  Fill nulls in string columns with a string.
- `def fill_nan(self, value: Expr) -> Self`
  Replace NaNs in floating columns; nulls and other columns stay.
- `def fill_nan(self, value: Float64) -> Self`
  Replace floating NaNs with a numeric scalar, preserving column dtypes.
- `def drop_nans(self, subset: List[String] = List()) -> Self`
  Remove rows with a NaN in subset's floating columns; keep nulls.
- `def group_by_dynamic(self, index_column: String, every: String, period: Optional[String] = None, offset: Optional[String] = None, closed: String = "left", label: String = "left", *, group_by: NoneType) -> TimeGroupBy`
- `def group_by_dynamic(self, index_column: String, every: String, period: Optional[String] = None, offset: Optional[String] = None, closed: String = "left", label: String = "left", *, group_by: String) -> TimeGroupBy`
- `def group_by_dynamic(self, index_column: String, every: String, period: Optional[String] = None, offset: Optional[String] = None, closed: String = "left", label: String = "left", group_by: List[String] = List()) -> TimeGroupBy`
  Group temporal rows into calendar-aligned, possibly overlapping windows.
- `def rolling(self, index_column: String, period: String, offset: Optional[String] = None, closed: String = "right", *, group_by: NoneType) -> TimeGroupBy`
- `def rolling(self, index_column: String, period: String, offset: Optional[String] = None, closed: String = "right", *, group_by: String) -> TimeGroupBy`
- `def rolling(self, index_column: String, period: String, offset: Optional[String] = None, closed: String = "right", group_by: List[String] = List()) -> TimeGroupBy`
  Aggregate a duration window for each temporal input row.
- `def group_by(self, *keys: Expr, *, maintain_order: Bool = False, drop_null_keys: Bool = False, batch_size: Int = Int(1024)) -> GroupBy`
  `group_by` with computed keys as separate arguments.
- `def group_by(self, *keys: String, *, maintain_order: Bool = False, drop_null_keys: Bool = False) -> GroupBy`
  `group_by` with the key columns as separate arguments.
- `def group_by(self, key: String, *, maintain_order: Bool = False, drop_null_keys: Bool = False) -> GroupBy`
- `def group_by(self, keys: List[Expr], *, maintain_order: Bool = False, drop_null_keys: Bool = False, batch_size: Int = Int(1024)) -> GroupBy`
  Group by computed keys; each key is evaluated once and named by its output name. Aggregations still see the original columns. drop_null_keys=True drops every row where a key is null first.
- `def group_by(self, keys: List[String], *, maintain_order: Bool = False, drop_null_keys: Bool = False) -> GroupBy`
  Group by one or more columns of any dtype.
- `def group_by_rollup(self, keys: List[String]) -> GroupingSets`
  Group by the rollup sets (k1, k2, ...), (k1, ..., k(n-1)), ..., (k1), and (). Finish with `agg`; see GroupingSets for the output. Runs the lazy plan.
- `def group_by_cube(self, keys: List[String]) -> GroupingSets`
  Every subset of the keys as a grouping set. Finish it with `agg`.
- `def group_by_grouping_sets(self, sets: List[List[String]]) -> GroupingSets`
  One grouping per listed set, an empty set being the grand total. Finish it with `agg`.
- `def group_indices(self, key: String) -> GroupIndices`
- `def group_indices(self, keys: List[String]) -> GroupIndices`
  Which rows belong to which group, without aggregating them.

## `DataType`

A logical column type.

Numeric: INT8, INT16, INT32, INT64, INT128, UINT8, UINT16, UINT32,
UINT64, UINT128, FLOAT16, FLOAT32, FLOAT64. Also NULL (all values null), BOOL, STRING, DATE (days since 1970-01-01), TIME
(nanoseconds since midnight), and datetime(unit, time_zone) /
duration(unit) with unit "ns", "us", or "ms". A datetime with a time zone
holds UTC ticks, like an Arrow timestamp whose zone is set. Temporal types are stored as Int64. Nested:
list(inner) holds a variable number of `inner` values per row,
array(inner, width) holds exactly `width` of them in every valid row, and
struct(names, dtypes) holds one value of each named field per row.

- `def __init__(out self, code: Int, unit: Int)`
- `def __init__(out self, code: Int, unit: Int, var zone: String)`
  A datetime in a time zone; the zone rides in `_nested`.
- `def __init__(out self, code: Int, var spec: String)`
- `def __init__(out self, storage: DType)`
  A numeric type stored as Scalar[storage].
- `def __eq__(self, other: Self) -> Bool`
- `def __ne__(self, other: Self) -> Bool`
- `def list(inner) -> Self`
  A list column whose elements have dtype `inner`.
- `def array(inner, width: Int) -> Self`
  A fixed-size list column: every valid row holds exactly `width` elements of dtype `inner`. It is stored as a list column, so list storage, casts and kernels serve it.
- `def struct(names: List[String], dtypes: List[Self]) -> Self`
  A struct column with one field per name, in order.
- `def is_list(self) -> Bool`
- `def is_struct(self) -> Bool`
- `def is_array(self) -> Bool`
- `def is_list_like(self) -> Bool`
  A list or an array: a type stored as a list column.
- `def is_nested(self) -> Bool`
- `def width(self) -> Int`
  An array's number of elements per row (0 for other types).
- `def inner(self) -> Self`
  The element type of a list or an array.
- `def field_count(self) -> Int`
  A struct's number of fields (0 for other types).
- `def field_names(self) -> List[String]`
  A struct's field names, in order (empty for other types).
- `def field_dtypes(self) -> List[Self]`
  A struct's field types, in order (empty for other types).
- `def field_index(self, name: String) -> Int`
- `def field_dtype(self, index: Int) -> Self`
- `def geometry(metadata: String = "{}") -> Self`
  WKB geometry with GeoArrow JSON metadata (CRS, edges, etc.).
- `def is_geometry(self) -> Bool`
- `def geometry_metadata(self) -> String`
  The GeoArrow JSON metadata; raises for non-geometry types.
- `def categorical(dictionary: ArcPointer[CategoricalDictionary]) -> Self`
  A categorical whose codes index `dictionary`, shared rather than copied: columns typed by it compare equal by pointer.
- `def categorical(var dictionary: CategoricalDictionary, *, distinct: Bool = False) -> Self`
  A categorical whose codes index `dictionary`. `distinct` says the caller built it from distinct labels, so no repeat is looked for.
- `def enum(categories: List[String]) -> Self`
  An enum: a categorical whose categories are fixed here, in the order given, which is also the order values sort in. Casting a value that is not one of them raises.
- `def is_categorical(self) -> Bool`
  Whether this is a categorical, an enum included.
- `def is_enum(self) -> Bool`
- `def categories(self) -> List[String]`
  A categorical's dictionary values in code order: an enum's declared categories.
- `def has_dictionary(self) -> Bool`
- `def dictionary(self) -> ArcPointer[CategoricalDictionary]`
  The dictionary of a categorical that has one (check first).
- `def is_untyped(self) -> Bool`
  Whether this is an untyped literal awaiting a dtype (binder only).
- `def default(self) -> Self`
  The dtype an untyped literal takes on its own: Int64 or Float64.
- `def of(dtype: DType) -> Self`
  The DataType stored as Scalar[dtype] (numeric types only).
- `def storage(self) -> Optional[DType]`
  The numeric storage DType (int64 for temporal types); None for bool, string and nested types.
- `def datetime(unit: String = "us", time_zone: String = "") -> Self`
  An instant counted in unit since the epoch. Without a time zone it is naive (a wall-clock reading); with one it is UTC, shown and broken into fields in that zone. The zone is an IANA name, "UTC", or a fixed offset "+HH:MM", as in Arrow (see timezone.mojo).
- `def time_zone(self) -> String`
  A datetime's time zone; empty when naive or not a datetime.
- `def with_time_zone(self, time_zone: String) -> Self`
  This datetime's unit in `time_zone` (empty for naive).
- `def duration(unit: String = "us") -> Self`
  A signed length of time counted in unit.
- `def decimal(precision: Int, scale: Int, width: Int = Int(128)) -> Self`
  An Arrow decimal: a scaled integer of `width` bits (Arrow's decimal32, decimal64 or decimal128), kept at the width its source declares. Results that could exceed it widen to 128 bits.
- `def is_decimal(self) -> Bool`
- `def precision(self) -> Int`
- `def scale(self) -> Int`
- `def decimal_width(self) -> Int`
  Bits per value of a decimal (32, 64 or 128); 0 otherwise.
- `def parse(name: String) -> Self`
  The type with this canonical name; raises for unknown names.
- `def is_known(name: String) -> Bool`
- `def name(self) -> String`
  The canonical name, as accepted by parse.
- `def short_name(self) -> String`
  The compact name used in table headers (i64, f64, bool, str).
- `def unit(self) -> String`
  The time unit of a datetime or duration ("" otherwise).
- `def per_second(self) -> Int64`
  Ticks per second: 1e9 for ns, 1e6 for us, 1e3 for ms, and 1e9 for TIME; 0 for other types.
- `def is_temporal(self) -> Bool`
- `def is_date(self) -> Bool`
- `def is_datetime(self) -> Bool`
- `def is_duration(self) -> Bool`
- `def is_time(self) -> Bool`
- `def is_binary(self) -> Bool`
- `def physical(self) -> Self`
  The storage type: INT64 for temporal types, STRING for binary (the same offsets-and-bytes layout), list(inner) for an array, otherwise self.
- `def code_type(self) -> Self`
  The integer type a categorical's codes are stored in: UInt8 for an enum of fewer than 256 categories, UInt16 for one of fewer than 65,536, else UInt32. A plain categorical's dictionary can still grow, so its codes are UInt32.
- `def is_numeric(self) -> Bool`
- `def is_integer(self) -> Bool`
- `def is_float(self) -> Bool`
- `def is_unsigned(self) -> Bool`
- `def is_signed(self) -> Bool`
  Whether values can be negative (numeric types only).
- `def bit_width(self) -> Int`
  Bits per value for fixed-width types; 0 for variable-width.
- `def sum_type(self) -> Self`
  The result type of sum: integers of up to 32 bits widen to INT64, since their totals soon pass their own width; decimals widen to decimal(38) at their scale, and other types retain their type. The sum reads the stored values and widens only its running total.
- `def cum_sum_type(self) -> Self`
  The result type of cumulative sums, which hold one total per row: 8- and 16-bit integers widen to INT64, as in `sum_type`, and 32-bit integers retain their type, so a running total takes no more memory than its input. Other types are as in `sum_type`.
- `def product_type(self) -> Self`
  The result type of product and cum_prod: INT64 for Bool and integers up to 32 bits, which would soon overflow their own width; retain Int64, Int128, UInt64, UInt128, and floating types. Decimal products use FLOAT64 because the product's scale may exceed the input scale.
- `def write_to(self, mut writer: T)`

## `date`

Construct dates from scalar or expression calendar fields.

```mojo
def date(year: Expr, month: Expr, day: Expr) -> Expr
```

## `date_range`

Dates from start through end (inclusive, ISO 8601 text) every interval, such as "1d", "1w", or "1mo".

```mojo
def date_range(start: String, end: String, interval: String = "1d", name: String = "date") -> Series
```

## `datetime`

Construct datetimes from local fields, raising for DST ambiguity.

```mojo
def datetime(year: Expr, month: Expr, day: Expr, hour: Expr = Int(0), minute: Expr = Int(0), second: Expr = Int(0), microsecond: Expr = Int(0), time_unit: String = "us", time_zone: String = "") -> Expr
```

## `datetime_range`

Datetimes from start through end (inclusive) every interval. With a time zone, start and end are local times there.

```mojo
def datetime_range(start: String, end: String, interval: String, unit: String = "us", name: String = "datetime", time_zone: String = "") -> Series
```

## `DtNamespace`

Temporal operations on date, datetime, time, and duration expressions.

Fields use the proleptic Gregorian calendar. For a datetime with a time
zone, fields, date, time, truncate, calendar offsets (d, w, mo, y) and
strftime use local time in that zone; fixed offsets (h, m, s, ...) and
duration arithmetic act on the UTC instant. Nulls propagate.

- `def quarter(self) -> Expr`
  Quarter, 1 through 4.
- `def week(self) -> Expr`
  ISO week, 1 through 53; Monday starts the week.
- `def iso_year(self) -> Expr`
  ISO week-numbering year.
- `def millisecond(self) -> Expr`
  Milliseconds within the second.
- `def microsecond(self) -> Expr`
  Microseconds within the second.
- `def century(self) -> Expr`
  Century, with years 1 through 100 in century 1.
- `def millennium(self) -> Expr`
  Millennium, with years 1 through 1000 in millennium 1.
- `def month_start(self) -> Expr`
  First day of the month, preserving the time of day.
- `def month_end(self) -> Expr`
  Last day of the month, preserving the time of day.
- `def days_in_month(self) -> Expr`
  Number of days in the local calendar month.
- `def is_leap_year(self) -> Expr`
  Whether the local calendar year is a leap year.
- `def epoch(self, time_unit: String = "us") -> Expr`
  UTC ticks since 1970 in d, s, ms, us or ns; floors negatives.
- `def timestamp(self, time_unit: String = "us") -> Expr`
  UTC timestamp in ms, us or ns.
- `def round(self, every: String) -> Expr`
  Round local time by shifting by half the interval, then truncating. Calendar months use a 28-day estimate; fixed-unit ties round forward.
- `def with_time_unit(self, time_unit: String) -> Expr`
  Retag datetime/duration ticks without rescaling them.
- `def combine(self, time: Expr, time_unit: String = "us") -> Expr`
  Combine a local date with a time, retaining a datetime's zone.
- `def replace(self, year: Expr = _no_default(), month: Expr = _no_default(), day: Expr = _no_default(), hour: Expr = _no_default(), minute: Expr = _no_default(), second: Expr = _no_default(), microsecond: Expr = _no_default(), ambiguous: String = "raise") -> Expr`
  Replace selected local fields with scalars or expressions.
- `def is_business_day(self, week_mask: List[Bool] = List(True, True, True, True, True, False, False, __list_literal__=NoneType(None)), holidays: List[String] = List()) -> Expr`
  Business-day membership; holidays are ISO date strings.
- `def add_business_days(self, n: Expr, week_mask: List[Bool] = List(True, True, True, True, True, False, False, __list_literal__=NoneType(None)), holidays: List[String] = List(), roll: String = "raise") -> Expr`
  Offset local dates, preserving time. Roll: raise/forward/backward.
- `def year(self) -> Expr`
- `def month(self) -> Expr`
- `def day(self) -> Expr`
- `def hour(self) -> Expr`
- `def minute(self) -> Expr`
- `def second(self) -> Expr`
- `def nanosecond(self) -> Expr`
  Nanoseconds within the second.
- `def weekday(self) -> Expr`
  ISO weekday: Monday is 1, Sunday is 7.
- `def ordinal_day(self) -> Expr`
  Day of the year, starting at 1.
- `def date(self) -> Expr`
  The calendar date of a datetime.
- `def time(self) -> Expr`
  The time of day of a datetime.
- `def truncate(self, every: String) -> Expr`
  Round down to a multiple of every, such as "1d", "15m", "1w" (Monday-aligned), "1mo", "3mo", or "1y" (calendar-aligned).
- `def offset_by(self, by: String) -> Expr`
  Shift by an interval such as "2d", "-3h", "1mo" or "1y2mo"; month shifts clamp to the last day of the target month.
- `def total(self, unit: String) -> Expr`
  A duration as a whole number of days, hours, minutes, seconds, milliseconds, microseconds, or nanoseconds (truncated), as Int64.
- `def total_days(self) -> Expr`
- `def total_hours(self) -> Expr`
- `def total_minutes(self) -> Expr`
- `def total_seconds(self) -> Expr`
- `def total_milliseconds(self) -> Expr`
- `def total_microseconds(self) -> Expr`
- `def total_nanoseconds(self) -> Expr`
- `def strftime(self, format: String) -> Expr`
  Format as text; see dataframe/time/temporal.mojo for directives.
- `def to_string(self, format: String) -> Expr`
  Format as text; same as strftime.
- `def replace_time_zone(self, time_zone: String, ambiguous: String = "raise", non_existent: String = "raise") -> Expr`
  Read each datetime's wall-clock time as local time in `time_zone` (empty makes it naive), keeping the wall time and changing the instant. `ambiguous` ("raise", "earliest", "latest", "null") picks between the two instants when clocks fall back; `non_existent` ("raise", "null") handles times skipped when clocks spring forward.
- `def convert_time_zone(self, time_zone: String) -> Expr`
  The same instants shown in `time_zone`; naive input is read as UTC.

## `duration`

Fixed elapsed duration; calendar days are exactly 24 hours.

```mojo
def duration(weeks: Expr = Int(0), days: Expr = Int(0), hours: Expr = Int(0), minutes: Expr = Int(0), seconds: Expr = Int(0), milliseconds: Expr = Int(0), microseconds: Expr = Int(0), nanoseconds: Expr = Int(0), time_unit: String = "us") -> Expr
```

## `element`

The current element inside `list().eval`, `filter` or `agg`.

```mojo
def element() -> Expr
```

## `exclude`

Every column except the listed ones, in schema order.

```mojo
def exclude(*names: String) -> Expr
```

```mojo
def exclude(names: List[String]) -> Expr
```

## `export_arrow`

Export a frame as an Arrow struct array (format `+s`), the shape used for a record batch.

```mojo
def export_arrow(frame: DataFrame, array_address: Int, schema_address: Int)
```

```mojo
def export_arrow(frame: DataFrame, mut array: ArrowArray, mut schema: ArrowSchema)
```

## `export_arrow_series`

Fill consumer-allocated ArrowArray and ArrowSchema structs.

```mojo
def export_arrow_series(series: Series, array_address: Int, schema_address: Int)
```

```mojo
def export_arrow_series(series: Series, mut array: ArrowArray, mut schema: ArrowSchema)
```

## `export_dlpack`

Transfer a read-only DLManagedTensorVersioned pointer to a C consumer.

```mojo
def export_dlpack[D: DType](matrix: FeatureMatrix[D], *, device: String = "cpu") -> Int
```

## `Expr`

A flat, topologically ordered tree; composition never evaluates data.

- `def __init__(out self, then: Then)`
  A when/then chain without otherwise yields null for unmatched rows.
- `def __init__(out self, value: Bool)`
- `def __init__(out self, value: Float64)`
- `def __init__(out self, value: Int)`
- `def __init__(out self, var nodes: List[Node], var name: String)`
  An expression from its nodes, for the library's own builders.
- `def __neg__(self) -> Self`
- `def __invert__(self) -> Self`
  NOT of a Boolean, or the bitwise complement of an integer in its own type. For a selector from the `selectors` module, every column it does not select.
- `def __lt__(self, other: Self) -> Self`
- `def __lt__(self, other: String) -> Self`
- `def __le__(self, other: Self) -> Self`
- `def __le__(self, other: String) -> Self`
- `def __eq__(self, other: Self) -> Self`
  Elementwise equality (an expression, not a Bool); same as eq.
- `def __eq__(self, other: String) -> Self`
- `def __ne__(self, other: Self) -> Self`
  Elementwise inequality (an expression, not a Bool); same as ne.
- `def __ne__(self, other: String) -> Self`
- `def __gt__(self, other: Self) -> Self`
- `def __gt__(self, other: String) -> Self`
- `def __ge__(self, other: Self) -> Self`
- `def __ge__(self, other: String) -> Self`
- `def __add__(self, other: Self) -> Self`
- `def __sub__(self, other: Self) -> Self`
  Subtraction; for two selectors from the `selectors` module, the columns of the first that the second does not select.
- `def __mul__(self, other: Self) -> Self`
- `def __truediv__(self, other: Self) -> Self`
  True division; always Float64, including for Int64 operands.
- `def __floordiv__(self, other: Self) -> Self`
  Floor division; Int64 division by zero yields null.
- `def __mod__(self, other: Self) -> Self`
  Remainder with the divisor's sign; Int64 modulo zero yields null.
- `def __pow__(self, other: Self) -> Self`
- `def __lshift__(self, other: Self) -> Self`
  `shift_left(other)`.
- `def __rshift__(self, other: Self) -> Self`
  `shift_right(other)`.
- `def __and__(self, other: Self) -> Self`
  Kleene AND of Booleans: false wins over null; otherwise null propagates. Bitwise AND of integers, in their common integer type; a null operand gives null. Mixing Bool and integers raises. For two selectors from the `selectors` module, their intersection.
- `def __or__(self, other: Self) -> Self`
  Kleene OR of Booleans: true wins over null; otherwise null propagates. Bitwise OR of integers, as `&`. For two selectors from the `selectors` module, their union.
- `def __xor__(self, other: Self) -> Self`
  XOR of Booleans, or bitwise XOR of integers, as `&`; a null operand gives null. For two selectors from the `selectors` module, the columns exactly one of them selects.
- `def __radd__(self, other: Self) -> Self`
- `def __rsub__(self, other: Self) -> Self`
- `def __rmul__(self, other: Self) -> Self`
- `def __rtruediv__(self, other: Self) -> Self`
- `def __rfloordiv__(self, other: Self) -> Self`
- `def __rmod__(self, other: Self) -> Self`
- `def __rpow__(self, other: Self) -> Self`
- `def __rlshift__(self, other: Self) -> Self`
- `def __rrshift__(self, other: Self) -> Self`
- `def __rand__(self, other: Self) -> Self`
- `def __ror__(self, other: Self) -> Self`
- `def __rxor__(self, other: Self) -> Self`
- `def alias(self, name: String) -> Self`
- `def name(self) -> NameNamespace`
  Output name operations: `all().name().suffix("_x")`.
- `def meta(self) -> ExprMeta`
  Questions about the expression itself, answered without data: its output name, the columns it reads, its shape. See `ExprMeta`.
- `def pow(self, exponent: Self) -> Self`
- `def eq(self, other: Self) -> Self`
- `def eq(self, other: String) -> Self`
- `def ne(self, other: Self) -> Self`
- `def ne(self, other: String) -> Self`
- `def eq_missing(self, other: Self) -> Self`
  Compare for equality, returning a Bool for every row.
- `def eq_missing(self, other: String) -> Self`
  Null-safe equality with a string literal; see the Expr overload.
- `def ne_missing(self, other: Self) -> Self`
  The Boolean complement of eq_missing, with no null results.
- `def ne_missing(self, other: String) -> Self`
  Null-safe inequality with a string literal; see the Expr overload.
- `def fill_null(self, *, strategy: String, limit: Optional[Int] = None) -> Self`
  Fill nulls by strategy: forward (`forward_fill`) or backward (`backward_fill`), with `limit` bounding how many nulls in a row are filled; or min or max, the expression's own extreme. Use `fill_null(value)` for a constant.
- `def fill_null(self, value: Self) -> Self`
  Replace nulls with value. Numeric types of the two sides promote to the type that holds both; other types must match.
- `def fill_null(self, value: String) -> Self`
- `def is_in(self, other: List[Self]) -> Self`
  True when equal to any value of `other`; null input stays null.
- `def is_in(self, other: List[String]) -> Self`
- `def abs(self) -> Self`
- `def sqrt(self) -> Self`
- `def exp(self) -> Self`
- `def log(self) -> Self`
  Natural logarithm.
- `def log(self, base: Float64) -> Self`
  Logarithm to `base`: ln(x) / ln(base), with log10 and log2 exact at powers of their base. Float64, or the input's type for Float32 and Float16 input; log(0) is -inf and negative input NaN, as in IEEE.
- `def log10(self) -> Self`
  Base-10 logarithm; see log(base).
- `def log1p(self) -> Self`
  Log of (1 + x), accurate near zero; -inf at -1, NaN below.
- `def sign(self) -> Self`
  -1, 0, or 1 in the input's type. A float NaN stays NaN and a signed zero keeps its sign.
- `def cbrt(self) -> Self`
  Cube root (negative for negative input).
- `def truncate(self) -> Self`
  Round toward zero, keeping the input's type; integers are unchanged.
- `def sin(self) -> Self`
  Sine of radians, as Float64 (Float32 and Float16 keep their type).
- `def cos(self) -> Self`
  Cosine of radians; see sin.
- `def tan(self) -> Self`
  Tangent of radians; see sin.
- `def cot(self) -> Self`
  Cotangent, 1 / tan(x): inf at 0 and -inf at -0.0.
- `def arcsin(self) -> Self`
  Inverse sine in radians; NaN outside [-1, 1].
- `def arccos(self) -> Self`
  Inverse cosine in radians; NaN outside [-1, 1].
- `def arctan(self) -> Self`
  Inverse tangent in radians.
- `def sinh(self) -> Self`
  Hyperbolic sine.
- `def cosh(self) -> Self`
  Hyperbolic cosine.
- `def tanh(self) -> Self`
  Hyperbolic tangent.
- `def arcsinh(self) -> Self`
  Inverse hyperbolic sine.
- `def arccosh(self) -> Self`
  Inverse hyperbolic cosine; NaN below 1.
- `def arctanh(self) -> Self`
  Inverse hyperbolic tangent; +-inf at +-1, NaN outside.
- `def degrees(self) -> Self`
  Radians converted to degrees.
- `def radians(self) -> Self`
  Degrees converted to radians.
- `def floor(self) -> Self`
- `def ceil(self) -> Self`
- `def round(self, decimals: Int = Int(0)) -> Self`
  Round half away from zero to `decimals` places. A decimal's scale becomes `decimals` if that is smaller.
- `def clip(self, *, lower_bound: Self) -> Self`
  Raise values below `lower_bound` to it; no upper bound.
- `def clip(self, *, upper_bound: Self) -> Self`
  Lower values above `upper_bound` to it; no lower bound.
- `def clip(self, lower_bound: Self, upper_bound: Self) -> Self`
  Bound values to [lower_bound, upper_bound]; nulls and NaN pass through.
- `def clip_min(self, lower: Self) -> Self`
- `def clip_max(self, upper: Self) -> Self`
- `def shift_left(self, n: Self) -> Self`
  The integer's bits moved `n` places toward the high end, in its own type; bits moved past the top are dropped and zeros fill in (so a value can change sign or wrap). `n` is an integer expression or number; `n` at or above the bit width gives 0, and a negative `n` raises. Null where either side is null.
- `def shift_right(self, n: Self) -> Self`
  The integer's bits moved `n` places toward the low end, in its own type: signed integers copy their sign bit in (a floor division by 2^n), unsigned ones zeros. `n` at or above the bit width gives 0, or -1 for a negative signed value; a negative `n` raises. Null where either side is null.
- `def bitwise_count_ones(self) -> Self`
  Set bits of each integer (of its two's-complement form), as UInt32.
- `def bitwise_count_zeros(self) -> Self`
  Clear bits of each integer within its own width, as UInt32.
- `def bitwise_leading_zeros(self) -> Self`
  Clear bits above the highest set bit, as UInt32; the bit width for 0.
- `def bitwise_trailing_zeros(self) -> Self`
  Clear bits below the lowest set bit, as UInt32; the bit width for 0.
- `def bitwise_leading_ones(self) -> Self`
  Set bits above the highest clear bit, as UInt32.
- `def bitwise_trailing_ones(self) -> Self`
  Set bits below the lowest clear bit, as UInt32.
- `def bitwise_and(self) -> Self`
  AND of the valid values of an integer or Bool column, in its type; null when there are none.
- `def bitwise_or(self) -> Self`
  OR of the valid values, as `bitwise_and`.
- `def bitwise_xor(self) -> Self`
  XOR of the valid values, as `bitwise_and`.
- `def hash(self, seed: Int = Int(0)) -> Self`
  A UInt64 hash of each value, never null.
- `def is_close(self, other: Self, *, abs_tol: Float64 = 0, rel_tol: Float64 = 1.0000000000000001E-9, nans_equal: Bool = False) -> Self`
  Whether two numbers are equal within a tolerance: `|a - b| <= max(rel_tol * max(|a|, |b|), abs_tol)`, read as Float64. Equal infinities are close; NaN is close only to NaN and only with `nans_equal`. Null where either side is null. Binding raises for a negative `abs_tol` or a `rel_tol` outside [0, 1).
- `def approx_quantile(self, quantile: Float64) -> Self`
  An approximate quantile from a fixed-size, mergeable sketch (a t-digest of compression 100), in the input's type: integers are rounded to the nearest, as are decimals at their scale.
- `def nan_max(self) -> Self`
  Largest non-null value, or NaN if any value is NaN (`max` skips NaN). For non-float input it is `max`.
- `def nan_min(self) -> Self`
  Smallest non-null value, or NaN if any value is NaN; see `nan_max`.
- `def entropy(self, base: Float64 = 2.7182818284590451, normalize: Bool = True) -> Self`
  Entropy `-sum(p * log(p)) / log(base)` of the non-null values read as a distribution, as Float64 (Float32 stays Float32).
- `def and_(self, other: Self) -> Self`
- `def or_(self, other: Self) -> Self`
- `def xor(self, other: Self) -> Self`
- `def not_(self) -> Self`
- `def is_null(self) -> Self`
- `def is_not_null(self) -> Self`
- `def is_nan(self) -> Self`
- `def is_not_nan(self) -> Self`
- `def is_finite(self) -> Self`
- `def is_infinite(self) -> Self`
- `def fill_nan(self, value: Self) -> Self`
  Replace valid NaNs in a Float64 expression with value.
- `def is_between(self, lower_bound: Self, upper_bound: Self, closed: String = "both") -> Self`
  True when lower_bound <= x <= upper_bound; `closed` is both, left, right, or none.
- `def replace(self, mapping: Dict[Int, Int]) -> Self`
  Replace each key of `mapping` with its value.
- `def replace(self, mapping: Dict[String, String]) -> Self`
  Replace each key of `mapping` with its value.
- `def replace(self, old: List[Self], new: List[Self]) -> Self`
  Replace values equal to an entry of `old` with the entry of `new` at the same position; every other value, and the dtype, is kept.
- `def replace(self, old: List[Self], new: Self) -> Self`
  Replace each value of `old` with the one value `new`.
- `def replace(self, old: List[String], new: List[String]) -> Self`
  Replace strings; see the List[Expr] overload.
- `def replace(self, old: List[String], new: String) -> Self`
  Replace each string of `old` with the one string `new`.
- `def replace(self, old: Self, new: Self) -> Self`
  Replace one value; see the List[Expr] overload.
- `def replace(self, old: String, new: String) -> Self`
  Replace one string; see the List[Expr] overload.
- `def replace_strict(self, mapping: Dict[Int, Int], default: Self = _no_default(), return_dtype: Optional[DataType] = None) -> Self`
  Map each key of `mapping` to its value.
- `def replace_strict(self, mapping: Dict[Int, String], *, default: String, return_dtype: Optional[DataType] = None) -> Self`
  Map each key of `mapping` to its value, with a string default.
- `def replace_strict(self, mapping: Dict[Int, String], default: Self = _no_default(), return_dtype: Optional[DataType] = None) -> Self`
  Map each key of `mapping` to its value.
- `def replace_strict(self, mapping: Dict[String, Int], default: Self = _no_default(), return_dtype: Optional[DataType] = None) -> Self`
  Map each key of `mapping` to its value.
- `def replace_strict(self, mapping: Dict[String, String], *, default: String, return_dtype: Optional[DataType] = None) -> Self`
  Map each key of `mapping` to its value, with a string default.
- `def replace_strict(self, mapping: Dict[String, String], default: Self = _no_default(), return_dtype: Optional[DataType] = None) -> Self`
  Map each key of `mapping` to its value.
- `def replace_strict(self, old: List[Self], new: List[Self], default: Self = _no_default(), return_dtype: Optional[DataType] = None) -> Self`
  Map every value through `old` -> `new`; the result may change dtype.
- `def replace_strict(self, old: List[Self], new: List[String], *, default: String, return_dtype: Optional[DataType] = None) -> Self`
  Map values to strings, with a string default.
- `def replace_strict(self, old: List[Self], new: List[String], default: Self = _no_default(), return_dtype: Optional[DataType] = None) -> Self`
  Map values to strings; see the List[Expr] overload.
- `def replace_strict(self, old: List[String], new: List[Self], default: Self = _no_default(), return_dtype: Optional[DataType] = None) -> Self`
  Map strings to other values; see the List[Expr] overload.
- `def replace_strict(self, old: List[String], new: List[String], *, default: String, return_dtype: Optional[DataType] = None) -> Self`
  Map strings to strings, with a string default.
- `def replace_strict(self, old: List[String], new: List[String], default: Self = _no_default(), return_dtype: Optional[DataType] = None) -> Self`
  Map strings to strings; see the List[Expr] overload.
- `def replace_strict(self, old: Self, new: Self, default: Self = _no_default(), return_dtype: Optional[DataType] = None) -> Self`
  Map one value; see the List[Expr] overload.
- `def any(self, ignore_nulls: Bool = True) -> Self`
  Any true value. With ignore_nulls=False, Kleene: null if no true and some null.
- `def all(self, ignore_nulls: Bool = True) -> Self`
  All values true; empty is true. With ignore_nulls=False, Kleene: null if no false and some null.
- `def null_count(self) -> Self`
  Number of null values, as Int64.
- `def approx_n_unique(self) -> Self`
  Estimate distinct values as UInt32 using 256 HyperLogLog registers.
- `def filter(self, *predicates: Self) -> Self`
  Keep values where every predicate is true (combined with `&`).
- `def filter(self, predicate: Self) -> Self`
  Keep values whose corresponding predicate is true; null is false.
- `def slice(self, offset: Int, length: Int = Int(-1)) -> Self`
  Select a range; negative offsets count from the end, -1 means rest.
- `def head(self, n: Int = Int(5)) -> Self`
  First n values, independently in each aggregation group.
- `def tail(self, n: Int = Int(5)) -> Self`
  Last n values, independently in each aggregation group.
- `def gather(self, indices: List[Int]) -> Self`
  Values at the given positions; negative indices count from the end.
- `def gather(self, indices: Self) -> Self`
  Values at expression-computed integer positions; null indices yield null.
- `def get(self, index: Int) -> Self`
  One value at a position, returning a scalar per aggregation group.
- `def sort(self, descending: Bool = False, nulls_last: Bool = False) -> Self`
  Sort values stably, per group inside aggregation.
- `def arg_sort(self, descending: Bool = False, nulls_last: Bool = False) -> Self`
  Int64 positions in stable sorted order, relative to each group.
- `def reverse(self) -> Self`
  Reverse value order, independently within each aggregation group.
- `def explode(self, *, empty_as_null: Bool = False, keep_nulls: Bool = True) -> Self`
  One row per element of a list expression, in order. An empty list gives no row (one null row with empty_as_null), and a null list one null row (none without keep_nulls).
- `def unique(self, maintain_order: Bool = False) -> Self`
  Distinct values, including one null; optionally keep first appearance.
- `def unique_counts(self) -> Self`
  UInt32 frequencies of distinct values in first-appearance order.
- `def top_k(self, k: Int = Int(5)) -> Self`
  Largest k values, preferring non-null values and keeping ties stable.
- `def bottom_k(self, k: Int = Int(5)) -> Self`
  Smallest k values, preferring non-null values and keeping ties stable.
- `def search_sorted(self, element: Self, side: String = "any", *, descending: Bool = False) -> Self`
  The UInt32 position at which each value of `element` would be inserted to keep this sorted expression in order: one row per value of `element` (one row for a single value).
- `def search_sorted(self, element: String, side: String = "any", *, descending: Bool = False) -> Self`
  `search_sorted` of one string value.
- `def rle(self) -> Self`
  Run-length encoding: one row per run of consecutive equal values, a struct of the run's length (`len`, UInt32) and its value (`value`). Consecutive nulls are one run, as are consecutive NaN; -0.0 equals 0.0. Restarted within each group or `over()` partition.
- `def rle_id(self) -> Self`
  A UInt32 run number per row: 0 for the first run of consecutive equal values, one more at each change of value (see `rle` for equality). `group_by(col("x").rle_id())` groups the streaks of `x`.
- `def peak_max(self) -> Self`
  Whether each value is a local maximum: greater than the value before it and the one after it. A value at either end compares with 0 in place of its missing neighbour, so a lone positive value is a peak. NaN is the largest value. A null value gives null, as does a null neighbour unless the other side already rules the peak out. Numeric or Bool input.
- `def peak_min(self) -> Self`
  Whether each value is a local minimum, less than both its neighbours; see `peak_max` for the ends, NaN and nulls.
- `def repeat_by(self, by: Self) -> Self`
  Each value repeated `by` times as a list (a null value gives a list of nulls). A null count gives a null list; a negative count raises. `repeat_by(n).explode()` expands weighted rows.
- `def repeat_by(self, by: String) -> Self`
  `repeat_by` with the counts in the column named `by`.
- `def extend_constant(self, value: Self, n: Int) -> Self`
  The values followed by `n` copies of `value`, a single value cast to this expression's type (`lit(None)`-like null literals add nulls). Within `group_by().agg()` each group is extended.
- `def extend_constant(self, value: String, n: Int) -> Self`
  `extend_constant` with a string value.
- `def shuffle(self, seed: Optional[Int] = None) -> Self`
  The values in random order. A seed gives the same order on every run, platform and thread count; without one the order comes from the clock. Each group or `over()` partition is shuffled on its own (partitions of one size share an order under a seed).
- `def sample(self, n: Optional[Int] = None, *, fraction: Optional[Float64] = None, with_replacement: Bool = False, shuffle: Bool = False, seed: Optional[Int] = None) -> Self`
  `n` random values, or `floor(fraction * count)` of them, or one when neither is given; within `group_by().agg()` or `over()` the count applies to each group. Without replacement no row repeats and asking for more rows than there are raises. The values keep their order unless `shuffle`. A seed makes it reproducible across runs, platforms and thread counts (see `shuffle`). Giving both `n` and `fraction` raises.
- `def sort_by(self, by: List[Self], descending: Bool = False, nulls_last: Bool = False) -> Self`
- `def sort_by(self, by: List[String], descending: Bool = False, nulls_last: Bool = False) -> Self`
- `def sort_by(self, by: Self, descending: Bool = False, nulls_last: Bool = False) -> Self`
  Order these values by a corresponding expression, keeping ties stable.
- `def sort_by(self, by: String, descending: Bool = False, nulls_last: Bool = False) -> Self`
- `def top_k_by(self, by: List[Self], k: Int = Int(5)) -> Self`
- `def top_k_by(self, by: List[String], k: Int = Int(5)) -> Self`
- `def top_k_by(self, by: Self, k: Int = Int(5)) -> Self`
  Values at the k largest non-null-preferred ordering keys.
- `def top_k_by(self, by: String, k: Int = Int(5)) -> Self`
- `def bottom_k_by(self, by: List[Self], k: Int = Int(5)) -> Self`
- `def bottom_k_by(self, by: List[String], k: Int = Int(5)) -> Self`
- `def bottom_k_by(self, by: Self, k: Int = Int(5)) -> Self`
  Values at the k smallest non-null-preferred ordering keys.
- `def bottom_k_by(self, by: String, k: Int = Int(5)) -> Self`
- `def max_by(self, by: List[Self]) -> Self`
- `def max_by(self, by: List[String]) -> Self`
- `def max_by(self, by: Self) -> Self`
  Value at the largest non-null key; first input row wins ties.
- `def max_by(self, by: String) -> Self`
- `def min_by(self, by: List[Self]) -> Self`
- `def min_by(self, by: List[String]) -> Self`
- `def min_by(self, by: Self) -> Self`
  Value at the smallest non-null key; first input row wins ties.
- `def min_by(self, by: String) -> Self`
- `def drop_nulls(self) -> Self`
  Remove null values, preserving the order of the remaining values.
- `def drop_nans(self) -> Self`
  Remove NaNs while retaining nulls; a no-op for non-float values.
- `def pipe[R: Copyable & Deinitable](self, function: def(Self) raises thin -> R) -> R`
  Call `function` on this expression and return its result.
- `def has_nulls(self) -> Self`
  Whether any value is null, as one Bool; false for empty input.
- `def map_batches(self, function: def(Series) raises thin -> Series, return_dtype: Optional[DataType] = None, *, is_elementwise: Bool = False, returns_scalar: Bool = False) -> Self`
  Call a Mojo function on the whole column: `def(Series) raises -> Series`, such as a domain-specific parser or a call into another library.
- `def rolling_map(self, function: def(Series) raises thin -> AnyValue, window_size: Int, weights: List[Float64] = List(), *, min_samples: Int = Int(-1), center: Bool = False) -> Self`
  Call a Mojo function on each row's window: `def(Series) raises -> AnyValue`, for a statistic the `rolling_*` methods lack.
- `def map_elements[In: Copyable & Deinitable, Out: Copyable & Deinitable](self, function: def(In) raises thin -> Out, return_dtype: Optional[DataType] = None, *, skip_nulls: Bool = True) -> Self`
  Call a Mojo function on each value: `def(In) raises -> Out`.
- `def cast(self, dtype: DataType, strict: Bool = True) -> Self`
  Convert to dtype; see the String overload.
- `def cast(self, dtype: String, strict: Bool = True) -> Self`
  Convert to any dtype by name (numeric, bool, string, temporal).
- `def cum_sum(self, reverse: Bool = False) -> Self`
  Running sum of non-null values; null rows stay null. 8- and 16-bit integers give Int64; wider integers keep their type (32-bit ones too, unlike `sum`: there is a total for every row) and raise on overflow. A Bool gives a UInt32 running count of true values.
- `def cum_prod(self, reverse: Bool = False) -> Self`
  Running product of non-null values; null rows stay null.
- `def cum_min(self, reverse: Bool = False) -> Self`
- `def cum_max(self, reverse: Bool = False) -> Self`
- `def cum_count(self, reverse: Bool = False) -> Self`
  Running count of non-null values, as Int64 (never null).
- `def is_duplicated(self) -> Self`
  Whether a value occurs more than once, including its first row.
- `def is_unique(self) -> Self`
  Whether a value occurs exactly once; see is_duplicated.
- `def is_first_distinct(self) -> Self`
  True at each value's first row; see is_duplicated for equality.
- `def is_last_distinct(self) -> Self`
  True at each value's last row; see is_duplicated for equality.
- `def shift(self, fill_value: Self, *, ignore_nulls: Bool = False) -> Self`
- `def shift(self, fill_value: String, *, ignore_nulls: Bool = False) -> Self`
- `def shift(self, n: Int = Int(1), *, ignore_nulls: Bool = False) -> Self`
  Move values by n rows, or n non-null values when ignoring nulls.
- `def shift(self, n: Int, fill_value: Self, *, ignore_nulls: Bool = False) -> Self`
  Shift, filling only positions without a source; keep source nulls.
- `def shift(self, n: Int, fill_value: String, *, ignore_nulls: Bool = False) -> Self`
- `def diff(self, n: Int = Int(1)) -> Self`
  Difference from the value n rows earlier.
- `def pct_change(self, n: Int = Int(1)) -> Self`
  Relative change from the value n rows earlier, as Float64.
- `def rank(self, method: String = "average", descending: Bool = False) -> Self`
  Rank non-null values: average, min, max, dense, or ordinal.
- `def rolling_sum(self, window_size: Int, min_samples: Int = Int(-1), *, center: Bool = False, weights: List[Float64] = List()) -> Self`
  Sum over the current row and the window_size - 1 rows before it (center=True: the window_size rows around it, the extra row of an even window before it).
- `def rolling_mean(self, window_size: Int, min_samples: Int = Int(-1), *, center: Bool = False, weights: List[Float64] = List()) -> Self`
  Mean over the window (see rolling_sum), as Float64; with weights, the weighted sum over the sum of the weights.
- `def rolling_min(self, window_size: Int, min_samples: Int = Int(-1), *, center: Bool = False, weights: List[Float64] = List()) -> Self`
  Least value of the window (see rolling_sum); with weights, the least weighted value, as Float64 (Float32 stays Float32).
- `def rolling_max(self, window_size: Int, min_samples: Int = Int(-1), *, center: Bool = False, weights: List[Float64] = List()) -> Self`
  Greatest value of the window (see rolling_min).
- `def rolling_std(self, window_size: Int, min_samples: Int = Int(-1), ddof: Int = Int(1), *, center: Bool = False, weights: List[Float64] = List()) -> Self`
  Rolling std with stable sliding moments and count minus ddof. With weights, the square root of the weighted mean squared deviation from the weighted mean (ddof does not apply).
- `def rolling_var(self, window_size: Int, min_samples: Int = Int(-1), ddof: Int = Int(1), *, center: Bool = False, weights: List[Float64] = List()) -> Self`
  Rolling var with stable sliding moments and count minus ddof; weights as for rolling_std.
- `def rolling_median(self, window_size: Int, min_samples: Int = Int(-1), *, center: Bool = False, weights: List[Float64] = List()) -> Self`
  Median of the current row and the window_size - 1 rows before it, as Float64 (Float32 stays Float32, a decimal keeps its type).
- `def rolling_quantile(self, quantile: Float64, interpolation: String = "nearest", window_size: Int = Int(2), min_samples: Int = Int(-1), *, center: Bool = False, weights: List[Float64] = List()) -> Self`
  Quantile of the current row and the window_size - 1 rows before it. Interpolation: nearest, lower, higher, midpoint, linear or equiprobable; types, nulls, center and weights as in rolling_median. A weighted quantile treats each value as spanning its weight.
- `def rolling_skew(self, window_size: Int, *, bias: Bool = True, min_samples: Int = Int(-1), center: Bool = False) -> Self`
  Sample skewness of the current row and the window_size - 1 rows before it (center as for rolling_sum).
- `def rolling_kurtosis(self, window_size: Int, *, fisher: Bool = True, bias: Bool = True, min_samples: Int = Int(-1), center: Bool = False) -> Self`
  Sample kurtosis of the window (see rolling_skew): excess kurtosis (normal is 0.0) when fisher, Pearson's (normal is 3.0) otherwise. bias=False corrects for sample size and needs at least four values.
- `def rolling_rank(self, window_size: Int, method: String = "average", *, seed: Optional[Int] = None, min_samples: Int = Int(-1), center: Bool = False) -> Self`
  Rank (from 1) of each row's value among the valid values of its window: the current row and the window_size - 1 rows before it (center as for rolling_sum).
- `def rolling_rank_by(self, by: Self, window_size: String, method: String = "average", *, seed: Optional[Int] = None, min_samples: Int = Int(1), closed: String = "right") -> Self`
  Rank of each row's value within a Date/Datetime duration window ending at its time (any row order); methods and types as in rolling_rank. The window must hold the current row: closed is right or both.
- `def rolling_rank_by(self, by: String, window_size: String, method: String = "average", *, seed: Optional[Int] = None, min_samples: Int = Int(1), closed: String = "right") -> Self`
  Rank within a duration window (see rolling_rank_by).
- `def rolling_sum_by(self, by: Self, window_size: String, closed: String = "right", min_samples: Int = Int(1)) -> Self`
  Rolling sum over a Date/Datetime duration window (any row order).
- `def rolling_sum_by(self, by: String, window_size: String, closed: String = "right", min_samples: Int = Int(1)) -> Self`
  Rolling sum over a Date/Datetime duration window (any row order).
- `def rolling_mean_by(self, by: Self, window_size: String, closed: String = "right", min_samples: Int = Int(1)) -> Self`
  Rolling mean over a Date/Datetime duration window (any row order).
- `def rolling_mean_by(self, by: String, window_size: String, closed: String = "right", min_samples: Int = Int(1)) -> Self`
  Rolling mean over a Date/Datetime duration window (any row order).
- `def rolling_min_by(self, by: Self, window_size: String, closed: String = "right", min_samples: Int = Int(1)) -> Self`
  Rolling min over a Date/Datetime duration window (any row order).
- `def rolling_min_by(self, by: String, window_size: String, closed: String = "right", min_samples: Int = Int(1)) -> Self`
  Rolling min over a Date/Datetime duration window (any row order).
- `def rolling_max_by(self, by: Self, window_size: String, closed: String = "right", min_samples: Int = Int(1)) -> Self`
  Rolling max over a Date/Datetime duration window (any row order).
- `def rolling_max_by(self, by: String, window_size: String, closed: String = "right", min_samples: Int = Int(1)) -> Self`
  Rolling max over a Date/Datetime duration window (any row order).
- `def rolling_std_by(self, by: Self, window_size: String, closed: String = "right", min_samples: Int = Int(1), ddof: Int = Int(1)) -> Self`
  Rolling std over a Date/Datetime duration window (any row order).
- `def rolling_std_by(self, by: String, window_size: String, closed: String = "right", min_samples: Int = Int(1), ddof: Int = Int(1)) -> Self`
  Rolling std over a Date/Datetime duration window (any row order).
- `def rolling_var_by(self, by: Self, window_size: String, closed: String = "right", min_samples: Int = Int(1), ddof: Int = Int(1)) -> Self`
  Rolling var over a Date/Datetime duration window (any row order).
- `def rolling_var_by(self, by: String, window_size: String, closed: String = "right", min_samples: Int = Int(1), ddof: Int = Int(1)) -> Self`
  Rolling var over a Date/Datetime duration window (any row order).
- `def rolling_median_by(self, by: Self, window_size: String, closed: String = "right", min_samples: Int = Int(1)) -> Self`
  Rolling median over a Date/Datetime duration window (any row order); types as in rolling_median.
- `def rolling_median_by(self, by: String, window_size: String, closed: String = "right", min_samples: Int = Int(1)) -> Self`
  Rolling median over a Date/Datetime duration window (any row order); types as in rolling_median.
- `def rolling_quantile_by(self, by: Self, window_size: String, quantile: Float64, interpolation: String = "nearest", closed: String = "right", min_samples: Int = Int(1)) -> Self`
  Rolling quantile over a Date/Datetime duration window (any row order); interpolation and types as in rolling_quantile.
- `def rolling_quantile_by(self, by: String, window_size: String, quantile: Float64, interpolation: String = "nearest", closed: String = "right", min_samples: Int = Int(1)) -> Self`
  Rolling quantile over a Date/Datetime duration window (any row order); interpolation and types as in rolling_quantile.
- `def ewm_mean(self, *, com: Float64 = FloatLiteral[_].nan, span: Float64 = FloatLiteral[_].nan, half_life: Float64 = FloatLiteral[_].nan, alpha: Float64 = FloatLiteral[_].nan, adjust: Bool = True, min_samples: Int = Int(1), ignore_nulls: Bool = False) -> Self`
  Exponentially weighted mean. Give exactly one of com (alpha = 1 / (1 + com)), span (2 / (span + 1)), half_life (1 - exp(-ln 2 / half_life)) or alpha. adjust weighs the values as an infinite series cut at the first one; without it each new value enters with weight alpha. A null row stays null and, unless ignore_nulls, ages the earlier values one step; rows before min_samples values are null. Float64 (Float32 and Float16 keep their type).
- `def ewm_var(self, *, com: Float64 = FloatLiteral[_].nan, span: Float64 = FloatLiteral[_].nan, half_life: Float64 = FloatLiteral[_].nan, alpha: Float64 = FloatLiteral[_].nan, adjust: Bool = True, bias: Bool = False, min_samples: Int = Int(1), ignore_nulls: Bool = False) -> Self`
  Exponentially weighted variance (see ewm_mean); without bias it is corrected by the weights' effective sample size, and null until that correction is defined.
- `def ewm_std(self, *, com: Float64 = FloatLiteral[_].nan, span: Float64 = FloatLiteral[_].nan, half_life: Float64 = FloatLiteral[_].nan, alpha: Float64 = FloatLiteral[_].nan, adjust: Bool = True, bias: Bool = False, min_samples: Int = Int(1), ignore_nulls: Bool = False) -> Self`
  Square root of ewm_var.
- `def ewm_sum(self, *, com: Float64 = FloatLiteral[_].nan, span: Float64 = FloatLiteral[_].nan, half_life: Float64 = FloatLiteral[_].nan, alpha: Float64 = FloatLiteral[_].nan, min_samples: Int = Int(1), ignore_nulls: Bool = False) -> Self`
  Exponentially weighted sum: each row adds its value to (1 - alpha) times the sum before it (see ewm_mean for the options).
- `def ewm_mean_by(self, by: Self, half_life: String) -> Self`
  Exponentially weighted mean over a Date/Datetime index (any row order): between consecutive rows in time order the earlier result decays by 0.5^(elapsed / half_life). half_life is a fixed duration (no months). A row with a null value or time stays null.
- `def ewm_mean_by(self, by: String, half_life: String) -> Self`
- `def ewm_sum_by(self, by: Self, half_life: String) -> Self`
  Exponentially weighted sum over a Date/Datetime index: the earlier sum decays by 0.5^(elapsed / half_life) and each row adds its value (see ewm_mean_by).
- `def ewm_sum_by(self, by: String, half_life: String) -> Self`
- `def forward_fill(self, limit: Int = Int(-1)) -> Self`
  Fill nulls with the last valid value, at most limit rows ahead (-1 means unlimited).
- `def backward_fill(self, limit: Int = Int(-1)) -> Self`
- `def interpolate(self, method: String = "linear") -> Self`
  Fill interior nulls from neighboring values. `linear` returns Float64; `nearest` preserves the input dtype. Leading and trailing nulls remain null.
- `def interpolate_by(self, by: Self) -> Self`
  Linearly interpolate interior nulls using `by` as the x axis.
- `def cut(self, breaks: List[Float64], labels: List[String] = List(), left_closed: Bool = False, include_breaks: Bool = False) -> Self`
  Bin numeric values at explicit sorted edges, including open-ended outer bins.
- `def bin_intervals(self, intervals: List[Float64], *, labels: Bool, right_closed: Bool = False) -> Self`
  `bin_intervals` with `labels=False`: each value's zero-based bin number as UInt32. `labels=True` raises when bound.
- `def bin_intervals(self, intervals: List[Float64], *, labels: List[String], right_closed: Bool = False) -> Self`
  Assign each number to a bin, as an Enum of `labels`.
- `def hist(self, *, bin_count: Int = Int(10), include_breakpoint: Bool = False) -> Self`
  `hist` over `bin_count` equal-width bins from the smallest finite value to the largest (a unit-wide range around a single value, [0, 1] with no values). NaN and the infinities are not counted.
- `def hist(self, bins: List[Float64], *, include_breakpoint: Bool = False) -> Self`
  Count the values in each bin, keeping empty bins: one UInt32 `count` row per bin, or a struct of `breakpoint` (the bin's upper edge, Float64) and `count` with `include_breakpoint`.
- `def qcut(self, quantiles: List[Float64], labels: List[String] = List(), left_closed: Bool = False, include_breaks: Bool = False, allow_duplicates: Bool = False) -> Self`
  Bin numeric values at linear quantiles of the non-null column. Duplicate edges raise unless `allow_duplicates` is true.
- `def over(self, *, order_by: List[String], descending: Bool = False, nulls_last: Bool = False, mapping_strategy: String = "group_to_rows") -> Self`
  One globally ordered partition, accepting multiple ordering columns.
- `def over(self, *partition_by: String, *, order_by: List[String], descending: Bool = False, nulls_last: Bool = False, mapping_strategy: String = "group_to_rows") -> Self`
  `over` with the partition columns as separate arguments.
- `def over(self, *partition_by: String, *, order_by: String = "", descending: Bool = False, nulls_last: Bool = False, mapping_strategy: String = "group_to_rows") -> Self`
  `over` with the partition columns as separate arguments.
- `def over(self, partition_by: List[String] = List(), *, order_by: String = "", descending: Bool = False, nulls_last: Bool = False, mapping_strategy: String = "group_to_rows") -> Self`
  Evaluate per partition, optionally ordered, with a result mapping.
- `def over(self, partition_by: List[String], *, order_by: List[String], descending: Bool = False, nulls_last: Bool = False, mapping_strategy: String = "group_to_rows") -> Self`
- `def over(self, partition_by: String, *, order_by: List[String], descending: Bool = False, nulls_last: Bool = False, mapping_strategy: String = "group_to_rows") -> Self`
- `def over(self, partition_by: String, *, order_by: String = "", descending: Bool = False, nulls_last: Bool = False, mapping_strategy: String = "group_to_rows") -> Self`
- `def rolling(self, index_column: Self, period: String, offset: Optional[String] = None, closed: String = "right") -> Self`
  Aggregate, for each row, the rows whose index falls in a duration window: `col("x").mean().rolling("time", "2d")`.
- `def rolling(self, index_column: String, period: String, offset: Optional[String] = None, closed: String = "right") -> Self`
  Aggregate a duration window per row over the named index column.
- `def list(self) -> ListNamespace`
  Operations on list columns.
- `def arr(self) -> ArrNamespace`
  Operations on array (fixed-size list) columns.
- `def implode(self) -> Self`
  Gather values into one list: per group inside agg, otherwise one row holding every value, in input order (nulls included).
- `def struct(self) -> StructNamespace`
  Struct operations: col("record").struct().field("a").
- `def str(self) -> StrNamespace`
  String operations: col("name").str().to_uppercase().
- `def dt(self) -> DtNamespace`
  Temporal operations: col("when").dt().year().
- `def bin(self) -> BinNamespace`
  Binary operations: col("payload").bin().size().
- `def cat(self) -> CatNamespace`
  Categorical and enum operations: col("size").cat().physical().
- `def min(self) -> Self`
  Smallest non-null value. NaN is skipped, so it is the minimum only when every valid value is NaN.
- `def max(self) -> Self`
  Largest non-null value. NaN is skipped, so it is the maximum only when every valid value is NaN.
- `def mean(self) -> Self`
  Arithmetic mean of non-null values as Float64 (Float16 stays Float16, computed in Float64 and rounded once); null when empty. A Bool's mean is the share of true values.
- `def first(self, *, ignore_nulls: Bool = False) -> Self`
  First value, optionally skipping nulls; null for an empty selection.
- `def first(self, order_by: List[String], *, ignore_nulls: Bool = False) -> Self`
  First value in the order of several `order_by` columns.
- `def first(self, order_by: String, *, ignore_nulls: Bool = False) -> Self`
  First value in `order_by` order (ascending, nulls first, ties in input order): `sort_by(order_by).first()`.
- `def any_value(self, *, ignore_nulls: Bool = False) -> Self`
  Any one value: here the first, or with ignore_nulls the first non-null; null for an empty selection.
- `def last(self, *, ignore_nulls: Bool = False) -> Self`
  Last value, optionally skipping nulls; null for an empty selection.
- `def last(self, order_by: List[String], *, ignore_nulls: Bool = False) -> Self`
  Last value in the order of several `order_by` columns.
- `def last(self, order_by: String, *, ignore_nulls: Bool = False) -> Self`
  Last value in `order_by` order (ascending, nulls first, ties in input order): `sort_by(order_by).last()`.
- `def n_unique(self, *, ignore_nulls: Bool = False) -> Self`
  Distinct values, counting null once unless ignore_nulls=True.
- `def std(self, ddof: Int = Int(1)) -> Self`
  Standard deviation; null when fewer than ddof + 1 values. Float64, or Float16 for a Float16 input (see mean).
- `def var(self, ddof: Int = Int(1)) -> Self`
  Variance; null when fewer than ddof + 1 values. Float64, or Float16 for a Float16 input (see mean).
- `def median(self) -> Self`
  The median of the valid values: Float32 or Float16 for an input of that type, Float64 for other numbers.
- `def quantile(self, quantile: Float64, interpolation: String = "linear") -> Self`
  Interpolation: nearest, lower, higher, midpoint, linear, or equiprobable (the smallest value with at least the fraction `quantile` of the values at or below it). The result is Float32 or Float16 for an input of that type, Float64 for other numbers.
- `def len(self) -> Self`
  Number of rows including nulls, as Int64.
- `def sum(self, min_count: Int = Int(0)) -> Self`
  Skip nulls; zero when empty unless fewer than min_count are valid. Integers of up to 32 bits, signed or unsigned, sum to Int64; Int64 and UInt64 keep their type and raise on overflow. A Bool sum counts true values as UInt32.
- `def product(self) -> Self`
  Product of the non-null values; 1 when there are none.
- `def arg_min(self) -> Self`
  Index of the first minimum, as UInt32; nulls are skipped and NaN counts only when every value is NaN. Null for no values. Inside group_by().agg() or over(), the index is within the group.
- `def arg_max(self) -> Self`
  Index of the first maximum; see arg_min.
- `def mode(self) -> Self`
  Every most frequent value, ascending with null last (a null counts as a value). select() returns one row per mode; group_by() .agg() returns a list per group. Not available in over().
- `def mode(self, *, keep: String) -> Self`
  `mode` with keep="all" (every mode, as `mode()`) or keep="any" (one of them, here the first: a scalar per selection or group).
- `def value_counts(self, sort: Bool = False, parallel: Bool = False, name: String = "", normalize: Bool = False) -> Self`
  Each distinct value (null included) with its count, as a struct of the value (named after this expression) and `name` ("count", or "proportion" when normalize gives Float64 shares; counts are UInt32). Ascending by value with null last, or by count descending (ties by value) when sort. select() returns one row per value; group_by() .agg() returns a list per group. Not available in over(). `parallel` changes nothing: the engine decides how to split the counting across threads from the data, not from this flag.
- `def skew(self, bias: Bool = True) -> Self`
  Sample skewness, Float64; bias=False applies the adjusted Fisher-Pearson correction (null below three values).
- `def kurtosis(self, fisher: Bool = True, bias: Bool = True) -> Self`
  Sample kurtosis, Float64: excess (normal is 0) when fisher, Pearson's otherwise; bias=False corrects for sample size (null below four values).
- `def count(self) -> Self`
  Number of non-null values, as Int64.

## `ExprMeta`

Questions about an expression's structure, answered without a schema or data: `col("a").sum().over("g").meta().root_names()`.

Shape questions (`is_scalar`, `is_length_preserving`,
`is_row_separable`) raise for an expression with several outputs (a
selector), whose outputs may differ.

- `def eq(self, other: Expr) -> Bool`
  Whether both expressions are the same tree with the same name.
- `def ne(self, other: Expr) -> Bool`
- `def output_name(self) -> String`
  The name of the column the expression produces. Raises when that depends on the schema: a selector names each output after the column it matches.
- `def root_names(self) -> List[String]`
  The columns the expression names, in the order they appear and with repeats: column reads and over() partition and order keys. A selector's columns are known only with a schema and are not listed.
- `def has_multiple_outputs(self) -> Bool`
  Whether the expression expands into one expression per matched column (a selector, or a struct unnest).
- `def is_column(self) -> Bool`
  Whether the expression is a bare `col(name)`, not renamed.
- `def is_regex_projection(self) -> Bool`
  Whether the expression selects the columns matching a regex.
- `def is_column_selection(self, *, allow_aliasing: Bool = False) -> Bool`
  Whether the expression only selects columns: a column, several, or a selector. With `allow_aliasing`, renamed selections count.
- `def is_literal(self, *, allow_aliasing: Bool = False) -> Bool`
  Whether the expression is a single literal value. With `allow_aliasing`, a renamed literal counts.
- `def is_scalar(self) -> Bool`
  Whether the expression gives one value: a literal, a reduction, or steps over those.
- `def is_length_preserving(self) -> Bool`
  Whether the expression gives one value per input row (a window does; a reduction, a literal or a filter does not).
- `def is_row_separable(self) -> Bool`
  Whether each output row depends only on the same input row, so the expression gives the same answer evaluated over any split of the rows: no reduction, window, over(), row count or step that works on the whole column (a filter or a user's function included).
- `def has_window(self) -> Bool`
  Whether the expression holds an over() window.
- `def undo_aliases(self) -> Expr`
  The expression with its renames undone (`alias` and the `name()` operations), named as it was before the first of them. A rename inside an operand is undone when the operand gives the expression its name, as in `(col("a").alias("b") * 2)`.
- `def tree_format(self) -> String`
  The expression as an indented tree, one node per line with its inputs below it; a rename shows as an `alias` line on top.

## `FeatureMatrix`

A dense, read-only CPU matrix with element strides and an owned lifetime.

The result retains a compatible single column or packs one contiguous
payload in frame column order. The only output types are Float32 and
Float64. Numeric conversions must be exact. Valid NaNs are preserved.
Nulls raise by default and may be converted to NaNs explicitly.

- `def __init__(out self, frame: DataFrame, *, order: String = "C", null_as_nan: Bool = False, copy: Bool = False)`
  Build from numeric columns in C (row) or F (column) order.
- `def shape(self) -> Tuple[Int, Int]`
  Return (rows, columns).
- `def strides(self) -> Tuple[Int, Int]`
  Return the row and column strides in elements.
- `def shares_input(self) -> Bool`
  Whether the input column owns the shared contiguous payload.
- `def packed_bytes(self) -> Int`
  Bytes in the newly allocated payload, excluding shared storage.
- `def value(self, row: Int, column: Int) -> Scalar[dtype]`
  Read one element with bounds checks on both dimensions.
- `def values(self) -> Column[Scalar[dtype]]`
  Share the immutable contiguous storage in physical order.

## `Field`

One schema entry: a column (or struct field) name and its dtype.

- `def __eq__(self, other: Self) -> Bool`
- `def write_to(self, mut writer: T)`

## `field`

Inside `struct().with_fields(...)`: the field `name` of the struct being changed. Anywhere else binding raises.

```mojo
def field(name: String) -> Expr
```

## `first`

The first column in the schema.

```mojo
def first() -> Expr
```

## `format`

`format` with the expressions as separate arguments.

```mojo
def format(f_string: String, *args: Expr) -> Expr
```

```mojo
def format(f_string: String, args: List[Expr]) -> Expr
```

## `from_arrow`

Another name for `import_arrow`.

```mojo
def from_arrow(array_address: Int, schema_address: Int, *, copy: Bool = True) -> DataFrame
```

```mojo
def from_arrow(mut array: ArrowArray, mut schema: ArrowSchema, *, copy: Bool = True) -> DataFrame
```

## `from_dict`

A frame from name-to-series pairs in insertion order, each series renamed to its key and cast to its `schema` dtype when a schema is given. With a schema, the columns are in schema order and the names must match. The inverse of DataFrame.to_dict.

```mojo
def from_dict(data: Dict[String, Series], schema: Schema = Schema()) -> DataFrame
```

## `from_dicts`

A frame from rows of name-to-value pairs. The columns are every name seen, in order of first appearance (schema order when a schema is given); a name missing from a row is null there. Each column has its `schema` dtype, or else its values' common type. The inverse of DataFrame.to_dicts.

```mojo
def from_dicts(data: List[Dict[String, AnyValue]], schema: Schema = Schema()) -> DataFrame
```

## `from_geojson`

Read a GeoJSON FeatureCollection, Feature, or bare geometry.

```mojo
def from_geojson(text: String, *, geometry_name: String = "geometry", id_name: String = "feature_id") -> DataFrame
```

## `from_wkb`

Validate binary WKB and attach GeoArrow metadata, sharing buffers.

```mojo
def from_wkb(binary: Series, metadata: String = "{}") -> Series
```

## `generate_temporary_column_name`

A name not in `columns`: `prefix` followed by `n_bytes - 1` random bytes written as hex. Raises if 100 tries all collide.

```mojo
def generate_temporary_column_name(n_bytes: Int, columns: List[String], prefix: String = "nw") -> String
```

## `geometry_type`

ISO WKB type per row, with Z/M/ZM suffixes and nulls preserved.

```mojo
def geometry_type(series: Series) -> Series
```

## `GeometryBounds`

Axis-aligned XY coordinate extent, in the geometry's existing CRS.

- `def __init__(out self)`
- `def write_to(self, mut writer: T)`

## `GroupBy`

An eager grouping request over a snapshot and evaluated key columns.

- `def head(self, n: Int = Int(5)) -> DataFrame`
  First n rows of each group, retaining every original column.
- `def tail(self, n: Int = Int(5)) -> DataFrame`
  Last n rows of each group, retaining every original column.
- `def map_groups(self, function: def(DataFrame) raises thin -> DataFrame) -> DataFrame`
  Call a Mojo function on each group's rows: `def(DataFrame) raises -> DataFrame`, the results stacked in order of the groups' first rows.
- `def agg(self, *expressions: Expr, *, batch_size: Int = Int(1024)) -> DataFrame`
  `agg` with the aggregations as separate arguments.
- `def agg(self, expression: Expr, *, batch_size: Int = Int(1024)) -> DataFrame`
- `def agg(self, expressions: List[Expr], *, batch_size: Int = Int(1024)) -> DataFrame`
  One row per group: the keys, then the aggregations.
- `def len(self, name: String = "len") -> DataFrame`
  Row count per group, including rows with null values.
- `def sum(self) -> DataFrame`
  Each other column's sum per group.
- `def mean(self) -> DataFrame`
  Each other column's mean per group, as Float64.
- `def min(self) -> DataFrame`
  Each other column's minimum per group.
- `def max(self) -> DataFrame`
  Each other column's maximum per group.
- `def median(self) -> DataFrame`
  Each other column's median per group, as Float64 (Float32 for a Float32 column).
- `def first(self) -> DataFrame`
  Each other column's first value per group (null when that row's value is null).
- `def last(self) -> DataFrame`
  Each other column's last value per group (null when that row's value is null).
- `def n_unique(self) -> DataFrame`
  Each other column's distinct values per group, null counted once, as Int64.
- `def quantile(self, quantile: Float64, interpolation: String = "nearest") -> DataFrame`
  Each other column's quantile per group, as Float64 (Float32 for a Float32 column); interpolation defaults to "nearest".

## `GroupIndices`

Which rows belong to which group, plus a representative row per group.

`ids()[i]` is row i's group. `representative(g)` is the first row of
group g, which is where to read that group's key values from.

- `def __init__(out self, var ids: List[Int], var representatives: List[Int])`
- `def count(self) -> Int`
  The number of groups.
- `def height(self) -> Int`
  The number of rows these groups cover.
- `def ids(self) -> List[Int]`
  Each row's group id, in row order.
- `def group_of(self, row: Int) -> Int`
  Row's group id.
- `def representative(self, group: Int) -> Int`
  The first row of this group: read the group's key values there.
- `def representatives(self) -> List[Int]`
  The first row of every group, in group order.
- `def rows(self, group: Int) -> List[Int]`
  One group's rows, in row order.
- `def all_rows(self) -> List[List[Int]]`
  Every group's rows, in group order then row order, in one pass.
- `def sizes(self) -> List[Int]`
  Each group's row count, in group order.

## `grouping`

Return 1 in rows where key `a` is aggregated away (a subtotal row), else 0; Int64. See `grouping_id`.

```mojo
def grouping(name: String) -> Expr
```

## `grouping_id`

Use inside the `agg` of `group_by_rollup`, `group_by_cube` or `group_by_grouping_sets`: an Int64 bit mask with one bit per name, the first name the highest bit, set to 1 when that key is aggregated away in the row (a subtotal) and 0 when the row groups by it. It tells a subtotal null from a null key value. Elsewhere it is an error: the expansion of the grouping sets replaces it with a literal for each set.

```mojo
def grouping_id(names: List[String]) -> Expr
```

## `GroupingSets`

A pending `group_by_rollup`, `group_by_cube` or `group_by_grouping_sets`; finish it with agg.

- `def agg(self, *exprs: Expr) -> DataFrame`
  `agg` with the aggregations as separate arguments.
- `def agg(self, expr: Expr) -> DataFrame`
- `def agg(self, exprs: List[Expr]) -> DataFrame`
  The rows of every grouping set, in set order: the keys (null in the sets that do not group by them), then the aggregations. Use `grouping` / `grouping_id` in `exprs` to tell subtotal rows from null key values. See LazyGroupingSets.agg.

## `import_arrow`

Import an exported Arrow record batch, copying by default.

```mojo
def import_arrow(array_address: Int, schema_address: Int, *, copy: Bool = True) -> DataFrame
```

```mojo
def import_arrow(mut array: ArrowArray, mut schema: ArrowSchema, *, copy: Bool = True) -> DataFrame
```

## `import_arrow_series`

Import an exported Arrow array, copying payloads by default.

```mojo
def import_arrow_series(array_address: Int, schema_address: Int, *, copy: Bool = True) -> Series
```

```mojo
def import_arrow_series(mut array: ArrowArray, mut schema: ArrowSchema, *, copy: Bool = True) -> Series
```

## `int_range`

Int64 values from start to exclusive end, using a nonzero signed step.

```mojo
def int_range(end: Expr, *, step: Int = Int(1)) -> Expr
```

```mojo
def int_range(start: Expr, end: Expr, step: Int = Int(1)) -> Expr
```

## `is_ordered_categorical`

Whether the order of a categorical series' categories means something: true for an Enum, whose categories keep their declared order in sorts and comparisons; false for a Categorical, which compares by label, and for every other dtype.

```mojo
def is_ordered_categorical(series: Series) -> Bool
```

## `last`

The last column in the schema.

```mojo
def last() -> Expr
```

## `LazyFrame`

A deferred query; build it with DataFrame.lazy() or scan_csv().

- `def __init__(out self, *, var _context: QueryContext)`
- `def __init__(out self, frame: DataFrame)`
- `def __init__(out self, var nodes: List[PlanNode], var frames: List[DataFrame], var schemas: List[Optional[CsvSchema]])`
- `def filter(self, *predicates: Expr) -> Self`
  The rows every predicate keeps (they are combined with `&`).
- `def filter(self, predicate: Expr) -> Self`
- `def select(self, *exprs: Expr) -> Self`
  `select_exprs` with the expressions as separate arguments.
- `def select(self, *names: String) -> Self`
  `select` with the column names as separate arguments.
- `def select(self, expr: Expr) -> Self`
- `def select(self, names: List[String]) -> Self`
- `def select_exprs(self, exprs: List[Expr]) -> Self`
- `def with_columns(self, *exprs: Expr) -> Self`
  `with_columns` with the expressions as separate arguments.
- `def with_columns(self, expr: Expr) -> Self`
- `def with_columns(self, exprs: List[Expr]) -> Self`
- `def group_by(self, *keys: Expr, *, maintain_order: Bool = False, drop_null_keys: Bool = False) -> LazyGroupBy`
  `group_by` with computed keys as separate arguments.
- `def group_by(self, *keys: String, *, maintain_order: Bool = False, drop_null_keys: Bool = False) -> LazyGroupBy`
  `group_by` with the key columns as separate arguments.
- `def group_by(self, key: String, *, maintain_order: Bool = False, drop_null_keys: Bool = False) -> LazyGroupBy`
- `def group_by(self, keys: List[Expr], *, maintain_order: Bool = False, drop_null_keys: Bool = False) -> LazyGroupBy`
  Group by computed keys, as DataFrame.group_by(List[Expr]): each key is evaluated once and named by its output name, and the aggregations still read the input's columns. Keys that are columns under their own names group as names do. drop_null_keys=True filters out rows where a key is null first.
- `def group_by(self, keys: List[String], *, maintain_order: Bool = False, drop_null_keys: Bool = False) -> LazyGroupBy`
  Group by one or more columns, as DataFrame.group_by: the group output order is unspecified (it may differ between runs and thread counts) unless maintain_order=True, which guarantees first-occurrence order. drop_null_keys=True filters out rows with a null key first.
- `def group_by_rollup(self, keys: List[String]) -> LazyGroupingSets`
  Expand to the rollup sets (k1, k2, ...), (k1, ..., k(n-1)), ..., (k1), and () in one plan. Finish with `agg`; see LazyGroupingSets for the output.
- `def group_by_cube(self, keys: List[String]) -> LazyGroupingSets`
  Every subset of the keys as a grouping set, for 2^n sets. A repeated key in `keys` yields repeated sets. Finish with `agg`.
- `def group_by_grouping_sets(self, sets: List[List[String]]) -> LazyGroupingSets`
  One grouping per listed set; an empty set produces the grand total. A set listed twice yields its rows twice. Finish with `agg`.
- `def sort(self, by: Expr, *more_by: Expr, *, descending: Bool = False, nulls_last: Bool = False, maintain_order: Bool = False) -> Self`
  Sort by several keys given as separate arguments, one direction.
- `def sort(self, by: Expr, *more_by: Expr, *, descending: List[Bool], nulls_last: Bool = False, maintain_order: Bool = False) -> Self`
  Sort by several keys given as separate arguments, with a direction per key.
- `def sort(self, by: Expr, descending: Bool = False, nulls_last: Bool = False, *, maintain_order: Bool = False) -> Self`
  Sort by an expression, evaluated once before sorting.
- `def sort(self, by: List[Expr], *, descending: List[Bool], nulls_last: List[Bool], maintain_order: Bool = False) -> Self`
  Sort by expression keys with a direction and null placement each.
- `def sort(self, by: List[Expr], descending: Bool = False, nulls_last: Bool = False, *, maintain_order: Bool = False) -> Self`
  Sort by expression keys with common direction and null placement.
- `def sort(self, by: List[String], *, descending: List[Bool], nulls_last: List[Bool], maintain_order: Bool = False) -> Self`
  Sort with a direction and null placement per key, as the eager DataFrame.sort takes them; equal keys in no particular order unless `maintain_order`.
- `def sort(self, by: List[String], descending: Bool = False, nulls_last: Bool = False, *, maintain_order: Bool = False) -> Self`
  Sort by `by`. Rows with equal keys have unspecified order unless `maintain_order` preserves their input order.
- `def sort(self, by: String, *more_by: String, *, descending: Bool = False, nulls_last: Bool = False, maintain_order: Bool = False) -> Self`
  Sort by several keys given as separate arguments, one direction.
- `def sort(self, by: String, *more_by: String, *, descending: List[Bool], nulls_last: Bool = False, maintain_order: Bool = False) -> Self`
  Sort by several keys given as separate arguments, with a direction per key.
- `def sort(self, by: String, descending: Bool = False, nulls_last: Bool = False, *, maintain_order: Bool = False) -> Self`
  Sort by one column; see the List overload.
- `def gather_every(self, n: Int, offset: Int = Int(0)) -> Self`
  Take every nth row from a nonnegative offset; n must be positive.
- `def insert_column(self, index: Int, column: Series) -> Self`
  Insert a column by position; validate its height when collecting.
- `def slice(self, offset: Int, length: Int = Int(-1)) -> Self`
- `def head(self, n: Int = Int(5)) -> Self`
- `def limit(self, n: Int = Int(5)) -> Self`
- `def pivot(self, on: List[String], on_columns: List[String], *, index: List[String], values: List[String], aggregate_function: String = "", maintain_order: Bool = False, separator: String = "_") -> Self`
  `pivot` of several `on` or `values` columns, named as DataFrame.pivot names them: with several `on` columns, `on_columns` are their labels (`{"x",1}`); with several `values`, each value's block of columns is prefixed with its name and `separator` (`v_x`, `v_y`, `w_x`, `w_y`). One plan node groups the cells once and reduces every values column in that pass.
- `def pivot(self, on: String, on_columns: List[String], *, index: List[String], values: String, aggregate_function: String = "", maintain_order: Bool = False) -> Self`
  Long to wide, as DataFrame.pivot, with the new columns named up front so the plan's schema is known before it runs: one column per entry of `on_columns`, in that order, holding the cells whose `on` value reads as that name ("null" for a null). A name no row has gives a column of nulls; rows whose `on` value is not listed still give their index key a row. Filters above it on index columns alone move below it. Index keys come in first-appearance order whatever `maintain_order` says, as DataFrame.pivot's do.
- `def pivot(self, on: String, on_columns: Series, *, index: List[String], values: String, aggregate_function: String = "", maintain_order: Bool = False) -> Self`
  `pivot` with the new columns given as `on` values, named as DataFrame.pivot names them.
- `def unique(self, subset: List[String] = List(), *, keep: String = "any", maintain_order: Bool = False, order_by: List[String] = List()) -> Self`
  Drop duplicate rows, as DataFrame.unique. With `order_by`, keep 'first' and 'last' mean first and last in that order (nulls first, ties in input order) instead of input order. maintain_order=True still returns the surviving rows in input order.
- `def unique(self, subset: List[String] = List(), *, keep: String = "any", maintain_order: Bool = False, order_by: String) -> Self`
- `def drop(self, *names: String, *, strict: Bool = True) -> Self`
  `drop` with the names as separate arguments.
- `def drop(self, columns: Expr) -> Self`
  Remove the columns a selector (or `col`) names, resolved against this plan's schema while the plan is built.
- `def drop(self, names: List[String], *, strict: Bool = True) -> Self`
  Remove columns, as DataFrame.drop: a name the input lacks raises, or with strict=False is ignored. The input's names are resolved here, as collect_schema resolves them, without reading rows.
- `def rename(self, function: def(String) raises thin -> String) -> Self`
  Rename every column using a Mojo function, resolving only schema.
- `def rename(self, function: def(String) thin -> String) -> Self`
  Rename every column using a Mojo function, resolving only schema.
- `def rename(self, mapping: Dict[String, String], *, strict: Bool = True) -> Self`
  Rename columns by old name, with the result and errors of DataFrame.rename. This is a select of every input column, aliased where renamed, so filters and column selections above it move below it in the input's names. The input's names are resolved here, as collect_schema resolves them, without reading rows. With strict=False, names the input lacks are ignored.
- `def cast(self, columns: Expr, dtype: DataType, *, strict: Bool = True) -> Self`
  Cast the columns a selector (or `col`) names to `dtype`, resolved against this plan's schema while the plan is built.
- `def cast(self, columns: Expr, dtype: String, *, strict: Bool = True) -> Self`
  Cast the columns a selector (or `col`) names to `dtype`, resolved against this plan's schema while the plan is built.
- `def cast(self, dtypes: Dict[String, DataType], *, strict: Bool = True) -> Self`
  Cast named columns in place, as the `Dict[String, String]` form does.
- `def cast(self, dtypes: Dict[String, String], *, strict: Bool = True) -> Self`
  Cast named columns in place, as DataFrame.cast: a with_columns of `col(name).cast(dtype, strict)` per entry, so filters on other columns move below it and a cast column nothing above reads is not computed. An unknown name raises when the plan runs.
- `def concat(self, other: Self) -> Self`
  This plan's rows followed by `other`'s (SQL UNION ALL), as one plan: both inputs are optimized with the rest of it, and a column selection above reaches both scans. The inputs must have the same column names; a numeric column typed differently in the two takes the type that holds both, as in `concat`, and other types must match. `other`'s columns are taken in this plan's order. SQL UNION is `concat` followed by `unique`.
- `def merge_sorted(self, other: Self, key: List[String], *, maintain_order: Bool = False) -> Self`
  Interleave two plans that are each sorted by `key` (ascending, nulls first) into one plan sorted by `key`.
- `def merge_sorted(self, other: Self, key: String, *, maintain_order: Bool = False) -> Self`
  `merge_sorted` on one key column.
- `def update(self, other: Self, *, left_on: List[String], right_on: List[String], how: String = "left", include_nulls: Bool = False, maintain_order: String = "left") -> Self`
  `update` matching left_on[i] in this plan to right_on[i] in `other`.
- `def update(self, other: Self, on: List[String] = List(), how: String = "left", *, include_nulls: Bool = False, maintain_order: String = "left") -> Self`
  Overwrite this plan's values with `other`'s non-null values, on the rows whose `on` keys match (by row position when `on` is empty); see DataFrame.update.
- `def update(self, other: Self, on: String, how: String = "left", *, include_nulls: Bool = False, maintain_order: String = "left") -> Self`
  `update` on one key column.
- `def sum(self) -> Self`
  Sum each numeric column; unsupported columns are null.
- `def mean(self) -> Self`
  Mean each numeric column; unsupported columns are null.
- `def min(self) -> Self`
  Minimum of each ordered column; nested columns are null.
- `def max(self) -> Self`
  Maximum of each ordered column; nested columns are null.
- `def median(self) -> Self`
  Median of each numeric column; unsupported columns are null.
- `def count(self) -> Self`
  Count non-null values in every column, as UInt32.
- `def product(self) -> Self`
  Product of each numeric column; unsupported columns are null.
- `def std(self, ddof: Int = Int(1)) -> Self`
  Column-wise standard deviation, with nonnegative ddof.
- `def var(self, ddof: Int = Int(1)) -> Self`
  Column-wise variance, with nonnegative ddof.
- `def quantile(self, quantile: Float64, interpolation: String = "nearest") -> Self`
  Numeric column quantiles; interpolation defaults to nearest.
- `def describe(self, percentiles: List[Float64] = List(SIMD(0.25), SIMD(0.5), SIMD(0.75), __list_literal__=NoneType(None)), interpolation: String = "nearest") -> DataFrame`
  DataFrame.describe's summary of this plan's result: one select of the summary reductions over the plan, collected without materializing all rows.
- `def clear(self, n: Int = Int(0)) -> Self`
  This plan's schema with n rows of nulls, as DataFrame.clear. With n = 0 it is head(0) of this plan; otherwise a new plan over a frame of nulls built from the schema.
- `def gather(self, indices: List[Int], *, null_on_oob: Bool = False) -> Self`
  The rows at `indices`, in that order; see DataFrame.gather.
- `def gather(self, indices: Self, *, null_on_oob: Bool = False) -> Self`
  The rows at the positions `indices` (a plan with one integer column) lists, in its order: a negative index counts from the end, a null index gives a row of nulls, and an index out of range raises when the plan runs, or with null_on_oob=True gives a row of nulls. Filters and slices above it stay above it.
- `def top_k(self, k: Int, by: List[String], *, reverse: Bool = False) -> Self`
  The k rows with greatest keys in `by`, using descending order (ascending with reverse=True), nulls last, and a top-k selection.
- `def top_k(self, k: Int, by: String, *, reverse: Bool = False) -> Self`
- `def bottom_k(self, k: Int, by: List[String], *, reverse: Bool = False) -> Self`
  The k rows DataFrame.bottom_k gives: a sort by `by` ascending (descending with reverse=True), nulls last, then head(k).
- `def bottom_k(self, k: Int, by: String, *, reverse: Bool = False) -> Self`
- `def tail(self, n: Int = Int(5)) -> Self`
  The last n rows; a negative n drops the first -n rows. See DataFrame.tail. Filters and slices written above it stay above it.
- `def reverse(self) -> Self`
  The rows in reverse order; see DataFrame.reverse.
- `def shift(self, n: Int = Int(1), *, fill_value: Optional[Expr] = None) -> Self`
  Every column moved n rows later (earlier when negative), the vacated rows null or `fill_value`; see DataFrame.shift.
- `def with_row_index(self, name: String = "index", offset: Int64 = Int64(0)) -> Self`
  Prepend an Int64 row number starting at offset; see DataFrame.with_row_index. The numbers count the rows this plan produces here, so filters and slices above it stay above it.
- `def with_row_index(self, name: String = "index", offset: Int64 = Int64(0), *, order_by: List[String]) -> Self`
  Prepend each row's Int64 position in `order_by` order (ascending, nulls first, ties in input order), plus offset, keeping the rows where they are: `int_range(len()).over(order_by=...)` before every column.
- `def with_row_index(self, name: String = "index", offset: Int64 = Int64(0), *, order_by: String) -> Self`
- `def explode(self, *columns: String, *, empty_as_null: Bool = True, keep_nulls: Bool = True) -> Self`
  `explode` with the column names as separate arguments.
- `def explode(self, column: String, *, empty_as_null: Bool = True, keep_nulls: Bool = True) -> Self`
- `def explode(self, columns: List[String], *, empty_as_null: Bool = True, keep_nulls: Bool = True) -> Self`
  One row per list element; see DataFrame.explode. Without empty_as_null or keep_nulls, a filter on the first column drops the rows whose empty or null list gives no row, before the explode.
- `def unnest(self, column: String) -> Self`
  Replace a struct column with its fields; see DataFrame.unnest.
- `def unpivot(self, on: Expr, index: List[String] = List(), *, variable_name: String = "variable", value_name: String = "value") -> Self`
  Unpivot the columns a selector (or `col`) names, resolved against this plan's schema while the plan is built; it must match at least one column.
- `def unpivot(self, on: List[String] = List(), index: List[String] = List(), *, variable_name: String = "variable", value_name: String = "value") -> Self`
  Wide to long: one row per (input row, `on` column), with the same output and errors as DataFrame.unpivot. `on` defaults to every non-index column. Filters and slices above it stay above it.
- `def fill_null(self, *, strategy: String, limit: Optional[Int] = None, subset: List[String] = List()) -> Self`
  Fill nulls by strategy over the whole input; see DataFrame.fill_null.
- `def fill_null(self, value: Expr, subset: Expr) -> Self`
  Fill nulls in the columns a selector (or `col`) names, resolved against this plan's schema while the plan is built. A selector matching nothing changes nothing.
- `def fill_null(self, value: Expr, subset: List[String] = List()) -> Self`
  Fill nulls with a scalar value, choosing columns from this plan's schema: a with_columns of `col(c).fill_null(value)` for each selected column. Unknown subset names raise here, while the plan is built.
- `def fill_null(self, value: String, subset: Expr) -> Self`
  Fill nulls in the selected string columns with a string.
- `def fill_null(self, value: String, subset: List[String] = List()) -> Self`
  Fill nulls in string columns with a string; see the Expr overload.
- `def map_batches(self, function: def(DataFrame) raises thin -> DataFrame) -> Self`
  `map_batches` whose result has this plan's columns.
- `def map_batches(self, function: def(DataFrame) raises thin -> DataFrame, schema: Schema) -> Self`
  Call a Mojo function on the whole frame: `def(DataFrame) raises -> DataFrame`.
- `def upsample(self, time_column: String, *, every: String, group_by: List[String] = List(), maintain_order: Bool = False) -> Self`
  Insert rows for missing time steps; see DataFrame.upsample. The arguments are checked against this plan's schema here; the rows' order is checked when it runs. Filters above it stay above it.
- `def upsample(self, time_column: String, *, every: String, group_by: String, maintain_order: Bool = False) -> Self`
- `def fill_nan(self, value: Expr) -> Self`
  Replace NaNs in floating columns; see DataFrame.fill_nan.
- `def fill_nan(self, value: Float64) -> Self`
  Replace floating NaNs with a numeric scalar, preserving column dtypes.
- `def drop_nans(self, subset: List[String] = List()) -> Self`
  Remove NaN rows, retaining nulls; see DataFrame.drop_nans.
- `def drop_nulls(self, subset: List[String] = List()) -> Self`
  Keep rows with no null in subset (default: every column), using each column's `is_not_null` predicate.
- `def null_count(self) -> Self`
  One row holding each column's null count as Int64, as DataFrame.null_count: a select of `col(c).null_count()` per column.
- `def n_unique(self, subset: List[String] = List()) -> Self`
  One row, one Int64 column "n_unique": the number of distinct rows on subset (default: every column), the value DataFrame.n_unique returns. Built as the subset's unique rows counted.
- `def is_duplicated(self, subset: List[String] = List()) -> Self`
  One Boolean column "is_duplicated", true for every row whose key on subset (default: every column) occurs more than once: the Series DataFrame.is_duplicated returns, as a frame.
- `def is_unique(self, subset: List[String] = List()) -> Self`
  One Boolean column "is_unique", true for every row whose key on subset (default: every column) occurs exactly once: the Series DataFrame.is_unique returns, as a frame.
- `def group_by_dynamic(self, index_column: String, every: String, period: Optional[String] = None, offset: Optional[String] = None, closed: String = "left", label: String = "left", *, group_by: NoneType) -> LazyTimeGroupBy`
- `def group_by_dynamic(self, index_column: String, every: String, period: Optional[String] = None, offset: Optional[String] = None, closed: String = "left", label: String = "left", *, group_by: String) -> LazyTimeGroupBy`
- `def group_by_dynamic(self, index_column: String, every: String, period: Optional[String] = None, offset: Optional[String] = None, closed: String = "left", label: String = "left", group_by: List[String] = List()) -> LazyTimeGroupBy`
  Group rows into calendar-aligned, possibly overlapping windows of the index column; see DataFrame.group_by_dynamic.
- `def rolling(self, index_column: String, period: String, offset: Optional[String] = None, closed: String = "right", *, group_by: NoneType) -> LazyTimeGroupBy`
- `def rolling(self, index_column: String, period: String, offset: Optional[String] = None, closed: String = "right", *, group_by: String) -> LazyTimeGroupBy`
- `def rolling(self, index_column: String, period: String, offset: Optional[String] = None, closed: String = "right", group_by: List[String] = List()) -> LazyTimeGroupBy`
  Aggregate a duration window ending at each row's index value; see DataFrame.rolling.
- `def join_asof(self, other: Self, on: String = "", *, left_on: String = "", right_on: String = "", by: List[String] = List(), by_left: List[String] = List(), by_right: List[String] = List(), strategy: String = "backward", tolerance: Float64, suffix: String = "_right", allow_exact_matches: Bool = True) -> Self`
- `def join_asof(self, other: Self, on: String = "", *, left_on: String = "", right_on: String = "", by: List[String] = List(), by_left: List[String] = List(), by_right: List[String] = List(), strategy: String = "backward", tolerance: Int, suffix: String = "_right", allow_exact_matches: Bool = True) -> Self`
- `def join_asof(self, other: Self, on: String = "", *, left_on: String = "", right_on: String = "", by: List[String] = List(), by_left: List[String] = List(), by_right: List[String] = List(), strategy: String = "backward", tolerance: Optional[AnyValue] = None, suffix: String = "_right", allow_exact_matches: Bool = True) -> Self`
  As-of join, sorting unsorted sides at execution; see DataFrame.join_asof.
- `def join_asof(self, other: Self, on: String = "", *, left_on: String = "", right_on: String = "", by: NoneType, by_left: List[String] = List(), by_right: List[String] = List(), strategy: String = "backward", tolerance: Float64, suffix: String = "_right", allow_exact_matches: Bool = True) -> Self`
- `def join_asof(self, other: Self, on: String = "", *, left_on: String = "", right_on: String = "", by: NoneType, by_left: List[String] = List(), by_right: List[String] = List(), strategy: String = "backward", tolerance: Int, suffix: String = "_right", allow_exact_matches: Bool = True) -> Self`
- `def join_asof(self, other: Self, on: String = "", *, left_on: String = "", right_on: String = "", by: NoneType, by_left: List[String] = List(), by_right: List[String] = List(), strategy: String = "backward", tolerance: Optional[AnyValue] = None, suffix: String = "_right", allow_exact_matches: Bool = True) -> Self`
- `def join_asof(self, other: Self, on: String = "", *, left_on: String = "", right_on: String = "", by: String, by_left: List[String] = List(), by_right: List[String] = List(), strategy: String = "backward", tolerance: Float64, suffix: String = "_right", allow_exact_matches: Bool = True) -> Self`
- `def join_asof(self, other: Self, on: String = "", *, left_on: String = "", right_on: String = "", by: String, by_left: List[String] = List(), by_right: List[String] = List(), strategy: String = "backward", tolerance: Int, suffix: String = "_right", allow_exact_matches: Bool = True) -> Self`
- `def join_asof(self, other: Self, on: String = "", *, left_on: String = "", right_on: String = "", by: String, by_left: List[String] = List(), by_right: List[String] = List(), strategy: String = "backward", tolerance: Optional[AnyValue] = None, suffix: String = "_right", allow_exact_matches: Bool = True) -> Self`
- `def join(self, other: Self, *, how: String, suffix: String = "_right") -> Self`
  Cross join: every row of this plan paired with every row of `other`, in an unspecified order; see DataFrame.join(right, how="cross").
- `def join(self, other: Self, *, left_on: List[Expr], right_on: List[Expr], how: String = "inner", suffix: String = "_right", coalesce: Bool = True, validate: String = "m:m") -> Self`
  Join on key expressions: left_on[i], computed over this plan's rows, matches right_on[i], computed over `other`'s. Each key is computed once per side, as a hidden column the output drops, so the output has the inputs' columns and not the computed keys. When any key is more than a plain column, both sides' columns are all kept (coalesce does not apply: a computed key has no input column to fill); keys that are all plain columns join as the key-name overload does.
- `def join(self, other: Self, *, left_on: List[String], right_on: List[String], how: String = "inner", suffix: String = "_right", coalesce: Bool = True, validate: String = "m:m") -> Self`
  Join with another lazy plan on paired keys: left_on[i] matches right_on[i], as in DataFrame.join. Projection and predicate pushdown see both key lists, so each input reads only its own keys and the columns used above the join. `validate` ("m:m", "1:m", "m:1" or "1:1") checks keys are unique as DataFrame.join does; an unknown name raises when the plan runs.
- `def join(self, other: Self, on: List[String], how: String = "inner", suffix: String = "_right", coalesce: Bool = True, validate: String = "m:m") -> Self`
  Join with another lazy plan on keys named alike on both sides; see DataFrame.join.
- `def join(self, other: Self, on: String, how: String = "inner", suffix: String = "_right", coalesce: Bool = True, validate: String = "m:m") -> Self`
- `def join_where(self, other: Self, predicates: List[Expr], suffix: String = "_right") -> Self`
  Inner join on arbitrary predicates over both inputs' columns, as `events.join_where(sessions, [col("ts") >= col("start"), col("ts") < col("end")])`: every pair of a left and a right row for which all predicates hold. Predicates name right columns as the output does: a right name the left side also has carries `suffix`. The output is every left column, then every right column, in an unspecified row order.
- `def sink_parquet(self, file: String, *, compression: String = "zstd", row_group_size: Int = Int(1000000), batch_size: Int = Int(65536), optimize: Bool = True)`
  Execute the query into an atomic Parquet output, rows in the query's order.
- `def sink_csv(self, path: String, *, has_header: Bool = True, separator: String = ",", quote_style: String = "necessary", null_value: String = "", line_terminator: String = "\n", buffer_size: Int = Int(65536), batch_size: Int = Int(65536), optimize: Bool = True)`
  Execute the query into CSV in the query's row order, publishing after successful close.
- `def collect(self, *, optimize: Bool = True, streaming: Bool = True, batch_size: Int = Int(65536), engine: String = "auto") -> DataFrame`
  Optimize (unless disabled) and execute the plan.
- `def collect[B: AcceleratorBackend](self, *, accelerator: B, engine: String = "accel", optimize: Bool = True, streaming: Bool = True, batch_size: Int = Int(65536)) -> DataFrame`
  Execute with an explicit optional runtime and its placement policy.
- `def profile(self, *, optimize: Bool = True, streaming: Bool = True, batch_size: Int = Int(65536), engine: String = "auto") -> Tuple[DataFrame, DataFrame]`
  Collect, and report what each plan node did (#439).
- `def profile[B: AcceleratorBackend](self, *, accelerator: B, engine: String = "accel", optimize: Bool = True, streaming: Bool = True, batch_size: Int = Int(65536)) -> Tuple[DataFrame, DataFrame]`
  Execute with a provider and report its observed execution regions.
- `def explain(self, *, optimize: Bool = True, streaming: Bool = True, batch_size: Int = Int(65536), engine: String = "cpu", format: String = "plain") -> String`
  The (optimized) plan, one operator per line, root first. With `engine="auto"` (what `collect` uses), an `ENGINE` line comes first, then where each pipeline runs and why.
- `def explain[B: AcceleratorBackend](self, *, accelerator: B, engine: String = "accel", optimize: Bool = True, streaming: Bool = True, batch_size: Int = Int(65536)) -> String`
  Describe provider capability without submitting device work.
- `def fetch(self, n: Int = Int(5), *, engine: String = "auto") -> DataFrame`
  Collect only the first n rows of the result.
- `def fetch[B: AcceleratorBackend](self, n: Int = Int(5), *, accelerator: B, engine: String = "accel") -> DataFrame`
  Collect the first n rows using an explicit provider.
- `def collect_schema(self) -> Schema`
  Output names and dtypes, computed without reading rows: every scan yields zero rows, then the plan runs as usual, so binding validates each expression exactly as collect would.
- `def schema(self) -> Schema`
  Output names and dtypes, computed without reading rows; see collect_schema.
- `def columns(self) -> List[String]`
  Output names, computed without reading rows; see collect_schema.
- `def lazy(self) -> Self`
  This query, so code can call lazy() on a DataFrame or a LazyFrame.
- `def pipe[R: Copyable & Deinitable](self, function: def(Self) raises thin -> R) -> R`
  Call `function` on this query and return its result.

## `LazyGroupBy`

A pending lazy grouping; finish it with agg, len or a reduction of every other column such as sum.

- `def head(self, n: Int = Int(5)) -> LazyFrame`
  First n rows of each group, retaining the original column schema.
- `def tail(self, n: Int = Int(5)) -> LazyFrame`
  Last n rows of each group, retaining the original column schema.
- `def map_groups(self, function: def(DataFrame) raises thin -> DataFrame) -> LazyFrame`
  `map_groups` whose results have the input's columns.
- `def map_groups(self, function: def(DataFrame) raises thin -> DataFrame, schema: Schema) -> LazyFrame`
  Call a Mojo function on each group's rows: `def(DataFrame) raises -> DataFrame`, the results stacked in order of the groups' first rows.
- `def agg(self, *exprs: Expr) -> LazyFrame`
  `agg` with the aggregations as separate arguments.
- `def agg(self, expr: Expr) -> LazyFrame`
- `def agg(self, exprs: List[Expr]) -> LazyFrame`
  One row per group: the keys, then the aggregations; see GroupBy.agg.
- `def len(self, name: String = "len") -> LazyFrame`
  Rows per group as Int64, rows with nulls included; see GroupBy.len.
- `def sum(self) -> LazyFrame`
  Each other column's sum per group; see GroupBy.sum.
- `def mean(self) -> LazyFrame`
  Each other column's mean per group; see GroupBy.mean.
- `def min(self) -> LazyFrame`
  Each other column's minimum per group; see GroupBy.min.
- `def max(self) -> LazyFrame`
  Each other column's maximum per group; see GroupBy.max.
- `def median(self) -> LazyFrame`
  Each other column's median per group; see GroupBy.median.
- `def first(self) -> LazyFrame`
  Each other column's first value per group; see GroupBy.first.
- `def last(self) -> LazyFrame`
  Each other column's last value per group; see GroupBy.last.
- `def n_unique(self) -> LazyFrame`
  Each other column's distinct values per group; see GroupBy.n_unique.
- `def quantile(self, quantile: Float64, interpolation: String = "nearest") -> LazyFrame`
  Each other column's quantile per group; see GroupBy.quantile.

## `LazyGroupingSets`

A pending `group_by_rollup`, `group_by_cube` or `group_by_grouping_sets`; finish it with agg.

- `def agg(self, *exprs: Expr) -> LazyFrame`
  `agg` with the aggregations as separate arguments.
- `def agg(self, expr: Expr) -> LazyFrame`
- `def agg(self, exprs: List[Expr]) -> LazyFrame`
  The rows of every grouping set, in set order: the keys (every key any set names, in order of first appearance), then the aggregations. A key a set does not group by is null in that set's rows, and `grouping` / `grouping_id` in `exprs` tell those subtotal nulls from null key values. Within a set the aggregations act as in `group_by(set).agg(exprs)`; the empty set gives one row, over the whole input, even when it has no rows. Row order is unspecified unless the result is sorted.

## `LazyTimeGroupBy`

A pending lazy `group_by_dynamic` or `rolling`; finish it with agg.

- `def agg(self, *exprs: Expr, *, batch_size: Int = Int(1024)) -> LazyFrame`
  `agg` with the aggregations as separate arguments.
- `def agg(self, expr: Expr, *, batch_size: Int = Int(1024)) -> LazyFrame`
- `def agg(self, exprs: List[Expr], *, batch_size: Int = Int(1024)) -> LazyFrame`
  One row per window: the `group_by` keys, the index column (the window's label) and the aggregations; see TimeGroupBy.agg.

## `len`

Number of input rows, including nulls, as an Int64 aggregate.

```mojo
def len() -> Expr
```

## `list`

One list per row holding each expression's value as one element, in order, named after the first expression. Unlike concat_list, a list value is not spliced in: it becomes one element, so list inputs give a list of lists. A null value is a null element, so no row is null. Element types widen to one common type, as in concat_list.

```mojo
def list(*exprs: Expr) -> Expr
```

```mojo
def list(*names: String) -> Expr
```

```mojo
def list(exprs: List[Expr]) -> Expr
```

## `list_cosine_similarity`

The cosine similarity of array_cosine_similarity over lists, as list_inner_product; empty lists give null.

```mojo
def list_cosine_similarity(left: Expr, right: Expr) -> Expr
```

## `list_distance`

The Euclidean distance of array_distance over lists, as list_inner_product; empty lists give 0.

```mojo
def list_distance(left: Expr, right: Expr) -> Expr
```

## `list_inner_product`

The inner product of array_inner_product over lists (or arrays) of any numeric elements: integer and decimal elements are computed as Float64. The two lists of a row must be equally long or it raises; empty lists give 0.

```mojo
def list_inner_product(left: Expr, right: Expr) -> Expr
```

## `ListColumn`

A window onto shared list offsets, validity, and one child series.

- `def __init__(out self, var offsets: List[Int64], var child: Series, var bits: List[UInt8] = List())`
  Adopt offsets (one more than the rows), a child, and an optional prepacked validity bitmap. Offsets must not decrease and must stay within the child.
- `def from_lists(rows: List[Series], inner: DataType, valid: List[Bool] = List()) -> Self`
  Build from one series per row (an empty series for an empty list; `valid[i] == False` makes row i null).
- `def __len__(self) -> Int`
- `def dtype(self) -> DataType`
- `def child(self) -> Series`
  The whole child series (shared, O(1)).
- `def is_null(self, i: Int) -> Bool`
- `def null_count(self) -> Int`
- `def element_count(self, i: Int) -> Int`
  Logical elements in row i (0 for null rows).
- `def row(self, i: Int) -> Series`
  Row i's elements as a series (empty for an empty or null row).
- `def slice(self, offset: Int, length: Int) -> Self`
- `def take(self, indices: List[Int]) -> Self`
  Rows by index; gathers the child rows each list refers to.
- `def take_or_null(self, indices: List[Int]) -> Self`
  Like take, but a negative index yields a null row.
- `def equals(self, other: Self) -> Bool`
- `def lengths(self) -> List[Int64]`
  Elements per row; null rows count 0 (pair with the validity).
- `def validity(self) -> List[Bool]`
- `def unsafe_validity(self) -> Int`
  Address of the validity bitmap, 0 when every row is valid.

## `ListNamespace`

Expressions on list columns. A null list gives a null result.

- `def len(self) -> Expr`
  Elements per list, as Int64.
- `def get(self, index: Int) -> Expr`
  Element at index (negative counts from the end); null when out of range.
- `def first(self) -> Expr`
- `def last(self) -> Expr`
- `def contains(self, item: Expr) -> Expr`
  Whether each list holds the row's value of item, for any element type; a null item matches a null element. Numbers of different types compare by value; a bare literal takes the element type.
- `def contains(self, value: Bool) -> Expr`
  Whether a Bool list holds the value.
- `def contains(self, value: Float64) -> Expr`
  Whether a float list holds the value.
- `def contains(self, value: Int) -> Expr`
  Whether a numeric list holds the value; the bare literal takes the element type.
- `def contains(self, value: Int64) -> Expr`
  Whether an integer list holds the value.
- `def contains(self, value: String) -> Expr`
  Whether a string list holds the value.
- `def join(self, separator: String, ignore_nulls: Bool = True) -> Expr`
  Join a string list's elements, skipping null elements; with ignore_nulls=False a null element makes the row null.
- `def sum(self) -> Expr`
- `def min(self) -> Expr`
- `def max(self) -> Expr`
- `def mean(self) -> Expr`
- `def median(self) -> Expr`
  The median of each list's valid elements as Float64 (Float32 for Float32 elements); null when there are none.
- `def std(self, ddof: Int = Int(1)) -> Expr`
  The standard deviation of each list's valid elements as Float64; null when there are no more than ddof of them.
- `def var(self, ddof: Int = Int(1)) -> Expr`
  The variance of each list's valid elements as Float64; null when there are no more than ddof of them.
- `def any(self) -> Expr`
  Whether any valid element of a Bool list is true (false for an empty list).
- `def all(self) -> Expr`
  Whether every valid element of a Bool list is true (true for an empty list).
- `def arg_min(self) -> Expr`
  The position of each list's smallest valid element (the first on ties) as UInt32; null when there is none.
- `def arg_max(self) -> Expr`
  The position of each list's largest valid element (the first on ties; a number before NaN) as UInt32; null when there is none.
- `def count_matches(self, item: Expr) -> Expr`
  How many elements of each list equal the row's value of item, as UInt32; a null item counts null elements.
- `def count_matches(self, value: String) -> Expr`
- `def eval(self, expr: Expr) -> Expr`
  Evaluate expr over each list's elements, named by `element()`, giving a list per row. An aggregation gives a one-element list; a window (rank, cum_sum, shift, ...) runs within each list.
- `def filter(self, predicate: Expr) -> Expr`
  The elements of each list for which predicate, written with `element()`, is true.
- `def agg(self, expr: Expr) -> Expr`
  Like eval, but an aggregation gives its value itself rather than a one-element list.
- `def to_struct(self, fields: List[String]) -> Expr`
  A struct with one field per name holding each list's element at that position; null where the list is shorter, and a null struct for a null list.
- `def to_array(self, width: Int) -> Expr`
  Each list as an array of `width` elements: the same values with the width fixed by the type. A valid list of another length raises; a null list stays null.
- `def explode(self, *, empty_as_null: Bool = False, keep_nulls: Bool = True) -> Expr`
  One row per element; see Expr.explode.
- `def set_union(self, other: Expr) -> Expr`
  The distinct elements of each list and other's list in the same row: this list's in order, then other's that it lacks. A null list on either side gives null; a null element is one value.
- `def set_intersection(self, other: Expr) -> Expr`
  The distinct elements of each list that other's list also holds, in this list's order.
- `def set_difference(self, other: Expr) -> Expr`
  The distinct elements of each list that other's list lacks, in this list's order.
- `def set_symmetric_difference(self, other: Expr) -> Expr`
  The distinct elements in exactly one of the two lists: this list's first, then other's.
- `def unique(self, maintain_order: Bool = False) -> Expr`
  The distinct elements of each list, one null at most. The order is unspecified unless maintain_order, which keeps each value's first position.
- `def n_unique(self) -> Expr`
  Distinct elements per list as Int64, a null element counting as one value.
- `def sort(self, descending: Bool = False, nulls_last: Bool = False) -> Expr`
  Sort each list's elements. NaN is the largest value; nulls go first unless nulls_last.
- `def reverse(self) -> Expr`
  Each list's elements in reverse order.
- `def slice(self, offset: Int, length: Int = Int(-1)) -> Expr`
  The elements from offset (negative counts from the end) for length elements, or to the end when length is -1. Ranges past either end are cut short.
- `def head(self, n: Int = Int(5)) -> Expr`
  The first n elements of each list.
- `def tail(self, n: Int = Int(5)) -> Expr`
  The last n elements of each list.
- `def gather(self, indices: List[Int], null_on_oob: Bool = False) -> Expr`
  The elements at the given positions of each list (negative counts from the end). A position outside a list raises, or gives a null element with null_on_oob.
- `def gather_every(self, n: Int, offset: Int = Int(0)) -> Expr`
  Every nth element of each list, starting at position offset.
- `def item(self, *, allow_empty: Bool = False) -> Expr`
  The one element of each list. A list with more elements raises, as does an empty one unless `allow_empty` (then null).
- `def sample(self, n: Optional[Int] = None, *, fraction: Optional[Float64] = None, with_replacement: Bool = False, shuffle: Bool = False, seed: Optional[Int] = None) -> Expr`
  A random sample of each list: `n` elements, or `fraction` of the list's length (rounded down), or one when neither is given. Elements keep their order unless `shuffle`. Without replacement a list shorter than the sample raises. With a seed the result repeats; each row draws from its own stream.
- `def drop_nulls(self) -> Expr`
  Each list without its null elements.
- `def shift(self, n: Int = Int(1)) -> Expr`
  Move each list's elements n positions later (earlier when n is negative); vacated positions are null.
- `def diff(self, n: Int = Int(1)) -> Expr`
  Each element minus the one n positions earlier in its list (later when n is negative); null where there is none. Unsigned elements give the signed type of twice the width (Int64 for UInt64).
- `def concat(self, other: Expr) -> Expr`
  Each list followed by other's list in the same row. A non-list other adds its value as one element; a null list gives null.
- `def concat(self, other: List[Expr]) -> Expr`
  Each list followed by every expression's value, in order.

## `lit`

A typed scalar literal; it keeps its type, and mixed numeric operands promote as described in docs/dev/expressions.md.

```mojo
def lit(value: AnyValue) -> Expr
```

```mojo
def lit(value: Bool) -> Expr
```

```mojo
def lit(value: Float16) -> Expr
```

```mojo
def lit(value: Float32) -> Expr
```

```mojo
def lit(value: Float64) -> Expr
```

```mojo
def lit(value: Int128) -> Expr
```

```mojo
def lit(value: Int16) -> Expr
```

```mojo
def lit(value: Int32) -> Expr
```

```mojo
def lit(value: Int64) -> Expr
```

```mojo
def lit(value: Int64, dtype: DataType) -> Expr
```

```mojo
def lit(value: Int8) -> Expr
```

```mojo
def lit(value: String) -> Expr
```

```mojo
def lit(value: UInt128) -> Expr
```

```mojo
def lit(value: UInt16) -> Expr
```

```mojo
def lit(value: UInt32) -> Expr
```

```mojo
def lit(value: UInt64) -> Expr
```

```mojo
def lit(value: UInt8) -> Expr
```

```mojo
def lit[D: DType](value: Scalar[D]) -> Expr
```

## `max`

Maximum of each named column; see Expr.max.

```mojo
def max(*columns: String) -> Expr
```

```mojo
def max(columns: List[String]) -> Expr
```

## `max_horizontal`

Greatest input in each row, at the inputs' common type. Nulls and NaN are skipped; a row with no other value is null (NaN when only NaN).

```mojo
def max_horizontal(*exprs: Expr) -> Expr
```

```mojo
def max_horizontal(*names: String) -> Expr
```

```mojo
def max_horizontal(exprs: List[Expr]) -> Expr
```

## `mean`

Mean of each named column; see Expr.mean.

```mojo
def mean(*columns: String) -> Expr
```

```mojo
def mean(columns: List[String]) -> Expr
```

## `mean_horizontal`

Mean of the inputs in each row: Float32 when their common type is Float32, otherwise Float64. With ignore_nulls the mean is over the row's non-null values, null when there are none; without it any null makes the row null.

```mojo
def mean_horizontal(*exprs: Expr, *, ignore_nulls: Bool = True) -> Expr
```

```mojo
def mean_horizontal(*names: String, *, ignore_nulls: Bool = True) -> Expr
```

```mojo
def mean_horizontal(exprs: List[Expr], ignore_nulls: Bool = True) -> Expr
```

## `median`

Median of each named column; see Expr.median.

```mojo
def median(*columns: String) -> Expr
```

```mojo
def median(columns: List[String]) -> Expr
```

## `memory_limit`

The memory limit in bytes (`Int64.max` when there is none): the last `set_memory_limit`, else `DATAFRAME_MEMORY_LIMIT`, else 80% of the memory available to the process: physical memory, or the memory limit of the control group it runs in when that is lower.

```mojo
def memory_limit() -> Int
```

## `memory_usage`

Bytes the engine holds against the memory limit: column buffers, hash table and aggregate blocks, and freed blocks kept for reuse.

```mojo
def memory_usage() -> Int
```

## `min`

Minimum of each named column; see Expr.min.

```mojo
def min(*columns: String) -> Expr
```

```mojo
def min(columns: List[String]) -> Expr
```

## `min_horizontal`

Least input in each row, at the inputs' common type. Nulls and NaN are skipped; a row with no other value is null (NaN when only NaN).

```mojo
def min_horizontal(*exprs: Expr) -> Expr
```

```mojo
def min_horizontal(*names: String) -> Expr
```

```mojo
def min_horizontal(exprs: List[Expr]) -> Expr
```

## `NamedRowIterator`

Yield each row as a name-to-value dictionary (`DataFrame.iter_rows[named=True]`). The rows are converted when the iterator is made, so a cell that cannot convert raises there.

- `def __init__(out self, frame: DataFrame)`
- `def __iter__(var self) -> Self`
- `def __next__(mut self) -> Dict[String, AnyValue]`
- `def bounds(self) -> Tuple[Int, Optional[Int]]`

## `NameNamespace`

Output name operations.

On an expression with a selector that names its outputs after the
columns it matches, the operation is applied to each matched column's
name when the selector expands. Otherwise it is applied to the
expression's current output name, an alias included:
`col("a").alias("b").name().suffix("_x")` is named "b_x". The
operations compose in the order they are written.

- `def keep(self) -> Expr`
  Name the output after the column the expression starts from, undoing aliases and earlier name operations. A selector's outputs take their columns' names again. An expression that starts from no column keeps its name.
- `def map(self, function: def(String) raises thin -> String) -> Expr`
  Name each output `function(name)`.
- `def prefix(self, prefix: String) -> Expr`
- `def suffix(self, suffix: String) -> Expr`
- `def to_lowercase(self) -> Expr`
  Lowercase each output name.
- `def to_uppercase(self) -> Expr`
  Uppercase each output name.
- `def replace(self, pattern: String, value: String, *, literal: Bool = False) -> Expr`
  Replace every match of the regex `pattern` in each output name with `value`, where `$1` or `${name}` insert a capture group; with `literal`, both are plain text.

## `new_series`

A series from values of any dtype, cast to `dtype` when given; otherwise the values' common type (integers and floats widen, as when stacking columns). All-null values without a dtype give a Null series.

```mojo
def new_series(name: String, values: List[AnyValue], dtype: Optional[DataType] = None) -> Series
```

```mojo
def new_series(var name: String, var values: List[Bool], dtype: Optional[DataType] = None) -> Series
```

```mojo
def new_series(var name: String, var values: List[Float64], dtype: Optional[DataType] = None) -> Series
```

```mojo
def new_series(var name: String, var values: List[Int64], dtype: Optional[DataType] = None) -> Series
```

```mojo
def new_series(var name: String, var values: List[String], dtype: Optional[DataType] = None) -> Series
```

## `nth`

The column at a position; negative positions count from the end.

```mojo
def nth(*indices: Int) -> Expr
```

```mojo
def nth(index: Int) -> Expr
```

## `null`

A typed null literal of a DataType; null(name) takes a dtype name.

```mojo
def null(dtype: DataType) -> Expr
```

```mojo
def null(dtype: String) -> Expr
```

## `parquet_backend_version`

The reader library's Arrow version, for diagnostics.

```mojo
def parquet_backend_version() -> String
```

## `parquet_library_candidates`

Where `read_parquet` looks for its reader library, in order.

```mojo
def parquet_library_candidates() -> List[String]
```

## `parquet_row_group_statistics`

One row per row group of `path`, without decoding any data.

```mojo
def parquet_row_group_statistics(path: String) -> DataFrame
```

## `read_csv`

Read CSV through the range-splitting scanner and typed builders.

```mojo
def read_csv(source: CsvBuffer, *, infer_schema_length: Int = Int(100), schema_overrides: Schema = Schema(), try_parse_dates: Bool = False, has_header: Bool = True, separator: String = ",", quote_char: String = "\22", comment_prefix: String = "", skip_rows: Int = Int(0), n_rows: Int = Int(-1), columns: List[String] = List(), null_values: List[String] = List(), ignore_errors: Bool = False, truncate_ragged_lines: Bool = False, encoding: String = "utf8", buffer_size: Int = Int(65536)) -> DataFrame
```

```mojo
def read_csv(source: CsvBuffer, schema: CsvSchema, *, has_header: Bool = True, separator: String = ",", quote_char: String = "\22", comment_prefix: String = "", skip_rows: Int = Int(0), n_rows: Int = Int(-1), columns: List[String] = List(), null_values: List[String] = List(), ignore_errors: Bool = False, truncate_ragged_lines: Bool = False, encoding: String = "utf8", buffer_size: Int = Int(65536)) -> DataFrame
```

```mojo
def read_csv(source: CsvBuffer, schema: Schema, *, has_header: Bool = True, separator: String = ",", quote_char: String = "\22", comment_prefix: String = "", skip_rows: Int = Int(0), n_rows: Int = Int(-1), columns: List[String] = List(), null_values: List[String] = List(), ignore_errors: Bool = False, truncate_ragged_lines: Bool = False, encoding: String = "utf8", buffer_size: Int = Int(65536)) -> DataFrame
```

```mojo
def read_csv(source: List[String], *, infer_schema_length: Int = Int(100), schema_overrides: Schema = Schema(), try_parse_dates: Bool = False, has_header: Bool = True, separator: String = ",", quote_char: String = "\22", comment_prefix: String = "", skip_rows: Int = Int(0), n_rows: Int = Int(-1), columns: List[String] = List(), null_values: List[String] = List(), ignore_errors: Bool = False, truncate_ragged_lines: Bool = False, encoding: String = "utf8", buffer_size: Int = Int(65536), glob: Bool = True, hive_partitioning: Bool = False, hive_schema: Schema = Schema(), include_file_paths: String = "", missing_columns: String = "raise", extra_columns: String = "raise", union_by_name: Bool = False) -> DataFrame
```

```mojo
def read_csv(source: List[String], schema: CsvSchema, *, has_header: Bool = True, separator: String = ",", quote_char: String = "\22", comment_prefix: String = "", skip_rows: Int = Int(0), n_rows: Int = Int(-1), columns: List[String] = List(), null_values: List[String] = List(), ignore_errors: Bool = False, truncate_ragged_lines: Bool = False, encoding: String = "utf8", buffer_size: Int = Int(65536), glob: Bool = True, hive_partitioning: Bool = False, hive_schema: Schema = Schema(), include_file_paths: String = "", missing_columns: String = "raise", extra_columns: String = "raise", union_by_name: Bool = False) -> DataFrame
```

```mojo
def read_csv(source: List[String], schema: Schema, *, has_header: Bool = True, separator: String = ",", quote_char: String = "\22", comment_prefix: String = "", skip_rows: Int = Int(0), n_rows: Int = Int(-1), columns: List[String] = List(), null_values: List[String] = List(), ignore_errors: Bool = False, truncate_ragged_lines: Bool = False, encoding: String = "utf8", buffer_size: Int = Int(65536), glob: Bool = True, hive_partitioning: Bool = False, hive_schema: Schema = Schema(), include_file_paths: String = "", missing_columns: String = "raise", extra_columns: String = "raise", union_by_name: Bool = False) -> DataFrame
```

```mojo
def read_csv(source: String, *, infer_schema_length: Int = Int(100), schema_overrides: Schema = Schema(), try_parse_dates: Bool = False, has_header: Bool = True, separator: String = ",", quote_char: String = "\22", comment_prefix: String = "", skip_rows: Int = Int(0), n_rows: Int = Int(-1), columns: List[String] = List(), null_values: List[String] = List(), ignore_errors: Bool = False, truncate_ragged_lines: Bool = False, encoding: String = "utf8", buffer_size: Int = Int(65536), glob: Bool = True, hive_partitioning: Bool = False, hive_schema: Schema = Schema(), include_file_paths: String = "", missing_columns: String = "raise", extra_columns: String = "raise", union_by_name: Bool = False) -> DataFrame
```

```mojo
def read_csv(source: String, schema: CsvSchema, *, has_header: Bool = True, separator: String = ",", quote_char: String = "\22", comment_prefix: String = "", skip_rows: Int = Int(0), n_rows: Int = Int(-1), columns: List[String] = List(), null_values: List[String] = List(), ignore_errors: Bool = False, truncate_ragged_lines: Bool = False, encoding: String = "utf8", buffer_size: Int = Int(65536), glob: Bool = True, hive_partitioning: Bool = False, hive_schema: Schema = Schema(), include_file_paths: String = "", missing_columns: String = "raise", extra_columns: String = "raise", union_by_name: Bool = False) -> DataFrame
```

```mojo
def read_csv(source: String, schema: Schema, *, has_header: Bool = True, separator: String = ",", quote_char: String = "\22", comment_prefix: String = "", skip_rows: Int = Int(0), n_rows: Int = Int(-1), columns: List[String] = List(), null_values: List[String] = List(), ignore_errors: Bool = False, truncate_ragged_lines: Bool = False, encoding: String = "utf8", buffer_size: Int = Int(65536), glob: Bool = True, hive_partitioning: Bool = False, hive_schema: Schema = Schema(), include_file_paths: String = "", missing_columns: String = "raise", extra_columns: String = "raise", union_by_name: Bool = False) -> DataFrame
```

## `read_geojson`

Read a local UTF-8 GeoJSON file eagerly.

```mojo
def read_geojson(path: String, *, geometry_name: String = "geometry", id_name: String = "feature_id") -> DataFrame
```

## `read_ipc`

Read an Arrow IPC file (Feather v2), preserving record-batch chunks.

```mojo
def read_ipc(path: String, *, columns: List[String], n_rows: Optional[Int] = None, memory_map: Bool = True) -> DataFrame
```

```mojo
def read_ipc(path: String, *, columns: Optional[List[String]] = None, n_rows: Optional[Int] = None, memory_map: Bool = True) -> DataFrame
```

## `read_ipc_schema`

Read field names/types without reading record-batch bodies.

```mojo
def read_ipc_schema(path: String, *, stream: Bool = False) -> Schema
```

## `read_ipc_stream`

Read a local IPC stream file, with the same selection rules as read_ipc.

```mojo
def read_ipc_stream(path: String, *, columns: List[String], n_rows: Optional[Int] = None, memory_map: Bool = False) -> DataFrame
```

```mojo
def read_ipc_stream(path: String, *, columns: Optional[List[String]] = None, n_rows: Optional[Int] = None, memory_map: Bool = False) -> DataFrame
```

## `read_json`

Read a JSON array of objects; retain a tape for one object at a time.

```mojo
def read_json(path: String, schema: Optional[DataType] = None, *, infer_schema_length: Int = Int(100), ignore_errors: Bool = False, batch_size: Int = Int(65536), columns: List[String] = List()) -> DataFrame
```

## `read_ndjson`

Read local newline-delimited JSON objects into typed columns.

```mojo
def read_ndjson(path: String, schema: Optional[DataType] = None, *, infer_schema_length: Int = Int(100), ignore_errors: Bool = False, batch_size: Int = Int(65536), n_rows: Int = Int(-1), columns: List[String] = List()) -> DataFrame
```

## `read_parquet`

Read a local Parquet file into a DataFrame.

```mojo
def read_parquet(source: List[String], *, columns: List[String] = List(), row_groups: Optional[List[Int]] = None, use_threads: Bool = True, glob: Bool = True, hive_partitioning: Bool = False, hive_schema: Schema = Schema(), include_file_paths: String = "", missing_columns: String = "raise", extra_columns: String = "raise", union_by_name: Bool = False) -> DataFrame
```

```mojo
def read_parquet(source: String, *, columns: List[String] = List(), row_groups: Optional[List[Int]] = None, use_threads: Bool = True, glob: Bool = True, hive_partitioning: Bool = False, hive_schema: Schema = Schema(), include_file_paths: String = "", missing_columns: String = "raise", extra_columns: String = "raise", union_by_name: Bool = False) -> DataFrame
```

## `read_shapefile`

Read SHP/DBF with optional validated SHX and verbatim WKT PRJ.

```mojo
def read_shapefile(path: String, *, geometry_name: String = "geometry", encoding: String = "utf-8") -> DataFrame
```

## `rolling_corr`

Pearson correlation of the (a, b) pairs in the current row's window and the window_size - 1 rows before it, named after a.

```mojo
def rolling_corr(a: Expr, b: Expr, *, window_size: Int, min_samples: Int = Int(-1)) -> Expr
```

```mojo
def rolling_corr(a: String, b: String, *, window_size: Int, min_samples: Int = Int(-1)) -> Expr
```

## `rolling_cov`

Covariance of the (a, b) pairs in each row's window (see rolling_corr): the sum of the pairs' products of deviations over pairs - ddof. Fewer than min_samples pairs, or none, give null.

```mojo
def rolling_cov(a: Expr, b: Expr, *, window_size: Int, min_samples: Int = Int(-1), ddof: Int = Int(1)) -> Expr
```

```mojo
def rolling_cov(a: String, b: String, *, window_size: Int, min_samples: Int = Int(-1), ddof: Int = Int(1)) -> Expr
```

## `RowIterator`

Yield owned row views without converting unvisited cells.

- `def __init__(out self, frame: DataFrame)`
- `def __iter__(var self) -> Self`
- `def __next__(mut self) -> RowView`
- `def bounds(self) -> Tuple[Int, Optional[Int]]`

## `RowView`

An owned row reference; cells convert to AnyValue when accessed.

- `def __getitem__(self, index: Int) -> AnyValue`
  Read a cell in schema order; reject an out-of-range index.
- `def __getitem__(self, name: String) -> AnyValue`
  Read a cell by column name.
- `def __len__(self) -> Int`
- `def to_list(self) -> List[AnyValue]`
  Materialize this row in schema order, propagating conversion errors.
- `def to_dict(self) -> Dict[String, AnyValue]`
  Materialize this row as a name-to-value dictionary.

## `scan_csv`

Lazily read a CSV file with an inferred schema. Nothing is read until collect; projection and head() are pushed into the reader.

```mojo
def scan_csv(source: List[String], *, has_header: Bool = True, separator: String = ",", quote_char: String = "\22", comment_prefix: String = "", skip_rows: Int = Int(0), null_values: List[String] = List(), ignore_errors: Bool = False, truncate_ragged_lines: Bool = False, encoding: String = "utf8", infer_schema_length: Int = Int(100), schema_overrides: Schema = Schema(), try_parse_dates: Bool = False, glob: Bool = True, hive_partitioning: Bool = False, hive_schema: Schema = Schema(), include_file_paths: String = "", missing_columns: String = "raise", extra_columns: String = "raise", union_by_name: Bool = False) -> LazyFrame
```

```mojo
def scan_csv(source: List[String], schema: CsvSchema, *, has_header: Bool = True, separator: String = ",", quote_char: String = "\22", comment_prefix: String = "", skip_rows: Int = Int(0), null_values: List[String] = List(), ignore_errors: Bool = False, truncate_ragged_lines: Bool = False, encoding: String = "utf8", glob: Bool = True, hive_partitioning: Bool = False, hive_schema: Schema = Schema(), include_file_paths: String = "", missing_columns: String = "raise", extra_columns: String = "raise", union_by_name: Bool = False) -> LazyFrame
```

```mojo
def scan_csv(source: String, *, has_header: Bool = True, separator: String = ",", quote_char: String = "\22", comment_prefix: String = "", skip_rows: Int = Int(0), null_values: List[String] = List(), ignore_errors: Bool = False, truncate_ragged_lines: Bool = False, encoding: String = "utf8", infer_schema_length: Int = Int(100), schema_overrides: Schema = Schema(), try_parse_dates: Bool = False, glob: Bool = True, hive_partitioning: Bool = False, hive_schema: Schema = Schema(), include_file_paths: String = "", missing_columns: String = "raise", extra_columns: String = "raise", union_by_name: Bool = False) -> LazyFrame
```

```mojo
def scan_csv(source: String, schema: CsvSchema, *, has_header: Bool = True, separator: String = ",", quote_char: String = "\22", comment_prefix: String = "", skip_rows: Int = Int(0), null_values: List[String] = List(), ignore_errors: Bool = False, truncate_ragged_lines: Bool = False, encoding: String = "utf8", glob: Bool = True, hive_partitioning: Bool = False, hive_schema: Schema = Schema(), include_file_paths: String = "", missing_columns: String = "raise", extra_columns: String = "raise", union_by_name: Bool = False) -> LazyFrame
```

## `scan_ipc`

Lazily scan an IPC/Feather v2 file in record batches.

```mojo
def scan_ipc(path: String, *, memory_map: Bool = True) -> LazyFrame
```

## `scan_ndjson`

Defer NDJSON reading until collection or sampled schema discovery.

```mojo
def scan_ndjson(path: String, schema: Optional[DataType] = None, *, infer_schema_length: Int = Int(100), ignore_errors: Bool = False) -> LazyFrame
```

## `scan_parquet`

Lazily read a Parquet file. Nothing is read until collect; projection is pushed into the reader, and a filter directly above the scan decodes only the row groups whose footer statistics can hold a match.

```mojo
def scan_parquet(source: List[String], *, glob: Bool = True, hive_partitioning: Bool = False, hive_schema: Schema = Schema(), include_file_paths: String = "", missing_columns: String = "raise", extra_columns: String = "raise", union_by_name: Bool = False) -> LazyFrame
```

```mojo
def scan_parquet(source: String, *, glob: Bool = True, hive_partitioning: Bool = False, hive_schema: Schema = Schema(), include_file_paths: String = "", missing_columns: String = "raise", extra_columns: String = "raise", union_by_name: Bool = False) -> LazyFrame
```

## `Schema`

An ordered mapping from column name to `DataType`.

Build one from a dictionary literal (`Schema({"a": dtypes.Int64})`, or
dtype names: `Schema({"a": "int32"})`), a `Dict[String, DataType]`, a
`Dict[String, String]`, a list of `Field`s or of (name, dtype) tuples,
or parallel name and dtype lists. As with a Python
dictionary, a repeated name keeps its first position and its last
dtype. Two schemas are equal when they hold the same names in the same
order with equal dtypes; categoricals (not enums) are equal whatever
labels their data holds, as their dtype names are.

- `def __init__(out self)`
  An empty schema.
- `def __init__(out self, fields: List[Field])`
  A schema from fields in order.
- `def __init__(out self, mapping: Dict[String, DataType])`
  A schema from a dictionary, in insertion order.
- `def __init__(out self, mapping: Dict[String, String])`
  A schema from dtype names (as `cast` takes them), in insertion order; raises for an unknown dtype name.
- `def __init__(out self, names: List[String], dtypes: List[DataType])`
  A schema from names and dtypes at the same positions.
- `def __init__(out self, pairs: List[Tuple[String, DataType]])`
  A schema from (name, dtype) pairs in order.
- `def __init__(out self, var keys: List[String], var values: List[DataType], __dict_literal__: NoneType)`
  A schema from a dictionary literal of names to dtypes.
- `def __init__(out self, var keys: List[String], var values: List[String], __dict_literal__: NoneType)`
  A schema from a dictionary literal of names to dtype names: `Schema({"a": "int32"})`.
- `def __bool__(self) -> Bool`
  Whether the schema has any columns.
- `def __getitem__(self, name: String) -> DataType`
  The dtype of column `name`; raises when there is none.
- `def __eq__(self, other: Self) -> Bool`
- `def __contains__(self, name: String) -> Bool`
- `def names(self) -> List[String]`
  The column names, in order.
- `def dtypes(self) -> List[DataType]`
  The column dtypes, in order.
- `def keys(self) -> List[String]`
  The column names, in order (as `names`).
- `def values(self) -> List[DataType]`
  The column dtypes, in order (as `dtypes`).
- `def items(self) -> List[Field]`
  Each column's name and dtype, in order.
- `def len(self) -> Int`
  The number of columns.
- `def __len__(self) -> Int`
- `def get(self, name: String) -> Optional[DataType]`
  The dtype of column `name`, or None when there is none.
- `def __iter__(self) -> SchemaIterator`
  Iterate over the names, as a dictionary does.
- `def write_to(self, mut writer: T)`
- `def to_arrow(self) -> ArrowSchema`
  This schema as an Arrow C Data Interface struct schema (format `+s`, one child per column), as `export_arrow` describes a frame. The caller owns the result and must call its `release` once.
- `def from_arrow(mut schema: ArrowSchema) -> Self`
  The schema an Arrow struct schema (format `+s`, as `to_arrow` and `export_arrow` write) describes. `schema` is released, even on errors.

## `Series`

A named column of one supported dtype, plus expression-backed methods.

- `def __init__(out self, var name: String, column: Column[Bool])`
  Pack a byte-per-value Boolean column into bits.
- `def __init__(out self, var name: String, column: Column[String])`
  Convert list-backed strings to the contiguous UTF-8 layout.
- `def __init__(out self, var name: String, var column: BoolColumn)`
- `def __init__(out self, var name: String, var column: ListColumn)`
- `def __init__(out self, var name: String, var column: StringColumn)`
- `def __init__(out self, var name: String, var column: StructColumn)`
- `def __init__(out self, var name: String, var storage: Storage, dtype: DataType, metadata: Optional[ArcPointer[List[UInt8]]] = None)`
- `def __init__[D: DType](out self, var name: String, var column: Column[Scalar[D]])`
- `def __getitem__(self, index: Int) -> AnyValue`
  One cell; raises when out of bounds. Negative indices count from the end.
- `def __neg__(self) -> Self`
- `def __invert__(self) -> Self`
- `def __lt__(self, other: Expr) -> Self`
- `def __lt__(self, other: Self) -> Self`
- `def __le__(self, other: Expr) -> Self`
- `def __le__(self, other: Self) -> Self`
- `def __gt__(self, other: Expr) -> Self`
- `def __gt__(self, other: Self) -> Self`
- `def __ge__(self, other: Expr) -> Self`
- `def __ge__(self, other: Self) -> Self`
- `def __add__(self, other: Expr) -> Self`
- `def __add__(self, other: Self) -> Self`
- `def __sub__(self, other: Expr) -> Self`
- `def __sub__(self, other: Self) -> Self`
- `def __mul__(self, other: Expr) -> Self`
- `def __mul__(self, other: Self) -> Self`
- `def __truediv__(self, other: Expr) -> Self`
- `def __truediv__(self, other: Self) -> Self`
- `def __floordiv__(self, other: Expr) -> Self`
- `def __floordiv__(self, other: Self) -> Self`
- `def __mod__(self, other: Expr) -> Self`
- `def __mod__(self, other: Self) -> Self`
- `def __pow__(self, other: Expr) -> Self`
- `def __pow__(self, other: Self) -> Self`
- `def __lshift__(self, other: Expr) -> Self`
  `shift_left(other)`.
- `def __lshift__(self, other: Self) -> Self`
  `shift_left(other)`, rows paired by position.
- `def __rshift__(self, other: Expr) -> Self`
  `shift_right(other)`.
- `def __rshift__(self, other: Self) -> Self`
  `shift_right(other)`, rows paired by position.
- `def __and__(self, other: Expr) -> Self`
  See `Expr.__and__`: Kleene AND of Booleans, bitwise AND of integers; `other` is a value or an expression over this series' name.
- `def __and__(self, other: Self) -> Self`
- `def __or__(self, other: Expr) -> Self`
  See `Expr.__or__`.
- `def __or__(self, other: Self) -> Self`
- `def __xor__(self, other: Expr) -> Self`
  See `Expr.__xor__`.
- `def __xor__(self, other: Self) -> Self`
- `def __radd__(self, other: Float64) -> Self`
- `def __radd__(self, other: Int) -> Self`
- `def __rsub__(self, other: Float64) -> Self`
- `def __rsub__(self, other: Int) -> Self`
- `def __rmul__(self, other: Float64) -> Self`
- `def __rmul__(self, other: Int) -> Self`
- `def __rtruediv__(self, other: Float64) -> Self`
- `def __rtruediv__(self, other: Int) -> Self`
- `def __rfloordiv__(self, other: Float64) -> Self`
- `def __rfloordiv__(self, other: Int) -> Self`
- `def is_chunked(self) -> Bool`
- `def is_constant(self) -> Bool`
  Whether every row holds one value, or every row is null, kept as that one value rather than written to every row (a scalar spread over a frame's rows). Its values are written out the first time a reader needs them in memory, once; operations that only need the value (slices, gathers, filters, arithmetic with it, concatenation with the same value) keep it a constant.
- `def n_chunks(self) -> Int`
  Number of physical Arrow arrays backing this series.
- `def chunks(self) -> List[Self]`
  Owned column views sharing the immutable buffers of each array.
- `def binary(var name: String, values: List[List[UInt8]]) -> Self`
- `def binary(var name: String, values: List[List[UInt8]], valid: List[Bool]) -> Self`
  A binary column: arbitrary bytes per row, never read as text.
- `def rechunk(self) -> Self`
  Materialize one contiguous Arrow array, preserving name and dtype.
- `def with_dtype(self, dtype: DataType) -> Self`
  The same values tagged with another logical type that shares their storage (temporal types and INT64, string and binary). Binary cannot be retagged as string: cast it, so its bytes are checked as UTF-8.
- `def name(self) -> String`
- `def write_to(self, mut writer: T)`
- `def to_string(self, *, max_rows: Int = Int(10), max_string_length: Int = Int(32)) -> String`
  Render at most max_rows values; negative means unlimited.
- `def geometry_type(self) -> Self`
  WKB type per row, including Z/M/ZM suffixes; nulls remain null.
- `def crs(self) -> String`
  Canonical CRS JSON (object/string), or `null` if unknown.
- `def bounding_box(self) -> DataFrame`
  Per-row XY xmin/ymin/xmax/ymax; null and empty geometries yield nulls.
- `def total_bounds(self) -> Optional[GeometryBounds]`
  XY extent in the existing CRS; None when no row has coordinates.
- `def cast(self, dtype: DataType, strict: Bool = True) -> Self`
  Convert to another dtype; see Expr.cast.
- `def cast(self, dtype: String, strict: Bool = True) -> Self`
- `def rename(self, var name: String) -> Self`
- `def dtype(self) -> DataType`
- `def __len__(self) -> Int`
- `def null_count(self) -> Int`
- `def get(self, index: Int) -> AnyValue`
  Return one cell as a tagged value; raises when out of bounds.
- `def equals(self, other: Self, *, null_equal: Bool = True, check_names: Bool = False) -> Bool`
  Structural equality: NaN equals NaN, -0.0 equals 0.0, and a categorical value is its label (two codes for one label are equal).
- `def eq(self, other: Expr) -> Self`
- `def eq(self, other: Self) -> Self`
- `def eq(self, other: String) -> Self`
- `def ne(self, other: Expr) -> Self`
- `def ne(self, other: Self) -> Self`
- `def ne(self, other: String) -> Self`
- `def shift_left(self, n: Expr) -> Self`
  See `Expr.shift_left`.
- `def shift_right(self, n: Expr) -> Self`
  See `Expr.shift_right`.
- `def bitwise_count_ones(self) -> Self`
  See `Expr.bitwise_count_ones`.
- `def bitwise_count_zeros(self) -> Self`
  See `Expr.bitwise_count_zeros`.
- `def bitwise_leading_zeros(self) -> Self`
  See `Expr.bitwise_leading_zeros`.
- `def bitwise_trailing_zeros(self) -> Self`
  See `Expr.bitwise_trailing_zeros`.
- `def bitwise_leading_ones(self) -> Self`
  See `Expr.bitwise_leading_ones`.
- `def bitwise_trailing_ones(self) -> Self`
  See `Expr.bitwise_trailing_ones`.
- `def bitwise_and(self) -> AnyValue`
  AND of the valid values; see `Expr.bitwise_and`.
- `def bitwise_or(self) -> AnyValue`
  OR of the valid values; see `Expr.bitwise_or`.
- `def bitwise_xor(self) -> AnyValue`
  XOR of the valid values; see `Expr.bitwise_xor`.
- `def hash(self, seed: Int = Int(0)) -> Self`
  A UInt64 hash of each value; see `Expr.hash`.
- `def apply(self, expr: Expr) -> Self`
  Evaluate any expression written against this series' name.
- `def map_elements[In: Copyable & Deinitable, Out: Copyable & Deinitable](self, function: def(In) raises thin -> Out, return_dtype: Optional[DataType] = None, *, skip_nulls: Bool = True) -> Self`
  Call a Mojo function on each value; see `Expr.map_elements`.
- `def is_null(self) -> Self`
- `def is_not_null(self) -> Self`
- `def fill_null(self, *, strategy: String, limit: Optional[Int] = None) -> Self`
  Fill nulls by strategy, as DataFrame.fill_null(strategy=...): forward or backward (`limit` bounds each run of filled nulls), min, max, mean, zero or one.
- `def fill_null(self, value: Expr) -> Self`
- `def fill_null(self, value: String) -> Self`
- `def abs(self) -> Self`
- `def round(self, decimals: Int = Int(0)) -> Self`
- `def sum(self) -> AnyValue`
- `def mean(self) -> AnyValue`
- `def min(self) -> AnyValue`
- `def max(self) -> AnyValue`
- `def median(self) -> AnyValue`
- `def quantile(self, quantile: Float64, interpolation: String = "linear") -> AnyValue`
- `def std(self, ddof: Int = Int(1)) -> AnyValue`
- `def var(self, ddof: Int = Int(1)) -> AnyValue`
- `def count(self) -> Int`
- `def n_unique(self, *, ignore_nulls: Bool = False) -> Int`
  Distinct values; ignore_nulls=True gives SQL COUNT(DISTINCT).
- `def first(self) -> AnyValue`
- `def last(self) -> AnyValue`
- `def any(self, ignore_nulls: Bool = True) -> AnyValue`
- `def all(self, ignore_nulls: Bool = True) -> AnyValue`
- `def head(self, n: Int = Int(10)) -> Self`
  The first `n` values.
- `def sample(self, n: Optional[Int] = None, *, fraction: Optional[Float64] = None, with_replacement: Bool = False, shuffle: Bool = False, seed: Optional[Int] = None) -> Self`
  A random sample of values; see DataFrame.sample.
- `def tail(self, n: Int = Int(10)) -> Self`
  The last `n` values.
- `def sort(self, descending: Bool = False, nulls_last: Bool = False) -> Self`
  The values in order; nulls first unless `nulls_last`.
- `def unique(self, maintain_order: Bool = False) -> Self`
  Distinct values, null counted once, in first-occurrence order (which also satisfies maintain_order=False).
- `def to_dummies(self, *, separator: String = "_", drop_first: Bool = False, drop_nulls: Bool = False) -> DataFrame`
  One UInt8 indicator column per distinct value; see DataFrame.to_dummies.
- `def value_counts(self, *, sort: Bool = False, parallel: Bool = False, name: String = "", normalize: Bool = False) -> DataFrame`
  Distinct values and their row counts (nulls included), in first-occurrence order, or most frequent first when sort=True. The UInt32 counts column is `name`, by default "count", or "proportion" when `normalize` gives each value's Float64 share of the rows. `parallel` changes nothing: the values are coded and counted in one pass on the calling thread, which is cheap next to starting threads for a single column, and the answer is the same either way.
- `def alias(self, name: String) -> Self`
  The same values under another name; `rename` is the same.
- `def to_frame(self) -> DataFrame`
  A one-column frame holding this series.
- `def from_iterable(var name: String, var values: List[Bool], dtype: Optional[DataType] = None) -> Self`
  A series from values, cast to `dtype` when given.
- `def from_iterable(var name: String, var values: List[Float64], dtype: Optional[DataType] = None) -> Self`
  A series from values, cast to `dtype` when given.
- `def from_iterable(var name: String, var values: List[Int64], dtype: Optional[DataType] = None) -> Self`
  A series from values, cast to `dtype` when given.
- `def from_iterable(var name: String, var values: List[String], dtype: Optional[DataType] = None) -> Self`
  A series from values, cast to `dtype` when given.
- `def len(self) -> Int`
  The number of values, nulls included.
- `def shape(self) -> Tuple[Int]`
  The number of values, as a one-element tuple.
- `def is_empty(self) -> Bool`
  Whether there are no values.
- `def item(self, index: Optional[Int] = None) -> AnyValue`
  The value at `index`, or the only value when none is given.
- `def pipe[R: Copyable & Deinitable](self, function: def(Self) raises thin -> R) -> R`
  Call `function` on this series and return its result.
- `def is_in(self, other: List[Expr]) -> Self`
  Whether each value is one of `other`.
- `def is_in(self, other: List[Int]) -> Self`
  Whether each value is one of `other`.
- `def is_in(self, other: List[String]) -> Self`
  Whether each value is one of `other`.
- `def is_between(self, lower_bound: Expr, upper_bound: Expr, closed: String = "both") -> Self`
  Whether each value lies between the bounds.
- `def is_close(self, other: Expr, *, abs_tol: Float64 = 0, rel_tol: Float64 = 1.0000000000000001E-9, nans_equal: Bool = False) -> Self`
  See `Expr.is_close`; `other` is a number or an expression over this series' name.
- `def is_close(self, other: Self, *, abs_tol: Float64 = 0, rel_tol: Float64 = 1.0000000000000001E-9, nans_equal: Bool = False) -> Self`
  See `Expr.is_close`; rows pair by position.
- `def fill_nan(self, value: Expr) -> Self`
  Replace NaN with `value`.
- `def clip(self, *, lower_bound: Expr) -> Self`
  Raise values below `lower_bound` to it.
- `def clip(self, *, upper_bound: Expr) -> Self`
  Lower values above `upper_bound` to it.
- `def clip(self, lower_bound: Expr, upper_bound: Expr) -> Self`
  Limit values to the bounds.
- `def cum_sum(self, *, reverse: Bool = False) -> Self`
  Running sum; see `Expr.cum_sum`.
- `def cum_prod(self, *, reverse: Bool = False) -> Self`
  Running product; see `Expr.cum_prod`.
- `def cum_min(self, *, reverse: Bool = False) -> Self`
  Running minimum; see `Expr.cum_min`.
- `def cum_max(self, *, reverse: Bool = False) -> Self`
  Running maximum; see `Expr.cum_max`.
- `def cum_count(self, *, reverse: Bool = False) -> Self`
  Running count of non-null values; see `Expr.cum_count`.
- `def rank(self, method: String = "average", *, descending: Bool = False) -> Self`
  Ranks of the values; see `Expr.rank`.
- `def arg_min(self) -> Int`
  Position of the first minimum.
- `def arg_max(self) -> Int`
  Position of the first maximum.
- `def arg_true(self) -> Self`
  Positions of the true values, as UInt32.
- `def gather_every(self, n: Int, offset: Int = Int(0)) -> Self`
  Every nth value, starting at `offset`.
- `def filter(self, predicate: Expr) -> Self`
  The values where `predicate`, written against this series' name, is true.
- `def filter(self, predicate: Self) -> Self`
  The values where the Boolean series `predicate` is true.
- `def search_sorted(self, element: Expr, side: String = "any", *, descending: Bool = False) -> Self`
  `search_sorted` of a value (one row) or an expression over this series' name.
- `def search_sorted(self, element: Self, side: String = "any", *, descending: Bool = False) -> Self`
  The UInt32 position at which each value of `element` would be inserted to keep this sorted series in order, one per value; see `Expr.search_sorted`.
- `def rle(self) -> Self`
  Run-length encoding; see `Expr.rle`.
- `def rle_id(self) -> Self`
  A run number per row; see `Expr.rle_id`.
- `def peak_max(self) -> Self`
  Whether each value is a local maximum; see `Expr.peak_max`.
- `def peak_min(self) -> Self`
  Whether each value is a local minimum; see `Expr.peak_min`.
- `def repeat_by(self, by: Expr) -> Self`
  Each value repeated `by` times as a list; see `Expr.repeat_by`.
- `def repeat_by(self, by: Self) -> Self`
  Each value repeated as a list, counts paired by position; see `Expr.repeat_by`.
- `def extend_constant(self, value: Expr, n: Int) -> Self`
  The values followed by `n` copies of `value`; see `Expr.extend_constant`.
- `def extend_constant(self, value: String, n: Int) -> Self`
  `extend_constant` with a string value.
- `def shuffle(self, seed: Optional[Int] = None) -> Self`
  The values in random order; see `Expr.shuffle`.
- `def is_sorted(self, *, descending: Bool = False) -> Bool`
  Whether the values are in order; nulls count as smallest.
- `def zip_with(self, mask: Self, other: Self) -> Self`
  Values of this series where `mask` is true, of `other` elsewhere.
- `def scatter(self, indices: List[Int], values: Self) -> Self`
  A copy with `values` written at `indices`; a negative index counts from the end and the last write to a position wins.
- `def skew(self, bias: Bool = True) -> AnyValue`
  Skewness; see `Expr.skew`.
- `def kurtosis(self, fisher: Bool = True, bias: Bool = True) -> AnyValue`
  Kurtosis; see `Expr.kurtosis`.
- `def any_value(self, *, ignore_nulls: Bool = False) -> AnyValue`
  One value of the series: the first, or the first non-null.
- `def rolling_sum(self, window_size: Int, *, min_samples: Optional[Int] = None, center: Bool = False) -> Self`
  Moving sum; see `Expr.rolling_sum`.
- `def rolling_mean(self, window_size: Int, *, min_samples: Optional[Int] = None, center: Bool = False) -> Self`
  Moving mean; see `Expr.rolling_mean`.
- `def rolling_var(self, window_size: Int, *, min_samples: Optional[Int] = None, ddof: Int = Int(1), center: Bool = False) -> Self`
  Moving variance; see `Expr.rolling_var`.
- `def rolling_std(self, window_size: Int, *, min_samples: Optional[Int] = None, ddof: Int = Int(1), center: Bool = False) -> Self`
  Moving standard deviation; see `Expr.rolling_std`.
- `def ewm_mean(self, *, com: Optional[Float64] = None, span: Optional[Float64] = None, half_life: Optional[Float64] = None, alpha: Optional[Float64] = None, adjust: Bool = True, min_samples: Int = Int(1), ignore_nulls: Bool = False) -> Self`
  Exponentially weighted mean; see `Expr.ewm_mean`.
- `def str(self) -> SeriesStr`
  Text operations: `series.str().to_uppercase()`.
- `def dt(self) -> SeriesDt`
  Temporal operations: `series.dt().year()`.
- `def list(self) -> SeriesList`
  List operations: `series.list().len()`.
- `def cat(self) -> SeriesCat`
  Categorical operations.
- `def struct(self) -> SeriesStruct`
  Struct operations: `series.struct().field("a")`.
- `def sqrt(self) -> Self`
  See `Expr.sqrt`.
- `def exp(self) -> Self`
  See `Expr.exp`.
- `def log(self) -> Self`
  See `Expr.log`.
- `def log(self, base: Float64) -> Self`
  See `Expr.log`.
- `def sin(self) -> Self`
  See `Expr.sin`.
- `def cos(self) -> Self`
  See `Expr.cos`.
- `def floor(self) -> Self`
  See `Expr.floor`.
- `def ceil(self) -> Self`
  See `Expr.ceil`.
- `def is_nan(self) -> Self`
  See `Expr.is_nan`.
- `def is_finite(self) -> Self`
  See `Expr.is_finite`.
- `def replace_strict(self, mapping: Dict[Int, Int], default: Expr = _no_default(), return_dtype: Optional[DataType] = None) -> Self`
  See `Expr.replace_strict`.
- `def replace_strict(self, mapping: Dict[Int, String], *, default: String, return_dtype: Optional[DataType] = None) -> Self`
  See `Expr.replace_strict`.
- `def replace_strict(self, mapping: Dict[Int, String], default: Expr = _no_default(), return_dtype: Optional[DataType] = None) -> Self`
  See `Expr.replace_strict`.
- `def replace_strict(self, mapping: Dict[String, Int], default: Expr = _no_default(), return_dtype: Optional[DataType] = None) -> Self`
  See `Expr.replace_strict`.
- `def replace_strict(self, mapping: Dict[String, String], *, default: String, return_dtype: Optional[DataType] = None) -> Self`
  See `Expr.replace_strict`.
- `def replace_strict(self, mapping: Dict[String, String], default: Expr = _no_default(), return_dtype: Optional[DataType] = None) -> Self`
  See `Expr.replace_strict`.
- `def replace_strict(self, old: Expr, new: Expr, default: Expr = _no_default(), return_dtype: Optional[DataType] = None) -> Self`
  See `Expr.replace_strict`.
- `def replace_strict(self, old: List[Expr], new: List[Expr], default: Expr = _no_default(), return_dtype: Optional[DataType] = None) -> Self`
  See `Expr.replace_strict`.
- `def replace_strict(self, old: List[Expr], new: List[String], *, default: String, return_dtype: Optional[DataType] = None) -> Self`
  See `Expr.replace_strict`.
- `def replace_strict(self, old: List[Expr], new: List[String], default: Expr = _no_default(), return_dtype: Optional[DataType] = None) -> Self`
  See `Expr.replace_strict`.
- `def replace_strict(self, old: List[String], new: List[Expr], default: Expr = _no_default(), return_dtype: Optional[DataType] = None) -> Self`
  See `Expr.replace_strict`.
- `def replace_strict(self, old: List[String], new: List[String], *, default: String, return_dtype: Optional[DataType] = None) -> Self`
  See `Expr.replace_strict`.
- `def replace_strict(self, old: List[String], new: List[String], default: Expr = _no_default(), return_dtype: Optional[DataType] = None) -> Self`
  See `Expr.replace_strict`.
- `def drop_nulls(self) -> Self`
  See `Expr.drop_nulls`.
- `def is_duplicated(self) -> Self`
  See `Expr.is_duplicated`.
- `def is_unique(self) -> Self`
  See `Expr.is_unique`.
- `def is_first_distinct(self) -> Self`
  See `Expr.is_first_distinct`.
- `def is_last_distinct(self) -> Self`
  See `Expr.is_last_distinct`.
- `def shift(self, fill_value: Expr, *, ignore_nulls: Bool = False) -> Self`
  See `Expr.shift`.
- `def shift(self, fill_value: String, *, ignore_nulls: Bool = False) -> Self`
  See `Expr.shift`.
- `def shift(self, n: Int = Int(1), *, ignore_nulls: Bool = False) -> Self`
  See `Expr.shift`.
- `def shift(self, n: Int, fill_value: Expr, *, ignore_nulls: Bool = False) -> Self`
  See `Expr.shift`.
- `def shift(self, n: Int, fill_value: String, *, ignore_nulls: Bool = False) -> Self`
  See `Expr.shift`.
- `def diff(self, n: Int = Int(1)) -> Self`
  See `Expr.diff`.
- `def mode(self, *, keep: String = "all") -> Self`
  See `Expr.mode`. keep="any" gives a series of one mode.
- `def has_nulls(self) -> Bool`
  Whether any value is null.
- `def approx_n_unique(self) -> Int`
  Distinct values, estimated; see `Expr.approx_n_unique`.
- `def approx_quantile(self, quantile: Float64) -> AnyValue`
  A quantile from a mergeable sketch; see `Expr.approx_quantile` for its error bound.
- `def nan_max(self) -> AnyValue`
  Largest value, or NaN if any value is NaN; see `Expr.nan_max`.
- `def nan_min(self) -> AnyValue`
  Smallest value, or NaN if any value is NaN; see `Expr.nan_min`.
- `def entropy(self, base: Float64 = 2.7182818284590451, normalize: Bool = True) -> AnyValue`
  Entropy of the values read as a distribution; see `Expr.entropy`.
- `def product(self) -> AnyValue`
  The product of the values.
- `def arr(self) -> SeriesArr`
  Fixed-size array operations: `series.arr().sum()`.
- `def bin(self) -> SeriesBin`
  Binary operations: `series.bin().size()`.
- `def pow(self, exponent: Expr) -> Self`
  See `Expr.pow`.
- `def eq_missing(self, other: Expr) -> Self`
  See `Expr.eq_missing`.
- `def eq_missing(self, other: String) -> Self`
  See `Expr.eq_missing`.
- `def ne_missing(self, other: Expr) -> Self`
  See `Expr.ne_missing`.
- `def ne_missing(self, other: String) -> Self`
  See `Expr.ne_missing`.
- `def log10(self) -> Self`
  See `Expr.log10`.
- `def log1p(self) -> Self`
  See `Expr.log1p`.
- `def sign(self) -> Self`
  See `Expr.sign`.
- `def cbrt(self) -> Self`
  See `Expr.cbrt`.
- `def truncate(self) -> Self`
  See `Expr.truncate`.
- `def tan(self) -> Self`
  See `Expr.tan`.
- `def cot(self) -> Self`
  See `Expr.cot`.
- `def arcsin(self) -> Self`
  See `Expr.arcsin`.
- `def arccos(self) -> Self`
  See `Expr.arccos`.
- `def arctan(self) -> Self`
  See `Expr.arctan`.
- `def sinh(self) -> Self`
  See `Expr.sinh`.
- `def cosh(self) -> Self`
  See `Expr.cosh`.
- `def tanh(self) -> Self`
  See `Expr.tanh`.
- `def arcsinh(self) -> Self`
  See `Expr.arcsinh`.
- `def arccosh(self) -> Self`
  See `Expr.arccosh`.
- `def arctanh(self) -> Self`
  See `Expr.arctanh`.
- `def degrees(self) -> Self`
  See `Expr.degrees`.
- `def radians(self) -> Self`
  See `Expr.radians`.
- `def clip_min(self, lower: Expr) -> Self`
  See `Expr.clip_min`.
- `def clip_max(self, upper: Expr) -> Self`
  See `Expr.clip_max`.
- `def is_not_nan(self) -> Self`
  See `Expr.is_not_nan`.
- `def is_infinite(self) -> Self`
  See `Expr.is_infinite`.
- `def replace(self, mapping: Dict[Int, Int]) -> Self`
  See `Expr.replace`.
- `def replace(self, mapping: Dict[String, String]) -> Self`
  See `Expr.replace`.
- `def replace(self, old: Expr, new: Expr) -> Self`
  See `Expr.replace`.
- `def replace(self, old: List[Expr], new: Expr) -> Self`
  See `Expr.replace`.
- `def replace(self, old: List[Expr], new: List[Expr]) -> Self`
  See `Expr.replace`.
- `def replace(self, old: List[String], new: List[String]) -> Self`
  See `Expr.replace`.
- `def replace(self, old: List[String], new: String) -> Self`
  See `Expr.replace`.
- `def replace(self, old: String, new: String) -> Self`
  See `Expr.replace`.
- `def gather(self, indices: Expr) -> Self`
  See `Expr.gather`.
- `def gather(self, indices: List[Int]) -> Self`
  See `Expr.gather`.
- `def explode(self, *, empty_as_null: Bool = False, keep_nulls: Bool = True) -> Self`
  See `Expr.explode`.
- `def unique_counts(self) -> Self`
  See `Expr.unique_counts`.
- `def top_k(self, k: Int = Int(5)) -> Self`
  See `Expr.top_k`.
- `def bottom_k(self, k: Int = Int(5)) -> Self`
  See `Expr.bottom_k`.
- `def drop_nans(self) -> Self`
  See `Expr.drop_nans`.
- `def pct_change(self, n: Int = Int(1)) -> Self`
  See `Expr.pct_change`.
- `def rolling_min(self, window_size: Int, min_samples: Int = Int(-1), *, center: Bool = False, weights: List[Float64] = List()) -> Self`
  See `Expr.rolling_min`.
- `def rolling_max(self, window_size: Int, min_samples: Int = Int(-1), *, center: Bool = False, weights: List[Float64] = List()) -> Self`
  See `Expr.rolling_max`.
- `def rolling_map(self, function: def(Self) raises thin -> AnyValue, window_size: Int, weights: List[Float64] = List(), *, min_samples: Int = Int(-1), center: Bool = False) -> Self`
  See `Expr.rolling_map`.
- `def rolling_median(self, window_size: Int, min_samples: Int = Int(-1), *, center: Bool = False, weights: List[Float64] = List()) -> Self`
  See `Expr.rolling_median`.
- `def rolling_quantile(self, quantile: Float64, interpolation: String = "nearest", window_size: Int = Int(2), min_samples: Int = Int(-1), *, center: Bool = False, weights: List[Float64] = List()) -> Self`
  See `Expr.rolling_quantile`.
- `def rolling_skew(self, window_size: Int, *, bias: Bool = True, min_samples: Int = Int(-1), center: Bool = False) -> Self`
  See `Expr.rolling_skew`.
- `def rolling_kurtosis(self, window_size: Int, *, fisher: Bool = True, bias: Bool = True, min_samples: Int = Int(-1), center: Bool = False) -> Self`
  See `Expr.rolling_kurtosis`.
- `def rolling_rank(self, window_size: Int, method: String = "average", *, seed: Optional[Int] = None, min_samples: Int = Int(-1), center: Bool = False) -> Self`
  See `Expr.rolling_rank`.
- `def ewm_var(self, *, com: Float64 = FloatLiteral[_].nan, span: Float64 = FloatLiteral[_].nan, half_life: Float64 = FloatLiteral[_].nan, alpha: Float64 = FloatLiteral[_].nan, adjust: Bool = True, bias: Bool = False, min_samples: Int = Int(1), ignore_nulls: Bool = False) -> Self`
  See `Expr.ewm_var`.
- `def ewm_std(self, *, com: Float64 = FloatLiteral[_].nan, span: Float64 = FloatLiteral[_].nan, half_life: Float64 = FloatLiteral[_].nan, alpha: Float64 = FloatLiteral[_].nan, adjust: Bool = True, bias: Bool = False, min_samples: Int = Int(1), ignore_nulls: Bool = False) -> Self`
  See `Expr.ewm_std`.
- `def ewm_sum(self, *, com: Float64 = FloatLiteral[_].nan, span: Float64 = FloatLiteral[_].nan, half_life: Float64 = FloatLiteral[_].nan, alpha: Float64 = FloatLiteral[_].nan, min_samples: Int = Int(1), ignore_nulls: Bool = False) -> Self`
  See `Expr.ewm_sum`.
- `def forward_fill(self, limit: Int = Int(-1)) -> Self`
  See `Expr.forward_fill`.
- `def backward_fill(self, limit: Int = Int(-1)) -> Self`
  See `Expr.backward_fill`.
- `def interpolate(self, method: String = "linear") -> Self`
  See `Expr.interpolate`.
- `def cut(self, breaks: List[Float64], labels: List[String] = List(), left_closed: Bool = False, include_breaks: Bool = False) -> Self`
  See `Expr.cut`.
- `def bin_intervals(self, intervals: List[Float64], *, labels: Bool, right_closed: Bool = False) -> Self`
  See `Expr.bin_intervals`: UInt32 bin numbers with `labels=False`.
- `def bin_intervals(self, intervals: List[Float64], *, labels: List[String], right_closed: Bool = False) -> Self`
  See `Expr.bin_intervals`.
- `def hist(self, *, bin_count: Int = Int(10), include_breakpoint: Bool = True) -> DataFrame`
  `hist` over `bin_count` equal-width bins; see `Expr.hist`.
- `def hist(self, bins: List[Float64], *, include_breakpoint: Bool = True) -> DataFrame`
  Counts per bin as a frame, empty bins included: a `breakpoint` column (each bin's upper edge) and a UInt32 `count` column, or `count` alone without `include_breakpoint`. Bins as in `Expr.hist`.
- `def qcut(self, quantiles: List[Float64], labels: List[String] = List(), left_closed: Bool = False, include_breaks: Bool = False, allow_duplicates: Bool = False) -> Self`
  See `Expr.qcut`.
- `def implode(self) -> Self`
  See `Expr.implode`.
- `def from_arrow(name: String, mut array: ArrowArray, mut schema: ArrowSchema, *, copy: Bool = True) -> Self`
  An exported Arrow array as a series named `name`; see `import_arrow_series`. Both structs are released, even on errors.
- `def to_arrow(self, mut array: ArrowArray, mut schema: ArrowSchema)`
  Export as an Arrow C Data Interface array; see `export_arrow_series`. The consumer owns both structs afterwards and must call each `release` once.
- `def to_list(self) -> List[AnyValue]`
- `def int64(self) -> Column[Int64]`
  Return an owned typed copy, raising on a dtype mismatch.
- `def float64(self) -> Column[Float64]`
  Return an owned typed copy, raising on a dtype mismatch.
- `def numeric[D: DType](self) -> Column[Scalar[D]]`
  The (shared, immutable) column as Scalar[D], raising on a dtype mismatch. Temporal columns read as their Int64 storage.
- `def int8(self) -> Column[Int8]`
- `def int16(self) -> Column[Int16]`
- `def int32(self) -> Column[Int32]`
- `def uint8(self) -> Column[UInt8]`
- `def uint16(self) -> Column[UInt16]`
- `def uint32(self) -> Column[UInt32]`
- `def uint64(self) -> Column[UInt64]`
- `def float32(self) -> Column[Float32]`
- `def float16(self) -> Column[Float16]`
- `def int128(self) -> Column[Int128]`
- `def uint128(self) -> Column[UInt128]`
- `def bool(self) -> BoolColumn`
  Return an owned typed copy, raising on a dtype mismatch.
- `def string(self) -> StringColumn`
  Return the (shared, immutable) column, raising on a dtype mismatch.
- `def list_column(self) -> ListColumn`
  The (shared, immutable) list column, raising on a dtype mismatch.
- `def struct_column(self) -> StructColumn`
  The (shared, immutable) struct column, raising on a mismatch.
- `def take(self, indices: List[Int]) -> Self`
- `def take_or_null(self, indices: List[Int]) -> Self`
- `def arg_sort(self, descending: Bool = False, nulls_last: Bool = True) -> List[Int]`
  Stable sort order (`dataframe.sorting`, keeping input order among equal values).
- `def slice(self, offset: Int, length: Int) -> Self`
- `def full_null(var name: String, dtype: DataType, length: Int) -> Self`
  A column of `length` nulls with the requested dtype.
- `def full_null(var name: String, dtype: String, length: Int) -> Self`
- `def append(self, other: Self) -> Self`
  Return a new series with other's rows after this one's.
- `def reverse(self) -> Self`

## `SeriesArr`

Fixed-size array operations: the `Expr.arr()` methods over this series.

- `def to_list(self) -> Series`
  See `Expr.arr().to_list`.
- `def len(self) -> Series`
  See `Expr.arr().len`.
- `def get(self, index: Int, *, null_on_oob: Bool = False) -> Series`
  See `Expr.arr().get`.
- `def first(self) -> Series`
  See `Expr.arr().first`.
- `def last(self) -> Series`
  See `Expr.arr().last`.
- `def contains(self, item: Expr) -> Series`
  See `Expr.arr().contains`.
- `def contains(self, value: Bool) -> Series`
  See `Expr.arr().contains`.
- `def contains(self, value: Float64) -> Series`
  See `Expr.arr().contains`.
- `def contains(self, value: Int) -> Series`
  See `Expr.arr().contains`.
- `def contains(self, value: Int64) -> Series`
  See `Expr.arr().contains`.
- `def contains(self, value: String) -> Series`
  See `Expr.arr().contains`.
- `def count_matches(self, item: Expr) -> Series`
  See `Expr.arr().count_matches`.
- `def count_matches(self, value: String) -> Series`
  See `Expr.arr().count_matches`.
- `def join(self, separator: String, ignore_nulls: Bool = True) -> Series`
  See `Expr.arr().join`.
- `def dot(self, other: Expr) -> Series`
  See `Expr.arr().dot`.
- `def sort(self, descending: Bool = False, nulls_last: Bool = False) -> Series`
  See `Expr.arr().sort`.
- `def reverse(self) -> Series`
  See `Expr.arr().reverse`.
- `def shift(self, n: Int = Int(1)) -> Series`
  See `Expr.arr().shift`.
- `def sum(self) -> Series`
  See `Expr.arr().sum`.
- `def min(self) -> Series`
  See `Expr.arr().min`.
- `def max(self) -> Series`
  See `Expr.arr().max`.
- `def mean(self) -> Series`
  See `Expr.arr().mean`.
- `def median(self) -> Series`
  See `Expr.arr().median`.
- `def std(self, ddof: Int = Int(1)) -> Series`
  See `Expr.arr().std`.
- `def var(self, ddof: Int = Int(1)) -> Series`
  See `Expr.arr().var`.
- `def any(self) -> Series`
  See `Expr.arr().any`.
- `def all(self) -> Series`
  See `Expr.arr().all`.
- `def arg_min(self) -> Series`
  See `Expr.arr().arg_min`.
- `def arg_max(self) -> Series`
  See `Expr.arr().arg_max`.
- `def unique(self, maintain_order: Bool = False) -> Series`
  See `Expr.arr().unique`.
- `def n_unique(self) -> Series`
  See `Expr.arr().n_unique`.
- `def to_struct(self, fields: List[String]) -> Series`
  See `Expr.arr().to_struct`.
- `def explode(self, *, empty_as_null: Bool = False, keep_nulls: Bool = True) -> Series`
  See `Expr.arr().explode`.

## `SeriesBin`

Binary operations: the `Expr.bin()` methods over this series.

- `def contains(self, literal: List[UInt8]) -> Series`
  See `Expr.bin().contains`.
- `def contains(self, literal: String) -> Series`
  See `Expr.bin().contains`.
- `def starts_with(self, prefix: List[UInt8]) -> Series`
  See `Expr.bin().starts_with`.
- `def starts_with(self, prefix: String) -> Series`
  See `Expr.bin().starts_with`.
- `def ends_with(self, suffix: List[UInt8]) -> Series`
  See `Expr.bin().ends_with`.
- `def ends_with(self, suffix: String) -> Series`
  See `Expr.bin().ends_with`.
- `def size(self, unit: String = "b") -> Series`
  See `Expr.bin().size`.
- `def slice(self, offset: Int, length: Int = Int(-1)) -> Series`
  See `Expr.bin().slice`.
- `def head(self, n: Int = Int(5)) -> Series`
  See `Expr.bin().head`.
- `def tail(self, n: Int = Int(5)) -> Series`
  See `Expr.bin().tail`.
- `def get(self, index: Int, *, null_on_oob: Bool = False) -> Series`
  See `Expr.bin().get`.
- `def encode(self, encoding: String) -> Series`
  See `Expr.bin().encode`.
- `def decode(self, encoding: String, strict: Bool = True) -> Series`
  See `Expr.bin().decode`.

## `SeriesCat`

Categorical operations: the `Expr.cat()` methods over this series.

- `def get_categories(self) -> Series`
  See `Expr.cat().get_categories`.
- `def physical(self) -> Series`
  See `Expr.cat().physical`.
- `def len_bytes(self) -> Series`
  See `Expr.cat().len_bytes`.
- `def len_chars(self) -> Series`
  See `Expr.cat().len_chars`.
- `def starts_with(self, prefix: String) -> Series`
  See `Expr.cat().starts_with`.
- `def ends_with(self, suffix: String) -> Series`
  See `Expr.cat().ends_with`.
- `def slice(self, offset: Int, length: Int = Int(-1)) -> Series`
  See `Expr.cat().slice`.

## `SeriesDt`

Temporal operations: the `Expr.dt()` methods over this series.

- `def quarter(self) -> Series`
  See `Expr.dt().quarter`.
- `def week(self) -> Series`
  See `Expr.dt().week`.
- `def iso_year(self) -> Series`
  See `Expr.dt().iso_year`.
- `def millisecond(self) -> Series`
  See `Expr.dt().millisecond`.
- `def microsecond(self) -> Series`
  See `Expr.dt().microsecond`.
- `def century(self) -> Series`
  See `Expr.dt().century`.
- `def millennium(self) -> Series`
  See `Expr.dt().millennium`.
- `def month_start(self) -> Series`
  See `Expr.dt().month_start`.
- `def month_end(self) -> Series`
  See `Expr.dt().month_end`.
- `def days_in_month(self) -> Series`
  See `Expr.dt().days_in_month`.
- `def is_leap_year(self) -> Series`
  See `Expr.dt().is_leap_year`.
- `def epoch(self, time_unit: String = "us") -> Series`
  See `Expr.dt().epoch`.
- `def timestamp(self, time_unit: String = "us") -> Series`
  See `Expr.dt().timestamp`.
- `def round(self, every: String) -> Series`
  See `Expr.dt().round`.
- `def with_time_unit(self, time_unit: String) -> Series`
  See `Expr.dt().with_time_unit`.
- `def combine(self, time: Expr, time_unit: String = "us") -> Series`
  See `Expr.dt().combine`.
- `def replace(self, year: Expr = _no_default(), month: Expr = _no_default(), day: Expr = _no_default(), hour: Expr = _no_default(), minute: Expr = _no_default(), second: Expr = _no_default(), microsecond: Expr = _no_default(), ambiguous: String = "raise") -> Series`
  See `Expr.dt().replace`.
- `def is_business_day(self, week_mask: List[Bool] = List(True, True, True, True, True, False, False, __list_literal__=NoneType(None)), holidays: List[String] = List()) -> Series`
  See `Expr.dt().is_business_day`.
- `def add_business_days(self, n: Expr, week_mask: List[Bool] = List(True, True, True, True, True, False, False, __list_literal__=NoneType(None)), holidays: List[String] = List(), roll: String = "raise") -> Series`
  See `Expr.dt().add_business_days`.
- `def year(self) -> Series`
  See `Expr.dt().year`.
- `def month(self) -> Series`
  See `Expr.dt().month`.
- `def day(self) -> Series`
  See `Expr.dt().day`.
- `def hour(self) -> Series`
  See `Expr.dt().hour`.
- `def minute(self) -> Series`
  See `Expr.dt().minute`.
- `def second(self) -> Series`
  See `Expr.dt().second`.
- `def nanosecond(self) -> Series`
  See `Expr.dt().nanosecond`.
- `def weekday(self) -> Series`
  See `Expr.dt().weekday`.
- `def ordinal_day(self) -> Series`
  See `Expr.dt().ordinal_day`.
- `def date(self) -> Series`
  See `Expr.dt().date`.
- `def time(self) -> Series`
  See `Expr.dt().time`.
- `def truncate(self, every: String) -> Series`
  See `Expr.dt().truncate`.
- `def offset_by(self, by: String) -> Series`
  See `Expr.dt().offset_by`.
- `def total(self, unit: String) -> Series`
  See `Expr.dt().total`.
- `def total_days(self) -> Series`
  See `Expr.dt().total_days`.
- `def total_hours(self) -> Series`
  See `Expr.dt().total_hours`.
- `def total_minutes(self) -> Series`
  See `Expr.dt().total_minutes`.
- `def total_seconds(self) -> Series`
  See `Expr.dt().total_seconds`.
- `def total_milliseconds(self) -> Series`
  See `Expr.dt().total_milliseconds`.
- `def total_microseconds(self) -> Series`
  See `Expr.dt().total_microseconds`.
- `def total_nanoseconds(self) -> Series`
  See `Expr.dt().total_nanoseconds`.
- `def strftime(self, format: String) -> Series`
  See `Expr.dt().strftime`.
- `def to_string(self, format: String) -> Series`
  See `Expr.dt().to_string`.
- `def replace_time_zone(self, time_zone: String, ambiguous: String = "raise", non_existent: String = "raise") -> Series`
  See `Expr.dt().replace_time_zone`.
- `def convert_time_zone(self, time_zone: String) -> Series`
  See `Expr.dt().convert_time_zone`.

## `SeriesList`

List operations: the `Expr.list()` methods over this series.

- `def len(self) -> Series`
  See `Expr.list().len`.
- `def get(self, index: Int) -> Series`
  See `Expr.list().get`.
- `def item(self, *, allow_empty: Bool = False) -> Series`
  See `Expr.list().item`.
- `def sample(self, n: Optional[Int] = None, *, fraction: Optional[Float64] = None, with_replacement: Bool = False, shuffle: Bool = False, seed: Optional[Int] = None) -> Series`
  See `Expr.list().sample`.
- `def first(self) -> Series`
  See `Expr.list().first`.
- `def last(self) -> Series`
  See `Expr.list().last`.
- `def contains(self, item: Expr) -> Series`
  See `Expr.list().contains`.
- `def contains(self, value: Bool) -> Series`
  See `Expr.list().contains`.
- `def contains(self, value: Float64) -> Series`
  See `Expr.list().contains`.
- `def contains(self, value: Int) -> Series`
  See `Expr.list().contains`.
- `def contains(self, value: Int64) -> Series`
  See `Expr.list().contains`.
- `def contains(self, value: String) -> Series`
  See `Expr.list().contains`.
- `def join(self, separator: String, ignore_nulls: Bool = True) -> Series`
  See `Expr.list().join`.
- `def sum(self) -> Series`
  See `Expr.list().sum`.
- `def min(self) -> Series`
  See `Expr.list().min`.
- `def max(self) -> Series`
  See `Expr.list().max`.
- `def mean(self) -> Series`
  See `Expr.list().mean`.
- `def median(self) -> Series`
  See `Expr.list().median`.
- `def std(self, ddof: Int = Int(1)) -> Series`
  See `Expr.list().std`.
- `def var(self, ddof: Int = Int(1)) -> Series`
  See `Expr.list().var`.
- `def any(self) -> Series`
  See `Expr.list().any`.
- `def all(self) -> Series`
  See `Expr.list().all`.
- `def arg_min(self) -> Series`
  See `Expr.list().arg_min`.
- `def arg_max(self) -> Series`
  See `Expr.list().arg_max`.
- `def count_matches(self, item: Expr) -> Series`
  See `Expr.list().count_matches`.
- `def count_matches(self, value: String) -> Series`
  See `Expr.list().count_matches`.
- `def eval(self, expr: Expr) -> Series`
  See `Expr.list().eval`.
- `def filter(self, predicate: Expr) -> Series`
  See `Expr.list().filter`.
- `def agg(self, expr: Expr) -> Series`
  See `Expr.list().agg`.
- `def to_struct(self, fields: List[String]) -> Series`
  See `Expr.list().to_struct`.
- `def to_array(self, width: Int) -> Series`
  See `Expr.list().to_array`.
- `def explode(self, *, empty_as_null: Bool = False, keep_nulls: Bool = True) -> Series`
  See `Expr.list().explode`.
- `def set_union(self, other: Expr) -> Series`
  See `Expr.list().set_union`.
- `def set_intersection(self, other: Expr) -> Series`
  See `Expr.list().set_intersection`.
- `def set_difference(self, other: Expr) -> Series`
  See `Expr.list().set_difference`.
- `def set_symmetric_difference(self, other: Expr) -> Series`
  See `Expr.list().set_symmetric_difference`.
- `def unique(self, maintain_order: Bool = False) -> Series`
  See `Expr.list().unique`.
- `def n_unique(self) -> Series`
  See `Expr.list().n_unique`.
- `def sort(self, descending: Bool = False, nulls_last: Bool = False) -> Series`
  See `Expr.list().sort`.
- `def reverse(self) -> Series`
  See `Expr.list().reverse`.
- `def slice(self, offset: Int, length: Int = Int(-1)) -> Series`
  See `Expr.list().slice`.
- `def head(self, n: Int = Int(5)) -> Series`
  See `Expr.list().head`.
- `def tail(self, n: Int = Int(5)) -> Series`
  See `Expr.list().tail`.
- `def gather(self, indices: List[Int], null_on_oob: Bool = False) -> Series`
  See `Expr.list().gather`.
- `def gather_every(self, n: Int, offset: Int = Int(0)) -> Series`
  See `Expr.list().gather_every`.
- `def drop_nulls(self) -> Series`
  See `Expr.list().drop_nulls`.
- `def shift(self, n: Int = Int(1)) -> Series`
  See `Expr.list().shift`.
- `def diff(self, n: Int = Int(1)) -> Series`
  See `Expr.list().diff`.
- `def concat(self, other: Expr) -> Series`
  See `Expr.list().concat`.
- `def concat(self, other: List[Expr]) -> Series`
  See `Expr.list().concat`.

## `SeriesStr`

Text operations: the `Expr.str()` methods over this series.

- `def len_chars(self) -> Series`
  See `Expr.str().len_chars`.
- `def len_bytes(self) -> Series`
  See `Expr.str().len_bytes`.
- `def to_uppercase(self) -> Series`
  See `Expr.str().to_uppercase`.
- `def to_lowercase(self) -> Series`
  See `Expr.str().to_lowercase`.
- `def strip_chars(self, characters: String = "") -> Series`
  See `Expr.str().strip_chars`.
- `def strip_chars_start(self, characters: String = "") -> Series`
  See `Expr.str().strip_chars_start`.
- `def strip_chars_end(self, characters: String = "") -> Series`
  See `Expr.str().strip_chars_end`.
- `def starts_with(self, prefix: Expr) -> Series`
  See `Expr.str().starts_with(Expr)`; `prefix` is written against this series' name.
- `def starts_with(self, prefix: Series) -> Series`
  Whether each string starts with `prefix`'s string at the same position; see `Expr.str().starts_with(Expr)`.
- `def starts_with(self, prefix: String) -> Series`
  See `Expr.str().starts_with`.
- `def ends_with(self, suffix: Expr) -> Series`
  See `Expr.str().ends_with(Expr)`.
- `def ends_with(self, suffix: Series) -> Series`
  Whether each string ends with `suffix`'s string at the same position; see `Expr.str().ends_with(Expr)`.
- `def ends_with(self, suffix: String) -> Series`
  See `Expr.str().ends_with`.
- `def contains(self, pattern: Expr, literal: Bool = False, strict: Bool = True) -> Series`
  See `Expr.str().contains(Expr)`.
- `def contains(self, pattern: Series, literal: Bool = False, strict: Bool = True) -> Series`
  Whether each string matches `pattern`'s string at the same position; see `Expr.str().contains(Expr)`.
- `def contains(self, pattern: String, literal: Bool = False, strict: Bool = True) -> Series`
  See `Expr.str().contains`.
- `def extract(self, pattern: String, group_index: Int = Int(1)) -> Series`
  See `Expr.str().extract`.
- `def extract_groups(self, pattern: String) -> Series`
  See `Expr.str().extract_groups`.
- `def escape_regex(self) -> Series`
  See `Expr.str().escape_regex`.
- `def extract_all(self, pattern: String) -> Series`
  See `Expr.str().extract_all`.
- `def like(self, pattern: String) -> Series`
  See `Expr.str().like`.
- `def replace(self, pattern: String, value: Expr, literal: Bool = False, n: Int = Int(1)) -> Series`
  See `Expr.str().replace(String, Expr)`.
- `def replace(self, pattern: String, value: Series, literal: Bool = False, n: Int = Int(1)) -> Series`
  Replace the first `n` matches with `value`'s string at the same position; see `Expr.str().replace(String, Expr)`.
- `def replace(self, pattern: String, value: String, literal: Bool = False, n: Int = Int(1)) -> Series`
  See `Expr.str().replace`.
- `def replace_all(self, pattern: String, value: Expr, literal: Bool = False) -> Series`
  See `Expr.str().replace_all(String, Expr)`.
- `def replace_all(self, pattern: String, value: Series, literal: Bool = False) -> Series`
  Replace every match with `value`'s string at the same position; see `Expr.str().replace_all(String, Expr)`.
- `def replace_all(self, pattern: String, value: String, literal: Bool = False) -> Series`
  See `Expr.str().replace_all`.
- `def slice(self, offset: Int, length: Int = Int(-1)) -> Series`
  See `Expr.str().slice`.
- `def head(self, n: Int = Int(5)) -> Series`
  See `Expr.str().head`.
- `def tail(self, n: Int = Int(5)) -> Series`
  See `Expr.str().tail`.
- `def reverse(self) -> Series`
  See `Expr.str().reverse`.
- `def pad_start(self, length: Int, fill_char: String = " ") -> Series`
  See `Expr.str().pad_start`.
- `def pad_end(self, length: Int, fill_char: String = " ") -> Series`
  See `Expr.str().pad_end`.
- `def strptime(self, dtype: DataType, format: String = "", strict: Bool = True) -> Series`
  See `Expr.str().strptime`.
- `def strptime(self, dtype: String, format: String = "", strict: Bool = True) -> Series`
  See `Expr.str().strptime`.
- `def to_date(self, format: String = "") -> Series`
  See `Expr.str().to_date`.
- `def to_time(self, format: String = "") -> Series`
  See `Expr.str().to_time`.
- `def to_datetime(self, format: String = "", unit: String = "us", time_zone: String = "") -> Series`
  See `Expr.str().to_datetime`.
- `def zfill(self, width: Int) -> Series`
  See `Expr.str().zfill`.
- `def split(self, by: String, inclusive: Bool = False, literal: Bool = True, strict: Bool = True) -> Series`
  See `Expr.str().split`.
- `def split_exact(self, by: String, n: Int, inclusive: Bool = False) -> Series`
  See `Expr.str().split_exact`.
- `def splitn(self, by: String, n: Int) -> Series`
  See `Expr.str().splitn`.
- `def to_titlecase(self) -> Series`
  See `Expr.str().to_titlecase`.
- `def strip_prefix(self, prefix: String) -> Series`
  See `Expr.str().strip_prefix`.
- `def strip_suffix(self, suffix: String) -> Series`
  See `Expr.str().strip_suffix`.
- `def find(self, pattern: String, literal: Bool = False) -> Series`
  See `Expr.str().find`.
- `def count_matches(self, pattern: String, literal: Bool = False) -> Series`
  See `Expr.str().count_matches`.
- `def contains_any(self, patterns: List[String], ascii_case_insensitive: Bool = False) -> Series`
  See `Expr.str().contains_any`.
- `def replace_many(self, patterns: List[String], replace_with: List[String], ascii_case_insensitive: Bool = False, leftmost: Bool = False) -> Series`
  See `Expr.str().replace_many`.
- `def replace_many(self, patterns: List[String], replace_with: String, ascii_case_insensitive: Bool = False, leftmost: Bool = False) -> Series`
  See `Expr.str().replace_many`.
- `def encode(self, encoding: String) -> Series`
  See `Expr.str().encode`.
- `def decode(self, encoding: String, strict: Bool = True) -> Series`
  See `Expr.str().decode`.
- `def json_path_match(self, path: String) -> Series`
  See `Expr.str().json_path_match`.
- `def json_decode(self, dtype: DataType) -> Series`
  See `Expr.str().json_decode`.
- `def normalize(self, form: String = "NFC") -> Series`
  See `Expr.str().normalize`.
- `def to_integer(self, base: Int = Int(10), strict: Bool = True) -> Series`
  See `Expr.str().to_integer`.
- `def to_decimal(self, *, scale: Int) -> Series`
  See `Expr.str().to_decimal`.
- `def join(self, delimiter: String = "", ignore_nulls: Bool = True) -> Series`
  See `Expr.str().join`.

## `SeriesStruct`

Struct operations: the `Expr.struct()` methods over this series.

- `def field(self, name: String) -> Series`
  See `Expr.struct().field`; the result is named after the field.
- `def rename_fields(self, names: List[String]) -> Series`
  See `Expr.struct().rename_fields`.
- `def with_fields(self, fields: List[Expr]) -> Series`
  See `Expr.struct().with_fields`; other expressions in `fields` can read only this series.
- `def unnest(self) -> DataFrame`
  Every field as a column of a frame, null where the struct is.
- `def json_encode(self) -> Series`
  See `Expr.struct().json_encode`.

## `set_memory_limit`

Limit the memory the engine holds to `bytes`; 0 or less removes the limit. Work that would go over it raises an `out of memory` error. Tables already held count toward it, so a limit below what the program holds makes the next query fail.

```mojo
def set_memory_limit(bytes: Int)
```

```mojo
def set_memory_limit(text: String)
```

## `SliceIterator`

Yield zero-copy frame slices lazily; retain buffers after iteration.

- `def __init__(out self, frame: DataFrame, n: Int)`
- `def __iter__(var self) -> Self`
- `def __next__(mut self) -> DataFrame`
- `def bounds(self) -> Tuple[Int, Optional[Int]]`

## `sql`

Plan a SQL query over named frames. Nothing runs until `collect`.

```mojo
def sql(query: String, frames: Dict[String, DataFrame], params: List[AnyValue] = List()) -> LazyFrame
```

```mojo
def sql(query: String, frames: Dict[String, LazyFrame], params: List[AnyValue] = List()) -> LazyFrame
```

```mojo
def sql(query: String, params: List[AnyValue] = List()) -> LazyFrame
```

## `StringBuilder`

Appends rows into fresh UTF-8, offset, and validity buffers.

Kernels build string results here instead of collecting `String`s.

- `def __init__(out self, rows: Int = Int(0), bytes: Int = Int(0))`
  Reserve for about `rows` rows and `bytes` bytes of text.
- `def __len__(self) -> Int`
- `def append(mut self, text: String)`
- `def append(mut self, text: StringSpan)`
- `def append_null(mut self)`
- `def finish(deinit self) -> StringColumn`

## `StringColumn`

A window onto shared UTF-8 bytes, Int64 offsets, and validity.

- `def __init__(out self, *, var bytes: List[UInt8], var offsets: List[Int64], var bits: List[UInt8], length: Int)`
  Adopt finished buffers; offsets must have length + 1 entries.
- `def __init__(out self, column: Column[String])`
  Convert a list-backed string column into the UTF-8 layout.
- `def __init__(out self, values: List[String])`
- `def __init__(out self, values: List[String], valid: List[Bool])`
- `def __init__(out self, var storage: StringViewStorage)`
  Adopt finished Arrow Utf8View descriptors and their Arc blocks.
- `def from_bytes(values: List[List[UInt8]], valid: List[Bool]) -> Self`
  Arbitrary bytes per row, not checked for UTF-8: the storage of a binary column. Tag the Series `DataType.BINARY` before reading.
- `def is_constant(self) -> Bool`
  Whether every row holds one value, or every row is null, kept as that value (`_repeated`).
- `def constant_valid(self) -> Bool`
  Whether a constant column's rows are valid; only when `is_constant()`.
- `def constant_bytes(self) -> Span[UInt8, ImmAnyOrigin]`
  A constant column's value (empty when its rows are null); only when `is_constant()`.
- `def __len__(self) -> Int`
- `def to_large_utf8(self) -> Self`
  Return an owned large_utf8 adapter when a contiguous ABI is needed.
- `def to_list(self) -> List[String]`
  Owned copies of this window's rows (nulls read as "").
- `def is_null(self, index: Int) -> Bool`
- `def unsafe_bytes(self) -> Pointer[UInt8, ImmAnyOrigin]`
  Arrow large_utf8 payload; call ``to_large_utf8`` for native views.
- `def unsafe_offsets(self) -> Pointer[Int64, MutAnyOrigin]`
  Arrow's Int64 offset buffer. Row i occupies bytes `offsets[validity_offset() + i]` up to the next entry, so it is not shifted to row 0. Shared and read-only.
- `def is_valid(self, index: Int) -> Bool`
  Whether row index holds a value: one validity bit, no bounds check, for reading a window in bulk. Skip it when `null_count()` is 0.
- `def unsafe_validity(self) -> Pointer[UInt8, MutAnyOrigin]`
  Arrow's validity bitmap, LSB-first, 1 = present.
- `def validity_offset(self) -> Int`
  Row 0's bit index within `unsafe_validity`.
- `def value(self, index: Int) -> String`
- `def null_count(self) -> Int`
- `def take(self, indices: List[Int]) -> Self`
- `def take_or_null(self, indices: List[Int], fill: String) -> Self`
  Gather rows, treating only -1 as a missing row (for outer joins).
- `def slice(self, offset: Int, length: Int) -> Self`
  A zero-copy window sharing this column's buffers.

## `StrNamespace`

String expressions. Character operations work on Unicode code points; there is no grapheme clustering or locale-specific case mapping. Nulls propagate.

`contains`, `count_matches`, `extract`, `extract_all`, `replace`,
`replace_all` and `split(literal=False)` take regular expressions in
the supported syntax documented in docs/dev/expressions.md. A pattern that is plain text
is searched as a substring.

- `def len_chars(self) -> Expr`
  Number of Unicode code points, as Int64.
- `def len_bytes(self) -> Expr`
  Number of UTF-8 bytes, as Int64.
- `def to_uppercase(self) -> Expr`
- `def to_lowercase(self) -> Expr`
- `def strip_chars(self, characters: String = "") -> Expr`
  Strip characters from both ends; empty means ASCII whitespace.
- `def strip_chars_start(self, characters: String = "") -> Expr`
- `def strip_chars_end(self, characters: String = "") -> Expr`
- `def starts_with(self, prefix: Expr) -> Expr`
  Whether each string starts with the same row of `prefix`, a string expression (a column, or `lit` for one value). A null on either side gives null.
- `def starts_with(self, prefix: String) -> Expr`
- `def ends_with(self, suffix: Expr) -> Expr`
  Whether each string ends with the same row of `suffix`; see `starts_with(Expr)`.
- `def ends_with(self, suffix: String) -> Expr`
- `def contains(self, pattern: Expr, literal: Bool = False, strict: Bool = True) -> Expr`
  Whether each string matches the same row of `pattern`, a string expression read as a regular expression (with `literal`, as text). A null on either side gives null. An invalid pattern raises when `strict`, or gives null for that row otherwise. Each distinct pattern is compiled once.
- `def contains(self, pattern: String, literal: Bool = False, strict: Bool = True) -> Expr`
  Whether the regular expression matches anywhere in the string (with `literal`, whether the text occurs). An invalid pattern raises when `strict`, or gives null otherwise.
- `def extract(self, pattern: String, group_index: Int = Int(1)) -> Expr`
  Capture group `group_index` of the first match (0 is the whole match); null when nothing matches or the group took no part.
- `def extract_groups(self, pattern: String) -> Expr`
  First match as a struct of String captures, in capture order.
- `def escape_regex(self) -> Expr`
  Escape regex metacharacters in every non-null string.
- `def extract_all(self, pattern: String) -> Expr`
  Every non-overlapping match, as a list of strings.
- `def like(self, pattern: String) -> Expr`
  SQL LIKE: '%' matches any run of characters (including none) and '_' exactly one; every other character matches itself. There is no escape character. `like("%special%requests%")` is SQL's `LIKE '%special%requests%'`.
- `def replace(self, pattern: String, value: Expr, literal: Bool = False, n: Int = Int(1)) -> Expr`
  Replace the first `n` matches of the pattern with the same row of `value`, a string expression; a null on either side gives null. The pattern and `$` references in each value follow `replace(String, String)`.
- `def replace(self, pattern: String, value: String, literal: Bool = False, n: Int = Int(1)) -> Expr`
  Replace the first `n` matches of the pattern. `value` may refer to capture groups as `$1`, `${1}`, `$name` or `${name}` (`$$` is a dollar sign), unless the pattern is literal. A pattern without ASCII punctuation is treated as literal. A regex `n` above 1 is not supported.
- `def replace_all(self, pattern: String, value: Expr, literal: Bool = False) -> Expr`
  Replace every non-overlapping match with the same row of `value`, as `replace(String, Expr)`.
- `def replace_all(self, pattern: String, value: String, literal: Bool = False) -> Expr`
  Replace every non-overlapping match, as `replace`.
- `def slice(self, offset: Int, length: Int = Int(-1)) -> Expr`
  Code points [offset, offset + length); a negative offset counts from the end and length=-1 takes the rest. Out-of-range parts clip.
- `def head(self, n: Int = Int(5)) -> Expr`
  The first `n` code points of each string.
- `def tail(self, n: Int = Int(5)) -> Expr`
  The last `n` code points of each string.
- `def reverse(self) -> Expr`
  Reverse code point order.
- `def pad_start(self, length: Int, fill_char: String = " ") -> Expr`
  Left-pad to `length` code points; longer strings are unchanged.
- `def pad_end(self, length: Int, fill_char: String = " ") -> Expr`
  Right-pad to `length` code points; longer strings are unchanged.
- `def strptime(self, dtype: DataType, format: String = "", strict: Bool = True) -> Expr`
  `strptime` with the target as a DataType (a date, datetime or time).
- `def strptime(self, dtype: String, format: String = "", strict: Bool = True) -> Expr`
  Parse text as "date", "datetime[unit]", or "time" using a strftime-style format (ISO 8601 when empty); unparseable text raises when strict, or is null otherwise.
- `def to_date(self, format: String = "") -> Expr`
- `def to_datetime(self, format: String = "", unit: String = "us", time_zone: String = "") -> Expr`
  Parse as a datetime. A format with %z gives UTC-aware values; with `time_zone`, text without an offset is local time there.
- `def to_time(self, format: String = "") -> Expr`
  Parse as a time of day; with no format, ISO 8601 (`HH:MM`, `HH:MM:SS` or `HH:MM:SS.fff`). Unparseable text raises.
- `def zfill(self, width: Int) -> Expr`
  Left-pad with zeros, after a leading + or - sign.
- `def split(self, by: String, inclusive: Bool = False, literal: Bool = True, strict: Bool = True) -> Expr`
  Split into a list of strings on a separator, or with `literal=False` on a regular expression's matches (an empty pattern splits into code points; an invalid one raises when `strict`, or gives null otherwise). With inclusive, each part but the last keeps its separator.
- `def split_exact(self, by: String, n: Int, inclusive: Bool = False) -> Expr`
  Split on a literal separator into a struct of n + 1 String fields named field_0 to field_n. Parts past the last field are dropped and missing parts are null. An empty separator splits into code points. With inclusive, each part but the last keeps the separator.
- `def splitn(self, by: String, n: Int) -> Expr`
  Split on a literal separator into at most n parts, as a struct of n String fields named field_0 onwards; the last field keeps the rest of the string, and missing parts are null.
- `def to_titlecase(self) -> Expr`
  Lowercase, then uppercase each letter following a character that is not alphabetic (a space, digit, or punctuation): "hello wORLD 1st" becomes "Hello World 1St".
- `def strip_prefix(self, prefix: String) -> Expr`
  Remove the prefix once if the string starts with it.
- `def strip_suffix(self, suffix: String) -> Expr`
  Remove the suffix once if the string ends with it.
- `def find(self, pattern: String, literal: Bool = False) -> Expr`
  Byte offset (UInt32) of the first occurrence of the pattern, or null when it does not occur; an empty pattern is found at 0. Offsets count bytes. The pattern is a regular expression unless `literal`.
- `def count_matches(self, pattern: String, literal: Bool = False) -> Expr`
  Number of non-overlapping occurrences (UInt32); an empty pattern matches at every code point boundary. The pattern is a regular expression unless `literal`.
- `def contains_any(self, patterns: List[String], ascii_case_insensitive: Bool = False) -> Expr`
  Whether any of the literal patterns occurs. With ascii_case_insensitive, ASCII letters match either case.
- `def replace_many(self, patterns: List[String], replace_with: List[String], ascii_case_insensitive: Bool = False, leftmost: Bool = False) -> Expr`
  Replace every occurrence of each literal pattern in one pass; `replace_with` holds one replacement per pattern, or one for all of them. Scanning left to right, the match that ends first wins, the longer one when two end together; with leftmost, the match that starts first wins, the earlier pattern when two start together.
- `def replace_many(self, patterns: List[String], replace_with: String, ascii_case_insensitive: Bool = False, leftmost: Bool = False) -> Expr`
  Replace every occurrence of each literal pattern with one string.
- `def encode(self, encoding: String) -> Expr`
  The UTF-8 bytes as "hex" (lowercase) or "base64" text.
- `def decode(self, encoding: String, strict: Bool = True) -> Expr`
  Decode "hex" or "base64" text into Binary. Invalid text raises when strict, or is null otherwise.
- `def json_path_match(self, path: String) -> Expr`
  Extract the first JSONPath match as String; input null, missing matches, malformed JSON and selected JSON null become null. Invalid paths raise, including on empty input.
- `def json_decode(self, dtype: DataType) -> Expr`
  Decode JSON into an explicitly typed scalar, list or struct. Invalid JSON or incompatible value kinds raise; missing struct fields and out-of-range numeric values become null.
- `def normalize(self, form: String = "NFC") -> Expr`
  Unicode 17 NFC, NFD, NFKC or NFKD normalization. Nulls propagate; already-normalized chunks retain their existing storage.
- `def to_integer(self, base: Int = Int(10), strict: Bool = True) -> Expr`
  Parse an optionally signed integer in base 2 to 36 as Int64. Unparseable or overflowing text raises when strict, or is null otherwise.
- `def to_decimal(self, *, scale: Int) -> Expr`
  Parse as Decimal(38, scale): an optional sign, digits with an optional point, and an optional exponent ("1.5e3"). Digits past `scale` round half to even. Text that is not such a number is null; a number that does not fit 38 digits raises, naming the value.
- `def join(self, delimiter: String = "", ignore_nulls: Bool = True) -> Expr`
  Aggregate: every value joined into one string (per group inside agg). Nulls are skipped, or with ignore_nulls=False make the result null; no values give "".

## `StructColumn`

A window onto named child series of equal length and a validity.

- `def __init__(out self, var fields: List[Series], var bits: List[UInt8] = List(), length: Int = Int(-1))`
  Adopt named children (their names are the field names) and an optional prepacked validity bitmap for the struct rows. Empty structs require an explicit length.
- `def __len__(self) -> Int`
- `def dtype(self) -> DataType`
- `def field_count(self) -> Int`
- `def field_names(self) -> List[String]`
- `def field(self, index: Int) -> Series`
  Field `index` over this window (shared, O(1)).
- `def field(self, name: String) -> Series`
- `def is_null(self, i: Int) -> Bool`
- `def null_count(self) -> Int`
- `def slice(self, offset: Int, length: Int) -> Self`
- `def take(self, indices: List[Int]) -> Self`
- `def take_or_null(self, indices: List[Int]) -> Self`
- `def equals(self, other: Self) -> Bool`
- `def validity(self) -> List[Bool]`
- `def unsafe_validity(self) -> Int`

## `StructNamespace`

Struct expressions.

- `def field(self, name: String) -> Expr`
  One field of a struct column, named after the field and null where the struct is null.
- `def field(self, names: List[String]) -> Expr`
  Several fields, one output each, named after the fields and in the struct's order whatever the order of `names` (as `unnest` for just these).
- `def unnest(self) -> Expr`
  Every field as its own output, named after the field; null where the struct is null. Like a selector, it expands when the input's schema is known, so it can be followed by more operations (`unnest() * 2`) and by `name()` operations.
- `def rename_fields(self, names: List[String]) -> Expr`
  The struct with its fields renamed in order; `names` must name every field.
- `def with_fields(self, fields: List[Expr]) -> Expr`
  The struct with fields added, or replaced where one of the same name exists. Inside `fields`, `field("a")` is this struct's field `a`; other expressions read the frame as usual. Each new field takes its expression's output name; two new fields may not share one. A null struct row stays null.
- `def json_encode(self) -> Expr`
  Each struct row as JSON text, in the NDJSON writer's forms: a null struct is the text `null`, nested lists and structs keep their nulls, non-finite floats are null, and temporal and decimal values are strings.

## `sum`

Sum of each named column; see Expr.sum.

```mojo
def sum(*columns: String) -> Expr
```

```mojo
def sum(columns: List[String]) -> Expr
```

## `sum_horizontal`

Sum of the inputs in each row, named after the first input.

```mojo
def sum_horizontal(*exprs: Expr, *, ignore_nulls: Bool = True) -> Expr
```

```mojo
def sum_horizontal(*names: String, *, ignore_nulls: Bool = True) -> Expr
```

```mojo
def sum_horizontal(exprs: List[Expr], ignore_nulls: Bool = True) -> Expr
```

## `Then`

A when/then chain; add branches with `when` or finish with `otherwise`.

It converts implicitly to an Expr whose unmatched rows are null.

- `def when(self, *predicates: Expr) -> When`
  `when` with several predicates, all of which must hold.
- `def when(self, condition: Expr) -> When`
- `def otherwise(self, value: Expr) -> Expr`
- `def otherwise(self, value: String) -> Expr`
- `def end(self) -> Expr`
- `def alias(self, name: String) -> Expr`

## `time`

Construct nanosecond times from scalar or expression fields.

```mojo
def time(hour: Expr = Int(0), minute: Expr = Int(0), second: Expr = Int(0), microsecond: Expr = Int(0)) -> Expr
```

## `TimeGroupBy`

A snapshot plus a duration grouping request, evaluated by agg.

Each window is a range of its group's time-ordered rows. Counts, and
sums, means, extremes, standard deviations and variances of numeric
columns, and first and last values of any column, are read from those
ranges, so their cost does not grow with
how much windows overlap; other aggregations gather each window's rows
and run the grouped reducers. Empty rolling windows are
retained; empty dynamic windows are omitted.

- `def agg(self, *expressions: Expr, *, batch_size: Int = Int(1024)) -> DataFrame`
  `agg` with the aggregations as separate arguments.
- `def agg(self, expression: Expr, *, batch_size: Int = Int(1024)) -> DataFrame`
- `def agg(self, expressions: List[Expr], *, batch_size: Int = Int(1024)) -> DataFrame`
  One row per window: the `group_by` keys, the index column (the window's label) and the aggregations.

## `to_csv_string`

Render the whole frame as CSV text; use write_csv for large frames.

```mojo
def to_csv_string(frame: DataFrame, *, has_header: Bool = True, separator: String = ",", quote_style: String = "necessary", null_value: String = "", line_terminator: String = "\n") -> String
```

## `to_wkb`

Expose a geometry column as binary WKB, sharing buffers.

```mojo
def to_wkb(geometry: Series) -> Series
```

## `total_bounds`

XY bounds across all rows; None for an empty/all-null/all-empty column.

```mojo
def total_bounds(series: Series) -> Optional[GeometryBounds]
```

## `When`

A pending condition; call `then` to supply its value.

- `def then(self, value: Expr) -> Then`
- `def then(self, value: String) -> Then`

## `when`

Start a conditional: when(p).then(a).when(q).then(b).otherwise(c).

```mojo
def when(*predicates: Expr) -> When
```

```mojo
def when(condition: Expr) -> When
```

## `write_csv`

Stream a frame to a UTF-8 CSV file that read_csv reads back exactly.

```mojo
def write_csv(frame: DataFrame, path: String, *, has_header: Bool = True, separator: String = ",", quote_style: String = "necessary", null_value: String = "", line_terminator: String = "\n", buffer_size: Int = Int(65536))
```

## `write_geoparquet`

Write GeoParquet 1.1 WKB with CRS and edge metadata.

```mojo
def write_geoparquet(frame: DataFrame, path: String, *, primary_column: String = "", compression: String = "zstd", row_group_size: Int = Int(1000000))
```

## `write_ipc`

Write an IPC/Feather v2 file with uncompressed, lz4 or zstd buffers.

```mojo
def write_ipc(frame: DataFrame, path: String, *, compression: String = "uncompressed", batch_size: Int = Int(65536))
```

## `write_ipc_stream`

Write a local IPC stream file, preserving input chunk boundaries.

```mojo
def write_ipc_stream(frame: DataFrame, path: String, *, compression: String = "uncompressed", batch_size: Int = Int(65536))
```

## `write_json`

Write a JSON array of objects using the same wire forms as NDJSON.

```mojo
def write_json(frame: DataFrame, path: String, *, buffer_size: Int = Int(65536))
```

## `write_ndjson`

Write UTF-8 objects, one per line, with bounded output buffering.

```mojo
def write_ndjson(frame: DataFrame, path: String, *, buffer_size: Int = Int(65536))
```

## `write_parquet`

Write a local Parquet file, replacing it if it exists.

```mojo
def write_parquet(frame: DataFrame, path: String, *, compression: String = "zstd", row_group_size: Int = Int(1000000), partition_by: List[String] = List())
```

## `selectors` module

- `def all() -> Expr`
  Every column.
- `def binary() -> Expr`
  Binary columns.
- `def boolean() -> Expr`
  Boolean columns.
- `def by_dtype(*dtypes: DataType) -> Expr`
  `by_dtype` with the dtypes as separate arguments.
- `def by_dtype(*dtypes: String) -> Expr`
  `by_dtype` with the dtypes as separate arguments.
- `def by_dtype(dtypes: List[DataType]) -> Expr`
  Columns of exactly one of the listed dtypes (`dtypes.Int32`, `dtypes.Datetime("ms")`). A categorical without a dictionary matches every categorical; select a whole family by its name instead (`by_dtype("datetime")`).
- `def by_dtype(dtypes: List[String]) -> Expr`
  Columns of any of the listed dtypes, given by name as in `cast` (`"int32"`, `"datetime[ms]"`, `"decimal[10,2]"`). A family name without parameters (`"datetime"`, `"duration"`, `"decimal"`, `"enum"`, `"list"`, `"array"`, `"struct"`) selects every dtype in the family.
- `def by_index(*indices: Int, *, require_all: Bool = True) -> Expr`
  `by_index` with the positions as separate arguments.
- `def by_index(indices: List[Int], *, require_all: Bool = True) -> Expr`
  The columns at the listed positions, in the order listed; negative positions count from the end. A position out of range raises, or with `require_all=False` is skipped.
- `def by_name(*names: String, *, require_all: Bool = True) -> Expr`
  `by_name` with the names as separate arguments.
- `def by_name(names: List[String], *, require_all: Bool = True) -> Expr`
  The named columns, in the order listed. A name the schema lacks raises, or with `require_all=False` is skipped. Inside a set operation, the result is in schema order like every other.
- `def categorical() -> Expr`
  Categorical columns. An enum, whose categories are fixed, is selected by `enum` instead.
- `def contains(*substrings: String) -> Expr`
  `contains` with the substrings as separate arguments.
- `def contains(substrings: List[String]) -> Expr`
  Columns whose names contain any of the substrings (plain text; see `matches` for a regex).
- `def date() -> Expr`
  Date columns.
- `def datetime(time_unit: List[String]) -> Expr`
  Datetime columns in any of the listed time units, with or without a time zone.
- `def datetime(time_unit: List[String], *, time_zone: List[Optional[String]]) -> Expr`
  Datetime columns in any of the listed time units and time zones.
- `def datetime(time_unit: List[String], *, time_zone: Optional[String]) -> Expr`
  Datetime columns in any of the listed time units and `time_zone` (None for no time zone, "*" for any).
- `def datetime(time_unit: Optional[String] = None) -> Expr`
  Datetime columns in `time_unit` ("ns", "us" or "ms"; any when None), with or without a time zone.
- `def datetime(time_unit: Optional[String] = None, *, time_zone: List[Optional[String]]) -> Expr`
  Datetime columns in `time_unit` (any when None) and any of the time zones listed, where None stands for no time zone and "*" for any.
- `def datetime(time_unit: Optional[String] = None, *, time_zone: Optional[String]) -> Expr`
  Datetime columns in `time_unit` (any when None) and `time_zone`: None selects columns without a time zone and "*" columns with any time zone.
- `def decimal() -> Expr`
  Decimal columns of any precision and scale.
- `def duration(time_unit: List[String]) -> Expr`
  Duration columns in any of the listed time units.
- `def duration(time_unit: Optional[String] = None) -> Expr`
  Duration columns in `time_unit` ("ns", "us" or "ms"; any when None).
- `def ends_with(*suffixes: String) -> Expr`
  `ends_with` with the suffixes as separate arguments.
- `def ends_with(suffixes: List[String]) -> Expr`
  Columns whose names end with any of the suffixes.
- `def enum() -> Expr`
  Enum columns.
- `def float() -> Expr`
  Float columns.
- `def integer() -> Expr`
  Signed and unsigned integer columns.
- `def matches(pattern: String) -> Expr`
  Columns whose names the regular expression `pattern` matches. It searches anywhere in the name; anchor it with ^ and $.
- `def nested() -> Expr`
  List, array and struct columns.
- `def numeric() -> Expr`
  Integer, float and decimal columns.
- `def signed_integer() -> Expr`
  Signed integer columns.
- `def starts_with(*prefixes: String) -> Expr`
  `starts_with` with the prefixes as separate arguments.
- `def starts_with(prefixes: List[String]) -> Expr`
  Columns whose names start with any of the prefixes.
- `def string() -> Expr`
  String columns (not categoricals; see `categorical`).
- `def temporal() -> Expr`
  Date, datetime, duration and time columns.
- `def time() -> Expr`
  Time-of-day columns.
- `def unsigned_integer() -> Expr`
  Unsigned integer columns.

## `dtypes` module

- `comptime Binary = DataType.BINARY`
  Arbitrary bytes.
- `comptime Boolean = DataType.BOOL`
  True or false.
- `comptime Categorical = DataType.CATEGORICAL`
  Text stored as codes into a dictionary of labels found in the data.
- `comptime Date = DataType.DATE`
  A calendar date.
- `comptime Float16 = DataType.FLOAT16`
  16-bit floating point.
- `comptime Float32 = DataType.FLOAT32`
  32-bit floating point.
- `comptime Float64 = DataType.FLOAT64`
  64-bit floating point.
- `comptime Int128 = DataType.INT128`
  128-bit signed integer.
- `comptime Int16 = DataType.INT16`
  16-bit signed integer.
- `comptime Int32 = DataType.INT32`
  32-bit signed integer.
- `comptime Int64 = DataType.INT64`
  64-bit signed integer.
- `comptime Int8 = DataType.INT8`
  8-bit signed integer.
- `comptime String = DataType.STRING`
  UTF-8 text.
- `comptime Time = DataType.TIME`
  A time of day.
- `comptime UInt128 = DataType.UINT128`
  128-bit unsigned integer.
- `comptime UInt16 = DataType.UINT16`
  16-bit unsigned integer.
- `comptime UInt32 = DataType.UINT32`
  32-bit unsigned integer.
- `comptime UInt64 = DataType.UINT64`
  64-bit unsigned integer.
- `comptime UInt8 = DataType.UINT8`
  8-bit unsigned integer.
- `def Array(inner: DataType, shape: Int) -> DataType`
  A list of exactly `shape` values of `inner`.
- `def Datetime(time_unit: String = "us", time_zone: String = "") -> DataType`
  An instant counted in `time_unit` ("ns", "us" or "ms") since the epoch; naive without a `time_zone`, else in that zone.
- `def Decimal(precision: Int = Int(38), scale: Int = Int(0)) -> DataType`
  A fixed-point number of `precision` digits, `scale` of them after the point.
- `def Duration(time_unit: String = "us") -> DataType`
  A signed length of time counted in `time_unit`.
- `def Enum(categories: List[String]) -> DataType`
  Text restricted to `categories`, ordered as listed.
- `def List(inner: DataType) -> DataType`
  A variable-length list of `inner` values.
- `def Struct(fields: List[Field]) -> DataType`
  A record of named fields, in order.
- `def Struct(fields: Schema) -> DataType`
  A record with a field per schema entry, in order: `dtypes.Struct({"a": dtypes.Int64})`.
