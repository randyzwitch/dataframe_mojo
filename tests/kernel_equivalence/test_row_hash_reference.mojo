"""A list or struct row's hash is the hash of its key bytes
(`encode_nested_keys`), bit for bit, however the rows are stored: the
values recorded from hashing those key bytes as a string column, for
structs of mixed fields, strings of every length around a hash word, nested
lists and structs, nulls at every level, NaNs and signed zeros, Float16,
categoricals, three seeds, and sliced and chunked rows."""
# contract-group: expr.value_functions
# contract-group: table.frame_ops
from std.math import inf, nan
from std.memory import bitcast
from std.testing import assert_equal, assert_true
from dataframe import Column, ListColumn, Series
from dataframe.dtype import DataType
from dataframe.kernels.nested_keys import encode_nested_keys
from dataframe.kernels.value_hash import hash_values
from dataframe.storage.boolean import BoolColumn
from dataframe.storage.nested import StructColumn


def _seeds() -> List[UInt64]:
    return [UInt64(0), UInt64(7), UInt64(0x9E3779B97F4A7C15)]


def _odd_nan() -> Float64:
    """A negative NaN with a payload: one NaN among the others to a key."""
    return bitcast[DType.float64, 1](
        SIMD[DType.uint64, 1](UInt64(0xFFF8000000000123))
    )[0]


def _mixed_fields() raises -> List[Series]:
    """Eight rows of flat fields of every kind a key holds."""
    var all: List[Bool] = [True, True, True, True, True, True, True, True]
    var some: List[Bool] = [True, True, True, False, True, True, False, True]
    return [
        Series(
            "i",
            Column[Int64]([1, -2, 1, 0, Int64.min, 7, 0, 1], some.copy()),
        ),
        Series(
            "s",
            Column[String](
                [
                    "",
                    "a",
                    "éß",
                    "exactly8",
                    "longer than one word of eight bytes",
                    "a",
                    "seven77",
                    "",
                ]
            ),
        ),
        Series(
            "d",
            Column[Float64](
                [
                    0.0,
                    -0.0,
                    nan[DType.float64](),
                    _odd_nan(),
                    inf[DType.float64](),
                    1.5,
                    -1.5,
                    0.0,
                ]
            ),
        ),
        Series(
            "f",
            Column[Float32](
                [
                    Float32(-0.0),
                    0.0,
                    nan[DType.float32](),
                    2.5,
                    -inf[DType.float32](),
                    1e-45,
                    3.0,
                    -0.0,
                ],
                [True, True, True, True, True, False, True, True],
            ),
        ),
        Series(
            "h",
            Column[Float16](
                [
                    Float16(1.5),
                    -0.0,
                    0.0,
                    nan[DType.float16](),
                    -nan[DType.float16](),
                    65504,
                    -2.25,
                    1.5,
                ]
            ),
        ),
        Series(
            "b",
            BoolColumn(
                [True, False, True, True, False, True, False, True],
                [True, True, False, True, True, True, True, True],
            ),
        ),
        Series("t", Column[Int8]([1, -1, 0, 127, -128, 5, 5, 1], all.copy())),
        Series(
            "w",
            Column[Int128](
                [
                    Int128(1),
                    -1,
                    Int128(1) << 100,
                    0,
                    -(Int128(1) << 90),
                    3,
                    3,
                    1,
                ]
            ),
        ),
        Series(
            "c",
            Column[String](["x", "y", "x", "z", "y", "x", "z", "x"]),
        ).cast(DataType.CATEGORICAL),
    ]


def _cases() raises -> List[Series]:
    var cases = List[Series]()
    # Structs of the mixed fields, every struct valid and rows 4 and 6
    # null.
    cases.append(Series("mixed", StructColumn(_mixed_fields())))
    cases.append(
        Series(
            "holes",
            StructColumn(_mixed_fields(), [UInt8(0b10101111)], length=8),
        )
    )
    # Lists of integers: null rows (one over stored elements), empty
    # rows, null elements.
    cases.append(
        Series(
            "ints",
            ListColumn(
                [0, 2, 2, 5, 7, 7, 8],
                Series(
                    "item",
                    Column[Int64](
                        [1, 2, 3, 0, 5, 9, 9, 1],
                        [True, True, True, False, True, True, True, True],
                    ),
                ),
                [UInt8(0b110111)],
            ),
        )
    )
    # Lists of strings.
    cases.append(
        Series(
            "texts",
            ListColumn(
                [0, 1, 3, 3, 6],
                Series(
                    "item",
                    Column[String](
                        ["", "ab", "", "eight888", "nine99999", "ab"],
                        [True, True, False, True, True, True],
                    ),
                ),
            ),
        )
    )
    # A struct holding a list of floats and a string.
    var floats = Series(
        "v",
        ListColumn(
            [0, 2, 4, 4, 6, 7],
            Series(
                "item",
                Column[Float64](
                    [
                        0.0,
                        1.0,
                        -0.0,
                        1.0,
                        nan[DType.float64](),
                        2.0,
                        _odd_nan(),
                    ]
                ),
            ),
            [UInt8(0b11011)],
        ),
    )
    var labels = Series(
        "s",
        Column[String](
            ["p", "p", "q", "", "p"], [True, True, True, True, False]
        ),
    )
    cases.append(Series("nested", StructColumn([floats^, labels^])))
    # Lists of structs.
    var pairs = Series(
        "item",
        StructColumn(
            [
                Series(
                    "n",
                    Column[Int32](
                        [1, 2, 3, 4, 5], [True, False, True, True, True]
                    ),
                ),
                Series("s", Column[String](["a", "b", "", "dd", "a"])),
            ],
            [UInt8(0b11011)],
            length=5,
        ),
    )
    cases.append(Series("pairs", ListColumn([0, 2, 2, 3, 5], pairs^)))
    # Arrays of two Float32 values.
    cases.append(
        Series(
            "arrays",
            ListColumn(
                [0, 2, 4, 6, 8],
                Series(
                    "item",
                    Column[Float32](
                        [
                            Float32(1),
                            -0.0,
                            1,
                            0.0,
                            nan[DType.float32](),
                            2,
                            3,
                            4,
                        ]
                    ),
                ),
                [UInt8(0b1011)],
            ),
        ).cast(DataType.array(DataType.FLOAT32, 2))
    )
    return cases^


def _recorded() -> List[List[List[UInt64]]]:
    """hash_values(encode_nested_keys(rows), seed) for each seed of _seeds
    and each column of _cases, as the library gave them before a row's bytes
    were hashed without being stored."""
    return [
        [
            [
                UInt64(3441104925066511588),
                UInt64(7002934811316344251),
                UInt64(31779146096901792),
                UInt64(9682841580148144533),
                UInt64(16705663131627723036),
                UInt64(394205640095548428),
                UInt64(439039994279544122),
                UInt64(3441104925066511588),
            ],
            [
                UInt64(3441104925066511588),
                UInt64(7002934811316344251),
                UInt64(31779146096901792),
                UInt64(9682841580148144533),
                UInt64(17790906248523774920),
                UInt64(394205640095548428),
                UInt64(17790906248523774920),
                UInt64(3441104925066511588),
            ],
            [
                UInt64(1416511467419601153),
                UInt64(6608995770525851316),
                UInt64(13947215356220565671),
                UInt64(17790906248523774920),
                UInt64(6608995770525851316),
                UInt64(719137647840762411),
            ],
            [
                UInt64(1444015639897921812),
                UInt64(8191365460514418505),
                UInt64(6608995770525851316),
                UInt64(8116580810028285931),
            ],
            [
                UInt64(8241969867154718501),
                UInt64(8241969867154718501),
                UInt64(7545836086329058172),
                UInt64(7576984986857981579),
                UInt64(12367378719873350674),
            ],
            [
                UInt64(8094706832430695776),
                UInt64(6608995770525851316),
                UInt64(8384950054693346538),
                UInt64(7417029317155025697),
            ],
            [
                UInt64(2631428218577389836),
                UInt64(2631428218577389836),
                UInt64(17790906248523774920),
                UInt64(3713278649194199588),
            ],
        ],
        [
            [
                UInt64(13693620219233166443),
                UInt64(7544128764858708647),
                UInt64(16752734351767937178),
                UInt64(894686257712452943),
                UInt64(14083474382660075587),
                UInt64(497972990124260204),
                UInt64(6402938128215603112),
                UInt64(13693620219233166443),
            ],
            [
                UInt64(13693620219233166443),
                UInt64(7544128764858708647),
                UInt64(16752734351767937178),
                UInt64(894686257712452943),
                UInt64(16979159081217608532),
                UInt64(497972990124260204),
                UInt64(16979159081217608532),
                UInt64(13693620219233166443),
            ],
            [
                UInt64(3886058366251988308),
                UInt64(2459556456043040856),
                UInt64(14949115524939271497),
                UInt64(16979159081217608532),
                UInt64(2459556456043040856),
                UInt64(2910847469092877641),
            ],
            [
                UInt64(16611638556062755315),
                UInt64(16073469715685224642),
                UInt64(2459556456043040856),
                UInt64(8577617734569477887),
            ],
            [
                UInt64(17249331718081800710),
                UInt64(17249331718081800710),
                UInt64(4717192585103300738),
                UInt64(16702139924907172944),
                UInt64(16120906087753203201),
            ],
            [
                UInt64(16763147903080445106),
                UInt64(2459556456043040856),
                UInt64(10870518025010716826),
                UInt64(4074079257407874828),
            ],
            [
                UInt64(5504668743038732884),
                UInt64(5504668743038732884),
                UInt64(16979159081217608532),
                UInt64(14238181299385194639),
            ],
        ],
        [
            [
                UInt64(1179939303892098434),
                UInt64(4571069378316221647),
                UInt64(2399147307000842752),
                UInt64(12802901843474226636),
                UInt64(1396719678728129274),
                UInt64(10236388974682907853),
                UInt64(9274096886676074600),
                UInt64(1179939303892098434),
            ],
            [
                UInt64(1179939303892098434),
                UInt64(4571069378316221647),
                UInt64(2399147307000842752),
                UInt64(12802901843474226636),
                UInt64(16272212624630344641),
                UInt64(10236388974682907853),
                UInt64(16272212624630344641),
                UInt64(1179939303892098434),
            ],
            [
                UInt64(5830667296718441835),
                UInt64(7717277598844458017),
                UInt64(7061612577645540187),
                UInt64(16272212624630344641),
                UInt64(7717277598844458017),
                UInt64(4314919145209962260),
            ],
            [
                UInt64(13306302001514394502),
                UInt64(14877699452063645951),
                UInt64(7717277598844458017),
                UInt64(1498882108355879989),
            ],
            [
                UInt64(16868781471191563673),
                UInt64(16868781471191563673),
                UInt64(14314494414393364404),
                UInt64(1966918021431964917),
                UInt64(2823000222935620417),
            ],
            [
                UInt64(785550873767737838),
                UInt64(7717277598844458017),
                UInt64(14162022471763640748),
                UInt64(3594141957458043626),
            ],
            [
                UInt64(16083683004499262202),
                UInt64(16083683004499262202),
                UInt64(16272212624630344641),
                UInt64(2642892396504302572),
            ],
        ],
    ]


def _values(hashes: Series) -> List[UInt64]:
    return hashes._data[Column[UInt64]].to_list()


def test_nested_rows_hash_to_recorded_values() raises:
    var cases = _cases()
    var seeds = _seeds()
    var recorded = _recorded()
    for s in range(len(seeds)):
        for c in range(len(cases)):
            var got = hash_values(cases[c], seeds[s])
            assert_true(got.dtype() == DataType.UINT64)
            assert_equal(got.null_count(), 0)
            var values = _values(got)
            var what = cases[c].name() + String(" seed ", s)
            assert_equal(len(values), len(recorded[s][c]), what)
            for row in range(len(values)):
                assert_equal(
                    values[row], recorded[s][c][row], what + String(" ", row)
                )
    # What the recorded values say about equal keys: the arrays [1, -0.0]
    # and [1, 0.0] are one key, a null struct is not a struct of nulls,
    # and a seed changes every hash.
    assert_equal(recorded[0][6][0], recorded[0][6][1])
    assert_equal(recorded[0][1][4], recorded[0][1][6])
    assert_true(recorded[0][1][4] != recorded[0][0][4])
    assert_true(recorded[0][0][0] != recorded[1][0][0])


def test_nested_rows_hash_as_their_key_bytes() raises:
    # The key bytes held as a string column hash through the string path:
    # the two must agree on every row, in every layout.
    var seeds = _seeds()
    for given in _cases():
        var n = len(given)
        var layouts: List[Series] = [
            given.copy(),
            given.slice(1, n - 2),
            Series._from_chunks(
                [given.slice(0, 1), given.slice(1, 2), given.slice(3, n - 3)]
            ),
        ]
        for layout in layouts:
            for seed in seeds:
                var got = _values(hash_values(layout, seed))
                var expected = _values(
                    hash_values(encode_nested_keys(layout), seed)
                )
                assert_equal(len(got), len(expected), given.name())
                for row in range(len(got)):
                    assert_equal(got[row], expected[row], given.name())


def test_chunked_and_sliced_rows_hash_as_contiguous_rows() raises:
    var seed = UInt64(7)
    for given in _cases():
        var n = len(given)
        var whole = _values(hash_values(given, seed))
        var sliced = _values(hash_values(given.slice(2, n - 3), seed))
        for row in range(len(sliced)):
            assert_equal(sliced[row], whole[row + 2], given.name())
        var chunked = Series._from_chunks(
            [given.slice(0, 2), given.slice(2, 0), given.slice(2, n - 2)]
        )
        assert_true(chunked.is_chunked())
        var parts = _values(hash_values(chunked, seed))
        assert_equal(len(parts), n)
        for row in range(n):
            assert_equal(parts[row], whole[row], given.name())
    # Flat columns take the same route, chunk by chunk.
    for field in _mixed_fields():
        var n = len(field)
        var whole = _values(hash_values(field, seed))
        var chunked = Series._from_chunks(
            [field.slice(0, 3), field.slice(3, n - 3)]
        )
        var parts = _values(hash_values(chunked, seed))
        for row in range(n):
            assert_equal(parts[row], whole[row], field.name())


def test_struct_fields_in_chunks_hash_as_contiguous_fields() raises:
    # A struct whose fields are cut at different rows, as a frame built
    # from appended pieces packs them.
    var fields = _mixed_fields()
    var whole = _values(
        hash_values(Series("p", StructColumn(fields.copy())), 7)
    )
    var cut = List[Series]()
    for k in range(len(fields)):
        var at = 1 + k % 6
        cut.append(
            Series._from_chunks(
                [fields[k].slice(0, at), fields[k].slice(at, 8 - at)]
            )
        )
    var parts = _values(hash_values(Series("p", StructColumn(cut^)), 7))
    for row in range(8):
        assert_equal(parts[row], whole[row])
