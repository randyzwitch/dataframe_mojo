"""Compact, shared state for direct grouped dictionary reductions."""
from dataframe import DataFrame, DataType, Expr
from dataframe.expr import COUNT, LEN, MAX, MEAN, MIN, SUM
from .multi_plan import ReductionOutput


@fieldwise_init
struct DictionaryProjection(Copyable, Movable):
    var outputs: List[ReductionOutput]
    var offsets: List[Int]
    var needs_sum: List[Bool]
    var needs_count: List[Bool]
    var needs_min: List[Bool]
    var needs_max: List[Bool]
    var needs_rows: Bool
    var wide_extrema: Bool
    var stride: Int


def project_dictionary(
    keys: List[String], frame: DataFrame, expressions: List[Expr]
) raises -> DictionaryProjection:
    var names = frame.columns()
    var sums = List[Bool](length=frame.width() - len(keys), fill=False)
    var counts = List[Bool](length=len(sums), fill=False)
    var minima = List[Bool](length=len(sums), fill=False)
    var maxima = List[Bool](length=len(sums), fill=False)
    var outputs = List[ReductionOutput]()
    var needs_rows = False
    for expr in expressions:
        ref aggregate = expr._nodes[1]
        ref name = expr._nodes[0].text
        var field = -1
        if aggregate.op != LEN:
            if name in keys:
                # Within a group a key is either valid for every row or none.
                field = -2 - keys.index(name)
            else:
                field = names.index(name) - len(keys)
                if (
                    aggregate.op in [COUNT, MEAN, MIN, MAX]
                    or aggregate.min_count > 0
                ):
                    counts[field] = True
                if aggregate.op == SUM or aggregate.op == MEAN:
                    sums[field] = True
                elif aggregate.op == MIN:
                    minima[field] = True
                elif aggregate.op == MAX:
                    maxima[field] = True
        needs_rows = needs_rows or field < 0
        outputs.append(
            ReductionOutput(
                field, expr._name.copy(), aggregate.op, aggregate.min_count
            )
        )
    var offsets = List[Int]()
    # Each occupied slot has a first-row ticket and an optional row count.
    var stride = 1 + Int(needs_rows)
    var wide_extrema = False
    for i in range(len(sums)):
        offsets.append(stride)
        var extrema = Int(minima[i]) + Int(maxima[i])
        var dtype = frame._columns[len(keys) + i].dtype()
        var wide = extrema > 0 and dtype == DataType.INT64
        # Both Float32 extrema share the sign and row of the earliest zero.
        var zero_ticket = extrema > 0 and dtype == DataType.FLOAT32
        wide_extrema = wide_extrema or wide
        # Aliases share the same extrema and the same non-null count.
        stride += (
            Int(counts[i])
            + 3 * Int(sums[i])
            + Int(zero_ticket)
            + (1 + Int(wide)) * extrema
        )
    return DictionaryProjection(
        outputs^,
        offsets^,
        sums^,
        counts^,
        minima^,
        maxima^,
        needs_rows,
        wide_extrema,
        stride,
    )
