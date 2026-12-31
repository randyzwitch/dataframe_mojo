"""A schema-only input for the existing Metal expression matchers."""
from dataframe import DataFrame, LazyFrame, Expr, Series, DataType, col
from dataframe.expr import COL
from dataframe.io.csv import CsvSchema
from dataframe.planning.context import QueryContext
from dataframe.planning.node_builders import _frame_scan_node


def _execute(
    context: QueryContext, index: Int, schema: Bool, streaming: Bool, batch: Int
) raises -> DataFrame:
    raise Error("Resident plans have no host rows to execute")


def _collect(
    context: QueryContext, optimize: Bool, streaming: Bool, batch: Int
) raises -> DataFrame:
    raise Error("Resident plans cannot collect host rows")


def _supports(context: QueryContext) -> Bool:
    return False


def _estimate(context: QueryContext, rows: Int) -> Tuple[String, Float64]:
    return (String(), Float64(0))


def _handoff(context: QueryContext) raises -> DataFrame:
    raise Error("Resident plans cannot hand off host rows")


def resident_region(schema: DataFrame) -> LazyFrame:
    """Bind just the schema without registering the full lazy runtime.

    ResidentFrame owns execution and the only copy of the input rows. A
    default frame.lazy() would link runtime callbacks for the entire engine
    and expose a zero-row placeholder as if it were the real data.
    """
    return LazyFrame(
        _context=QueryContext(
            [_frame_scan_node(slot=0)],
            [schema.copy()],
            [Optional[CsvSchema]()],
            _execute,
            _collect,
            _supports,
            _estimate,
            _handoff,
        )
    )


def masked_region(
    schema: DataFrame,
    requested: List[Expr],
    keys: List[String] = List[String](),
    *,
    packed: Bool = False,
) raises -> LazyFrame:
    # Bind a private schema-only predicate. Never let a missing
    # user input accidentally bind to the internal mask.
    var names = schema.columns()
    for key in keys:
        if key not in names:
            raise Error("Unsupported resident group key")
    for expr in requested:
        for node in expr._nodes:
            if node.op == COL and node.text not in names:
                raise Error("Unknown resident summary input")
    var name = String("__resident_mask")
    while name in names:
        name += "_"
    if packed:
        var bits = schema.with_column(Series.full_null(name, DataType.BOOL, 0))
        return resident_region(bits).filter(col(name))
    var extended = schema.with_column(Series.full_null(name, DataType.INT32, 0))
    return resident_region(extended).filter(col(name) == 1)
