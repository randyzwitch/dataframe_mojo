"""A schema-only input for the existing Metal expression matchers."""
from dataframe import DataFrame, LazyFrame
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
