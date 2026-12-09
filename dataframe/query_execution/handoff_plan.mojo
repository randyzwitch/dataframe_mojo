"""Build a provider-neutral handoff region over its input columns."""

from std.collections import Optional
from dataframe.frame import DataFrame
from dataframe.io.csv import CsvSchema
from dataframe.planning.context import QueryContext, _context_supports
from dataframe.planning.model import FILTER, SORT
from dataframe.planning.node_builders import _frame_scan_node


def plan_handoff_input(self: QueryContext, index: Int) -> Tuple[Int, List[Int]]:
    """The input below node `index` and its filters: the node offered
    with the filters directly beneath it, outermost first."""
    var filters = List[Int]()
    var input = self._nodes[index].left
    while input >= 0 and self._nodes[input].kind == FILTER:
        filters.append(input)
        input = self._nodes[input].left
    return (input, filters^)


def plan_handoff_plan(
    self: QueryContext,
    index: Int,
    filters: List[Int],
    columns: DataFrame,
    build: Optional[DataFrame] = None,
) -> QueryContext:
    """Node `index` and its filters as a plan over `columns`, the
    input's result: what a provider receives, columns in."""
    var region = self.with_input(columns)
    for f in reversed(range(len(filters))):
        region = region.push(self._nodes[filters[f]].copy())
    if build:
        var node = self._nodes[index].copy()
        node.left = len(region._nodes) - 1
        region._frames.append(build.value().copy())
        region._schemas.append(Optional[CsvSchema]())
        region._nodes.append(_frame_scan_node(slot=1))
        node.right = len(region._nodes) - 1
        region._nodes.append(node^)
        return region^
    return region.push(self._nodes[index].copy())


def plan_supported_handoff(
    self: QueryContext,
    index: Int,
    mut filters: List[Int],
    schema: DataFrame,
    build: Optional[DataFrame] = None,
    *,
    allow_split_sort: Bool,
) -> Optional[QueryContext]:
    """Prefer a fused offer; a forced sort can also consume its filtered input."""
    var region = plan_handoff_plan(self, index, filters, schema, build)
    if _context_supports(region):
        return region^
    if allow_split_sort and filters and self._nodes[index].kind == SORT:
        # Filtering preserves column names and types. Probe just the sort
        # without running the predicates or materializing any source rows.
        var sort = plan_handoff_plan(self, index, List[Int](), schema)
        if _context_supports(sort):
            filters.clear()
            return sort^
    return None
