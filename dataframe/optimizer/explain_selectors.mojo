"""Resolve the selectors of a plan's select and with_columns nodes to the
columns they name, so `explain` shows those columns."""
from dataframe.expr import is_expanding
from dataframe.optimizer.aggregate_functions import plan_silence_functions
from dataframe.planning.context import QueryContext
from dataframe.planning.model import SELECT, WITH_COLUMNS
from dataframe.selector_expansion import expand_all


def plan_expand_selectors(mut self: QueryContext):
    """Expand the selectors of each select and with_columns against its
    input's schema, so `explain` names the columns they resolve to. Only
    types are derived (no rows are read and no user function is called).
    A node whose input does not bind keeps its selectors; running it
    reports the error."""
    var selecting = False
    for node in self._nodes:
        if node.kind == SELECT or node.kind == WITH_COLUMNS:
            for e in node.exprs:
                for part in e._nodes:
                    selecting = selecting or is_expanding(part.op)
    if not selecting:
        return
    var typed = self.copy()
    plan_silence_functions(typed)
    for i in range(len(self._nodes)):
        var kind = self._nodes[i].kind
        if kind != SELECT and kind != WITH_COLUMNS:
            continue
        try:
            var columns = (
                typed._execute(self._nodes[i].left, True)
                .clear()
                ._columns.copy()
            )
            self._nodes[i].exprs = expand_all(self._nodes[i].exprs, columns)
        except:
            pass
