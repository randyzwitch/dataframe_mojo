"""Schema-only matching of Metal filtered reduction regions."""
from std.math import isinf
from std.utils.numerics import inf, isnan
from dataframe.dtype import DataType
from dataframe.frame import DataFrame
from dataframe.expr import (
    AND,
    COL,
    EQ,
    Expr,
    GE,
    GT,
    LE,
    LIT_FLOAT,
    LIT_INT,
    LT,
    SUM,
    UNTYPED,
    WHEN,
    col,
    subtree,
)
from dataframe.lazy import FILTER, LazyFrame, SCAN_FRAME, SELECT


def supported_dtype(dtype: DataType) -> Bool:
    return (
        dtype == DataType.INT32
        or dtype == DataType.INT64
        or dtype == DataType.FLOAT32
    )


struct FilterSum(Copyable, Movable):
    """An accepted `select(col(c).sum())` over range filters on `c`."""

    var column: String
    var output: String
    var filter_column: String
    var filter_dtype: DataType
    var dtype: DataType
    var min_count: Int
    var filtered: Bool
    # Integer columns: the inclusive range kept.
    var low: Int64
    var high: Int64
    # Float32 columns: the range kept, with bit 0 making `low_float`
    # inclusive and bit 1 `high_float`.
    var low_float: Float32
    var high_float: Float32
    var inclusive: UInt32

    def __init__(out self, column: String, output: String, dtype: DataType):
        self.column = column
        self.output = output
        self.filter_column = column
        self.filter_dtype = dtype
        self.dtype = dtype
        self.min_count = 0
        self.filtered = False
        self.low = Int64.min
        self.high = Int64.max
        self.low_float = -inf[DType.float32]()
        self.high_float = inf[DType.float32]()
        self.inclusive = 3

    def _narrow(mut self, op: Int, integer: Int64, floating: Float64) -> Bool:
        """Keep only values satisfying `c <op> literal`; False when the
        literal cannot be represented exactly in the column's type."""
        self.filtered = True
        if self.filter_dtype == DataType.FLOAT32:
            var bound = floating.cast[DType.float32]()
            if isnan(bound) or bound.cast[DType.float64]() != floating:
                return False
            # +inf inclusive marks a range with no upper bound, which keeps
            # NaN (above every number); an infinite literal is left to the
            # CPU.
            if isinf(bound):
                return False
            if op == GT or op == GE or op == EQ:
                var exclusive = op == GT
                if bound > self.low_float or (
                    bound == self.low_float and exclusive
                ):
                    self.low_float = bound
                    self.inclusive = (self.inclusive & 2) | (
                        UInt32(0) if exclusive else UInt32(1)
                    )
            if op == LT or op == LE or op == EQ:
                var exclusive = op == LT
                if bound < self.high_float or (
                    bound == self.high_float and exclusive
                ):
                    self.high_float = bound
                    self.inclusive = (self.inclusive & 1) | (
                        UInt32(0) if exclusive else UInt32(2)
                    )
            return True
        var lowest = Int64(
            Int32.min
        ) if self.filter_dtype == DataType.INT32 else (Int64.min)
        var highest = Int64(
            Int32.max
        ) if self.filter_dtype == DataType.INT32 else (Int64.max)
        if integer < lowest or integer > highest:
            return False
        if op == GT:
            if integer == highest:
                self.low = highest
                self.high = lowest
                return True
            self.low = max(self.low, integer + 1)
        elif op == GE:
            self.low = max(self.low, integer)
        elif op == LT:
            if integer == lowest:
                self.low = highest
                self.high = lowest
                return True
            self.high = min(self.high, integer - 1)
        elif op == LE:
            self.high = min(self.high, integer)
        else:
            self.low = max(self.low, integer)
            self.high = min(self.high, integer)
        return True


def _predicate(mut plan: FilterSum, predicate: Expr, at: Int) raises -> Bool:
    """Narrow `plan` by the predicate subtree rooted at node `at`."""
    ref node = predicate._nodes[at]
    if node.op == AND:
        return _predicate(plan, predicate, node.left) and _predicate(
            plan, predicate, node.right
        )
    if not (
        node.op == GT
        or node.op == GE
        or node.op == LT
        or node.op == LE
        or node.op == EQ
    ):
        return False
    var column = node.left
    var literal = node.right
    var op = node.op
    if predicate._nodes[column].op != COL:
        column = node.right
        literal = node.left
        if op == GT:
            op = LT
        elif op == GE:
            op = LE
        elif op == LT:
            op = GT
        elif op == LE:
            op = GE
    ref left = predicate._nodes[column]
    ref right = predicate._nodes[literal]
    if left.op != COL or left.text != plan.filter_column:
        return False
    if plan.filter_dtype.is_temporal() or right.text != UNTYPED:
        # lit(Int64) uses the default integer node. Narrower numbers
        # and temporal ticks carry explicit dtype metadata. Do not
        # silently coerce typed operands across a promotion boundary.
        var default_integer = (
            right.op == LIT_INT
            and not right.text
            and len(right.dtypes) == 0
            and plan.filter_dtype == DataType.INT64
        )
        if not default_integer and (
            len(right.dtypes) != 1
            or not right.dtypes[0]
            or right.dtypes[0].value() != plan.filter_dtype
        ):
            return False
    if right.op == LIT_INT:
        if plan.filter_dtype == DataType.FLOAT32:
            return plan._narrow(op, 0, Float64(right.integer))
        return plan._narrow(op, right.integer, 0)
    if right.op == LIT_FLOAT and plan.filter_dtype == DataType.FLOAT32:
        return plan._narrow(op, 0, right.floating)
    return False


def plan_sum(total: Expr, frame: DataFrame) raises -> Optional[FilterSum]:
    """Match the same scalar expression against a host frame or an empty schema."""
    if len(total._nodes) != 2:
        return None
    if total._nodes[0].op != COL or total._nodes[1].op != SUM:
        return None
    var name = total._nodes[0].text
    if name not in frame.columns():
        return None
    var dtype = frame.column(name).dtype()
    if not (
        dtype == DataType.INT32
        or dtype == DataType.INT64
        or dtype == DataType.FLOAT32
    ):
        return None
    var plan = FilterSum(name, total._name, dtype)
    plan.min_count = total._nodes[1].min_count
    return plan^


def plan_region(region: LazyFrame) raises -> Optional[FilterSum]:
    """The accepted shape of `region`, or None to leave it on the CPU."""
    var nodes = len(region._plan._nodes)
    if nodes < 2 or region._plan._nodes[0].kind != SCAN_FRAME:
        return None
    ref root = region._plan._nodes[nodes - 1]
    if root.kind != SELECT or len(root.exprs) != 1:
        return None
    ref total = root.exprs[0]
    var frame = region._plan._frames[
        region._plan._nodes[0].source_slot()
    ].copy()
    var accepted = plan_sum(total, frame)
    if not accepted:
        return None
    var plan = accepted.take()
    var filter_name = String()
    for i in range(1, nodes - 1):
        for expression in region._plan._nodes[i].exprs:
            for expr_node in expression._nodes:
                if expr_node.op == COL:
                    if filter_name and filter_name != expr_node.text:
                        return None
                    filter_name = expr_node.text.copy()
    if filter_name:
        if filter_name not in frame.columns():
            return None
        var filter_dtype = frame.column(filter_name).dtype()
        if not supported_dtype(filter_dtype):
            return None
        plan.filter_column = filter_name
        plan.filter_dtype = filter_dtype
    for i in range(1, nodes - 1):
        ref node = region._plan._nodes[i]
        if node.kind != FILTER or len(node.exprs) != 1:
            return None
        if not _predicate(plan, node.exprs[0], len(node.exprs[0]._nodes) - 1):
            return None
    return plan^


def plan_handoff_sum(region: LazyFrame) raises -> Optional[FilterSum]:
    """Lower one implicit-null conditional SUM to the native range scan.

    Dropping a false or null predicate has the same effect as supplying a
    null to SUM. This only applies to a lone aggregate. Other fields in a
    bundle, or a join consuming a filter, may still need the rejected rows.
    """
    var ordinary = plan_region(region)
    ref nodes = region._plan._nodes
    if (
        ordinary
        or len(nodes) != 2
        or nodes[0].kind != SCAN_FRAME
        or nodes[0].source_failure
        or nodes[1].kind != SELECT
        or nodes[1].left != 0
        or len(nodes[1].exprs) != 1
    ):
        return ordinary^
    ref expr = nodes[1].exprs[0]
    ref tree = expr._nodes
    var last = len(tree) - 1
    if last < 3 or tree[last].op != SUM or tree[last].left != last - 1:
        return None
    ref branch = tree[last - 1]
    if (
        branch.op != WHEN
        or branch.extra != -1
        or branch.left != last - 3
        or branch.right != last - 2
        or tree[branch.right].op != COL
    ):
        return None
    # Delegate dtype checks, exact literal conversion, bounds and null
    # handling to the same matcher as an explicit filter followed by SUM.
    ref frame = region._plan._frames[nodes[0].source_slot()]
    var offered = LazyFrame(_context=region._plan.with_input(frame))
    var value = col(tree[branch.right].text)
    var selected = offered.filter(subtree(expr, branch.left)).select(
        value.sum(min_count=tree[last].min_count).alias(expr._name)
    )
    return plan_region(selected)
