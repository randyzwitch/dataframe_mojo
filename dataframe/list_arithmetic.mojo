"""Element-wise arithmetic between two lists, or a list and a scalar,
evaluated as an expression over their elements."""
from dataframe.expr import col
from dataframe.kernels.list_transforms import _elements
from dataframe.kernels.list_vector import _Paired, _lists, _observed, _packed
from dataframe.series import Series
from dataframe.storage.nested import ListColumn


def list_arithmetic(
    op: Int, left: Series, right: Series, mask: List[Bool]
) raises -> Series:
    """Arithmetic `op` on the elements of two lists of one length, or of a
    list and its row's scalar. A row whose list is null is null, as is one
    `mask` leaves out; a null scalar makes its row's elements null."""
    if left.dtype().is_list_like() and right.dtype().is_list_like():
        var paired = _Paired(left, right, "list arithmetic", mask)
        var values = _element_arithmetic(op, paired.left, paired.right)
        return Series(
            "", ListColumn(paired.offsets.copy(), values^, paired.bits.copy())
        )
    var list_first = left.dtype().is_list_like()
    var lists = _lists(left if list_first else right)
    var scalar = right.copy() if list_first else left.copy()
    if len(lists) == 1 and len(scalar) != 1:
        lists = lists._broadcast(len(scalar))
    var n = len(lists)
    var valid = _observed(lists, lists, mask)
    var offsets = List[Int64](unsafe_uninit_length=n + 1)
    offsets[0] = 0
    var positions = List[Int]()
    var owners = List[Int]()
    for i in range(n):
        if len(valid) == 0 or valid[i]:
            var start = lists._start(i)
            for k in range(lists._physical_count(i)):
                if len(valid) > 0:
                    positions.append(start + k)
                owners.append(i if len(scalar) > 1 else 0)
        offsets[i + 1] = Int64(len(owners))
    var elements = _elements(lists) if len(valid) == 0 else (
        lists.child().take(positions)
    )
    var beside = scalar.take(owners)
    var values = _element_arithmetic(
        op, elements, beside
    ) if list_first else _element_arithmetic(op, beside, elements)
    return Series("", ListColumn(offsets^, values^, _packed(valid)))


def _element_arithmetic(op: Int, left: Series, right: Series) raises -> Series:
    """`left op right` as an expression over two columns evaluates it: the
    same promotion, overflow and division rules."""
    from dataframe.frame import DataFrame

    return (
        DataFrame([left.renamed("l"), right.renamed("r")])
        ._select_exprs([col("l")._binary(col("r"), op)])
        ._columns[0]
        .renamed("item")
    )
