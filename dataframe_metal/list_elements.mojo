from dataframe import Column, ListColumn, Series
from dataframe.storage.boolean import BoolColumn


def boolean_elements(column: ListColumn, values: List[Int32]) raises -> Series:
    var child = column.child()
    ref physical = child._data[Column[Int32]]
    var flags = List[Bool](capacity=len(values))
    var valid = List[Bool](capacity=len(values))
    for row in range(len(column)):
        if column._valid(row):
            for index in range(column._start(row), column._end(row)):
                flags.append(Bool(values[len(flags)]))
                valid.append(physical._valid(index))
    return Series("item", BoolColumn(flags, valid))
