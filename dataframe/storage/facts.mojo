"""Synchronized facts about an immutable buffer's values.

Progression is an atomic, best-effort cache: concurrent callers may compute
the same fact, then publish the same answer. They never hold a lock while
running worker jobs. The cell lives inside the buffer it describes
(`_BufferData.facts`), so every column and window onto the buffer reads one
answer and a new buffer costs no allocation for it; `_Buffer.writable`
clears it before the values change in place, and a private copy starts
with a fresh one. A buffer's segment statistics live with the buffer too
(`_BufferData.publish_statistics`).
"""
from std.atomic import Atomic
from std.memory import Pointer


struct _BufferFacts(Movable):
    # 0 unknown, 1 the values ascend by one positive step, 2 they do not.
    # About the values only: a column's validity is checked by its reader.
    var _progression: Atomic[Int64]

    def __init__(out self):
        self._progression = Atomic[Int64](0)

    def progression_state(self) -> Int:
        return Int(self._progression.load())

    def publish_progression(self, progression: Bool):
        # A typed field pointer provides interior mutability without assuming
        # the layout of this struct. It is used only within the live cell.
        var cell = Pointer(to=self._progression).unsafe_mut_cast[True]()
        cell[].store(Int64(1 if progression else 2))

    def _forget(self):
        """Only while the buffer has one holder (`_Buffer.writable`)."""
        var cell = Pointer(to=self._progression).unsafe_mut_cast[True]()
        cell[].store(0)
