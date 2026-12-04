"""Provider-neutral requested execution settings attached to dispatch copies.

This additive envelope leaves existing provider trait and module signatures
unchanged. Requested stream batches are not global expression batches.
"""


from std.atomic import Atomic


# A checked reservation can decline the query. Other allocation and driver
# failures remain errors.
comptime DEVICE_MEMORY_BUDGET_ERROR = "Accelerator query exceeds memory budget before submission"
comptime DEVICE_MEMORY_BUDGET_REASON = "device_memory_budget"


def is_device_memory_budget_error(error: Error) -> Bool:
    return String(error) == DEVICE_MEMORY_BUDGET_ERROR


struct DefaultDeviceMemoryLimit(Movable):
    """One provider-resolved default shared by automatic regions of a collect."""

    var value: Atomic[Int64]

    def __init__(out self):
        # -1 is a configured unlimited request. -2 has not been resolved.
        self.value = Atomic[Int64](-2)


@fieldwise_init
struct ExecutionSettings(Copyable):
    var optimize: Bool
    var streaming: Bool
    var batch_size: Int
