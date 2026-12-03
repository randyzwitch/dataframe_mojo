"""Provider-neutral requested execution settings attached to dispatch copies.

This additive envelope leaves existing provider trait and module signatures
unchanged. Requested stream batches are not global expression batches.
"""


from std.atomic import Atomic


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
