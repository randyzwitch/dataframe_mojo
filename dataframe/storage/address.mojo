"""Buffers a kernel may not be given. Kernels pass buffers as plain
addresses, with 0 for "none": no validity bitmap, no selection, no second
output."""


@always_inline
def optional_pointer[
    T: AnyType
](address: Int) -> Optional[Pointer[T, MutAnyOrigin]]:
    """The pointer at `address`, or none when it is 0. A `Pointer` cannot
    hold 0, and the type makes every reader say that the buffer is there."""
    if address == 0:
        return None
    return Pointer[T, MutAnyOrigin](unsafe_from_address=address)
