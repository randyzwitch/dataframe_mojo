"""Exact-package identity check shared by the final native executables."""
from std.os import getenv
from dataframe_metal.accelerator.gpu.identity import runtime_build_id
from dataframe_metal.accelerator.gpu.target import METAL_TARGET


def checked_identity() raises -> String:
    comptime assert METAL_TARGET, "Apple GPU required"
    var actual = runtime_build_id()
    var configured = getenv("DATAFRAME_FINAL_RUNTIME_BUILD_ID")
    if (
        not actual.startswith("dataframe-mojo-metal-v2;cpu=")
        or configured != actual
    ):
        raise Error("Final worker does not use the expected packaged runtime")
    return actual^
