"""Typed entry points shared by native objects built with the same Mojo SDK."""
from dataframe._native_config import SHARED_ENGINE, METAL_OBJECTS
from std.ffi import external_call
from std.memory import Pointer


def linked[
    Signature: TrivialRegisterPassable, name: StaticString
]() -> Signature:
    var address = external_call[name, Int]()
    return Pointer(to=address).unsafe_bitcast[Signature]()[]


def function_address[
    Signature: TrivialRegisterPassable
](target: Signature) -> Int:
    return Pointer(to=target).unsafe_bitcast[Int]()[]
