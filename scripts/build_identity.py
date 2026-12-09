"""Stable source/compiler identities stamped into built packages.

The CPU identity covers the `dataframe` sources and the lockfile. The Metal
identity is kept separate and builds on it: changing a kernel or the provider
must invalidate measured Metal costs even when CPU sources are unchanged.
Generated identity files cannot hash themselves, so both skip them.
"""
import hashlib
from pathlib import Path

GENERATED = "_build_identity.mojo"
METAL_SOURCES = ("dataframe_metal", "dataframe_provider")
# Everything a built package depends on. A change under any of these means
# the package no longer matches the checked-out revision.
PACKAGE_INPUTS = (
    "dataframe",
    "dataframe_provider",
    "dataframe_metal",
    "providers",
    "scripts/build_package.py",
    "scripts/build_identity.py",
    "pixi.lock",
)


def cpu_build_id(root: Path, compiler: str, flags: tuple[str, ...] = ()) -> str:
    digest = hashlib.sha256(b"dataframe-cpu-build-v1\0")
    for source in sorted((root / "dataframe").rglob("*.mojo")):
        if source.name == GENERATED:
            continue
        digest.update(str(source.relative_to(root)).encode() + b"\0")
        digest.update(source.read_bytes() + b"\0")
    digest.update((root / "pixi.lock").read_bytes())
    digest.update(compiler.encode() + b"\0")
    for flag in flags:
        digest.update(flag.encode() + b"\0")
    return digest.hexdigest()


def identity_source(identity: str) -> str:
    return ('"""Packaged CPU source/compiler/settings identity."""\n'
            f'comptime CPU_BUILD_ID = "{identity}"\n')


def metal_build_id(
    root: Path, compiler: str, flags: tuple[str, ...] = ()
) -> str:
    digest = hashlib.sha256(b"dataframe-metal-build-v1\0")
    digest.update(cpu_build_id(root, compiler, flags).encode() + b"\0")
    for directory in METAL_SOURCES:
        for source in sorted((root / directory).rglob("*.mojo")):
            if source.name == GENERATED:
                continue
            digest.update(source.relative_to(root).as_posix().encode() + b"\0")
            digest.update(source.read_bytes() + b"\0")
    return digest.hexdigest()


def metal_identity_source(identity: str) -> str:
    if len(identity) != 64 or any(
        c not in "0123456789abcdef" for c in identity
    ):
        raise ValueError("Metal build identity must be a SHA256 hex digest")
    return (
        '"""Packaged Metal source/compiler/settings identity."""\n'
        f'comptime METAL_BUILD_ID = "{identity}"\n'
    )
