#!/usr/bin/env python3
"""Reuse native engine packages and objects across local builds and tests."""
import fcntl
import hashlib
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
ENTRIES = ROOT / "native/engine"
CACHE = ROOT / "build/native-engine"


def package_sources(provider):
    packages = {
        "dataframe": ROOT / "dataframe",
        "dataframe_provider": ROOT / "dataframe_provider",
    }
    if provider == "cpu":
        packages["dataframe_provider"] = ROOT / "providers/cpu/dataframe_provider"
    else:
        packages["dataframe_metal"] = ROOT / "dataframe_metal"
    return packages


def digest(values):
    result = hashlib.sha256()
    for value in values:
        result.update(len(value).to_bytes(8, "big"))
        result.update(value)
    return result.hexdigest()


def package_key(packages, provider, version, metal):
    settings = (
        provider, version, str(metal), platform.machine(), platform.node(),
        str(Path(shutil.which("mojo")).resolve()),
        os.environ.get("MODULAR_HOME", ""),
    )
    parts = [value.encode() for value in settings]
    parts.extend((Path(__file__).read_bytes(), (ROOT / "pixi.lock").read_bytes()))
    for name, folder in packages.items():
        for source in sorted(folder.rglob("*.mojo")):
            relative = Path(name) / source.relative_to(folder)
            parts.extend((relative.as_posix().encode(), source.read_bytes()))
    return digest(parts)


def cached_artifact(directory, key, build):
    directory.mkdir(parents=True, exist_ok=True)
    dest = directory / key
    with (directory / (key + ".lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not dest.exists():
            with tempfile.TemporaryDirectory(dir=directory) as tmp:
                stage = Path(tmp) / key
                build(stage)
                stage.rename(dest)
    return dest


def precompiled_packages(stage, packages, provider, version, metal, package_id):
    def build(output):
        output.mkdir()
        src = output.parent / "src"
        snapshot = {}
        for name, source in packages.items():
            snapshot[name] = src / name
            shutil.copytree(source, snapshot[name])
        if package_key(snapshot, provider, version, metal) != package_id:
            raise RuntimeError("Engine sources changed during compilation. Retry the build.")
        config = src / "dataframe/_native_config.mojo"
        config.write_text(
            f"comptime SHARED_ENGINE = True\ncomptime METAL_OBJECTS = {metal}\n"
        )
        for name in packages:
            subprocess.run(
                ["mojo", "precompile", "-I", src, src / name,
                 "-o", output / (name + ".mojoc")],
                check=True,
            )

    artifacts = cached_artifact(CACHE / "packages", package_id, build)
    for name in packages:
        path = name + ".mojoc"
        os.link(artifacts / path, stage / path)
    return artifacts


def native_object(stage, entry, contents, packages, package_id, flags, env):
    # Entry point files only import the precompiled engine packages. Keep all
    # Mojo objects in one package generation so copies of types and generic
    # functions in separate objects agree when the consumer links them.
    key = digest((package_id.encode(), entry.name.encode(), contents))

    def build(obj):
        source = obj.with_name(entry.name)
        source.write_bytes(contents)
        subprocess.run(
            ["mojo", "build", "-O3", "-j", "1", "--emit", "object",
             *flags, "-I", packages, source, "-o", obj],
            check=True, env=env,
        )

    obj = cached_artifact(CACHE / "objects", key + ".o", build)
    target = stage / (entry.stem + ".o")
    os.link(obj, target)
    return target


def build_engine(stage, provider, version, metal, package_id, sources):
    stage.mkdir()
    packages = precompiled_packages(
        stage, package_sources(provider), provider, version, metal, package_id,
    )
    flags = ["--target-accelerator", "metal:1"] if metal else []
    env = os.environ.copy()
    if metal:
        env.update(MallocNanoZone="0", MallocSpaceEfficient="1")
    objects = []
    for entry, contents in sources.items():
        if entry.suffix == ".mojo":
            objects.append(
                native_object(stage, entry, contents, packages, package_id, flags, env)
            )
    glue = stage / "entries.o"
    glue_source = stage / "entries.c"
    glue_source.write_bytes(sources[ENTRIES / "entries.c"])
    definitions = ["-DDATAFRAME_NATIVE_METAL"] if metal else []
    subprocess.run(
        ["cc", "-O2", *definitions, "-c", glue_source, "-o", glue], check=True,
    )
    objects.append(glue)
    subprocess.run(["ar", "rcs", stage / "engine.a", *objects], check=True)
    glue_source.unlink()
    for obj in objects:
        obj.unlink()


def entry_sources(metal):
    return {
        entry: entry.read_bytes()
        for entry in sorted(ENTRIES.iterdir())
        if entry.name == "entries.c" or (
            entry.suffix == ".mojo"
            and (metal or not entry.stem.startswith("metal_"))
        )
    }


def engine(provider, metal):
    version = subprocess.check_output(["mojo", "--version"], text=True)
    packages = package_sources(provider)
    package_id = package_key(packages, provider, version, metal)
    sources = entry_sources(metal)
    parts = [package_id.encode()]
    for path, contents in sources.items():
        parts.extend((path.name.encode(), contents))
    key = digest(parts)

    def build(stage):
        build_engine(stage, provider, version, metal, package_id, sources)
        if (package_key(packages, provider, version, metal) != package_id
                or entry_sources(metal) != sources):
            raise RuntimeError("Engine sources changed during compilation. Retry the build.")

    return cached_artifact(CACHE, key, build)


def compile_program(args, artifacts, metal):
    flags = ["--target-accelerator", "metal:1"] if metal else []
    env = os.environ.copy()
    if metal:
        env.update(MallocNanoZone="0", MallocSpaceEfficient="1")
    subprocess.run(["mojo", "build", "-O3", "-j", "1", *flags, "-I", artifacts,
                    "-Xlinker", artifacts / "engine.a", "-Xlinker", "-lm", *args],
                   check=True, env=env)


def main(args):
    if args == ["--version"]:
        os.execvp("mojo", ["mojo", "--version"])
    if not args or args[0] not in ("build", "examples"):
        raise SystemExit("Usage: native_build.py examples | build [Mojo build arguments]")
    includes = [Path(value).resolve() for flag, value in zip(args, args[1:]) if flag == "-I"]
    provider = "cpu" if ROOT / "providers/cpu" in includes else "metal"
    metal = provider == "metal" and platform.system() == "Darwin" and platform.machine() == "arm64"
    artifacts = engine(provider, metal)
    if args[0] == "examples":
        for name in ("sales", "expressions", "read_csv", "sql"):
            compile_program(["-I", ROOT, ROOT / "examples" / (name + ".mojo"),
                             "-o", ROOT / "build" / name], artifacts, metal)
    else:
        compile_program(args[1:], artifacts, metal)


if __name__ == "__main__":
    try:
        main(sys.argv[1:])
    except subprocess.CalledProcessError as error:
        sys.exit(error.returncode)
