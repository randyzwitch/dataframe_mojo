#!/usr/bin/env python3
"""Build the engine once per checkout, toolchain and provider for examples and tests."""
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


def build_key(provider, compiler, metal):
    digest = hashlib.sha256()
    def add(value):
        digest.update(value)
        digest.update(b"\0")
    for value in (provider, compiler, str(metal), platform.machine(), platform.node(),
                  str(Path(shutil.which("mojo")).resolve())):
        add(value.encode())
    paths = [Path(__file__), ROOT / "pixi.lock", ENTRIES / "entries.c"]
    for folder in package_sources(provider).values():
        paths.extend(sorted(folder.rglob("*.mojo")))
    paths.extend(sorted(ENTRIES.rglob("*.mojo")))
    for path in paths:
        add(str(path.relative_to(ROOT)).encode())
        add(path.read_bytes())
    return digest.hexdigest()


def build_engine(stage, provider, metal):
    # Each producer compiles its own implementation and imports typed entry
    # points for the others. The consumer imports all of those entry points.
    src = stage / "src"
    packages = package_sources(provider)
    for name, source in packages.items():
        shutil.copytree(source, src / name)
    config = src / "dataframe/_native_config.mojo"
    config.write_text(f"comptime SHARED_ENGINE = True\ncomptime METAL_OBJECTS = {metal}\n")
    for name in packages:
        subprocess.run(["mojo", "precompile", "-I", src, src / name,
                        "-o", stage / (name + ".mojoc")], check=True)
    shutil.rmtree(src)
    flags = ["--target-accelerator", "metal:1"] if metal else []
    env = os.environ.copy()
    if metal:
        env.update(MallocNanoZone="0", MallocSpaceEfficient="1")
    objects = []
    for entry in sorted(ENTRIES.glob("*.mojo")):
        if entry.stem.startswith("metal_") and not metal:
            continue
        obj = stage / (entry.stem + ".o")
        subprocess.run(["mojo", "build", "-O3", "-j", "1", "--emit", "object",
                        *flags, "-I", stage, entry, "-o", obj], check=True, env=env)
        objects.append(obj)
    glue = stage / "entries.o"
    definitions = ["-DDATAFRAME_NATIVE_METAL"] if metal else []
    subprocess.run(["cc", "-O2", *definitions, "-c", ENTRIES / "entries.c", "-o", glue], check=True)
    objects.append(glue)
    subprocess.run(["ar", "rcs", stage / "engine.a", *objects], check=True)
    for obj in objects:
        obj.unlink()


def engine(provider, metal):
    version = subprocess.check_output(["mojo", "--version"], text=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    key = build_key(provider, version, metal)
    dest = CACHE / key
    with (CACHE / (key + ".lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not dest.is_dir():
            with tempfile.TemporaryDirectory(dir=CACHE) as tmp:
                stage = Path(tmp) / "engine"
                stage.mkdir()
                build_engine(stage, provider, metal)
                if build_key(provider, version, metal) != key:
                    raise RuntimeError("Engine sources changed during compilation. Retry the build.")
                stage.rename(dest)
    return dest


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
        for name in ("sales", "expressions", "read_csv"):
            compile_program(["-I", ROOT, ROOT / "examples" / (name + ".mojo"),
                             "-o", ROOT / "build" / name], artifacts, metal)
    else:
        compile_program(args[1:], artifacts, metal)


if __name__ == "__main__":
    try:
        main(sys.argv[1:])
    except subprocess.CalledProcessError as error:
        sys.exit(error.returncode)
