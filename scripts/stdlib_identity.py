"""Identify the standard library selected by a locked Pixi Mojo compiler.

A normal fork build supplies a trusted JSON receipt with artifact_sha256,
repository, revision, and upstream_base. The consumer verifies the selected
artifact against the receipt. The build that produced the receipt establishes
the Git provenance. Absolute paths do not enter the portable identity.
"""
import configparser
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import shutil


def _sha256(value):
    return isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value) is not None


_CONDA_SUBDIRS = {
    ("Darwin", "arm64"): "osx-arm64",
    ("Linux", "aarch64"): "linux-aarch64",
    ("Linux", "x86_64"): "linux-64",
}


def _locked_archives(root, version):
    """Read the archive SHA for each supported platform's exact mojo-compiler entry."""
    platforms = "|".join(_CONDA_SUBDIRS.values())
    # Only unindented '- conda:' entries belong to the Pixi package table.
    records = re.finditer(
        rf"(?m)^- conda: (\S+/(?:{platforms})/mojo-compiler-{re.escape(version)}-[^/\s-]+\.conda)\n"
        r"((?:^[ \t]+[^\n]*\n)*)",
        (root / "pixi.lock").read_text(),
    )
    archives = {}
    for record in records:
        values = re.findall(r"(?m)^  sha256: ([0-9a-f]{64})$", record[2])
        if len(values) != 1 or record[1] in archives:
            raise ValueError(
                "Missing or ambiguous mojo-compiler archive hash in pixi.lock"
            )
        archives[record[1]] = values[0]
    return archives


def _locked_compiler(root, prefix, compiler):
    records = list((prefix / "conda-meta").glob("mojo-compiler-*.json"))
    if len(records) != 1:
        raise ValueError("Require one installed mojo-compiler Conda record")
    package = json.loads(records[0].read_text())
    subdir = _CONDA_SUBDIRS.get((platform.system(), platform.machine()))
    if (
        not subdir
        or package.get("subdir") != subdir
        or package.get("name") != "mojo-compiler"
        or compiler.split()[:2] != ["Mojo", package.get("version")]
        or not _sha256(package.get("sha256"))
    ):
        raise ValueError(
            "Compiler identity differs from its installed platform package"
        )
    url = package.get("url")
    if not isinstance(url, str) or not isinstance(package.get("build"), str):
        raise ValueError("Missing installed mojo-compiler archive identity")
    expected_tail = (
        f"/{subdir}/mojo-compiler-{package['version']}-{package['build']}.conda"
    )
    archives = _locked_archives(root, package["version"])
    if not url.endswith(expected_tail) or archives.get(url) != package["sha256"]:
        raise ValueError("Installed mojo-compiler archive does not match pixi.lock")
    stock = [
        row.get("sha256")
        for row in package.get("paths_data", {}).get("paths", [])
        if row.get("_path") == "lib/mojo/std.mojoc"
    ]
    if len(stock) != 1 or not _sha256(stock[0]):
        raise ValueError(
            "Missing original std.mojoc SHA256 in the locked Conda package"
        )
    return package["sha256"], stock[0]


def selected_stdlib(root: Path, compiler: str, provenance: Path | None = None) -> dict:
    """Read the selected binary and return portable package metadata and hash inputs."""
    driver = shutil.which("mojo")
    if not driver:
        raise ValueError("Cannot locate the active Mojo compiler")
    prefix = Path(driver).absolute().parent.parent
    archive, stock = _locked_compiler(root, prefix, compiler)
    override = os.environ.get("MODULAR_MOJO_MAX_IMPORT_PATH")
    if provenance is not None and not override:
        raise ValueError(
            "Fork stdlib provenance requires an explicit MODULAR_MOJO_MAX_IMPORT_PATH"
        )
    if override is None:
        home = os.environ.get("MODULAR_HOME")
        if not home:
            raise ValueError(
                "Activate the locked Pixi environment to resolve its Mojo configuration"
            )
        config = configparser.ConfigParser(interpolation=None)
        with (Path(home) / "modular.cfg").open() as stream:
            config.read_file(stream)
        override = config.get("mojo-max", "import_path")
    # Limit this contract to a precompiled std in the first configured import
    # directory. No inference from a later -I path, working directory or SDK.
    paths = [path for path in override.split(",") if path]
    if not paths:
        raise ValueError("No configured std.mojoc import directory")
    directory = Path(paths[0])
    names = {entry.name for entry in directory.iterdir()}
    if (
        "std.mojoc" not in names
        or not (directory / "std.mojoc").is_file()
        or "__init__.mojo" in names
        or "std.mojo" in names
        or (directory / "std" / "__init__.mojo").exists()
    ):
        raise ValueError(
            "First Mojo import directory must select std.mojoc without source collisions"
        )
    digest = hashlib.sha256((directory / "std.mojoc").read_bytes()).hexdigest()
    source = None
    if provenance is not None:
        receipt = json.loads(provenance.read_text())
        fields = ("artifact_sha256", "repository", "revision", "upstream_base")
        if not isinstance(receipt, dict) or any(
            not isinstance(receipt.get(k), str) for k in fields
        ):
            raise ValueError("Missing stdlib artifact SHA256 or full Git provenance")
        source = {k: receipt[k] for k in fields}
        source["repository"] = source["repository"].removesuffix(".git")
        if (
            source["artifact_sha256"] != digest
            or source["repository"]
            not in (
                "https://github.com/randyzwitch/modular",
                "https://github.com/modular/modular",
            )
            or any(
                not re.fullmatch("[0-9a-f]{40}", source[k])
                for k in ("revision", "upstream_base")
            )
        ):
            raise ValueError(
                "Fork std.mojoc differs from its receipt or lacks full Git provenance"
            )
    elif digest != stock:
        raise ValueError("Non-stock std.mojoc requires --stdlib-provenance")
    return {
        "artifact_sha256": digest,
        "compiler": compiler,
        "compiler_archive_sha256": archive,
        "source": source,
        "build_settings": [] if digest == stock else [f"mojo-stdlib-sha256={digest}"],
    }


def verify_stdlib(
    root: Path, compiler: str, producer: dict, provenance: Path | None = None
) -> None:
    """Check producer metadata against the worker compiler's effective stdlib before building."""
    worker = selected_stdlib(root, compiler, provenance)
    fields = ("artifact_sha256", "compiler", "source", "build_settings")
    if (
        not isinstance(producer, dict)
        or producer.keys() != worker.keys()
        or any(producer[key] != worker[key] for key in fields)
    ):
        raise ValueError("Worker stdlib selection differs from the package producer")

    archive = producer["compiler_archive_sha256"]
    if archive != worker["compiler_archive_sha256"]:
        # A native package and cross-compiler can use the same std.mojoc with
        # different host executables. Both archives must belong to this lock.
        if (
            not _sha256(archive)
            or archive not in _locked_archives(root, compiler.split()[1]).values()
        ):
            raise ValueError("Producer compiler archive does not match pixi.lock")
