#!/usr/bin/env python3
"""Keep the release version and the Mojo/MAX pins consistent.

A compiled Mojo package is version-locked and each tag targets one Mojo
version, so a tag that disagrees with pixi.toml ships a package labelled
with the wrong version and sends anyone following the README to a tag that
does not exist. The Git package builds with the recipe's pins, so they must
match the pins the repository is developed and tested with. This runs in
CI, and with a tag argument before tagging.

The README states the Mojo version of the latest release, which can lag the
development pin between releases. CI only checks that its statements agree;
with a tag argument they must also match the pin being released.

Usage:
    python3 scripts/check_version.py            # internal consistency
    python3 scripts/check_version.py v0.1.2     # also match this tag
"""
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent


def fail(message: str) -> None:
    print(f"version check: {message}", file=sys.stderr)
    sys.exit(1)


def section(text: str, name: str) -> str:
    """The body of a TOML table, up to the next table header."""
    match = re.search(
        rf"^\[{re.escape(name)}\]\n(.*?)(?=^\[|\Z)", text, re.MULTILINE | re.DOTALL
    )
    if not match:
        fail(f"pixi.toml has no [{name}] table")
    return match.group(1)


def pin(text: str, pattern: str, where: str) -> str:
    found = re.findall(pattern, text, re.MULTILINE)
    if len(found) != 1:
        fail(f"expected one {where}, found {len(found)}")
    return found[0]


def main() -> None:
    pixi = (ROOT / "pixi.toml").read_text()
    readme = (ROOT / "README.md").read_text()

    # [workspace] and [package] each carry a version; they must agree.
    version = pin(
        section(pixi, "workspace"), r'^version = "([^"]+)"$',
        "version in pixi.toml [workspace]",
    )
    package = pin(
        section(pixi, "package"), r'^version = "([^"]+)"$',
        "version in pixi.toml [package]",
    )
    if package != version:
        fail(f"pixi.toml versions disagree: {version} vs {package}")

    # The Git dependency gets its distributed version from the Rattler recipe.
    recipe = (ROOT / "recipe/recipe.yaml").read_text()
    if not re.search(rf'^  version: "{re.escape(version)}"$', recipe, re.MULTILINE):
        fail(f"recipe/recipe.yaml package version must match {version}")

    # The recipe builds the Git package with the Mojo and MAX the repository
    # is developed and tested with.
    dependencies = section(pixi, "dependencies")
    mojo = pin(dependencies, r'^mojo = "==([^"]+)"$', "mojo pin in pixi.toml")
    max_core = pin(
        dependencies, r'^max-core = "==([^"]+)"$', "max-core pin in pixi.toml"
    )
    for name, expected_pin in (("mojo", mojo), ("max_core", max_core)):
        found = pin(
            recipe, rf'^  {name}: "([^"]+)"$', f"{name} in recipe/recipe.yaml"
        )
        if found != expected_pin:
            fail(
                f"recipe/recipe.yaml {name} is {found}, pixi.toml pins "
                f"{expected_pin}"
            )
    # Mojo and MAX nightlies are published together under one build number.
    nightly = [v.partition(".dev")[2] for v in (mojo, max_core)]
    if all(nightly) and nightly[0] != nightly[1]:
        fail(f"pixi.toml mojo {mojo} and max-core {max_core} builds differ")

    readme_mojo = set(
        re.findall(r"(?:installs|uses) Mojo (\d+\.\d+\.\d+(?:\.dev\d+)?)", readme)
    )
    if not readme_mojo:
        fail("README.md no longer states the release's Mojo version")
    if len(readme_mojo) > 1:
        fail(f"README.md states different Mojo versions: {sorted(readme_mojo)}")
    (release_mojo,) = readme_mojo

    # Install snippets must point at this version's tag, or consumers follow
    # the README to a tag that does not exist.
    expected = f"v{version}"
    for name, text in (("README.md", readme), ("pixi.toml", pixi)):
        for found in re.findall(r"tag = \"(v[^\"]+)\"", text):
            if found != expected:
                fail(f"{name} install snippet says {found}, expected {expected}")

    if len(sys.argv) > 1:
        tag = sys.argv[1]
        if tag != expected:
            fail(f"tag {tag} does not match pixi.toml version {version}")
        if release_mojo != mojo:
            fail(f"README.md says Mojo {release_mojo}, release pins {mojo}")
        print(f"version check: {version} consistent, matches tag {tag}")
        return
    print(
        f"version check: {version} consistent; Mojo {mojo}, MAX {max_core}"
        f" (README release: Mojo {release_mojo})"
    )


if __name__ == "__main__":
    main()
