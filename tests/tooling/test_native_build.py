"""A failed or stale native build must never be linked into a consumer."""
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import native_build


class NativeBuildTests(unittest.TestCase):
    def test_cache_publication_and_invalidation(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            entries = root / "native/engine"
            entries.mkdir(parents=True)
            (entries / "entries.c").write_text("glue")
            unit = entries / "plan.mojo"
            unit.write_text("original entry")
            (root / "pixi.lock").write_text("dependency revisions")
            script = root / "builder.py"
            script.write_text("build flags")
            source = root / "dataframe" / "lazy_api.mojo"
            source.parent.mkdir()
            source.write_text("original plan")
            cache = root / "cache"

            def build(stage, provider, version, metal, package_id, sources):
                stage.mkdir()
                (stage / "engine.a").write_bytes(sources[unit])

            with (
                patch.object(native_build, "ROOT", root),
                patch.object(native_build, "ENTRIES", entries),
                patch.object(native_build, "CACHE", cache),
                patch.object(native_build, "__file__", str(script)),
                patch.object(native_build.shutil, "which", return_value="/usr/bin/mojo"),
                patch.object(native_build.subprocess, "check_output", return_value="sdk"),
                patch.object(native_build, "build_engine", side_effect=RuntimeError("interrupted")) as compile_engine,
            ):
                with self.assertRaisesRegex(RuntimeError, "interrupted"):
                    native_build.engine("cpu", False)
                self.assertFalse(any(path.is_dir() for path in cache.iterdir()))
                compile_engine.side_effect = build
                first = native_build.engine("cpu", False)
                self.assertEqual(first, native_build.engine("cpu", False))
                self.assertEqual(compile_engine.call_count, 2)
                source.write_text("changed plan")
                second = native_build.engine("cpu", False)
                self.assertNotEqual(first, second)
                unit.write_text("changed entry")
                third = native_build.engine("cpu", False)
                self.assertNotEqual(second, third)
                self.assertEqual((first / "engine.a").read_text(), "original entry")
                self.assertNotEqual(third, native_build.engine("metal", False))

    def test_entry_edit_reuses_unchanged_objects_and_packages(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            entries = root / "native/engine"
            entries.mkdir(parents=True)
            glue = entries / "entries.c"
            glue.write_text("glue")
            compares = entries / "comparisons.mojo"
            compares.write_text("comparisons")
            plan = entries / "plan.mojo"
            plan.write_text("plan")
            (root / "pixi.lock").write_text("dependency revisions")
            sources = root / "dataframe"
            sources.mkdir()
            implementation = sources / "lazy_api.mojo"
            implementation.write_text("implementation")
            provider = root / "providers/cpu/dataframe_provider"
            provider.mkdir(parents=True)
            cache = root / "cache"
            calls = []
            fail_once = {"plan.mojo"}

            def run(command, **kwargs):
                output = Path(command[command.index("-o") + 1]) if "-o" in command else None
                if command[:2] == ["mojo", "precompile"]:
                    calls.append(command[1])
                    output.write_text(output.stem)
                elif command[:2] == ["mojo", "build"]:
                    source = Path(command[command.index("-o") - 1])
                    calls.append(source.name)
                    output.write_bytes(source.read_bytes())
                    if source.name in fail_once:
                        fail_once.remove(source.name)
                        raise RuntimeError("interrupted Mojo object")
                elif command[0] == "cc":
                    output.write_text("glue object")
                elif command[:2] == ["ar", "rcs"]:
                    Path(command[2]).write_text(
                        " ".join(Path(member).read_text() for member in command[3:])
                    )
                else:
                    self.fail(f"Unexpected build command {command}")

            with (
                patch.object(native_build, "ROOT", root),
                patch.object(native_build, "ENTRIES", entries),
                patch.object(native_build, "CACHE", cache),
                patch.object(native_build.shutil, "which", return_value="/usr/bin/mojo"),
                patch.object(native_build.subprocess, "check_output", return_value="sdk"),
                patch.object(native_build.subprocess, "run", side_effect=run),
            ):
                with self.assertRaisesRegex(RuntimeError, "interrupted Mojo object"):
                    native_build.engine("cpu", False)
                self.assertFalse(list(cache.glob("*/engine.a")))
                self.assertEqual(
                    calls, ["precompile", "precompile", "comparisons.mojo", "plan.mojo"]
                )
                calls.clear()
                first = native_build.engine("cpu", False)
                self.assertEqual(calls, ["plan.mojo"])
                calls.clear()
                compares.write_text("edited comparisons")
                second = native_build.engine("cpu", False)
                self.assertEqual(calls, ["comparisons.mojo"])
                self.assertEqual(
                    (first / "engine.a").read_text(), "comparisons plan glue object"
                )
                self.assertEqual(
                    (second / "engine.a").read_text(), "edited comparisons plan glue object"
                )
                self.assertEqual(
                    first.joinpath("dataframe.mojoc").stat().st_ino,
                    second.joinpath("dataframe.mojoc").stat().st_ino,
                )
                calls.clear()
                implementation.write_text("edited implementation")
                third = native_build.engine("cpu", False)
                self.assertNotEqual(second, third)
                self.assertEqual(
                    calls, ["precompile", "precompile", "comparisons.mojo", "plan.mojo"]
                )


if __name__ == "__main__":
    unittest.main()
