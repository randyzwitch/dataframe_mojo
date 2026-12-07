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

            def build(stage, provider, metal):
                (stage / "engine.a").write_text(unit.read_text())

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


if __name__ == "__main__":
    unittest.main()
