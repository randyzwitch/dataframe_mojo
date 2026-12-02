"""Data-only fixtures for standard-library selection and identified package builds."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import build_package
from build_identity import cpu_build_id
from metal_build_identity import metal_build_id
from stdlib_identity import selected_stdlib, verify_stdlib


class StdlibIdentityTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        prefix = self.root / "env"
        home = prefix / "share/max"
        home.mkdir(parents=True)
        self.sdk = prefix / "lib/mojo"
        self.sdk.mkdir(parents=True)
        self.stock = self.sdk / "std.mojoc"
        self.stock.write_bytes(b"distributed standard library")
        self.original = hashlib.sha256(self.stock.read_bytes()).hexdigest()
        self.archive = "9" * 64
        self.compiler = "Mojo 1.3.0.dev2026113005 (testrevision)"
        self.version = self.compiler.split()[1]
        self.url = f"https://channel.example/linux-64/mojo-compiler-{self.version}-release.conda"
        self.lock = self.root / "pixi.lock"
        self.lock.write_text(
            f"version: 7\npackages:\n- conda: {self.url}\n  sha256: {self.archive}\n"
        )
        self.record = prefix / "conda-meta/mojo-compiler-test.json"
        self.record.parent.mkdir()
        self.metadata = {
            "name": "mojo-compiler",
            "version": self.version,
            "build": "release",
            "url": self.url,
            "sha256": self.archive,
            "subdir": "linux-64",
            "paths_data": {
                "paths": [{"_path": "lib/mojo/std.mojoc", "sha256": self.original}]
            },
        }
        self.record.write_text(json.dumps(self.metadata))
        self.config = home / "modular.cfg"
        self.config.write_text(f"[mojo-max]\nimport_path = {self.sdk}\n")
        for directory in (
            "dataframe",
            "dataframe_metal",
            "dataframe_provider",
            "providers/cpu/dataframe_provider",
        ):
            folder = self.root / directory
            folder.mkdir(parents=True)
            (folder / "core.mojo").write_text(f'"""{directory}"""\n')
        self.official_driver = str(prefix / "bin/mojo")
        self.fork = self.root / "bazel-bin/Mojo/stdlib/std"
        self.fork.mkdir(parents=True)
        self.artifact = self.fork / "std.mojoc"
        self.artifact.write_bytes(b"artifact produced by the unit-test fixture")
        self.source = {
            "artifact_sha256": hashlib.sha256(self.artifact.read_bytes()).hexdigest(),
            "repository": "https://github.com/randyzwitch/modular",
            "revision": "a" * 40,
            "upstream_base": "b" * 40,
        }
        self.receipt = self.root / "fixture-receipt.json"
        self.receipt.write_text(json.dumps(self.source))
        for mock in (
            patch.dict(os.environ, {"MODULAR_HOME": str(home)}, clear=True),
            patch("stdlib_identity.shutil.which", return_value=self.official_driver),
            patch("stdlib_identity.platform.system", return_value="Linux"),
            patch("stdlib_identity.platform.machine", return_value="x86_64"),
            patch.object(build_package, "ROOT", self.root),
        ):
            mock.start()
            self.addCleanup(mock.stop)

    def fork_selection(self, first=None):
        os.environ["MODULAR_MOJO_MAX_IMPORT_PATH"] = f"{first or self.fork},{self.sdk}"
        return selected_stdlib(self.root, self.compiler, self.receipt)

    def identities(self, selected):
        settings = tuple(selected["build_settings"])
        return (
            cpu_build_id(self.root, self.compiler, settings),
            metal_build_id(self.root, self.compiler, settings),
        )

    def test_stock_preserves_both_original_identities_and_compiler_version(self):
        selected = selected_stdlib(self.root, self.compiler)
        self.assertEqual(selected["artifact_sha256"], self.original)
        self.assertEqual(selected["compiler_archive_sha256"], self.archive)
        self.assertEqual(selected["build_settings"], [])
        self.assertIsNone(selected["source"])
        self.assertEqual(
            self.identities(selected),
            (
                cpu_build_id(self.root, self.compiler),
                metal_build_id(self.root, self.compiler),
            ),
        )
        with self.assertRaisesRegex(ValueError, "Compiler identity"):
            selected_stdlib(self.root, "Mojo other")

    def test_fork_changes_both_ids_and_relocation_and_symlinks_preserve_them(self):
        stock = selected_stdlib(self.root, self.compiler)
        fork = self.fork_selection()
        self.assertEqual(fork["source"], self.source)
        self.assertTrue(
            all(a != b for a, b in zip(self.identities(stock), self.identities(fork)))
        )
        moved = self.root / "transported"
        moved.mkdir()
        shutil.copy2(self.artifact, moved / self.artifact.name)
        alias = self.root / "alias"
        alias.symlink_to(moved, target_is_directory=True)
        for path in (moved, alias):
            self.assertEqual(self.fork_selection(path), fork)
            verify_stdlib(self.root, self.compiler, fork, self.receipt)
        self.artifact.write_bytes(self.stock.read_bytes())
        self.source["artifact_sha256"] = self.original
        self.receipt.write_text(json.dumps(self.source))
        self.assertEqual(self.identities(self.fork_selection()), self.identities(stock))

    def test_selected_fork_requires_provenance_and_expected_first_directory(self):
        with self.assertRaisesRegex(ValueError, "explicit"):
            selected_stdlib(self.root, self.compiler, self.receipt)
        self.fork_selection()
        with self.assertRaisesRegex(ValueError, "requires --stdlib-provenance"):
            selected_stdlib(self.root, self.compiler)
        with self.assertRaisesRegex(ValueError, "differs from its receipt"):
            self.fork_selection(self.sdk)
        self.artifact.unlink()
        with self.assertRaisesRegex(ValueError, "First Mojo"):
            self.fork_selection()

    def test_unsupported_source_or_module_collision_fails_closed(self):
        for rel in ("std.mojo", "std/__init__.mojo", "__init__.mojo"):
            collision = self.fork / rel
            collision.parent.mkdir(exist_ok=True)
            collision.touch()
            with self.subTest(rel=rel), self.assertRaisesRegex(
                ValueError, "without source collisions"
            ):
                self.fork_selection()
            collision.unlink()

    def test_fork_source_receipt_requires_digest_and_pinned_source(self):
        for field, value in (
            ("artifact_sha256", "c" * 64),
            ("repository", "unknown"),
            ("revision", "main"),
            ("upstream_base", None),
        ):
            source = self.source.copy()
            if value is None:
                del source[field]
            else:
                source[field] = value
            self.receipt.write_text(json.dumps(source))
            with self.subTest(field=field), self.assertRaisesRegex(
                ValueError, "Git provenance"
            ):
                self.fork_selection()

    def test_stock_reference_requires_same_locked_archive_platform_and_file(self):
        for field, value in (
            ("sha256", "7" * 64),
            ("subdir", "osx-arm64"),
            ("paths_data", {"paths": []}),
            ("paths_data", {"paths": [{"_path": "lib/mojo/std.mojoc"}]}),
        ):
            self.record.write_text(json.dumps(dict(self.metadata, **{field: value})))
            with self.subTest(field=field), self.assertRaises(ValueError):
                selected_stdlib(self.root, self.compiler)
        self.record.write_text(json.dumps(self.metadata))
        self.lock.write_text(
            f"packages:\n- conda: {self.url}\n  sha256: {'7'*64}\n- conda: other\n  sha256: {self.archive}\n"
        )
        with self.assertRaisesRegex(ValueError, "does not match pixi.lock"):
            selected_stdlib(self.root, self.compiler)

    def test_producer_worker_reject_cross_selection_and_missing_legacy_metadata(self):
        stock = selected_stdlib(self.root, self.compiler)
        fork = self.fork_selection()
        for producer in (stock, {}, {"artifact_sha256": fork["artifact_sha256"]}):
            with self.assertRaisesRegex(
                ValueError, "differs from the package producer"
            ):
                verify_stdlib(self.root, self.compiler, producer, self.receipt)
        del os.environ["MODULAR_MOJO_MAX_IMPORT_PATH"]
        with self.assertRaisesRegex(ValueError, "differs from the package producer"):
            verify_stdlib(self.root, self.compiler, fork)

    def test_cross_host_accepts_equivalent_stock_and_fork_from_locked_compilers(self):
        mac_archive = "8" * 64
        mac_url = self.url.replace("/linux-64/", "/osx-arm64/")
        with self.lock.open("a") as lock:
            lock.write(f"- conda: {mac_url}\n  sha256: {mac_archive}\n")
        mac_package = dict(
            self.metadata, url=mac_url, sha256=mac_archive, subdir="osx-arm64"
        )
        for receipt in (None, self.receipt):
            if receipt:
                self.fork_selection()
            self.record.write_text(json.dumps(mac_package))
            with patch("stdlib_identity.platform.system", return_value="Darwin"), patch(
                "stdlib_identity.platform.machine", return_value="arm64"
            ):
                producer = selected_stdlib(self.root, self.compiler, receipt)
            self.record.write_text(json.dumps(self.metadata))
            worker = selected_stdlib(self.root, self.compiler, receipt)
            self.assertNotEqual(
                producer["compiler_archive_sha256"], worker["compiler_archive_sha256"]
            )
            self.assertEqual(self.identities(producer), self.identities(worker))
            verify_stdlib(self.root, self.compiler, producer, receipt)
            for key, changed in (
                ("artifact_sha256", "c" * 64),
                ("compiler", self.compiler + "other"),
                ("source", {"revision": "c" * 40}),
                ("build_settings", ["different"]),
            ):
                with self.subTest(receipt=receipt, field=key), self.assertRaisesRegex(
                    ValueError, "differs from the package producer"
                ):
                    verify_stdlib(
                        self.root,
                        self.compiler,
                        dict(producer, **{key: changed}),
                        receipt,
                    )
            self.record.write_text(json.dumps(dict(self.metadata, sha256="0" * 64)))
            with self.assertRaisesRegex(ValueError, "Installed mojo-compiler archive"):
                verify_stdlib(self.root, self.compiler, producer, receipt)
            self.record.write_text(json.dumps(self.metadata))

    def test_foreign_archive_must_belong_to_exact_compiler_and_supported_platform(self):
        worker = selected_stdlib(self.root, self.compiler)
        bad = [
            self.url.replace(self.version, "other-version"),
            self.url.replace("mojo-compiler-", "other-compiler-"),
            self.url.replace("/linux-64/", "/win-64/"),
        ]
        with self.lock.open("a") as lock:
            for i, url in enumerate(bad):
                lock.write(f"- conda: {url}\n  sha256: {str(i)*64}\n")
        for digest in [str(i) * 64 for i in range(len(bad))] + ["4" * 64, None]:
            with self.subTest(digest=digest), self.assertRaisesRegex(
                ValueError, "Producer compiler archive"
            ):
                verify_stdlib(
                    self.root,
                    self.compiler,
                    dict(worker, compiler_archive_sha256=digest),
                )

    def build(self, provider, *, modules_only=False, mutate=False):
        stamps = []

        def compile_package(argv, **kwargs):
            stage = Path(argv[3])
            self.assertEqual(argv[:3], ["mojo", "precompile", "-I"])
            stamps.append(
                (
                    (stage / "dataframe/_build_identity.mojo").read_text(),
                    (
                        stage / "dataframe_metal/_build_identity.mojo"
                    ).read_text() if provider
                    == "metal" else None,
                )
            )
            Path(argv[-1]).write_bytes(b"mock compiled module")
            if mutate:
                self.artifact.write_bytes(b"changed while compiler running")

        def info(argv, **kwargs):
            if argv == ["mojo", "--version"]:
                return self.compiler
            if "rev-parse" in argv:
                return "1" * 40
            return ""

        with patch.object(
            build_package.subprocess, "run", side_effect=compile_package
        ), patch.object(build_package.subprocess, "check_output", side_effect=info):
            build_package.build(
                self.root / "dist",
                provider,
                modules_only=modules_only,
                stdlib_provenance=self.receipt,
            )
        return stamps

    def test_real_builder_stamps_cpu_and_metal_and_preserves_compiler(self):
        selected = self.fork_selection()
        cpu, metal = self.identities(selected)
        for provider in ("cpu", "metal"):
            stamps = self.build(provider)
            self.assertEqual(len(stamps), 2 if provider == "cpu" else 3)
            self.assertTrue(
                all(
                    cpu in a and (b is None if provider == "cpu" else metal in b)
                    for a, b in stamps
                )
            )
            meta = json.loads((self.root / "dist/provider.json").read_text())
            self.assertEqual(
                (meta["mojo"], meta["stdlib"], meta["cpu_build_id"]),
                (self.compiler, selected, cpu),
            )
            self.assertEqual(
                meta["metal_build_id"], metal if provider == "metal" else None
            )
        self.build("metal", modules_only=True)
        self.assertEqual(
            json.loads((self.root / "dist/dataframe-stdlib.json").read_text()), selected
        )

    def test_identity_change_during_compile_keeps_previous_outputs(self):
        self.fork_selection()
        output = self.root / "dist"
        output.mkdir()
        previous = output / "dataframe.mojoc"
        previous.write_bytes(b"previous package")
        with self.assertRaisesRegex(ValueError, "differs from its receipt"):
            self.build("metal", mutate=True)
        self.assertEqual(list(output.iterdir()), [previous])
        self.assertEqual(previous.read_bytes(), b"previous package")


if __name__ == "__main__":
    unittest.main()
