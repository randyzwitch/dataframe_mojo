"""Check the Markdown link rule and that the API reference renders stably."""

from pathlib import Path
import copy
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

import api_docs  # noqa: E402
import check_links  # noqa: E402


class TestDocLinks(unittest.TestCase):
    def failures(self, files):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for name, text in files.items():
                path = root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(text)
            return check_links.broken_links(root, [n for n in files if n.endswith(".md")])

    def test_existing_targets_pass(self):
        self.assertEqual(
            self.failures({
                "README.md": "[api](docs/api.md) ![logo](/img/logo.png)\n",
                "docs/api.md": "[guide](dev/csv.md#quoting) [up](../README.md)\n",
                "docs/dev/csv.md": "",
                "img/logo.png": "",
            }),
            [],
        )

    def test_missing_target_fails(self):
        self.assertEqual(
            self.failures({"docs/api.md": "See [csv](csv.md).\n", "docs/dev/csv.md": ""}),
            ["docs/api.md: link target does not exist: csv.md"],
        )

    def test_missing_file_to_check_fails(self):
        with tempfile.TemporaryDirectory() as folder:
            self.assertEqual(len(check_links.broken_links(folder, ["README.md"])), 1)

    def test_code_and_external_links_are_skipped(self):
        text = (
            "`[a](missing.md)` and ``x ` [b](missing.md)``\n"
            "```mojo\n[c](missing.md)\n```\n"
            "~~~\n[d](missing.md)\n~~~\n"
            "[site](https://example.com/missing.md) [mail](mailto:a@example.com)\n"
            "[anchor](#section) [cdn](//example.com/x.md)\n"
        )
        self.assertEqual(self.failures({"README.md": text}), [])

    def test_link_after_code_is_still_checked(self):
        text = "```\ncode\n```\n`x` [gone](missing.md)\n"
        self.assertEqual(
            self.failures({"README.md": text}),
            ["README.md: link target does not exist: missing.md"],
        )

    def test_repository_files_resolve(self):
        self.assertEqual(
            check_links.broken_links(ROOT, check_links.default_files()), []
        )


class TestApiReferenceRendering(unittest.TestCase):
    def test_render_ignores_the_order_mojo_doc_lists_overloads(self):
        def function(name, signatures):
            return {
                "name": name,
                "summary": f"{name} summary.",
                "overloads": [{"signature": s, "summary": s} for s in signatures],
            }

        struct = {
            "name": "Frame",
            "summary": "A frame.",
            "functions": [function("head", ["head(n: Int)", "head()"])],
        }
        decl = {
            "modules": [
                {
                    "name": "frame",
                    "structs": [struct],
                    "functions": [function("concat", ["concat(b)", "concat(a)"])],
                    "aliases": [],
                }
            ]
        }
        flipped = copy.deepcopy(decl)
        for item in (
            flipped["modules"][0]["functions"][0],
            flipped["modules"][0]["structs"][0]["functions"][0],
        ):
            item["overloads"].reverse()
        names = ["Frame", "concat"]
        first = api_docs.render(decl, names, api_docs.index(decl))
        second = api_docs.render(flipped, names[::-1], api_docs.index(flipped))
        self.assertEqual(first, second)
        self.assertEqual(first, api_docs.render(decl, names, api_docs.index(decl)))
        # The guide links are written relative to docs/, where api.md lives.
        for guide in ("semantics", "expressions", "csv"):
            self.assertIn(f"]({'dev/' + guide}.md)", first)
            self.assertTrue((ROOT / "docs" / "dev" / f"{guide}.md").is_file())


if __name__ == "__main__":
    unittest.main()
