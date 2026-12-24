#!/usr/bin/env python3
"""Check that relative Markdown links point at files that exist.

Usage:
    python3 scripts/check_links.py [FILE.md ...]

With no arguments it checks the README and every Markdown file under docs/
(the generated reference and the guides it points to). A link is `[text](target)` or
`![alt](target)`. Text inside fenced code blocks and inline code spans is
skipped, because signatures and examples there are not links. Targets with a
scheme (`https:`, `mailto:`) and bare `#anchor` targets are skipped: only
paths inside the repository can be verified without the network. A target is
resolved against the directory of the file that holds it, which is how a
Markdown viewer resolves it.
"""
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]


def default_files():
    docs = sorted(p.relative_to(ROOT).as_posix() for p in (ROOT / "docs").rglob("*.md"))
    return ["README.md", *docs]


FENCE = re.compile(r"^(```|~~~)[\s\S]*?^\1[^\n]*$", re.M)
INLINE_CODE = re.compile(r"(`+)[\s\S]*?\1")
LINK = re.compile(r"!?\[[^\]\n]*\]\(\s*<?([^)\s>]+)>?(?:\s+\"[^\"\n]*\")?\s*\)")
SCHEME = re.compile(r"^[A-Za-z][A-Za-z0-9+.-]*:")


def relative_targets(text):
    """Link targets in `text` that name a path, in document order."""
    text = INLINE_CODE.sub("", FENCE.sub("", text))
    for match in LINK.finditer(text):
        target = match[1]
        if SCHEME.match(target) or target.startswith(("#", "//")):
            continue
        yield target


def broken_links(root, files):
    """One message per relative link in `files` whose target is missing."""
    failures = []
    for name in files:
        source = Path(root) / name
        if not source.is_file():
            failures.append(f"{name}: file to check does not exist")
            continue
        for target in relative_targets(source.read_text()):
            path = target.split("#", 1)[0].split("?", 1)[0]
            # A leading slash means the repository root on a code host.
            base = Path(root) if path.startswith("/") else source.parent
            if not (base / path.lstrip("/")).exists():
                failures.append(f"{name}: link target does not exist: {target}")
    return failures


def main(argv):
    files = argv or default_files()
    failures = broken_links(ROOT, files)
    for failure in failures:
        print(failure, file=sys.stderr)
    if failures:
        return 1
    print(f"Relative links resolve ({len(files)} files).")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
