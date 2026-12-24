#!/usr/bin/env python3
"""Check import direction and source hygiene for the whole repository.

One table (LAYERS) lists, per package, which modules may not import which
others and whether the package may contain import cycles. A few rules do not
fit a table and are small functions below: the storage `.facts` rule, the
regex directory rule, the dtype literal rule, the evidence file rule, the
docs layout rule, the Markdown link rule (scripts/check_links.py), and two
source-text rules for the lazy query package. The accelerator test allow-list
stays in scripts/check_accelerator_boundary.sh.

Run `python3 scripts/check_layers.py`. Every failure is printed to stderr as
`[rule] message`, and the exit status is 1 if any rule failed. Pass rule names
to run only those rules (`--list` prints them).
"""

from pathlib import Path
import re
import subprocess
import sys

import check_links

ROOT = Path(__file__).resolve().parents[1]
# Trees that may hold library code. Used to look for imports of removed
# modules and for the dtype literal rule.
LIBRARY_TREES = ("dataframe", "dataframe_metal", "dataframe_provider", "providers")

# Provider dispatch is reachable only from the dispatchers named in
# scripts/check_accelerator_boundary.sh.
PROVIDER = ("dataframe_provider", "dataframe._accel_provider")


def strip_comments(text):
    """Docstrings and comments cannot introduce dependencies."""
    return re.sub(r'"""[\s\S]*?"""|#[^\n]*', "", text)


def module_name(path):
    return ".".join(path.relative_to(ROOT).with_suffix("").parts)


def imports(path):
    text = strip_comments(path.read_text())

    def resolve(name):
        if name.startswith("."):
            dots = len(name) - len(name.lstrip("."))
            parent = module_name(path).split(".")[:-dots]
            name = ".".join(parent + [name.lstrip(".")]).rstrip(".")
        return name

    for match in re.finditer(
        r"^\s*from\s+([.\w]+)\s+import\s+(\([^)]*\)|[^\n]+)", text, re.M
    ):
        name = resolve(match[1])
        yield name
        # Include module imports such as `from . import graph`, as well as
        # imports directly from graph. Non-module members never enter the graph.
        for member in match[2].strip("()").split(","):
            member = member.strip().split(" as ")[0]
            if member:
                yield name + "." + member
    for match in re.finditer(r"^\s*import\s+([.\w]+)", text, re.M):
        yield resolve(match[1])


def modules(*roots, extra=()):
    """Modules under the given directories (recursively) plus extra files."""
    paths = [ROOT / name for name in extra]
    for root in roots:
        paths.extend(sorted((ROOT / root).rglob("*.mojo")))
    return {module_name(path): path for path in paths}


def forbid(message, exact=(), prefix=(), source=None, source_suffix=None,
           allow=(), only_internal=False):
    """One import prohibition.

    exact / prefix: dependencies that may not be imported (prefix matches with
    startswith, so write the trailing dot when only submodules are meant).
    source: only modules whose name starts with these prefixes are checked.
    source_suffix: only modules whose name ends with these are checked.
    allow: dependencies exempt from this prohibition.
    only_internal: the dependency must be another module of the same layer.
    """
    return dict(message=message, exact=set(exact), prefix=tuple(prefix),
                source=source, source_suffix=source_suffix, allow=set(allow),
                only_internal=only_internal)


# ---------------------------------------------------------------------------
# The rule table. Each layer is a directory (recursive) that must not import
# the listed modules. `cycles` rejects import cycles inside the layer.
# `facades` are compatibility modules that must stay import-only, and that
# nothing else in the library may import.
# ---------------------------------------------------------------------------

HIGHER_QUERY = ("dataframe.query_execution", "dataframe_provider",
                "dataframe._accel_provider")

LAYERS = {
    "lazy": dict(
        roots=("dataframe/planning", "dataframe/optimizer",
               "dataframe/query_execution"),
        extra=("dataframe/lazy_api.mojo",),
        exempt=("dataframe.lazy_api",),
        cycles=True,
        forbid=[
            forbid("imports the public package facade", exact=["dataframe"]),
            forbid("imports the public query API",
                   exact=["dataframe.lazy", "dataframe.lazy_api"]),
            forbid("imports provider dispatch", exact=PROVIDER),
            forbid("imports query execution",
                   prefix=["dataframe.query_execution"],
                   source=("dataframe.planning.", "dataframe.optimizer.")),
            forbid("imports optimizer passes",
                   prefix=["dataframe.optimizer"],
                   source=("dataframe.planning.",)),
            forbid("imports physical orchestration",
                   exact=["dataframe.planning.physical"],
                   source=("dataframe.planning.cost.",)),
            forbid("imports higher strategy policy",
                   exact=["dataframe.planning.cost.aggregation"],
                   source=("dataframe.planning.cost.",),
                   source_suffix=(".model", ".eligibility", ".sampling")),
            forbid("mixes semantic eligibility with cost observations",
                   exact=["dataframe.planning.properties",
                          "dataframe.planning.cost.sampling"],
                   source=("dataframe.planning.cost.",),
                   source_suffix=(".model", ".eligibility")),
            forbid("the node model imports a higher query layer",
                   source=("dataframe.planning.model",),
                   only_internal=True),
        ],
        # planning.physical orchestrates the optimizer passes.
        skip_source={"imports optimizer passes": ("dataframe.planning.physical",)},
    ),
    "aggregation": dict(
        roots=("dataframe/aggregation",),
        cycles=True,
        forbid=[
            forbid("imports a higher layer",
                   exact=["dataframe", "dataframe.streaming"],
                   prefix=HIGHER_QUERY),
        ],
    ),
    "joins": dict(
        roots=("dataframe/joins",),
        cycles=True,
        forbid=[
            forbid("imports frame implementation",
                   prefix=["dataframe.frame."],
                   allow=["dataframe.frame.DataFrame"]),
            forbid("imports a higher layer",
                   exact=["dataframe", "dataframe.lazy", "dataframe.lazy_api",
                          "dataframe.streaming"],
                   prefix=HIGHER_QUERY),
        ],
    ),
    "kernels": dict(
        roots=("dataframe/kernels",),
        forbid=[
            forbid("imports expression/query execution",
                   exact=["dataframe", "dataframe.execution",
                          "dataframe.binding.bind"],
                   prefix=["dataframe.execution.", "dataframe.frame",
                           "dataframe.lazy", "dataframe.planning",
                           "dataframe.optimizer", "dataframe.query_execution",
                           "dataframe.streaming", "dataframe.fused_compare",
                           "dataframe.table_scan", "dataframe.table_filter",
                           *PROVIDER]),
            forbid("imports binding behavior rather than its value model",
                   prefix=["dataframe.binding."],
                   allow=["dataframe.binding.BoundExpr"]),
        ],
    ),
    "text": dict(
        roots=("dataframe/text",),
        forbid=[
            forbid("imports query/expression execution",
                   exact=["dataframe", "dataframe.execution",
                          "dataframe.binding"],
                   prefix=["dataframe.execution.", "dataframe.binding.",
                           "dataframe.frame", "dataframe.lazy",
                           "dataframe.planning", "dataframe.optimizer",
                           "dataframe.query_execution", "dataframe.streaming",
                           *PROVIDER]),
            # Lexical floating conversion shares only this numeric primitive
            # with the separate CSV decoder; it does not read files.
            forbid("imports file orchestration",
                   prefix=["dataframe.io."],
                   allow=["dataframe.io.csv_numeric",
                          "dataframe.io.csv_numeric._pow10_f64"]),
        ],
    ),
    "json": dict(
        roots=("dataframe/json",),
        # dataframe.io.json_wire only re-exports dataframe.json.wire.
        facades=("dataframe.io.json_wire",),
        forbid=[
            forbid("imports table/query orchestration",
                   exact=["dataframe", "dataframe.execution",
                          "dataframe.binding"],
                   prefix=["dataframe.execution.", "dataframe.binding.",
                           "dataframe.frame", "dataframe.lazy",
                           "dataframe.planning", "dataframe.optimizer",
                           "dataframe.query_execution", "dataframe.streaming",
                           "dataframe.io.", *PROVIDER]),
        ],
    ),
    "sql": dict(
        roots=("dataframe/sql",),
        cycles=True,
        forbid=[
            # SQL is another way to write a lazy query: it goes through the
            # same API as hand-written ones.
            forbid("bypasses the lazy API",
                   exact=["dataframe"],
                   prefix=["dataframe.planning", "dataframe.optimizer",
                           *HIGHER_QUERY]),
        ],
    ),
    "storage": dict(
        roots=("dataframe/storage",),
        cycles=True,
        # Storage may import only itself and the value representation seams
        # below; dataframe.storage.facts may import only storage.
        closed="dataframe.storage.",
        closed_strict="dataframe.storage.facts",
        closed_allow={
            "*": ("dataframe.dtype",),
            # Nested values recursively hold Series; categorical child append
            # uses the existing dictionary unifier.
            "dataframe.storage.nested": ("dataframe.series",
                                         "dataframe.categorical"),
            "dataframe.storage.nested_merge": ("dataframe.series",),
        },
        forbid=[],
    ),
}


def layer_failures(layer, spec):
    failures = []
    sources = modules(*spec["roots"], extra=spec.get("extra", ()))
    graph = {}
    exempt = set(spec.get("exempt", ()))
    skip = spec.get("skip_source", {})
    for name, path in sources.items():
        dependencies = set(imports(path))
        graph[name] = dependencies & sources.keys()
        if name in exempt:
            continue
        for dependency in sorted(dependencies):
            for rule in spec["forbid"]:
                if rule["source"] and not name.startswith(rule["source"]):
                    continue
                if rule["source_suffix"] and not name.endswith(
                    rule["source_suffix"]
                ):
                    continue
                if name in skip.get(rule["message"], ()):
                    continue
                if rule["only_internal"]:
                    hit = dependency in sources
                else:
                    hit = dependency in rule["exact"] or dependency.startswith(
                        rule["prefix"]
                    )
                if hit and dependency not in rule["allow"]:
                    failures.append(
                        f"{name} {rule['message']}: {dependency}"
                    )
            closed = spec.get("closed")
            if closed and dependency.startswith("dataframe"):
                if dependency.startswith(closed):
                    continue
                if name == spec["closed_strict"]:
                    pass
                else:
                    allowed = set(spec["closed_allow"]["*"])
                    allowed |= set(spec["closed_allow"].get(name, ()))
                    if any(
                        dependency == item or dependency.startswith(item + ".")
                        for item in allowed
                    ):
                        continue
                failures.append(
                    f"{name} imports outside storage/value representation: "
                    f"{dependency}"
                )
    if spec.get("cycles"):
        failures.extend(find_cycles(graph, layer))
    for facade in spec.get("facades", ()):
        failures.extend(facade_failures(facade))
    return failures


def find_cycles(graph, layer):
    failures = []
    visited, active = set(), []

    def visit(name):
        if name in active:
            cycle = active[active.index(name):] + [name]
            failures.append(f"{layer} module cycle: " + " -> ".join(cycle))
            return
        if name in visited:
            return
        active.append(name)
        for dependency in sorted(graph[name]):
            visit(dependency)
        active.pop()
        visited.add(name)

    for name in sorted(graph):
        visit(name)
    return failures


def facade_failures(facade):
    """A compatibility facade must only re-export, and nothing may import it."""
    failures = []
    for tree in LIBRARY_TREES:
        for path in sorted((ROOT / tree).rglob("*.mojo")):
            name = module_name(path)
            if name == facade:
                source = strip_comments(path.read_text())
                if re.search(r"^(?:def|struct|trait|comptime)\s+", source, re.M):
                    failures.append(
                        f"{name} defines implementation in a compatibility "
                        "facade"
                    )
            elif facade in set(imports(path)):
                failures.append(f"{name} imports legacy facade: {facade}")
    return failures


# ---------------------------------------------------------------------------
# Custom rules that do not fit the table.
# ---------------------------------------------------------------------------


def storage_facts():
    """Buffer facts are read through their named methods, never raw fields."""
    failures = []
    methods = {"progression_state", "publish_progression"}
    for tree in ("dataframe", "dataframe_metal", "tests"):
        for path in sorted((ROOT / tree).rglob("*.mojo")):
            text = strip_comments(path.read_text())
            for match in re.finditer(r"\]\.facts\.(\w+)\s*(\()?", text):
                member, call = match.groups()
                if member not in methods or not call:
                    failures.append(
                        f"{path.relative_to(ROOT)} accesses raw buffer facts: "
                        f"{member}"
                    )
    return failures


def regex_directory():
    """The regex implementation lives in the regex_mojo dependency."""
    failures = []
    for removed in ("dataframe/regex", "dataframe/text/regex_cache.mojo"):
        if (ROOT / removed).exists():
            failures.append(f"{removed} belongs in the regex_mojo dependency")
    for tree in LIBRARY_TREES:
        for path in sorted((ROOT / tree).rglob("*.mojo")):
            for dependency in imports(path):
                if dependency in {
                    "dataframe.regex", "dataframe.text.regex_cache"
                } or dependency.startswith(
                    ("dataframe.regex.", "dataframe.text.regex_cache.")
                ):
                    failures.append(
                        f"{module_name(path)} imports extracted regex "
                        f"implementation: {dependency}"
                    )
    return failures


def lazy_source_text():
    """Source-text rules for the lazy query package."""
    failures = []
    sources = modules(
        "dataframe/planning", "dataframe/optimizer",
        "dataframe/query_execution", extra=("dataframe/lazy_api.mojo",),
    )
    pipeline = strip_comments(
        (ROOT / "dataframe/query_execution/pipeline.mojo").read_text()
    )
    if re.search(r"\bvar\s+(piped|insert|table|eager)\s*=", pipeline):
        failures.append(
            "stream execution declares independent physical-strategy flags"
        )
    # Packed payload storage belongs to the node model and its builders. The
    # graph's structural hash/equality deliberately inspect every raw field.
    for name, path in sources.items():
        source = strip_comments(path.read_text())
        if name in {"dataframe.planning.model",
                    "dataframe.planning.node_builders"}:
            continue
        if re.search(r"\b_plan_node\s*\(", source):
            failures.append(f"{name} constructs raw payloads instead of named nodes")
        if name == "dataframe.planning.graph":
            source = re.sub(
                r"^def (?:plan_node_hash|plan_canonical_slot|plan_same_node)"
                r"\([\s\S]*?(?=^def |\Z)",
                "", source, flags=re.M,
            )
        if re.search(r"\.(?:names2|flags|offset|length)\b", source):
            failures.append(
                f"{name} accesses packed payload storage instead of named "
                "accessors"
            )
    return failures


def aggregation_frame_members():
    """Aggregation may use only DataFrame and concat from frame.mojo."""
    failures = []
    allowed = {"DataFrame", "concat"}
    for name, path in modules("dataframe/aggregation").items():
        text = strip_comments(path.read_text())
        for match in re.finditer(
            r"from dataframe.frame import (\([^)]*\)|[^\n]+)", text
        ):
            members = {
                x.strip() for x in match[1].strip("()").split(",") if x.strip()
            }
            for member in sorted(members - allowed):
                failures.append(
                    f"{name} imports implementation from frame: {member}"
                )
    return failures


# Files allowed to hold a dtype name string, one entry per file with the
# reason.
DTYPE_LITERAL_ALLOW = {
    "dataframe/sql/functions.mojo": "SQL type names, which only look like ours",
}


def dtype_literals():
    """Library code uses DataType constants; names are parsed in dtype.mojo."""
    failures = []
    pattern = re.compile(r'"(int64|float64|bool|string)"')
    for tree in ("dataframe", "dataframe_provider", "dataframe_metal"):
        for path in sorted((ROOT / tree).rglob("*.mojo")):
            relative = str(path.relative_to(ROOT))
            if relative == "dataframe/dtype.mojo" or relative in DTYPE_LITERAL_ALLOW:
                continue
            for number, line in enumerate(path.read_text().splitlines(), 1):
                if pattern.search(line):
                    failures.append(
                        f"{relative}:{number}: dtype string literal outside "
                        f"dataframe/dtype.mojo: {line.strip()}"
                    )
    return failures


def evidence_files():
    """The repo holds code that produces reports, never the reports."""
    listed = subprocess.run(
        ["git", "ls-files", "--", "benchmarks/results/", "docs/*.csv",
         "docs/*.json", "docs/*.log", "docs/*.html", "docs/*.js"],
        cwd=ROOT, capture_output=True, text=True, check=True,
    ).stdout.split()
    return [
        f"{path}: evidence file is tracked (keep reports out of the tree, "
        "link a commit permalink instead)"
        for path in listed
    ]


def docs_layout():
    """docs/ holds the generated api.md and developer notes under docs/dev/.

    Working notes and measurements belong in the PR or issue, so note-style
    file names are refused anywhere under docs/.
    """
    listed = subprocess.run(
        ["git", "ls-files", "--", "docs"],
        cwd=ROOT, capture_output=True, text=True, check=True,
    ).stdout.split()
    failures = [
        f"{path}: docs/ may hold only api.md and docs/dev/; move it into docs/dev/"
        for path in listed
        if path != "docs/api.md" and not path.startswith("docs/dev/")
    ]
    note = re.compile(r"-(chunks|cutoffs|calibration|probe)\.md$")
    failures += [
        f"{path}: note-style file name; put working notes in the PR or issue"
        for path in listed
        if note.search(path)
    ]
    return failures


def doc_links():
    """Relative links in the README and docs/ point at files that exist."""
    return check_links.broken_links(ROOT, check_links.default_files())


RULES = {name: (lambda n=name, s=spec: layer_failures(n, s))
         for name, spec in LAYERS.items()}
RULES.update({
    "storage-facts": storage_facts,
    "regex-directory": regex_directory,
    "lazy-source-text": lazy_source_text,
    "aggregation-frame-members": aggregation_frame_members,
    "dtype-literals": dtype_literals,
    "evidence-files": evidence_files,
    "docs-layout": docs_layout,
    "doc-links": doc_links,
})


def main(argv):
    if "--list" in argv:
        print("\n".join(RULES))
        return 0
    selected = [name for name in argv if not name.startswith("-")] or list(RULES)
    unknown = [name for name in selected if name not in RULES]
    if unknown:
        print(f"unknown rule: {', '.join(unknown)}", file=sys.stderr)
        return 2
    failed = 0
    for name in selected:
        failures = RULES[name]()
        for failure in failures:
            print(f"[{name}] {failure}", file=sys.stderr)
        failed += bool(failures)
    if failed:
        return 1
    print(f"Layer rules hold ({len(selected)} rules).")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
