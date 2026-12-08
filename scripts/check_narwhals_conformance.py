"""Check the public API against Narwhals, as recorded in the conformance table.

`scripts/narwhals_conformance.tsv` has one row per public Narwhals name (a
method of a class or namespace, a top-level function, a dtype). Each row
records whether the library implements it, where it differs, or why it is
missing or does not apply. This script compares the table with
`docs/api.md` and, when Narwhals is importable, with Narwhals itself:

    pixi exec --spec narwhals==2.30.0 --spec python=3.12 \
        python3 scripts/check_narwhals_conformance.py

It fails when
- a Narwhals name has no row (or a row names something Narwhals lacks);
- an `implemented` or `differs` row's name is not in docs/api.md;
- a `missing` row's name is in docs/api.md (flip it);
- an `implemented` or `differs` row's argument names or defaults differ
  from Narwhals and the note does not record it as `args: <difference>`
  (text after ` | ` is the reason), or the recorded difference is out of
  date. An `implemented` row may record a difference whose calls behave
  the same, such as an overload standing in for a default. A `differs`
  row whose note does not start with `args: ` explains the difference in
  prose and its arguments are not compared.

`--report` prints the counts per scope and status. `--add-new` appends a
`missing` row for each Narwhals name the table lacks, for raising the pinned
version.
"""

import argparse
import inspect
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TABLE = ROOT / "scripts" / "narwhals_conformance.tsv"
API = ROOT / "docs" / "api.md"
STATUSES = ("implemented", "differs", "missing", "not applicable")
COLUMNS = ("scope", "name", "status", "here", "note")

# Table scope -> the docs/api.md section that holds its methods. `None`
# means the scope has no section (yet), so presence is not checked.
API_SECTIONS = {
    "top-level": "",
    "selectors": "selectors",
    "Expr": "Expr",
    "Expr.str": "StrNamespace",
    "Expr.dt": "DtNamespace",
    "Expr.list": "ListNamespace",
    "Expr.cat": "CatNamespace",
    "Expr.name": "NameNamespace",
    "Expr.struct": "Expr",
    "DataFrame": "DataFrame",
    "LazyFrame": "LazyFrame",
    "GroupBy": "GroupBy",
    "LazyGroupBy": "LazyGroupBy",
    "Series": "Series",
    "Series.str": "SeriesStr",
    "Series.dt": "SeriesDt",
    "Series.list": "SeriesList",
    "Series.cat": "SeriesCat",
    "Series.struct": "Series",
    "Schema": None,
    "dtypes": None,
}


# ---------------------------------------------------------------- table


def read_table(path=TABLE):
    version = None
    rows = []
    for lineno, line in enumerate(path.read_text().splitlines(), 1):
        if not line.strip():
            continue
        if line.startswith("#"):
            m = re.match(r"#\s*narwhals\s+(\S+)", line)
            if m and version is None:
                version = m.group(1)
            continue
        fields = line.split("\t")
        if fields[0] == "scope":
            continue
        fields += [""] * (len(COLUMNS) - len(fields))
        row = dict(zip(COLUMNS, (f.strip() for f in fields)))
        row["line"] = lineno
        rows.append(row)
    return version, rows


def write_rows(rows, path=TABLE):
    text = path.read_text()
    with path.open("a") as out:
        if not text.endswith("\n"):
            out.write("\n")
        for r in rows:
            out.write("\t".join(r[c] for c in COLUMNS) + "\n")


# ------------------------------------------------------------- api.md


def split_top(text, sep=","):
    """Split at `sep` outside brackets and quotes."""
    parts, depth, quote, cur = [], 0, None, []
    for ch in text:
        if quote:
            cur.append(ch)
            if ch == quote:
                quote = None
            continue
        if ch in "\"'":
            quote = ch
        elif ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
        elif ch == sep and depth == 0:
            parts.append("".join(cur).strip())
            cur = []
            continue
        cur.append(ch)
    if "".join(cur).strip():
        parts.append("".join(cur).strip())
    return parts


def close_paren(text, start):
    depth, quote = 0, None
    for i in range(start, len(text)):
        ch = text[i]
        if quote:
            if ch == quote:
                quote = None
        elif ch in "\"'":
            quote = ch
        elif ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
            if depth == 0:
                return i
    return len(text)


def parse_def(line):
    """`def name[...](args) -> R` -> (name, [param]) or None."""
    m = re.match(r"\s*def\s+(\w+)", line)
    if not m:
        return None
    name, i = m.group(1), m.end()
    if i < len(line) and line[i] == "[":
        i = close_paren(line, i) + 1
    if i >= len(line) or line[i] != "(":
        return None
    j = close_paren(line, i)
    params, kw_only = [], False
    for p in split_top(line[i + 1 : j]):
        p = re.sub(r"^(var|mut|out|ref|deinit|owned)\s+", "", p)
        if p == "/":
            continue
        if p == "*":
            kw_only = True
            continue
        if p.startswith("**"):
            params.append(dict(name=p[2:].split(":")[0], kind="varkw"))
            continue
        if p.startswith("*"):
            params.append(dict(name=p[1:].split(":")[0], kind="var"))
            kw_only = True
            continue
        bits = split_top(p, "=")
        head = bits[0]
        pname = head.split(":")[0].strip()
        if pname == "self":
            continue
        default = bits[1].strip() if len(bits) > 1 else None
        params.append(
            dict(
                name=pname,
                kind="kw" if kw_only else "pos",
                default=norm_mojo_default(default),
            )
        )
    return name, params


def norm_mojo_default(text):
    if text is None:
        return None
    m = re.fullmatch(r"(?:Int|Int64|Float64|Float32|UInt\d*|Int\d+)\((.*)\)", text)
    if m:
        text = m.group(1)
    m = re.fullmatch(r"Optional\[[^\]]*\]\((.*)\)", text)
    if m:
        text = m.group(1)
    if re.fullmatch(r"-?\d+\.\d*", text):
        text = repr(float(text))
    if text.startswith('"') and text.endswith('"'):
        return text
    if text.startswith("String(") and text.endswith(")"):
        return text[len("String(") : -1]
    return text


def read_api(path=API):
    """Section name -> {method name: [param lists, one per overload]}.

    The top-level functions are under "".
    """
    sections = defaultdict(lambda: defaultdict(list))
    current, in_code, toplevel_fn = None, False, False
    for line in path.read_text().splitlines():
        m = re.match(r"## `([^`]+)`( module)?\s*$", line)
        if m:
            current = m.group(1)
            in_code = False
            continue
        if current is None:
            continue
        if line.startswith("```"):
            in_code = not in_code
            continue
        if in_code:
            d = parse_def(line)
            if d and d[0] == current:
                sections[""][d[0]].append(d[1])
            continue
        m = re.match(r"- `(def .*)`\s*$", line)
        if m:
            d = parse_def(m.group(1))
            if d:
                sections[current][d[0]].append(d[1])
    return sections


# ------------------------------------------------------------ narwhals


def narwhals_scopes(nw):
    """Scope -> {name: object} for every public Narwhals name."""
    from narwhals.group_by import GroupBy, LazyGroupBy
    import narwhals.selectors as selectors

    def methods(cls):
        return {
            n: inspect.getattr_static(cls, n)
            for n in dir(cls)
            if not n.startswith("_")
        }

    expr = nw.col("a")
    scopes = {
        "Expr": methods(nw.Expr),
        "DataFrame": methods(nw.DataFrame),
        "LazyFrame": methods(nw.LazyFrame),
        "Series": methods(nw.Series),
        "GroupBy": methods(GroupBy),
        "LazyGroupBy": methods(LazyGroupBy),
    }
    for ns in ("str", "dt", "list", "cat", "name", "struct"):
        scopes["Expr." + ns] = methods(type(getattr(expr, ns)))
    import narwhals.series_str as s_str
    import narwhals.series_dt as s_dt
    import narwhals.series_list as s_list
    import narwhals.series_cat as s_cat
    import narwhals.series_struct as s_struct

    scopes["Series.str"] = methods(s_str.SeriesStringNamespace)
    scopes["Series.dt"] = methods(s_dt.SeriesDateTimeNamespace)
    scopes["Series.list"] = methods(s_list.SeriesListNamespace)
    scopes["Series.cat"] = methods(s_cat.SeriesCatNamespace)
    scopes["Series.struct"] = methods(s_struct.SeriesStructNamespace)
    # Schema subclasses OrderedDict; only its own methods are Narwhals API.
    scopes["Schema"] = {
        n: v for n, v in vars(nw.Schema).items() if not n.startswith("_")
    }
    scopes["selectors"] = {n: getattr(selectors, n) for n in selectors.__all__}
    top, dtypes = {}, {}
    classes = {"DataFrame", "LazyFrame", "Series", "Expr", "Schema"}
    modules = {"dtypes", "selectors", "exceptions"}
    for n in nw.__all__:
        obj = getattr(nw, n)
        if n in classes or n in modules:
            continue
        if n != "Implementation" and (
            inspect.isclass(obj) or isinstance(obj, nw.dtypes.DType)
        ):
            dtypes[n] = obj
        else:
            top[n] = obj
    scopes["top-level"] = top
    scopes["dtypes"] = dtypes
    return scopes


def is_property(obj):
    return isinstance(obj, property) or type(obj).__name__ in (
        "cached_property",
        "NamespaceProperty",
    )


def nw_params(obj):
    fn = obj
    if isinstance(fn, (staticmethod, classmethod)):
        fn = fn.__func__
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return None
    out = []
    for p in sig.parameters.values():
        if p.name in ("self", "cls"):
            continue
        kind = {
            p.VAR_POSITIONAL: "var",
            p.VAR_KEYWORD: "varkw",
            p.KEYWORD_ONLY: "kw",
        }.get(p.kind, "pos")
        if p.kind == p.POSITIONAL_ONLY:
            kind = "posonly"
        default = None
        if p.default is not p.empty:
            default = norm_py_default(p.default)
        out.append(dict(name=p.name, kind=kind, default=default))
    return out


NO_DEFAULT = "<sentinel>"


def norm_py_default(value):
    if type(value).__name__ == "_NoDefault":
        return NO_DEFAULT
    if isinstance(value, str):
        return '"' + value + '"'
    if isinstance(value, float):
        return repr(value)
    if isinstance(value, (bool, int)) or value is None:
        return repr(value)
    return repr(value)


# Arguments that choose or configure a Python backend.
PYTHON_ONLY = {"backend", "session", "native_namespace", "kwargs"}


def same_default(want, here):
    """Whether our default for an argument agrees with Narwhals'.

    `None` (or a sentinel object) in Narwhals means "not given"; any default
    here that stands for the same thing is accepted, since a call that leaves
    the argument out behaves the same. An argument Narwhals requires may have
    a default here.
    """
    if want is None:
        return True
    if want in ("None", NO_DEFAULT):
        return here is not None
    if here is None:
        return False
    if want == here:
        return True
    try:
        return float(want) == float(here)
    except ValueError:
        return False


def arg_diff(nw_ps, overloads):
    """Canonical text of how Narwhals' arguments differ from ours ("" if
    they agree). Extra arguments here are allowed."""
    items = []
    for p in nw_ps:
        if p["kind"] == "var":
            if not any(q["kind"] == "var" for ps in overloads for q in ps):
                items.append("*" + p["name"] + " not variadic")
            continue
        if p["kind"] == "varkw":
            if p["name"] in PYTHON_ONLY:
                continue
            if not any(q["kind"] == "varkw" for ps in overloads for q in ps):
                items.append("**" + p["name"] + " not accepted")
            continue
        if p["kind"] == "posonly":
            continue
        if p["name"] in PYTHON_ONLY:
            continue
        found = [q for ps in overloads for q in ps if q["name"] == p["name"]]
        if not found:
            items.append("no " + p["name"])
            continue
        if any(same_default(p["default"], q["default"]) for q in found):
            continue
        # An argument Narwhals defaults to None is satisfied by an overload
        # that leaves it out.
        if p["default"] in ("None", NO_DEFAULT) and any(
            all(q["name"] != p["name"] for q in ps) for ps in overloads
        ):
            continue
        here = found[0]["default"]
        want = p["default"]
        items.append(
            "%s=%s, here %s"
            % (
                p["name"],
                "required" if want is None else want,
                "required" if here is None else here,
            )
        )
    return "; ".join(items)


# ----------------------------------------------------------------- check


def lookup(api, scope, row):
    section = API_SECTIONS.get(scope)
    if section is None:
        return None
    names = [n for n in row["here"].split("|") if n] or [row["name"]]
    for n in names:
        if n in api.get(section, {}):
            return api[section][n]
    return []


def check(version, rows, api, nw_scopes, nw_version):
    errors = []
    seen = set()
    for r in rows:
        where = "line %d (%s.%s)" % (r["line"], r["scope"], r["name"])
        key = (r["scope"], r["name"])
        if key in seen:
            errors.append(where + ": duplicate row")
        seen.add(key)
        if r["scope"] not in API_SECTIONS:
            errors.append(where + ": unknown scope")
            continue
        if r["status"] not in STATUSES:
            errors.append(where + ": unknown status %r" % r["status"])
            continue
        if r["status"] != "implemented" and not r["note"]:
            errors.append(where + ": %s needs a note" % r["status"])
        if r["status"] == "missing" and not re.search(r"#\d+", r["note"]):
            errors.append(where + ": missing needs the issue that covers it")
        found = lookup(api, r["scope"], r)
        if found is None:
            if r["status"] in ("implemented",):
                errors.append(where + ": scope has no docs/api.md section")
            continue
        if r["status"] in ("implemented", "differs") and not found:
            errors.append(
                where
                + ": listed as %s but not in docs/api.md" % r["status"]
            )
        if r["status"] == "missing" and found:
            errors.append(
                where + ": in docs/api.md; record it as implemented or differs"
            )

    if nw_scopes is None:
        return errors
    if nw_version != version:
        errors.append(
            "table pins narwhals %s but %s is installed" % (version, nw_version)
        )
    table = {(r["scope"], r["name"]): r for r in rows}
    for scope, names in nw_scopes.items():
        for name in sorted(names):
            if (scope, name) not in table:
                errors.append(
                    "narwhals %s.%s has no row in the table" % (scope, name)
                )
    for (scope, name), r in table.items():
        if scope in nw_scopes and name not in nw_scopes[scope]:
            errors.append(
                "line %d: narwhals %s has no %s.%s"
                % (r["line"], nw_version, scope, name)
            )
            continue
        if scope not in nw_scopes or r["status"] not in ("implemented", "differs"):
            continue
        obj = nw_scopes[scope][name]
        found = lookup(api, scope, r)
        if not found or is_property(obj):
            continue
        ps = nw_params(obj)
        if ps is None:
            continue
        diff = arg_diff(ps, found)
        where = "line %d (%s.%s)" % (r["line"], scope, name)
        recorded = None
        if r["note"].startswith("args: "):
            recorded = r["note"][len("args: ") :].split(" | ")[0]
        if recorded is None and diff and r["status"] == "implemented":
            errors.append(
                where
                + ": arguments differ from Narwhals; fix them, or record"
                " `differs` (or `implemented` when the behaviour is the same)"
                " with note `args: %s | <why>`" % diff
            )
        elif recorded is not None and recorded != diff:
            errors.append(
                where
                + ": recorded `args: %s` but now %s"
                % (recorded, ("`args: " + diff + "`") if diff else "they match")
            )
    return errors


def report(rows):
    by = defaultdict(Counter)
    for r in rows:
        by[r["scope"]][r["status"]] += 1
    total = Counter()
    print("%-14s %5s %5s %5s %5s" % ("scope", "impl", "diff", "miss", "n/a"))
    for scope in API_SECTIONS:
        c = by.get(scope, Counter())
        total.update(c)
        print(
            "%-14s %5d %5d %5d %5d"
            % (
                scope,
                c["implemented"],
                c["differs"],
                c["missing"],
                c["not applicable"],
            )
        )
    print(
        "%-14s %5d %5d %5d %5d"
        % (
            "total",
            total["implemented"],
            total["differs"],
            total["missing"],
            total["not applicable"],
        )
    )


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--add-new", action="store_true")
    ap.add_argument(
        "--without-narwhals",
        action="store_true",
        help="check the table against docs/api.md only",
    )
    args = ap.parse_args(argv)
    version, rows = read_table()
    api = read_api()
    nw_scopes = nw_version = None
    if not args.without_narwhals:
        try:
            import narwhals as nw
        except ImportError:
            print(
                "narwhals is not importable; run under `pixi exec --spec"
                " narwhals==%s --spec python=3.12` or pass --without-narwhals"
                % version,
                file=sys.stderr,
            )
            return 2
        nw_scopes, nw_version = narwhals_scopes(nw), nw.__version__
    if args.add_new and nw_scopes is not None:
        have = {(r["scope"], r["name"]) for r in rows}
        new = [
            dict(scope=s, name=n, status="missing", here="", note="#1700")
            for s, names in nw_scopes.items()
            for n in sorted(names)
            if (s, n) not in have
        ]
        write_rows(new)
        print("added %d rows" % len(new))
        version, rows = read_table()
    if args.report:
        report(rows)
    errors = check(version, rows, api, nw_scopes, nw_version)
    for e in errors:
        print(e, file=sys.stderr)
    if errors:
        print(
            "%d Narwhals conformance problems (scripts/narwhals_conformance.tsv)"
            % len(errors),
            file=sys.stderr,
        )
        return 1
    print("Narwhals %s conformance table matches docs/api.md" % version)
    return 0


if __name__ == "__main__":
    sys.exit(main())
