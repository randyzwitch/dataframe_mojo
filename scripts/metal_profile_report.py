"""Check a successful strict Metal profile log against its example source."""

import argparse
import io
import json
import re
import tokenize
from pathlib import Path


EXAMPLE = Path(__file__).resolve().parents[1] / "examples/metal_api_profile.mojo"
HEADER = "case parity auto_launches forced_device status submitted completed fallback_reason"


def expected_devices(source):
    """Read literal case names and placement controls from the Mojo example.

    Only the argument boundaries matter. Skip comments and keep strings as
    single tokens, including strings containing commas, quotes or brackets.
    """
    skip = {tokenize.NL, tokenize.NEWLINE, tokenize.INDENT, tokenize.DEDENT, tokenize.COMMENT}
    tokens = [
        token.string for token in tokenize.generate_tokens(io.StringIO(source).readline)
        if token.type not in skip
    ]
    expected = {}
    for i, call in enumerate(tokens[:-1]):
        if call not in ("check", "empty_parity") or tokens[i + 1] != "(":
            continue
        if i and tokens[i - 1] == "def":
            continue
        args = [[]]
        depth = 0
        j = i + 2
        while j < len(tokens):
            token = tokens[j]
            j += 1
            if depth == 0 and token == ")":
                break
            if depth == 0 and token == ",":
                args.append([])
                continue
            if token in ("(", "[", "{"):
                depth += 1
            elif token in (")", "]", "}"):
                depth -= 1
            args[-1].append(token)
        else:
            raise ValueError("Unfinished Metal profile call")
        if not args[-1]:
            args.pop()
        if (call == "check" and len(args) >= 3
                and args[-1][:2] == ["nonstreaming_budget", "="]):
            budget = args.pop()
            if len(budget) != 3 or not re.fullmatch(r"[1-9][0-9]*", budget[2]):
                raise ValueError("Expected a literal positive memory budget")
        if len(args) not in (2, 3) or len(args[0]) != 1 or not args[1]:
            raise ValueError("Expected a named Metal profile query")
        label = args[0][0]
        if not re.fullmatch(r'"[^"\\\s]+"', label):
            raise ValueError(f"Expected a literal profile name, got {label}")
        key = call, label[1:-1]
        if key in expected:
            raise ValueError(f"Duplicate profile query {key}")
        device = "metal"
        if len(args) == 3:
            flag = args[2]
            if flag[:2] == ["gpu", "="]:
                flag = flag[2:]
            if call != "check" or flag not in (["True"], ["False"]):
                raise ValueError(f"Expected a literal device control for {key}")
            device = "metal" if flag == ["True"] else "cpu"
        expected[key] = device if call == "check" else "empty"
    if not expected:
        raise ValueError("No Metal profile queries found")
    return expected


def summarize(source, lines):
    """Require exactly one complete observation per named call in the example."""
    try:
        pending = expected_devices(source)
    except (tokenize.TokenError, IndentationError) as error:
        raise ValueError("Invalid Metal profile source") from error
    metal = empty = launches = 0
    host = {}
    rows = iter(lines)
    if next(rows, "").strip() != HEADER:
        raise ValueError("Expected the Metal profile header")
    for number, row in enumerate(rows, 2):
        fields = row.split(maxsplit=7)
        if not fields:
            continue
        if fields[0] == "empty":
            if len(fields) != 3 or fields[2] != "True":
                raise ValueError(f"Invalid empty-input result on line {number}")
            key = ("empty_parity", fields[1])
            empty += 1
        else:
            if len(fields) < 7 or fields[1:3] != ["True", "0"]:
                raise ValueError(f"Invalid parity or automatic placement on line {number}")
            name, _, _, device, status, submitted, completed, *reason = fields
            key = ("check", name)
            if int(submitted) != int(completed):
                raise ValueError(f"Incomplete launches for {name}")
            count = int(completed)
            if device == "metal" and status == "completed" and count > 0:
                metal += 1
                launches += count
            elif device == "cpu" and status in ("cpu", "cpu_fallback") and count == 0:
                host[name] = reason[0].strip() if reason else status
            else:
                raise ValueError(f"Inconsistent device result for {name}")
        if key not in pending:
            raise ValueError(f"Unknown or duplicate observation on line {number}")
        expected = pending.pop(key)
        if key[0] == "check" and device != expected:
            raise ValueError(f"{key[1]} expected {expected}, got {device}")
    if pending:
        raise ValueError(f"Missing observations for {sorted(pending)}")
    return {
        "queries": metal + len(host),
        "metal_results": metal,
        "cpu_results": len(host),
        "cpu_reasons": host,
        "completed_launches": launches,
        "empty_checks": empty,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path, help="stdout from the successful --strict run")
    args = parser.parse_args()
    try:
        with args.log.open(encoding="utf-8") as lines:
            result = summarize(EXAMPLE.read_text(encoding="utf-8"), lines)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
