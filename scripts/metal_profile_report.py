"""Check a successful strict Metal profile log against its example source."""

import argparse
import json
import re
from pathlib import Path


EXAMPLE = Path(__file__).resolve().parents[1] / "examples/metal_api_profile.mojo"
HEADER = "case parity auto_launches forced_device status submitted completed fallback_reason"


def summarize(source, lines):
    """Require exactly one complete observation per named call in the example."""
    calls = re.findall(r'\b(check|empty_parity)\(\s*"([^"]+)"', source)
    pending = set(calls)
    if not calls or len(pending) != len(calls):
        raise ValueError("Missing or duplicate case names in the example")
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
        pending.remove(key)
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
