r"""Estimate register pressure before hardware allocation for isolated sort tiles.

Run on macOS with Xcode and Mojo 1.3. Use these commands from the repository root.

    mkdir -p build
    for variant in False True; do
      printf 'from bench_tile_exchange import profile_tiles\ndef main() raises:\n    profile_tiles[True, %s]()\n' "$variant" > build/tile.mojo
      pixi run --locked mojo build -O2 -j 3 -I benchmarks/metal -I . --target-accelerator=metal:1 build/tile.mojo -o "build/tile-$variant"
    done
    python3 benchmarks/tools/apple/ticket_liveness.py build/tile-False build/tile-True

The first binary uses shared storage and the second uses SIMD shuffles.
Count simultaneously live SSA values before each non-phi AIR instruction,
weighting instructions equally. Count a predicate as one 32-bit slot, i64
and pointers as two, and position vectors as three. This cannot measure
register allocation or spills. Reject unexpected compiler output.
"""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import re
from statistics import median
import struct
import subprocess
import tempfile


VALUE = r"%[-.\w]+"


def embedded_library(binary):
    # The size in the MTLB header includes the header itself.
    starts = [m.start() for m in re.finditer(b"MTLB", binary)]
    if len(starts) != 1 or starts[0] + 24 > len(binary):
        raise ValueError("Expected one embedded Metal library")
    start = starts[0]
    size, = struct.unpack_from("<Q", binary, start + 16)
    if size < 24 or size > len(binary) - start:
        raise ValueError("Invalid Metal library length")
    return binary[start:start + size]


def slots(kind):
    if "*" in kind:
        return 2
    if kind.startswith("<3 x i32>"):
        return 3
    match = re.match(r"i(1|16|32|64)\b", kind)
    if not match:
        raise ValueError(f"Unknown AIR type {kind}")
    return 2 if match[1] == "64" else 1


def result_width(expr):
    op, args = expr.split(" ", 1)
    if op == "getelementptr":
        return 2
    if op == "icmp":
        return 1
    if op == "extractelement" and args.startswith("<3 x i32>"):
        return 1
    if op in {"bitcast", "trunc", "zext"}:
        return slots(args.split(" to ")[1].split(",")[0])
    if op == "select":
        return slots(args.split(",")[1].strip())
    if op in {"add", "and", "call", "load", "mul", "phi", "shl", "xor"}:
        return slots(re.sub(r"^(?:(?:nuw|nsw) )+", "", args.split(",")[0]))
    raise ValueError(f"Unsupported AIR instruction {expr}")


def pressure(text):
    if text.count("define ") != 1 or "define void " not in text or "p:64:64" not in text:
        raise ValueError("Expected a single kernel with 64-bit pointers")
    header, body = text.split("define void ")[1].split("\n", 1)
    arguments = header.split("(", 1)[1].rsplit(")", 1)[0].split(", ")
    widths = {arg.split()[-1]: slots(arg) for arg in arguments}
    parameters = set(widths)
    # An unnamed entry block follows the numbered arguments.
    entry = current = "%" + str(sum(v[1:].isdigit() for v in parameters))
    instructions = defaultdict(list)
    phi = defaultdict(set)
    edges = defaultdict(set)
    successors = {}
    for line in body.split("\n}")[0].splitlines():
        expr = line.partition(";")[0].strip()
        if not expr:
            continue
        if expr.endswith(":"):
            current = "%" + expr[:-1]
            continue
        if current in successors:
            raise ValueError(f"Instruction after terminator in {current}")
        result = None
        if " = " in expr:
            result, expr = expr.split(" = ", 1)
            if result in widths:
                raise ValueError(f"Duplicate definition {result}")
            widths[result] = result_width(expr)
            if expr.startswith("phi "):
                # A phi operand is only live on its incoming edge.
                phi[current].add(result)
                pairs = re.findall(r"\[ ([^,]+), (" + VALUE + r") \]", expr)
                if not pairs or len(pairs) != expr.count("["):
                    raise ValueError(f"Malformed phi {expr}")
                for value, predecessor in pairs:
                    if value.startswith("%"):
                        edges[predecessor, current].add(value)
                continue
        elif expr.startswith("br "):
            successors[current] = re.findall("label (" + VALUE + ")", expr)
            expr = expr.partition("label")[0]
        elif expr == "ret void":
            successors[current] = []
        elif not expr.startswith(("store ", "call void ")):
            raise ValueError(f"Unexpected instruction {expr}")
        uses = set(re.findall(VALUE, expr))
        instructions[current].append((result, uses, "@air.wg.barrier(" in expr))

    targets = {target for group in successors.values() for target in group}
    if set(successors) != set(instructions) or targets != set(instructions) - {entry}:
        raise ValueError("Incomplete control flow")
    if any(b not in successors.get(a, ()) for a, b in edges):
        raise ValueError("Unknown phi predecessor")

    # Solve live-in sets to a fixed point, including back edges.
    incoming = {b: set() for b in instructions}
    changed = True
    while changed:
        changed = False
        samples, barriers = [], []
        for b in reversed(instructions):
            live = set()
            for target in successors[b]:
                live.update(incoming[target], edges[b, target])
            for result, operands, barrier in reversed(instructions[b]):
                live.discard(result)
                live.update(operands)
                point = (len(live), sum(widths[key] for key in live))
                samples.append(point)
                if barrier:
                    barriers.append(point)
            live.difference_update(phi[b])
            if live != incoming[b]:
                changed = True
                incoming[b] = live
    if not incoming[entry] <= parameters:
        raise ValueError("Undefined value at kernel entry")
    values, words = zip(*samples)
    return {
        "blocks": len(instructions),
        "instructions": len(samples),
        "barriers": len(barriers),
        "peak_live_values": max(values),
        "median_live_values": median(values),
        "peak_virtual_32bit_slots": max(words),
        "median_virtual_32bit_slots": median(words),
        "peak_live_values_at_barrier": max((v for v, _ in barriers), default=0),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binaries", nargs="+", type=Path)
    result = {}
    with tempfile.TemporaryDirectory() as folder:
        library = Path(folder) / "tile.metallib"
        for binary in parser.parse_args().binaries:
            library.write_bytes(embedded_library(binary.read_bytes()))
            air = subprocess.check_output(
                ["xcrun", "metal-objdump", "-d", library], text=True
            )
            result[str(binary)] = pressure(air)
    print(json.dumps({"air_liveness": result, "physical_registers": None,
                      "spills": None}, indent=2))


if __name__ == "__main__":
    main()
