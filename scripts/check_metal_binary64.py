"""Write exact binary64 arithmetic fixtures for the Apple device check.

Represent each finite operand as an integer number of minimum subnormals.
Search independently for adjacent representable outputs. All distances,
including those for division and gradual underflow, are exact integers
after multiplying through by the denominator.
"""
import argparse
from pathlib import Path
from random import Random


SIGN = 1 << 63
INF = 0x7FF0000000000000
UNIT = 1 << 1074


def units(bits):
    """Nonnegative finite encodings, with INF as the next virtual value."""
    exponent, fraction = divmod(bits, 1 << 52)
    return ((1 << 52) + fraction) << (exponent - 1) if exponent else fraction


def nearest(numerator, denominator, negative_zero=False):
    sign = SIGN if numerator < 0 or (not numerator and negative_zero) else 0
    numerator = abs(numerator)
    low, high = 0, INF
    while low + 1 < high:
        mid = (low + high) // 2
        if units(mid) * denominator <= numerator:
            low = mid
        else:
            high = mid
    # The same midpoint test handles the largest finite value and overflow.
    below = numerator - units(low) * denominator
    above = units(high) * denominator - numerator
    return sign | (low if below < above or (below == above and low % 2 == 0) else high)


def results(x, y):
    a = units(x & ~SIGN) * (-1 if x & SIGN else 1)
    b = units(y & ~SIGN) * (-1 if y & SIGN else 1)
    sign = (x ^ y) & SIGN
    yield nearest(a + b, 1, x & y & SIGN)
    yield nearest(a - b, 1, x & ~y & SIGN)
    yield nearest(a * b, UNIT, sign)
    if b:
        yield nearest(a * UNIT * (-1 if b < 0 else 1), abs(b), sign)
    else:
        # Zero divided by zero is checked by class on the device.
        yield (sign | INF) if a else INF + 1


def pairs():
    edges = [0, 1, 2, 3, (1 << 52) - 1, 1 << 52, (1 << 52) + 1,
             0x3CA0000000000000, 0x3FE0000000000000, 0x3FEFFFFFFFFFFFFF,
             0x3FF0000000000000, 0x3FF0000000000001, 0x4000000000000000,
             0x4008000000000000, 0x7C90000000000000, INF - 2, INF - 1]
    for a in edges:
        for b in edges:
            for x in (a, a | SIGN):
                for y in (b, b | SIGN):
                    yield x, y
    rng = Random(12907)
    for exp in range(1, 2047):
        x = (exp << 52) + rng.getrandbits(52)
        yield x, x ^ SIGN
        yield x, rng.randrange(INF) | SIGN
        yield x | SIGN, rng.randrange(INF)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with args.output.open("w", encoding="ascii") as stream:
        for x, y in pairs():
            # Mojo's decimal parser accepts signed Int values.
            row = (x, y, *results(x, y))
            print(*(v - 2 * SIGN if v & SIGN else v for v in row), sep=",", file=stream)


if __name__ == "__main__":
    main()
