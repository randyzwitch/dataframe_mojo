#!/usr/bin/env python3
"""Differential fuzzer: random operation chains, our engine against Polars.

Each case is a few random input tables (written as Parquet, Arrow IPC or
CSV) and a random plan of frame operations. The Mojo driver
(tests/fuzz/fuzz_driver.mojo, compiled once) runs the plan eagerly and
lazily; Polars runs the same plan as the reference. Results are compared
with float tolerance, ignoring row order unless the plan fixes it.

A failing case is shrunk (operations, expressions, rows and columns are
dropped while it still fails the same way) and saved under the output
directory as a replayable case.

    pixi run -e oracle fuzz --cases 500 --seed 1
    pixi run -e oracle python3 tests/fuzz/fuzz.py replay build/fuzz/failures/<case>

See tests/fuzz/README.md.
"""

import argparse
import datetime as dt
import decimal
import functools
import json
import math
import os
import random
import re
import shutil
import subprocess
import sys
import time
import traceback
import warnings
from fractions import Fraction
from pathlib import Path

import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.feather as feather
import pyarrow.ipc as ipc

# The oracle's map_elements lambdas are deliberate.
warnings.filterwarnings("ignore", category=pl.exceptions.PolarsInefficientMapWarning)

ROOT = Path(__file__).resolve().parents[2]
MODES = ["eager", "lazy", "lazy_noopt", "lazy_mem"]
# Polars' streaming engine gives a grouped var/std with ddof=0 of an
# all-null group as 0.0; its in-memory engine gives null, as we do.
ORACLE_ENGINE = "in-memory"
RTOL = 1e-6
# Float32 holds 24 significant bits (an ulp is about 6e-8 relative), so two
# correct answers that round their steps differently can be several ulps
# apart; 1e-5 is about 80 ulps.
F32_RTOL = 1e-5
MAX_ROWS = 600_000
# The most cells a step's result may hold: MAX_ROWS rows of a 20 column
# frame, wider than any table the generator makes.
MAX_CELLS = 20 * MAX_ROWS
# What a Polars run can fail with: a panic (raised for some invalid
# requests, such as an unsorted time window index) is not an Exception.
ORACLE_FAILURES = (Exception, pl.exceptions.PanicException)
# The error both engines raise when a join's validate finds repeated keys.
VALIDATION_ERROR = "join keys did not fulfill"
ATOL = 1e-8

# Our errors that are documented choices rather than bugs: integer
# arithmetic raises on overflow where Polars wraps. And one limit still to be
# lifted: update() fills a column's nulls, which list and struct columns do not
# support yet (#1780).
ALLOWED_ERRORS = ["overflow", "fill_null does not support list or struct"]

# ---------------------------------------------------------------------------
# Types. A dtype is a short spec string shared by the generator, the driver
# (as a DataType.parse name) and the Polars side.

INTS = ["int8", "int16", "int32", "int64", "uint8", "uint16", "uint32", "uint64"]
# Integer types that arise only from expressions (UInt64 beside a signed
# type promotes to Int128); the file formats tables go through have none.
WIDE_INTS = ["int128"]
FLOATS = ["float32", "float64"]
SCALAR_TYPES = INTS + FLOATS + [
    "bool",
    "string",
    "categorical",
    "date",
    "datetime",
    "decimal[10,2]",
    # Float16 is carried, compared, sorted, grouped and joined on, but not
    # computed with: it is not in FLOATS, so the numeric generators leave it
    # alone (see the README on tolerances).
    "float16",
]
NESTED_TYPES = [
    "list[int64]",
    "list[string]",
    "array[int64,3]",
    "struct",
    # Carried, hashed, grouped and compared, with no expressions of their own:
    # a Float16 leaf, and one beside a wide unsigned one.
    "list[float16]",
    "struct_numbers",
]
# How often an expression calls a user function (map_batches,
# map_elements); FUZZ_UDF raises it to fuzz those calls.
UDF_RATE = float(os.environ.get("FUZZ_UDF", "0.04"))


@functools.lru_cache(maxsize=None)
def pl_dtype(spec):
    m = {
        "int8": pl.Int8,
        "int16": pl.Int16,
        "int32": pl.Int32,
        "int64": pl.Int64,
        "uint8": pl.UInt8,
        "uint16": pl.UInt16,
        "uint32": pl.UInt32,
        "uint64": pl.UInt64,
        "int128": pl.Int128,
        "float16": pl.Float16,
        "float32": pl.Float32,
        "float64": pl.Float64,
        "bool": pl.Boolean,
        "string": pl.String,
        "binary": pl.Binary,
        "categorical": pl.Categorical,
        "date": pl.Date,
        "datetime": pl.Datetime("us"),
        "decimal[10,2]": pl.Decimal(10, 2),
        "list[int64]": pl.List(pl.Int64),
        "list[string]": pl.List(pl.String),
        "array[int64,3]": pl.Array(pl.Int64, 3),
        "struct": pl.Struct({"x": pl.Int64, "y": pl.String}),
        "list[float16]": pl.List(pl.Float16),
        "struct_numbers": pl.Struct({"h": pl.Float16, "u": pl.UInt64}),
    }
    return m[spec]


def spec_of(dtype):
    """Our spec for a Polars dtype, or None when the generator should not
    build expressions on it."""
    if dtype == pl.Categorical:
        return "categorical"
    for s in SCALAR_TYPES + WIDE_INTS + NESTED_TYPES:
        if s == "categorical":
            continue
        if dtype == pl_dtype(s):
            return s
    if isinstance(dtype, pl.Datetime):
        return "datetime_other"
    if isinstance(dtype, pl.Decimal):
        return "decimal_other"
    if isinstance(dtype, pl.List):
        return "list_other"
    if isinstance(dtype, pl.Array):
        return "array_other"
    if isinstance(dtype, pl.Struct):
        return "struct_other"
    if dtype == pl.Null:
        return "null"
    if isinstance(dtype, pl.Duration):
        return "duration"
    return None


def is_int(s):
    return s in INTS or s in WIDE_INTS


def is_float(s):
    return s in FLOATS


def is_numeric(s):
    return is_int(s) or is_float(s)


def is_signed(s):
    return s in ("int8", "int16", "int32", "int64", "int128")


def _bits(s):
    return int(s.lstrip("uint"))


def _holds(wide, narrow):
    if is_signed(wide) == is_signed(narrow):
        return _bits(wide) >= _bits(narrow)
    return is_signed(wide) and _bits(wide) > _bits(narrow)


def int_promotion(a, b, arithmetic):
    """Our type for two integer specs combined (docs/dev/expressions.md): the
    one that holds the other; otherwise Int64 for arithmetic and the
    narrowest signed type holding both for comparisons and branches; Int128
    for UInt64 beside a signed type."""
    if _holds(a, b):
        return a
    if _holds(b, a):
        return b
    unsigned = a if not is_signed(a) else b
    signed = b if unsigned == a else a
    if _bits(unsigned) >= 64:
        return "int128"
    if arithmetic:
        return "int64"
    bits = max(_bits(signed), 2 * _bits(unsigned))
    return "int%d" % max(8, 1 << (bits - 1).bit_length())


def promotable_with(schema, t, arithmetic):
    """Columns an expression of spec t may meet: the same type, or for
    integers any integer type that promotes with it."""
    out = []
    for k, v in schema.items():
        if v is None:
            continue
        if v == t:
            out.append((k, t))
        elif is_int(t) and is_int(v):
            p = int_promotion(t, v, arithmetic)
            if p is not None:
                out.append((k, p))
    return out


def is_orderable(s):
    return s in SCALAR_TYPES or s in WIDE_INTS


def is_key(s):
    return (s in SCALAR_TYPES or s in WIDE_INTS) and s != "float32"


# ---------------------------------------------------------------------------
# Random tables.

WORDS = ["", "a", "b", "ab", "B", "x y", "héllo", "日本", "🙂", "zz", "a,b", "Ab"]
CATS = ["red", "green", "blue", "", "ünï", "black"]


def gen_values(rng, spec, n, card):
    """n values of spec (None for null); card bounds distinct values so
    keys repeat."""
    null_p = rng.choice([0.0, 0.0, 0.1, 0.3, 1.0 if rng.random() < 0.03 else 0.2])

    def small_float():
        """A nested Float16: few distinct values, so whole rows repeat."""
        return rng.choice([None, 0.0, -0.0, float("nan"), 0.5, -2.0, float("inf")])

    def one():
        if rng.random() < null_p:
            return None
        if spec in ("int8", "int16", "int32", "int64"):
            lim = {"int8": 20, "int16": 300, "int32": 5000, "int64": 100000}[spec]
            lim = min(lim, card) if rng.random() < 0.8 else lim
            return rng.randint(-lim, lim)
        if spec in ("uint8", "uint16", "uint32", "uint64"):
            lim = {"uint8": 40, "uint16": 600, "uint32": 9000, "uint64": 200000}[spec]
            lim = min(lim, card) if rng.random() < 0.8 else lim
            return rng.randint(0, lim)
        if spec in FLOATS or spec == "float16":
            r = rng.random()
            if r < 0.05:
                return float("nan")
            if r < 0.07:
                return rng.choice([float("inf"), float("-inf"), -0.0])
            if r < 0.6:
                return float(rng.randint(-card, card)) / 2.0
            v = rng.uniform(-1000, 1000)
            narrow = spec in ("float32", "float16")
            return float(pl.Series([v], dtype=pl_dtype(spec))[0]) if narrow else v
        if spec == "bool":
            return rng.random() < 0.5
        if spec == "string":
            if rng.random() < 0.6:
                return rng.choice(WORDS[: max(2, min(len(WORDS), card))])
            return "".join(rng.choice("abcxyzé日 ") for _ in range(rng.randint(0, 6)))
        if spec == "categorical":
            return rng.choice(CATS[: max(2, min(len(CATS), card))])
        if spec == "date":
            return dt.date(2000, 1, 1) + dt.timedelta(days=rng.randint(-card * 30, card * 30))
        if spec == "datetime":
            return dt.datetime(2020, 1, 1) + dt.timedelta(
                seconds=rng.randint(-card * 5000, card * 5000),
                microseconds=rng.choice([0, 0, rng.randint(0, 999999)]),
            )
        if spec == "decimal[10,2]":
            return decimal.Decimal(rng.randint(-card * 100, card * 100)).scaleb(-2)
        if spec == "list[int64]":
            return [
                None if rng.random() < 0.1 else rng.randint(-card, card)
                for _ in range(rng.choice([0, 1, 1, 2, 3, 5]))
            ]
        if spec == "array[int64,3]":
            return [
                None if rng.random() < 0.1 else rng.randint(-card, card)
                for _ in range(3)
            ]
        if spec == "list[string]":
            return [
                None if rng.random() < 0.1 else rng.choice(WORDS)
                for _ in range(rng.choice([0, 1, 2, 3]))
            ]
        if spec == "list[float16]":
            return [
                small_float() for _ in range(rng.choice([0, 1, 1, 2, 3]))
            ]
        if spec == "struct_numbers":
            return {
                "h": small_float(),
                # The top bits too, which small values leave clear.
                "u": None if rng.random() < 0.1 else rng.choice([0, 1, 2**63, 2**64 - 1]),
            }
        if spec == "struct":
            return {
                "x": None if rng.random() < 0.1 else rng.randint(-card, card),
                "y": None if rng.random() < 0.1 else rng.choice(WORDS[:4]),
            }
        raise ValueError(spec)

    return [one() for _ in range(n)]


def gen_table(rng, n, prefix, shared_keys):
    """A table of n rows. shared_keys (name -> spec) are columns every table
    of the case has, so joins and concats find matching keys."""
    cols = {}
    specs = {}
    card = rng.choice([2, 3, 5, 10, 50, 1000])
    for name, spec in shared_keys.items():
        cols[name] = gen_values(rng, spec, n, card)
        specs[name] = spec
    for i in range(rng.randint(1, 5)):
        pool = SCALAR_TYPES if rng.random() < 0.85 else NESTED_TYPES
        spec = rng.choice(pool)
        if "struct" in FOCUS and rng.random() < 0.3:
            spec = "struct"
        name = f"{prefix}{i}_{spec.split('[')[0]}"
        cols[name] = gen_values(rng, spec, n, card)
        specs[name] = spec
    df = pl.DataFrame(
        {k: pl.Series(k, v, dtype=pl_dtype(specs[k])) for k, v in cols.items()}
    )
    return df, specs


def csv_ok(specs):
    return all(s not in NESTED_TYPES for s in specs.values())


# ---------------------------------------------------------------------------
# S-expression serialization for the driver.


def atom(v):
    if isinstance(v, bool):
        return "b:1" if v else "b:0"
    if isinstance(v, int):
        return f"i:{v}"
    if isinstance(v, float):
        if math.isnan(v):
            return "f:nan"
        if math.isinf(v):
            return "f:inf" if v > 0 else "f:-inf"
        return f"f:{v!r}"
    if isinstance(v, str):
        return "s:" + v.encode("utf-8").hex()
    raise TypeError(v)


def sexp(node):
    if isinstance(node, (tuple, list)):
        return "(" + " ".join([node[0]] + [sexp(k) for k in node[1:]]) + ")"
    return atom(node)


# ---------------------------------------------------------------------------
# Polars translation of expressions and plans.


def pl_lit_typed(spec, v):
    return pl.lit(v, dtype=pl_dtype(spec))


def weighted_rolling_quantile(values, q, method, window, min_samples, center,
                              weights):
    """Polars' weighted rolling quantile (polars-compute
    rolling/no_nulls/quantile.rs, compute_wq) with equal values kept in row
    order. Polars sorts each window with an unstable sort, so when the
    cumulative weight crosses h inside a run of equal values, its answer
    depends on how the sort happened to order their weights: [-0.5, 0, 0]
    with weights [1, 0.5, 3] gives 0.0 and with [1, 3, 0.5] gives -0.25
    (#1540). Equal values here stay in row order, as they do in our engine.
    NaN sorts above every number and -0.0 ties with 0.0, as in Polars."""
    n = len(values)
    ms = window if min_samples is None else min_samples
    total = sum(weights)
    out = []
    for i in range(n):
        if center:
            right = (window + 1) // 2
            start, end = max(i - (window - right), 0), min(n, i + right)
        else:
            start, end = max(i - (window - 1), 0), i + 1
        span = end - start
        if span < ms:
            out.append(None)
            continue
        if center:
            w0 = max(window // 2 - (i - start), 0)
        else:
            w0 = window - span if start == 0 else 0
        buf = [
            (values[start + k - w0], weights[k])
            for k in range(w0, w0 + span)
            if weights[k] != 0
        ]
        if not buf:
            out.append(None)
            continue
        buf.sort(
            key=lambda p: (math.isnan(p[0]), 0.0 if math.isnan(p[0]) else p[0])
        )
        # A window cut short at the start is weighed by the weights it covers.
        wsum = total if span == window else sum(w for _, w in buf)
        s = s_old = 0.0
        vk = v_old = 0.0
        h = q * (wsum - buf[0][1]) + buf[0][1]
        for v, w in buf:
            if s > h:
                break
            s_old, v_old, vk = s, vk, v
            s += w
        if h == s_old or method == "lower":
            r = v_old
        elif method == "higher":
            r = vk
        elif method == "nearest":
            r = v_old if s - h > h - s_old else vk
        elif method == "equiprobable":
            r = vk if s > math.ceil(wsum * q) - 1 else v_old
        elif method == "midpoint":
            r = (vk + v_old) * 0.5
        else:
            r = v_old + (h - s_old) / (s - s_old) * (vk - v_old)
        out.append(r)
    return out


def weighted_rolling_var(values, window, min_samples, center, weights, std):
    """Polars' weighted rolling variance (polars-compute
    rolling/no_nulls/moment.rs: weights normalized, no ddof) computed in two
    passes. Polars takes E[x^2] - E[x]^2 in one pass, which cancels on large
    values that differ by little: near 5e4 with a spread under 1 it is off
    in the 7th digit (#1591). Our engine gives the exact value, so the
    oracle does too. A window cut short at an edge uses the weights it
    covers, lined up as in Polars (det_weights_start)."""
    n = len(values)
    ms = window if min_samples is None else min_samples
    out = []
    for i in range(n):
        if center:
            right = (window + 1) // 2
            start, end = max(i - (window - right), 0), min(n, i + right)
        else:
            start, end = max(i - (window - 1), 0), i + 1
        span = end - start
        if span < ms:
            out.append(None)
            continue
        if center:
            w0 = max(window // 2 - (i - start), 0)
        else:
            w0 = window - span if start == 0 else 0
        pairs = [(values[start + k - w0], weights[k]) for k in range(w0, w0 + span)]
        total = sum(w for _, w in pairs)
        if total == 0:
            out.append(None)
            continue
        mean = sum(v * w for v, w in pairs) / total
        var = sum(w * (v - mean) * (v - mean) for v, w in pairs) / total
        out.append(math.sqrt(var) if std else var)
    return out


def ewm_var(values, T, alpha, adjust, bias, min_samples, ignore_nulls, std):
    """Polars' exponentially weighted variance, with the squared differences
    from the mean kept as rationals of 200 bits. Polars updates them from a
    rounded mean, which is off by up to 3% for large values close together
    (1e5 apart near 1.8e19; #1793). The unbiased correction is computed in
    the column's type T, as both engines do: after a run of nulls it can
    cancel to 0, which makes the row null."""

    def cut(x):
        if x == 0:
            return x
        shift = 200 - (x.numerator.bit_length() - x.denominator.bit_length())
        scale = Fraction(2) ** shift
        return Fraction(round(x * scale)) / scale

    exact_alpha = Fraction(alpha)
    exact_fresh = Fraction(1) if adjust else exact_alpha
    keep, fresh = T(1) - T(alpha), T(1) if adjust else T(alpha)
    out, seen, finite = [], 0, True
    mean = cov = Fraction(0)
    weight = Fraction(1)
    grown_weight = weights = squares = T(1)
    for x in values:
        if seen and (x is not None or not ignore_nulls):
            weight = cut(weight * (1 - exact_alpha))
            grown_weight *= keep
            weights *= keep
            squares *= keep * keep
        if x is None:
            out.append(None)
            continue
        seen += 1
        if seen == 1:
            finite = math.isfinite(x)
            mean = Fraction(x) if finite else mean
        else:
            finite = finite and math.isfinite(x)
            grown = weight + exact_fresh
            if finite:
                step = Fraction(x) - mean
                share = exact_fresh / grown
                cov = cut(weight / grown * (cov + share * step * step))
                mean = cut(mean + step * share)
            weight = cut(grown) if adjust else Fraction(1)
            total = grown_weight + fresh
            weights += fresh
            squares += fresh * fresh
            if not adjust:
                weights /= total
                squares /= total * total
            grown_weight = total if adjust else T(1)
        result = float(cov) if finite or seen == 1 else math.nan
        if not bias:
            square = weights * weights
            rest = square - squares
            result = result * float(square / rest) if rest > 0 else None
        if seen < max(min_samples, 1) or result is None:
            out.append(None)
        else:
            out.append(math.sqrt(result) if std else result)
    return out


def pl_ewm_var(expr, alpha, adjust, bias, min_samples, ignore_nulls, std):
    """ewm_var or ewm_std as a Polars expression, computed by ewm_var."""

    def run(s):
        dtype = pl.Float32 if s.dtype == pl.Float32 else pl.Float64
        return pl.Series(
            ewm_var(s.cast(pl.Float64).to_list(),
                    np.float32 if dtype == pl.Float32 else np.float64, alpha, adjust, bias,
                    min_samples, ignore_nulls, std),
            dtype=pl.Float64,
        ).cast(dtype)

    return expr.map_batches(run)


def pl_weighted_rolling_var(expr, window, min_samples, center, weights, std):
    """The weighted rolling var/std as a Polars expression, computed by
    weighted_rolling_var. Float32 input gives Float32, as in Polars."""

    def run(s):
        dtype = pl.Float32 if s.dtype == pl.Float32 else pl.Float64
        return pl.Series(
            weighted_rolling_var(
                s.cast(pl.Float64).to_list(), window, min_samples, center,
                weights, std,
            ),
            dtype=pl.Float64,
        ).cast(dtype)

    return expr.map_batches(run)


def pl_weighted_rolling_quantile(expr, q, method, window, min_samples, center,
                                 weights):
    """The weighted rolling quantile as a Polars expression, computed by
    weighted_rolling_quantile so ties don't depend on Polars' sort."""
    return expr.map_batches(
        lambda s: pl.Series(
            weighted_rolling_quantile(
                s.cast(pl.Float64).to_list(), q, method, window, min_samples,
                center, weights,
            ),
            dtype=pl.Float64,
        ),
        return_dtype=pl.Float64,
    )


# Whether the expression being translated reduces the rows of a rolling
# window: Polars runs those through its rolling kernels.
_ROLLING = [False]


def in_rolling(translate):
    """translate(), its medians and quantiles being a rolling window's."""
    before, _ROLLING[0] = _ROLLING[0], True
    try:
        return translate()
    finally:
        _ROLLING[0] = before


def between_equals(low, high, value):
    """A rolling quantile that is the value itself when the two values it
    falls between are equal. Polars interpolates those too, so a window of
    two equal infinities gives inf - inf, NaN (#1782); its other quantiles,
    and all of ours, give the infinity."""
    return pl.when(low == high).then(low).otherwise(value)


def pl_quantile(a, q, method):
    value = a.quantile(q, method)
    if not _ROLLING[0] or method not in ("linear", "midpoint"):
        return value
    return between_equals(a.quantile(q, "lower"), a.quantile(q, "higher"), value)


def pl_rolling_quantile(quantile, method):
    """quantile(method), a rolling quantile, through between_equals."""
    if method not in ("linear", "midpoint"):
        return quantile(method)
    return between_equals(quantile("lower"), quantile("higher"), quantile(method))


def to_pl_expr(e, types):
    """Translate an expression tree. types maps column names to specs."""
    if isinstance(e, bool):
        return pl.lit(e)
    if isinstance(e, int):
        return pl.lit(e)
    if isinstance(e, float):
        return pl.lit(e)
    if isinstance(e, str):
        return pl.lit(e)
    op = e[0]
    E = lambda k: to_pl_expr(e[k], types)
    if op == "col":
        return pl.col(e[1])
    if op == "lit":
        return pl_lit_typed(e[1], e[2])
    if op == "null":
        return pl.lit(None, dtype=pl_dtype(e[1]))
    if op == "len":
        return pl.len()
    if op == "alias":
        return E(1).alias(e[2])
    if op == "cast":
        return E(1).cast(pl_dtype(e[2]), strict=e[3])
    binops = {
        "add": lambda a, b: a + b,
        "sub": lambda a, b: a - b,
        "mul": lambda a, b: a * b,
        "truediv": lambda a, b: a / b,
        "floordiv": lambda a, b: a // b,
        "mod": lambda a, b: a % b,
        "and": lambda a, b: a & b,
        "or": lambda a, b: a | b,
        "xor": lambda a, b: a ^ b,
        "eq_missing": lambda a, b: a.eq_missing(b),
        "fill_null": lambda a, b: a.fill_null(b),
        "fill_nan": lambda a, b: a.fill_nan(b),
    }
    if op in binops:
        return binops[op](E(1), E(2))
    if op in ("eq", "ne", "lt", "le", "gt", "ge"):
        a, b = E(1), E(2)
        return {
            "eq": a.eq(b),
            "ne": a.ne(b),
            "lt": a < b,
            "le": a <= b,
            "gt": a > b,
            "ge": a >= b,
        }[op]
    if op == "clip":
        return E(1).clip(E(2), E(3))
    if op == "is_between":
        return E(1).is_between(E(2), E(3))
    if op == "when":
        chain = pl.when(E(1)).then(E(2))
        k = 3
        while k + 1 < len(e) - 0 and k + 1 <= len(e) - 2:
            chain = chain.when(E(k)).then(E(k + 1))
            k += 2
        return chain.otherwise(E(len(e) - 1))
    if op == "is_in":
        vals = [v for v in e[2][1:]]
        return E(1).is_in(vals)
    unary = {
        "neg": lambda a: -a,
        "not": lambda a: ~a,
        "abs": lambda a: a.abs(),
        "is_null": lambda a: a.is_null(),
        "is_not_null": lambda a: a.is_not_null(),
        "is_nan": lambda a: a.is_nan(),
        "is_not_nan": lambda a: a.is_not_nan(),
        "sqrt": lambda a: a.sqrt(),
        "floor": lambda a: a.floor(),
        "ceil": lambda a: a.ceil(),
        "sign": lambda a: a.sign(),
        "bitwise_count_ones": lambda a: a.bitwise_count_ones(),
        "bitwise_count_zeros": lambda a: a.bitwise_count_zeros(),
        "bitwise_leading_zeros": lambda a: a.bitwise_leading_zeros(),
        "bitwise_trailing_zeros": lambda a: a.bitwise_trailing_zeros(),
        "bitwise_leading_ones": lambda a: a.bitwise_leading_ones(),
        "bitwise_trailing_ones": lambda a: a.bitwise_trailing_ones(),
        "bitwise_and": lambda a: a.bitwise_and(),
        "bitwise_or": lambda a: a.bitwise_or(),
        "bitwise_xor": lambda a: a.bitwise_xor(),
        "nan_max": lambda a: a.nan_max(),
        "nan_min": lambda a: a.nan_min(),
        "sum": lambda a: a.sum(),
        "mean": lambda a: a.mean(),
        "min": lambda a: a.min(),
        "max": lambda a: a.max(),
        "median": lambda a: pl_quantile(a, 0.5, "linear"),
        "count": lambda a: a.count(),
        "null_count": lambda a: a.null_count(),
        "n_unique": lambda a: a.n_unique(),
        "first": lambda a: a.first(),
        "last": lambda a: a.last(),
        "elen": lambda a: a.len(),
        "any": lambda a: a.any(),
        "all": lambda a: a.all(),
        # The first row holding the extreme. Polars' own arg_min/arg_max
        # may pick any tied row; ours picks the first.
        "arg_min": lambda a: (a == a.min()).arg_true().first(),
        "arg_max": lambda a: (a == a.max()).arg_true().first(),
        "str.len_chars": lambda a: a.str.len_chars(),
        "str.len_bytes": lambda a: a.str.len_bytes(),
        "str.to_uppercase": lambda a: a.str.to_uppercase(),
        "str.to_lowercase": lambda a: a.str.to_lowercase(),
        "str.strip_chars": lambda a: a.str.strip_chars(),
        "str.reverse": lambda a: a.str.reverse(),
        "dt.year": lambda a: a.dt.year(),
        "dt.month": lambda a: a.dt.month(),
        "dt.day": lambda a: a.dt.day(),
        "dt.weekday": lambda a: a.dt.weekday(),
        "dt.hour": lambda a: a.dt.hour(),
        "dt.ordinal_day": lambda a: a.dt.ordinal_day(),
        "dt.date": lambda a: a.dt.date(),
        "list.len": lambda a: a.list.len(),
        "list.sum": lambda a: a.list.sum(),
        "list.min": lambda a: a.list.min(),
        "list.max": lambda a: a.list.max(),
        "list.first": lambda a: a.list.first(),
        "list.n_unique": lambda a: a.list.n_unique(),
        "list.reverse": lambda a: a.list.reverse(),
        "list.drop_nulls": lambda a: a.list.drop_nulls(),
        "arr.len": lambda a: a.arr.len(),
        "arr.sum": lambda a: a.arr.sum(),
        "arr.min": lambda a: a.arr.min(),
        "arr.max": lambda a: a.arr.max(),
        "arr.first": lambda a: a.arr.first(),
        "arr.last": lambda a: a.arr.last(),
        "arr.n_unique": lambda a: a.arr.n_unique(),
        "arr.to_list": lambda a: a.arr.to_list(),
    }
    if op in unary:
        a = E(1)
        if op.startswith("str."):
            # Our string functions read a categorical's labels.
            a = a.cast(pl.String)
        return unary[op](a)
    if op == "approx_quantile_within":
        # Each engine's own sketch, checked against its exact quantiles
        # either side of q (APPROX_SLACK, a rank fraction, covers the
        # sketch's bound); both answers must be true (or null when empty).
        a, q = E(1), e[2]
        approx = a.approx_quantile(q)
        return (approx >= a.quantile(max(q - APPROX_SLACK, 0.0), "lower")) & (
            approx <= a.quantile(min(q + APPROX_SLACK, 1.0), "higher")
        )
    if op == "entropy":
        # Of absolute values in both engines (a negative value is NaN
        # here, while Polars' normalized entropy of all-negative values is
        # finite), computed from its definition: Polars' entropy() gives
        # any one-row input 0.0 and 0 * log(0) NaN, where zeros add nothing
        # here (dropping them leaves the distribution unchanged).
        a = E(1).abs()
        b = a.filter(a != 0)
        p = b / b.sum() if e[3] else b
        return -(p * p.log(e[2])).sum()
    if op == "hash_distinct":
        # Hashes differ between engines; equal values hashing equal (and
        # distinct ones apart) does not.
        return E(1).hash(e[2]).n_unique()
    if op == "is_close":
        return E(1).is_close(
            E(2), abs_tol=e[3], rel_tol=e[4], nans_equal=e[5]
        )
    if op == "rle_id":
        return E(1).rle_id()
    if op in ("peak_max", "peak_min"):
        return getattr(E(1), op)()
    if op == "repeat_by":
        # Counts masked to 0..3 (an AND with 3 is never negative).
        return E(1).repeat_by(E(2) & 3)
    if op == "search_sorted":
        # (search_sorted SOURCE ELEMENT SIDE DESCENDING): the source is
        # sorted first, nulls first, in the searched direction.
        return E(1).sort(descending=e[4]).search_sorted(
            E(2), side=e[3], descending=e[4]
        )
    if op == "shuffle_sorted":
        # Seeded shuffles differ between engines; sorted, they are equal.
        return E(1).shuffle(seed=e[2]).sort()
    if op == "sample_len":
        return E(1).sample(
            fraction=e[2], with_replacement=e[3], seed=e[4]
        ).len()
    if op == "shl":
        # Polars has no shift; the generator shifts values small enough
        # that no bit leaves the type, where a shift is a product.
        return E(1) * (2 ** e[2])
    if op == "shr":
        # An arithmetic right shift is floor division by 2^n.
        return E(1) // (2 ** e[2])
    if op == "round":
        # Our round is half away from zero (documented).
        return E(1).round(e[2], mode="half_away_from_zero")
    if op in ("std", "var"):
        out = getattr(E(1), op)(e[2])
        if e[2] == 0:
            # The spread of no values is undefined, so a group with no
            # non-null value gives null here (and in DuckDB's var_pop and
            # stddev_pop). Polars agrees except where it stores a group as
            # a one-row slice, which it answers 0.0 without reading the
            # row: a null alone in its group when the key column is
            # flagged sorted (as a collected aggregate's keys are) or when
            # the values come from a map_batches call (#1872). The guard
            # changes the expected value only for a group that counts no
            # values, where null is the one right answer; any other group
            # still compares against Polars' own result.
            out = pl.when(E(1).count() > 0).then(out)
        return out
    if op == "quantile":
        return pl_quantile(E(1), e[2], e[3])
    if op in ("cum_sum", "cum_max", "cum_min", "cum_count"):
        return getattr(E(1), op)(reverse=e[2])
    if op == "shift":
        return E(1).shift(e[2])
    if op == "diff":
        return E(1).diff(e[2])
    if op == "rank":
        return E(1).rank(e[2], descending=e[3])
    if op == "over":
        keys = list(e[2][1:])
        order = list(e[3][1:])
        if not order:
            return E(1).over(keys)
        return E(1).over(
            keys or None, order_by=order, descending=e[4], nulls_last=e[5]
        )
    if op == "udf.elem_half":
        return E(1).map_elements(
            lambda v: float(v) * 0.5, return_dtype=pl.Float64
        )
    if op == "udf.elem_bang":
        return E(1).cast(pl.String).map_elements(
            lambda v: v + "!", return_dtype=pl.String
        )
    if op == "udf.batch_half":
        return E(1).map_batches(
            lambda s: s.cast(pl.Float64) * 0.5,
            return_dtype=pl.Float64,
            is_elementwise=bool(e[2]),
        )
    if op == "udf.batch_cum":
        return E(1).map_batches(
            lambda s: s.cast(pl.Float64).cum_sum(), return_dtype=pl.Float64
        )
    if op == "udf.batch_sum":
        # A function is never called on zero rows here; the result is
        # then null (docs/dev/expressions.md).
        return E(1).map_batches(
            lambda s: s.cast(pl.Float64).sum() if len(s) else None,
            return_dtype=pl.Float64,
            returns_scalar=True,
        )
    if op == "bin.size":
        return E(1).bin.size()
    if op in ("bin.contains", "bin.starts_with", "bin.ends_with"):
        return getattr(E(1).bin, op[4:])(e[2].encode("utf-8"))
    if op == "bin.slice":
        return E(1).bin.slice(e[2], None if e[3] < 0 else e[3])
    if op == "bin.encode":
        return E(1).bin.encode(e[2])
    if op == "cast_enum":
        # An enum of the generator's category labels; others become null.
        return E(1).cast(pl.String).cast(pl.Enum(CATS), strict=False)
    if op == "cat.physical":
        return E(1).cat.physical()
    if op in ("cat.len_bytes", "cat.len_chars"):
        return getattr(E(1).cat, op[4:])()
    if op in ("cat.starts_with", "cat.ends_with"):
        return getattr(E(1).cat, op[4:])(e[2])
    if op == "str.starts_with":
        return E(1).cast(pl.String).str.starts_with(e[2])
    if op == "str.ends_with":
        return E(1).cast(pl.String).str.ends_with(e[2])
    if op == "str.contains":
        return E(1).cast(pl.String).str.contains(e[2], literal=True)
    if op == "str.slice":
        return E(1).cast(pl.String).str.slice(e[2], None if e[3] < 0 else e[3])
    if op == "str.replace_all":
        return E(1).cast(pl.String).str.replace_all(e[2], e[3], literal=True)
    if op == "str.pad_start":
        return E(1).cast(pl.String).str.pad_start(e[2], e[3])
    if op == "interpolate":
        return E(1).interpolate(e[2])
    if op == "interpolate_by":
        return E(1).interpolate_by(E(2))
    if op == "rolling_agg":
        # (rolling_agg EXPR FN WINDOW MIN_SAMPLES CENTER (list WEIGHTS)),
        # -1 for the default minimum.
        ms = None if e[4] < 0 else e[4]
        ws = list(e[6][1:]) or None
        if ws and e[2] in ("var", "std"):
            return pl_weighted_rolling_var(
                E(1), e[3], ms, e[5], ws, e[2] == "std"
            )
        return getattr(E(1), "rolling_" + e[2])(
            e[3], ws, min_samples=ms, center=e[5]
        )
    if op == "rolling_moment":
        # (rolling_moment EXPR FN WINDOW MIN_SAMPLES CENTER BIAS FISHER)
        ms = None if e[4] < 0 else e[4]
        if e[2] == "skew":
            return E(1).rolling_skew(e[3], bias=e[6], min_samples=ms,
                                     center=e[5])
        return E(1).rolling_kurtosis(e[3], fisher=e[7], bias=e[6],
                                     min_samples=ms, center=e[5])
    if op == "rolling_quantile":
        # (rolling_quantile EXPR Q METHOD WINDOW MIN_SAMPLES CENTER (list W))
        ms = None if e[5] < 0 else e[5]
        ws = list(e[7][1:]) or None
        if ws:
            return pl_weighted_rolling_quantile(
                E(1), e[2], e[3], e[4], ms, e[6], ws
            )
        return pl_rolling_quantile(
            lambda m: E(1).rolling_quantile(
                e[2], m, e[4], min_samples=ms, center=e[6]
            ),
            e[3],
        )
    if op == "rolling_median":
        ms = None if e[3] < 0 else e[3]
        ws = list(e[5][1:]) or None
        if ws:
            return pl_weighted_rolling_quantile(
                E(1), 0.5, "linear", e[2], ms, e[4], ws
            )
        return pl_rolling_quantile(
            lambda m: E(1).rolling_quantile(
                0.5, m, e[2], min_samples=ms, center=e[4]
            ),
            "linear",
        )
    if op == "ewm":
        # (ewm EXPR FN ALPHA ADJUST BIAS MIN_SAMPLES IGNORE_NULLS)
        kw = dict(alpha=e[3], min_samples=e[6], ignore_nulls=e[7])
        if e[2] != "sum":
            kw["adjust"] = e[4]
        if e[2] in ("var", "std"):
            kw["bias"] = e[5]
            return pl_ewm_var(E(1), std=e[2] == "std", **kw)
        return getattr(E(1), "ewm_" + e[2])(**kw)
    if op == "ewm_by":
        # (ewm_by EXPR BY FN HALF_LIFE)
        return getattr(E(1), "ewm_" + e[3] + "_by")(E(2), half_life=e[4])
    if op == "rolling_window":
        # (rolling_window AGG INDEX PERIOD OFFSET CLOSED)
        return in_rolling(lambda: E(1)).rolling(E(2), period=e[3], offset=e[4], closed=e[5])
    if op == "rolling_agg_by":
        # (rolling_agg_by EXPR BY FN PERIOD CLOSED MIN_SAMPLES)
        return getattr(E(1), "rolling_" + e[3] + "_by")(
            E(2), e[4], closed=e[5], min_samples=e[6]
        )
    if op == "rolling_pair":
        # (rolling_pair FN A B WINDOW MIN_SAMPLES DDOF)
        ms = None if e[5] < 0 else e[5]
        if e[1] == "corr":
            # A window where one input is constant has no correlation: NaN.
            # Polars' running sums can leave a rounding error over a zero
            # deviation there, which is infinite (#1792).
            r = pl.rolling_corr(E(2), E(3), window_size=e[4], min_samples=ms)
            return pl.when(r.is_infinite()).then(r - r).otherwise(r)
        return pl.rolling_cov(E(2), E(3), window_size=e[4], min_samples=ms,
                              ddof=e[6])
    if op == "rolling_map":
        # (rolling_map EXPR WINDOW MIN_SAMPLES CENTER (list W)): the
        # function is each window's largest value, which both engines
        # compute exactly.
        ms = None if e[3] < 0 else e[3]
        ws = list(e[5][1:]) or None
        return E(1).rolling_map(
            lambda s: s.max(), e[2], ws, min_samples=ms, center=e[4]
        )
    if op == "hist":
        # (hist EXPR (list EDGES) BIN_COUNT BREAKPOINT): edges when given,
        # else bin_count equal-width bins.
        edges = list(e[2][1:])
        if edges:
            return E(1).hist(edges, include_breakpoint=e[4])
        # Equal-width bins span the finite values, and the others are not
        # counted; Polars has no edges for them (#1791).
        x = E(1)
        return x.filter(x.is_finite()).hist(
            bin_count=e[3], include_breakpoint=e[4])
    if op == "rolling_rank":
        # (rolling_rank EXPR WINDOW METHOD MIN_SAMPLES CENTER)
        ms = None if e[4] < 0 else e[4]
        return E(1).rolling_rank(e[2], e[3], min_samples=ms, center=e[5])
    if op == "rolling_rank_by":
        # (rolling_rank_by EXPR BY PERIOD METHOD CLOSED MIN_SAMPLES)
        return E(1).rolling_rank_by(E(2), e[3], e[4], closed=e[5],
                                    min_samples=e[6])
    if op == "rolling_quantile_by":
        # (rolling_quantile_by EXPR BY PERIOD Q METHOD CLOSED MIN_SAMPLES)
        return pl_rolling_quantile(
            lambda m: E(1).rolling_quantile_by(
                E(2), e[3], quantile=e[4], interpolation=m, closed=e[6],
                min_samples=e[7],
            ),
            e[5],
        )
    if op == "list.get":
        return E(1).list.get(e[2], null_on_oob=True)
    if op == "arr.get":
        return E(1).arr.get(e[2], null_on_oob=True)
    if op == "arr.contains":
        return E(1).arr.contains(e[2])
    if op in ("list.median", "list.arg_min", "list.arg_max"):
        return getattr(E(1).list, op[5:])()
    if op in ("list.std", "list.var"):
        return getattr(E(1).list, op[5:])(ddof=e[2])
    if op == "list.count_matches":
        return E(1).list.count_matches(e[2])
    if op == "list.contains":
        return E(1).list.contains(e[2])
    if op == "list.explode":
        return E(1).list.explode(empty_as_null=e[2], keep_nulls=e[3])
    if op == "list.to_struct":
        return E(1).list.to_struct(fields=[f"f{i}" for i in range(e[2])])
    if op == "list.eval":
        el = pl.element()
        body = {
            "mul2": el * 2,
            "cum_sum": el.cum_sum(),
            "rank": el.rank("dense"),
            "centered": el - el.min(),
        }
        if e[2] == "gt":
            return E(1).list.filter(el > 0)
        return E(1).list.eval(body[e[2]])
    if op == "list.agg":
        return E(1).list.agg(getattr(pl.element(), e[2])())
    if op.startswith("list.set_"):
        return getattr(E(1).list, op[5:])(E(2))
    if op == "list.unique":
        return E(1).list.unique(maintain_order=e[2])
    if op == "list.sort":
        return E(1).list.sort(descending=e[2], nulls_last=e[3])
    if op == "list.slice":
        return E(1).list.slice(e[2], None if e[3] < 0 else e[3])
    if op == "list.head":
        return E(1).list.head(e[2])
    if op == "list.tail":
        return E(1).list.tail(e[2])
    if op == "list.gather":
        return E(1).list.gather([e[2], e[3]], null_on_oob=True)
    if op == "list.gather_every":
        return E(1).list.gather_every(e[2], e[3])
    if op == "list.shift":
        return E(1).list.shift(e[2])
    if op == "list.diff":
        return E(1).list.diff(e[2])
    if op == "list.concat":
        return E(1).list.concat(E(2))
    if op == "concat_list":
        return pl.concat_list([E(1), E(2)])
    if op == "field":
        return E(1).struct.field(e[2])
    if op == "struct.fields":
        return E(1).struct.field(list(e[2][1:]))
    if op == "struct.unnest":
        return E(1).struct.unnest()
    if op == "struct.rename_fields":
        return E(1).struct.rename_fields(list(e[2][1:]))
    if op == "struct.with_fields":
        # (struct.with_fields EXPR): double x in place, copy y to a new z.
        return E(1).struct.with_fields(
            (pl.field("x") * 2).alias("x"), pl.field("y").alias("z")
        )
    if op == "struct.json_encode":
        return E(1).struct.json_encode()
    if op == "str.to_decimal":
        return E(1).str.to_decimal(scale=e[2])
    if op == "list.item1":
        # The one element of each list's head(1): null for an empty list.
        return E(1).list.head(1).list.item(allow_empty=True)
    if op == "list.sample_all":
        # A full sample, sorted, is the sorted list whatever was drawn.
        return E(1).list.sample(fraction=1.0, shuffle=e[2], seed=0).list.sort()
    if op == "list.sample_len":
        return E(1).list.sample(fraction=e[2], seed=3).list.len()
    raise ValueError("unknown expression " + op)


def expr_type(e, types):
    """The spec of an expression's result, as far as the generator tracks
    it (None when unknown)."""
    if isinstance(e, bool):
        return "bool"
    if isinstance(e, int):
        return "int_lit"
    if isinstance(e, float):
        return "float_lit"
    if isinstance(e, str):
        return "string"
    op = e[0]
    if op == "col":
        return types.get(e[1])
    if op in ("lit", "null"):
        return e[1]
    if op == "cast":
        return e[2]
    if op in ("alias", "fill_null", "fill_nan", "clip", "abs", "neg", "floor",
              "ceil", "round", "sign", "min", "max", "first", "last",
              "shift", "cum_max", "cum_min", "over",
              "rolling_window"):
        t = expr_type(e[1], types)
        if t in ("int_lit", "float_lit") and op == "fill_null":
            return t
        return t
    if op in ("add", "sub", "mul", "floordiv", "mod"):
        a = expr_type(e[1], types)
        b = expr_type(e[2], types)
        if a in ("int_lit", "float_lit"):
            return b if b not in ("int_lit", "float_lit") else a
        return a
    if op in ("rolling_quantile", "rolling_median", "rolling_quantile_by",
              "ewm", "ewm_by", "rolling_moment"):
        a = expr_type(e[1], types)
        return "float32" if a == "float32" else "float64"
    if op in ("truediv", "sqrt", "mean", "median", "std", "var", "quantile"):
        a = expr_type(e[1], types)
        return "float32" if a == "float32" else "float64"
    if op == "when":
        return expr_type(e[2], types)
    if op in ("udf.elem_half", "udf.batch_half", "udf.batch_cum",
              "udf.batch_sum"):
        return "float64"
    if op == "udf.elem_bang":
        return "string"
    if op == "rolling_pair":
        return "float64"
    if op == "rolling_map":
        # Weighted values are Float64; otherwise the input's type.
        return "float64" if len(e[5]) > 1 else expr_type(e[1], types)
    if op == "hist":
        return "uint32"
    if op in ("rolling_rank", "rolling_rank_by"):
        method = e[3] if op == "rolling_rank" else e[4]
        return "float64" if method == "average" else "uint32"
    if op == "bin.size":
        return "uint32"
    if op == "cat.physical":
        # Codes of an enum of CATS: under 256 categories, so UInt8.
        return "uint8"
    if op in ("cat.len_bytes", "cat.len_chars"):
        return "int64"
    if op in BIT_COUNTS:
        return "uint32"
    if op in ("nan_max", "nan_min"):
        return expr_type(e[1], types)
    if op == "entropy":
        return "float32" if expr_type(e[1], types) == "float32" else "float64"
    if op == "hash_distinct":
        return "int64"
    if op == "approx_quantile_within":
        return "bool"
    if op in ("shl", "shr", "bitwise_and", "bitwise_or", "bitwise_xor"):
        return expr_type(e[1], types)
    return None


# Expression families FUZZ_FOCUS can name besides plan steps: "bits" makes
# integer bit operations and reductions much more likely, "values" the
# nan_max/nan_min, entropy, hash and is_close expressions.
FOCUS = os.environ.get("FUZZ_FOCUS", "").split(",")

# Reductions a time window computes by gathering each window's rows.
GATHERED_WINDOW_AGGS = ("entropy", "approx_quantile_within")

# How far, as a rank fraction, approx_quantile may land from q: its
# documented bound is pi * sqrt(q(1 - q)) / 100, at most 0.016.
APPROX_SLACK = 0.05

# Reductions the "values" focus picks.
VALUE_REDUCTIONS = ("nan_max", "nan_min", "entropy", "hash_distinct",
                    "approx_quantile_within")

# Integer bit counts (UInt32 results).
BIT_COUNTS = (
    "bitwise_count_ones", "bitwise_count_zeros", "bitwise_leading_zeros",
    "bitwise_trailing_zeros", "bitwise_leading_ones", "bitwise_trailing_ones",
)


def pl_pivot(df, p):
    """(pivot P ON (list INDEX) (list VALUES) AGG SORT_COLUMNS) in Polars.
    A missing cell is null here for every aggregate (docs/dev/semantics.md);
    Polars fills len and sum with 0, so cells no row has are nulled from
    a count of each cell's rows. Polars has no "count" aggregate name."""
    on, index, values, agg, sort = p[2], list(p[3][1:]), list(p[4][1:]), p[5], p[6]
    fn = pl.element().count() if agg == "count" else agg
    wide = df.pivot(on, index=index, values=values, aggregate_function=fn,
                    sort_columns=sort, maintain_order=True)
    rows = df.pivot(on, index=index, values=values[0], aggregate_function="len",
                    sort_columns=sort, maintain_order=True)
    labels = [c for c in rows.columns if c not in index]
    rows = rows.select([pl.col(c).alias("__rows_" + c) for c in labels])
    wide = pl.concat([wide, rows], how="horizontal")
    fixed = []
    for v in values:
        for label in labels:
            name = label if len(values) == 1 else v + "_" + label
            fixed.append(pl.when(pl.col("__rows_" + label) > 0)
                         .then(pl.col(name)).otherwise(None).alias(name))
    wide = wide.with_columns(fixed).drop(["__rows_" + c for c in labels])
    if agg in ("len", "count"):
        # Counts are Int64 here (see the README).
        wide = wide.with_columns(pl.exclude(index).cast(pl.Int64))
    return wide


def pd_crosstab(df, p):
    """(crosstab P INDEX COLUMNS VALUES AGGFUNC MARGINS DROPNA NORMALIZE)
    by pandas.crosstab. Each key goes to pandas as the rank of its value
    (nulls last), so pandas sorts as we do whatever the type, and comes
    back as the value (the index) or its text (the new column names)."""
    import pandas as pd
    index, columns, values, aggfunc, margins, dropna, normalize = p[2:9]
    codes = {}
    for k in (index, columns):
        u = df.select(pl.col(k).unique().sort(nulls_last=True))[k]
        codes[k] = u
    def coded(k):
        u = codes[k]
        m = {v: i for i, v in enumerate(u.to_list()) if v is not None}
        return pd.array([m.get(v) if v is not None else None for v in df[k].to_list()],
                        dtype="Int64")
    kept = df.drop_nulls([index, columns]) if dropna else df
    if margins and kept.height == 0:
        # pandas leaves out the totals of nothing; not compared.
        raise ValueError("crosstab margins of no rows")
    if margins and "All" in kept[columns].cast(pl.String).to_list():
        # A column of that name collides with the total column: an error
        # here and in pandas, which the ranks passed to it below would
        # hide; not compared.
        raise ValueError("crosstab label is the margins name")
    kw = dict(margins=margins, margins_name="All", dropna=dropna,
              normalize=normalize or False)
    whole = False
    if values:
        v = df[values]
        whole = v.dtype.is_integer() and aggfunc in ("sum", "min", "max")
        if v.dtype.is_integer() and (
                v.drop_nulls().cast(pl.Float64).abs() > 2.0**53).any():
            # pandas reduces them as floats; not compared.
            raise ValueError("crosstab values beyond Float64 precision")
        if v.dtype.is_float() and v.is_nan().any():
            # NaN is a value here and missing in pandas; not compared.
            raise ValueError("crosstab values hold NaN")
        kw["values"] = pd.Series(v.cast(pl.Float64).to_list(), dtype="float64")
        kw["aggfunc"] = "size" if aggfunc == "len" else aggfunc
    t = pd.crosstab(pd.Series(coded(index)), pd.Series(coded(columns)), **kw)
    def missing(x):
        return x is None or x is pd.NA or (isinstance(x, float) and x != x)

    # Every label's text from one cast: a result can be thousands of columns
    # wide, and a cast per label was most of the time spent on such a case.
    texts = codes[columns].cast(pl.String).to_list()

    def name(c):
        if missing(c):
            return "null"
        if c == "All":
            return "All"
        v = texts[int(c)]
        return "null" if v is None else v
    out = {}
    keys = []
    for r in t.index:
        if missing(r):
            keys.append(None)
        elif r == "All":
            keys.append("All")
        else:
            keys.append(codes[index][int(r)])
    if margins:
        keys = [k if k == "All" or k is None
                else str(pl.Series([k]).cast(pl.String)[0]) for k in keys]
        out[index] = pl.Series(index, keys, dtype=pl.String)
    else:
        out[index] = pl.Series(index, keys, dtype=df.schema[index])
    # Counts are Int64 here, and a sum, min or max of integers stays an
    # integer (pandas makes it float to hold NaN).
    whole_cells = not normalize and (
        not values or whole or aggfunc in ("count", "len"))
    # The table goes to Polars as one float matrix and is converted in one
    # step: a result can be thousands of columns wide, and building each
    # column on its own was most of the time spent on such a case.
    # Column-major, so that each column is one contiguous run of memory.
    matrix = np.asfortranarray(t.astype("float64").to_numpy())
    if matrix.size:
        cells = pl.from_numpy(matrix, orient="row").select(
            pl.all().fill_nan(None))
        if whole_cells:
            cells = cells.cast(pl.Int64)
        columns_out = cells.get_columns()
    else:
        dtype = pl.Int64 if whole_cells else pl.Float64
        columns_out = [pl.Series("", [], dtype=dtype)] * len(t.columns)
    for c, cells in zip(t.columns, columns_out):
        label = name(c)
        out[label] = cells.alias(label)
    return pl.DataFrame(out)


def pandas_corr(df, method):
    """The correlation matrix from pandas, pair by pair over the rows where
    neither column is null. pandas also drops NaN; here a NaN in those rows
    gives NaN (as Polars' `corr` expression does), so such pairs are NaN."""
    names = df.columns
    out = {n: [] for n in names}
    for a in names:
        for b in names:
            pair = df.select(pl.col(a).cast(pl.Float64).alias("a"),
                             pl.col(b).cast(pl.Float64).alias("b")).drop_nulls()
            if pair.select(pl.col("a").is_nan().any() | pl.col("b").is_nan().any()).item():
                value = float("nan")
            elif pair.height < 2:
                value = float("nan")
            else:
                value = float(pair.to_pandas().corr(method=method).iloc[0, 1])
            out[b].append(value)
    return pl.DataFrame(out, schema={n: pl.Float64 for n in names})


def settled(windows, index):
    """A time window's result, computed before the steps after it are planned.
    Polars' in-memory engine plans them as if the time column were sorted over
    the whole result, where with group keys it is sorted only within each key,
    and a later filter or window on it reads the wrong rows (#1796). The
    collected result of a group_by_dynamic with keys still carries that
    claim as the sorted flag of its label column `index`, and a later
    group_by on the column then splits a label that appears under two keys
    into two groups (#1931). The column is rebuilt from its Arrow array,
    which keeps its values and type and drops the flag."""
    result = windows.collect(engine=ORACLE_ENGINE)
    labels = result[index]
    unflagged = pl.Series(index, labels.to_arrow())
    assert unflagged.dtype == labels.dtype, (unflagged.dtype, labels.dtype)
    return result.with_columns(unflagged).lazy()


def to_pl_plan(p, srcs):
    """Translate a plan tree into a Polars LazyFrame. srcs are the input
    frames as Polars read them."""
    op = p[0]
    if op == "src":
        return srcs[p[1]].lazy()
    if op == "concat":
        return pl.concat([to_pl_plan(k, srcs) for k in p[2:]], how=p[1])
    lf = to_pl_plan(p[1], srcs)
    schema = lf.collect_schema()
    types = {k: spec_of(v) for k, v in schema.items()}
    X = lambda e: to_pl_expr(e, types)
    if op == "filter":
        return lf.filter(X(p[2]))
    if op == "select":
        return lf.select([X(e) for e in p[2][1:]])
    if op == "with_columns":
        return lf.with_columns([X(e) for e in p[2][1:]])
    if op == "group_by":
        return lf.group_by(list(p[2][1:]), maintain_order=p[3]).agg(
            [X(e) for e in p[4][1:]]
        )
    if op == "join":
        right = to_pl_plan(p[2], srcs)
        how = p[5]
        kw = {}
        if how not in ("semi", "anti"):
            kw["coalesce"] = p[6]
        if len(p) > 7 and p[7] != "m:m":
            kw["validate"] = p[7]
        rtypes = {k: spec_of(v) for k, v in right.collect_schema().items()}
        return lf.join(
            right,
            left_on=[join_key(k, types) for k in p[3][1:]],
            right_on=[join_key(k, rtypes) for k in p[4][1:]],
            how=how,
            **kw,
        )
    if op == "cross":
        return lf.join(to_pl_plan(p[2], srcs), how="cross")
    if op == "merge_sorted":
        # (merge_sorted P Q (list KEYS)): ties keep P's rows first here,
        # null keys included. Polars' merge_sorted mixes the two inputs'
        # rows among null keys even with maintain_order=True, so the
        # expected rows are the stable sort of P then Q.
        keys = list(p[3][1:])
        return pl.concat([lf, to_pl_plan(p[2], srcs)]).sort(
            keys, nulls_last=False, maintain_order=True
        )
    if op == "update":
        # (update P Q (list ON) HOW INCLUDE_NULLS); no keys: by position.
        # The default "left" here also keeps Q's order among a left row's
        # matches, which Polars' "left" leaves unspecified.
        return lf.update(
            to_pl_plan(p[2], srcs),
            on=list(p[3][1:]) or None,
            how=p[4],
            include_nulls=p[5],
            maintain_order="left_right",
        )
    if op == "extend":
        # (extend P Q): DataFrame.extend here, a vertical concat there.
        return pl.concat([lf, to_pl_plan(p[2], srcs)])
    if op == "hash_rows":
        # (hash_rows P (list COLUMNS) SEED): as many distinct hashes as there
        # are distinct rows, counted as rows and not by Polars' hashes.
        rows = lf.select(list(p[2][1:])).collect()
        return pl.DataFrame({"n": [rows.n_unique()]}).lazy()
    if op == "corr":
        # (corr P (list COLUMNS) METHOD) against pandas.
        return pandas_corr(lf.select(list(p[2][1:])).collect(), p[3]).lazy()
    if op == "join_where":
        # (join_where P Q (list PREDICATES)); right names that collide
        # carry "_right", as the joined columns are named.
        right = to_pl_plan(p[2], srcs)
        merged = dict(types)
        for k, v in right.collect_schema().items():
            merged[k + "_right" if k in types else k] = spec_of(v)
        return lf.join_where(right, *[to_pl_expr(e, merged) for e in p[3][1:]])
    if op == "sort":
        return lf.sort(
            list(p[2][1:]),
            descending=list(p[3][1:]),
            nulls_last=list(p[4][1:]),
            maintain_order=p[5],
        )
    if op == "unique":
        subset = list(p[2][1:]) or None
        return lf.unique(subset, keep=p[3], maintain_order=p[4])
    if op == "head":
        return lf.head(p[2])
    if op == "tail":
        return lf.tail(p[2])
    if op == "slice":
        return lf.slice(p[2], None if p[3] < 0 else p[3])
    if op == "explode":
        # An empty list explodes to one null row here (documented).
        return lf.explode(p[2], empty_as_null=True)
    if op == "drop_nulls":
        return lf.drop_nulls(list(p[2][1:]) or None)
    if op == "drop":
        return lf.drop(list(p[2][1:]))
    if op == "reverse":
        return lf.reverse()
    if op == "map_frame":
        # Keeps a frame of at least 3 rows, else none of it.
        return lf.map_batches(lambda df: df if df.height >= 3 else df.head(0))
    if op == "map_groups":
        keys = list(p[2][1:])
        return lf.group_by(keys).map_groups(
            lambda df: df if df.height >= 2 else df.head(0), schema=None
        )
    if op == "with_row_index":
        return lf.with_row_index(p[2])
    if op == "unnest":
        return lf.unnest(p[2])
    if op == "to_dummies":
        # DataFrame-only in Polars (its output schema depends on values).
        return lf.collect().to_dummies(
            list(p[2][1:]), separator=p[3], drop_first=p[4], drop_nulls=p[5]
        ).lazy()
    if op == "transpose":
        return lf.collect().transpose(include_header=p[2]).lazy()
    if op == "pivot":
        return pl_pivot(lf.collect(), p).lazy()
    if op == "unstack":
        # (unstack P STEP HOW (list COLUMNS) FILL); FILL "none" or an int.
        df = lf.collect()
        if df.height == 0:
            # Polars fails on no rows; no columns here.
            return pl.DataFrame().lazy()
        fill = None if p[5] == "none" else p[5]
        return df.unstack(step=p[2], how=p[3], columns=list(p[4][1:]) or None,
                          fill_values=fill).lazy()
    if op == "crosstab":
        return pd_crosstab(lf.collect(), p).lazy()
    if op == "upsample":
        return lf.collect().upsample(
            p[2], every=p[3], group_by=list(p[4][1:]) or None,
            maintain_order=p[5],
        ).lazy()
    if op == "rolling":
        # (rolling P INDEX PERIOD OFFSET CLOSED (list KEYS) (list AGGS))
        return settled(lf.rolling(
            p[2],
            period=p[3],
            offset=p[4] or None,
            closed=p[5],
            group_by=list(p[6][1:]) or None,
        ).agg(in_rolling(lambda: [X(e) for e in p[7][1:]])), p[2])
    if op == "dynamic":
        # (dynamic P INDEX EVERY PERIOD OFFSET CLOSED LABEL (list KEYS)
        #  (list AGGS))
        return settled(lf.group_by_dynamic(
            p[2],
            every=p[3],
            period=p[4] or None,
            offset=p[5] or None,
            closed=p[6],
            label=p[7],
            group_by=list(p[8][1:]) or None,
        ).agg([X(e) for e in p[9][1:]]), p[2])
    raise ValueError("unknown plan op " + op)


# ---------------------------------------------------------------------------
# Random expressions and plans. The generator mixes integer widths, which
# promote (docs/dev/expressions.md), keeps other operand types equal, and only
# uses order-dependent operations where the input order is defined.


class Gen:
    def __init__(self, rng, schema, ordered, noisy=frozenset()):
        self.rng = rng
        self.schema = schema  # name -> spec
        self.ordered = ordered
        self.noisy = noisy  # float columns not to group by (noisy_floats)
        self.counter = 0

    def cols(self, pred):
        return [k for k, v in self.schema.items() if v is not None and pred(v)]

    def keys(self):
        """Columns to group or partition by."""
        return [k for k in self.cols(is_key) if k not in self.noisy]

    def name(self, base="e"):
        self.counter += 1
        return f"{base}{self.counter}_{self.rng.randint(0, 999)}"

    def small_int(self, spec):
        if spec.startswith("u"):
            return self.rng.randint(0, 5)
        return self.rng.randint(-5, 5)

    def literal_for(self, spec):
        """A literal comparable with a column of spec."""
        r = self.rng
        if is_int(spec):
            return self.small_int(spec) * r.choice([1, 1, 2, 10])
        if is_float(spec) or spec == "float16":
            return r.choice([0.0, 0.5, -1.5, 2.0, 10.0])
        if spec in ("string", "categorical"):
            return r.choice(WORDS + CATS)
        if spec == "bool":
            return r.random() < 0.5
        if spec == "date":
            return ("lit", "date", r.randint(10000, 12000))
        if spec == "datetime":
            return ("lit", "datetime", 1577836800000000 + r.randint(-10**11, 10**11))
        return None

    def numeric(self, depth=0):
        """(expr, spec) of a row-valued numeric expression."""
        r = self.rng
        strings = self.cols(lambda s: s == "string")
        if strings and r.random() < 0.05:
            # Bytes of the text, read through bin().
            raw = ("cast", ("col", r.choice(strings)), "binary", True)
            if r.random() < 0.5:
                raw = ("bin.slice", raw, r.randint(-2, 2), r.choice([-1, 1, 3]))
            return ("bin.size", raw), "uint32"
        texts = self.cols(lambda s: s in ("string", "categorical"))
        if texts and r.random() < 0.05:
            # Labels cast to an enum (values outside its categories are
            # null), then read by code or by label.
            labels = ("cast_enum", ("col", r.choice(texts)))
            f = r.choice(["cat.physical", "cat.len_bytes", "cat.len_chars"])
            return (f, labels), "uint8" if f == "cat.physical" else "int64"
        cs = self.cols(is_numeric)
        if not cs:
            return None
        c = r.choice(cs)
        t = self.schema[c]
        e = ("col", c)
        if r.random() < UDF_RATE and t != "decimal[10,2]":
            # A user function, per value or over the whole column.
            f = r.choice(["udf.elem_half", "udf.batch_half"])
            if f == "udf.batch_half":
                return (f, e, r.choice([0, 1])), "float64"
            return (f, e), "float64"
        bits = "bits" in FOCUS and t in INTS and r.random() < 0.6
        if not bits and (depth > 1 or r.random() < 0.35):
            return e, t
        choice = r.randint(0, 12)
        if bits:
            choice = 12
        if choice == 0:
            return ("add", e, self.small_int(t)), t
        if choice == 1:
            # Integers of different widths promote (docs/dev/expressions.md).
            k, p = r.choice(promotable_with(self.schema, t, True))
            return (r.choice(["add", "sub", "mul"]), e, ("col", k)), p
        if choice == 2 and is_int(t):
            return (r.choice(["floordiv", "mod"]), e, r.choice([2, 3, 0, 7])), t
        if choice == 3:
            return ("truediv", e, ("col", r.choice([k for k in cs if self.schema[k] == t]))), (
                "float32" if t == "float32" else "float64"
            )
        if choice == 4 and is_signed(t) or is_float(t) and choice == 4:
            return ("abs", e), t
        if choice == 5:
            v = self.literal_for(t)
            return ("fill_null", e, v), t
        if choice == 6 and is_float(t):
            return (r.choice(["floor", "ceil", "sqrt"]), e), t
        if choice == 7 and is_float(t):
            return ("round", e, r.randint(0, 2)), t
        if choice == 8:
            p = self.predicate(depth + 1)
            if p is not None:
                other = self.numeric(depth + 1)
                if other is not None and other[1] == t:
                    return ("when", p, e, other[0]), t
                if other is not None and is_int(t) and is_int(other[1]):
                    common = int_promotion(t, other[1], False)
                    if common is not None:
                        return ("when", p, e, other[0]), common
                if is_int(t) and r.random() < 0.5:
                    # A typed null of another integer width.
                    n = r.choice([s for s in INTS if int_promotion(t, s, False)])
                    return ("when", p, e, ("null", n)), int_promotion(t, n, False)
                return ("when", p, e, ("null", t)), t
        if choice == 9:
            target = r.choice(["int64", "float64", "int32"])
            if is_float(t) and target.startswith("int"):
                return e, t
            return ("cast", e, target, False), target
        if choice == 10 and is_float(t):
            return ("fill_nan", e, 0.0), t
        if choice == 11:
            return ("mul", e, self.small_int(t) if is_int(t) else 1.5), t
        if choice == 12 and t in INTS:
            # Integer bit operations.
            k = r.randint(0, 4)
            if k == 0:
                same = [c for c in cs if self.schema[c] == t]
                other = ("col", r.choice(same)) if r.random() < 0.5 else (
                    r.randint(0, 5) * r.choice([1, 3, 17])
                )
                return (r.choice(["and", "or", "xor"]), e, other), t
            if k == 1:
                return ("not", e), t
            if k == 2:
                return ("shr", e, r.randint(0, 6)), t
            if k == 3:
                # Masked to 4 bits first, so no bit leaves even an Int8.
                return ("shl", ("and", e, 15), r.randint(0, 3)), t
            return (r.choice(BIT_COUNTS), e), "uint32"
        return e, t

    def string(self, depth=0):
        r = self.rng
        cs = self.cols(lambda s: s in ("string", "categorical"))
        if not cs:
            return None
        c = r.choice(cs)
        e = ("col", c)
        if r.random() < 0.5:
            return e, self.schema[c]
        choice = r.randint(0, 6)
        if choice == 0:
            return ("str.to_uppercase", e), "string"
        if choice == 1:
            return ("str.slice", e, r.randint(0, 2), r.choice([-1, 1, 2])), "string"
        if choice == 2:
            return ("str.replace_all", e, r.choice(["a", "é", "b"]), r.choice(["", "Z"])), "string"
        if choice == 3:
            return ("fill_null", e, "N"), "string"
        if choice == 4:
            ints = self.cols(lambda s: s in ("int32", "int64"))
            if ints:
                return ("cast", ("col", r.choice(ints)), "string", True), "string"
        if choice == 5:
            return ("str.pad_start", e, r.randint(0, 4), "*"), "string"
        if choice == 6 and r.random() < UDF_RATE * 6:
            return ("udf.elem_bang", e), "string"
        if choice == 6 and self.schema[c] == "string" and r.random() < 0.3:
            raw = ("cast", e, "binary", True)
            return ("bin.encode", raw, r.choice(["hex", "base64"])), "string"
        return ("str.to_lowercase", e), "string"

    def predicate(self, depth=0):
        r = self.rng
        choice = r.randint(0, 10)
        if depth > 2:
            choice = r.choice([0, 1, 2])
        if choice in (0, 1):
            cs = self.cols(lambda s: is_orderable(s) and s != "decimal[10,2]")
            if not cs:
                return None
            c = r.choice(cs)
            t = self.schema[c]
            lit = self.literal_for(t)
            if lit is None:
                return None
            ops = ["eq", "ne"] if t in ("bool",) else ["eq", "ne", "lt", "le", "gt", "ge"]
            if t == "categorical":
                ops = ["eq", "ne"]
            return (r.choice(ops), ("col", c), lit)
        if choice == 2:
            cs = self.cols(lambda s: True)
            if not cs:
                return None
            return (r.choice(["is_null", "is_not_null"]), ("col", r.choice(cs)))
        if choice == 3:
            n = self.numeric(depth + 1)
            if n is None:
                return None
            e, t = n
            same = [k for k, _ in promotable_with(self.schema, t, False)]
            close = 0.9 if "values" in FOCUS else 0.3
            if same and is_float(t) and r.random() < close:
                return ("is_close", e, ("col", r.choice(same)),
                        r.choice([0.0, 0.5, 2.0]), r.choice([0.0, 1e-9, 0.1]),
                        r.random() < 0.5)
            if same:
                return (r.choice(["lt", "gt", "eq", "le"]), e, ("col", r.choice(same)))
            return ("gt", e, 0 if is_int(t) else 0.0)
        if choice == 4:
            a = self.predicate(depth + 1)
            b = self.predicate(depth + 1)
            if a is None or b is None:
                return a or b
            return (r.choice(["and", "or", "xor"]), a, b)
        if choice == 5:
            a = self.predicate(depth + 1)
            return ("not", a) if a is not None else None
        if choice == 6:
            cs = self.cols(lambda s: s in ("string", "categorical") or s in ("int32", "int64"))
            if not cs:
                return None
            c = r.choice(cs)
            t = self.schema[c]
            vals = [self.literal_for(t) for _ in range(r.randint(1, 3))]
            return ("is_in", ("col", c), ("list",) + tuple(vals))
        if choice == 7:
            cs = self.cols(lambda s: s == "string")
            if not cs:
                return None
            f = r.choice(["str.starts_with", "str.ends_with", "str.contains"])
            if r.random() < 0.2:
                f = r.choice(["bin.contains", "bin.starts_with", "bin.ends_with"])
                raw = ("cast", ("col", r.choice(cs)), "binary", True)
                return (f, raw, r.choice(["a", "", "é", "b"]))
            if r.random() < 0.25:
                f = r.choice(["cat.starts_with", "cat.ends_with"])
                return (f, ("cast_enum", ("col", r.choice(cs))), r.choice(["r", "", "ü", "k"]))
            return (f, ("col", r.choice(cs)), r.choice(["a", "", "é", "b", "日"]))
        if choice == 8:
            cs = self.cols(lambda s: s in ("date", "datetime"))
            if not cs:
                return None
            return ("gt", (r.choice(["dt.year", "dt.month", "dt.day"]), ("col", r.choice(cs))), r.randint(1, 2000))
        if choice == 9:
            cs = self.cols(is_float)
            if not cs:
                return None
            return (r.choice(["is_nan", "is_not_nan"]), ("col", r.choice(cs)))
        if choice == 10:
            cs = self.cols(lambda s: s == "bool")
            if not cs:
                return None
            return ("col", r.choice(cs))
        return None

    def row_expr(self):
        """A named row-valued expression for select / with_columns."""
        r = self.rng
        k = r.randint(0, 9)
        if k <= 3:
            x = self.numeric()
        elif k <= 5:
            x = self.string()
        elif k == 6:
            p = self.predicate()
            x = (p, "bool") if p is not None else None
        elif k == 7:
            x = self.window()
        elif k == 8:
            x = self.temporal_or_nested()
        else:
            cs = list(self.schema)
            x = (("col", r.choice(cs)), None) if cs else None
        if k == 8 and r.random() < 0.15:
            # Parsing text as a decimal: strings, or integers as text.
            texts = self.cols(lambda s: s == "string")
            ints = self.cols(lambda s: s in ("int32", "int64"))
            source = None
            if ints and (not texts or r.random() < 0.6):
                source = ("cast", ("col", r.choice(ints)), "string", True)
            elif texts:
                source = ("col", r.choice(texts))
            if source is not None:
                x = (("str.to_decimal", source, r.choice([0, 2, 5])), None)
        if x is None:
            return None
        return ("alias", x[0], self.name())

    def temporal_or_nested(self):
        r = self.rng
        cs = self.cols(lambda s: s in ("date", "datetime", "list[int64]", "list[string]", "array[int64,3]", "struct"))
        if not cs:
            return None
        structs = [c for c in cs if self.schema[c] == "struct"]
        if structs and "struct" in FOCUS:
            cs = structs
        c = r.choice(cs)
        t = self.schema[c]
        e = ("col", c)
        if t == "date":
            return (r.choice(["dt.year", "dt.month", "dt.day", "dt.weekday", "dt.ordinal_day"]), e), "int"
        if t == "datetime":
            return (r.choice(["dt.year", "dt.hour", "dt.date", "dt.day"]), e), "int"
        if t in ("list[int64]", "list[string]") and r.random() < 0.5:
            return self.list_expr(c)
        if t == "list[int64]":
            return (r.choice(["list.len", "list.sum", "list.min", "list.max", "list.first"]), e), "int"
        if t == "list[string]":
            return (r.choice(["list.len", "list.first"]), e), "int"
        if t == "array[int64,3]":
            return self.arr_expr(e)
        if t == "struct":
            k = r.randrange(5)
            if k == 1:
                names = ("list", "p", "q")
                return ("field", ("struct.rename_fields", e, names),
                        r.choice(["p", "q"])), None
            if k == 2:
                return ("field", ("struct.with_fields", e),
                        r.choice(["x", "y", "z"])), None
            if k == 3:
                return ("struct.json_encode", e), "string"
            return ("field", e, r.choice(["x", "y"])), None
        return None

    def arr_expr(self, e):
        """One .arr operation on e, an array[int64,3] column."""
        r = self.rng
        k = r.randrange(4)
        if k == 0:
            return ("arr.get", e, r.randint(-4, 3)), "int"
        if k == 1:
            return ("arr.contains", e, r.randint(-3, 3)), None
        if k == 2:
            return ("arr.to_list", e), None
        ops = ["arr.len", "arr.sum", "arr.min", "arr.max", "arr.first", "arr.last", "arr.n_unique"]
        return (r.choice(ops), e), "int"

    def list_transform(self, e, t):
        """One list -> list transform of e, a list[int64] or list[string]."""
        r = self.rng
        k = r.randrange(15)
        if k == 0:
            maintain = r.random() < 0.5
            u = ("list.unique", e, maintain)
            # Unordered unique is compared after sorting each list.
            return u if maintain else ("list.sort", u, False, False)
        if k == 1:
            return ("list.sort", e, r.random() < 0.5, r.random() < 0.5)
        if k == 2:
            return ("list.reverse", e)
        if k == 3:
            return ("list.slice", e, r.randint(-4, 4), r.choice([-1, 0, 1, 2, 5]))
        if k == 4:
            return (r.choice(["list.head", "list.tail"]), e, r.randint(0, 4))
        if k == 5:
            return ("list.gather", e, r.randint(-3, 3), r.randint(-3, 3))
        if k == 6:
            return ("list.gather_every", e, r.randint(1, 3), r.randint(0, 3))
        if k == 7:
            return ("list.drop_nulls", e)
        if k == 8:
            return ("list.shift", e, r.randint(-3, 3))
        if k == 9 and t == "list[int64]":
            return ("list.diff", e, r.choice([-2, -1, 1, 1, 2]))
        if k == 10:
            same = self.cols(lambda s: s == t)
            return ("list.concat", e, ("col", r.choice(same)))
        if k == 11 and t == "list[int64]":
            ints = self.cols(lambda s: s == "int64")
            if ints:
                return ("concat_list", e, ("col", r.choice(ints)))
        if k == 13 and t == "list[int64]":
            return ("list.eval", e, r.choice(["mul2", "cum_sum", "rank", "gt", "centered"]))
        if k == 12:
            same = self.cols(lambda s: s == t)
            op = r.choice(["list.set_union", "list.set_intersection", "list.set_difference", "list.set_symmetric_difference"])
            s = (op, e, ("col", r.choice(same)))
            # Polars orders a difference by hashing; compare it sorted.
            return ("list.sort", s, False, False) if "difference" in op else s
        return ("list.reverse", e)

    def list_expr(self, c):
        """A chain of one or two list transforms on list column c, sometimes
        reduced to one value per row."""
        r = self.rng
        t = self.schema[c]
        e = ("col", c)
        for _ in range(r.randint(1, 2)):
            e = self.list_transform(e, t)
        if r.random() < 0.1:
            e = ("list.sample_all", e, r.random() < 0.5)
        if r.random() < 0.4:
            k = r.randrange(4)
            if k == 3 and r.random() < 0.4:
                if r.random() < 0.5:
                    return ("list.item1", e), None
                return ("list.sample_len", e, r.choice([0.0, 0.5, 1.0])), "int"
            if k == 0:
                return (r.choice(["list.len", "list.n_unique", "list.first"]), e), "int"
            if t == "list[int64]" and k == 1:
                op = r.choice(["list.median", "list.std", "list.var", "list.arg_min", "list.arg_max"])
                return ((op, e, r.choice([0, 1])) if op in ("list.std", "list.var") else (op, e)), None
            if t == "list[int64]" and k == 2:
                return ("list.agg", e, r.choice(["sum", "max", "null_count", "n_unique"])), None
            value = r.randint(-3, 3) if t == "list[int64]" else r.choice(WORDS)
            return (r.choice(["list.count_matches", "list.contains"]), e, value), None
        return e, t

    def agg(self, allow_order, unreduced=True):
        """An aggregation expression for group_by().agg or a scalar select.
        `unreduced`: also draw expressions that keep one value per row."""
        r = self.rng
        cs = self.cols(lambda s: s is not None and s not in NESTED_TYPES)
        if not cs:
            return None
        c = r.choice(cs)
        t = self.schema[c]
        base = ("col", c)
        if r.random() < 0.3 and is_numeric(t):
            n = self.numeric(1)
            if n is not None:
                base, t = n
        if r.random() < 0.15:
            p = self.predicate(2)
            # A filtered aggregate: sum over rows meeting a condition.
            if p is not None and is_numeric(t):
                base = ("when", p, base, ("null", t))
        fns = ["count", "n_unique", "null_count", "elen"]
        if t == "float32":
            # Our float32 mean, std and var are Float64 (documented), which
            # later steps would type differently from Polars.
            fns += ["sum", "min", "max", "median"]
        elif is_numeric(t) or t == "decimal[10,2]":
            fns += ["sum", "mean", "min", "max", "std", "var", "median"]
        elif t in ("string", "date", "datetime", "categorical"):
            fns += ["min", "max"]
        elif t == "bool":
            fns += ["sum", "any", "all"]
        if is_float(t):
            fns += ["nan_max", "nan_min"]
        if t in INTS or t == "float64":
            fns += ["entropy"]
        if is_float(t) and reads_any(base, self.noisy):
            # Equal values that differ in their last bits are distinct.
            fns.remove("n_unique")
        if t in INTS or t == "string":
            fns += ["hash_distinct"]
        if t in INTS:
            fns += ["approx_quantile_within"]
        if "values" in FOCUS:
            picked = [f for f in fns if f in VALUE_REDUCTIONS]
            fns = picked or fns
        if t in INTS and "bits" in FOCUS:
            fns = ["bitwise_and", "bitwise_or", "bitwise_xor"]
        if t in INTS:
            # Not Bool: Polars gives an all-null Bool group the fold's
            # identity (true for and), where we give null as for integers.
            fns += ["bitwise_and", "bitwise_or", "bitwise_xor"]
        if allow_order:
            fns += ["first", "last"]
            if is_numeric(t):
                fns += ["arg_min", "arg_max"]
        f = r.choice(fns)
        if f in ("std", "var"):
            e = (f, base, r.choice([0, 1]))
        elif f == "entropy":
            # Normalized only: Polars gives any one-row input 0.0, where
            # the unnormalized -x log(x) of one value is kept here.
            e = (f, base, r.choice([2.0, 2.718281828459045, 10.0]), True)
        elif f == "hash_distinct":
            e = (f, base, r.choice([0, 1, 42]))
        elif f == "approx_quantile_within":
            e = (f, base, r.choice([0.0, 0.1, 0.5, 0.9, 1.0]))
        elif f == "len_rows":
            e = ("len",)
        else:
            e = (f, base)
        if allow_order and unreduced and r.random() < 0.08:
            # An unreduced expression: a list of each group's values, in
            # row order, so only on ordered input.
            if t in ("int32", "int64", "float64") and r.random() < 0.6:
                fn = r.choice(["cum_sum", "cum_max", "shift", "diff"])
                if fn in ("shift", "diff"):
                    e = (fn, base, r.choice([1, -1, 2]))
                else:
                    e = (fn, base, r.random() < 0.3)
            else:
                e = ("col", c)
        elif r.random() < 0.08:
            e = ("len",)
        elif r.random() < UDF_RATE and is_numeric(t) and t != "decimal[10,2]":
            # A user function returning one value per group.
            e = ("udf.batch_sum", base)
        return ("alias", e, self.name("a"))

    def window(self):
        r = self.rng
        keys = self.keys()
        if not keys:
            return None
        part = r.sample(keys, k=min(len(keys), r.choice([1, 1, 2])))
        a = self.agg(allow_order=self.ordered)
        if a is None:
            return None
        inner = a[1]
        if inner[0] in ("arg_min", "arg_max"):
            return None
        if self.ordered and r.random() < 0.3:
            nums = self.cols(lambda s: s in ("int32", "int64", "float64"))
            if nums:
                fns = ["cum_sum", "cum_max", "cum_count", "shift", "diff"]
                fn = "udf.batch_cum" if r.random() < UDF_RATE * 4 else r.choice(fns)
                c = ("col", r.choice(nums))
                if fn == "udf.batch_cum":
                    inner = (fn, c)
                elif fn in ("shift", "diff"):
                    inner = (fn, c, r.choice([1, -1, 2]))
                else:
                    inner = (fn, c, r.random() < 0.3)
        return ("over", inner, ("list",) + tuple(part), ("list",), False, False), None


# Float results whose last bits depend on the order of operations: sums and
# other reductions, windows, interpolation. Two correct engines can differ
# here by an ulp or two (a weighted rolling median, -152.00000000000003
# against -152.0), which splits a group when the column is a group key.
NOISY_FLOAT_OPS = {
    "sum", "mean", "median", "std", "var", "quantile", "cum_sum",
    "udf.batch_cum", "udf.batch_sum", "list.sum", "list.median", "list.std",
    "list.var", "list.agg", "list.eval", "arr.sum", "entropy",
}
NOISY_FLOAT_PREFIXES = ("rolling", "ewm", "interpolate")


def noisy_floats(plan, schema):
    """Float columns of `schema` made, directly or through other columns,
    by an operation in NOISY_FLOAT_OPS. They are not used as group or
    partition keys; a float source column, or arithmetic on one, is."""
    defs = {}

    def walk(node):
        if not isinstance(node, tuple):
            return
        if len(node) == 3 and node[0] == "alias" and isinstance(node[2], str):
            defs.setdefault(node[2], []).append(node[1])
        for k in node[1:]:
            walk(k)

    walk(plan)
    seen = {}

    def noisy_expr(e):
        if not isinstance(e, tuple) or not e:
            return False
        op = e[0]
        if op == "col":
            return noisy_col(e[1])
        if op in NOISY_FLOAT_OPS or (
            isinstance(op, str) and op.startswith(NOISY_FLOAT_PREFIXES)
        ):
            return True
        return any(noisy_expr(x) for x in e[1:])

    def noisy_col(name):
        if name not in seen:
            seen[name] = False  # a cycle through renames is not noisy
            found = defs.get(name)
            if found is None and name.endswith("_right"):
                seen[name] = noisy_col(name[: -len("_right")])
            else:
                seen[name] = any(noisy_expr(e) for e in found or ())
        return seen[name]

    # A correlation matrix is every float column made by a reduction.
    matrix = any(node[0] == "corr" for node in plan_nodes(plan))
    return frozenset(
        n for n, s in schema.items() if s is not None and is_float(s)
        and (matrix or noisy_col(n))
    )


def plan_nodes(p):
    """Every plan node of the tree under p, p included."""
    yield p
    for k in plan_children(p):
        yield from plan_nodes(p[k])


def plan_schema(plan, srcs):
    lf = to_pl_plan(plan, srcs)
    return {k: spec_of(v) for k, v in lf.collect_schema().items()}


class PlanGen:
    def __init__(self, rng, tables):
        self.rng = rng
        self.tables = tables  # list of (polars df, specs)
        # Whether the plan's "i_ri" row index (if any) is still one value
        # per row. Joins, explode and concat repeat rows and so repeat its
        # values; the generator loop updates this from the oracle result.
        self.index_unique = True
        self.noisy = frozenset()

    def source(self, i):
        return ("src", i), {k: v for k, v in self.tables[i][1].items()}, True

    def step(self, plan, schema, ordered, srcs, depth):
        """One random operation on top of plan; returns (plan, ordered)."""
        r = self.rng
        self.noisy = noisy_floats(plan, schema)
        g = Gen(r, schema, ordered, self.noisy)
        names = list(schema)
        kinds = ["filter", "with_columns", "select", "group_by", "join", "sort",
                 "unique", "head", "explode", "concat", "drop_nulls", "agg_select",
                 "with_row_index", "reverse", "unnest", "drop", "interpolate",
                 "time_window", "list_ops", "rolling_expr", "to_dummies",
                 "transpose", "upsample", "map_frame", "series_route", "runs",
                 "merge_sorted", "update", "extend", "hash_rows", "corr", "pivot",
                 "hist", "unstack", "crosstab"]
        weights = [14, 12, 6, 14, 12, 9, 6, 5, 3, 3, 2, 3, 1, 1, 2, 1, 3, 4, 2, 3,
                   2, 1, 2, 2, 3, 3, 2, 3, 1, 1, 1, 2, 2, 1, 2]
        # FUZZ_FOCUS=kind,kind makes those steps 20 times as likely.
        focus = os.environ.get("FUZZ_FOCUS", "").split(",")
        weights = [w * 20 if k in focus else w for k, w in zip(kinds, weights)]
        kind = r.choices(kinds, weights=weights)[0]
        if kind == "filter":
            p = g.predicate()
            if p is None:
                return None
            return ("filter", plan, p), ordered
        if kind == "series_route":
            # One Series method on one column. The eager driver mode calls
            # the Series method; the others run the same expression.
            cs = g.cols(lambda s: s in ("int32", "int64", "float32", "float64", "string"))
            if not cs:
                return None
            c = r.choice(cs)
            spec = schema[c]
            x = ("col", c)
            if spec == "string":
                ops = [("str.to_uppercase", x), ("is_null", x)]
            else:
                ops = [("is_null", x)]
                if is_float(spec):
                    ops += [(o, x) for o in ("sqrt", "floor", "ceil", "abs", "is_nan", "is_not_nan", "sign")]
                if ordered:
                    ops += [("cum_sum", x, r.random() < 0.3),
                            ("shift", x, r.choice([1, -1, 2])),
                            ("diff", x, r.choice([1, 2]))]
            e = r.choice(ops)
            return ("with_columns", plan, ("list", ("alias", e, g.name())), "series"), ordered
        if kind == "with_columns":
            es = [g.row_expr() for _ in range(r.randint(1, 3))]
            es = [e for e in es if e is not None]
            if not es:
                return None
            return ("with_columns", plan, ("list",) + tuple(es)), ordered
        if kind == "list_ops":
            arrays = g.cols(lambda s: s == "array[int64,3]")
            if arrays and r.random() < 0.5:
                es = [("alias", g.arr_expr(("col", r.choice(arrays)))[0], g.name()) for _ in range(r.randint(1, 3))]
                return ("with_columns", plan, ("list",) + tuple(es)), ordered
            cs = g.cols(lambda s: s in ("list[int64]", "list[string]"))
            if not cs:
                return None
            if r.random() < 0.15:
                # explode as an expression: one row per element.
                c = r.choice(cs)
                e = ("list.explode", ("col", c), r.random() < 0.5, r.random() < 0.7)
                return ("select", plan, ("list", ("alias", e, g.name()))), ordered
            if r.random() < 0.1 and g.cols(lambda s: s == "list[int64]"):
                c = r.choice(g.cols(lambda s: s == "list[int64]"))
                e = ("field", ("list.to_struct", ("col", c), 2), "f1")
                return ("with_columns", plan, ("list", ("alias", e, g.name()))), ordered
            es = [("alias", g.list_expr(r.choice(cs))[0], g.name()) for _ in range(r.randint(1, 3))]
            return ("with_columns", plan, ("list",) + tuple(es)), ordered
        if kind == "select":
            keep = r.sample(names, k=r.randint(1, len(names)))
            es = [("col", n) for n in keep]
            extra = g.row_expr()
            if extra is not None and r.random() < 0.5:
                es.append(extra)
            return ("select", plan, ("list",) + tuple(es)), ordered
        if kind == "hist":
            # Counts of one numeric column per bin, one row per bin in bin
            # order: over given edges, or over equal-width bins.
            # Not columns whose last bits depend on the order of operations
            # (noisy_floats): a value near an edge would move between bins.
            cs = [c for c in g.cols(lambda s: s in ("int32", "int64", "float32", "float64"))
                  if c not in self.noisy]
            if not cs:
                return None
            name = r.choice(cs)
            c = ("col", name)
            edges = sorted({
                r.choice([-100.0, -10.0, -1.5, 0.0, 1.0, 2.5, 10.0, 50.0, 1e3])
                for _ in range(r.randint(2, 6))
            })
            if r.random() < 0.5 and len(edges) >= 2:
                e = ("hist", c, ("list",) + tuple(edges), 0)
            else:
                e = ("hist", c, ("list",), r.choice([1, 2, 3, 5, 10]))
            if r.random() < 0.3:
                e = ("field", e + (True,), "breakpoint")
            else:
                e = e + (False,)
            return ("select", plan, ("list", ("alias", e, g.name("h")))), True
        if kind == "agg_select":
            es = [g.agg(allow_order=ordered) for _ in range(r.randint(1, 3))]
            es = [e for e in es if e is not None]
            if not es:
                return None
            return ("select", plan, ("list",) + tuple(es)), True
        if kind == "group_by":
            keys = g.keys() + g.cols(
                lambda s: s in ("list[int64]", "struct", "list[float16]", "struct_numbers")
                and r.random() < 0.3
            )
            if not keys:
                return None
            ks = r.sample(keys, k=min(len(keys), r.choice([1, 1, 2, 3])))
            maintain = ordered and r.random() < 0.4
            sub = Gen(
                r,
                {k: v for k, v in schema.items() if k not in ks},
                ordered,
                self.noisy,
            )
            aggs = [sub.agg(allow_order=ordered) for _ in range(r.randint(1, 4))]
            aggs = [a for a in aggs if a is not None]
            if not aggs:
                return None
            return ("group_by", plan, ("list",) + tuple(ks), maintain, ("list",) + tuple(aggs)), maintain
        if kind == "join":
            j = r.randrange(len(self.tables))
            right, rschema, _ = self.source(j)
            if r.random() < 0.4:
                # A filtered or projected right side.
                rg = Gen(r, rschema, True)
                p = rg.predicate()
                if p is not None:
                    right = ("filter", right, p)
            how = r.choice(["inner", "inner", "left", "left", "full", "semi", "anti", "right", "cross", "where"])
            if "join_where" in focus and r.random() < 0.8:
                how = "where"
            if how == "cross":
                return ("cross", plan, right), False
            if how == "where":
                return self.join_where_step(plan, schema, right, rschema)
            pairs = [
                (a, b)
                for a in schema
                for b in rschema
                if schema[a] == rschema[b] and is_key(schema[a])
                and (a[0] in "kt") and (schema[a] != "float64" or r.random() < 0.2)
            ]
            if not pairs:
                return None
            r.shuffle(pairs)
            chosen, used_l, used_r = [], set(), set()
            for a, b in pairs:
                if a not in used_l and b not in used_r:
                    chosen.append((a, b))
                    used_l.add(a)
                    used_r.add(b)
                if len(chosen) >= r.choice([1, 1, 2, 3]):
                    break
            if r.random() < 0.2 or "join_expr" in focus:
                # Computed keys: the same expression of each side's key.
                chosen = [(expr_key(a, schema[a]), expr_key(b, rschema[b])) for a, b in chosen]
            # validate: Polars checks inner, left and full joins only, and
            # counts repeated null keys of a full join as repeats.
            validate = "m:m"
            if how in ("inner", "left") and (
                r.random() < 0.3 or "join_validate" in focus
            ):
                validate = r.choice(["1:1", "1:m", "m:1"])
            return (
                "join",
                plan,
                right,
                ("list",) + tuple(a for a, _ in chosen),
                ("list",) + tuple(b for _, b in chosen),
                how,
                r.random() < 0.8,
                validate,
            ), False
        if kind == "sort":
            cand = [n for n in names if is_orderable(schema[n])]
            if not cand:
                return None
            if r.random() < 0.5:
                keys = cand[:]
                r.shuffle(keys)
                total = len(keys) == len(names)
            else:
                keys = r.sample(cand, k=r.randint(1, min(3, len(cand))))
                total = False
            maintain = r.random() < 0.3
            desc = [r.random() < 0.4 for _ in keys]
            nl = [r.random() < 0.5 for _ in keys]
            plan = ("sort", plan, ("list",) + tuple(keys), ("list",) + tuple(desc), ("list",) + tuple(nl), maintain)
            return plan, total or (maintain and ordered)
        if kind == "unique":
            # Values equal in exact arithmetic can differ in the last bits of
            # a noisy float, so rows are not told apart by one.
            cand = [n for n in names if schema[n] is not None and n not in self.noisy]
            if r.random() < 0.5 or not ordered:
                if self.noisy:
                    return None
                return ("unique", plan, ("list",), r.choice(["any", "first", "none"]) if ordered else r.choice(["any", "none"]), ordered and r.random() < 0.5), False if not ordered else None
            if not cand:
                # Every column was made by an expression of unknown type.
                return None
            subset = r.sample(cand, k=r.randint(1, len(cand)))
            maintain = r.random() < 0.6
            return ("unique", plan, ("list",) + tuple(subset), r.choice(["first", "last", "none"]), maintain), maintain
        if kind == "head":
            if not ordered:
                return None
            c = r.randint(0, 2)
            if c == 0:
                return ("head", plan, r.choice([0, 1, 3, 10, 100, 3000])), True
            if c == 1:
                return ("tail", plan, r.choice([0, 1, 5, 100, 2500])), True
            return ("slice", plan, r.choice([0, 1, 7, -5, 2049]), r.choice([-1, 0, 3, 50, 4000])), True
        if kind == "explode":
            cs = g.cols(lambda s: s in ("list[int64]", "list[string]"))
            if not cs:
                return None
            return ("explode", plan, r.choice(cs)), ordered
        if kind == "unnest":
            cs = g.cols(lambda s: s == "struct")
            if not cs or "x" in schema or "y" in schema:
                return None
            c = ("col", r.choice(cs))
            if r.random() < (0.8 if "struct" in FOCUS else 0.3):
                # The expression form: the fields as new columns.
                e = ("struct.unnest", c)
                if r.random() < 0.3:
                    e = ("struct.fields", c, ("list", "y", "x"))
                return ("with_columns", plan, ("list", e)), ordered
            return ("unnest", plan, c[1]), ordered
        if kind == "concat":
            # The same source again, filtered differently, so schemas match.
            other = plan
            if r.random() < 0.5:
                p = g.predicate()
                if p is not None:
                    other = ("filter", plan, p)
            return ("concat", "vertical", plan, other), ordered
        if kind == "extend":
            # The same source again, filtered differently, so schemas match.
            other = plan
            if r.random() < 0.5:
                p = g.predicate()
                if p is not None:
                    other = ("filter", plan, p)
            return ("extend", plan, other), ordered
        if kind == "merge_sorted":
            return self.merge_sorted_step(plan, schema, ordered, g)
        if kind == "hash_rows":
            # Not floats whose last bits may differ between the engines.
            cs = [
                c
                for c in g.cols(lambda s: s in SCALAR_TYPES + NESTED_TYPES)
                if c not in self.noisy
            ]
            if not cs:
                return None
            keep = r.sample(cs, k=r.randint(1, min(3, len(cs))))
            return ("hash_rows", plan, ("list",) + tuple(keep), r.choice([0, 1, 42])), True
        if kind == "corr":
            cs = g.cols(lambda s: s in INTS + FLOATS)
            if not cs:
                return None
            keep = r.sample(cs, k=r.randint(1, min(4, len(cs))))
            return ("corr", plan, ("list",) + tuple(keep), r.choice(["pearson", "spearman"])), True
        if kind == "update":
            return self.update_step(plan, schema, ordered, g)
        if kind == "drop_nulls":
            subset = r.sample(names, k=r.randint(0, min(2, len(names))))
            return ("drop_nulls", plan, ("list",) + tuple(subset)), ordered
        if kind == "with_row_index":
            if not ordered or "idx" in schema:
                return None
            return ("with_row_index", plan, "idx"), ordered
        if kind == "reverse":
            return ("reverse", plan), ordered
        if kind == "map_frame":
            # A user's frame function, on all rows or on each group's.
            keys = g.keys()
            if keys and r.random() < 0.5:
                k = r.sample(keys, k=min(len(keys), r.choice([1, 2])))
                return ("map_groups", plan, ("list",) + tuple(k)), False
            return ("map_frame", plan), ordered
        if kind == "drop":
            if len(names) < 2:
                return None
            return ("drop", plan, ("list",) + tuple(r.sample(names, k=1))), ordered
        if kind == "interpolate":
            return self.interpolate_step(plan, schema, ordered)
        if kind == "runs":
            return self.runs_step(plan, schema, ordered)
        if kind == "time_window":
            return self.time_window_step(plan, schema, ordered)
        if kind == "rolling_expr":
            return self.rolling_expr_step(plan, schema, ordered)
        if kind == "to_dummies":
            return self.to_dummies_step(plan, schema, ordered)
        if kind == "transpose":
            return self.transpose_step(plan, schema, ordered)
        if kind == "upsample":
            return self.upsample_step(plan, schema, ordered)
        if kind == "pivot":
            return self.pivot_step(plan, schema, ordered)
        if kind == "unstack":
            return self.unstack_step(plan, schema, ordered)
        if kind == "crosstab":
            return self.crosstab_step(plan, schema, ordered)
        return None

    def unstack_step(self, plan, schema, ordered):
        """unstack of the first rows of one to three columns: rows become
        columns by position, so the row order must be defined, and the
        head keeps the column count small."""
        r = self.rng
        if not ordered:
            return None
        g = Gen(r, schema, ordered, self.noisy)
        cols = g.cols(lambda s: is_int(s) or s in ("float64", "string", "bool", "date"))
        if not cols:
            return None
        cols = r.sample(cols, k=min(len(cols), r.choice([1, 2, 3])))
        fill = "none"
        if all(is_int(schema[c]) for c in cols) and r.random() < 0.5:
            fill = r.choice([0, 1, 7])
        plan = ("head", plan, r.choice([1, 5, 12, 30]))
        return ("unstack", plan, r.choice([1, 2, 3, 4, 7]),
                r.choice(["vertical", "horizontal"]),
                ("list",) + tuple(cols), fill), True

    def crosstab_step(self, plan, schema, ordered):
        """crosstab of two key columns with few values (booleans, strings,
        or integers reduced modulo 3), counting rows or reducing a number
        column, with or without totals and normalized shares."""
        r = self.rng
        g = Gen(r, schema, ordered, self.noisy)
        keys = g.cols(lambda s: s in ("bool", "string") or is_int(s))
        if len(keys) < 2:
            return None
        a, b = r.sample(keys, k=2)
        reduced = []
        names = []
        for c in (a, b):
            if is_int(schema[c]):
                name = g.name("x")
                reduced.append(("alias", ("mod", ("col", c), 3), name))
                names.append(name)
            else:
                names.append(c)
        if reduced:
            plan = ("with_columns", plan, ("list",) + tuple(reduced))
        values, aggfunc = "", ""
        nums = [k for k in g.cols(lambda s: is_int(s) or s == "float64")
                if k not in (a, b) and k not in self.noisy]
        if nums and r.random() < 0.4:
            values = r.choice(nums)
            aggfunc = r.choice(["sum", "mean", "min", "max", "count", "len", "median"])
        normalize = r.choice(["", "", "all", "index", "columns"])
        return ("crosstab", plan, names[0], names[1], values, aggfunc,
                r.random() < 0.4, r.random() < 0.7, normalize), True

    def pivot_step(self, plan, schema, ordered):
        """pivot of an `on` column with few values (booleans, or integers
        reduced modulo 3: a raw column could have thousands) by one or two
        key columns, spreading one to three number columns in one pass.
        first/last only where the row order is defined, and the new
        columns sorted unless their first-appearance order is."""
        r = self.rng
        g = Gen(r, schema, ordered, self.noisy)
        ons = g.cols(lambda s: s == "bool" or is_int(s))
        if not ons:
            return None
        c = r.choice(ons)
        on = c
        if is_int(schema[c]):
            on = g.name("p")
            plan = ("with_columns", plan,
                    ("list", ("alias", ("mod", ("col", c), 3), on)))
        keys = [k for k in g.cols(lambda s: is_int(s) or s in ("string", "bool", "date"))
                if k != c]
        if not keys:
            return None
        index = r.sample(keys, k=min(len(keys), r.choice([1, 1, 2])))
        nums = [k for k in g.cols(lambda s: is_int(s) or s == "float64")
                if k != c and k not in index and k not in self.noisy]
        if not nums:
            return None
        values = r.sample(nums, k=min(len(nums), r.choice([1, 2, 2, 3])))
        aggs = ["sum", "mean", "min", "max", "len", "count", "median"]
        if ordered:
            aggs += ["first", "last"]
        sort = (not ordered) or r.random() < 0.5
        return ("pivot", plan, on, ("list",) + tuple(index),
                ("list",) + tuple(values), r.choice(aggs), sort), ordered

    def merge_sorted_step(self, plan, schema, ordered, g):
        """Two copies of the plan (the second maybe filtered), each sorted
        ascending with nulls first, merged on the sort keys. Float keys are
        left out (-0.0 and NaN compare differently in Polars' merge)."""
        r = self.rng
        cand = [n for n in schema if schema[n] in INTS + ["string", "date", "bool"]]
        if not cand:
            return None
        keys = r.sample(cand, k=min(len(cand), r.choice([1, 1, 2])))
        other = plan
        if r.random() < 0.6:
            p = g.predicate()
            if p is not None:
                other = ("filter", plan, p)

        def sorted_(q):
            n = len(keys)
            return ("sort", q, ("list",) + tuple(keys), ("list",) + (False,) * n,
                    ("list",) + (False,) * n, True)

        return ("merge_sorted", sorted_(plan), sorted_(other), ("list",) + tuple(keys)), ordered

    def update_step(self, plan, schema, ordered, g):
        """`update` from a filtered copy of the plan holding the keys and
        some other columns. By position only when the plan's row order is
        fixed, as positions mean nothing otherwise."""
        r = self.rng
        keys = [n for n in schema if is_key(schema[n]) and not is_float(schema[n])
                and schema[n] != "decimal[10,2]"]
        if not keys and not ordered:
            return None
        if not keys or (r.random() < 0.25 and ordered):
            on = []
        else:
            on = r.sample(keys, k=min(len(keys), r.choice([1, 1, 2])))
        # Nested columns cannot be written yet: coalesce and when/then
        # reject them (#1780).
        rest = [n for n in schema if n not in on and schema[n] not in NESTED_TYPES]
        if not rest:
            return None
        written = r.sample(rest, k=r.randint(1, len(rest)))
        other = plan
        p = g.predicate()
        if p is not None and r.random() < 0.7:
            other = ("filter", plan, p)
        if r.random() < 0.3:
            other = ("reverse", other)
        other = ("select", other, ("list",) + tuple(("col", n) for n in on + written))
        how = r.choice(["left", "left", "inner", "full"])
        return ("update", plan, other, ("list",) + tuple(on), how, r.random() < 0.4), ordered

    def to_dummies_step(self, plan, schema, ordered):
        """to_dummies of columns with few values: booleans, categoricals,
        and integers reduced modulo 3 first (a raw column could have
        thousands of values, one output column each)."""
        r = self.rng
        g = Gen(r, schema, ordered, self.noisy)
        cands = g.cols(lambda s: s in ("bool", "categorical") or is_int(s))
        if not cands:
            return None
        picks = r.sample(cands, k=min(len(cands), r.choice([1, 1, 2])))
        reduced = []
        names = []
        for c in picks:
            if is_int(schema[c]):
                name = g.name("d")
                reduced.append(("alias", ("mod", ("col", c), 3), name))
                names.append(name)
            else:
                names.append(c)
        if reduced:
            plan = ("with_columns", plan, ("list",) + tuple(reduced))
        return (
            "to_dummies", plan, ("list",) + tuple(names),
            # Which value is first depends on the row order.
            r.choice(["_", "_", ":"]), ordered and r.random() < 0.3,
            r.random() < 0.3,
        ), ordered

    def transpose_step(self, plan, schema, ordered):
        """transpose of the first rows of a few columns of one type: rows
        become columns, so the row order must be defined."""
        r = self.rng
        if not ordered:
            return None
        g = Gen(r, schema, ordered, self.noisy)
        specs = [s for s in set(schema.values())
                 if s in INTS + FLOATS + ["bool", "string", "date", "datetime"]]
        if not specs:
            return None
        spec = r.choice(sorted(specs))
        cols = [n for n in schema if schema[n] == spec]
        cols = r.sample(cols, k=min(len(cols), r.choice([1, 2, 3])))
        plan = ("select", plan, ("list",) + tuple(("col", c) for c in cols))
        plan = ("head", plan, r.choice([0, 1, 3, 12]))
        return ("transpose", plan, r.random() < 0.5), True

    def upsample_step(self, plan, schema, ordered):
        """upsample over a Datetime axis made from a row index with some
        rows filtered out, so the grid has gaps; its span stays a few
        times the row count. Group keys are booleans (few groups, each
        with its own grid over nearly the whole span)."""
        r = self.rng
        if not ordered or "t_up" in schema:
            return None
        if "i_ri" not in schema:
            plan = ("with_row_index", plan, "i_ri")
            schema = dict(schema, i_ri=None)
        g = Gen(r, schema, ordered, self.noisy)
        minutes = r.choice([1, 2, 3])
        axis = ("cast", ("col", "i_ri"), "int64", False)
        axis = ("cast", ("mul", axis, minutes * 60000000), "datetime", False)
        plan = ("with_columns", plan, ("list", ("alias", axis, "t_up")))
        gap = ("mod", ("cast", ("col", "i_ri"), "int64", False), r.choice([2, 3, 5]))
        plan = ("filter", plan, ("ne", gap, 1))
        keys = g.cols(lambda s: s == "bool")
        ks = r.sample(keys, k=min(len(keys), r.choice([0, 0, 1])))
        every = r.choice(["1m", "2m", "3m", "5m", "1h"])
        return ("upsample", plan, "t_up", every, ("list",) + tuple(ks), True), True

    def join_where_step(self, plan, schema, right, rschema):
        """join_where with one to three comparisons of a left and a right
        number or date column of one type, sometimes through arithmetic,
        and sometimes a predicate of one side."""
        r = self.rng
        shown = {b: (b + "_right" if b in schema else b) for b in rschema}
        pairs = [
            (a, b)
            for a in schema
            for b in rschema
            if schema[a] == rschema[b]
            and (is_numeric(schema[a]) or schema[a] == "date")
            and not schema[a].startswith("decimal")
        ]
        if not pairs:
            return None
        preds = []
        for _ in range(r.choice([1, 2, 2, 3])):
            a, b = r.choice(pairs)
            left, right_e = ("col", a), ("col", shown[b])
            if is_int(schema[a]) and is_signed(schema[a]) and r.random() < 0.25:
                left = ("add", left, r.randint(-3, 3))
            op = r.choice(["lt", "le", "gt", "ge", "lt", "ge", "eq", "ne"])
            preds.append((op, left, right_e) if r.random() < 0.8 else (op, right_e, left))
        if r.random() < 0.2:
            g = Gen(r, schema, False, self.noisy)
            p = g.predicate()
            if p is not None:
                preds.append(p)
        return ("join_where", plan, right, ("list",) + tuple(preds)), False

    def rolling_expr_step(self, plan, schema, ordered):
        """with_columns of rolling expressions: fixed windows (which need a
        defined row order) and duration windows over a Datetime axis made
        from a row index, so its times are unique and stay defined after
        later steps reorder rows (as in interpolate_step). Decimals are
        left out (a rolling quantile of one keeps the decimal type here,
        as DuckDB does, where Polars gives Float64)."""
        r = self.rng
        # Duration windows need an index without nulls: one added here
        # (an index from an earlier step can be null after an outer join),
        # which needs a defined row order, as fixed windows do.
        if not ordered:
            return None
        fresh = "i_ri" not in schema
        if fresh:
            plan = ("with_row_index", plan, "i_ri")
            schema = dict(schema, i_ri=None)
        g = Gen(r, schema, ordered, self.noisy)
        nums = g.cols(is_numeric)
        if not nums:
            return None
        es = []
        for _ in range(r.randint(1, 3)):
            name = r.choice(nums)
            c = ("col", name)
            plain = schema[name] in ("int64", "float64")
            q = r.choice([0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0, r.random()])
            method = r.choice(["nearest", "lower", "higher", "midpoint",
                               "linear", "equiprobable"])
            fns = ["median", "quantile"]
            if plain:
                # Other types type a rolling sum or mean differently from
                # Polars (sums widen, float32 means are Float64 here).
                fns += ["sum", "mean", "min", "max", "std", "var"]
            fn = r.choice(fns)
            if r.random() < 0.2:
                e = ("ewm", c, r.choice(["mean", "var", "std", "sum"]),
                     r.choice([0.1, 0.5, 0.9, 1.0, r.uniform(0.01, 1.0)]),
                     r.random() < 0.7, r.random() < 0.3,
                     r.choice([0, 1, 2, 5]), r.random() < 0.3)
                keys = g.keys()
                if keys and r.random() < 0.3:
                    e = ("over", e, ("list", r.choice(keys)), ("list",), False, False)
                es.append(("alias", e, g.name("r")))
                continue
            if not fresh or r.random() < 0.5:
                w = r.choice([1, 2, 3, 4, 7, 16, 100])
                ms = r.choice([-1, 1, min(2, w), w])
                center = r.random() < 0.3
                weights = ("list",)
                if plain and r.random() < 0.3:
                    # Polars has no weighted windows over nulls, so the
                    # values are filled first.
                    c = ("fill_null", c, 0.0 if schema[name] == "float64" else 0)
                    weights += tuple(
                        r.choice([0.5, 1.0, 2.0, 3.0]) for _ in range(w)
                    )
                    if method in ("lower", "midpoint") and ms < 2:
                        # Polars reads 0 for these from a window of one
                        # weighted value.
                        ms = -1 if w >= 2 else ms
                        method = "linear" if w < 2 else method
                if plain and r.random() < 0.15:
                    e = ("rolling_moment", c, r.choice(["skew", "kurtosis"]),
                         w, ms, center, r.random() < 0.5, r.random() < 0.5)
                elif plain and r.random() < 0.1:
                    other = ("col", r.choice(
                        [n for n in nums if schema[n] in ("int64", "float64")]))
                    e = ("rolling_pair", r.choice(["corr", "cov"]), c, other,
                         w, ms, r.choice([0, 1, 2]))
                elif plain and r.random() < 0.08:
                    e = ("rolling_map", c, w, ms, center, weights)
                elif r.random() < 0.1:
                    # Ties broken at random differ from Polars' generator.
                    e = ("rolling_rank", c, w, r.choice(
                        ["average", "min", "max", "dense"]), ms, center)
                elif fn == "median":
                    e = ("rolling_median", c, w, ms, center, weights)
                elif fn == "quantile":
                    e = ("rolling_quantile", c, q, method, w, ms, center, weights)
                else:
                    e = ("rolling_agg", c, fn, w, ms, center, weights)
                keys = g.keys()
                if keys and r.random() < 0.3:
                    e = ("over", e, ("list", r.choice(keys)), ("list",), False, False)
            else:
                axis = ("cast", ("col", "i_ri"), "int64", False)
                if plain and r.random() < 0.25:
                    # An aggregation of each window, alone or beside the
                    # row's value; its index must be in order.
                    axis = ("cast", ("mul", axis, 60000000), "datetime", False)
                    period = r.choice(["1m", "2m", "5m", "30m", "1h"])
                    agg = r.choice(["sum", "mean", "min", "max", "median",
                                    "first", "last"])
                    offset = r.choice(["-" + period, "-3m", "0m", "1m"])
                    e = ("rolling_window", (agg, c), axis, period, offset,
                         r.choice(["right", "left", "both", "none"]))
                    if r.random() < 0.4:
                        e = ("sub", c, e)
                    es.append(("alias", e, g.name("r")))
                    continue
                if r.random() < 0.6:
                    # A shuffled order of the rows.
                    axis = ("mod", ("mul", axis, 7919), 1000003)
                # Minutes, as microseconds.
                axis = ("cast", ("mul", axis, 60000000), "datetime", False)
                period = r.choice(["1m", "2m", "5m", "30m", "1h", "1d"])
                closed = r.choice(["right", "left", "both", "none"])
                ms = r.choice([0, 1, 1, 2])
                if fn == "median":
                    fn, q, method = "quantile", 0.5, "linear"
                if r.random() < 0.1:
                    e = ("rolling_rank_by", c, axis, period, r.choice(
                        ["average", "min", "max", "dense"]),
                        r.choice(["right", "both"]), ms)
                elif r.random() < 0.15:
                    e = ("ewm_by", c, axis, r.choice(["mean", "sum"]), period)
                elif fn == "quantile":
                    e = ("rolling_quantile_by", c, axis, period, q, method,
                         closed, ms)
                else:
                    e = ("rolling_agg_by", c, axis, fn, period, closed, ms)
            es.append(("alias", e, g.name("r")))
        return ("with_columns", plan, ("list",) + tuple(es)), ordered

    def runs_step(self, plan, schema, ordered):
        """with_columns of rle_id, peak_max/peak_min and repeat_by, of
        search_sorted over a sorted copy of a column, and of seeded shuffle
        and sample checked by properties: a shuffle sorted equals the
        column sorted, and a sample has floor(fraction * height) rows.
        Steps that read row order need an ordered plan."""
        r = self.rng
        g = Gen(r, schema, ordered, self.noisy)
        scalars = g.cols(
            lambda s: s in INTS or s in ("float32", "float64", "string", "bool")
        )
        if not scalars:
            return None
        ints = g.cols(lambda s: s in INTS)
        es = []
        for _ in range(r.randint(1, 3)):
            c = r.choice(scalars)
            x = ("col", c)
            spec = schema[c]
            k = r.randint(0, 5)
            if k == 0 and ordered:
                e = ("rle_id", x)
            elif k == 1 and ordered and spec != "string":
                e = (r.choice(["peak_max", "peak_min"]), x)
            elif k == 2 and ints and spec != "bool":
                e = ("repeat_by", x, ("col", r.choice(ints)))
            elif k == 3:
                same = [d for d in scalars if schema[d] == spec]
                e = ("search_sorted", x, ("col", r.choice(same)),
                     r.choice(["left", "right"]), r.random() < 0.3)
            elif k == 4 and ordered:
                e = ("shuffle_sorted", x, r.randint(0, 99))
            elif k == 5:
                e = ("sample_len", x, r.choice([0.0, 0.3, 1.0]),
                     r.random() < 0.3, r.randint(0, 99))
            else:
                continue
            if e[0] in ("rle_id", "peak_max", "peak_min") and r.random() < 0.3:
                keys = g.keys()
                if keys:
                    e = ("over", e, ("list", r.choice(keys)), ("list",),
                         False, False)
            es.append(("alias", e, g.name("q")))
        if not es:
            return None
        return ("with_columns", plan, ("list",) + tuple(es)), ordered

    def interpolate_step(self, plan, schema, ordered):
        """with_columns of interpolate / interpolate_by. Row interpolation
        needs a defined row order; coordinate interpolation runs on an axis
        derived from a row index, so its coordinates are unique (Polars
        orders tied coordinates arbitrarily) and it stays defined after
        later steps reorder rows. The row index is named to start with
        "i" so later steps leave it untyped (UInt32 in Polars, Int64
        here)."""
        r = self.rng
        if not ordered and "i_ri" not in schema:
            return None
        if "i_ri" in schema and not self.index_unique:
            # Rows were repeated since the index was added: tied
            # coordinates are taken in row order, which a join leaves
            # undefined.
            return None
        if "i_ri" not in schema:
            plan = ("with_row_index", plan, "i_ri")
            schema = dict(schema, i_ri=None)
        g = Gen(r, schema, ordered, self.noisy)
        # Float32 linear interpolation is Float64 here (as for mean), and
        # decimals are not interpolated.
        nums = g.cols(lambda s: is_numeric(s) and s != "float32")
        if not nums:
            return None
        es = []
        for _ in range(r.randint(1, 3)):
            c = ("col", r.choice(nums))
            if ordered and r.random() < 0.5:
                e = ("interpolate", c, r.choice(["linear", "nearest"]))
                keys = g.keys()
                if keys and r.random() < 0.3:
                    e = ("over", e, ("list", r.choice(keys)), ("list",), False, False)
            else:
                axis = ("cast", ("col", "i_ri"), "int64", False)
                if r.random() < 0.6:
                    # A shuffled order of the rows.
                    axis = ("mod", ("mul", axis, 7919), 1000003)
                if r.random() < 0.3:
                    # Coordinates past 2**53, one unit apart.
                    axis = ("add", axis, 9007199254740992)
                elif r.random() < 0.3:
                    axis = ("cast", axis, "float64", False)
                e = ("interpolate_by", c, axis)
            es.append(("alias", e, g.name("p")))
        return ("with_columns", plan, ("list",) + tuple(es)), ordered

    def time_window_step(self, plan, schema, ordered):
        """rolling or group_by_dynamic over a temporal column, on input
        sorted by it (both engines need that) with null times dropped."""
        r = self.rng
        # Polars' optimized plan miscounts a time window over another
        # time window's output (each step collected alone agrees with us),
        # so a plan holds at most one.
        if "'rolling'" in repr(plan) or "'dynamic'" in repr(plan):
            return None
        g = Gen(r, schema, ordered, self.noisy)
        times = g.cols(lambda s: s in ("date", "datetime"))
        if not times:
            return None
        index = r.choice(times)
        is_date = schema[index] == "date"
        # Float keys made by earlier aggregations can differ in the last
        # bit between engines and split groups, so they are not used.
        keys = [k for k in g.cols(is_key) if k != index and not is_float(schema[k])]
        ks = r.sample(keys, k=min(len(keys), r.choice([0, 0, 1, 2])))
        sub = Gen(
            r, {k: v for k, v in schema.items() if k not in ks and k != index},
            ordered,
            self.noisy,
        )
        # Time windows accept reductions only (#1774).
        aggs = [sub.agg(allow_order=ordered, unreduced=False)
                for _ in range(r.randint(1, 3))]
        # Reductions without a range path gather every window's rows, so
        # their cost grows with how much windows overlap; heavy overlap on
        # a large join result runs past the driver's time limit.
        aggs = [a for a in aggs
                if a is not None and a[1][0] not in GATHERED_WINDOW_AGGS]
        if not aggs:
            return None
        sizes = ["1d", "2d", "3d", "1w", "1mo"]
        if not is_date:
            sizes += ["30s", "1h", "90m", "6h"]
        plan = ("drop_nulls", plan, ("list", index))
        plan = ("sort", plan, ("list", index), ("list", False), ("list", False), True)
        closed = r.choice(["left", "right", "both", "none"])
        offset = r.choice(["", "", "0d", "-1d", "1d"] + ([] if is_date else ["-2h"]))
        aggs = ("list",) + tuple(aggs)
        if r.random() < 0.5:
            return (
                "rolling", plan, index, r.choice(sizes), offset, closed,
                ("list",) + tuple(ks), aggs,
            ), False
        return (
            "dynamic", plan, index, r.choice(sizes), r.choice([""] + sizes),
            offset, closed, r.choice(["left", "right", "datapoint"]),
            ("list",) + tuple(ks), aggs,
        ), False


def fix_unique_order(plan, ordered):
    if ordered is None:
        return plan[4]
    return ordered


def join_key(k, types):
    """A join key: a column name, or an expression over one side."""
    return k if isinstance(k, str) else to_pl_expr(k, types)


def key_expr(k, types):
    """A join key as a Polars expression."""
    return pl.col(k) if isinstance(k, str) else to_pl_expr(k, types)


def expr_key(name, spec):
    """A computed join key over column `name` of type `spec`, or the name
    when no expression of that type is generated."""
    if is_int(spec):
        return ("mod", ("col", name), 3)
    if spec == "string":
        return ("str.slice", ("col", name), 0, 1)
    return name


def join_rows(p, srcs):
    """The rows a join step would produce, counted from its inputs' key
    frequencies, so the generator never materializes a huge join."""
    if p[0] == "update" and len(p[3]) > 1:
        # An update is a left, inner or full join on its keys.
        return join_rows(("join", p[1], p[2], p[3], p[3], p[4]), srcs)
    if p[0] not in ("join", "cross", "join_where"):
        return 0
    left = to_pl_plan(p[1], srcs)
    right = to_pl_plan(p[2], srcs)
    if p[0] == "join_where":
        n = left.select(pl.len()).collect().item()
        m = right.select(pl.len()).collect().item()
        # Counted by running it only where pairing every row stays cheap
        # for Polars (it may pair every row for some predicates).
        if n * m <= MAX_ROWS or n * m > 50_000_000:
            return n * m
        return to_pl_plan(p, srcs).select(pl.len()).collect().item() + n + m
    if p[0] == "cross":
        n = left.select(pl.len()).collect().item()
        m = right.select(pl.len()).collect().item()
        return n * m
    ltypes = {k: spec_of(v) for k, v in left.collect_schema().items()}
    rtypes = {k: spec_of(v) for k, v in right.collect_schema().items()}
    left = left.select(
        [key_expr(k, ltypes).alias(f"_lk{i}") for i, k in enumerate(p[3][1:])]
    )
    right = right.select(
        [key_expr(k, rtypes).alias(f"_rk{i}") for i, k in enumerate(p[4][1:])]
    )
    lk = [f"_lk{i}" for i in range(len(p[3]) - 1)]
    rk = [f"_rk{i}" for i in range(len(p[4]) - 1)]
    lc = left.group_by(lk).agg(pl.len().alias("_l"))
    rc = right.group_by(rk).agg(pl.len().alias("_r"))
    pairs = lc.join(rc, left_on=lk, right_on=rk, how="inner")
    total = pairs.select((pl.col("_l").cast(pl.Int64) * pl.col("_r")).sum()).collect().item()
    n = left.select(pl.len()).collect().item()
    m = right.select(pl.len()).collect().item()
    return (total or 0) + n + m


def reads_any(e, names):
    """Whether expression `e` reads one of the columns `names`."""
    return isinstance(e, tuple) and bool(e) and (
        (e[0] == "col" and e[1] in names) or any(reads_any(x, names) for x in e[1:])
    )


def from_count(plan, name, counts):
    """Whether column `name` of `plan` reads one of the columns `counts`,
    through an expression or a join's "_right" name."""
    if name in counts or name.removesuffix("_right") in counts:
        return True

    def defined(e):
        if not isinstance(e, tuple):
            return False
        if len(e) == 3 and e[0] == "alias" and e[2] == name:
            return reads_any(e[1], counts)
        return any(defined(x) for x in e[1:])

    return defined(plan)


def gen_case(rng):
    """A random case: tables, formats and a validated plan."""
    ntables = rng.choice([1, 1, 2, 2, 3])
    shared = {}
    for _ in range(rng.choice([1, 1, 2])):
        spec = rng.choice(["int64", "int32", "string", "categorical", "uint8", "date", "int16", "bool", "float64", "decimal[10,2]"])
        shared[f"k_{spec.split('[')[0]}"] = spec
    tables, formats = [], []
    for t in range(ntables):
        size_class = rng.random()
        if size_class < 0.35:
            n = rng.randint(0, 20)
        elif size_class < 0.7:
            n = rng.randint(20, 400)
        elif size_class < 0.92:
            n = rng.randint(400, 6000)
        elif size_class < 0.97:
            n = rng.randint(6000, 70000)
        else:
            # More than one morsel.
            n = rng.randint(100_001, 240_000)
        df, specs = gen_table(rng, n, f"t{t}c", shared)
        tables.append((df, specs))
        fmts = ["parquet", "parquet", "ipc"]
        if csv_ok(specs):
            fmts.append("csv")
        formats.append(rng.choice(fmts))
    case = {"tables": tables, "formats": formats}
    srcs = oracle_sources(case, None)
    pg = PlanGen(rng, tables)
    plan, schema, ordered = pg.source(0)
    untyped = set()
    nsteps = rng.choice([1, 2, 2, 3, 3, 4, 5, 6])
    for depth in range(nsteps):
        for _attempt in range(6):
            got = pg.step(plan, schema, ordered, srcs, depth)
            if got is None:
                continue
            new_plan, new_ordered = got
            if new_plan[0] == "unique" and new_ordered is None:
                new_ordered = new_plan[4]
            if join_rows(new_plan, srcs) > MAX_ROWS:
                continue
            try:
                result = to_pl_plan(new_plan, srcs).collect(engine=ORACLE_ENGINE)
            except ORACLE_FAILURES:
                continue
            # Keep results small: joins on low-cardinality keys multiply,
            # and a crosstab or pivot of two near-unique keys has a cell for
            # every pair of them (19,456 by 19,457 in one case, 3 GB).
            if result.width == 0 or result.height > MAX_ROWS:
                continue
            if result.height * result.width > MAX_CELLS:
                continue
            new_schema = {k: spec_of(v) for k, v in result.schema.items()}
            # Counts are UInt32 in Polars and Int64 here (a documented
            # choice); expressions on them would mix types, so leave
            # them untyped.
            for k, v in result.schema.items():
                if v == pl.UInt32 and (k[0] in "ai" or from_count(new_plan, k, untyped)):
                    new_schema[k] = None
                    untyped.add(k)
            plan, schema, ordered = new_plan, new_schema, new_ordered
            pg.index_unique = (
                "i_ri" not in result.columns
                or result["i_ri"].n_unique() == result.height
            )
            break
    case["plan"] = plan
    case["ordered"] = ordered
    # Some failures only show when the plan runs (not in its schema).
    to_pl_plan(plan, srcs).collect(engine=ORACLE_ENGINE)
    return case


# ---------------------------------------------------------------------------
# Writing, running and comparing.


def write_inputs(case, d):
    d.mkdir(parents=True, exist_ok=True)
    paths = []
    for i, ((df, specs), fmt) in enumerate(zip(case["tables"], case["formats"])):
        if fmt == "parquet":
            p = d / f"t{i}.parquet"
            df.write_parquet(p, row_group_size=max(1, rng_row_group(df)))
        elif fmt == "ipc":
            p = d / f"t{i}.arrow"
            df.write_ipc(p, compat_level=pl.CompatLevel.oldest())
        else:
            p = d / f"t{i}.csv"
            df.write_csv(p)
        paths.append(str(p))
    return paths


def rng_row_group(df):
    """Several row groups for larger tables, so scans see more than one."""
    n = df.height
    return n if n < 3000 else max(1000, n // 3)


def oracle_sources(case, paths):
    """The frames Polars computes on: the tables themselves, or for CSV
    what Polars reads back from the same file."""
    out = []
    for i, ((df, specs), fmt) in enumerate(zip(case["tables"], case["formats"])):
        if fmt == "csv" and paths is not None:
            schema = {k: pl_dtype(v) for k, v in specs.items()}
            out.append(pl.read_csv(paths[i], schema=schema))
        else:
            out.append(df)
    return out


def case_sexp(case, paths):
    ins = []
    for (df, specs), fmt, path in zip(case["tables"], case["formats"], paths):
        fields = [("f", k, v) for k, v in specs.items()]
        ins.append(("in", fmt, path, ("schema",) + tuple(fields)))
    return sexp(("case", ("inputs",) + tuple(ins), case["plan"]))


def driver_path():
    return Path(os.environ.get("FUZZ_DRIVER", ROOT / "build/fuzz/fuzz_driver"))


def run_driver(case_file, out_dir, threads, timeout=120):
    """Run every mode. Returns mode -> ("ok", frame) | ("error", text) |
    ("crash", detail) | ("hang", detail)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env["DATAFRAME_THREADS"] = str(threads)
    remaining = list(MODES)
    results = {}
    while remaining:
        for f in out_dir.glob("*"):
            f.unlink()
        try:
            cmd = [str(driver_path()), str(case_file), str(out_dir)] + remaining
            cap = os.environ.get("FUZZ_MEMORY_MAX", "8G")
            if cap and shutil.which("systemd-run"):
                # One runaway case must not take the machine's memory.
                cmd = ["systemd-run", "--user", "--scope", "-q", "-p",
                       f"MemoryMax={cap}", "-p", "MemorySwapMax=0", "--"] + cmd
            proc = subprocess.run(
                cmd,
                env=env,
                capture_output=True,
                timeout=timeout,
            )
            status, detail = proc.returncode, proc.stderr.decode(errors="replace")[-2000:]
        except subprocess.TimeoutExpired:
            status, detail = "hang", f"timeout after {timeout}s"
        done = []
        for m in remaining:
            arrow = out_dir / f"{m}.arrow"
            err = out_dir / f"{m}.err"
            started = (out_dir / f"{m}.started").exists()
            if arrow.exists():
                try:
                    with pa.memory_map(str(arrow)) as src:
                        table = ipc.open_file(src).read_all()
                    got = pl.from_arrow(wide_decimals(table), rechunk=True)
                    # from_arrow renames an empty column name.
                    got.columns = table.column_names
                    results[m] = ("ok", got)
                except Exception as exc:
                    results[m] = ("error", f"unreadable output: {exc}")
                done.append(m)
            elif err.exists():
                results[m] = ("error", err.read_text(errors="replace"))
                done.append(m)
            elif started:
                kind = "hang" if status == "hang" else "crash"
                results[m] = (kind, f"exit {status}: {detail}")
                done.append(m)
                break
            else:
                break
        if not done:
            for m in remaining:
                results[m] = ("crash", f"exit {status} before any mode: {detail}")
            break
        remaining = [m for m in remaining if m not in results]
    return results


def norm_value(v):
    if isinstance(v, decimal.Decimal):
        return float(v)
    if isinstance(v, list):
        return tuple(norm_value(x) for x in v)
    if isinstance(v, dict):
        return tuple(norm_value(x) for x in v.values())
    return v


def dtype_class(dtype):
    if dtype in (pl.Categorical, pl.String) or isinstance(dtype, pl.Enum):
        return "string"
    if dtype.is_integer():
        return "int"
    if dtype.is_float():
        return "float"
    if isinstance(dtype, pl.Decimal):
        return "decimal"
    if isinstance(dtype, pl.Datetime):
        return "datetime"
    if isinstance(dtype, pl.List):
        return "list[" + dtype_class(dtype.inner) + "]"
    if isinstance(dtype, pl.Array):
        return "array[" + dtype_class(dtype.inner) + "]"
    if isinstance(dtype, pl.Struct):
        return "struct"
    return str(dtype)


def comparable(df):
    """Categoricals as strings; everything else as is."""
    out = []
    for name, dtype in df.schema.items():
        if dtype == pl.Categorical or isinstance(dtype, pl.Enum):
            out.append(pl.col(name).cast(pl.String))
        else:
            out.append(pl.col(name))
    return df.select(out) if out else df


def sort_key(row):
    key = []
    for v in row:
        if v is None:
            key.append((0, 0))
        elif isinstance(v, float):
            if math.isnan(v):
                key.append((2, 0))
            else:
                # What compares equal to zero sorts as zero: rounding noise,
                # and -0.0, which a nested key's text would sort apart.
                key.append((1, 0.0 if abs(v) <= ATOL else float(f"{v:.10g}")))
        elif isinstance(v, bool):
            key.append((1, int(v)))
        elif isinstance(v, (int,)):
            key.append((1, v))
        elif isinstance(v, tuple):
            key.append((3, repr(sort_key(v))))
        else:
            key.append((4, str(v)))
    return key


def column_rtol(dtype):
    """The relative tolerance for a column (Float32 anywhere in it)."""
    return F32_RTOL if "Float32" in str(dtype) else RTOL


def values_equal(a, b, rtol=RTOL):
    if a is None or b is None:
        return a is None and b is None
    if isinstance(a, float) or isinstance(b, float):
        if isinstance(a, bool) or isinstance(b, bool):
            return False
        try:
            fa, fb = float(a), float(b)
        except (TypeError, ValueError):
            return False
        if math.isnan(fa) or math.isnan(fb):
            return math.isnan(fa) and math.isnan(fb)
        if math.isinf(fa) or math.isinf(fb):
            return fa == fb
        return abs(fa - fb) <= ATOL + rtol * max(abs(fa), abs(fb))
    if isinstance(a, tuple) and isinstance(b, tuple):
        return len(a) == len(b) and all(
            values_equal(x, y, rtol) for x, y in zip(a, b)
        )
    if isinstance(a, bool) != isinstance(b, bool):
        return False
    return a == b


def _wide_decimal_type(t):
    """`t` with every 32- or 64-bit decimal, nested ones included, as a
    128-bit decimal of the same precision and scale."""
    if pa.types.is_decimal(t) and t.byte_width < 16:
        return pa.decimal128(t.precision, t.scale)
    if pa.types.is_large_list(t):
        return pa.large_list(pa.field(t.value_field.name, _wide_decimal_type(t.value_type)))
    if pa.types.is_list(t):
        return pa.list_(pa.field(t.value_field.name, _wide_decimal_type(t.value_type)))
    if pa.types.is_fixed_size_list(t):
        return pa.list_(pa.field(t.value_field.name, _wide_decimal_type(t.value_type)), t.list_size)
    if pa.types.is_struct(t):
        return pa.struct([pa.field(f.name, _wide_decimal_type(f.type)) for f in t])
    return t


def wide_decimals(table):
    """The driver's result with narrow decimals widened: Polars 2.0 reads a
    decimal64 inside a list from Arrow as garbage (5.95 comes back as
    46116860184273879045.95), while the 128-bit form reads correctly."""
    schema = pa.schema(
        [pa.field(f.name, _wide_decimal_type(f.type)) for f in table.schema]
    )
    return table if schema == table.schema else table.cast(schema)


# Integer types whose every value a 128-bit integer holds.
NARROW_INTS = (
    pl.Int8, pl.Int16, pl.Int32, pl.Int64, pl.Int128,
    pl.UInt8, pl.UInt16, pl.UInt32, pl.UInt64,
)


def same_column(e, g):
    """Whether two columns hold the same values row for row, decided by
    Polars alone. True only where every cell would also pass values_equal:
    the same type (nulls equal nulls and NaN equals NaN), or two integer
    types holding the same numbers. Anything else, such as a float beside a
    decimal, is left to the cell walk and its tolerances."""
    if e.dtype != g.dtype:
        if not (e.dtype in NARROW_INTS and g.dtype in NARROW_INTS):
            return False
        e, g = e.cast(pl.Int128), g.cast(pl.Int128)
    try:
        return e.equals(g, null_equal=True)
    except Exception:
        return False


def compare(expected, got, ordered, sort_keys=None, noisy_keys=False,
            declared=None):
    """None when equal, else a short description of the first difference.
    `noisy_keys`: the final sort is on a column from noisy_floats, whose
    last bits can reorder rows; compare as a multiset. `declared`: Polars'
    schema for the plan, which decides the type of a result with no rows."""
    names = expected.columns
    if names != got.columns:
        return f"columns differ: expected {names}, got {got.columns}"
    # A frame builds its schema on every request, so it is asked for once: a
    # lookup per column made the checks below quadratic in the width, which
    # took minutes on a crosstab result with thousands of columns.
    e_schema, g_schema = expected.schema, got.schema
    # Arrow has no 128-bit integer: our Int128 results arrive as
    # decimal[38,0], which holds the same values.
    wide = [
        pl.col(n).cast(pl.Int128)
        for n in names
        if e_schema[n] == pl.Int128 and g_schema[n] == pl.Decimal(38, 0)
    ]
    if wide:
        got = got.with_columns(wide)
        g_schema = got.schema
    for name in names:
        ce, cg = dtype_class(e_schema[name]), dtype_class(g_schema[name])
        # Polars types a map_batches result over zero rows as Null whatever
        # its return_dtype; the declared type is kept here.
        if e_schema[name] == pl.Null and expected.height == 0:
            continue
        # Over zero rows some Polars kernels return their input's type
        # instead of the one its schema declares (rolling_rank and
        # rolling_rank_by give the values' type, not UInt32 or Float64);
        # the declared type is the rule.
        if (
            expected.height == 0
            and declared is not None
            and name in declared
            and dtype_class(declared[name]) == cg
        ):
            continue
        if ce != cg and {ce, cg} != {"float", "decimal"}:
            return f"dtype of {name!r}: expected {e_schema[name]}, got {g_schema[name]}"
    if expected.height != got.height:
        return f"height: expected {expected.height}, got {got.height}"
    rtols = [
        max(column_rtol(e_schema[n]), column_rtol(g_schema[n])) for n in names
    ]
    e_frame, g_frame = comparable(expected), comparable(got)
    # Most columns of most results agree exactly, and Polars can say so a
    # whole column at a time. Only the others are walked cell by cell.
    differing = [
        j
        for j, (e, g) in enumerate(
            zip(e_frame.get_columns(), g_frame.get_columns())
        )
        if not same_column(e, g)
    ]
    if not differing:
        # The same rows in the same order: equal under either rule below.
        return None
    if sort_keys and any(dtype_class(e_schema[k]) == "float" for k in sort_keys):
        # Float keys from aggregates may differ in their last bits, which
        # can reorder near-ties; compare as a multiset only.
        sort_keys = None
    if noisy_keys:
        ordered = False
    # A multiset comparison sorts whole rows, so it needs every column. An
    # ordered one pairs rows by position, and a column that agrees exactly
    # cannot hold the first difference, so the walk skips it.
    walked = differing if ordered else list(range(len(names)))
    full = len(walked) == len(names)

    def rows_of(frame):
        if not full:
            frame = frame.select([names[j] for j in walked])
        return [tuple(norm_value(v) for v in r) for r in frame.rows()]

    def whole_row(frame, i):
        return tuple(norm_value(v) for v in frame.row(i))

    e_rows, g_rows = rows_of(e_frame), rows_of(g_frame)
    if sort_keys:
        # A sort with ties: the key columns are in a fixed order even when
        # the tied rows are not.
        place = {j: at for at, j in enumerate(walked)}
        idx = [names.index(k) for k in sort_keys]
        for i, (er, gr) in enumerate(zip(e_rows, g_rows)):
            for j in idx:
                if j not in place:
                    continue
                a, b = er[place[j]], gr[place[j]]
                if not values_equal(a, b, rtols[j]):
                    return f"sort key {names[j]!r} row {i}: expected {a!r}, got {b!r}"
    if not ordered:
        e_rows.sort(key=sort_key)
        g_rows.sort(key=sort_key)
    for i, (er, gr) in enumerate(zip(e_rows, g_rows)):
        for j, a, b in zip(walked, er, gr):
            if not values_equal(a, b, rtols[j]):
                if not full:
                    er, gr = whole_row(e_frame, i), whole_row(g_frame, i)
                return (
                    f"row {i}{'' if ordered else ' (sorted)'} column {names[j]!r}: "
                    f"expected {a!r}, got {b!r}\n  expected row {er!r}\n  got row      {gr!r}"
                )
    return None


def declared_schema(case, srcs, expected):
    """Polars' schema for an empty result's plan, or None."""
    if expected.height != 0:
        return None
    try:
        return to_pl_plan(case["plan"], srcs).collect_schema()
    except Exception:
        return None


def noisy_sort(plan, expected):
    """Whether the plan ends in a sort on a column from noisy_floats."""
    keys = final_sort_keys(plan)
    if not keys:
        return False
    schema = {k: spec_of(v) for k, v in expected.schema.items()}
    noisy = noisy_floats(plan, schema)
    return any(k in noisy for k in keys)


def final_sort_keys(plan):
    if plan[0] == "sort":
        return list(plan[2][1:])
    if plan[0] == "merge_sorted":
        return list(plan[3][1:])
    return None


def allowed_error(text):
    t = text.lower()
    return any(a in t for a in ALLOWED_ERRORS)


def evaluate(case, work, threads_list=(1, 8)):
    """Run one case. Returns a list of failures: (kind, mode, threads,
    detail), and the expected frame (or None if Polars failed)."""
    if work.exists():
        shutil.rmtree(work)
    paths = write_inputs(case, work / "in")
    srcs = oracle_sources(case, paths)
    expected_error = None
    try:
        expected = to_pl_plan(case["plan"], srcs).collect(engine=ORACLE_ENGINE)
    except ORACLE_FAILURES as exc:
        if VALIDATION_ERROR not in str(exc):
            return [("oracle-error", "-", 0, str(exc)[:300])], None
        # A join's validate found repeated keys: every mode must raise it.
        expected, expected_error = None, str(exc)
    case_file = work / "case.sexp"
    case_file.write_text(case_sexp(case, paths))
    failures = []
    for threads in threads_list:
        results = run_driver(case_file, work / f"out{threads}", threads)
        for mode in MODES:
            kind, payload = results.get(mode, ("crash", "no result"))
            if expected_error is not None:
                if kind == "ok":
                    failures.append(("mismatch", mode, threads, "no validate error: " + expected_error[:200]))
                elif kind != "error" or VALIDATION_ERROR not in payload:
                    failures.append((kind, mode, threads, payload.strip()[:500]))
                continue
            if kind == "ok":
                diff = compare(
                    expected,
                    payload,
                    case["ordered"],
                    final_sort_keys(case["plan"]),
                    noisy_sort(case["plan"], expected),
                    declared_schema(case, srcs, expected),
                )
                if diff:
                    failures.append(("mismatch", mode, threads, diff))
            elif kind == "error":
                # Polars' lazy engine skips a join's validate check when an
                # input turns out empty (its eager join checks); here the
                # check always runs.
                if VALIDATION_ERROR in payload and expected.height == 0:
                    continue
                # Polars pushes a filter above a validated join into its
                # inputs before the check; the eager and unoptimized modes
                # here check the inputs as written. Their validation error
                # is allowed when the optimized mode matched.
                if (
                    VALIDATION_ERROR in payload
                    and mode in ("eager", "lazy_noopt")
                    and results.get("lazy", ("", ""))[0] == "ok"
                ):
                    continue
                if not allowed_error(payload):
                    failures.append(("error", mode, threads, payload.strip()[:500]))
            else:
                failures.append((kind, mode, threads, payload[-500:]))
    return failures, expected


def signature(case, failures):
    """What must stay true while shrinking: the same failures in the same
    modes and thread counts. A mismatch is named by what differs (rows,
    height, dtype, ...) and by how the failing output column is computed,
    so shrinking cannot wander to a different bug."""
    sig = set()
    for k, mode, threads, d in failures:
        if k == "error":
            what = first_line(d)
        elif k == "mismatch":
            what = mismatch_what(case["plan"], d)
        else:
            what = ""
        sig.add((k, what, mode, threads))
    return frozenset(sig)


def mismatch_what(plan, detail):
    """The kind of difference and the failing column's definition."""
    m = re.match(r"(row \d+(?: \(sorted\))? column|sort key|dtype of) '([^']*)'", detail)
    if not m:
        return detail.split(":")[0]
    kind = "row" if m.group(1).startswith("row") else m.group(1)
    return f"{kind} {column_definition(plan, m.group(2))}"


def column_definition(plan, name):
    """The top of the expression that makes column `name` (an aggregate's
    kind, with ddof for std/var), or "column" for a source column."""
    found = []

    def walk(node):
        if not isinstance(node, tuple):
            return
        if len(node) == 3 and node[0] == "alias" and node[2] == name:
            found.append(node[1])
        for k in node[1:]:
            walk(k)

    walk(plan)
    if not found and name.endswith("_right"):
        return column_definition(plan, name[: -len("_right")])
    if not found:
        return "column"
    e = found[-1]
    if not isinstance(e, tuple) or not e:
        return "literal"
    if e[0] in ("std", "var"):
        return f"{e[0]}(ddof={e[2]})"
    if e[0] == "over" and isinstance(e[1], tuple) and e[1]:
        return f"over({e[1][0]})"
    return e[0]


def first_line(text):
    line = text.strip().splitlines()[0] if text.strip() else ""
    # Drop numbers so shrinking can change them.
    return "".join(c for c in line if not c.isdigit())[:120]


def matches(sig, case, failures):
    return bool(failures) and signature(case, failures) == sig


# ---------------------------------------------------------------------------
# Shrinking.


def plan_children(p):
    """Positions of child plans in a plan node."""
    op = p[0]
    if op == "src":
        return []
    if op == "concat":
        return list(range(2, len(p)))
    if op in ("join", "cross", "join_where", "merge_sorted", "update", "extend"):
        return [1, 2]
    return [1]


def plan_variants(p):
    """Smaller plans: an operation dropped, a list entry dropped, an
    expression simplified."""
    op = p[0]
    kids = plan_children(p)
    for k in kids:
        yield p[k]
    for k in kids:
        for v in plan_variants(p[k]):
            yield p[:k] + (v,) + p[k + 1 :]
    for pos in range(1, len(p)):
        item = p[pos]
        if pos in kids:
            continue
        if isinstance(item, tuple) and item and item[0] == "list" and len(item) > 2:
            for j in range(1, len(item)):
                shorter = item[:j] + item[j + 1 :]
                # Join key lists must stay paired.
                if op == "join" and pos in (3, 4):
                    other = 7 - pos
                    o = p[other]
                    shorter_o = o[:j] + o[j + 1 :]
                    q = list(p)
                    q[pos] = shorter
                    q[other] = shorter_o
                    yield tuple(q)
                else:
                    yield p[:pos] + (shorter,) + p[pos + 1 :]
        if isinstance(item, tuple) and item and item[0] != "list":
            for v in expr_variants(item):
                yield p[:pos] + (v,) + p[pos + 1 :]
        if isinstance(item, tuple) and item and item[0] == "list":
            for j in range(1, len(item)):
                if isinstance(item[j], tuple):
                    for v in expr_variants(item[j]):
                        yield p[:pos] + (item[:j] + (v,) + item[j + 1 :],) + p[pos + 1 :]
    if op == "join" and p[5] != "inner":
        yield p[:5] + ("inner",) + p[6:]
    if op == "join" and len(p) > 7 and p[7] != "m:m":
        yield p[:7] + ("m:m",)
    if op in ("group_by",) and p[3]:
        yield p[:3] + (False,) + p[4:]


def expr_variants(e):
    if not isinstance(e, tuple) or not e or e[0] in ("col", "lit", "null", "len", "list"):
        return
    if e[0] == "alias":
        for v in expr_variants(e[1]):
            yield ("alias", v, e[2])
        return
    for k in range(1, len(e)):
        if isinstance(e[k], tuple) and e[k] and e[k][0] not in ("list",):
            yield e[k]
    for k in range(1, len(e)):
        if isinstance(e[k], tuple):
            for v in expr_variants(e[k]):
                yield e[:k] + (v,) + e[k + 1 :]


def with_tables(case, tables):
    c = dict(case)
    c["tables"] = tables
    return c


def table_variants(case):
    """Fewer rows or columns in one input table."""
    for i, (df, specs) in enumerate(case["tables"]):
        n = df.height
        if n > 1:
            for lo, hi in ((0, n // 2), (n // 2, n), (0, n - n // 4), (n // 4, n)):
                if hi - lo < n:
                    t = list(case["tables"])
                    t[i] = (df.slice(lo, hi - lo), specs)
                    yield with_tables(case, t)
        if 1 <= n <= 24:
            for r in range(n):
                t = list(case["tables"])
                t[i] = (pl.concat([df.slice(0, r), df.slice(r + 1)]), specs)
                yield with_tables(case, t)
        if len(specs) > 1:
            for name in list(specs):
                t = list(case["tables"])
                s2 = {k: v for k, v in specs.items() if k != name}
                t[i] = (df.drop(name), s2)
                yield with_tables(case, t)
        if case["formats"][i] != "parquet" and (case["formats"][i] != "csv" or csv_ok(specs)):
            c = dict(case)
            c["formats"] = list(case["formats"])
            c["formats"][i] = "parquet"
            yield c


def still_valid(case):
    try:
        srcs = oracle_sources(case, None)
        to_pl_plan(case["plan"], srcs).collect_schema()
        return True
    except Exception:
        return False


def recompute_ordered(case):
    """Order flags of a shrunk plan: conservative, recomputed from scratch."""
    return plan_ordered(case["plan"], case)


def plan_ordered(p, case):
    op = p[0]
    if op == "src":
        return True
    if op in ("join", "cross", "join_where", "rolling", "dynamic"):
        return False
    if op == "concat":
        return all(plan_ordered(k, case) for k in p[2:])
    inner = plan_ordered(p[1], case)
    if op == "group_by":
        return inner and p[3]
    if op == "sort":
        srcs = oracle_sources(case, None)
        names = list(to_pl_plan(p[1], srcs).collect_schema())
        return set(p[2][1:]) == set(names) or (inner and p[5])
    if op == "unique":
        return inner and p[4]
    if op == "select":
        aggs = all(is_scalar_agg(e) for e in p[2][1:])
        return True if aggs else inner
    return inner


def is_scalar_agg(e):
    if not isinstance(e, tuple):
        return False
    if e[0] == "alias":
        return is_scalar_agg(e[1])
    return e[0] in ("sum", "mean", "min", "max", "median", "count", "null_count",
                    "n_unique", "first", "last", "std", "var", "elen", "any",
                    "all", "arg_min", "arg_max", "len", "quantile",
                    "bitwise_and", "bitwise_or", "bitwise_xor", "nan_max",
                    "nan_min", "entropy", "hash_distinct",
                    "approx_quantile_within")


def is_list_agg(e):
    """Whether a group_by aggregation is unreduced, giving a list per group."""
    if isinstance(e, tuple) and e and e[0] == "alias":
        e = e[1]
    return isinstance(e, tuple) and bool(e) and e[0] in (
        "col", "cum_sum", "cum_max", "shift", "diff"
    )


def order_safe(case):
    """A shrunk plan must not use order-dependent steps on unordered input."""
    return check_order(case["plan"], case)


def check_order(p, case):
    op = p[0]
    if op == "src":
        return True
    for k in plan_children(p):
        if not check_order(p[k], case):
            return False
    if op in ("rolling", "dynamic") and not (
        p[1][0] == "sort" and list(p[1][2][1:]) == [p[2]]
    ):
        # Both engines need the index sorted; Polars may give windows of
        # unsorted input without an error.
        return False
    if op in ("head", "tail", "slice", "with_row_index"):
        return plan_ordered(p[1], case)
    if op == "unique" and (len(p[2]) > 1 or p[3] in ("first", "last")):
        return plan_ordered(p[1], case)
    if op == "pivot" and (p[5] in ("first", "last") or not p[6]):
        # The cells' first/last rows, and the new columns' order unless
        # sorted, follow the input order.
        return plan_ordered(p[1], case)
    if op in ("group_by", "with_columns", "select", "filter", "rolling", "dynamic"):
        if uses_order(p) and not plan_ordered(p[1], case):
            return False
    if op == "group_by" and not plan_ordered(p[1], case):
        # An unreduced aggregation lists each group's values in row order.
        if any(is_list_agg(e) for e in p[4][1:]):
            return False
    return True


def uses_order(node):
    if isinstance(node, tuple) and node:
        if node[0] in ("first", "last", "arg_min", "arg_max", "cum_sum", "cum_max",
                       "cum_min", "cum_count", "shift", "diff", "interpolate",
                       "rle_id", "peak_max", "peak_min", "shuffle_sorted",
                       "rolling_agg", "rolling_quantile", "rolling_median",
                       "rolling_moment", "rolling_rank", "rolling_pair",
                       "rolling_map",
                       "rolling_window", "ewm"):
            return True
        if node[0] == "pivot" and node[5] in ("first", "last"):
            return True
        return any(uses_order(k) for k in node[1:] if isinstance(k, tuple))
    return False


def shrink(case, sig, work, budget=400):
    """Greedy shrinking: take the first smaller variant that still fails."""
    tries = 0
    improved = True
    while improved and tries < budget:
        improved = False
        candidates = []
        for v in plan_variants(case["plan"]):
            c = dict(case)
            c["plan"] = v
            candidates.append(c)
        candidates += list(table_variants(case))
        for c in candidates:
            if tries >= budget:
                break
            if not still_valid(c):
                continue
            c["ordered"] = recompute_ordered(c)
            if not order_safe(c):
                continue
            tries += 1
            failures, _ = evaluate(c, work)
            if matches(sig, c, failures):
                case = c
                improved = True
                break
    return case


# ---------------------------------------------------------------------------
# Saving and replaying cases.


def save_case(case, failures, expected, d):
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True)
    for i, (df, specs) in enumerate(case["tables"]):
        df.write_parquet(d / f"table{i}.parquet")
    meta = {
        "formats": case["formats"],
        "specs": [specs for _, specs in case["tables"]],
        "plan": case["plan"],
        "ordered": case["ordered"],
    }
    (d / "case.json").write_text(json.dumps(meta, indent=1))
    lines = [f"plan: {case['plan']!r}", f"ordered: {case['ordered']}", ""]
    for i, ((df, specs), fmt) in enumerate(zip(case["tables"], case["formats"])):
        lines.append(f"table {i} ({fmt}): {specs}")
        lines.append(str(df))
    lines.append("")
    for k, m, t, detail in failures:
        lines.append(f"{k} [{m}, threads={t}]: {detail}")
    if expected is not None:
        lines += ["", "expected (Polars):", str(expected)]
    (d / "report.txt").write_text("\n".join(lines))


def tuplify(x):
    if isinstance(x, list):
        return tuple(tuplify(v) for v in x)
    return x


def load_case(d):
    meta = json.loads((d / "case.json").read_text())
    tables = []
    for i, specs in enumerate(meta["specs"]):
        df = pl.read_parquet(d / f"table{i}.parquet")
        df = df.cast({k: pl_dtype(v) for k, v in specs.items()})
        tables.append((df, specs))
    return {
        "tables": tables,
        "formats": meta["formats"],
        "plan": tuplify(meta["plan"]),
        "ordered": meta["ordered"],
    }


# ---------------------------------------------------------------------------
# Main loop.


def bucket(failures):
    """A coarse grouping key for the summary."""
    k, m, t, d = failures[0]
    if k == "error":
        return f"error: {first_line(d)}"
    if k == "mismatch":
        return "mismatch: " + first_line(d).split(":")[0]
    return k


def process(job):
    """Generate, check and (when it fails) shrink one case. Runs in a
    worker process with its own work directory."""
    n, seed, args = job
    out = Path(args.out)
    work = out / f"work{os.getpid()}"
    # The case in hand, so a run that dies or stalls names it.
    (out / f"current{os.getpid()}.txt").write_text(f"case {n} seed {seed}\n")
    crng = random.Random(seed)
    try:
        case = gen_case(crng)
    except (AttributeError, IndexError, KeyError, NameError):
        # The generator's own bug, not a plan Polars refuses.
        raise
    except ORACLE_FAILURES:
        return n, seed, "skipped", None
    failures, expected = evaluate(case, work, args.threads)
    if failures and failures[0][0] == "oracle-error":
        return n, seed, "oracle-error", None
    if not failures:
        return n, seed, "pass", None
    return n, seed, "fail", (case, failures, expected)


def shrink_and_save(case, failures, expected, seed, args):
    out = Path(args.out)
    work = out / f"work{os.getpid()}"
    sig = signature(case, failures)
    small = shrink(case, sig, work, args.shrink_budget) if args.shrink else case
    small_failures, small_expected = evaluate(small, work, args.threads)
    if not small_failures:
        small, small_failures, small_expected = case, failures, expected
    d = out / "failures" / f"seed{seed}"
    save_case(small, small_failures, small_expected, d)
    if small is not case:
        # The case as found, so a shrunk case can be checked against it.
        save_case(case, failures, expected, d / "unshrunk")
    return bucket(small_failures)


def shrink_job(job):
    case, failures, expected, seed, args = job
    try:
        return seed, shrink_and_save(case, failures, expected, seed, args)
    except ORACLE_FAILURES as exc:
        return seed, f"shrink failed: {exc}"


def run(args):
    import multiprocessing as mp

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)
    if args.seeds:
        jobs = [(n, seed, args) for n, seed in enumerate(args.seeds)]
    else:
        jobs = [(n, rng.randrange(1 << 30), args) for n in range(args.cases)]
    stats = {"cases": 0, "pass": 0, "fail": 0, "oracle-error": 0, "skipped": 0}
    buckets = {}
    saved = {}
    log = open(out / "log.txt", "a")
    t0 = time.time()
    pool = mp.get_context("fork").Pool(args.jobs) if args.jobs > 1 else None
    # One job runs in this process: a worker that dies (out of memory, say)
    # would leave a pool waiting on its case forever.
    results = pool.imap_unordered(process, jobs) if pool else map(process, jobs)
    try:
        for n, seed, status, payload in results:
            stats[status] += 1
            stats["cases"] += 1
            if status != "fail":
                continue
            case, failures, expected = payload
            b = bucket(failures)
            buckets[b] = buckets.get(b, 0) + 1
            print(f"[{n}] seed {seed}: {b}", flush=True)
            log.write(f"[{n}] seed {seed}: {b}\n")
            log.flush()
            if buckets[b] <= args.max_per_bucket:
                # Shrink now, so a run that stops early keeps what it found.
                seed, small = shrink_job((case, failures, expected, seed, args))
                saved[f"seed{seed}"] = small
                print(f"saved seed{seed}: {small}", flush=True)
                log.write(f"saved seed{seed}: {small}\n")
                log.flush()
    finally:
        if pool:
            pool.terminate()
    for d in out.glob("work*"):
        shutil.rmtree(d, ignore_errors=True)
    for f in out.glob("current*.txt"):
        f.unlink()
    summary = {
        "stats": stats,
        "buckets": buckets,
        "saved": saved,
        "seconds": round(time.time() - t0),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


def replay(args):
    d = Path(args.case)
    case = load_case(d)
    failures, expected = evaluate(case, Path(args.out) / "replay", args.threads)
    print(f"plan: {case['plan']!r}")
    print("expected (Polars):")
    print(expected)
    if not failures:
        print("PASS: every mode matches")
        return 0
    for k, m, t, detail in failures:
        print(f"{k} [{m}, threads={t}]: {detail}")
    return 1


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd")
    r = sub.add_parser("run", help="generate and check random cases (default)")
    r.add_argument("--cases", type=int, default=200)
    r.add_argument("--seed", type=int, default=1)
    r.add_argument("--out", default=str(ROOT / "build/fuzz"))
    r.add_argument("--threads", type=int, nargs="+", default=[1, 8])
    r.add_argument("--seeds", type=int, nargs="+", help="check these case seeds (from a log) instead of new ones")
    r.add_argument("--jobs", type=int, default=1, help="cases checked at once (each runs the driver)")
    r.add_argument("--no-shrink", dest="shrink", action="store_false")
    r.add_argument("--shrink-budget", type=int, default=300)
    r.add_argument("--max-per-bucket", type=int, default=3, help="shrink and save at most this many failures per bucket")
    p = sub.add_parser("replay", help="rerun a saved case")
    p.add_argument("case")
    p.add_argument("--out", default=str(ROOT / "build/fuzz"))
    p.add_argument("--threads", type=int, nargs="+", default=[1, 8])
    argv = sys.argv[1:]
    if not argv or argv[0] not in ("run", "replay", "-h", "--help"):
        argv = ["run"] + argv
    args = ap.parse_args(argv)
    if args.cmd == "replay":
        sys.exit(replay(args))
    run(args)


if __name__ == "__main__":
    main()
