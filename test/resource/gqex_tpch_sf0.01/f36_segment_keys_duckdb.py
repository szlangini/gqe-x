# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""F36: the DuckDB 1.5.6 results of ExecutesSegmentKeys in flight_sql_tpch_test.cpp.

Run: python -I f36_segment_keys_duckdb.py [FIXTURE_DIR] (default: this directory). Prints the
`exact_case` entry (gqe-cli's arrow pretty table) of every case, as f35_rank_semi_anti_duckdb.py
does.

Prod-DS query_81's key `CAST(CAST(SUM(x) AS DOUBLE) / CAST(L AS DOUBLE) AS INT)` over a rule-L1
DECIMAL (F22 manifest: o_totalprice), grouped by. DuckDB rounds the DOUBLE quotient to INT half to
even; gqe-cli computes it from the exact sum K of the cents (rounding K / (100 L) half to even).
The script checks DuckDB's keys against that rounding of the exact sums and asserts that
truncation and rounding half away from zero give other results: the q81 case lists segments
whose keys truncation changes, and the L = 1 case lists the 16 keys at sorted positions 516 to
531 (ORDER BY seg LIMIT 16 OFFSET 516), among them exact ties (K % 100 = 50) with an even and an
odd quotient (F36 r3: the keys are listed, no longer summed over a full fetch).
"""

import decimal
import os
import sys
from fractions import Fraction

import duckdb


def segments(l):
    return (f"SELECT CAST(CAST(rev AS DOUBLE) / CAST({l} AS DOUBLE) AS INT) AS seg FROM (SELECT "
            f"o_custkey, sum(o_totalprice) AS rev FROM orders GROUP BY o_custkey) AS r")


# (name, SQL, L)
CASES = [
    ("f36_q81", f"SELECT seg, count(*) AS n, seg * 50 AS base FROM ({segments(50)}) AS s GROUP BY "
     "seg ORDER BY seg LIMIT 12", 50),
    # F36 r3: the keys at sorted positions 516 to 531, among them two exact ties (an odd and an
    # even quotient); a SUM of the keys is no longer admitted
    ("f36_ties", f"SELECT seg, count(*) AS n FROM ({segments(1)}) AS s GROUP BY seg ORDER BY seg "
     "LIMIT 16 OFFSET 516", 1),
    # F36 r2: the key grouped directly (no projection below the aggregate), descending
    ("f36_direct", "SELECT CAST(CAST(rev AS DOUBLE) / CAST(50 AS DOUBLE) AS INT) AS seg, count(*) "
     "AS n FROM (SELECT o_custkey, sum(o_totalprice) AS rev FROM orders GROUP BY o_custkey) AS r "
     "GROUP BY CAST(CAST(rev AS DOUBLE) / CAST(50 AS DOUBLE) AS INT) ORDER BY seg DESC LIMIT 12",
     50),
]

# F36 r2: RejectsSegmentKeysOutsideTheShape's INT32 product overflow (DuckDB multiplies the INT key
# by an INT32 literal in INT32 and fails).
OVERFLOW = (f"SELECT seg, count(*) AS n, seg * 2000000 AS base FROM ({segments(1)}) AS s GROUP BY "
            "seg")


def text(v):
    """arrow-rs's display of a value; NULL prints as an empty cell."""
    if v is None:
        return ""
    if isinstance(v, decimal.Decimal):
        v = float(v)
    if isinstance(v, float):
        return repr(v)
    return str(v)


def pretty(columns, rows):
    """gqe-cli's result banner and arrow pretty table."""
    cells = [[text(v) for v in row] for row in rows]
    widths = [max([len(c)] + [len(r[i]) for r in cells]) for i, c in enumerate(columns)]
    line = "+" + "+".join("-" * (w + 2) for w in widths) + "+"
    out = [f"Results ({len(rows)} rows):", line,
           "|" + "|".join(f" {c.ljust(w)} " for c, w in zip(columns, widths)) + "|", line]
    out += ["|" + "|".join(f" {v.ljust(w)} " for v, w in zip(r, widths)) + "|" for r in cells]
    out.append(line)
    return out


def cpp_string(sql, first, rest):
    """`sql` as adjacent C++ string literals of at most 100 columns, split after spaces."""
    lines, current, indent = [], "", first
    for word in sql.split(" "):
        piece = word if not current else current + " " + word
        if current and len(indent) + len(piece) + 3 > 100:
            lines.append(indent + '"' + current + ' "')
            current, indent = word, rest
        else:
            current = piece
    lines.append(indent + '"' + current + '"')
    return "\n".join(lines)


def rounded(k, d, mode):
    """K / D rounded: 'even' (half to even), 'away' (half away from zero), 'trunc'."""
    t = Fraction(k, d)
    if mode == "trunc":
        return int(t)
    q, r = divmod(t, 1)  # floor
    if r > Fraction(1, 2) or (r == Fraction(1, 2) and (mode == "away" and t > 0 or
                                                        mode == "even" and q % 2 == 1)):
        return int(q) + 1
    return int(q)


def keys(con, l, mode):
    """The keys per customer from the exact sums of the cents, rounded by `mode`."""
    sums = con.execute("SELECT o_custkey, CAST(sum(o_totalprice) * 100 AS HUGEINT) FROM orders "
                       "GROUP BY o_custkey").fetchall()
    return {c: rounded(k, 100 * l, mode) for c, k in sums}


def main():
    fixture = sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(os.path.abspath(__file__))
    con = duckdb.connect()
    for table in ["orders"]:
        con.execute(f"CREATE VIEW {table} AS SELECT * FROM read_parquet('{fixture}/{table}/*.parquet')")
    for name, sql, l in CASES:
        # DuckDB's keys are the half-to-even rounding of the exact quotients.
        duck = dict(con.execute(f"SELECT o_custkey, CAST(CAST(rev AS DOUBLE) / CAST({l} AS DOUBLE) "
                                f"AS INT) FROM (SELECT o_custkey, sum(o_totalprice) AS rev FROM "
                                f"orders GROUP BY o_custkey)").fetchall())
        even = keys(con, l, "even")
        assert duck == even, name
        others = {m: keys(con, l, m) for m in ["trunc", "away"]}
        result = con.execute(sql)
        columns = [d[0] for d in result.description]
        rows = result.fetchall()
        note = ""
        if name in ("f36_q81", "f36_direct"):
            listed = {r[0] for r in rows}
            changed = sum(1 for c, k in even.items() if k in listed and others["trunc"][c] != k)
            assert changed > 0, name
            note = f": truncation changes the key of {changed} listed customers"
        else:
            sums = con.execute("SELECT o_custkey, CAST(sum(o_totalprice) * 100 AS HUGEINT) FROM "
                               "orders GROUP BY o_custkey").fetchall()
            listed = {r[0] for r in rows}
            ties = [(c, k) for c, k in sums if k % 100 == 50 and even[c] in listed]
            parities = {(k // 100) % 2 for _, k in ties}
            assert parities == {0, 1}, (name, len(ties), parities)
            for m, keyed in others.items():
                assert any(keyed[c] != even[c] for c, _ in ties), m
            note = f": {len(ties)} exact ties, even and odd quotients"
        table = pretty(columns, rows)
        print(f"    // {name}{note}")
        print(cpp_string(sql, "    {", "     ") + ",")
        print("\n".join(f'     "{line}\\n"' for line in table[:-1]))
        print(f'     "{table[-1]}\\n"}},')
    try:
        con.execute(OVERFLOW).fetchall()
        raise AssertionError("no INT32 overflow")
    except duckdb.OutOfRangeException as error:
        assert "Overflow in multiplication of INT32" in str(error), error


if __name__ == "__main__":
    main()
