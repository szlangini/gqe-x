# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""review-gcf-f32 r2: the DuckDB 1.5.6 results of KeepsWrittenNullPlacement in
flight_sql_tpch_test.cpp.

Run: python -I r2_null_placement_duckdb.py [FIXTURE_DIR] (default: this directory). Prints the
`exact_case` entry (gqe-cli's arrow pretty table) of every case, as
f32_exact_sort_sums_duckdb.py does.

cuDF's null order says whether a NULL compares below (BEFORE) or above (AFTER) every value, and a
DESCENDING key reverses the comparison. GQE's Substrait parser passed the SQL placement (NULLS
FIRST as BEFORE) for every direction, so a written DESC NULLS LAST sorted NULLs first and DESC
NULLS FIRST last (Codex review-gcf-f32 r1). The cases sort NULL keys (nations of region 2 without
their region) in every direction and placement, with and without LIMIT (one key with LIMIT is
GQE's top-k), with DuckDB's default (DESC sorts NULLs last), and Codex's F32 case: exact sums
that tie (S - S = 0 for every nation) ordered next by a SUM DESC NULLS LAST with NULL sums
(nations 4 and 10 without customers).
"""

import decimal
import os
import sys

import duckdb

NULL_KEYS = ("(SELECT n.n_name, r.r_regionkey AS k FROM nation AS n LEFT JOIN (SELECT r_regionkey "
             "FROM region WHERE r_regionkey <> 2) AS r ON r.r_regionkey = n.n_regionkey) AS t")

CASES = [
    ("null_desc_nulls_last", f"SELECT t.n_name, t.k FROM {NULL_KEYS} ORDER BY t.k DESC NULLS LAST, "
     "t.n_name LIMIT 12"),
    ("null_desc_nulls_first", f"SELECT t.n_name, t.k FROM {NULL_KEYS} ORDER BY t.k DESC NULLS "
     "FIRST, t.n_name LIMIT 8"),
    ("null_desc_default", f"SELECT t.n_name, t.k FROM {NULL_KEYS} ORDER BY t.k DESC, t.n_name "
     "DESC"),
    ("null_asc_nulls_first", f"SELECT t.n_name, t.k FROM {NULL_KEYS} ORDER BY t.k ASC NULLS FIRST, "
     "t.n_name DESC LIMIT 8"),
    ("null_asc_nulls_last", f"SELECT t.n_name, t.k FROM {NULL_KEYS} ORDER BY t.k ASC NULLS LAST, "
     "t.n_name"),
    ("null_top_k_desc_nulls_last", f"SELECT t.k FROM {NULL_KEYS} ORDER BY t.k DESC NULLS LAST "
     "LIMIT 6"),
    ("null_top_k_desc_nulls_first", f"SELECT t.k FROM {NULL_KEYS} ORDER BY t.k DESC NULLS FIRST "
     "LIMIT 6"),
    ("null_top_k_asc_nulls_first", f"SELECT t.k FROM {NULL_KEYS} ORDER BY t.k NULLS FIRST LIMIT 6"),
    ("f32_tie_then_sum_desc_nulls_last",
     "WITH a AS (SELECT c_nationkey AS an, SUM(c_acctbal) AS s1 FROM customer WHERE c_nationkey "
     "NOT IN (4, 10) GROUP BY c_nationkey), b AS (SELECT c_nationkey AS bn, SUM(c_acctbal) AS s2 "
     "FROM customer WHERE c_nationkey NOT IN (4, 10) GROUP BY c_nationkey) SELECT n_nationkey, s1, "
     "COALESCE(s1, 0) - COALESCE(s2, 0) AS net FROM nation LEFT JOIN a ON an = n_nationkey LEFT "
     "JOIN b ON bn = n_nationkey ORDER BY net DESC, s1 DESC NULLS LAST, n_nationkey"),
    ("f32_tie_then_sum_desc_nulls_first",
     "WITH a AS (SELECT c_nationkey AS an, SUM(c_acctbal) AS s1 FROM customer WHERE c_nationkey "
     "NOT IN (4, 10) GROUP BY c_nationkey), b AS (SELECT c_nationkey AS bn, SUM(c_acctbal) AS s2 "
     "FROM customer WHERE c_nationkey NOT IN (4, 10) GROUP BY c_nationkey) SELECT n_nationkey, s1, "
     "COALESCE(s1, 0) - COALESCE(s2, 0) AS net FROM nation LEFT JOIN a ON an = n_nationkey LEFT "
     "JOIN b ON bn = n_nationkey ORDER BY net DESC, s1 DESC NULLS FIRST, n_nationkey LIMIT 4"),
]


def text(v):
    """arrow-rs's display of a value; NULL prints as an empty cell. A DECIMAL prints as the DOUBLE
    that gqe-cli outputs, RN(K / 100)."""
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


def main():
    fixture = sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(os.path.abspath(__file__))
    con = duckdb.connect()
    for table in ["nation", "region", "customer", "orders", "part", "supplier"]:
        con.execute(f"CREATE VIEW {table} AS SELECT * FROM read_parquet('{fixture}/{table}/*.parquet')")
    for name, sql in CASES:
        result = con.execute(sql)
        columns = [d[0] for d in result.description]
        rows = result.fetchall()
        # Every case has NULL keys among its rows or right after its LIMIT.
        table = pretty(columns, rows)
        print(f"    // {name}")
        print(cpp_string(sql, "    {", "     ") + ",")
        print("\n".join(f'     "{line}\\n"' for line in table[:-1]))
        print(f'     "{table[-1]}\\n"}},')


if __name__ == "__main__":
    main()
