# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""F37b: the DuckDB 1.5.6 results of ExecutesBooleanLiterals in flight_sql_tpch_test.cpp.

Run: python -I f37b_boolean_literals_duckdb.py [FIXTURE_DIR] (default: this directory). Prints the
`exact_case` entry (gqe-cli's arrow pretty table) of every case, as f37_any_value_windows_duckdb.py
does.

Prod-DS query_62 on build-089 (tgt085): "Visiting a generic literal_expression<T> is not
implemented". DataFusion decorrelates a scalar COUNT subquery into a LEFT join whose right side
projects `Boolean(true) AS __always_true` (the count bug: `CASE WHEN __always_true IS NULL THEN 0
ELSE cnt END`), and the server could not serialize the BOOLEAN literal for the task manager. The
cases: query_62's shape (a correlated COUNT > 0 under DISTINCT and windows over (), as F37), the
same filter alone, the count as an output (0 for a region without a match: the IS NULL branch),
and TRUE and FALSE projected.
"""

import decimal
import os
import sys

import duckdb

CASES = [
    # query_62's shape: DISTINCT over MAX and ANY_VALUE OVER (), a correlated COUNT > 0 that removes
    # Manufacturer#2 (no SM BOX above size 45); the ANY_VALUE argument has one value (LG BOX)
    ("b_q62", "SELECT DISTINCT (p_mfgr), max(p_brand) OVER () AS max_brand, any_value(p_container) "
     "OVER () AS any_container FROM part AS p1 WHERE p_size <= 4 AND p_container = 'LG BOX' AND "
     "(SELECT count(*) AS c FROM part AS p2 WHERE p2.p_mfgr = p1.p_mfgr AND p2.p_container = "
     "'SM BOX' AND p2.p_size > 45) > 0 ORDER BY p_mfgr"),
    # the correlated COUNT > 0 alone
    ("b_filter", "SELECT n_name FROM nation AS n1 WHERE (SELECT count(*) AS c FROM nation AS n2 "
     "WHERE n2.n_regionkey = n1.n_regionkey AND n2.n_name < 'C') > 0 ORDER BY n_name"),
    # the count as an output: 0 where no nation matches (the IS NULL branch)
    ("b_count", "SELECT r_name, (SELECT count(*) AS c FROM nation AS n WHERE n.n_regionkey = "
     "r.r_regionkey AND n.n_name < 'C') AS c FROM region AS r ORDER BY r_name"),
    # TRUE and FALSE projected
    ("b_project", "SELECT n_name, true AS t, false AS f FROM nation WHERE n_nationkey < 3 ORDER BY "
     "n_name"),
]


def text(v):
    """arrow-rs's display of a value; NULL prints as an empty cell."""
    if v is None:
        return ""
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, decimal.Decimal):
        v = float(v)
    if isinstance(v, float):
        return repr(v)
    return str(v)


def pretty(columns, rows):
    """gqe-cli's result banner and arrow pretty table (no table for zero rows)."""
    if not rows:
        return [f"Results ({len(rows)} rows):"]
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
    for table in ["nation", "region", "part"]:
        con.execute(f"CREATE VIEW {table} AS SELECT * FROM read_parquet('{fixture}/{table}/*.parquet')")
    # b_q62's premises: the subquery removes a row, and the ANY_VALUE argument has one value.
    assert con.execute("SELECT count(*), count(DISTINCT p_container) FROM part WHERE p_size <= 4 "
                       "AND p_container = 'LG BOX'").fetchall() == [(3, 1)]
    for name, sql in CASES:
        result = con.execute(sql)
        columns = [d[0] for d in result.description]
        rows = result.fetchall()
        assert con.execute(sql).fetchall() == rows, name
        table = pretty(columns, rows)
        print(f"    // {name}")
        print(cpp_string(sql, "    {", "     ") + ",")
        if len(table) == 1:
            print(f'     "{table[0]}\\n"}},')
            continue
        print("\n".join(f'     "{line}\\n"' for line in table[:-1]))
        print(f'     "{table[-1]}\\n"}},')


if __name__ == "__main__":
    main()
