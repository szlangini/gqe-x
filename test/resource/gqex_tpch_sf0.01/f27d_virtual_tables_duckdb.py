# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""F27d: the DuckDB 1.5.6 results of ExecutesVirtualTables in flight_sql_tpch_test.cpp.

Run: python -I f27d_virtual_tables_duckdb.py [FIXTURE_DIR] (default: this directory). Prints the
`exact_case` entry (gqe-cli's arrow pretty table) of every case, as
f27_recursive_cte_duckdb.py does.

Literal rows, which gqe-cli sends as a Substrait VirtualTable (SNB bi-15 and bi-20: `srcs (f) AS
(SELECT 15393162811012::BIGINT)`, `SELECT 1 WHERE EXISTS (...)`): a FROM-less SELECT, a VALUES list
with a NULL and with a DATE, a FROM-less CTE joined to a table, the one-row input of an EXISTS on
both sides of the semi join, a UNION ALL of FROM-less SELECTs, and the FROM-less static term of a
recursive CTE. Every case has one row or sorts on a unique key.
"""

import os
import sys

import duckdb

CASES = [
    ("f27d_select_literals", "SELECT 1 AS a, CAST(15393162811012 AS BIGINT) AS b, 'x' AS c"),
    ("f27d_values",
     "SELECT k, s FROM (VALUES (1, 'a'), (2, 'b'), (3, NULL)) AS t(k, s) ORDER BY k"),
    ("f27d_values_date",
     "SELECT k + 1 AS k1, d FROM (VALUES (1, DATE '2020-01-02'), (5, NULL)) AS t(k, d) ORDER BY "
     "k1"),
    ("f27d_cte_join",
     "WITH s(f) AS (SELECT CAST(7 AS BIGINT)) SELECT n_name FROM nation, s WHERE n_nationkey = "
     "s.f"),
    ("f27d_exists_right",
     "SELECT count(*) AS n FROM nation WHERE EXISTS (SELECT 1 WHERE 1 = 1)"),
    ("f27d_exists_left",
     "SELECT 1 AS one WHERE EXISTS (SELECT 1 FROM nation WHERE n_nationkey = 3)"),
    ("f27d_union", "SELECT x FROM (SELECT 1 AS x UNION ALL SELECT 2) AS u ORDER BY x"),
    ("f27d_recursive",
     "WITH RECURSIVE t(n) AS (SELECT 1 UNION ALL SELECT n + 1 FROM t WHERE n < 5) SELECT "
     "count(*) AS c, sum(n) AS s FROM t"),
]


def text(v):
    """arrow-rs's display of a value; NULL prints as an empty cell."""
    if v is None:
        return ""
    if isinstance(v, bool):
        return "true" if v else "false"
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
    for table in ["nation", "region"]:
        con.execute(f"CREATE VIEW {table} AS SELECT * FROM read_parquet('{fixture}/{table}/*.parquet')")
    for name, sql in CASES:
        result = con.execute(sql)
        columns = [d[0] for d in result.description]
        rows = result.fetchall()
        table = pretty(columns, rows)
        print(f"    // {name}")
        print(cpp_string(sql, "    {", "     ") + ",")
        print("\n".join(f'     "{line}\\n"' for line in table[:-1]))
        print(f'     "{table[-1]}\\n"}},')


if __name__ == "__main__":
    main()
