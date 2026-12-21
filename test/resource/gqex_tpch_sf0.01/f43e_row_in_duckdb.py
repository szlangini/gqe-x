# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""F43e e1: the DuckDB 1.5.6 results of ExecutesRowValueIn in flight_sql_tpch_test.cpp.

Run: python -I f43e_row_in_duckdb.py [FIXTURE_DIR] (default: this directory). Prints the
`exact_case` entry (gqe-cli's arrow pretty table) of every case after asserting equal results at
1, 4 and 16 threads.

MLFE uc06: `WHERE (serial_number, model) IN (SELECT ... GROUP BY serial_number, model)` in a CTE.
gqe-cli plans a row-value IN that is a top-level, non-negated WHERE conjunct with an uncorrelated
subquery as an EXISTS (a semi join). The cases: NULL keys on both sides (LEFT JOINs to nation),
duplicates in the subquery, and uc06's shape (the IN in a CTE, its subquery grouped).
"""

import os
import sys

import duckdb

CASES = [
    # NULL keys on both sides: only nations of region 1 match
    ("nulls", "SELECT c_custkey, c_nationkey, n_name FROM customer LEFT JOIN nation ON c_nationkey = "
     "n_nationkey AND n_regionkey IN (1, 2) WHERE (c_nationkey, n_name) IN (SELECT s_nationkey, "
     "n_name FROM supplier LEFT JOIN nation ON s_nationkey = n_nationkey AND n_regionkey = 1) AND "
     "c_custkey < 60 ORDER BY c_custkey"),
    # duplicates in the subquery do not duplicate rows
    ("duplicates", "SELECT o_orderkey, o_custkey, o_orderpriority FROM orders WHERE (o_custkey, "
     "o_orderpriority) IN (SELECT o_custkey, o_orderpriority FROM orders WHERE o_custkey < 6) "
     "AND o_orderstatus = 'F' ORDER BY o_orderkey"),
    # uc06's shape: the IN in a CTE, its subquery grouped
    ("uc06_shape", "WITH f AS (SELECT o_orderkey, o_custkey, o_orderstatus, o_orderdate FROM orders "
     "WHERE (o_custkey, o_orderstatus) IN (SELECT o_custkey, o_orderstatus FROM orders WHERE "
     "o_orderpriority = '1-URGENT' AND o_custkey < 40 GROUP BY o_custkey, o_orderstatus)) SELECT "
     "o_orderstatus, count(*) AS n, min(o_orderdate) AS d, sum(o_orderkey) AS k FROM f GROUP BY "
     "o_orderstatus ORDER BY o_orderstatus"),
]


def text(v):
    """arrow-rs's display of a value; NULL prints as an empty cell."""
    if v is None:
        return ""
    if isinstance(v, bool):
        return "true" if v else "false"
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
    for table in ["customer", "nation", "orders", "supplier"]:
        con.execute(f"CREATE VIEW {table} AS SELECT * FROM read_parquet('{fixture}/{table}/*.parquet')")
    # The premises: NULL names on both sides for nations whose keys occur on both sides.
    outer = ("SELECT c_nationkey, n_name FROM customer LEFT JOIN nation ON c_nationkey = n_nationkey "
             "AND n_regionkey IN (1, 2) WHERE c_custkey < 60")
    inner = ("SELECT s_nationkey, n_name FROM supplier LEFT JOIN nation ON s_nationkey = "
             "n_nationkey AND n_regionkey = 1")
    assert con.execute(f"SELECT count(*) FROM ({outer}) AS o JOIN ({inner}) AS i ON o.c_nationkey = "
                       "i.s_nationkey WHERE o.n_name IS NULL AND i.n_name IS NULL").fetchone()[0] > 0
    assert con.execute(f"SELECT count(*) FROM ({outer}) AS o JOIN ({inner}) AS i ON o.c_nationkey = "
                       "i.s_nationkey WHERE o.n_name IS NOT NULL AND i.n_name IS NULL").fetchone()[0] > 0
    # Duplicates: some subquery rows occur more than once.
    assert con.execute("SELECT max(c) FROM (SELECT count(*) AS c FROM orders WHERE o_custkey < 6 "
                       "GROUP BY o_custkey, o_orderpriority)").fetchone()[0] > 1
    for name, sql in CASES:
        result = con.execute(sql)
        columns = [d[0] for d in result.description]
        rows = result.fetchall()
        for threads in (1, 4, 16):
            con.execute(f"SET threads = {threads}")
            assert con.execute(sql).fetchall() == rows, name
        con.execute("RESET threads")
        assert rows, name
        table = pretty(columns, rows)
        print(f"    // {name}")
        print(cpp_string(sql.replace('"', '\\"'), "    {", "     ") + ",")
        print("\n".join(f'     "{line}\\n"' for line in table[:-1]))
        print(f'     "{table[-1]}\\n"}},')


if __name__ == "__main__":
    main()
