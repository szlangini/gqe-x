# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""F43e e2: the DuckDB 1.5.6 results of ExecutesMinMaxWindowFilters in flight_sql_tpch_test.cpp.

Run: python -I f43e_window_filters_duckdb.py [FIXTURE_DIR] (default: this directory). Prints the
`exact_case` entry (gqe-cli's arrow pretty table) of every case after asserting equal results at
1, 4 and 16 threads.

MLFE uc06: `MAX(date) FILTER (WHERE failure = 1) OVER (PARTITION BY serial_number, model)`. GQE
computes a MIN or MAX window FILTER as the argument `CASE WHEN p THEN x END` and MIN/MAX windows of
a DATE by a grouped MIN/MAX joined back on the (VARCHAR) partition keys. The orders of customers
1 (nation 15), 5 (nation 3) and 26 (nation 22) fall into partitions with and without a passing row.
"""

import os
import sys

import duckdb

ROWS = "FROM orders JOIN customer ON o_custkey = c_custkey WHERE o_custkey IN (1, 5, 26)"
CASES = [
    # MAX of a DATE with a FILTER on an integer key, VARCHAR partition keys, partitions without a
    # passing row
    ("max_filter", "SELECT o_orderkey, o_orderstatus, o_orderpriority, o_orderdate, MAX(o_orderdate) "
     "FILTER (WHERE c_nationkey = 3) OVER (PARTITION BY o_orderstatus, o_orderpriority) AS m " + ROWS +
     " ORDER BY o_orderkey"),
    # MIN of a DATE with <>, MIN of an integer with =, the written CASE and a plain MAX of a DATE
    ("min_case_plain", "SELECT o_orderkey, MIN(o_orderdate) FILTER (WHERE c_nationkey <> 3) OVER "
     "(PARTITION BY o_orderstatus) AS a, MIN(o_custkey) FILTER (WHERE c_nationkey = 22) OVER "
     "(PARTITION BY o_orderpriority) AS b, MAX(CASE WHEN c_nationkey = 15 THEN o_orderdate END) OVER "
     "(PARTITION BY o_orderstatus) AS c, MAX(o_orderdate) OVER (PARTITION BY c_name) AS d " + ROWS +
     " ORDER BY o_orderkey"),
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
    for table in ["customer", "orders"]:
        con.execute(f"CREATE VIEW {table} AS SELECT * FROM read_parquet('{fixture}/{table}/*.parquet')")
    # The premises: one customer of nation 3, partitions with and without its orders.
    assert con.execute("SELECT list(c_nationkey ORDER BY c_custkey) FROM customer WHERE c_custkey "
                       "IN (1, 5, 26)").fetchone()[0] == [15, 3, 22]
    for name, sql in CASES:
        result = con.execute(sql)
        columns = [d[0] for d in result.description]
        rows = result.fetchall()
        for threads in (1, 4, 16):
            con.execute(f"SET threads = {threads}")
            assert con.execute(sql).fetchall() == rows, name
        con.execute("RESET threads")
        assert rows, name
        if name == "max_filter":
            assert any(r[-1] is None for r in rows) and any(r[-1] is not None for r in rows)
        table = pretty(columns, rows)
        print(f"    // {name}")
        print(cpp_string(sql.replace('"', '\\"'), "    {", "     ") + ",")
        print("\n".join(f'     "{line}\\n"' for line in table[:-1]))
        print(f'     "{table[-1]}\\n"}},')


if __name__ == "__main__":
    main()
