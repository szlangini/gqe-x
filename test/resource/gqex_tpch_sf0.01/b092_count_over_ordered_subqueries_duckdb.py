# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""build-092: the DuckDB 1.5.6 results of ExecutesCountOverOrderedSubqueries in
flight_sql_tpch_test.cpp.

Run: python -I b092_count_over_ordered_subqueries_duckdb.py [FIXTURE_DIR] (default: this
directory). Prints the `exact_case` entry (gqe-cli's arrow pretty table) of every case, as
f42_one_row_limits_duckdb.py does.

`SELECT count(*) FROM (SELECT ... ORDER BY ... [LIMIT n]) AS x` reads no column of the subquery:
DataFusion plans an ungrouped COUNT(*) over a project without output expressions above the
subquery's SortRel. The script asserts the premises: the DISTINCT ON order is unique per key (the
winner is defined), and the boundary case has an empty subquery (DuckDB's COUNT over no rows is 0).
"""

import os
import sys

import duckdb

CASES = [
    # a top-n subquery
    ("top_n", "SELECT count(*) AS n FROM (SELECT o_custkey FROM orders ORDER BY o_totalprice DESC "
     "LIMIT 100) AS x"),
    # F23b's DISTINCT ON (an ordered ROW_NUMBER = 1 per key) under a COUNT(*)
    ("distinct_on", "SELECT count(*) AS n FROM (SELECT DISTINCT ON (o_custkey) o_custkey, o_orderkey "
     "FROM orders ORDER BY o_custkey, o_orderkey DESC) AS x"),
    # control: DataFusion drops this ORDER BY, so the empty project is above a filter (count-only)
    ("two_counts", "SELECT count(*) + 1 AS n, count(*) AS m FROM (SELECT c_custkey FROM customer "
     "WHERE c_nationkey = 7 ORDER BY c_acctbal) AS x"),
    # boundary: the ordered subquery has no rows
    ("empty", "SELECT count(*) AS n FROM (SELECT o_custkey FROM orders WHERE o_custkey < 0 ORDER BY "
     "o_totalprice LIMIT 10) AS x"),
]


def text(v):
    """arrow-rs's display of a value; NULL prints as an empty cell."""
    return "" if v is None else str(v)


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
    for table in ["orders", "customer"]:
        con.execute(
            f"CREATE VIEW {table} AS SELECT * FROM read_parquet('{fixture}/{table}/*.parquet')")
    dup = con.execute("SELECT count(*) FROM (SELECT o_custkey, o_orderkey FROM orders GROUP BY "
                      "o_custkey, o_orderkey HAVING count(*) > 1)").fetchone()[0]
    assert dup == 0, dup
    assert con.execute("SELECT count(*) FROM orders WHERE o_custkey < 0").fetchone()[0] == 0

    for name, sql in CASES:
        result = con.execute(sql)
        columns = [d[0] for d in result.description]
        rows = result.fetchall()
        assert len(rows) == 1, (name, rows)
        assert (rows[0][0] == 0) == (name == "empty"), (name, rows)
        table = pretty(columns, rows)
        print(f"    // {name}")
        print(cpp_string(sql, "    {", "     ") + ",")
        print("\n".join(f'     "{line}\\n"' for line in table[:-1]))
        print(f'     "{table[-1]}\\n"}},')


if __name__ == "__main__":
    main()
