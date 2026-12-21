# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""UC08 E1: the DuckDB 1.5.6 results of ExecutesWidePivotsWithinTheQueryPool in
flight_sql_tpch_test.cpp (experiment/design/UC08-OOM.md, E1 r4), over this fixture.

The query has uc08_train's pivot shape: a fold of 1,875,000 groups (every (order, nation, region)
of the cross join orders x nation x region), then a 50-column MAX(CASE ...) pivot grouped by the
order. Within the Flight harness's 1 GiB query pool, the pivot's projection (1.875M x 408 B) and
the hash partial aggregate's sparse result columns (1.875M x 400 B) do not fit together.

Run: python -I e1_wide_pivot_duckdb.py [FIXTURE_DIR] (default: this directory). Prints the SQL
and the `exact_case` entries (gqe-cli's arrow pretty table). Every ORDER BY is total.
"""

import os
import sys

import duckdb

PIVOT = ", ".join(
    f"max(CASE WHEN n_nationkey = {k} AND r_regionkey = {j} THEN v ELSE 0 END) AS m{2 * k + j}"
    for k in range(25)
    for j in range(2)
)

PREFIX = (
    "WITH c AS (SELECT o_orderkey, n_nationkey, r_regionkey, max(o_custkey) AS v FROM orders, "
    "nation, region GROUP BY o_orderkey, n_nationkey, r_regionkey), p AS (SELECT o_orderkey, "
    + PIVOT
    + " FROM c GROUP BY o_orderkey) "
)

# The outer query reads every pivot column; DataFusion drops unread aggregates, which would
# narrow the pivot.
SUMMARY = ", ".join(f"max(m{i}) AS max{i}" for i in range(50))

CASES = [
    ("e1_pivot_summary",
     PREFIX + "SELECT count(*) AS orders, min(o_orderkey) AS lo, max(o_orderkey) AS hi, " + SUMMARY
     + " FROM p"),
]


def text(v):
    return "" if v is None else str(v)


def pretty(columns, rows):
    cells = [[text(v) for v in row] for row in rows]
    widths = [max([len(c)] + [len(r[i]) for r in cells]) for i, c in enumerate(columns)]
    line = "+" + "+".join("-" * (w + 2) for w in widths) + "+"
    out = [f"Results ({len(rows)} rows):", line,
           "|" + "|".join(f" {c.ljust(w)} " for c, w in zip(columns, widths)) + "|", line]
    out += ["|" + "|".join(f" {v.ljust(w)} " for v, w in zip(r, widths)) + "|" for r in cells]
    out.append(line)
    return out


def main(fixture):
    assert duckdb.__version__ == "1.5.6", duckdb.__version__
    con = duckdb.connect()
    for table in ["orders", "nation", "region"]:
        con.execute(f"CREATE VIEW {table} AS SELECT * FROM read_parquet('{fixture}/{table}/*.parquet')")
    groups = con.execute("SELECT count(*) FROM orders, nation, region").fetchone()[0]
    print(f"// fold groups: {groups}")
    for name, sql in CASES:
        result = con.execute(sql)
        columns = [d[0] for d in result.description]
        print(f"// {name}")
        print(sql)
        print("\n".join(f'"{line}\\n"' for line in pretty(columns, result.fetchall())))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(os.path.abspath(__file__)))
