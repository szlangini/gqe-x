# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""build-094: the DuckDB 1.5.6 results of the statements that F27c (crate::division) moved from a
refusal to an exact plan, in RefusesInexactCastsAndIntegerDivisionAfterTheJoin and
RejectsConstantsFoldedUnlikeDuckDB (flight_sql_tpch_test.cpp), over this fixture.

F27c plans `/` of an integer by a positive integer literal as DuckDB's DOUBLE division, so these
statements, which G-CF refused as integer divisions, now run: a split join with `a / 2 > b`, plain
and inside a CASE, and a folded `1/10` (DuckDB: 0.1).

Run: python -I b094_duckdb_division_duckdb.py [FIXTURE_DIR] (default: this directory). Prints the
SQL and the `exact_case` entries (gqe-cli's arrow pretty table). Every ORDER BY is total.
"""

import os
import sys

import duckdb

CASES = [
    ("integer_division_non_ast",
     "SELECT count(*) AS c, sum(a.n_nationkey) AS s FROM nation a JOIN nation b ON "
     "a.n_regionkey=b.n_regionkey AND substr(a.n_name,1,1)<>substr(b.n_name,1,1) AND "
     "a.n_nationkey / 2 > b.n_nationkey"),
    ("integer_division_case_non_ast",
     "SELECT count(*) AS c, sum(a.n_nationkey) AS s FROM nation a JOIN nation b ON "
     "a.n_regionkey=b.n_regionkey AND substr(a.n_name,1,1)<>substr(b.n_name,1,1) AND CASE WHEN "
     "a.n_nationkey > b.n_nationkey THEN a.n_nationkey / 2 ELSE 0 END > b.n_nationkey"),
    ("folded_constant_division",
     "SELECT n_nationkey FROM nation WHERE CAST(n_nationkey AS DOUBLE) > 1/10 ORDER BY n_nationkey"),
]


def text(v):
    """arrow-rs's display of a value; NULL prints as an empty cell."""
    if v is None:
        return ""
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


def main(fixture):
    assert duckdb.__version__ == "1.5.6", duckdb.__version__
    con = duckdb.connect()
    for table in ["nation"]:
        con.execute(f"CREATE VIEW {table} AS SELECT * FROM read_parquet('{fixture}/{table}/*.parquet')")
    for name, sql in CASES:
        result = con.execute(sql)
        columns = [d[0] for d in result.description]
        rows = result.fetchall()
        print(f"// {name}")
        print(sql)
        print("\n".join(f'"{line}\\n"' for line in pretty(columns, rows)))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(os.path.abspath(__file__)))
