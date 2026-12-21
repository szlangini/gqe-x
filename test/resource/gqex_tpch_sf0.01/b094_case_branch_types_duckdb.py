# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""b094 triage (SNB bi-13): the DuckDB 1.5.6 results of ExecutesCaseOverWidenedArithmetic in
flight_sql_tpch_test.cpp, over this fixture.

GQE widens FLOAT32 arithmetic to FLOAT64 and integer arithmetic to INT64
(`arithmetic_output_type`), while the producer (DataFusion) coerces a CASE's THEN and ELSE values
to one type before that widening: bi-13's `CASE WHEN t > 0 THEN z::float / t ELSE 0 END` has a
FLOAT64 THEN and a FLOAT32 ELSE in GQE. Each case has a CASE whose branches GQE types differently:
a FLOAT32 quotient against a FLOAT32 literal (bi-13's shape, also over an aggregate), an INT32 sum
against an INT32 literal, and a CASE without ELSE whose THEN values differ. (build-094: the
aggregate case counted even nation keys with `%`, which GQE's Substrait parser does not read; it
counts the keys below 10.)

DuckDB's FLOAT is 32-bit (as DataFusion's); GQE's widened values are within the comparator's
tolerance of DuckDB's FLOAT values (expect_close_results).

Run: python -I b094_case_branch_types_duckdb.py [FIXTURE_DIR] (default: this directory). Prints
the SQL and the `exact_case` entries (gqe-cli's arrow pretty table). Every ORDER BY is total.
"""

import os
import sys

import duckdb

CASES = [
    ("b094_case_float_quotient",
     "SELECT n_nationkey, CASE WHEN n_regionkey > 0 THEN CAST(n_nationkey AS FLOAT) / "
     "CAST(n_regionkey AS FLOAT) ELSE 0 END AS s FROM nation WHERE n_regionkey IN (0, 1, 2, 4) "
     "ORDER BY n_nationkey"),
    ("b094_case_aggregate_quotient",
     "SELECT n_regionkey, CASE WHEN count(*) > 0 THEN CAST(sum(CASE WHEN n_nationkey < 10 "
     "THEN 1 ELSE 0 END) AS FLOAT) / count(*) ELSE 0 END AS score FROM nation GROUP BY "
     "n_regionkey ORDER BY score DESC, n_regionkey"),
    ("b094_case_int_sum",
     "SELECT n_nationkey, CASE WHEN n_regionkey > 1 THEN CAST(n_nationkey AS INTEGER) + "
     "CAST(n_regionkey AS INTEGER) ELSE 0 END AS t FROM nation ORDER BY n_nationkey"),
    ("b094_case_without_else",
     "SELECT n_nationkey, CASE WHEN n_regionkey = 1 THEN CAST(n_nationkey AS FLOAT) / CAST(2 AS "
     "FLOAT) WHEN n_regionkey = 2 THEN CAST(n_nationkey AS FLOAT) END AS h FROM nation ORDER BY "
     "n_nationkey"),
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
        types = [f"{t[0]} {t[1]}" for t in con.execute("DESCRIBE " + sql).fetchall()]
        result = con.execute(sql)
        columns = [d[0] for d in result.description]
        rows = result.fetchall()
        print(f"// {name}")
        print("// types: " + "; ".join(types))
        print(sql)
        print("\n".join(f'"{line}\\n"' for line in pretty(columns, rows)))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(os.path.abspath(__file__)))
