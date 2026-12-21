# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""b094 r2 audit: the DuckDB 1.5.6 results of ExecutesNarrowIntegerArithmeticInInt64 in
flight_sql_tpch_test.cpp, over this fixture.

GQE types `+`, `-`, `*` and `/` of two integers INT64 (`arithmetic_output_type`) and its
fallback path computes them so (`cudf::binary_operation` in the common type of the INT64 output
and the inputs). For two operands of one narrower type (INT32 * INT32) the evaluator used cuDF's
AST, whose operators compute in the C++ type of the operands, `decltype(a * b)`: INT32 wraps. DuckDB
computes INTEGER arithmetic in INTEGER and fails on an overflow ("Overflow in multiplication of
INT32"), but its optimizer moves the constant of `x * c > 0` and `x + c > d` into the comparison
(`n_nationkey > 0`), so these filters have rows where GQE's wrapped products lost them (24, 0 and
19 rows; wrapped: 12, 12 and 2). A SMALLINT product (cuDF promotes it to INT32) and an INTEGER
product at the INT32 bound are unchanged.

Run: python -I b094_narrow_integer_arithmetic_duckdb.py [FIXTURE_DIR] (default: this directory).
Prints the SQL and the `exact_case` entries (gqe-cli's arrow pretty table). Every ORDER BY is
total.
"""

import os
import sys

import duckdb

CASES = [
    ("product_above_zero",
     "SELECT count(*) AS c FROM nation WHERE CAST(n_nationkey AS INTEGER) * CAST(2000000000 AS "
     "INTEGER) > 0"),
    ("product_below_zero",
     "SELECT count(*) AS c FROM nation WHERE CAST(n_nationkey AS INTEGER) * CAST(2000000000 AS "
     "INTEGER) < 0"),
    ("sum_above_bound",
     "SELECT count(*) AS c FROM nation WHERE CAST(n_nationkey AS INTEGER) + CAST(2147483640 AS "
     "INTEGER) > 2147483645"),
    ("smallint_product",
     "SELECT count(*) AS c FROM nation WHERE CAST(n_nationkey AS SMALLINT) * CAST(30000 AS "
     "SMALLINT) > 0"),
    ("product_at_the_bound",
     "SELECT n_nationkey, CAST(n_nationkey AS INTEGER) * CAST(2147483647 AS INTEGER) AS t FROM "
     "nation WHERE n_nationkey < 2 ORDER BY n_nationkey"),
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
