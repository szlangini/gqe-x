# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""build-095: the DuckDB 1.5.6 results of ExecutesSemiJoinsBelowInnerJoins.

Run: python -I -B b095_semi_pushdown_duckdb.py [FIXTURE_DIR] (default: this directory). Prints
the `exact_case` entry (gqe-cli's arrow pretty table) of every case, with the helpers of
f27d_virtual_tables_duckdb.py, and asserts that 1 and 4 threads agree.

gqe-cli moves a semi or anti join whose condition reads one input of an INNER join onto that input
(rust/gqe-cli/src/semi_pushdown.rs, SNB bi-15's mm): inside a recursive term over the join of the
work table with nation, below a join with a filter over both inputs, and below a cross join.
"""

import importlib.util
import os
import sys

import duckdb

CASES = [
    ("recursive",
     "WITH RECURSIVE t(k, d) AS (SELECT CAST(0 AS BIGINT), 0 UNION ALL SELECT n.n_nationkey, t.d "
     "+ 1 FROM t JOIN nation AS n ON n.n_regionkey = t.k WHERE t.d < 2 AND EXISTS (SELECT 1 FROM "
     "supplier AS s WHERE s.s_nationkey = n.n_nationkey AND s.s_suppkey < 40)) SELECT k, d, "
     "count(*) AS c FROM t GROUP BY k, d ORDER BY k, d"),
    ("exists_one_side",
     "SELECT c.c_nationkey AS k, count(*) AS c, sum(o.o_orderkey) AS s FROM customer AS c JOIN "
     "orders AS o ON c.c_custkey = o.o_custkey WHERE EXISTS (SELECT 1 FROM nation AS n WHERE "
     "n.n_nationkey = c.c_nationkey AND n.n_regionkey = 1) GROUP BY c.c_nationkey ORDER BY k"),
    ("not_exists_both_filter",
     "SELECT count(*) AS c, sum(o.o_orderkey) AS s FROM customer AS c JOIN orders AS o ON "
     "c.c_custkey = o.o_custkey AND c.c_nationkey + 1000 < o.o_custkey WHERE NOT EXISTS (SELECT 1 "
     "FROM supplier AS s WHERE s.s_suppkey = o.o_custkey - 1400)"),
    ("cross_semi",
     "SELECT count(*) AS c, sum(r.r_regionkey) AS s FROM region AS r CROSS JOIN nation AS n WHERE "
     "EXISTS (SELECT 1 FROM supplier AS s WHERE s.s_nationkey = n.n_nationkey AND s.s_suppkey < "
     "20)"),
]


def helpers():
    here = os.path.dirname(os.path.abspath(__file__))
    spec = importlib.util.spec_from_file_location(
        "f27d", os.path.join(here, "f27d_virtual_tables_duckdb.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run(fixture, threads):
    con = duckdb.connect()
    con.execute(f"SET threads = {threads}")
    for table in ["nation", "region", "supplier", "customer", "orders"]:
        con.execute(
            f"CREATE VIEW {table} AS SELECT * FROM read_parquet('{fixture}/{table}/*.parquet')")
    out = []
    for name, sql in CASES:
        result = con.execute(sql)
        out.append((name, sql, [d[0] for d in result.description], result.fetchall()))
    return out


def main():
    fixture = sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(os.path.abspath(__file__))
    f27d = helpers()
    one, four = run(fixture, 1), run(fixture, 4)
    assert one == four, "1 and 4 threads differ"
    print(f"// duckdb {duckdb.__version__}")
    for name, sql, columns, rows in one:
        table = f27d.pretty(columns, rows) if rows else ["Results (0 rows):"]
        print(f"    // {name}")
        print(f27d.cpp_string(sql, "    {", "     ") + ",")
        print("\n".join(f'     "{line}\\n"' for line in table[:-1]))
        print(f'     "{table[-1]}\\n"}},')


if __name__ == "__main__":
    main()
