# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""F27-U: the DuckDB 1.5.6 results of ExecutesDistinctOnOverIdenticalRows and the cases of
RejectsDistinctOnOverNonFiniteDoubles in flight_sql_tpch_test.cpp.

Run: python -I f27u_distinct_keys_duckdb.py [FIXTURE_DIR] (default: this directory). Prints the
`exact_case` entry (gqe-cli's arrow pretty table) of every executed case, as
f27b_recursive_guard_duckdb.py does, and DuckDB's rows of every refused case.

A DISTINCT ON whose select items are all ON or ORDER BY expressions, over rows that tie on all of
them: identical output rows, whichever DuckDB keeps, on which F23b's ROW_NUMBER raises. F27-U reads
the distinct rows of the keys first. The cases: VARCHAR ties (orders per customer and status), a
DOUBLE order key, and SNB bi-20's search over a nation graph whose BIGINT weights (region keys)
make identical newPoints rows in several iterations (the script counts them, toExplore in GQE's
F27-T order, and checks that DuckDB's own toExplore order gives the same rows).

Refused: a DOUBLE key that holds -0.0 or NaN, which DuckDB's DISTINCT takes as equal to 0.0 or
to each other and GQE's would not: the engine's ordered window refuses a NaN, an infinity or -0.0
in a FLOAT64 order key on the GPU.
"""

import importlib.util
import os
import sys

import duckdb

HERE = os.path.dirname(os.path.abspath(__file__))
sys.dont_write_bytecode = True
SPEC = importlib.util.spec_from_file_location(
    "f27b", os.path.join(HERE, "f27b_recursive_guard_duckdb.py"))
F27B = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(F27B)

# bi-20's search with edge weights a.n_regionkey + b.n_regionkey: many equal path weights.
TIED_EDGES = F27B.EDGES.format(same="a.n_regionkey + b.n_regionkey",
                               next="b.n_regionkey + a.n_regionkey")


def tied_bi20(source, destinations, limit):
    return F27B.bi20(source, destinations, limit).replace(F27B.EDGES20, TIED_EDGES)


CASES = [
    ("f27u_varchar_ties",
     "SELECT count(*) AS n, sum(x.o_custkey) AS c, sum(CASE WHEN x.o_orderstatus = 'F' THEN 1 ELSE "
     "0 END) AS f FROM (SELECT DISTINCT ON (o_custkey) o_custkey, o_orderstatus FROM orders ORDER "
     "BY o_custkey, o_orderstatus DESC) AS x"),
    ("f27u_double_ties",
     "SELECT count(*) AS n, sum(c_nationkey) AS k, sum(x) AS sx FROM (SELECT DISTINCT ON "
     "(c_nationkey) c_nationkey, x FROM (SELECT c_nationkey, CAST(c_nationkey AS DOUBLE) / 4 AS x "
     "FROM customer) AS s ORDER BY c_nationkey, x DESC) AS d"),
    ("f27u_bi20_region", tied_bi20(0, "n_regionkey = 3", 3)),
    ("f27u_bi20_two", tied_bi20(7, "n_nationkey IN (2, 21)", 4)),
    ("f27u_bi20_one", tied_bi20(1, "n_nationkey = 23", 2)),
]

REFUSED = [
    # z = 0 / (negative) = -0.0 in every row.
    ("f27u_negative_zero",
     "SELECT count(*) AS n FROM (SELECT DISTINCT ON (c_nationkey) c_nationkey, z FROM (SELECT "
     "c_nationkey, CAST(c_nationkey - c_nationkey AS DOUBLE) / CAST(c_nationkey - c_custkey AS "
     "DOUBLE) AS z FROM customer WHERE c_custkey > 30) AS s ORDER BY c_nationkey, z) AS d"),
    # z = 0 / 0 = NaN in every row.
    ("f27u_nan",
     "SELECT count(*) AS n FROM (SELECT DISTINCT ON (c_nationkey) c_nationkey, z FROM (SELECT "
     "c_nationkey, CAST(c_nationkey - c_nationkey AS DOUBLE) / CAST(c_custkey - c_custkey AS "
     "DOUBLE) AS z FROM customer) AS s ORDER BY c_nationkey, z) AS d"),
]


def main():
    fixture = sys.argv[1] if len(sys.argv) > 1 else HERE
    con = duckdb.connect()
    for table in ["nation", "region", "customer", "orders"]:
        con.execute(f"CREATE VIEW {table} AS SELECT * FROM read_parquet('{fixture}/{table}/*.parquet')")
    for name, sql in CASES:
        result = con.execute(sql)
        columns = [d[0] for d in result.description]
        rows = result.fetchall()
        if "shorts" in sql:
            groups, total_rows = F27B.ties(con, sql)
            assert any(groups), (name, groups)
            assert total_rows == rows, (name, total_rows, rows)
            print(f"    // {name} (groups of identical newPoints rows per iteration: {groups})")
        else:
            print(f"    // {name}")
        table = F27B.pretty(columns, rows)
        print(F27B.cpp_string(sql, "    {", "     ") + ",")
        for line in table[:-1]:
            print(f'     "{line}\\n"')
        print(f'     "{table[-1]}\\n"}},')
    for name, sql in REFUSED:
        print(f"    // {name} (DuckDB 1.5.6: {con.execute(sql).fetchall()})")
        print(F27B.cpp_string(sql, "    ", "    ") + ",")


if __name__ == "__main__":
    main()
