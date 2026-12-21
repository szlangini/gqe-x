# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""build-094: the DuckDB 1.5.6 results of ExecutesProjectsOverCountOnlyInputs.

Run: python -I b094_count_only_project_duckdb.py [FIXTURE_DIR] (default: this directory). Prints
the `exact_case` entry (gqe-cli's arrow pretty table) of every case of both tests, as
f27d_virtual_tables_duckdb.py does (whose helpers it uses), first at 1 and then at 4 threads, and
asserts that both agree.

A project whose expressions reference no column over a count-only (row-count) input: the F6 key
project of a keyless join whose input has no column (`count(*) FROM a, b`, an uncorrelated
[NOT] EXISTS under `count(*)`), and a literal projection over a semi join without output columns
(`SELECT 1 WHERE EXISTS (...)`, SNB bi-15/19/20). The first four are the queries that
RejectsKeylessJoinsOverCountOnlyInputs pinned to "input is not a column-bearing logical relation"
before. Every result has one row or rows that are all equal.
"""

import importlib.util
import os
import sys

import duckdb

CASES = [
    ("cross_empty_side",
     "SELECT count(*) AS c FROM nation, (SELECT r_regionkey FROM region WHERE r_regionkey < 0) e"),
    ("cross_count_star", "SELECT count(*) AS c FROM nation, region"),
    ("exists_uncorrelated",
     "SELECT count(*) AS c FROM nation WHERE EXISTS (SELECT 1 FROM region WHERE r_regionkey = 2)"),
    ("not_exists_uncorrelated",
     "SELECT count(*) AS c FROM nation WHERE NOT EXISTS (SELECT 1 FROM region WHERE r_regionkey = "
     "2)"),
    ("not_exists_empty",
     "SELECT count(*) AS c FROM nation WHERE NOT EXISTS (SELECT 1 FROM region WHERE r_regionkey < "
     "0)"),
    ("literals_over_cross",
     "SELECT count(*) AS c, sum(x) AS s, min(t) AS t FROM (SELECT 2 AS x, 'y' AS t FROM nation, "
     "region) AS u"),
    ("literal_over_semi",
     "SELECT 1 AS one WHERE EXISTS (SELECT 1 FROM nation AS a, region AS b WHERE a.n_regionkey = "
     "b.r_regionkey AND b.r_regionkey = 3)"),
    ("literal_over_empty_semi",
     "SELECT count(*) AS c FROM (SELECT 1 AS one WHERE EXISTS (SELECT 1 FROM nation AS a, region "
     "AS b WHERE a.n_regionkey = b.r_regionkey AND b.r_regionkey < 0)) AS u"),
]

# Review follow-up (build-094 review of 931b1c5): several count-only chunks (a UNION ALL emits one
# per input; ExecutesProjectsOverCountOnlyChunks runs these also at num_partitions 4), the B-38
# shape (KNOWN-GQE-LIMITS: an aggregate-argument subquery hoisted into a keyless LEFT join over a
# scan without columns), and NULL and VARCHAR literals over an empty and a nonempty count-only
# semi join.
CHUNK_CASES = [
    ("literal_over_chunked_read",
     "SELECT count(*) AS c, sum(x) AS s FROM (SELECT 2 AS x FROM orders) AS u"),
    ("literal_over_chunked_semi",
     "SELECT count(*) AS c, sum(x) AS s FROM (SELECT 2 AS x FROM orders WHERE EXISTS (SELECT 1 "
     "FROM nation WHERE n_nationkey = 3)) AS u"),
    ("literal_over_union",
     "SELECT count(*) AS c, sum(x) AS s FROM (SELECT 2 AS x FROM (SELECT o_orderkey AS k FROM "
     "orders UNION ALL SELECT n_nationkey FROM nation UNION ALL SELECT r_regionkey FROM region) "
     "AS t) AS u"),
]

FOLLOW_UP_CASES = [
    ("b38_hoisted_subquery",
     "SELECT max((SELECT max(r_regionkey) FROM region)) AS m FROM nation"),
    ("null_varchar_over_empty",
     "SELECT CAST(NULL AS BIGINT) AS v, 'z' AS s FROM nation WHERE EXISTS (SELECT 1 FROM region "
     "WHERE r_regionkey < 0)"),
    ("null_varchar_over_empty_agg",
     "SELECT count(*) AS c, count(v) AS cv, min(s) AS ms FROM (SELECT CAST(NULL AS BIGINT) AS v, "
     "'z' AS s FROM orders WHERE EXISTS (SELECT 1 FROM region WHERE r_regionkey < 0)) AS u"),
    ("null_varchar_over_rows",
     "SELECT CAST(NULL AS BIGINT) AS v, 'z' AS s FROM region WHERE EXISTS (SELECT 1 FROM nation "
     "WHERE n_nationkey = 3)"),
]


def helpers():
    here = os.path.dirname(os.path.abspath(__file__))
    spec = importlib.util.spec_from_file_location(
        "f27d", os.path.join(here, "f27d_virtual_tables_duckdb.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run(fixture, threads, cases):
    con = duckdb.connect()
    con.execute(f"SET threads = {threads}")
    for table in ["nation", "region", "orders"]:
        con.execute(
            f"CREATE VIEW {table} AS SELECT * FROM read_parquet('{fixture}/{table}/*.parquet')")
    out = []
    for name, sql in cases:
        result = con.execute(sql)
        out.append((name, sql, [d[0] for d in result.description], result.fetchall()))
    return out


def main():
    fixture = sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(os.path.abspath(__file__))
    f27d = helpers()
    print(f"// duckdb {duckdb.__version__}")
    for title, cases in [("ExecutesProjectsOverCountOnlyInputs", CASES + FOLLOW_UP_CASES),
                         ("ExecutesProjectsOverCountOnlyChunks", CHUNK_CASES)]:
        one, four = run(fixture, 1, cases), run(fixture, 4, cases)
        assert one == four, "1 and 4 threads differ"
        print(f"// {title}: {len(one)} cases")
        for name, sql, columns, rows in one:
            # gqe-cli prints only the banner for an empty result.
            table = f27d.pretty(columns, rows) if rows else ["Results (0 rows):"]
            print(f"    // {name}")
            print(f27d.cpp_string(sql, "    {", "     ") + ",")
            print("\n".join(f'     "{line}\\n"' for line in table[:-1]))
            print(f'     "{table[-1]}\\n"}},')


if __name__ == "__main__":
    main()
