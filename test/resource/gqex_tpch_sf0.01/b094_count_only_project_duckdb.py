# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""build-094: the DuckDB 1.5.6 results of ExecutesProjectsOverCountOnlyInputs.

Run: python -I b094_count_only_project_duckdb.py [FIXTURE_DIR] (default: this directory). Prints
the `exact_case` entry (gqe-cli's arrow pretty table) of every case, as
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
    for table in ["nation", "region"]:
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
        table = f27d.pretty(columns, rows)
        print(f"    // {name}")
        print(f27d.cpp_string(sql, "    {", "     ") + ",")
        print("\n".join(f'     "{line}\\n"' for line in table[:-1]))
        print(f'     "{table[-1]}\\n"}},')


if __name__ == "__main__":
    main()
