#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""DuckDB 1.5.6 rows of the positive cases of tests/materialized.rs (F29r).

DuckDB holds l(k BIGINT, v BIGINT, s VARCHAR, x DOUBLE) and r(k BIGINT, s VARCHAR, w BIGINT) with
the rows of tests/materialized.rs. Each case runs as written (with MATERIALIZED) and with the
keyword removed; the script asserts that both give the same rows (the keyword does not change a
deterministic body's result) and prints them '|'-joined, NULL as "NULL", in DuckDB's order (every
case orders its rows totally).

Run (from rust/gqe-cli), offline:
  experiment/guard/limited.sh --mem 8G -- <duckdb 1.5.6 venv>/bin/python -I \
      oracle/materialized_duckdb.py
"""

import re

import duckdb

L = [(1, 10, "a"), (2, 20, "b"), (None, 30, "c"), (3, 40, None), (1, 50, "a"), (4, -1, "d"),
     (0, 60, "e")]
R = [(1, "a", 1), (1, "a", 2), (None, "b", 3), (3, None, 4), (5, "x", 5), (2, None, 6)]

CASES = [
    ("two_refs",
     "WITH t AS MATERIALIZED (SELECT k, sum(v) AS sv, count(*) AS n FROM l GROUP BY k) "
     "SELECT a.k, a.sv, b.n FROM t AS a JOIN t AS b ON a.k = b.k ORDER BY a.k"),
    ("union_one_ref",
     "WITH t AS MATERIALIZED (SELECT k, max(v) AS m, 'l' AS src FROM l GROUP BY k UNION ALL "
     "SELECT k, max(w) AS m, 'r' AS src FROM r GROUP BY k) SELECT src, k, m FROM t WHERE m > 1 "
     "ORDER BY src, k"),
    ("chain_lower",
     "with a as (select k, v from l where v > 0), b as materialized (select k, count(*) as n, "
     "min(v) as lo from a group by k) select k, n, lo from b order by k"),
    ("empty_count",
     "WITH t AS MATERIALIZED (SELECT k, sum(v) AS sv FROM l WHERE v > 1000 GROUP BY k) "
     "SELECT count(*) AS c FROM t"),
    ("empty_left",
     "WITH t AS MATERIALIZED (SELECT k, sum(v) AS sv FROM l WHERE v > 1000 GROUP BY k) "
     "SELECT r.w, t.sv FROM r LEFT JOIN t ON t.k = r.k ORDER BY r.w"),
    ("subquery_body",
     "WITH t AS MATERIALIZED (SELECT k, v FROM l WHERE k IN (SELECT k FROM r WHERE w > 1)) "
     "SELECT a.k, a.v, b.v FROM t AS a JOIN t AS b ON a.k = b.k AND a.v <= b.v ORDER BY a.v, b.v"),
]


def main():
    con = duckdb.connect()
    con.execute("CREATE TABLE l (k BIGINT, v BIGINT, s VARCHAR, x DOUBLE)")
    con.execute("CREATE TABLE r (k BIGINT, s VARCHAR, w BIGINT)")
    con.executemany("INSERT INTO l VALUES (?, ?, ?, ? * 1.5)", [(k, v, s, v) for k, v, s in L])
    con.executemany("INSERT INTO r VALUES (?, ?, ?)", R)
    print(f"-- duckdb {duckdb.__version__}")
    for name, sql in CASES:
        rows = con.execute(sql).fetchall()
        plain = con.execute(re.sub(r"(?i)\bas\s+materialized\b", "AS", sql)).fetchall()
        assert rows == plain, (name, rows, plain)
        cells = ["|".join("NULL" if v is None else str(v) for v in row) for row in rows]
        print(f"{name}: {cells}")


if __name__ == "__main__":
    main()
