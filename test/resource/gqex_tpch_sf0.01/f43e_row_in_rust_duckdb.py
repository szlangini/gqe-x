# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""F43e e1: the DuckDB 1.5.6 rows and errors of rust/gqe-cli/tests/row_in.rs over its tables
t(a INTEGER, b VARCHAR, v INTEGER) and s(x INTEGER, y VARCHAR, w INTEGER), at 1 and 4 threads
(the review cases: UNION ALL branches, VALUES, widening, mixed types, hidden correlations, JOIN ON).

Run: python -I f43e_row_in_rust_duckdb.py
"""

import duckdb

T = [(1, "x", 1), (1, "y", 2), (2, "x", 3), (None, "x", 4), (2, None, 5), (3, "z", 6),
     (1, "x", 7), (4, "w", 8), (None, None, 9)]
S = [(1, "x", 1), (1, "x", 2), (2, "x", 3), (2, None, 4), (None, "x", 5), (3, "z", -1),
     (4, None, 6), (None, None, 7), (1, "y", 8)]

QUERIES = {
    "basic": "SELECT v, a, b FROM t WHERE (a, b) IN (SELECT x, y FROM s) ORDER BY v",
    "conjuncts": "SELECT v FROM t WHERE v > 1 AND ((a, b) IN (SELECT x, y FROM s WHERE w > 0)) "
                 "AND v < 9 ORDER BY v",
    "three": "SELECT v FROM t WHERE (a, b, v) IN (SELECT x, y, w FROM s) ORDER BY v",
    "empty": "SELECT v FROM t WHERE (a, b) IN (SELECT x, y FROM s WHERE w > 100) ORDER BY v",
    "qualified": "SELECT t.v FROM t JOIN s ON t.v = s.w WHERE (t.a, s.y) IN (SELECT x, y FROM s "
                 "AS u WHERE u.w < 5) ORDER BY t.v",
    "two_ins": "SELECT v FROM t WHERE (a, b) IN (SELECT x, y FROM s) AND (b, a) IN (SELECT y, x "
               "FROM s WHERE w <> 2) ORDER BY v",
    "cte_grouped": "WITH f AS (SELECT a, b, v FROM t WHERE (a, b) IN (SELECT x, y FROM s WHERE w > "
                   "0 GROUP BY x, y)) SELECT b, COUNT(*) AS n, SUM(v) AS sv FROM f GROUP BY b "
                   "ORDER BY b",
    "union": "SELECT v FROM t WHERE (a, b) IN (SELECT x, y FROM s) UNION ALL SELECT w FROM s WHERE "
             "(x, y) IN (SELECT a, b FROM t WHERE v > 2) ORDER BY 1",
    "values": "SELECT v FROM t WHERE (a, b) IN (VALUES (1, 'x'), (2, NULL), (NULL, 'x'), "
              "(3, 'z')) ORDER BY v",
    "widening": "SELECT v FROM t WHERE (a, v) IN (SELECT x, CAST(w AS BIGINT) AS w2 FROM s) "
                "ORDER BY v",
    "widening_unaliased": "SELECT v FROM t WHERE (a, v) IN (SELECT x, CAST(w AS BIGINT) FROM s) "
                          "ORDER BY v",
    "mixed": "SELECT v FROM t WHERE (v, b) IN (SELECT y, y AS y2 FROM s)",
    "mixed2": "SELECT v FROM t WHERE (a, b) IN (SELECT y, x FROM s)",
    "cte_shadow": "WITH s AS (SELECT a AS x FROM t) SELECT v FROM t WHERE (a, b) IN (SELECT x, y "
                  "FROM s)",
    "cte_shadow_outer": "WITH s AS (SELECT a AS x FROM t) SELECT v FROM (SELECT v, a, b, b AS y "
                        "FROM t) AS t2 WHERE (a, b) IN (SELECT x, y FROM s)",
    "grand": "SELECT w FROM s WHERE EXISTS (SELECT 1 FROM t WHERE (a, b) IN (SELECT a, b FROM t AS "
             "t3 WHERE t3.v = w))",
    "grand_qualified": "SELECT w FROM s WHERE EXISTS (SELECT 1 FROM t WHERE (a, b) IN (SELECT a, b "
                       "FROM t AS t3 WHERE t3.v = s.w))",
    "join_on": "SELECT t.v FROM t JOIN s ON (t.a, t.b) IN (SELECT x, y FROM s AS u) AND t.v = s.w "
               "ORDER BY t.v",
}


def main():
    assert duckdb.__version__ == "1.5.6", duckdb.__version__
    for threads in (1, 4):
        con = duckdb.connect()
        con.execute(f"SET threads = {threads}")
        con.execute("CREATE TABLE t (a INTEGER, b VARCHAR, v INTEGER)")
        con.executemany("INSERT INTO t VALUES (?, ?, ?)", T)
        con.execute("CREATE TABLE s (x INTEGER, y VARCHAR, w INTEGER)")
        con.executemany("INSERT INTO s VALUES (?, ?, ?)", S)
        for name, sql in QUERIES.items():
            try:
                rows = con.execute(sql).fetchall()
                out = ["|".join("NULL" if x is None else str(x) for x in r) for r in rows]
            except duckdb.Error as e:
                out = "ERROR " + str(e).splitlines()[0]
            print(threads, name, out)


if __name__ == "__main__":
    main()
