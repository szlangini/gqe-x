#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""DuckDB 1.5.6 rows of the cases of tests/semi_pushdown.rs (build-095, SNB bi-15a/b's `mm`).

DuckDB holds knows(p1 BIGINT, p2 BIGINT), msg(id BIGINT, creator BIGINT, parent BIGINT, forum
BIGINT) and forum(id BIGINT, d BIGINT) with the rows below (the same as the test's MemTables).
Rows are '|'-joined, NULL as "NULL", in DuckDB's order (every case orders its rows totally or
has one row). Asserts that 1 and 4 threads agree.

Run (from rust/gqe-cli), offline:
  experiment/guard/limited.sh --mem 8G -- <duckdb 1.5.6 venv>/bin/python -I -B \
      oracle/semi_pushdown_duckdb.py
"""

import duckdb

KNOWS = [(1, 2), (2, 1), (1, 3), (3, 1), (2, 3), (3, 2), (3, 4), (4, 3), (5, None), (None, 1)]
MSG = [
    (10, 1, None, 100), (11, 2, 10, 100), (12, 3, 10, 101), (13, 1, 12, 102),
    (14, 4, 12, 101), (15, 3, 14, None), (16, 2, None, 103), (17, 1, 16, 103),
    (18, None, 10, 100), (19, 3, 11, 100), (20, 2, 13, 102),
]
FORUM = [(100, 2), (101, 5), (102, 7), (103, 3), (103, 3), (None, 9)]

CASES = [
    # bi-15's mm: both EXISTS read one side of the inner joins each.
    ("mm",
     "SELECT least(m.creator, r.creator) AS s, greatest(m.creator, r.creator) AS d, count(*) AS "
     "c FROM knows AS p, msg AS m, msg AS r WHERE p.p1 = m.creator AND p.p2 = r.creator AND "
     "r.parent = m.id AND EXISTS (SELECT * FROM forum AS f WHERE f.id = m.forum AND f.d BETWEEN "
     "2 AND 5) AND EXISTS (SELECT * FROM forum AS f WHERE f.id = r.forum AND f.d BETWEEN 2 AND "
     "5) GROUP BY s, d ORDER BY s, d"),
    # NOT EXISTS on the right input, duplicate forum rows.
    ("anti_right",
     "SELECT p.p1, p.p2, m.id FROM knows AS p JOIN msg AS m ON p.p1 = m.creator WHERE NOT "
     "EXISTS (SELECT 1 FROM forum AS f WHERE f.id = m.forum AND f.d > 3) ORDER BY p.p1, p.p2, "
     "m.id"),
    # IN on the left input; the subquery has duplicates.
    ("semi_left",
     "SELECT p.p1, p.p2, m.id FROM knows AS p JOIN msg AS m ON p.p1 = m.creator WHERE p.p2 IN "
     "(SELECT m2.creator FROM msg AS m2 WHERE m2.forum = 100) ORDER BY p.p1, p.p2, m.id"),
    # A correlation over both inputs stays above the join.
    ("semi_both_sides",
     "SELECT p.p1, p.p2, m.id FROM knows AS p JOIN msg AS m ON p.p1 = m.creator WHERE EXISTS "
     "(SELECT 1 FROM forum AS f WHERE f.id = m.forum AND f.d > p.p2) ORDER BY p.p1, p.p2, m.id"),
    # A residual on the semi join over one input's columns.
    ("semi_residual",
     "SELECT p.p1, m.id FROM knows AS p JOIN msg AS m ON p.p2 = m.creator WHERE EXISTS (SELECT "
     "1 FROM forum AS f WHERE f.id = m.forum AND f.d < m.id - 8) ORDER BY p.p1, m.id"),
    # Below a LEFT join's NULL-padded input the semi join is not moved.
    ("semi_over_left_join",
     "SELECT p.p1, p.p2, m.id FROM knows AS p LEFT JOIN msg AS m ON p.p2 = m.creator AND m.id > "
     "15 WHERE NOT EXISTS (SELECT 1 FROM forum AS f WHERE f.id = m.forum) ORDER BY p.p1, p.p2, "
     "m.id"),
    # Review follow-up (34c3bba): a cross join under a semi join over one side.
    ("cross_join",
     "SELECT p.p1, p.p2, m.id FROM knows AS p CROSS JOIN msg AS m WHERE EXISTS (SELECT 1 FROM "
     "forum AS f WHERE f.id = m.forum AND f.d = 7) AND p.p1 = 4 ORDER BY p.p1, p.p2, m.id"),
    # An inner join with a filter over both inputs and an EXISTS over one.
    ("both_sides_filter",
     "SELECT p.p1, p.p2, m.id FROM knows AS p JOIN msg AS m ON p.p1 = m.creator AND p.p2 + 10 < "
     "m.id WHERE EXISTS (SELECT 1 FROM forum AS f WHERE f.id = m.forum AND f.d < 6) ORDER BY "
     "p.p1, p.p2, m.id"),
    # NOT IN with a NULL in the subquery: no row (SQL's three-valued NOT IN). GQE's plan differs
    # before and after the semi pushdown alike (KNOWN-GQE-LIMITS B-27, class B).
    ("not_in_null",
     "SELECT p.p1, m.id FROM knows AS p JOIN msg AS m ON p.p1 = m.creator WHERE m.forum NOT IN "
     "(SELECT f.id FROM forum AS f) ORDER BY p.p1, m.id"),
    # NOT IN without a NULL on either side.
    ("not_in",
     "SELECT p.p1, m.id FROM knows AS p JOIN msg AS m ON p.p1 = m.creator WHERE m.forum IS NOT "
     "NULL AND m.forum NOT IN (SELECT f.id FROM forum AS f WHERE f.d > 3 AND f.id IS NOT NULL) "
     "ORDER BY p.p1, m.id"),
    # INTERSECT ALL of one inner input's column (multiset intersection: min of the counts). GQE's
    # semi join ignores the right multiplicity, before and after the pushdown (B-27, class B).
    ("intersect_all",
     "SELECT x FROM (SELECT m.forum AS x FROM knows AS p JOIN msg AS m ON p.p1 = m.creator "
     "INTERSECT ALL SELECT f.id FROM forum AS f) AS u ORDER BY x"),
    # A USING inner join under an EXISTS over one input.
    ("using_join",
     "SELECT q.p1, q.id FROM (SELECT p.p1, m.id, m.forum FROM knows AS p JOIN (SELECT creator AS "
     "p1, id, forum FROM msg) AS m USING (p1)) AS q WHERE EXISTS (SELECT 1 FROM forum AS f WHERE "
     "f.id = q.forum AND f.d >= 5) ORDER BY q.p1, q.id"),
    # A semi join inside a recursive term, over the join of the work table with a table.
    ("recursive",
     "WITH RECURSIVE t(k, d) AS (SELECT CAST(1 AS BIGINT), 0 UNION ALL SELECT p.p2, t.d + 1 FROM "
     "t JOIN knows AS p ON p.p1 = t.k WHERE t.d < 3 AND EXISTS (SELECT 1 FROM msg AS m WHERE "
     "m.creator = p.p2 AND m.forum = 100)) SELECT k, d, count(*) AS c FROM t GROUP BY k, d ORDER "
     "BY k, d"),
]


def rows(con, sql):
    out = []
    for row in con.execute(sql).fetchall():
        out.append("|".join("NULL" if v is None else str(v) for v in row))
    return out


def main():
    results = []
    for threads in (1, 4):
        con = duckdb.connect()
        con.execute(f"SET threads = {threads}")
        con.execute("CREATE TABLE knows (p1 BIGINT, p2 BIGINT)")
        con.execute("CREATE TABLE msg (id BIGINT, creator BIGINT, parent BIGINT, forum BIGINT)")
        con.execute("CREATE TABLE forum (id BIGINT, d BIGINT)")
        con.executemany("INSERT INTO knows VALUES (?, ?)", KNOWS)
        con.executemany("INSERT INTO msg VALUES (?, ?, ?, ?)", MSG)
        con.executemany("INSERT INTO forum VALUES (?, ?)", FORUM)
        results.append([(name, rows(con, sql)) for name, sql in CASES])
    assert results[0] == results[1], "1 and 4 threads differ"
    print(f"// duckdb {duckdb.__version__}")
    for name, r in results[0]:
        print(f'        // {name}\n        &{r!r},'.replace("'", '"'))


if __name__ == "__main__":
    main()
