# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""b094 triage (SNB bi-14a/b): the DuckDB 1.5.6 results of ExecutesCorrelatedSubqueriesOverSelfJoins
in flight_sql_tpch_test.cpp and of rust/gqe-cli/tests/correlated_names.rs, over this fixture.

bi-14's `EXISTS (SELECT 1 FROM Message m, Message r WHERE m.MessageId = r.ParentMessageId AND
Person1Id = r.CreatorPersonId AND Person2Id = m.CreatorPersonId ...)` correlates through two inner
columns of one name, r.CreatorPersonId and m.CreatorPersonId. DataFusion 52.5's decorrelation
(and GQE's F25b marks, built the same way) re-qualifies the pulled-up columns by the subquery
alias only (`__correlated_sq_1.creatorpersonid`), so both join keys name one column and the other
correlation is lost: bi-14's reply scores were 0. Each case correlates a self-join of nation
through two columns named n_nationkey: a mark in an aggregate's CASE with a nested EXISTS on one of
them (bi-14's shape), EXISTS and NOT EXISTS in a WHERE (semi and anti joins), EXISTS under OR (a
mark from a filter), an IN whose output column has the name of a correlated column, an EXISTS over
a derived table, and a scalar subquery with an aggregate. b094 r2: a depth-2 predicate that tells r
from m, a nested subquery that binds r again, an aggregate over both renamed columns, and an EXISTS
and a scalar subquery whose output column has a correlated column's name. b094 r3: a derived table
in a nested subquery that binds r again only within itself.

For a pair (a, b) in one region, the subquery holds iff r = a, m = b and a.n_regionkey =
b.n_nationkey. With the lost correlation it holds iff a = b and a.n_nationkey < 5.

Run: python -I b094_correlated_name_collisions_duckdb.py [FIXTURE_DIR] (default: this directory).
Prints the SQL and the `exact_case` entries (gqe-cli's arrow pretty table). Every ORDER BY is
total.
"""

import os
import sys

import duckdb

PAIRS = "FROM nation a JOIN nation b ON a.n_regionkey = b.n_regionkey"
CORRELATED = ("SELECT 1 FROM nation m, nation r WHERE m.n_nationkey = r.n_regionkey AND "
              "a.n_nationkey = r.n_nationkey AND b.n_nationkey = m.n_nationkey")

CASES = [
    ("b094_mark_in_aggregate",
     "SELECT a.n_regionkey AS g, sum(CASE WHEN EXISTS (" + CORRELATED + " AND EXISTS (SELECT 1 "
     "FROM nation x WHERE x.n_nationkey = r.n_nationkey AND x.n_regionkey < 5)) THEN 4 ELSE 0 END) "
     "AS score, count(*) AS pairs " + PAIRS + " GROUP BY a.n_regionkey ORDER BY g"),
    ("b094_semi",
     "SELECT a.n_regionkey AS g, count(*) AS hits " + PAIRS + " WHERE EXISTS (" + CORRELATED
     + ") GROUP BY a.n_regionkey ORDER BY g"),
    ("b094_anti",
     "SELECT a.n_regionkey AS g, count(*) AS misses " + PAIRS + " WHERE NOT EXISTS ("
     + CORRELATED + ") GROUP BY a.n_regionkey ORDER BY g"),
    ("b094_mark_in_filter",
     "SELECT a.n_regionkey AS g, count(*) AS hits " + PAIRS + " WHERE a.n_nationkey < 0 OR "
     "EXISTS (" + CORRELATED + ") GROUP BY a.n_regionkey ORDER BY g"),
    ("b094_in_output_name",
     "SELECT a.n_regionkey AS g, count(*) AS hits " + PAIRS + " WHERE a.n_nationkey IN (SELECT "
     "r.n_nationkey FROM nation m, nation r WHERE m.n_nationkey = r.n_regionkey AND "
     "b.n_nationkey = m.n_nationkey) GROUP BY a.n_regionkey ORDER BY g"),
    ("b094_derived_table",
     "SELECT a.n_regionkey AS g, count(*) AS hits " + PAIRS + " WHERE EXISTS (SELECT 1 FROM "
     "(SELECT n_nationkey FROM nation) m, nation r WHERE m.n_nationkey = r.n_regionkey AND "
     "a.n_nationkey = r.n_nationkey AND b.n_nationkey = m.n_nationkey) GROUP BY a.n_regionkey "
     "ORDER BY g"),
    ("b094_scalar",
     "SELECT a.n_nationkey AS k, (SELECT max(r.n_regionkey) FROM nation m, nation r WHERE "
     "m.n_nationkey = r.n_regionkey AND a.n_regionkey = m.n_nationkey AND a.n_nationkey = "
     "r.n_nationkey) AS v FROM nation a WHERE a.n_nationkey < 8 ORDER BY k"),
    # b094 r2: a depth-2 predicate that reads r (r = a may exceed 4, m never does)
    ("b094_nested_binding",
     "SELECT a.n_regionkey AS g, sum(CASE WHEN EXISTS (" + CORRELATED + " AND EXISTS (SELECT 1 "
     "FROM nation x WHERE x.n_nationkey = r.n_nationkey AND x.n_nationkey > 4)) THEN 1 ELSE 0 END) "
     "AS hits " + PAIRS + " GROUP BY a.n_regionkey ORDER BY g"),
    # b094 r2: a nested subquery binds r again; the depth-3 reference reads that r
    ("b094_shadowed_binding",
     "SELECT a.n_regionkey AS g, count(*) AS hits " + PAIRS + " WHERE EXISTS (" + CORRELATED
     + " AND EXISTS (SELECT 1 FROM nation r WHERE r.n_regionkey = m.n_regionkey AND EXISTS "
     "(SELECT 1 FROM nation y WHERE y.n_regionkey = r.n_nationkey))) GROUP BY a.n_regionkey "
     "ORDER BY g"),
    # b094 r2: an aggregate over both renamed columns
    ("b094_scalar_aggregate",
     "SELECT a.n_nationkey AS k, (SELECT sum(m.n_nationkey * 100 + r.n_nationkey) FROM nation m, "
     "nation r WHERE m.n_nationkey = r.n_regionkey AND a.n_regionkey = m.n_nationkey AND "
     "a.n_nationkey = r.n_nationkey) AS v FROM nation a WHERE a.n_nationkey < 8 ORDER BY k"),
    # b094 r2: an EXISTS whose output column has the correlated column's name
    ("b094_exists_output_name",
     "SELECT count(*) AS c FROM nation a WHERE EXISTS (SELECT r.n_nationkey FROM nation m, nation "
     "r WHERE m.n_nationkey = a.n_nationkey AND m.n_regionkey = r.n_nationkey)"),
    # b094 r2: a scalar subquery whose output alias has the correlated column's name
    ("b094_scalar_output_name",
     "SELECT a.n_nationkey AS k, (SELECT max(r.n_regionkey) AS n_nationkey FROM nation r WHERE "
     "r.n_nationkey = a.n_nationkey + 1) AS v FROM nation a WHERE a.n_nationkey < 8 ORDER BY k"),
    # b094 r3: a derived table in a nested subquery binds r again only within itself; the nested
    # subquery's own reference reads the outer r (as b094_nested_binding)
    ("b094_derived_table_rebinding",
     "SELECT a.n_regionkey AS g, sum(CASE WHEN EXISTS (" + CORRELATED + " AND EXISTS (SELECT 1 "
     "FROM (SELECT r.n_nationkey FROM nation r WHERE r.n_nationkey > 4) x WHERE x.n_nationkey = "
     "r.n_nationkey)) THEN 1 ELSE 0 END) AS hits " + PAIRS + " GROUP BY a.n_regionkey ORDER BY g"),
    ("b094_derived_table_rebinding_semi",
     "SELECT a.n_regionkey AS g, count(*) AS hits " + PAIRS + " WHERE EXISTS (" + CORRELATED
     + " AND EXISTS (SELECT 1 FROM (SELECT r.n_nationkey FROM nation r WHERE r.n_nationkey > 4) x "
     "WHERE x.n_nationkey = r.n_nationkey)) GROUP BY a.n_regionkey ORDER BY g"),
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
        con.execute(
            f"CREATE VIEW {table} AS SELECT * FROM read_parquet('{fixture}/{table}/*.parquet')")
    for name, sql in CASES:
        result = con.execute(sql)
        columns = [d[0] for d in result.description]
        rows = result.fetchall()
        print(f"// {name}")
        print(sql)
        print("\n".join(f'"{line}\\n"' for line in pretty(columns, rows)))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(os.path.abspath(__file__)))
