#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Generates src/interval_names_oracle.rs: DuckDB 1.5.6 results of SQL in which `interval` is a
name (column, table, alias) or an interval literal, and of SELECT aliases that are also input
columns (src/sql_dialect.rs, validate::check_order_by_aliases).

Tables (the same rows in GQE):
  c("interval" BIGINT, k BIGINT, s VARCHAR, n BIGINT): interval and n descend while k ascends,
    so any confusion between an alias and an input column changes the order;
  d(k BIGINT, s VARCHAR): no column named interval, so `interval` can only be an alias;
  "interval"(x BIGINT): a table named interval.

An ok case records DuckDB's rows as '|'-joined values, in DuckDB's order for a query with ORDER BY
and sorted otherwise. A REJECT case must be a planning error in GQE whose message contains the
given text; DuckDB's result (often an error too) is written as a comment.

Run (from rust/gqe-cli), offline:
  experiment/guard/limited.sh --mem 8G -- <duckdb 1.5.6 venv>/bin/python -I \
      oracle/interval_names_duckdb.py > src/interval_names_oracle.rs
"""

import duckdb

C_ROWS = [(30, 1, "a", 30), (20, 2, "b", 20), (10, 3, "c", 10), (10, 4, "d", 10), (None, 5, None, None)]
D_ROWS = [(1, "a"), (2, "b"), (3, "a"), (4, None)]
INTERVAL_ROWS = [(42,), (7,)]

CASES = []  # (sql, None for ok | expected planning-error text)


def ok(sql):
    CASES.append((sql, None))


def reject(sql, why):
    CASES.append((sql, why))


# --- `interval` as a column (DuckDB: a column reference before any token that does not start an
# interval literal).
ok("SELECT interval FROM c ORDER BY k")
ok("SELECT INTERVAL FROM c ORDER BY k")
ok("SELECT Interval, k FROM c ORDER BY k")
ok('SELECT "interval" FROM c ORDER BY k')
ok("SELECT c.interval FROM c ORDER BY k")
ok("SELECT (interval) FROM c ORDER BY k")
ok("SELECT interval + 1 FROM c ORDER BY k")
ok("SELECT interval - 1 FROM c ORDER BY k")
ok("SELECT interval -1 FROM c ORDER BY k")
ok("SELECT interval * 2, interval % 7 FROM c ORDER BY k")
ok("SELECT -interval FROM c ORDER BY k")
ok("SELECT interval = 10, interval < 20, interval <> 10 FROM c ORDER BY k")
ok("SELECT interval IS NULL, interval IS NOT NULL FROM c ORDER BY k")
ok("SELECT interval BETWEEN 15 AND 25 FROM c ORDER BY k")
ok("SELECT interval IN (10, 30), interval NOT IN (10) FROM c ORDER BY k")
ok("SELECT CAST(interval AS VARCHAR) FROM c ORDER BY k")
ok("SELECT interval::VARCHAR FROM c ORDER BY k")
ok("SELECT interval AS x FROM c ORDER BY k")
ok("SELECT interval x FROM c ORDER BY k")
ok("SELECT CASE WHEN k > 1 THEN interval ELSE 0 END FROM c ORDER BY k")
ok("SELECT CASE interval WHEN 10 THEN 1 END FROM c ORDER BY k")
ok("SELECT interval FROM c WHERE interval > 15 ORDER BY k")
ok("SELECT interval FROM c WHERE k > 1 AND interval > 15 ORDER BY k")
ok("SELECT count(*) FROM c GROUP BY interval ORDER BY 1")
ok("SELECT interval, count(*) FROM c GROUP BY interval, s ORDER BY interval, s")
ok("SELECT max(interval), min(k) FROM c")
ok("SELECT k FROM c ORDER BY interval, k")
ok("SELECT k FROM c ORDER BY interval DESC NULLS LAST, k")
ok("SELECT k FROM c ORDER BY interval + 0, k")
ok("SELECT sum(k) OVER (ORDER BY interval, k) FROM c ORDER BY k")
# --- `interval` as a table name or table alias.
ok("SELECT x FROM interval ORDER BY x")
ok("SELECT interval.x FROM interval ORDER BY 1")
ok("SELECT i.x FROM interval AS i ORDER BY 1")
ok("SELECT interval.k FROM c AS interval ORDER BY 1")
# --- `interval` as a SELECT alias (the Trading shape: `time_bucket(…) AS interval … GROUP BY
# interval ORDER BY interval`).
ok("SELECT k % 2 AS interval, count(*) AS m FROM d GROUP BY interval ORDER BY interval")
ok("SELECT k % 2 AS interval, s, count(*) AS m FROM d GROUP BY interval, s ORDER BY interval, s")
ok("SELECT k % 2 AS interval, count(*) AS m FROM d GROUP BY interval ORDER BY interval DESC")
ok("SELECT k AS interval FROM d ORDER BY interval + 0")
ok("SELECT x AS interval FROM interval ORDER BY interval")
ok("SELECT x AS interval FROM interval GROUP BY x ORDER BY interval")
ok("SELECT interval FROM c AS interval ORDER BY k")
ok("WITH w AS (SELECT k AS interval FROM d) SELECT interval FROM w ORDER BY interval")
ok("SELECT k, interval FROM (SELECT k, k * 2 AS interval FROM d) AS q ORDER BY interval")
# --- A SELECT alias that is also an input column.
# Bare ORDER BY name: the alias in DuckDB and DataFusion.
ok("SELECT k AS interval FROM c ORDER BY interval")
ok("SELECT k AS interval FROM c ORDER BY interval DESC")
ok("SELECT k AS interval FROM c ORDER BY (interval)")
ok("SELECT k * 10 AS interval FROM c ORDER BY interval")
ok("SELECT max(k) AS interval, s FROM c GROUP BY s ORDER BY interval")
ok("SELECT k AS n FROM c ORDER BY n")
ok("SELECT k AS n FROM c ORDER BY n DESC")
# GROUP BY and WHERE: the input column in both.
ok("SELECT k AS interval FROM c GROUP BY interval, k ORDER BY k")
ok("SELECT max(k) AS interval FROM c GROUP BY interval ORDER BY 1")
ok("SELECT max(k) AS n FROM c GROUP BY n + 0 ORDER BY 1")
ok("SELECT k AS interval FROM c WHERE interval > 15 ORDER BY k")
ok("SELECT k AS n FROM c WHERE n > 15 ORDER BY k")
# An ORDER BY expression: the input column in DuckDB, the alias in DataFusion.
ALIAS = "is both a SELECT alias and an input column"
reject("SELECT k AS interval FROM c ORDER BY interval + 0", ALIAS)
reject("SELECT k AS interval FROM c ORDER BY -interval", ALIAS)
reject("SELECT k AS n FROM c ORDER BY n + 0, k", ALIAS)
reject("SELECT k AS n FROM c ORDER BY abs(n)", ALIAS)
reject("SELECT k AS n, n AS k FROM c ORDER BY k + 0", ALIAS)
reject("SELECT DISTINCT k AS n FROM c ORDER BY n + 0", ALIAS)
reject("SELECT k AS n FROM (SELECT * FROM c) AS x ORDER BY n + 0", ALIAS)
reject("SELECT k AS n FROM c ORDER BY CASE WHEN n > 15 THEN 0 ELSE 1 END, k", ALIAS)
# HAVING: the alias in DuckDB; DataFusion fails.
reject("SELECT k AS interval FROM c GROUP BY k HAVING interval > 1 ORDER BY k",
       "Column in HAVING must be in GROUP BY")
reject("SELECT max(k) AS n FROM c GROUP BY s HAVING n > 1 ORDER BY 1",
       "Column in HAVING must be in GROUP BY")
# DuckDB errors that GQE must not plan either.
reject("SELECT k AS interval FROM c GROUP BY interval", "must be in GROUP BY")
reject("SELECT k FROM d GROUP BY k, interval", "interval")
# A SELECT alias named like a table of the FROM clause: DuckDB reads the name as that table's row
# in GROUP BY and ORDER BY expressions (column first, then table row, then alias).
TABLE = "a table of the FROM clause has the same name"
reject("SELECT x AS interval FROM interval GROUP BY interval ORDER BY interval", TABLE)
reject("SELECT k AS d FROM d GROUP BY d", TABLE)
reject("SELECT k AS d FROM d ORDER BY d + 0", TABLE)
reject("SELECT k AS e FROM d AS e GROUP BY e", TABLE)
ok("SELECT k AS d FROM d ORDER BY d")
# --- INTERVAL literals (DuckDB: before a string, an integer or `(`).
ok("SELECT k FROM c WHERE DATE '2016-01-01' + INTERVAL '1 day' = DATE '2016-01-02' ORDER BY k")
ok("SELECT k FROM c WHERE DATE '2016-01-01' + INTERVAL 1 DAY = DATE '2016-01-02' ORDER BY k")
ok("SELECT k FROM c WHERE DATE '2016-01-01' + INTERVAL '1' DAY = DATE '2016-01-02' ORDER BY k")
ok("SELECT k FROM c WHERE DATE '2016-01-01' + interval '1 day' > DATE '2016-01-01' ORDER BY k")
# --- Forms that DuckDB rejects (or reads otherwise), rejected while parsing.
reject("SELECT interval hour FROM c", "DuckDB rejects INTERVAL before a unit")
reject("SELECT interval HOURS FROM c", "DuckDB rejects INTERVAL before a unit")
reject("SELECT k FROM c ORDER BY interval hour", "DuckDB rejects INTERVAL before a unit")
reject("SELECT interval 1.5 HOUR FROM c", "non-integer number")
reject("SELECT interval -1 HOUR FROM c", "signed number and a unit after INTERVAL")
reject("SELECT interval +1 HOUR FROM c", "signed number and a unit after INTERVAL")
reject("SELECT interval NULL FROM c", "before NULL, TRUE or FALSE")
reject("SELECT interval true FROM c", "before NULL, TRUE or FALSE")
reject("SELECT INTERVAL k HOUR FROM c", "GQE cannot parse the SQL text")
reject("SELECT k interval FROM c", "GQE cannot parse the SQL text")
reject("SELECT k hour FROM c", "GQE cannot parse the SQL text")
reject("SELECT interval - 1 hour FROM c", "GQE cannot parse the SQL text")
ok("SELECT k x FROM c ORDER BY k")
ok("SELECT k epoch FROM c ORDER BY k")
reject("SELECT interval(k) FROM c", "")
reject("SELECT interval (k) DAY FROM c", "")


def value(v):
    if v is None:
        return "NULL"
    if isinstance(v, bool):
        return "true" if v else "false"
    return str(v)


def rust_str(s):
    return '"' + s.replace("\\", "\\\\").replace('"', '\\"') + '"'


def main():
    con = duckdb.connect()
    con.execute("SET threads = 1")
    con.execute('CREATE TABLE c ("interval" BIGINT, k BIGINT, s VARCHAR, n BIGINT)')
    con.executemany("INSERT INTO c VALUES (?, ?, ?, ?)", C_ROWS)
    con.execute("CREATE TABLE d (k BIGINT, s VARCHAR)")
    con.executemany("INSERT INTO d VALUES (?, ?)", D_ROWS)
    con.execute('CREATE TABLE "interval" (x BIGINT)')
    con.executemany('INSERT INTO "interval" VALUES (?)', INTERVAL_ROWS)
    out = []
    w = out.append
    w("// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.")
    w("// SPDX-License-Identifier: Apache-2.0")
    w(f"// @generated by oracle/interval_names_duckdb.py with DuckDB {duckdb.__version__}; do not edit.")
    w("")
    w("/// The rows of c(\"interval\", k, s, n).")
    w("pub(crate) const C_ROWS: &[(Option<i64>, i64, Option<&str>, Option<i64>)] = &[")
    for (i, k, s, n) in C_ROWS:
        opt = lambda x: "None" if x is None else f"Some({x})"
        w(f"    ({opt(i)}, {k}, {'None' if s is None else 'Some(' + rust_str(s) + ')'}, {opt(n)}),")
    w("];")
    w("/// The rows of d(k, s).")
    w("pub(crate) const D_ROWS: &[(i64, Option<&str>)] = &[")
    for (k, s) in D_ROWS:
        w(f"    ({k}, {'None' if s is None else 'Some(' + rust_str(s) + ')'}),")
    w("];")
    w("/// The rows of \"interval\"(x).")
    w("pub(crate) const INTERVAL_ROWS: &[i64] = &[" + ", ".join(str(x) for (x,) in INTERVAL_ROWS) + "];")
    w("")
    w("/// (SQL, DuckDB's rows in its order, or sorted without ORDER BY; or the text of GQE's planning")
    w("/// error).")
    w("pub(crate) const CASES: &[(&str, Result<&[&str], &str>)] = &[")
    for sql, why in CASES:
        try:
            rows = con.execute(sql).fetchall()
            text = [ "|".join(value(v) for v in r) for r in rows ]
            if "ORDER BY" not in sql.upper():
                text.sort()
            duck = None
        except Exception as e:  # noqa: BLE001
            text, duck = None, str(e).splitlines()[0]
        if why is None:
            if duck is not None:
                raise SystemExit(f"DuckDB fails an ok case: {sql}: {duck}")
            w(f"    // DuckDB: {text}")
            w(f"    ({rust_str(sql)}, Ok(&[{', '.join(rust_str(t) for t in text)}])),")
        else:
            w(f"    // DuckDB: {duck if duck is not None else text}")
            w(f"    ({rust_str(sql)}, Err({rust_str(why)})),")
    w("];")
    print("\n".join(out))


if __name__ == "__main__":
    main()
