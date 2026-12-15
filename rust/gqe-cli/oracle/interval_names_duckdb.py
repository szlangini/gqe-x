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
    assert why, f"no expected message for {sql}"
    CASES.append((sql, why))


DIVERGENCES = []  # (sql, the DuckDB query whose rows GQE returns)


def diverge(sql, gqe_equivalent):
    DIVERGENCES.append((sql, gqe_equivalent))


NAME = "outside an interval literal, GQE reads interval only as a whole SELECT, GROUP BY or ORDER BY item"
BIND = "GQE does not plan a SELECT alias interval where a column, table or table alias named interval"

# --- `interval` as a name: the whole SELECT, GROUP BY or ORDER BY item (DuckDB: a column).
ok("SELECT interval FROM c ORDER BY k")
ok("SELECT INTERVAL FROM c ORDER BY k")
ok("SELECT Interval, k FROM c ORDER BY k")
ok("SELECT k, interval FROM c ORDER BY k")
ok("SELECT c.interval FROM c ORDER BY k")
ok("SELECT interval FROM c WHERE k > 2 ORDER BY k")
ok("SELECT count(*) FROM c GROUP BY interval ORDER BY 1")
ok("SELECT interval, count(*) FROM c GROUP BY interval ORDER BY interval")
ok("SELECT interval, s, count(*) FROM c GROUP BY interval, s ORDER BY interval, s")
ok("SELECT k FROM c ORDER BY interval, k")
ok("SELECT k FROM c ORDER BY interval ASC, k")
ok("SELECT k FROM c ORDER BY interval DESC NULLS LAST, k")
ok("SELECT k FROM c ORDER BY interval ASC NULLS FIRST, k")
ok("SELECT k FROM c ORDER BY interval NULLS FIRST, k LIMIT 1")
ok("SELECT x FROM (SELECT k AS x FROM c ORDER BY interval, k LIMIT 2) AS q ORDER BY x")
ok("SELECT interval FROM c UNION ALL SELECT k FROM d ORDER BY 1")
# Quoted "interval" and qualified c.interval: names as before, anywhere.
ok('SELECT "interval" FROM c ORDER BY k')
ok('SELECT "interval" + 1, "interval" * 2 FROM c WHERE "interval" > 15 ORDER BY k')
ok('SELECT c."interval" * 2 FROM c ORDER BY k')
reject("SELECT c.interval * 2 FROM c", NAME)
reject("SELECT max(c.interval) FROM c", NAME)
reject("SELECT k FROM c ORDER BY c.interval, k", NAME)
reject("SELECT count(*) FROM c GROUP BY c.interval", NAME)
ok('SELECT k FROM c ORDER BY "interval" + 0, k')
# --- `interval` as a table name or table alias (FROM: names as before).
ok("SELECT x FROM interval ORDER BY x")
reject("SELECT interval.x FROM interval ORDER BY 1", NAME)
ok('SELECT "interval".x FROM interval ORDER BY 1')
ok("SELECT i.x FROM interval AS i ORDER BY 1")
reject("SELECT interval.k FROM c AS interval ORDER BY 1", NAME)
ok("SELECT interval FROM c AS interval ORDER BY k")
# --- `interval` as a SELECT alias where no column, table or table alias is named interval: the
# Trading shape (DuckDB and DataFusion: the alias).
ok("SELECT k % 2 AS interval, count(*) AS m FROM d GROUP BY interval ORDER BY interval")
ok("SELECT k % 2 AS interval, s, count(*) AS m FROM d GROUP BY interval, s ORDER BY interval, s")
ok("SELECT k % 2 AS interval, count(*) AS m FROM d GROUP BY interval ORDER BY interval DESC")
ok("SELECT k AS interval FROM d ORDER BY interval DESC")
ok('SELECT k AS "interval" FROM d ORDER BY interval')
ok('SELECT k AS "INTERVAL" FROM d ORDER BY 1')
ok("WITH w AS (SELECT k AS interval FROM d) SELECT interval FROM w ORDER BY interval")
ok("SELECT k, interval FROM (SELECT k, k * 2 AS interval FROM d) AS q ORDER BY interval")
# A name that is a SELECT alias and a table alias but not `interval`: unchanged (Codex r1).
ok("SELECT n AS n FROM c AS n GROUP BY n ORDER BY n")
# --- A SELECT alias interval with a column, table or table alias named interval in scope.
reject("SELECT k AS interval FROM c ORDER BY interval", BIND)
reject("SELECT k AS interval FROM c GROUP BY interval, k ORDER BY k", BIND)
reject('SELECT k AS "INTERVAL" FROM c ORDER BY interval, k LIMIT 1', BIND)  # Codex r1
reject('SELECT k AS "Interval" FROM c ORDER BY 1', BIND)
reject("SELECT max(k) AS interval, s FROM c GROUP BY s ORDER BY interval", BIND)
reject("SELECT x AS interval FROM interval ORDER BY interval", BIND)
reject("SELECT x AS interval FROM interval GROUP BY interval ORDER BY interval", BIND)
reject("SELECT k AS interval FROM d AS interval ORDER BY 1", BIND)
reject('SELECT k AS interval FROM d AS "INTERVAL" ORDER BY 1', BIND)
reject("SELECT k AS interval FROM d JOIN c USING (k) ORDER BY 1", BIND)
reject("SELECT k AS interval FROM (SELECT * FROM c) AS q ORDER BY 1", BIND)
reject("SELECT q.k AS interval FROM (SELECT k, n AS interval FROM c) AS q ORDER BY 1", BIND)
reject("SELECT k AS interval FROM c GROUP BY k HAVING interval > 1 ORDER BY k", NAME)
# --- `interval` anywhere else: rejected while parsing (DuckDB reads a column, or fails).
reject("SELECT interval ISNULL, interval NOTNULL FROM c ORDER BY k", NAME)  # Codex r1
reject("SELECT interval IS NULL FROM c", NAME)
reject("SELECT interval + 1 FROM c ORDER BY k", NAME)
reject("SELECT interval - 1 FROM c ORDER BY k", NAME)
reject("SELECT interval -1 FROM c ORDER BY k", NAME)
reject("SELECT interval * 2 FROM c", NAME)
reject("SELECT -interval FROM c", NAME)
reject("SELECT +interval FROM c", NAME)
reject("SELECT k AS interval FROM d ORDER BY +interval, k LIMIT 1", NAME)
reject("SELECT k AS interval FROM c ORDER BY +interval, k LIMIT 1", NAME)  # Codex r1
reject("SELECT min(k) AS interval FROM c GROUP BY interval * 2 ORDER BY interval * 2 LIMIT 1", NAME)  # Codex r1
reject("SELECT k AS interval FROM d ORDER BY interval + 0", NAME)
reject("SELECT (interval) FROM c", NAME)
reject("SELECT max(interval) FROM c", NAME)
reject("SELECT coalesce(interval, 0) FROM c", NAME)
reject("SELECT interval::VARCHAR FROM c", NAME)
reject("SELECT CAST(interval AS VARCHAR) FROM c", NAME)
reject("SELECT interval = 10 FROM c", NAME)
reject("SELECT interval BETWEEN 15 AND 25 FROM c", NAME)
reject("SELECT interval IN (10, 30) FROM c", NAME)
# Inside CASE, sqlparser reports its own error after the rejection.
reject("SELECT CASE interval WHEN 10 THEN 1 END FROM c", "Expected: end of statement, found: interval")
reject("SELECT CASE WHEN k > 1 THEN interval ELSE 0 END FROM c", "Expected: end of statement, found: k")
reject("SELECT interval AS x FROM c ORDER BY k", NAME)
reject("SELECT interval x FROM c ORDER BY k", NAME)
reject("SELECT k FROM c WHERE interval > 15", NAME)
reject("SELECT k FROM c GROUP BY k HAVING max(interval) > 15", NAME)
reject("SELECT count(*) FROM c GROUP BY interval * 2", NAME)
reject("SELECT count(*) FROM c GROUP BY (interval)", NAME)
reject("SELECT k FROM c ORDER BY interval + 0, k", NAME)
reject("SELECT k FROM c ORDER BY (interval), k", NAME)
reject("SELECT k FROM c ORDER BY -interval, k", NAME)
reject("SELECT sum(k) OVER (ORDER BY interval, k) FROM c ORDER BY k", NAME)
reject("SELECT k FROM c GROUP BY ROLLUP (interval, k)", NAME)
reject("SELECT k FROM c ORDER BY interval COLLATE nocase, k", NAME)
# Units and other words after INTERVAL (DuckDB syntax errors), including plural units that are no
# sqlparser keyword (Codex r1).
reject("SELECT interval hour FROM c", NAME)
reject("SELECT interval HOURS FROM c", NAME)
reject("SELECT interval quarters FROM c", NAME)
reject("SELECT interval centuries FROM c", NAME)
reject("SELECT interval millennia FROM c", NAME)
reject("SELECT interval decades FROM c", NAME)
reject("SELECT interval + 1 decades FROM c", NAME)
reject("SELECT k FROM c ORDER BY interval hour", NAME)
reject("SELECT interval 1.5 HOUR FROM c", NAME)
reject("SELECT interval -1 HOUR FROM c", NAME)
reject("SELECT interval +1 HOUR FROM c", NAME)
reject("SELECT interval NULL FROM c", NAME)
reject("SELECT interval true FROM c", NAME)
reject("SELECT INTERVAL k HOUR FROM c", NAME)
reject("SELECT interval N'1 day' FROM c", NAME)
reject("SELECT interval X'01' FROM c", NAME)
# `interval` as an implicit alias: a DuckDB syntax error.
reject("SELECT k interval FROM c", "sql parser error: Expected: end of statement, found: interval")
ok("SELECT k x FROM c ORDER BY k")
# --- INTERVAL literals: parsed as before (DuckDB: before a string, an integer or `(`).
ok("SELECT k FROM c WHERE DATE '2016-01-01' + INTERVAL '1 day' = DATE '2016-01-02' ORDER BY k")
ok("SELECT k FROM c WHERE DATE '2016-01-01' + INTERVAL 1 DAY = DATE '2016-01-02' ORDER BY k")
ok("SELECT k FROM c WHERE DATE '2016-01-01' + INTERVAL '1' DAY = DATE '2016-01-02' ORDER BY k")
ok("SELECT k FROM c WHERE DATE '2016-01-01' + interval '1 day' > DATE '2016-01-01' ORDER BY k")
# Literals with ( are parsed as before and rejected by the interval checks of F2.
F2 = "it accepts only INTERVAL '<n> <unit>' and INTERVAL '<n>' <unit> with an integer n"
reject("SELECT k FROM c WHERE DATE '2016-01-01' + INTERVAL (1) DAY = DATE '2016-01-02'", F2)
reject("SELECT interval(k) FROM c", "GQE does not support the interval INTERVAL (k): " + F2)
reject("SELECT interval (k) DAY FROM c", "GQE does not support the interval INTERVAL (k) DAY: " + F2)
# --- Class B, pre-existing (KNOWN-GQE-LIMITS B-11): DuckDB sorts NULLs last for DESC too,
# DataFusion first. GQE's result is DuckDB's for the query with NULLS FIRST.
diverge("SELECT k FROM c ORDER BY interval DESC, k LIMIT 1",
        "SELECT k FROM c ORDER BY interval DESC NULLS FIRST, k LIMIT 1")
diverge("SELECT k FROM c ORDER BY n DESC, k",
        "SELECT k FROM c ORDER BY n DESC NULLS FIRST, k")


ARROW = {"BIGINT": "Int64", "INTEGER": "Int32", "VARCHAR": "Utf8", "BOOLEAN": "Boolean",
         "DOUBLE": "Float64"}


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
    w("/// (SQL, Ok((DuckDB's result types as Arrow types, its rows in its order, or sorted without")
    w("/// ORDER BY)), or Err(the text of GQE's planning error)).")
    w("pub(crate) const CASES: &[(&str, Result<(&[&str], &[&str]), &str>)] = &[")
    for sql, why in CASES:
        try:
            result = con.execute(sql)
            types = [ARROW.get(str(d[1]), str(d[1])) for d in result.description]
            rows = result.fetchall()
            text = ["|".join(value(v) for v in r) for r in rows]
            if "ORDER BY" not in sql.upper():
                text.sort()
            duck = None
        except duckdb.Error as e:
            text, duck = None, str(e).splitlines()[0]
        if why is None:
            if duck is not None:
                raise SystemExit(f"DuckDB fails an ok case: {sql}: {duck}")
            w(f"    // DuckDB: {text}")
            w(f"    ({rust_str(sql)}, Ok((&[{', '.join(rust_str(t) for t in types)}], "
              f"&[{', '.join(rust_str(t) for t in text)}]))),")
        else:
            w(f"    // DuckDB: {duck if duck is not None else text}")
            w(f"    ({rust_str(sql)}, Err({rust_str(why)})),")
    w("];")
    w("")
    w("/// Known class B divergences: (SQL, DuckDB's rows, DuckDB's rows of the query that GQE")
    w("/// answers instead).")
    w("pub(crate) const DIVERGENCES: &[(&str, &[&str], &[&str])] = &[")
    for sql, equivalent in DIVERGENCES:
        duck = ["|".join(value(v) for v in r) for r in con.execute(sql).fetchall()]
        gqe = ["|".join(value(v) for v in r) for r in con.execute(equivalent).fetchall()]
        assert duck != gqe, sql
        w(f"    // GQE answers {equivalent}")
        w(f"    ({rust_str(sql)}, &[{', '.join(rust_str(t) for t in duck)}], "
          f"&[{', '.join(rust_str(t) for t in gqe)}]),")
    w("];")
    print("\n".join(out))


if __name__ == "__main__":
    main()
