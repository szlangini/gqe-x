#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Generates src/interval_names_oracle.rs: DuckDB 1.5.6 results of SQL with the word interval,
as an interval literal or as a name (src/sql_dialect.rs: GqeDialect, check_interval_names;
src/validate.rs: check_interval_scope).

GQE reads an unquoted `interval` as a name only in the Trading shape: the outermost SELECT
defines exactly one alias `interval` (of no column named interval), and a bare `interval` occurs
only as a whole GROUP BY item of that SELECT or a whole ORDER BY item of its query; every word
that folds to interval is written `interval` (unquoted, lower case) unless it starts an interval
literal; and no relation in the plan is named interval or has a column named interval, in any
case. Anything else with a name `interval` is rejected. Quoted "interval" outside such a
statement, `AS interval`, `FROM interval` and interval literals parse as at 3f30fdb.

Tables (the same rows in GQE):
  c("interval" BIGINT, k BIGINT, s VARCHAR, n BIGINT): interval and n descend while k ascends,
    so any confusion between an alias and an input column changes the order;
  d(k BIGINT, s VARCHAR): no column named interval;
  "interval"(x BIGINT): a table named interval.

An ok case records DuckDB's result types (as Arrow types) and rows as '|'-joined values, in
DuckDB's order for a query with ORDER BY and sorted otherwise. A rejected case must be a planning
error in GQE whose message contains the given (non-empty) text; DuckDB's result is written as a
comment. A divergence is a known class B difference (KNOWN-GQE-LIMITS), with the DuckDB query whose
rows GQE returns.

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


NAME = "outside an interval literal, GQE reads interval only as a whole GROUP BY or ORDER BY item of the outermost SELECT"
SHAPE = "GQE reads a bare interval only as a whole GROUP BY or ORDER BY item of the outermost SELECT, which defines exactly one alias interval"
SPELL = "the statement must write every name interval unquoted, in lower case and in ASCII"
ASCII = "only its ASCII spelling is the keyword"
CONST = "GQE does not read a constant as the alias interval"
SCOPE = "is named interval or has a column named interval (in any case)"
MANIFEST = "GQE verifies new shapes only over load-manifest tables"

# --- The Trading shape (DuckDB and DataFusion: the alias).
ok("SELECT k % 2 AS interval, count(*) AS m FROM d GROUP BY interval ORDER BY interval")
ok("SELECT k % 2 AS interval, s, count(*) AS m FROM d GROUP BY interval, s ORDER BY interval, s")
ok("SELECT k % 2 AS interval, count(*) AS m FROM d GROUP BY interval ORDER BY interval DESC")
ok("SELECT k % 2 AS interval, count(*) AS m FROM d GROUP BY interval ORDER BY interval DESC NULLS LAST")
ok("SELECT k AS interval FROM d ORDER BY interval DESC")
ok("SELECT k AS interval, s FROM d ORDER BY interval ASC NULLS FIRST LIMIT 2")
ok("SELECT k + 10 AS interval FROM d WHERE k > 1 ORDER BY interval")
ok("SELECT d.k AS interval, e.s FROM d JOIN d AS e ON d.k = e.k ORDER BY interval")
ok("WITH w AS (SELECT k, s FROM d) SELECT k * 2 AS interval FROM w ORDER BY interval")
ok("SELECT k AS interval FROM d WHERE k IN (SELECT k FROM d WHERE s = 'a') ORDER BY interval")
ok("SELECT k % 2 AS interval, count(*) FROM d WHERE DATE '2016-01-01' + INTERVAL '1 day' > DATE '2016-01-01' "
   "GROUP BY interval ORDER BY interval")
# Statements without a name `interval` are as at 3f30fdb.
ok("SELECT k AS interval FROM d ORDER BY 1")
ok('SELECT k AS "INTERVAL" FROM d ORDER BY 1')
ok('SELECT "interval" FROM c ORDER BY k')
ok('SELECT "interval" + 1, "interval" * 2 FROM c WHERE "interval" > 15 ORDER BY k')
ok('SELECT c."interval" * 2 FROM c ORDER BY k')
# A computed sort key (F9) is verified only over load-manifest tables, which this oracle's tables
# are not (rust/gqe-cli/src/guard.rs, SortKey policy): refused since F9 activates SortKey.
reject('SELECT k FROM c ORDER BY "interval" + 0, k', MANIFEST)
ok("SELECT x FROM interval ORDER BY x")
ok('SELECT "interval".x FROM interval ORDER BY 1')
ok("SELECT i.x FROM interval AS i ORDER BY 1")
ok('WITH w AS (SELECT k AS interval FROM d) SELECT "interval" FROM w ORDER BY 1')
ok("SELECT n AS n FROM c AS n GROUP BY n ORDER BY n")
ok("SELECT k x FROM c ORDER BY k")

# --- 1. Spelling: every name interval unquoted and lower case (DuckDB folds quoted names too).
reject('SELECT t."INTERVAL" AS "INTERVAL" FROM c JOIN d AS t("INTERVAL", s) ON c.k = t."INTERVAL" '
       'ORDER BY interval, c.k LIMIT 1', SPELL)  # Codex r2 blocker
reject('SELECT k AS interval, 5 - k AS "INTERVAL" FROM d ORDER BY interval LIMIT 1', SPELL)  # Codex r2
reject('SELECT interval FROM d AS q("INTERVAL", interval) WHERE "INTERVAL" = 4', SPELL)  # Codex r2
reject('SELECT count(*) FROM d AS q("INTERVAL", interval) GROUP BY interval', SPELL)  # Codex r2
reject('SELECT k AS "interval" FROM d ORDER BY interval', SPELL)
reject("SELECT k AS INTERVAL FROM d ORDER BY interval", SPELL)
reject("SELECT k AS Interval FROM d GROUP BY interval ORDER BY interval", SPELL)
reject("SELECT k AS interval FROM d ORDER BY INTERVAL", SPELL)
reject("SELECT k AS interval FROM d ORDER BY Interval DESC", SPELL)
reject('SELECT k AS interval, "interval" FROM c ORDER BY interval', SPELL)
reject("SELECT k AS interval FROM d AS INTERVAL ORDER BY interval", SPELL)
reject('WITH "Interval" AS (SELECT k FROM d) SELECT k AS interval FROM "Interval" ORDER BY interval', SPELL)
reject("WITH w(INTERVAL) AS (SELECT k FROM d) SELECT 1 AS interval FROM w ORDER BY interval", SPELL)
# Unicode: sqlparser finds keywords by Unicode upper case (U+0131 dotless i), DuckDB by ASCII
# (Codex r3 blocker).
reject('SELECT \u0131nterval FROM d AS q("\u0131NTERVAL", \u0131nterval) WHERE "\u0131NTERVAL" = 4', ASCII)
reject('SELECT k AS \u0131nterval, 5 - k AS "\u0131NTERVAL" FROM d ORDER BY \u0131nterval LIMIT 1', ASCII)
reject("SELECT k AS interval FROM d ORDER BY \u0131nterval", ASCII)
reject("SELECT k FROM d WHERE DATE '2016-01-01' + \u0131nterval '1 day' > DATE '2016-01-01'", ASCII)
reject('SELECT k AS interval FROM d AS "\u0131NTERVAL" ORDER BY interval', SPELL)
reject('SELECT k AS interval, 5 - k AS "\u0131nterval" FROM d ORDER BY interval', SPELL)
reject("SELECT k AS \u0131nterval, k AS interval FROM d ORDER BY interval", SPELL)
# Single-quoted aliases (no Word token; Codex r3 major).
reject("SELECT (5 - k) 'interval' FROM d ORDER BY interval LIMIT 1", SPELL)
reject("SELECT 5 - k AS 'interval' FROM d ORDER BY interval", SPELL)
reject("SELECT k AS interval, 5 - k AS 'INTERVAL' FROM d ORDER BY interval", SPELL)
reject("SELECT k AS interval FROM d AS 'interval' ORDER BY interval", SPELL)
# A constant alias: DataFusion reads GROUP BY interval as the ordinal (B-14; Codex r3).
reject("SELECT 2 AS interval, k, count(*) FROM d GROUP BY interval", CONST)
reject("SELECT -2 AS interval, k, count(*) FROM d GROUP BY interval, k ORDER BY interval", CONST)
reject("SELECT (1) AS interval, count(*) FROM d GROUP BY interval", CONST)
reject("SELECT 'a' AS interval, count(*) FROM d GROUP BY interval", CONST)
# --- 2. Exactly one alias interval, in the outermost SELECT, of no column interval.
reject("SELECT k AS interval, k + 1 AS interval FROM d ORDER BY interval", SHAPE)
reject("SELECT k, (SELECT min(k) AS interval FROM d) FROM c ORDER BY interval, k LIMIT 1", SHAPE)  # Codex r2 (B-12)
reject("WITH w AS (SELECT k AS interval FROM d) SELECT interval FROM w ORDER BY interval", SHAPE)
reject("SELECT k, interval FROM (SELECT k, k * 2 AS interval FROM d) AS q ORDER BY interval", SHAPE)
reject("SELECT k AS interval FROM d UNION ALL SELECT k FROM d ORDER BY interval", SHAPE)
reject("SELECT interval AS interval FROM c ORDER BY interval", NAME)
reject("SELECT c.interval AS interval FROM c ORDER BY interval", NAME)
reject('SELECT "interval" AS interval FROM c ORDER BY interval', SPELL)
reject('SELECT c."interval" + 0 AS interval FROM c ORDER BY interval', SPELL)
# No alias: a bare interval would read a column (or a table's row).
reject("SELECT interval FROM c ORDER BY k", SHAPE)
reject("SELECT c.interval FROM c ORDER BY k", SHAPE)
reject("SELECT interval, k FROM c ORDER BY k", SHAPE)
reject("SELECT count(*) FROM c GROUP BY interval ORDER BY 1", SHAPE)
reject("SELECT k FROM c ORDER BY interval, k", SHAPE)
reject("SELECT interval FROM c AS interval ORDER BY k", SHAPE)
reject("SELECT x FROM interval ORDER BY interval", SHAPE)
# --- 3. Positions: only whole GROUP BY / ORDER BY items of the outermost SELECT.
reject("SELECT k AS interval FROM d ORDER BY interval + 0", NAME)
reject("SELECT k AS interval FROM d ORDER BY +interval, k LIMIT 1", SHAPE)
reject("SELECT k AS interval FROM d ORDER BY (interval)", SHAPE)
reject("SELECT k AS interval FROM d ORDER BY abs(interval)", SHAPE)
reject("SELECT k AS interval, interval FROM d", SHAPE)
reject("SELECT k AS interval FROM d WHERE k IN (SELECT k FROM d ORDER BY interval) ORDER BY interval", SHAPE)
reject("SELECT k AS interval, sum(k) OVER (ORDER BY interval) FROM d", SHAPE)
reject("SELECT max(k) AS interval FROM d GROUP BY s HAVING max(interval) > 1", SHAPE)
reject("SELECT k AS interval FROM d GROUP BY ROLLUP (interval)", SHAPE)
reject("SELECT k AS interval FROM d ORDER BY d.interval", SHAPE)
reject("SELECT k AS interval FROM d GROUP BY k HAVING interval > 1 ORDER BY k", NAME)
reject("SELECT min(k) AS interval FROM c GROUP BY interval * 2 ORDER BY interval * 2 LIMIT 1", NAME)  # Codex r1
# --- 4. Scope: no relation named interval or with a column interval (any case).
reject("SELECT k AS interval FROM c ORDER BY interval", SCOPE)
reject("SELECT k AS interval FROM c GROUP BY interval, k ORDER BY k", SCOPE)
reject("SELECT max(k) AS interval, s FROM c GROUP BY s ORDER BY interval", SCOPE)
reject("SELECT k AS interval FROM c ORDER BY +interval, k LIMIT 1", SHAPE)  # Codex r1
reject("SELECT x AS interval FROM interval ORDER BY interval", SCOPE)
reject("SELECT x AS interval FROM interval GROUP BY interval ORDER BY interval", SCOPE)
reject("SELECT k AS interval FROM d AS interval ORDER BY interval", SCOPE)
reject("SELECT d.k AS interval FROM d JOIN c USING (k) ORDER BY interval", SCOPE)
reject("SELECT k AS interval FROM (SELECT * FROM c) AS q ORDER BY interval", SCOPE)
reject("SELECT k + 0 AS interval FROM d WHERE k IN (SELECT k FROM c) ORDER BY interval", SCOPE)
reject("WITH interval AS (SELECT k FROM d) SELECT k AS interval FROM interval ORDER BY interval", SCOPE)
reject("SELECT k AS interval FROM d AS q(k, interval) ORDER BY interval", SCOPE)
reject("WITH w(k, interval) AS (SELECT k, s FROM d) SELECT k AS interval FROM w ORDER BY interval", SCOPE)

# --- `interval` anywhere else: rejected while parsing (DuckDB reads a column, or fails).
reject("SELECT interval ISNULL, interval NOTNULL FROM c ORDER BY k", NAME)  # Codex r1
reject("SELECT interval IS NULL FROM c", NAME)
reject("SELECT interval + 1 FROM c ORDER BY k", NAME)
reject("SELECT interval - 1 FROM c ORDER BY k", NAME)
reject("SELECT interval -1 FROM c ORDER BY k", NAME)
reject("SELECT interval * 2 FROM c", NAME)
reject("SELECT -interval FROM c", SHAPE)
reject("SELECT +interval FROM c", SHAPE)
reject("SELECT (interval) FROM c", SHAPE)
reject("SELECT max(interval) FROM c", SHAPE)
reject("SELECT coalesce(interval, 0) FROM c", SHAPE)
reject("SELECT interval::VARCHAR FROM c", NAME)
reject("SELECT CAST(interval AS VARCHAR) FROM c", NAME)
reject("SELECT interval = 10 FROM c", NAME)
reject("SELECT interval BETWEEN 15 AND 25 FROM c", NAME)
reject("SELECT interval IN (10, 30) FROM c", NAME)
reject("SELECT CASE interval WHEN 10 THEN 1 END FROM c", "Expected: end of statement, found: interval")
reject("SELECT CASE WHEN k > 1 THEN interval ELSE 0 END FROM c", "Expected: end of statement, found: k")
reject("SELECT interval AS x FROM c ORDER BY k", NAME)
reject("SELECT interval x FROM c ORDER BY k", NAME)
reject("SELECT k FROM c WHERE interval > 15", NAME)
reject("SELECT c.interval * 2 FROM c", NAME)
reject("SELECT max(c.interval) FROM c", SHAPE)
reject("SELECT k FROM c ORDER BY c.interval, k", SHAPE)
reject("SELECT interval.x FROM interval ORDER BY 1", NAME)
reject("SELECT interval.k FROM c AS interval ORDER BY 1", NAME)
reject("SELECT k FROM c ORDER BY interval COLLATE nocase, k", NAME)
# Words after INTERVAL (DuckDB syntax errors), including plural units that are no sqlparser
# keyword (Codex r1).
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
# `interval` as an implicit alias: a DuckDB syntax error in ASCII, in any case.
IMPLICIT = "sql parser error: Expected: end of statement, found: "
reject("SELECT k interval FROM c", IMPLICIT + "interval")
reject("SELECT k INTERVAL FROM d ORDER BY k", IMPLICIT + "INTERVAL")
reject("SELECT k Interval FROM d ORDER BY k", IMPLICIT + "Interval")
# A non-ASCII spelling is no keyword to DuckDB: an implicit alias as with AS, outside
# interval-name statements (Codex F5a r4). A name \u0131nterval elsewhere stays rejected (above).
ok("SELECT k \u0131nterval FROM d ORDER BY k")
ok("SELECT k AS \u0131nterval FROM d ORDER BY k")
ok("SELECT k \u0131nterval, s \u0131NTERVAL2 FROM d ORDER BY k")
# Quoted and other implicit aliases, outside interval-name statements: as at 3f30fdb.
ok('SELECT k "interval" FROM d ORDER BY k')
ok('SELECT k "INTERVAL", s x FROM d ORDER BY k')
# --- INTERVAL literals: parsed as before (DuckDB: before a string, an integer or `(`).
ok("SELECT k FROM c WHERE DATE '2016-01-01' + INTERVAL '1 day' = DATE '2016-01-02' ORDER BY k")
ok("SELECT k FROM c WHERE DATE '2016-01-01' + INTERVAL 1 DAY = DATE '2016-01-02' ORDER BY k")
ok("SELECT k FROM c WHERE DATE '2016-01-01' + INTERVAL '1' DAY = DATE '2016-01-02' ORDER BY k")
ok("SELECT k FROM c WHERE DATE '2016-01-01' + interval '1 day' > DATE '2016-01-01' ORDER BY k")
F2 = "it accepts only INTERVAL '<n> <unit>' and INTERVAL '<n>' <unit> with an integer n"
reject("SELECT k FROM c WHERE DATE '2016-01-01' + INTERVAL (1) DAY = DATE '2016-01-02'", F2)
reject("SELECT interval(k) FROM c", "GQE does not support the interval INTERVAL (k): " + F2)
reject("SELECT interval (k) DAY FROM c", "GQE does not support the interval INTERVAL (k) DAY: " + F2)
# --- Class B, pre-existing (KNOWN-GQE-LIMITS): GQE's result is DuckDB's for the second query.
# B-11: DuckDB sorts NULLs last for DESC too, DataFusion first.
diverge("SELECT k FROM c ORDER BY n DESC, k", "SELECT k FROM c ORDER BY n DESC NULLS FIRST, k")
# B-11 through the alias interval with NULL keys (Codex F5a r4), with explicit NULLS controls
# (ok cases, which agree).
diverge("SELECT s AS interval, k FROM d ORDER BY interval DESC, k LIMIT 1",
        "SELECT s AS interval, k FROM d ORDER BY interval DESC NULLS FIRST, k LIMIT 1")
diverge("SELECT s AS interval, k FROM d ORDER BY interval DESC, k",
        "SELECT s AS interval, k FROM d ORDER BY interval DESC NULLS FIRST, k")
diverge("SELECT s AS interval, count(*) AS m FROM d GROUP BY interval ORDER BY interval DESC",
        "SELECT s AS interval, count(*) AS m FROM d GROUP BY interval ORDER BY interval DESC NULLS FIRST")
ok("SELECT s AS interval, k FROM d ORDER BY interval DESC NULLS FIRST, k LIMIT 1")
ok("SELECT s AS interval, k FROM d ORDER BY interval DESC NULLS LAST, k LIMIT 1")
ok("SELECT s AS interval, k FROM d ORDER BY interval DESC NULLS LAST, k")
ok("SELECT s AS interval, count(*) AS m FROM d GROUP BY interval ORDER BY interval DESC NULLS LAST")
ok("SELECT s AS interval, k FROM d ORDER BY interval ASC, k")
# B-13: `s ISNULL` / `s NOTNULL` are aliases in the Generic dialect, postfix predicates in DuckDB
# (Codex r3; also with the alias interval).
diverge("SELECT k AS n, s ISNULL FROM d ORDER BY n LIMIT 1",
        'SELECT k AS n, s AS "isnull" FROM d ORDER BY n LIMIT 1')
diverge("SELECT k AS n, s NOTNULL FROM d ORDER BY n DESC NULLS LAST LIMIT 1",
        'SELECT k AS n, s AS "notnull" FROM d ORDER BY n DESC NULLS LAST LIMIT 1')
diverge("SELECT k AS interval, s ISNULL FROM d ORDER BY interval LIMIT 1",
        'SELECT k AS interval, s AS "isnull" FROM d ORDER BY interval LIMIT 1')
# B-12: DataFusion resolves an ORDER BY name to an alias of a scalar subquery (DuckDB: the column).
diverge("SELECT k, (SELECT 1 AS n) FROM c ORDER BY n, k LIMIT 1",
        "SELECT k, 1 FROM c ORDER BY 1 + 0, k LIMIT 1")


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
