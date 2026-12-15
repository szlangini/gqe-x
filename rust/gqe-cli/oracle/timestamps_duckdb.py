#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Generates src/timestamps_oracle.rs: DuckDB 1.5.6 results of the timestamp cases of
src/timestamps.rs over the rows of VALUES.

DuckDB holds t(k BIGINT, ts TIMESTAMP, tz TIMESTAMP WITH TIME ZONE) with ts and tz the same
microseconds since 1970-01-01 UTC; GQE holds the same table with BIGINT ts and tz (loader rule L2).
The session time zone is Europe/London, as in the reference database. Timestamp results are
written as epoch_us. Each ok case records the GQE (Arrow) type of each DuckDB result column, as
loader rule L2 returns it (timestamps as Int64 microseconds), and its rows as '|'-joined values,
in DuckDB's order for a query with ORDER BY and sorted otherwise.

A case marked REJECT must be a planning error in GQE; its DuckDB result is written as a comment,
to show what GQE would otherwise have to reproduce.

Run (from rust/gqe-cli), offline:
  experiment/guard/limited.sh --mem 8G -- <duckdb 1.5.6 venv>/bin/python -I \
      oracle/timestamps_duckdb.py > src/timestamps_oracle.rs
"""

import sys

import duckdb

ORIGIN = 946_857_600_000_000  # 2000-01-03 00:00:00
HOUR = 3_600_000_000
DAY = 24 * HOUR

DUCKDB_MIN = -9_223_372_022_400_000_000  # 290309-12-22 (BC), DuckDB's least TIMESTAMP

VALUES = [
    0, -1, 1,
    # Extremes: DuckDB's least timestamp and the Int64 ends that it holds. time_bucket and
    # date_trunc need filters that exclude them.
    -9_223_372_036_854_775_806, DUCKDB_MIN - 1, DUCKDB_MIN, 9_223_372_036_854_775_806,
    -60_000_001,
    -950_000_000_000_000 + 123_456_789,  # 1939
    ORIGIN, ORIGIN - 1, ORIGIN + 1,
    ORIGIN - 4 * HOUR, ORIGIN - 3 * 420_000_000 - 5,
    HOUR - 1, HOUR, DAY - 1, DAY,
    1_451_606_400_000_000 - 1, 1_451_606_400_000_000, 1_451_606_400_000_001,  # 2016-01-01
    1_451_733_760_646_325,  # 2016-01-02 11:22:40.646325
    1_451_776_960_646_325,  # 2016-01-02 23:22:40.646325
    1_655_510_400_000_000, 1_655_510_400_123_456,  # 2022-06-18
    1_656_633_599_999_999, 1_656_633_600_000_000,  # 2022-07-01 (BST)
    1_658_102_399_999_999,
    None,
]

WIDTHS = [
    # Corpus widths (TSBS VARCHAR, Trading INTERVAL).
    "'3600 seconds'", "'60 seconds'",
    "INTERVAL '1 hour'", "INTERVAL '1 minute'", "INTERVAL '1 second'",
    "INTERVAL '4 hours'", "INTERVAL '5 minutes'",
    # Widths that do not divide a day: the origin matters.
    "INTERVAL '7 minutes'", "'7 seconds'", "INTERVAL '25 minutes'", "INTERVAL '13 hours'",
    "'90 minutes'", "INTERVAL '1 millisecond'", "'1 microsecond'",
    # SQL interval syntax with an integer count.
    "INTERVAL '2' HOUR", "INTERVAL '90' MINUTE", "INTERVAL 15 SECOND",
]

# time_bucket and date_trunc are lowered only of a column with constant lower and upper bounds:
# the lowered Int64 arithmetic would return values (or wrap) where DuckDB fails.
IN_RANGE = "ts >= TIMESTAMP '1678-01-01' AND ts < TIMESTAMP '2261-12-31'"
TZ_IN_RANGE = "tz >= '1678-01-01 00:00:00+00' AND tz < '2261-12-31 00:00:00+00'"

CASES = []  # (sql, reject)


def ok(sql):
    CASES.append((sql, False))


def reject(sql):
    CASES.append((sql, True))


for w in WIDTHS:
    ok(f"SELECT k, time_bucket({w}, ts), time_bucket({w}, tz) FROM t WHERE {IN_RANGE} AND {TZ_IN_RANGE}")
ok(f"SELECT time_bucket(INTERVAL '5 minutes', ts) AS b, count(*) FROM t WHERE {IN_RANGE} GROUP BY b")
ok("SELECT time_bucket('3600 seconds', tz) AS b, max(k) FROM t "
   "WHERE tz >= '2016-01-01 00:00:00+00:00' AND tz < '2016-01-03 00:00:00+00:00' GROUP BY 1")
ok("SELECT k, time_bucket(INTERVAL '1 minute', ts) FROM t "
   "WHERE ts BETWEEN TIMESTAMP '1939-01-01' AND TIMESTAMP '2000-01-03'")
ok("SELECT b, count(*) FROM (SELECT time_bucket(INTERVAL '1 hour', ts) AS b FROM "
   f"(SELECT k, ts FROM t WHERE {IN_RANGE}) AS s) AS q GROUP BY b ORDER BY b")
for unit in ["second", "minute", "hour", "day"]:
    ok(f"SELECT k, date_trunc('{unit}', ts) FROM t WHERE {IN_RANGE}")
# Bounds through MIN or MAX and the keys of an inner join (Trading C_VO1, C_VT).
ok("SELECT time_bucket(INTERVAL '1 hour', a.ts) AS h, count(*) FROM "
   f"(SELECT k < 10 AS g, max(ts) AS m FROM t WHERE {IN_RANGE} GROUP BY g) AS b "
   "JOIN t AS a ON a.ts = b.m GROUP BY h")
# Extract is lowered for every value: the remainder is in range and DuckDB never fails.
ok("SELECT k, extract(minute FROM ts), extract(hour FROM ts), date_part('minute', ts) FROM t")
ok("SELECT extract(minute FROM ts) AS m, count(*) FROM t GROUP BY m ORDER BY m")
ok("SELECT k FROM t WHERE ts >= TIMESTAMP '2016-01-01' AND ts < TIMESTAMP '2016-01-01 00:00:00.000001'")
ok("SELECT k FROM t WHERE ts BETWEEN TIMESTAMP '1969-12-31 23:59:59' AND TIMESTAMP '2000-01-03'")
ok("SELECT k FROM t WHERE ts IN (TIMESTAMP '1970-01-01', TIMESTAMP '2000-01-03 00:00:00.000001')")
ok("SELECT k FROM t WHERE ts NOT IN (TIMESTAMP '1970-01-01') AND ts <> TIMESTAMP '2016-01-01'")
ok("SELECT k FROM t WHERE ts < '2016-01-01 00:00:00.000001'")
ok("SELECT k FROM t WHERE ts >= '2022-06-18' AND ts <= '2022-07-01 00:00:00'")
ok("SELECT k FROM t WHERE ts >= '2016-01-01T00:00:00' AND ts < '2261-12-31 23:59:59.999999'")
ok("SELECT k FROM t WHERE ts > '1678-01-01 00:00:00.5'")
# TSBS literals (the approved variants): an explicit offset, in several spellings.
ok("SELECT k FROM t WHERE tz >= '2016-01-02 11:22:40.646325+00:00' "
   "AND tz < '2016-01-02 23:22:40.646325+00:00'")
ok("SELECT k FROM t WHERE tz >= '2016-01-02 11:22:40.646325+0000' AND tz < '2022-06-18T00:00:00Z'")
ok("SELECT k FROM t WHERE tz > '2000-01-03 05:30:00+05:30' AND tz <= '2000-01-03T00:00:00.000001Z'")
ok("SELECT k FROM t WHERE tz >= '2016-01-01 00:00:00+00' AND tz < '2022-07-01 01:00:00+01:00'")
ok("SELECT k FROM t WHERE tz > '1969-12-31 19:00:00-05'")
ok("SELECT k FROM t WHERE tz >= '2016-01-01 14:00:00+14:00' AND tz < '2016-01-01 00:00:00-14'")
ok("SELECT k FROM t WHERE tz BETWEEN '2000-01-03 00:00:00+00:00' AND '2016-01-01 00:00:00+00:00'")
ok("SELECT k FROM t WHERE tz IN ('1970-01-01 00:00:00+00', '2000-01-03 00:00:00+00')")
ok("SELECT min(ts), max(ts), min(tz), max(tz), count(ts) FROM t")
ok("SELECT k, CASE WHEN ts < TIMESTAMP '2000-01-01' THEN ts END, coalesce(tz, tz) FROM t")
ok("SELECT k FROM t WHERE ts = (SELECT max(ts) FROM t)")
ok("SELECT a.k, b.k FROM t AS a JOIN t AS b ON a.ts = b.ts AND a.k <> b.k")
ok("SELECT k FROM t AS a WHERE EXISTS (SELECT 1 FROM t AS b WHERE b.tz = a.tz AND b.k > a.k)")
ok("SELECT k, ts, tz FROM t WHERE ts IS NOT NULL ORDER BY ts DESC LIMIT 3")
ok("SELECT k, ts FROM t WHERE ts IS NOT NULL ORDER BY ts LIMIT 3")
# DATE plus or minus whole days (SNB): DuckDB and DataFusion compute the same midnight.
ok("SELECT k FROM t WHERE ts >= DATE '2016-01-01' - INTERVAL '100 days' "
   "AND ts < DATE '2016-01-01' + INTERVAL '1 day'")
ok("SELECT k FROM t WHERE ts >= DATE '2015-12-31' + INTERVAL 1 DAY")
# A query that reads no timestamp column keeps its own temporal expressions.
ok("SELECT count(*) FROM t WHERE k < 3 AND CAST('2016-01-01' AS DATE) = DATE '2016-01-01'")

# Strings without an offset against a TIMESTAMP WITH TIME ZONE column: DuckDB reads them in its
# session time zone (Europe/London).
reject("SELECT k FROM t WHERE tz >= '2022-07-01 00:00:00'")
reject("SELECT k FROM t WHERE tz BETWEEN '2016-01-01' AND '2022-07-01'")
reject("SELECT k FROM t WHERE tz IN ('2022-07-01 00:00:00')")
reject("SELECT k FROM t WHERE tz >= TIMESTAMP '2022-07-01 00:00:00'")
reject("SELECT a.k FROM t AS a JOIN t AS b ON a.ts = b.tz")
# The original TSBS literals: DuckDB 1.5.6 cannot read them (Unknown TimeZone '+0000'). The run
# falls back to the approved variant after an error that mentions '+0000'.
reject("SELECT k FROM t WHERE tz >= '2016-01-02 11:22:40.646325 +0000' "
       "AND tz < '2016-01-02 23:22:40.646325 +0000'")
reject("SELECT k FROM t WHERE tz >= '2016-01-02 11:22:40 Z'")
reject("SELECT k FROM t WHERE tz >= '2016-01-02 11:22:40 UTC'")
reject("SELECT k FROM t WHERE ts >= '2016-01-02+00'")
# An offset string against a TIMESTAMP column (DuckDB ignores the offset).
reject("SELECT k FROM t WHERE ts >= '2022-07-01 00:00:00+01'")
# Strings that DuckDB and DataFusion read differently (or one of them not at all): 24:00:00 is
# the next midnight in DuckDB, the leap second, years beyond DataFusion's nanoseconds, offsets
# beyond 14 hours, invalid dates, more than six fractional digits.
reject("SELECT k FROM t WHERE ts >= '2016-01-01 24:00:00'")
reject("SELECT k FROM t WHERE ts >= TIMESTAMP '2016-01-01 24:00:00'")
reject("SELECT k FROM t WHERE ts < '2016-12-31 23:59:60'")
reject("SELECT k FROM t WHERE ts < TIMESTAMP '2500-01-01'")
reject("SELECT k FROM t WHERE ts > '1600-01-01'")
reject("SELECT k FROM t WHERE tz < '2016-01-01 00:00:00+15:00'")
reject("SELECT k FROM t WHERE ts < '2016-02-30'")
reject("SELECT k FROM t WHERE ts < '2016-01-01 00:00:00.0000001'")
reject("SELECT k FROM t WHERE ts < '2016-1-1'")
# Lossy casts, which DataFusion's optimizer would remove or fold: DuckDB rounds to milliseconds
# or seconds where Arrow truncates, and TRY_CAST folds to NULL what DuckDB reads.
reject("SELECT k, CAST(ts AS TIMESTAMP(3)) FROM t")
reject("SELECT k FROM t WHERE CAST(ts AS TIMESTAMP(3)) = TIMESTAMP '2016-01-01'")
reject("SELECT k FROM t WHERE CAST(ts AS TIMESTAMP(0)) BETWEEN TIMESTAMP '2016-01-01' "
       "AND TIMESTAMP '2016-01-02'")
reject("SELECT k FROM t WHERE CAST(ts AS TIMESTAMP(3)) IN (TIMESTAMP '2016-01-01')")
reject("SELECT k FROM t WHERE ts >= CAST('2016-01-01 00:00:00.999999' AS TIMESTAMP(3))")
reject("SELECT k FROM t WHERE ts >= CAST(TIMESTAMP '2016-01-01 00:00:00.999999' AS TIMESTAMP(0))")
reject("SELECT k, TRY_CAST(ts AS DATE) FROM t")
reject("SELECT k FROM t WHERE ts >= TRY_CAST('2016-01-01' AS TIMESTAMP)")
reject("SELECT k FROM t WHERE ts >= TRY_CAST('2016-01-01 24:00:00' AS TIMESTAMP)")
reject("SELECT k FROM t WHERE ts IN (TRY_CAST('2016-02-30' AS TIMESTAMP), TIMESTAMP '1970-01-01')")
reject("SELECT k FROM t WHERE ts > CAST(k AS TIMESTAMP)")
reject("SELECT k FROM t WHERE ts > TIMESTAMP '1970-01-01' AND CAST(k AS VARCHAR) > CAST(ts AS VARCHAR)")
# Calendar, mixed, zone-dependent and inexact widths; origin, offset and time zone overloads.
for w in ["INTERVAL '1 day'", "INTERVAL '1 month'", "INTERVAL '1 year'", "'1 day'", "'1 week'",
          "INTERVAL '1 day 1 hour'", "'1 hour 30 minutes'", "INTERVAL '1 hour 30 minutes'",
          "INTERVAL '0 seconds'", "INTERVAL '1.5' HOUR", "INTERVAL '1.0000001 hour'",
          "INTERVAL '1.5 hours'", "INTERVAL '+1 hour'", "'+1 hour'", "'1.5 hours'",
          "INTERVAL '-1 hour'", "INTERVAL -1 HOUR", "INTERVAL 1.5 HOUR", "INTERVAL '1' DAY", "'15 hour'::INTERVAL", "'1 HOURS '", "INTERVAL '01:00:00'"]:
    reject(f"SELECT k, time_bucket({w}, ts) FROM t WHERE {IN_RANGE}")
reject(f"SELECT k, time_bucket(INTERVAL '1 hour', ts, TIMESTAMP '2000-01-01 00:30:00') FROM t WHERE {IN_RANGE}")
reject(f"SELECT k, time_bucket(INTERVAL '1 hour', ts, INTERVAL '30 minutes') FROM t WHERE {IN_RANGE}")
reject(f"SELECT k, time_bucket(INTERVAL '1 hour', tz, 'Europe/London') FROM t WHERE {TZ_IN_RANGE}")
# time_bucket and date_trunc without both bounds: at the extremes DuckDB fails.
reject("SELECT k, time_bucket(INTERVAL '7 minutes', ts) FROM t")
reject("SELECT k, time_bucket(INTERVAL '7 minutes', tz) FROM t WHERE tz IS NOT NULL")
reject("SELECT k, time_bucket(INTERVAL '1 hour', ts) FROM t WHERE ts >= TIMESTAMP '1678-01-01'")
reject("SELECT k, time_bucket(INTERVAL '1 hour', ts) FROM t WHERE ts < TIMESTAMP '2261-12-31'")
reject("SELECT k, date_trunc('hour', ts) FROM t WHERE ts < TIMESTAMP '2261-12-31'")
reject("SELECT k, date_trunc('hour', ts) FROM t WHERE k > 0 OR ts >= TIMESTAMP '1678-01-01'")
reject("SELECT time_bucket(INTERVAL '1 hour', a.ts) AS h FROM t AS a LEFT JOIN "
       f"(SELECT max(ts) AS m FROM t WHERE {IN_RANGE}) AS b ON a.ts = b.m")
reject("SELECT time_bucket(INTERVAL '1 hour', m) FROM "
       f"(SELECT count(ts) AS n, sum(k) AS m2, max(ts) AS m FROM t WHERE ts >= TIMESTAMP '1678-01-01') AS b")
# Nested or non-column arguments: the lowering repeats its argument.
reject(f"SELECT k, time_bucket(INTERVAL '1 hour', time_bucket(INTERVAL '1 minute', ts)) FROM t WHERE {IN_RANGE}")
reject(f"SELECT k, date_trunc('hour', date_trunc('minute', ts)) FROM t WHERE {IN_RANGE}")
reject(f"SELECT k, extract(hour FROM date_trunc('minute', ts)) FROM t WHERE {IN_RANGE}")
reject(f"SELECT k, extract(hour FROM coalesce(ts, tz)) FROM t")
# Zone-dependent or calendar truncation and parts.
for unit in ["month", "year", "week"]:
    reject(f"SELECT k, date_trunc('{unit}', ts) FROM t WHERE {IN_RANGE}")
for unit in ["second", "minute", "hour", "day"]:
    reject(f"SELECT k, date_trunc('{unit}', tz) FROM t WHERE {TZ_IN_RANGE}")
for part in ["year", "month", "dow", "second", "epoch", "microsecond"]:
    reject(f"SELECT k, extract({part} FROM ts) FROM t")
reject("SELECT k, extract(hour FROM tz) FROM t")
reject("SELECT k, extract(minute FROM tz) FROM t")
# Conversions and arithmetic, also of constants that DataFusion would fold.
reject("SELECT k, CAST(ts AS DATE) FROM t")
reject("SELECT k, CAST(ts AS VARCHAR) FROM t")
reject("SELECT k, CAST(tz AS VARCHAR) FROM t")
reject("SELECT k FROM t WHERE CAST(ts AS DATE) = DATE '2016-01-01'")
reject("SELECT k, ts + INTERVAL '1 hour' FROM t")
reject("SELECT k, ts - TIMESTAMP '2000-01-01' FROM t")
reject("SELECT k FROM t WHERE ts > now()")
reject("SELECT k FROM t WHERE ts >= DATE '2000-01-01' + INTERVAL '1 hour'")
reject("SELECT k FROM t WHERE ts >= TIMESTAMP '2016-01-01' + INTERVAL '1 hour'")
reject("SELECT k FROM t WHERE ts >= TIMESTAMP '2016-01-01' - INTERVAL '1 day'")
reject("SELECT k FROM t WHERE ts >= DATE '2016-01-31' + INTERVAL '1 month'")
reject("SELECT k FROM t WHERE ts >= DATE '2016-01-01' + INTERVAL '1.5' DAY")
reject("SELECT k FROM t WHERE ts >= CAST('2016-01-01 12:00:00' AS DATE)")
# Strings compared with numbers: DataFusion compares text, DuckDB numbers.
reject("SELECT k FROM t WHERE k IN (SELECT '05')")
reject("SELECT k FROM t WHERE '05' IN (SELECT k FROM t)")
reject("SELECT k, CASE k WHEN '05' THEN 1 END FROM t")


# The rows of the extremes. DuckDB 1.5.6 propagates column statistics through date_trunc and
# time_bucket while planning, so a query with them fails on a table that holds the extremes even if
# its filters exclude them. Such a case is run on the other rows; GQE, which filters first, returns
# that result over the whole table (a divergence noted in KNOWN-GQE-LIMITS.md).
EXTREME_ROWS = [i for i, v in enumerate(VALUES) if v is not None and not -2**62 < v < 2**62]

# The Arrow type that GQE returns for a DuckDB result type (L2: timestamps as Int64).
GQE_TYPES = {
    "BIGINT": "Int64",
    "TIMESTAMP": "Int64",
    "TIMESTAMP WITH TIME ZONE": "Int64",
    "INTEGER": "Int32",
    "BOOLEAN": "Boolean",
    "VARCHAR": "Utf8",
}


def rust_str(s):
    return '"' + s.replace("\\", "\\\\").replace('"', '\\"') + '"'


def main():
    con = duckdb.connect()
    con.execute("SET TimeZone = 'Europe/London'")
    con.execute("SET threads = 1")
    con.execute("CREATE TABLE v(k BIGINT, us BIGINT)")
    con.executemany("INSERT INTO v VALUES (?, ?)", list(enumerate(VALUES)))
    con.execute(
        "CREATE TABLE t_full AS SELECT k, make_timestamp(us) AS ts, "
        "make_timestamptz(us) AS tz FROM v"
    )
    con.execute(
        f"CREATE TABLE t_in_range AS SELECT * FROM t_full WHERE k NOT IN ({', '.join(map(str, EXTREME_ROWS))})"
    )
    con.execute("CREATE VIEW t AS SELECT * FROM t_full")
    check = con.execute(
        "SELECT count(*) FROM t JOIN v USING (k) "
        "WHERE epoch_us(ts) IS DISTINCT FROM us OR epoch_us(tz) IS DISTINCT FROM us"
    ).fetchone()[0]
    assert check == 0, "the DuckDB table does not hold VALUES"

    out = sys.stdout
    out.write("// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. "
              "All rights reserved.\n")
    out.write("// SPDX-License-Identifier: Apache-2.0\n\n")
    out.write("// Generated by oracle/timestamps_duckdb.py with DuckDB "
              f"{duckdb.__version__}; do not edit.\n")
    out.write("// Session time zone Europe/London; timestamps as epoch_us.\n\n")
    out.write("/// Microseconds since 1970-01-01 UTC of t.ts and t.tz, row k.\n")
    out.write("pub(crate) const VALUES: &[Option<i64>] = &[\n")
    for v in VALUES:
        out.write(f"    {'None' if v is None else f'Some({v})'},\n")
    out.write("];\n\n")
    out.write("/// (SQL, DuckDB's result, or None where GQE must reject the SQL).\n")
    out.write("pub(crate) const CASES: &[(&str, Option<Expected>)] = &[\n")
    for sql, rejected in CASES:
        note = ""
        try:
            result = run(con, sql)
        except duckdb.Error as e:
            if "date_trunc" in sql or "time_bucket" in sql:
                con.execute("CREATE OR REPLACE VIEW t AS SELECT * FROM t_in_range")
                try:
                    result = run(con, sql)
                    note = f" (on the rows in range; on all rows: {str(e).splitlines()[0]})"
                except duckdb.Error:
                    result = None
                con.execute("CREATE OR REPLACE VIEW t AS SELECT * FROM t_full")
            else:
                result = None
            if result is None:
                result = (None, None, None, f"error: {str(e).splitlines()[0]}")
        types, rows, ordered, text = result
        if rejected:
            out.write(f"    // DuckDB {text}{note}\n")
            out.write(f"    ({rust_str(sql)}, None),\n")
        else:
            assert rows is not None, f"{sql}: {text}"
            gqe_types = [GQE_TYPES[t] for t in types]
            out.write(f"    // DuckDB types {types}{note}\n")
            out.write(f"    ({rust_str(sql)}, Some(Expected {{\n")
            out.write(f"        types: &[{', '.join(rust_str(t) for t in gqe_types)}],\n")
            out.write(f"        ordered: {'true' if ordered else 'false'},\n")
            out.write(f"        rows: &[{', '.join(rust_str(r) for r in rows)}],\n")
            out.write("    })),\n")
    out.write("];\n")


def run(con, sql):
    """DuckDB's (types, rows, ordered, text) of `sql`, with timestamps as epoch_us."""
    rel = con.sql(sql)
    types = [str(t) for t in rel.types]
    cols = [f"c{i}" for i in range(len(types))]
    exprs = [
        f"epoch_us({c})" if t.startswith("TIMESTAMP") else c
        for c, t in zip(cols, types)
    ]
    if any(t in ("DATE", "TIME") or t.startswith("INTERVAL") for t in types):
        exprs = [f"CAST({c} AS VARCHAR)" for c in cols]
    wrapped = f"SELECT {', '.join(exprs)} FROM ({sql}) AS q({', '.join(cols)})"
    rows = [
        "|".join("NULL" if x is None else str(x) for x in row)
        for row in con.execute(wrapped).fetchall()
    ]
    ordered = "ORDER BY" in sql
    if not ordered:
        rows.sort()
    return types, rows, ordered, f"{types}: {rows}"


if __name__ == "__main__":
    main()
