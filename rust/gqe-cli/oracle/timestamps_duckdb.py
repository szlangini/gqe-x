#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Generates src/timestamps_oracle.rs: DuckDB 1.5.6 results of the timestamp cases of
src/timestamps.rs over the rows of VALUES.

DuckDB holds t(k BIGINT, ts TIMESTAMP, tz TIMESTAMP WITH TIME ZONE) with ts and tz the same
microseconds since 1970-01-01 UTC; GQE holds the same table with BIGINT ts and tz (loader rule L2).
The session time zone is Europe/London, as in the reference database. Timestamp results are
written as epoch_us. Rows are compared as sorted lists of '|'-joined values.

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

VALUES = [
    0, -1, 1,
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
    "INTERVAL '1 hour 30 minutes'", "'90 minutes'", "INTERVAL '1 millisecond'",
    "'1 microsecond'",
]

CASES = []  # (sql, reject)


def ok(sql):
    CASES.append((sql, False))


def reject(sql):
    CASES.append((sql, True))


for w in WIDTHS:
    ok(f"SELECT k, time_bucket({w}, ts), time_bucket({w}, tz) FROM t")
ok("SELECT time_bucket(INTERVAL '5 minutes', ts) AS b, count(*) FROM t GROUP BY b")
ok("SELECT time_bucket('3600 seconds', tz) AS b, max(k) FROM t "
   "WHERE tz >= '2016-01-01 00:00:00+00:00' GROUP BY 1")
for unit in ["second", "minute", "hour", "day"]:
    ok(f"SELECT k, date_trunc('{unit}', ts) FROM t")
ok("SELECT k, extract(minute FROM ts), extract(hour FROM ts), date_part('minute', ts) FROM t")
ok("SELECT extract(minute FROM ts) AS m, count(*) FROM t GROUP BY m")
ok("SELECT k FROM t WHERE ts >= TIMESTAMP '2016-01-01' AND ts < TIMESTAMP '2016-01-01 00:00:00.000001'")
ok("SELECT k FROM t WHERE ts BETWEEN TIMESTAMP '1969-12-31 23:59:59' AND TIMESTAMP '2000-01-03'")
ok("SELECT k FROM t WHERE ts IN (TIMESTAMP '1970-01-01', TIMESTAMP '2000-01-03 00:00:00.000001')")
ok("SELECT k FROM t WHERE ts NOT IN (TIMESTAMP '1970-01-01') AND ts <> TIMESTAMP '2016-01-01'")
ok("SELECT k FROM t WHERE ts < '2016-01-01 00:00:00.000001'")
ok("SELECT k FROM t WHERE ts >= '2022-06-18' AND ts <= '2022-07-01 00:00:00'")
# TSBS literals (the approved variants): an explicit offset, in several spellings.
ok("SELECT k FROM t WHERE tz >= '2016-01-02 11:22:40.646325+00:00' "
   "AND tz < '2016-01-02 23:22:40.646325+00:00'")
ok("SELECT k FROM t WHERE tz >= '2016-01-02 11:22:40.646325+0000' AND tz < '2022-06-18T00:00:00Z'")
ok("SELECT k FROM t WHERE tz > '2000-01-03 05:30:00+05:30' AND tz <= '2000-01-03T00:00:00.000001Z'")
ok("SELECT k FROM t WHERE tz >= '2016-01-01 00:00:00+00' AND tz < '2022-07-01 01:00:00+01:00'")
ok("SELECT k FROM t WHERE tz > '1969-12-31 19:00:00-05'")
ok("SELECT k FROM t WHERE tz BETWEEN '2000-01-03 00:00:00+00:00' AND '2016-01-01 00:00:00+00:00'")
ok("SELECT k FROM t WHERE tz IN ('1970-01-01 00:00:00+00', '2000-01-03 00:00:00+00')")
ok("SELECT min(ts), max(ts), min(tz), max(tz), count(ts) FROM t")
ok("SELECT k, CASE WHEN ts < TIMESTAMP '2000-01-01' THEN ts END, coalesce(tz, tz) FROM t")
ok("SELECT k FROM t WHERE ts = (SELECT max(ts) FROM t)")
ok("SELECT a.k, b.k FROM t AS a JOIN t AS b ON a.ts = b.ts AND a.k <> b.k")
ok("SELECT k FROM t AS a WHERE EXISTS (SELECT 1 FROM t AS b WHERE b.tz = a.tz AND b.k > a.k)")
ok("SELECT k, ts, tz FROM t WHERE ts IS NOT NULL ORDER BY ts DESC LIMIT 3")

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
# Calendar, mixed and zone-dependent widths; origin, offset and time zone overloads.
for w in ["INTERVAL '1 day'", "INTERVAL '1 month'", "INTERVAL '1 year'", "'1 day'", "'1 week'",
          "INTERVAL '1 day 1 hour'", "'1 hour 30 minutes'", "INTERVAL '0 seconds'"]:
    reject(f"SELECT k, time_bucket({w}, ts) FROM t")
reject("SELECT k, time_bucket(INTERVAL '1 hour', ts, TIMESTAMP '2000-01-01 00:30:00') FROM t")
reject("SELECT k, time_bucket(INTERVAL '1 hour', ts, INTERVAL '30 minutes') FROM t")
reject("SELECT k, time_bucket(INTERVAL '1 hour', tz, 'Europe/London') FROM t")
# Zone-dependent or calendar truncation and parts.
for unit in ["month", "year", "week"]:
    reject(f"SELECT k, date_trunc('{unit}', ts) FROM t")
for unit in ["second", "minute", "hour", "day"]:
    reject(f"SELECT k, date_trunc('{unit}', tz) FROM t")
for part in ["year", "month", "dow", "second", "epoch", "microsecond"]:
    reject(f"SELECT k, extract({part} FROM ts) FROM t")
reject("SELECT k, extract(hour FROM tz) FROM t")
reject("SELECT k, extract(minute FROM tz) FROM t")
# Conversions and arithmetic.
reject("SELECT k, CAST(ts AS DATE) FROM t")
reject("SELECT k, CAST(ts AS VARCHAR) FROM t")
reject("SELECT k, CAST(tz AS VARCHAR) FROM t")
reject("SELECT k FROM t WHERE CAST(ts AS DATE) = DATE '2016-01-01'")
reject("SELECT k, ts + INTERVAL '1 hour' FROM t")
reject("SELECT k, ts - TIMESTAMP '2000-01-01' FROM t")
reject("SELECT k FROM t WHERE ts > now()")


def rust_str(s):
    return '"' + s.replace("\\", "\\\\").replace('"', '\\"') + '"'


def main():
    con = duckdb.connect()
    con.execute("SET TimeZone = 'Europe/London'")
    con.execute("CREATE TABLE v(k BIGINT, us BIGINT)")
    con.executemany("INSERT INTO v VALUES (?, ?)", list(enumerate(VALUES)))
    con.execute(
        "CREATE TABLE t AS SELECT k, make_timestamp(us) AS ts, "
        "make_timestamp(us) AT TIME ZONE 'UTC' AS tz FROM v"
    )
    check = con.execute(
        "SELECT count(*) FROM t JOIN v USING (k) "
        "WHERE epoch_us(ts) IS DISTINCT FROM us OR epoch_us(tz) IS DISTINCT FROM us"
    ).fetchone()[0]
    assert check == 0, "the DuckDB table does not hold VALUES"

    out = sys.stdout
    out.write("// Generated by oracle/timestamps_duckdb.py with DuckDB "
              f"{duckdb.__version__}; do not edit.\n")
    out.write("// Session time zone Europe/London; timestamps as epoch_us.\n\n")
    out.write("/// Microseconds since 1970-01-01 UTC of t.ts and t.tz, row k.\n")
    out.write("pub(crate) const VALUES: &[Option<i64>] = &[\n")
    for v in VALUES:
        out.write(f"    {'None' if v is None else f'Some({v})'},\n")
    out.write("];\n\n")
    out.write("/// (SQL, DuckDB rows sorted, or None where GQE must reject the SQL).\n")
    out.write("pub(crate) const CASES: &[(&str, Option<&[&str]>)] = &[\n")
    for sql, rejected in CASES:
        try:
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
            rows = sorted(
                "|".join("NULL" if x is None else str(x) for x in row)
                for row in con.execute(wrapped).fetchall()
            )
            result = f"{types}: {rows}"
        except duckdb.Error as e:
            rows, result = None, f"error: {str(e).splitlines()[0]}"
        if rejected:
            out.write(f"    // DuckDB {result}\n")
            out.write(f"    ({rust_str(sql)}, None),\n")
        else:
            assert rows is not None, f"{sql}: {result}"
            out.write(f"    // DuckDB types {types}\n")
            out.write(f"    ({rust_str(sql)}, Some(&[{', '.join(rust_str(r) for r in rows)}])),\n")
    out.write("];\n")


if __name__ == "__main__":
    main()
