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
    # F20a (YEAR, MONTH): the last microsecond of 1 BC, the first of 1 AD, 2000-02-29 and
    # 2000-03-01 (leap day), 1900-03-01 (no leap day).
    -62_135_596_800_000_001, -62_135_596_800_000_000,
    951_782_400_000_000, 951_868_800_000_000, -2_203_891_200_000_000,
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

# The start of GQE's planning error for each case that it must reject (from lowered_rows: the
# SQL checks, the coerced-plan checks or the lowering; never Substrait or execution).
REJECTIONS = {
    "SELECT k FROM t WHERE ts >= TIMESTAMP(9) '2016-11-02'":
        "GQE does not convert to nanoseconds (TIMESTAMP(9) '2016-11-02')",
    "SELECT k FROM t WHERE ts BETWEEN TIMESTAMP(9) '2016-11-02' AND TIMESTAMP '2016-11-03'":
        "GQE does not convert to nanoseconds (TIMESTAMP(9) '2016-11-02')",
    "SELECT k FROM t WHERE ts >= TIMESTAMP(7) '2016-11-02'":
        "GQE does not convert to nanoseconds (TIMESTAMP(7) '2016-11-02')",
    "SELECT k FROM t WHERE ts >= TIMESTAMP_NS '2016-11-02'":
        "GQE cannot parse the SQL text",
    "SELECT k FROM t WHERE ts >= CAST('2016-11-02' AS TIMESTAMP_NS)":
        "GQE does not convert to nanoseconds (CAST('2016-11-02' AS TIMESTAMP_NS))",
    "SELECT k FROM t WHERE DATE '2016-01-01' + INTERVAL '1 month' = DATE '2016-02-01'":
        "GQE does not support the constant expression CAST(Utf8(\"2016-01-01\") AS Date32) + In",
    "SELECT k FROM t WHERE ts > TIMESTAMP '2016-01-01' AND DATE '2016-01-01' + INTERVAL '1 month' = DATE '2016-02-01'":
        "GQE does not support the interval INTERVAL '1 month'",
    "SELECT k FROM t WHERE tz >= '2022-07-01 00:00:00'":
        "GQE does not compare '2022-07-01 00:00:00' with a TIMESTAMP WITH TIME ZO",
    "SELECT k FROM t WHERE tz BETWEEN '2016-01-01' AND '2022-07-01'":
        "GQE does not compare '2016-01-01' with a TIMESTAMP WITH TIME ZONE: the s",
    "SELECT k FROM t WHERE tz IN ('2022-07-01 00:00:00')":
        "GQE does not compare '2022-07-01 00:00:00' with a TIMESTAMP WITH TIME ZO",
    "SELECT k FROM t WHERE tz >= TIMESTAMP '2022-07-01 00:00:00'":
        "GQE does not convert between timestamps with and without time zone (CAST",
    "SELECT a.k FROM t AS a JOIN t AS b ON a.ts = b.tz":
        "GQE does not convert between timestamps with and without time zone (a.ts",
    "SELECT k FROM t WHERE tz >= '2016-01-02 11:22:40.646325 +0000' AND tz < '2016-01-02 23:22:40.646325 +0000'":
        "GQE does not read '2016-01-02 11:22:40.646325 +0000' as a timestamp: it",
    "SELECT k FROM t WHERE tz >= '2016-01-02 11:22:40 Z'":
        "GQE does not read '2016-01-02 11:22:40 Z' as a timestamp: it accepts onl",
    "SELECT k FROM t WHERE tz >= '2016-01-02 11:22:40 UTC'":
        "GQE does not read '2016-01-02 11:22:40 UTC' as a timestamp: it accepts o",
    "SELECT k FROM t WHERE ts >= '2016-01-02+00'":
        "GQE does not read '2016-01-02+00' as a timestamp: it accepts only 'YYYY-",
    "SELECT k FROM t WHERE ts >= '2022-07-01 00:00:00+01'":
        "GQE does not convert '2022-07-01 00:00:00+01', which has a UTC offset, t",
    "SELECT k FROM t WHERE ts >= '2016-01-01 24:00:00'":
        "GQE does not read '2016-01-01 24:00:00' as a timestamp: it accepts only",
    "SELECT k FROM t WHERE ts >= TIMESTAMP '2016-01-01 24:00:00'":
        "GQE does not read '2016-01-01 24:00:00' as a timestamp: it accepts only",
    "SELECT k FROM t WHERE ts < '2016-12-31 23:59:60'":
        "GQE does not read '2016-12-31 23:59:60' as a timestamp: it accepts only",
    "SELECT k FROM t WHERE ts < TIMESTAMP '2500-01-01'":
        "GQE does not read '2500-01-01' as a timestamp: it accepts only 'YYYY-MM-",
    "SELECT k FROM t WHERE ts > '1600-01-01'":
        "GQE does not read '1600-01-01' as a timestamp: it accepts only 'YYYY-MM-",
    "SELECT k FROM t WHERE tz < '2016-01-01 00:00:00+15:00'":
        "GQE does not read '2016-01-01 00:00:00+15:00' as a timestamp: it accepts",
    "SELECT k FROM t WHERE ts < '2016-02-30'":
        "GQE does not read '2016-02-30' as a timestamp: it accepts only 'YYYY-MM-",
    "SELECT k FROM t WHERE ts < '2016-01-01 00:00:00.0000001'":
        "GQE does not read '2016-01-01 00:00:00.0000001' as a timestamp: it accep",
    "SELECT k FROM t WHERE ts < '2016-1-1'":
        "GQE does not read '2016-1-1' as a timestamp: it accepts only 'YYYY-MM-DD",
    "SELECT k, CAST(ts AS TIMESTAMP(3)) FROM t":
        "GQE does not cast to Timestamp(ms) (CAST(t.ts AS Timestamp(ms))): DuckDB",
    "SELECT k FROM t WHERE CAST(ts AS TIMESTAMP(3)) = TIMESTAMP '2016-01-01'":
        "GQE does not cast to Timestamp(ms) (CAST(t.ts AS Timestamp(ms))): DuckDB",
    "SELECT k FROM t WHERE CAST(ts AS TIMESTAMP(0)) BETWEEN TIMESTAMP '2016-01-01' AND TIMESTAMP '2016-01-02'":
        "GQE does not cast to Timestamp(s) (CAST(t.ts AS Timestamp(s))): DuckDB r",
    "SELECT k FROM t WHERE CAST(ts AS TIMESTAMP(3)) IN (TIMESTAMP '2016-01-01')":
        "GQE does not cast to Timestamp(ms) (CAST(t.ts AS Timestamp(ms))): DuckDB",
    "SELECT k FROM t WHERE ts >= CAST('2016-01-01 00:00:00.999999' AS TIMESTAMP(3))":
        "GQE does not cast to Timestamp(ms) (CAST(t.ts AS Timestamp(ms))): DuckDB",
    "SELECT k FROM t WHERE ts >= CAST(TIMESTAMP '2016-01-01 00:00:00.999999' AS TIMESTAMP(0))":
        "GQE does not cast to Timestamp(s) (CAST(t.ts AS Timestamp(s))): DuckDB r",
    "SELECT k, TRY_CAST(ts AS DATE) FROM t":
        "GQE does not support TRY_CAST with a temporal type (TRY_CAST(t.ts AS Dat",
    "SELECT k FROM t WHERE ts >= TRY_CAST('2016-01-01' AS TIMESTAMP)":
        "GQE does not support TRY_CAST with a temporal type (TRY_CAST(Utf8(\"2016-",
    "SELECT k FROM t WHERE ts >= TRY_CAST('2016-01-01 24:00:00' AS TIMESTAMP)":
        "GQE does not support TRY_CAST with a temporal type (TRY_CAST(Utf8(\"2016-",
    "SELECT k FROM t WHERE ts IN (TRY_CAST('2016-02-30' AS TIMESTAMP), TIMESTAMP '1970-01-01')":
        "GQE does not support TRY_CAST with a temporal type (TRY_CAST(Utf8(\"2016-",
    "SELECT k FROM t WHERE ts > CAST(k AS TIMESTAMP)":
        "GQE does not convert the number t.k (Int64) to Timestamp(s): DuckDB has",
    "SELECT k FROM t WHERE ts > TIMESTAMP '1970-01-01' AND CAST(k AS VARCHAR) > CAST(ts AS VARCHAR)":
        "GQE does not convert a timestamp to Utf8View (CAST(t.ts AS Utf8View))",
    "SELECT k, time_bucket(INTERVAL '1 day', ts) FROM t WHERE ts >= TIMESTAMP '1678-01-01' AND ts < TIMESTAMP '2261-12-31'":
        "GQE supports time_bucket only with a fixed width below one day, not 0 mo",
    "SELECT k, time_bucket(INTERVAL '1 month', ts) FROM t WHERE ts >= TIMESTAMP '1678-01-01' AND ts < TIMESTAMP '2261-12-31'":
        "GQE does not support the interval INTERVAL '1 month': it accepts only IN",
    "SELECT k, time_bucket(INTERVAL '1 year', ts) FROM t WHERE ts >= TIMESTAMP '1678-01-01' AND ts < TIMESTAMP '2261-12-31'":
        "GQE does not support the interval INTERVAL '1 year': it accepts only INT",
    "SELECT k, time_bucket('1 day', ts) FROM t WHERE ts >= TIMESTAMP '1678-01-01' AND ts < TIMESTAMP '2261-12-31'":
        "GQE does not support the interval '1 day': it accepts only INTERVAL '<n>",
    "SELECT k, time_bucket('1 week', ts) FROM t WHERE ts >= TIMESTAMP '1678-01-01' AND ts < TIMESTAMP '2261-12-31'":
        "GQE does not support the interval '1 week': it accepts only INTERVAL '<n",
    "SELECT k, time_bucket(INTERVAL '1 day 1 hour', ts) FROM t WHERE ts >= TIMESTAMP '1678-01-01' AND ts < TIMESTAMP '2261-12-31'":
        "GQE does not support the interval INTERVAL '1 day 1 hour': it accepts on",
    "SELECT k, time_bucket('1 hour 30 minutes', ts) FROM t WHERE ts >= TIMESTAMP '1678-01-01' AND ts < TIMESTAMP '2261-12-31'":
        "GQE does not support the interval '1 hour 30 minutes': it accepts only I",
    "SELECT k, time_bucket(INTERVAL '1 hour 30 minutes', ts) FROM t WHERE ts >= TIMESTAMP '1678-01-01' AND ts < TIMESTAMP '2261-12-31'":
        "GQE does not support the interval INTERVAL '1 hour 30 minutes': it accep",
    "SELECT k, time_bucket(INTERVAL '0 seconds', ts) FROM t WHERE ts >= TIMESTAMP '1678-01-01' AND ts < TIMESTAMP '2261-12-31'":
        "GQE supports time_bucket only with a width above zero and below one day,",
    "SELECT k, time_bucket(INTERVAL '1.5' HOUR, ts) FROM t WHERE ts >= TIMESTAMP '1678-01-01' AND ts < TIMESTAMP '2261-12-31'":
        "GQE does not support the interval INTERVAL '1.5' HOUR: it accepts only I",
    "SELECT k, time_bucket(INTERVAL '1.0000001 hour', ts) FROM t WHERE ts >= TIMESTAMP '1678-01-01' AND ts < TIMESTAMP '2261-12-31'":
        "GQE does not support the interval INTERVAL '1.0000001 hour': it accepts",
    "SELECT k, time_bucket(INTERVAL '1.5 hours', ts) FROM t WHERE ts >= TIMESTAMP '1678-01-01' AND ts < TIMESTAMP '2261-12-31'":
        "GQE does not support the interval INTERVAL '1.5 hours': it accepts only",
    "SELECT k, time_bucket(INTERVAL '+1 hour', ts) FROM t WHERE ts >= TIMESTAMP '1678-01-01' AND ts < TIMESTAMP '2261-12-31'":
        "GQE does not support the interval INTERVAL '+1 hour': it accepts only IN",
    "SELECT k, time_bucket('+1 hour', ts) FROM t WHERE ts >= TIMESTAMP '1678-01-01' AND ts < TIMESTAMP '2261-12-31'":
        "GQE does not support the interval '+1 hour': it accepts only INTERVAL '<",
    "SELECT k, time_bucket('1.5 hours', ts) FROM t WHERE ts >= TIMESTAMP '1678-01-01' AND ts < TIMESTAMP '2261-12-31'":
        "GQE does not support the interval '1.5 hours': it accepts only INTERVAL",
    "SELECT k, time_bucket(INTERVAL '-1 hour', ts) FROM t WHERE ts >= TIMESTAMP '1678-01-01' AND ts < TIMESTAMP '2261-12-31'":
        "GQE does not support the interval INTERVAL '-1 hour': it accepts only IN",
    "SELECT k, time_bucket(INTERVAL -1 HOUR, ts) FROM t WHERE ts >= TIMESTAMP '1678-01-01' AND ts < TIMESTAMP '2261-12-31'":
        # A DuckDB syntax error, rejected while parsing (src/sql_dialect.rs).
        "GQE does not read INTERVAL before -",
    "SELECT k, time_bucket(INTERVAL 1.5 HOUR, ts) FROM t WHERE ts >= TIMESTAMP '1678-01-01' AND ts < TIMESTAMP '2261-12-31'":
        # A DuckDB syntax error, rejected while parsing (src/sql_dialect.rs).
        "GQE does not read INTERVAL before 1.5",
    "SELECT k, time_bucket(INTERVAL '1' DAY, ts) FROM t WHERE ts >= TIMESTAMP '1678-01-01' AND ts < TIMESTAMP '2261-12-31'":
        "GQE supports time_bucket only with a fixed width below one day, not 0 mo",
    "SELECT k, time_bucket('15 hour'::INTERVAL, ts) FROM t WHERE ts >= TIMESTAMP '1678-01-01' AND ts < TIMESTAMP '2261-12-31'":
        "GQE supports time_bucket only with a constant width",
    "SELECT k, time_bucket('1 HOURS ', ts) FROM t WHERE ts >= TIMESTAMP '1678-01-01' AND ts < TIMESTAMP '2261-12-31'":
        "GQE does not support the interval '1 HOURS ': it accepts only INTERVAL '",
    "SELECT k, time_bucket(INTERVAL '01:00:00', ts) FROM t WHERE ts >= TIMESTAMP '1678-01-01' AND ts < TIMESTAMP '2261-12-31'":
        "GQE does not support the interval INTERVAL '01:00:00': it accepts only I",
    "SELECT k, time_bucket(INTERVAL '1 hour', ts, TIMESTAMP '2000-01-01 00:30:00') FROM t WHERE ts >= TIMESTAMP '1678-01-01' AND ts < TIMESTAMP '2261-12-31'":
        "time_bucket(UserDefined)",
    "SELECT k, time_bucket(INTERVAL '1 hour', ts, INTERVAL '30 minutes') FROM t WHERE ts >= TIMESTAMP '1678-01-01' AND ts < TIMESTAMP '2261-12-31'":
        "time_bucket(UserDefined)",
    "SELECT k, time_bucket(INTERVAL '1 hour', tz, 'Europe/London') FROM t WHERE tz >= '1678-01-01 00:00:00+00' AND tz < '2261-12-31 00:00:00+00'":
        "time_bucket(UserDefined)",
    "SELECT k, time_bucket(INTERVAL '7 minutes', ts) FROM t":
        "GQE cannot prove that time_bucket of t.ts stays in range: it needs filte",
    "SELECT k, time_bucket(INTERVAL '7 minutes', tz) FROM t WHERE tz IS NOT NULL":
        "GQE cannot prove that time_bucket of t.tz stays in range: it needs filte",
    "SELECT k, time_bucket(INTERVAL '1 hour', ts) FROM t WHERE ts >= TIMESTAMP '1678-01-01'":
        "GQE cannot prove that time_bucket of t.ts stays in range: it needs filte",
    "SELECT k, time_bucket(INTERVAL '1 hour', ts) FROM t WHERE ts < TIMESTAMP '2261-12-31'":
        "GQE cannot prove that time_bucket of t.ts stays in range: it needs filte",
    "SELECT k, date_trunc('hour', ts) FROM t WHERE ts < TIMESTAMP '2261-12-31'":
        "GQE cannot prove that date_trunc of t.ts stays in range: it needs filter",
    "SELECT k, date_trunc('hour', ts) FROM t WHERE k > 0 OR ts >= TIMESTAMP '1678-01-01'":
        "GQE cannot prove that date_trunc of t.ts stays in range: it needs filter",
    "SELECT time_bucket(INTERVAL '1 hour', a.ts) AS h FROM t AS a LEFT JOIN (SELECT max(ts) AS m FROM t WHERE ts >= TIMESTAMP '1678-01-01' AND ts < TIMESTAMP '2261-12-31') AS b ON a.ts = b.m":
        "GQE cannot prove that time_bucket of a.ts stays in range: it needs filte",
    "SELECT time_bucket(INTERVAL '1 hour', m) FROM (SELECT count(ts) AS n, sum(k) AS m2, max(ts) AS m FROM t WHERE ts >= TIMESTAMP '1678-01-01') AS b":
        "GQE cannot prove that time_bucket of b.m stays in range: it needs filter",
    "SELECT k, time_bucket(INTERVAL '1 hour', time_bucket(INTERVAL '1 minute', ts)) FROM t WHERE ts >= TIMESTAMP '1678-01-01' AND ts < TIMESTAMP '2261-12-31'":
        "GQE supports time_bucket only of a column, not of time_bucket(IntervalMo",
    "SELECT k, date_trunc('hour', date_trunc('minute', ts)) FROM t WHERE ts >= TIMESTAMP '1678-01-01' AND ts < TIMESTAMP '2261-12-31'":
        "GQE supports date_trunc only of a column, not of date_trunc(Utf8(\"minute",
    "SELECT k, extract(hour FROM date_trunc('minute', ts)) FROM t WHERE ts >= TIMESTAMP '1678-01-01' AND ts < TIMESTAMP '2261-12-31'":
        "GQE supports date_part only of a column, not of date_trunc(Utf8(\"minute\"",
    "SELECT k, extract(hour FROM coalesce(ts, tz)) FROM t":
        "GQE does not support date_part of a TIMESTAMP WITH TIME ZONE: DuckDB com",
    "SELECT k, date_trunc('year', ts) FROM t WHERE ts >= TIMESTAMP '1678-01-01' AND ts < TIMESTAMP '2261-12-31'":
        "GQE supports date_trunc only with the units [\"second\", \"minute\", \"hour\",",
    "SELECT k, date_trunc('week', ts) FROM t WHERE ts >= TIMESTAMP '1678-01-01' AND ts < TIMESTAMP '2261-12-31'":
        "GQE supports date_trunc only with the units [\"second\", \"minute\", \"hour\",",
    "SELECT k, date_trunc('second', tz) FROM t WHERE tz >= '1678-01-01 00:00:00+00' AND tz < '2261-12-31 00:00:00+00'":
        "GQE does not support date_trunc of a TIMESTAMP WITH TIME ZONE: DuckDB co",
    "SELECT k, date_trunc('minute', tz) FROM t WHERE tz >= '1678-01-01 00:00:00+00' AND tz < '2261-12-31 00:00:00+00'":
        "GQE does not support date_trunc of a TIMESTAMP WITH TIME ZONE: DuckDB co",
    "SELECT k, date_trunc('hour', tz) FROM t WHERE tz >= '1678-01-01 00:00:00+00' AND tz < '2261-12-31 00:00:00+00'":
        "GQE does not support date_trunc of a TIMESTAMP WITH TIME ZONE: DuckDB co",
    "SELECT k, date_trunc('day', tz) FROM t WHERE tz >= '1678-01-01 00:00:00+00' AND tz < '2261-12-31 00:00:00+00'":
        "GQE does not support date_trunc of a TIMESTAMP WITH TIME ZONE: DuckDB co",
    "SELECT k, extract(second FROM ts) FROM t":
        "GQE supports date_part only with the units [\"minute\", \"hour\", \"year\", \"month\", \"dow\", \"weekday\", \"isodow\"], not 'SECOND'",
    "SELECT k, extract(epoch FROM ts) FROM t":
        "GQE supports date_part only with the units [\"minute\", \"hour\", \"year\", \"month\", \"dow\", \"weekday\", \"isodow\"], not 'EPOCH'",
    "SELECT k, extract(microsecond FROM ts) FROM t":
        "GQE supports date_part only with the units [\"minute\", \"hour\", \"year\", \"month\", \"dow\", \"weekday\", \"isodow\"], not 'MICROSECOND'",
    "SELECT k, extract(quarter FROM ts) FROM t":
        "GQE supports date_part only with the units [\"minute\", \"hour\", \"year\", \"month\", \"dow\", \"weekday\", \"isodow\"], not 'QUARTER'",
    "SELECT k, extract(week FROM ts) FROM t":
        "GQE supports date_part only with the units [\"minute\", \"hour\", \"year\", \"month\", \"dow\", \"weekday\", \"isodow\"], not 'WEEK'",
    "SELECT k, extract(day FROM ts) FROM t":
        "GQE supports date_part only with the units [\"minute\", \"hour\", \"year\", \"month\", \"dow\", \"weekday\", \"isodow\"], not 'DAY'",
    "SELECT k, extract(doy FROM ts) FROM t":
        "GQE supports date_part only with the units [\"minute\", \"hour\", \"year\", \"month\", \"dow\", \"weekday\", \"isodow\"], not 'DOY'",
    "SELECT k, date_part('years', ts) FROM t":
        "GQE supports date_part only with the units [\"minute\", \"hour\", \"year\", \"month\", \"dow\", \"weekday\", \"isodow\"], not 'years'",
    "SELECT k, date_part('y', ts) FROM t":
        "GQE supports date_part only with the units [\"minute\", \"hour\", \"year\", \"month\", \"dow\", \"weekday\", \"isodow\"], not 'y'",
    "SELECT k, extract(year FROM tz) FROM t":
        "GQE does not support date_part of a TIMESTAMP WITH TIME ZONE: DuckDB com",
    "SELECT k, extract(month FROM tz) FROM t":
        "GQE does not support date_part of a TIMESTAMP WITH TIME ZONE: DuckDB com",
    "SELECT k, extract(year FROM date_trunc('minute', ts)) FROM t WHERE ts >= TIMESTAMP '1678-01-01' AND ts < TIMESTAMP '2261-12-31'":
        "GQE supports date_part only of a column, not of date_trunc(Utf8(\"minute\"",
    "SELECT k, extract(dow FROM DATE '2016-01-01') FROM t WHERE ts IS NOT NULL":
        "GQE supports date_part of a DATE in a query on timestamp columns only with the units [\"year\", \"month\"], not 'dow'",
    "SELECT k, extract(day FROM DATE '2016-01-01') FROM t WHERE ts IS NOT NULL":
        "GQE supports date_part of a DATE in a query on timestamp columns only with the units [\"year\", \"month\"], not 'day'",
    "SELECT k, extract(hour FROM tz) FROM t":
        "GQE does not support date_part of a TIMESTAMP WITH TIME ZONE: DuckDB com",
    "SELECT k, extract(minute FROM tz) FROM t":
        "GQE does not support date_part of a TIMESTAMP WITH TIME ZONE: DuckDB com",
    "SELECT k, CAST(ts AS DATE) FROM t":
        "GQE does not convert a timestamp to Date32 (CAST(t.ts AS Date32))",
    "SELECT k, CAST(ts AS VARCHAR) FROM t":
        "GQE does not convert a timestamp to Utf8View (CAST(t.ts AS Utf8View))",
    "SELECT k, CAST(tz AS VARCHAR) FROM t":
        "GQE does not convert a timestamp to Utf8View (CAST(t.tz AS Utf8View))",
    "SELECT k, ts + INTERVAL '1 hour' FROM t":
        "GQE supports TIMESTAMP ± INTERVAL (t.ts + IntervalMonthDayNano(\"IntervalMon",
    "SELECT k, ts - TIMESTAMP '2000-01-01' FROM t":
        "GQE supports TIMESTAMP - TIMESTAMP of two TIMESTAMP columns (an INTERVAL)",
    "SELECT k FROM t WHERE ts > now()":
        "GQE does not convert now() to the coarser Microsecond: DuckDB rounds whe",
    "SELECT k FROM t WHERE ts >= DATE '2000-01-01' + INTERVAL '1 hour'":
        "GQE does not support temporal arithmetic (CAST(Utf8(\"2000-01-01\") AS Dat",
    "SELECT k FROM t WHERE ts >= TIMESTAMP '2016-01-01' + INTERVAL '1 hour'":
        "GQE does not convert CAST(Utf8(\"2016-01-01\") AS Timestamp(ns)) + Interva",
    "SELECT k FROM t WHERE ts >= TIMESTAMP '2016-01-01' - INTERVAL '1 day'":
        "GQE does not convert CAST(Utf8(\"2016-01-01\") AS Timestamp(ns)) - Interva",
    "SELECT k FROM t WHERE ts >= DATE '2016-01-31' + INTERVAL '1 month'":
        "GQE does not support the interval INTERVAL '1 month': it accepts only IN",
    "SELECT k FROM t WHERE ts >= DATE '2016-01-01' + INTERVAL '1.5' DAY":
        "GQE does not support the interval INTERVAL '1.5' DAY: it accepts only IN",
    "SELECT k FROM t WHERE ts >= CAST('2016-01-01 12:00:00' AS DATE)":
        "GQE converts only a literal 'YYYY-MM-DD' (or with 00:00:00) to a DATE he",
    "SELECT k FROM t WHERE ts > 0":
        "Cannot infer common argument type for comparison operation Timestamp(µs)",
    "SELECT k FROM t WHERE time_bucket('1 hour', TRY_CAST('2000-01-01 24:00:00' AS TIMESTAMP)) IS NULL":
        "GQE supports time_bucket only of a loader rule L2 timestamp column, not",
    "SELECT k FROM t WHERE time_bucket('1 hour', TIMESTAMP '2016-01-01 00:30:00+01') = TIMESTAMP '2016-01-01'":
        "GQE supports time_bucket only of a loader rule L2 timestamp column, not",
    "SELECT k FROM t WHERE time_bucket('1 hour', CAST(TIMESTAMP '2016-01-01 00:59:59.9999' AS TIMESTAMP(0))) = TIMESTAMP '2016-01-01'":
        "GQE supports time_bucket only of a loader rule L2 timestamp column, not",
    "SELECT k FROM t WHERE CAST(ts AS TIMESTAMP(9)) > TIMESTAMP '2016-01-01'":
        "GQE does not convert to nanoseconds (CAST(ts AS TIMESTAMP(9))): DuckDB f",
    "SELECT k, CAST(ts AS TIMESTAMP(9)) FROM t":
        "GQE does not convert to nanoseconds (CAST(ts AS TIMESTAMP(9))): DuckDB f",
    "SELECT k FROM t WHERE ts > TIMESTAMP '2016-01-01' AND length(CAST(DATE '2016-11-01' + INTERVAL '1 day' AS VARCHAR)) = 10":
        "GQE supports DATE ± INTERVAL (CAST(Utf8(\"2016-11-01\") AS Date32) + Inter",
    "SELECT k, DATE '2016-11-01' + INTERVAL '1 day' FROM t WHERE ts IS NULL":
        "GQE supports DATE ± INTERVAL (CAST(Utf8(\"2016-11-01\") AS Date32) + Inter",
    "SELECT k, time_bucket(INTERVAL 2147483648 MICROSECOND, ts) FROM t WHERE ts >= TIMESTAMP '1678-01-01' AND ts < TIMESTAMP '2261-12-31'":
        "GQE does not support the interval INTERVAL 2147483648 MICROSECOND: it ac",
    "SELECT k FROM t WHERE ts IN (SELECT '2016-01-01')":
        "GQE does not compare a timestamp with the string output of a subquery (C",
    "SELECT k FROM t WHERE ts >= (SELECT '2016-01-01')":
        "GQE does not compare a timestamp with the string output of a subquery (C",
    "SELECT k FROM t WHERE ts >= (SELECT max(CAST('2016-01-01' AS VARCHAR)) FROM t)":
        "GQE does not compare a timestamp with the string output of a subquery (C",
    "SELECT k FROM t WHERE (SELECT 5) = '05'":
        "GQE does not support comparing Int64 with a string: DataFusion would com",
    "SELECT a.k FROM t AS a JOIN (SELECT '05' AS k) AS b USING (k)":
        "GQE does not support comparing Int64 with a string: DataFusion would com",
    "SELECT k FROM t WHERE k IN (SELECT '05')":
        "GQE does not support comparing Int64 with a string: DataFusion would com",
    "SELECT k FROM t WHERE '05' IN (SELECT k FROM t)":
        "GQE does not support comparing Int64 with a string: DataFusion would com",
    "SELECT k, CASE k WHEN '05' THEN 1 END FROM t":
        "GQE does not support comparing Int64 with a string: DataFusion would com",
}

CASES = []  # (sql, reject)


def ok(sql):
    CASES.append((sql, False))


def reject(sql):
    assert sql in REJECTIONS, f"no expected rejection for {sql}"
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
# F20a: YEAR and MONTH (proleptic Gregorian, astronomical years: 1 BC is year 0) are lowered for
# every value as well: Int64 civil-from-days arithmetic on non-negative intermediates, exact over
# the whole Int64 range, so no bound is needed (SNB bi-1 has only an upper bound).
ok("SELECT k, extract(year FROM ts), extract(month FROM ts), date_part('year', ts), "
   "date_part('month', ts) FROM t")
# Explicit NULLS LAST: the default NULL order of DESC differs (KNOWN-GQE-LIMITS B-11).
ok("SELECT extract(year FROM ts) AS y, extract(month FROM ts) AS m, count(*) FROM t "
   "GROUP BY y, m ORDER BY y DESC NULLS LAST, m")
ok("SELECT k FROM t WHERE extract(year FROM ts) = 2016 AND extract(month FROM ts) = 1")
ok("SELECT extract(year FROM ts) AS y, count(*) FROM t "
   "WHERE ts < '2010-08-01 12:12:48'::timestamp GROUP BY y ORDER BY y DESC")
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
# Zone-dependent or calendar truncation and parts; Spatial T (q03): the month of a TIMESTAMP.
ok(f"SELECT k, date_trunc('month', ts) FROM t WHERE {IN_RANGE}")
ok(f"SELECT date_trunc('month', ts) AS mo, count(*) FROM t WHERE {IN_RANGE} GROUP BY mo")
for unit in ["year", "week"]:
    reject(f"SELECT k, date_trunc('{unit}', ts) FROM t WHERE {IN_RANGE}")
for unit in ["second", "minute", "hour", "day"]:
    reject(f"SELECT k, date_trunc('{unit}', tz) FROM t WHERE {TZ_IN_RANGE}")
for part in ["second", "epoch", "microsecond", "quarter", "week", "day", "doy"]:
    reject(f"SELECT k, extract({part} FROM ts) FROM t")
# F38b (MLFE uc08, uc03): the day of the week of every Int64, Sunday = 0 (DOW, WEEKDAY) or 7
# (ISODOW), BIGINT as in DuckDB.
ok("SELECT k, extract(dow FROM ts), extract(weekday FROM ts), extract(isodow FROM ts), "
   "date_part('dow', ts), date_part('isodow', ts) FROM t")
ok("SELECT extract(dow FROM ts) AS d, count(*) FROM t GROUP BY d ORDER BY d NULLS LAST")
ok("SELECT k FROM t WHERE extract(dow FROM ts) = 0")
# F20a: YEAR and MONTH only of a TIMESTAMP column, with their own unit names.
reject("SELECT k, date_part('years', ts) FROM t")
reject("SELECT k, date_part('y', ts) FROM t")
reject("SELECT k, extract(year FROM tz) FROM t")
reject("SELECT k, extract(month FROM tz) FROM t")
reject(f"SELECT k, extract(year FROM date_trunc('minute', ts)) FROM t WHERE {IN_RANGE}")
# F25b (SNB bi-13): YEAR and MONTH of a DATE next to timestamp columns, as in a query without them
# (F38b's date_part); every other part of a DATE stays rejected there.
ok("SELECT k, extract(year FROM DATE '2016-01-01') FROM t WHERE ts IS NOT NULL")
ok("SELECT k, extract(month FROM DATE '2016-03-31'), date_part('year', DATE '1999-12-31'), "
   "date_part('month', DATE '1999-12-31') FROM t WHERE ts IS NOT NULL")
ok(f"SELECT k, 12 * extract(year FROM DATE '2012-11-09') + extract(month FROM DATE '2012-11-09') - "
   f"(12 * extract(year FROM ts) + extract(month FROM ts)) + 1 FROM t WHERE {IN_RANGE}")
reject("SELECT k, extract(dow FROM DATE '2016-01-01') FROM t WHERE ts IS NOT NULL")
reject("SELECT k, extract(day FROM DATE '2016-01-01') FROM t WHERE ts IS NOT NULL")
reject("SELECT k, extract(hour FROM tz) FROM t")
reject("SELECT k, extract(minute FROM tz) FROM t")
# Conversions and arithmetic, also of constants that DataFusion would fold.
reject("SELECT k, CAST(ts AS DATE) FROM t")
reject("SELECT k, CAST(ts AS VARCHAR) FROM t")
reject("SELECT k, CAST(tz AS VARCHAR) FROM t")
ok("SELECT k FROM t WHERE CAST(ts AS DATE) = DATE '2016-01-01'")
reject("SELECT k, ts + INTERVAL '1 hour' FROM t")
reject("SELECT k, ts - TIMESTAMP '2000-01-01' FROM t")
reject("SELECT k FROM t WHERE ts > now()")
reject("SELECT k FROM t WHERE ts >= DATE '2000-01-01' + INTERVAL '1 hour'")
reject("SELECT k FROM t WHERE ts >= TIMESTAMP '2016-01-01' + INTERVAL '1 hour'")
reject("SELECT k FROM t WHERE ts >= TIMESTAMP '2016-01-01' - INTERVAL '1 day'")
reject("SELECT k FROM t WHERE ts >= DATE '2016-01-31' + INTERVAL '1 month'")
reject("SELECT k FROM t WHERE ts >= DATE '2016-01-01' + INTERVAL '1.5' DAY")
reject("SELECT k FROM t WHERE ts >= CAST('2016-01-01 12:00:00' AS DATE)")
# Codex r2. A timestamp column compared with a number (DuckDB has no such comparison).
reject("SELECT k FROM t WHERE ts > 0")
# time_bucket in a query that reads no L2 column: DataFusion would fold it over constants.
reject("SELECT k FROM t WHERE time_bucket('1 hour', TRY_CAST('2000-01-01 24:00:00' AS TIMESTAMP)) IS NULL")
reject("SELECT k FROM t WHERE time_bucket('1 hour', TIMESTAMP '2016-01-01 00:30:00+01') = TIMESTAMP '2016-01-01'")
reject("SELECT k FROM t WHERE time_bucket('1 hour', CAST(TIMESTAMP '2016-01-01 00:59:59.9999' AS TIMESTAMP(0))) "
       "= TIMESTAMP '2016-01-01'")
# Conversions to nanoseconds: DuckDB fails beyond 2262.
reject("SELECT k FROM t WHERE CAST(ts AS TIMESTAMP(9)) > TIMESTAMP '2016-01-01'")
reject("SELECT k, CAST(ts AS TIMESTAMP(9)) FROM t")
# DATE ± INTERVAL outside a comparison: DuckDB returns a TIMESTAMP, DataFusion a DATE.
reject("SELECT k FROM t WHERE ts > TIMESTAMP '2016-01-01' "
       "AND length(CAST(DATE '2016-11-01' + INTERVAL '1 day' AS VARCHAR)) = 10")
reject("SELECT k, DATE '2016-11-01' + INTERVAL '1 day' FROM t WHERE ts IS NULL")
ok("SELECT k FROM t WHERE ts BETWEEN DATE '2015-12-31' AND DATE '2016-01-01' + INTERVAL '1 day'")
ok("SELECT k FROM t WHERE ts IN (DATE '2015-12-31' + INTERVAL '1 day', DATE '2022-06-18')")
# Unquoted interval counts beyond DuckDB's parser (32-bit).
ok(f"SELECT k, time_bucket(INTERVAL 2147483647 MICROSECOND, ts) FROM t WHERE {IN_RANGE}")
reject(f"SELECT k, time_bucket(INTERVAL 2147483648 MICROSECOND, ts) FROM t WHERE {IN_RANGE}")
# String subquery outputs compared with a timestamp (DuckDB rejects them).
reject("SELECT k FROM t WHERE ts IN (SELECT '2016-01-01')")
reject("SELECT k FROM t WHERE ts >= (SELECT '2016-01-01')")
reject("SELECT k FROM t WHERE ts >= (SELECT max(CAST('2016-01-01' AS VARCHAR)) FROM t)")
# Strings compared with numbers through a scalar subquery or join keys (class B, guarded).
reject("SELECT k FROM t WHERE (SELECT 5) = '05'")
reject("SELECT a.k FROM t AS a JOIN (SELECT '05' AS k) AS b USING (k)")
# Codex r3. Typed nanosecond literals (DuckDB fails converting the column beyond 2262).
reject("SELECT k FROM t WHERE ts >= TIMESTAMP(9) '2016-11-02'")
reject("SELECT k FROM t WHERE ts BETWEEN TIMESTAMP(9) '2016-11-02' AND TIMESTAMP '2016-11-03'")
reject("SELECT k FROM t WHERE ts >= TIMESTAMP(7) '2016-11-02'")
reject("SELECT k FROM t WHERE ts >= TIMESTAMP_NS '2016-11-02'")
reject("SELECT k FROM t WHERE ts >= CAST('2016-11-02' AS TIMESTAMP_NS)")
# Intervals in a plan that reads one L2 column are checked; constant month arithmetic is outside
# G-CF's reviewed grammar (r3) in every plan.
reject("SELECT k FROM t WHERE DATE '2016-01-01' + INTERVAL '1 month' = DATE '2016-02-01'")
reject("SELECT k FROM t WHERE ts > TIMESTAMP '2016-01-01' "
       "AND DATE '2016-01-01' + INTERVAL '1 month' = DATE '2016-02-01'")
# Strings compared with numbers: DataFusion compares text, DuckDB numbers.
reject("SELECT k FROM t WHERE k IN (SELECT '05')")
reject("SELECT k FROM t WHERE '05' IN (SELECT k FROM t)")
reject("SELECT k, CASE k WHEN '05' THEN 1 END FROM t")


# ---------------------------------------------------------------------------------------------
# F26 (SNB bi-16, bi-17). A: CAST(<TIMESTAMP column> AS DATE) <op> <DATE literal> as a conjunct of
# a WHERE or a join condition is the range of microseconds of that civil date (DuckDB floors, also
# before 1970). Boundaries: VALUES holds midnight -1/0/+1 us of 1970-01-01, 1970-01-02,
# 2016-01-01 and 1900-03-01, and pre-1970 values.
F26_DATE_REJECT = "GQE does not convert a timestamp to Date32 (CAST(t.ts AS Date32))"
F26_DATES = ["1970-01-01", "1969-12-31", "1970-01-02", "2016-01-01", "1900-03-01", "1939-11-24"]
for d in F26_DATES:
    for op in ["=", "<", "<=", ">", ">=", "<>"]:
        ok(f"SELECT k FROM t WHERE CAST(ts AS DATE) {op} DATE '{d}'")
    ok(f"SELECT k FROM t WHERE DATE '{d}' < CAST(ts AS DATE)")
    ok(f"SELECT k FROM t WHERE DATE '{d}' >= ts::date")
ok("SELECT k FROM t WHERE CAST(ts AS DATE) BETWEEN DATE '1969-12-31' AND DATE '1970-01-01'")
ok("SELECT k FROM t WHERE CAST(ts AS DATE) BETWEEN DATE '1970-01-02' AND DATE '2016-01-01'")
ok("SELECT k FROM t WHERE CAST(ts AS DATE) BETWEEN DATE '2016-01-01' AND DATE '1970-01-01'")
# bi-16's spelling, and two conjuncts on the same column (DataFusion would extract the cast as a
# common subexpression into a projection).
ok("SELECT k FROM t WHERE ts::date = '1970-01-01 00:00:00'::date")
ok("SELECT k FROM t WHERE CAST(ts AS DATE) >= DATE '1969-12-31' AND CAST(ts AS DATE) <= DATE '1970-01-02' AND k < 20")
ok("SELECT a.k, b.k FROM t AS a JOIN t AS b ON a.k = b.k AND CAST(a.ts AS DATE) = DATE '1970-01-01'")
ok("SELECT a.k, b.k FROM t AS a LEFT JOIN t AS b ON a.k = b.k AND CAST(b.ts AS DATE) <> DATE '1970-01-01'")
ok("SELECT count(*), count(DISTINCT k) FROM t WHERE CAST(ts AS DATE) < DATE '1970-01-01'")
for sql in [
    "SELECT k FROM t WHERE CAST(tz AS DATE) = DATE '2016-01-01'",
    "SELECT k FROM t WHERE CAST(ts AS DATE) IN (DATE '1970-01-01', DATE '2016-01-01')",
    "SELECT k FROM t WHERE CAST(ts AS DATE) NOT BETWEEN DATE '1969-12-31' AND DATE '1970-01-01'",
    "SELECT k FROM t WHERE CAST(ts AS DATE) = DATE '1970-01-01' OR k = 1",
    "SELECT k FROM t WHERE NOT (CAST(ts AS DATE) = DATE '1970-01-01')",
    "SELECT k FROM t WHERE CAST(ts AS DATE) = CAST(ts AS DATE)",
    "SELECT k FROM t WHERE CAST(ts AS DATE) < DATE '2016-01-01' + INTERVAL '1 day'",
    "SELECT CAST(ts AS DATE) AS d, count(*) FROM t GROUP BY 1",
    "SELECT k, CAST(ts AS DATE) = DATE '1970-01-01' FROM t",
    "SELECT k FROM t WHERE CASE WHEN CAST(ts AS DATE) = DATE '1970-01-01' THEN true ELSE false END",
    "SELECT k FROM t WHERE CAST(coalesce(ts, ts) AS DATE) = DATE '1970-01-01'",
]:
    REJECTIONS[sql] = F26_DATE_REJECT.replace("t.ts", "t.tz") if "tz" in sql else (
        "GQE does not convert a timestamp to Date32 (CAST(coalesce(" if "coalesce" in sql
        else F26_DATE_REJECT)
    reject(sql)
REJECTIONS["SELECT k FROM t WHERE CAST(ts AS DATE) < '2016-01-01 12:00:00'::date"] = F26_DATE_REJECT
reject("SELECT k FROM t WHERE CAST(ts AS DATE) < '2016-01-01 12:00:00'::date")

# C: TIMESTAMP ± INTERVAL of days to microseconds, as an operand of a comparison that is a
# top-level conjunct of a WHERE or a join condition (DuckDB adds a day as 24 hours to a TIMESTAMP).
# The overflow proof comes only from the loaded data's Parquet footer bounds of the column (F20a,
# Codex F26 r1 A1/A2): table b holds the rows of t without the extremes, and the tests give its
# ts column footer bounds; t's footers include the Int64 extremes, beyond any bound. Boundaries
# -1/0/+1 us around the shifted constants.
for interval, shifted in [
    ("INTERVAL '15 hour'", "1970-01-01 15:00:00"),
    ("'15 hour'::INTERVAL", "1970-01-01 15:00:00"),
    ("INTERVAL '1 day'", "1970-01-02"),
    ("INTERVAL 90 MINUTE", "1970-01-01 01:30:00"),
    ("INTERVAL '1 microsecond'", "1970-01-01 00:00:00.000001"),
    ("INTERVAL '1000 milliseconds'", "1970-01-01 00:00:01"),
    ("INTERVAL '2 seconds'", "1970-01-01 00:00:02"),
]:
    ok(f"SELECT k FROM b WHERE ts + {interval} < TIMESTAMP '{shifted}'")
    ok(f"SELECT k FROM b WHERE ts + {interval} >= TIMESTAMP '{shifted}'")
ok("SELECT k FROM b WHERE ts - INTERVAL '1 day' >= TIMESTAMP '1969-12-31'")
ok("SELECT k FROM b WHERE ts - INTERVAL '1 microsecond' <= TIMESTAMP '1969-12-31 23:59:59.999999'")
ok("SELECT k FROM b WHERE INTERVAL '1 day' + ts > DATE '1970-01-02'")
ok("SELECT k FROM b WHERE ts + INTERVAL '1 hour' BETWEEN TIMESTAMP '1970-01-01 01:00:00' AND TIMESTAMP '1970-01-02 01:00:00'")
ok("SELECT k FROM b WHERE ts + INTERVAL '1 hour' = TIMESTAMP '1970-01-01 01:00:00' AND k < 30")
# bi-17's shape: a non-equi join condition over b (data bounds through a subquery).
ok("SELECT x.k, y.k FROM (SELECT k, ts FROM b WHERE k < 3) AS x JOIN b AS y "
   "ON x.ts + INTERVAL '15 hour' < y.ts AND y.k < 20")
ok("SELECT x.k, count(DISTINCT y.k) AS n FROM b AS x JOIN b AS y "
   "ON (x.ts + '15 hour'::interval) < y.ts GROUP BY x.k ORDER BY n DESC, x.k")
# Codex F26 r1 A6: both sides of a semi join (EXISTS) resolve their own input.
ok("SELECT x.k FROM b AS x WHERE EXISTS (SELECT 1 FROM b AS y WHERE y.k = x.k + 1 "
   "AND y.ts + INTERVAL '1 hour' > x.ts)")
ok("SELECT x.k FROM b AS x WHERE NOT EXISTS (SELECT 1 FROM b AS y WHERE y.k = x.k + 1 "
   "AND x.ts + INTERVAL '1 hour' > y.ts)")
F26_POSITION = "GQE supports TIMESTAMP ± INTERVAL ("
F26_ARITHMETIC = "GQE does not support temporal arithmetic ("
F26_BOUNDS = "GQE cannot prove that t.ts ± INTERVAL stays in range"
for sql, message in [
    ("SELECT k FROM t WHERE ts + INTERVAL '1 hour' < TIMESTAMP '2016-01-01'", F26_BOUNDS),
    # Codex F26 r1 A1: predicates are no bounds (DuckDB fails on the extremes).
    (f"SELECT k FROM t WHERE {IN_RANGE} AND ts + INTERVAL '15 hour' < TIMESTAMP '1970-01-01 15:00:00'", F26_BOUNDS),
    ("SELECT k FROM t WHERE ts + '15 hour'::interval < TIMESTAMP '2012-10-08' AND ts::date BETWEEN DATE '2010-01-01' AND DATE '2013-01-01'", F26_BOUNDS),
    (f"SELECT x.k FROM (SELECT k, ts FROM t WHERE {IN_RANGE}) AS x JOIN b AS y ON x.ts + INTERVAL '15 hour' < y.ts", "GQE cannot prove that x.ts ± INTERVAL stays in range"),
    # Codex F26 r1 A2: a join's equality partner is no bound.
    ("SELECT x.k FROM t AS x JOIN (SELECT min(ts) AS lo, max(ts) AS hi FROM b) AS q ON x.ts = q.lo AND x.ts + INTERVAL '15 hour' < q.hi", "GQE cannot prove that x.ts ± INTERVAL stays in range"),
    # Codex F26 r1 A5: only top-level conjuncts of a WHERE or join condition.
    ("SELECT k, ts + INTERVAL '1 hour' < TIMESTAMP '2016-01-01' FROM b", F26_POSITION),
    ("SELECT sum(CASE WHEN ts + INTERVAL '1 hour' < TIMESTAMP '2016-01-01' THEN 1 ELSE 0 END) FROM b", F26_POSITION),
    ("SELECT k FROM b WHERE CASE WHEN ts + INTERVAL '1 hour' < TIMESTAMP '2016-01-01' THEN true ELSE false END", F26_POSITION),
    ("SELECT k FROM b WHERE ts + INTERVAL '1 hour' < TIMESTAMP '2016-01-01' OR k = 1", F26_POSITION),
    ("SELECT k FROM b WHERE NOT (ts + INTERVAL '1 hour' < TIMESTAMP '2016-01-01')", F26_POSITION),
    ("SELECT count(*) FROM b GROUP BY ts + INTERVAL '1 hour' < TIMESTAMP '2016-01-01'", F26_POSITION),
    ("SELECT k, ts + INTERVAL '1 hour' FROM b", F26_POSITION),
    ("SELECT k FROM b WHERE ts + INTERVAL '1 hour' + INTERVAL '1 hour' < TIMESTAMP '2016-01-01'", F26_ARITHMETIC),
    ("SELECT max(ts + INTERVAL '1 hour') FROM b", F26_POSITION),
    ("SELECT k FROM b WHERE CAST(ts + INTERVAL '1 hour' AS DATE) = DATE '2016-01-01'", "GQE does not convert a timestamp to Date32"),
    ("SELECT k FROM b WHERE coalesce(ts, ts) + INTERVAL '1 hour' < TIMESTAMP '2016-01-01'", F26_ARITHMETIC),
    (f"SELECT k FROM t WHERE {TZ_IN_RANGE} AND tz + INTERVAL '1 hour' < tz", F26_ARITHMETIC),
    (f"SELECT k FROM t WHERE {TZ_IN_RANGE} AND tz + INTERVAL '1 day' < tz", F26_ARITHMETIC),
    (f"SELECT k FROM t WHERE {TZ_IN_RANGE} AND tz - INTERVAL '1 microsecond' < tz", F26_ARITHMETIC),
    ("SELECT k FROM b WHERE ts + INTERVAL '1 month' < TIMESTAMP '2016-01-01'", "GQE does not support the interval INTERVAL '1 month'"),
    ("SELECT k FROM b WHERE DATE '2016-01-01' + INTERVAL '1 hour' < ts", F26_ARITHMETIC),
    # time_bucket and date_trunc keep F20a's bounds: none for a pushed-down scan filter or a join
    # condition (Codex F26 r1 A1/A2, the r1 extension removed).
    (f"SELECT k FROM t WHERE {IN_RANGE} AND time_bucket(INTERVAL '1 hour', ts) = TIMESTAMP '2016-01-01'", "GQE cannot prove that time_bucket of t.ts stays in range"),
    (f"SELECT x.k FROM (SELECT k, ts FROM t WHERE {IN_RANGE}) AS x JOIN t AS y ON date_trunc('hour', x.ts) = y.ts", "GQE cannot prove that date_trunc of x.ts stays in range"),
]:
    REJECTIONS[sql] = message
    reject(sql)


# The rows of the extremes. DuckDB 1.5.6 propagates column statistics through date_trunc and
# time_bucket while planning, so a query with them fails on a table that holds the extremes even if
# its filters exclude them. Such a case is run on the other rows; GQE, which filters first, returns
# that result over the whole table: a known divergence (KNOWN-GQE-LIMITS.md), labelled as such in
# the generated case (`divergence`) and reported apart by the test.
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
    # F26: the rows of t without the extremes, whose ts column the tests give footer bounds.
    con.execute("CREATE VIEW b AS SELECT * FROM t_in_range")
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
    out.write("/// (SQL, DuckDB's result, or the start of GQE's planning error where it must reject the\n")
    out.write("/// SQL).\n")
    out.write("pub(crate) const CASES: &[(&str, Result<Expected, &str>)] = &[\n")
    for sql, rejected in CASES:
        note = ""
        note_error = None
        try:
            result = run(con, sql)
        except duckdb.Error as e:
            if "date_trunc" in sql or "time_bucket" in sql:
                con.execute("CREATE OR REPLACE VIEW t AS SELECT * FROM t_in_range")
                try:
                    result = run(con, sql)
                    note_error = str(e).splitlines()[0]
                    note = f" (KNOWN DIVERGENCE: on the rows in range; on all rows: {note_error})"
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
            out.write(f"    ({rust_str(sql)}, Err({rust_str(REJECTIONS[sql])})),\n")
        else:
            assert rows is not None, f"{sql}: {text}"
            gqe_types = [GQE_TYPES[t] for t in types]
            out.write(f"    // DuckDB types {types}{note}\n")
            out.write(f"    ({rust_str(sql)}, Ok(Expected {{\n")
            out.write(f"        types: &[{', '.join(rust_str(t) for t in gqe_types)}],\n")
            out.write(f"        ordered: {'true' if ordered else 'false'},\n")
            out.write(f"        rows: &[{', '.join(rust_str(r) for r in rows)}],\n")
            divergence = f"DuckDB on all rows: {note_error}" if note else None
            out.write(f"        divergence: {'None' if divergence is None else 'Some(' + rust_str(divergence) + ')'},\n")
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
