#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""F20a r2: where DuckDB 1.5.6's time_bucket and date_trunc equal GQE's Int64 lowering.

GQE lowers time_bucket(width, t) to t - pmod(t - origin, width) (origin 2000-01-03) and
date_trunc(unit, t) to t - pmod(t, unit), over microseconds. DuckDB computes time_bucket of a
TIMESTAMP WITH TIME ZONE through ICU, whose calendar holds double milliseconds: beyond about 2^53
ms it rounds (Codex F20a r1: -9007199254740993000 and -9007199254740992000 fall into one
millisecond bucket). This probe compares both, value by value, for sub-day widths (corpus widths,
widths that do not divide a second or a day, random widths) over values densely around the
limit LIMIT = 2^53 * 1000 - one day (microseconds) and its neighbours, and prints:
- per path, the number of differences with |t| <= LIMIT (must be 0) and beyond it;
- DuckDB's rows at the limit that tests/temporal_data_bounds.rs pins.

A data bound (crate::data_bounds) is admitted only within [-LIMIT, LIMIT]. TIMESTAMP (without time
zone) shows no difference up to GQE's SAFE range here, but is held to the same limit.

Run (offline): experiment/guard/limited.sh --mem 8G -- <duckdb 1.5.6 venv>/bin/python -I \
    oracle/time_bucket_precision_duckdb.py
"""

import random

import duckdb

ORIGIN = 946_857_600_000_000
DAY = 86_400_000_000
M53 = 2**53 * 1000
LIMIT = M53 - DAY
SAFE_MAX = 2**63 - 1 - DAY


def bucket(v, w):
    return v - ((v - ORIGIN) % w)


def trunc(v, w):
    return v - (v % w)


def main():
    random.seed(11)
    con = duckdb.connect()
    con.execute("SET TimeZone = 'Europe/London'")
    widths = [1, 1000, 1001, 999_999, 7_000_000, 60_000_000, 3_600_000_000, DAY - 1, DAY // 2 + 1]
    widths += [random.randint(1, DAY - 1) for _ in range(40)]
    values = set()
    for sign in (1, -1):
        for base in (LIMIT, M53, M53 - ORIGIN, M53 + ORIGIN):
            values.update(sign * (base + d) for d in range(-20_000, 20_001, 3))
        values.update(sign * random.randint(LIMIT - 2 * 10**15, LIMIT) for _ in range(20_000))
        values.update(sign * random.randint(LIMIT - DAY, LIMIT) for _ in range(5_000))
        values.update(sign * random.randint(LIMIT, M53 + 10**15) for _ in range(5_000))
        values.update(sign * random.randint(M53, SAFE_MAX) for _ in range(3_000))
    values = sorted(values)
    con.execute("CREATE TABLE v(t BIGINT)")
    con.executemany("INSERT INTO v VALUES (?)", [(x,) for x in values])
    for kind, make in [("TIMESTAMP WITH TIME ZONE", "make_timestamptz(t)"),
                       ("TIMESTAMP", "make_timestamp(t)")]:
        inside = beyond = 0
        for w in widths:
            rows = con.execute(
                f"SELECT t, try(epoch_us(time_bucket(to_microseconds({w}), {make}))) FROM v"
            ).fetchall()
            for t, r in rows:
                if r is None or r != bucket(t, w):
                    if abs(t) <= LIMIT:
                        inside += 1
                    else:
                        beyond += 1
        print(f"time_bucket {kind}: {len(values)} values x {len(widths)} widths, "
              f"differences within LIMIT {inside}, beyond {beyond}")
        assert inside == 0
    inside = beyond = 0
    for unit, w in [("second", 1_000_000), ("minute", 60_000_000), ("hour", 3_600_000_000), ("day", DAY)]:
        rows = con.execute(f"SELECT t, try(epoch_us(date_trunc('{unit}', make_timestamp(t)))) FROM v").fetchall()
        for t, r in rows:
            if r is None or r != trunc(t, w):
                inside += abs(t) <= LIMIT
                beyond += abs(t) > LIMIT
    print(f"date_trunc TIMESTAMP: differences within LIMIT {inside}, beyond {beyond}")
    assert inside == 0

    # The rows that tests/temporal_data_bounds.rs pins (table cpu_near, ts_near).
    near = [-LIMIT, -LIMIT + 1001, LIMIT - 1]
    con.execute("CREATE TABLE cpu AS SELECT make_timestamptz(t) AS time, i + 0.5 AS usage_user "
                "FROM (SELECT unnest(?) AS t, generate_subscripts(?, 1) - 1 AS i)", [near, near])
    for w in ["'1 microsecond'", "'1 millisecond'", "INTERVAL 1001 MICROSECOND", "'60 seconds'"]:
        print(w, con.execute(f"SELECT epoch_us(time_bucket({w}, time)) AS b, max(usage_user) FROM cpu "
                             "GROUP BY b ORDER BY b DESC").fetchall())
    con.execute("CREATE TABLE h AS SELECT make_timestamp(t) AS ts FROM (SELECT unnest(?) AS t)", [near])
    print("date_trunc minute", con.execute(
        "SELECT epoch_us(date_trunc('minute', ts)) AS m, count(*) FROM h GROUP BY m ORDER BY m").fetchall())


if __name__ == "__main__":
    main()
