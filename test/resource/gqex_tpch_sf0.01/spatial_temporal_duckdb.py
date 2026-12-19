# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Spatial T and S2b (SpatialBench q03, q10): the temporal columns of `trip` and the tables
`gqex_temporal` and `gqex_temporal_bad`, and the DuckDB 1.5.6 results (spatial 04270fe) of
DATE_TRUNC('month', TIMESTAMP), AVG(TIMESTAMP - TIMESTAMP), ST_DWithin of a point and a constant
POLYGON and a LEFT join on ST_Within (experiment/design/SPATIAL-T-INTERVAL.md).

Run after spatial_polygons_duckdb.py --write: python -I spatial_temporal_duckdb.py [FIXTURE_DIR]
[--write]. With --write it rewrites `trip` with the S2 columns and t_pickuptime, t_dropofftime
(TIMESTAMP, loaded as BIGINT microseconds by rule L2), t_distance and t_fare (DECIMAL(15,5),
loaded as DOUBLE by rule L1), writes `gqex_temporal` and `gqex_temporal_bad`, and lists the three
tables in `load_manifest_spatial.json` with their parts and COPY statements under the placeholder
directory `@DATA@` (the tests substitute the fixture directory: the parts give the data bounds
that DATE_TRUNC needs, crate::data_bounds). It prints, from DuckDB over the same values:
- the `exact_case` entries of ExecutesSpatialTemporal in flight_sql_tpch_test.cpp (q03 and q10
  first: the packaged SQL bytes of spatialbench/, which the tests read; the other queries are
  semantic fixtures) and the DuckDB outcome of each refused or failing query;
- the rows of rust/gqe-cli/tests/spatial_temporal.rs;
- the samples of test/executor/spatial_temporal_test.cpp.

DuckDB 1.5.6 (src/function/scalar/operator/subtract.cpp:76, src/common/types/interval.cpp:517-537):
TIMESTAMP - TIMESTAMP is the INTERVAL (0 months, d days, u micros) with d = delta / DAY and
u = delta % DAY (C++ truncation), delta the checked INT64 difference of the microseconds. AVG of
an INTERVAL (extension/core_functions/aggregate/algebraic/avg.cpp:181-212) sums the three parts
apart (INT32 months and days, INT64 micros, each addition overflow-checked: sum_helpers.hpp:83-95,
add.cpp:30-35) and finalizes with C++ truncating division; the micros remainder U % n is added
undivided. Intervals compare and sort by the truncating normalization
(src/include/duckdb/common/types/interval.hpp:36-70, 178-195). The client receives an INTERVAL
as Python's timedelta of Interval::GetMicro (interval.cpp:407, 30-day months), which the harness
stores as duration[us]; GQE returns that duration (Arrow Duration(Microsecond)). This script
checks its port of each formula (`interval_avg`, `normalized`, `encode`) against DuckDB.
"""

import datetime as dt
import hashlib
import json
import os
import struct
import sys
import textwrap

import duckdb

DAY = 86_400_000_000
EPOCH = dt.datetime(1970, 1, 1)
INT32 = (-(2 ** 31), 2 ** 31 - 1)
INT64 = (-(2 ** 63), 2 ** 63 - 1)
# The largest group whose INT64 micros sum cannot overflow in any order: n * (DAY - 1) <= 2^63 - 1.
MAX_COUNT = (2 ** 63 - 1) // (DAY - 1)
# The order encoding of a normalized interval (months m, days d in (-30, 30), micros u in
# (-DAY, DAY)): E = m * K1 + d * K2 + u, lexicographic in (m, d, u) and equal only for equal
# triples, as DuckDB compares intervals.
K2 = 2 * DAY
K1 = 120 * DAY

FLAGSTAFF = ("POLYGON((-111.9060 34.7347, -111.6160 34.7347, -111.6160 35.0047, -111.9060 35.0047, "
             "-111.9060 34.7347))")
# SpatialBench q03 and q10 as packaged for the campaign (byte copies of the request's sql/q03.sql
# and sql/q10.sql, with their SHA-256): the tests run these bytes.
PACKAGED = {
    "q03.sql": "20e41b78c5d3c5af5fb9c76c041578e1da4451b976c4b87135515a81cec53e41",
    "q10.sql": "5e793dbeb10ab9cdb6123973f1b948596f322f14bdaef190237a94c83101f33f",
}


def packaged(name):
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "spatialbench", name)
    with open(path, "rb") as f:
        data = f.read()
    assert hashlib.sha256(data).hexdigest() == PACKAGED[name], name
    return data.decode()


Q03 = packaged("q03.sql")
Q10 = packaged("q10.sql")
# The ST_Within LEFT join of q10, from zone (preserved, probed) to trip (built).
Q10_JOIN = ("FROM zone AS z LEFT JOIN trip AS t ON ST_Within(ST_GeomFromWKB(t.t_pickuploc), "
            "ST_GeomFromWKB(z.z_boundary))")


# --- DuckDB's interval arithmetic ---------------------------------------------------------------

def tdiv(a, b):
    """C++ integer division (truncation toward zero)."""
    q = abs(a) // abs(b)
    return q if (a >= 0) == (b > 0) else -q


def tmod(a, b):
    return a - tdiv(a, b) * b


def difference(a, b):
    """DuckDB's TIMESTAMP a - b as (days, micros); None for an INT64 overflow (DuckDB fails)."""
    delta = a - b
    if not INT64[0] <= delta <= INT64[1]:
        return None
    return tdiv(delta, DAY), tmod(delta, DAY)


def interval_avg(parts):
    """DuckDB's AVG of month-free intervals [(days, micros)] as (days, micros), avg.cpp:181-212."""
    n = len(parts)
    if n == 0:
        return None
    D = sum(d for d, _ in parts)
    U = sum(u for _, u in parts)
    days = tdiv(D, n)
    drem = tmod(D, n)
    micros = tdiv(U, n) + tmod(U, n) + tdiv(drem * DAY, n)
    return days, micros


def normalized(days, micros):
    """interval_t::Normalize (interval.hpp:178-195) of (0, days, micros): (months, days, micros)."""
    carry = tdiv(micros, DAY)
    micros -= carry * DAY
    days += carry
    months = tdiv(days, 30)
    return months, days - months * 30, micros


def encode(days, micros):
    m, d, u = normalized(days, micros)
    return m * K1 + d * K2 + u


def folded(days, micros):
    """Interval::GetMicro: the microseconds that the client receives."""
    return days * DAY + micros


def iso_duration(us):
    """arrow-rs's display of a Duration(Microsecond): chrono's TimeDelta Display (ISO 8601)."""
    if us == 0:
        return "P0D"
    sign = "-" if us < 0 else ""
    a = abs(us)
    secs, frac = divmod(a, 1_000_000)
    text = f"{sign}PT{secs}"
    if frac:
        text += "." + f"{frac:06d}".rstrip("0")
    return text + "S"


def micros_of(value):
    """Microseconds since 1970 of a DuckDB TIMESTAMP literal (via DuckDB)."""
    return value


# --- tables -------------------------------------------------------------------------------------

def splitmix64(state):
    while True:
        state = (state + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
        z = state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
        yield z ^ (z >> 31)


def us(text):
    """Microseconds since 1970 of 'YYYY-MM-DD HH:MM:SS[.ffffff]' (proleptic Gregorian, AD)."""
    fmt = "%Y-%m-%d %H:%M:%S.%f" if "." in text else "%Y-%m-%d %H:%M:%S"
    t = dt.datetime.strptime(text, fmt)
    return (t - EPOCH) // dt.timedelta(microseconds=1)


# Pickups that end or start a month, a leap day and the epoch (DATE_TRUNC's month boundaries).
BOUNDARY_PICKUPS = [
    "2020-02-29 23:59:59.999999", "2020-03-01 00:00:00", "2019-12-31 23:59:59.999999",
    "2020-01-01 00:00:00", "2020-02-01 00:00:00.000001", "2020-01-31 12:00:00",
]


def trip_times(keys):
    """(t_pickuptime, t_dropofftime, t_distance, t_fare) per trip key, in microseconds and
    DECIMAL(15,5) text. Pickups between 2019-11-15 and 2020-04-15 (month boundaries and the leap
    day among them); durations up to 4 hours with sub-second parts, and per key: a NULL pickup or
    dropoff, a zero or negative duration, durations over a day."""
    rng = splitmix64(31)
    start, span = us("2019-11-15 00:00:00"), us("2020-04-15 00:00:00") - us("2019-11-15 00:00:00")
    out = {}
    for k in keys:
        pickup = start + next(rng) % span
        if k % 37 == 0:
            pickup = us(BOUNDARY_PICKUPS[(k // 37) % len(BOUNDARY_PICKUPS)])
        duration = next(rng) % (4 * 3600 * 1_000_000)
        if k % 50 == 0:
            duration = -(next(rng) % (3600 * 1_000_000)) - 1
        if k % 61 == 0:
            duration = 0
        if k % 73 == 0:
            duration = DAY + next(rng) % (2 * DAY)
        dropoff = pickup + duration
        if k % 83 == 0:
            dropoff = None
        if k % 79 == 0:
            pickup = None
        distance = next(rng) % 5_000_000          # 0 .. 49.99999
        fare = 200_000 + next(rng) % 9_800_000     # 2 .. 99.99999
        out[k] = (pickup, dropoff, f"{distance // 100000}.{distance % 100000:05d}",
                  f"{fare // 100000}.{fare % 100000:05d}")
    return out


def temporal_rows():
    """(k, g, a, b, z, d): a, b TIMESTAMP and z TIMESTAMP WITH TIME ZONE as microseconds, d a DATE
    as days. The groups g of AVG(a - b):
    1 positive durations with a micros remainder (U % n != 0: DuckDB adds it undivided);
    2 negative durations; 3 and 4 mixed signs: DuckDB's normalization orders 3 (2 days -12 hours)
    above 4 (1 day 13 hours), whose total is larger; 5 equal totals with different parts;
    6 NULLs among the values; 7 only NULLs (AVG NULL); 8 over 30 days (a month in the order);
    9 a negative day remainder; 10 month boundaries, leap days and dates before 1970 (DATE_TRUNC)."""
    rows = []
    k = 0

    def add(g, a, b):
        nonlocal k
        k += 1
        z = None if a is None else a + 3600 * 1_000_000 * (k % 5)
        d = None if a is None else a // DAY
        rows.append((k, g, a, b, z, d))

    base = us("2021-06-15 08:00:00")
    for delta in (5, 0, 0):                                  # micros remainder 5 % 3 = 2
        add(1, base + 3 * DAY + delta, base)
    add(1, base + 7_200_000_123, base)
    for delta in (-5, -DAY - 1, -3_600_000_001):
        add(2, base + delta, base)
    add(3, base + 4 * DAY, base)                           # (4, 0) and (0, -(DAY - 1)): avg (2, -DAY / 2)
    add(3, base - (DAY - 1), base)
    add(4, base + DAY + 13 * 3_600_000_000, base)          # 1 day 13 hours
    add(5, base + DAY + 12 * 3_600_000_000, base)          # 1 day 12 hours (same total as group 3)
    add(6, base + 90_000_000, base)
    add(6, None, base)
    add(6, base + 30_000_000, None)
    add(7, None, base)
    add(7, base, None)
    add(8, base + 29 * DAY + 30 * 3_600_000_000, base)     # 29 days 30 hours = 1 month 6 hours
    add(8, base + 31 * DAY, base)
    add(9, base - 3 * DAY, base)                           # D = -1, n = 2: days 0, remainder -1
    add(9, base + 2 * DAY + 7, base)
    for text in ("2020-02-29 23:59:59.999999", "2020-03-01 00:00:00", "2000-02-29 12:00:00",
                 "1900-02-28 23:59:59.999999", "1900-03-01 00:00:00", "1969-12-31 23:59:59.999999",
                 "1970-01-01 00:00:00", "2024-12-31 23:59:59.999999", "1600-02-29 06:30:00"):
        add(10, us(text), us(text) - 1)
    return rows


def bad_rows():
    """(k, a, b): k = 1 a difference outside INT64 (DuckDB: 'Timestamp difference is out of
    bounds', inserted as literals); k 2..25 24 differences of 8e18 microseconds (92,592,592 days)
    each, whose INT32 day sum overflows (DuckDB fails)."""
    rows = [(1, None, None)]
    for k in range(2, 26):
        rows.append((k, 4 * 10 ** 18, -4 * 10 ** 18))
    return rows


# --- printing -----------------------------------------------------------------------------------

def text(v):
    """arrow-rs's display of a value (gqe-cli's table); NULL prints as an empty cell. Every
    printed DOUBLE is 0.0 or between 1e-3 and 1e4, where arrow-rs and Python print alike."""
    if v is None:
        return ""
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, float):
        assert v == 0.0 or 1e-3 <= abs(v) < 1e4, v
        return repr(v)
    if isinstance(v, dt.timedelta):
        return iso_duration(v // dt.timedelta(microseconds=1))
    if isinstance(v, dt.datetime):
        return str((v - EPOCH) // dt.timedelta(microseconds=1))   # GQE returns L2 microseconds
    return str(v)


def pretty(columns, rows):
    if not rows:
        return ["Results (0 rows):", "++", "++", "++"]
    cells = [[text(v) for v in row] for row in rows]
    widths = [max([len(c)] + [len(r[i]) for r in cells]) for i, c in enumerate(columns)]
    line = "+" + "+".join("-" * (w + 2) for w in widths) + "+"
    out = [f"Results ({len(rows)} rows):", line,
           "|" + "|".join(f" {c.ljust(w)} " for c, w in zip(columns, widths)) + "|", line]
    out += ["|" + "|".join(f" {v.ljust(w)} " for v, w in zip(r, widths)) + "|" for r in cells]
    out.append(line)
    return out


def cpp_string(sql, first, rest):
    lines, current, indent = [], "", first
    for word in sql.split(" "):
        piece = word if not current else current + " " + word
        if current and len(indent) + len(piece) + 3 > 100:
            lines.append(indent + '"' + current.replace("\\", "\\\\") + ' "')
            current, indent = word, rest
        else:
            current = piece
    lines.append(indent + '"' + current.replace("\\", "\\\\") + '"')
    return "\n".join(lines)


A = "AVG(a - b)"
FLIGHT = [
    ("SpatialBench q03 (the packaged SQL, spatialbench/q03.sql): ST_DWithin of the pickups and a "
     "constant POLYGON, per pickup month (NULL pickups last) the AVG of the trip durations (an "
     "INTERVAL, returned as a duration)", Q03),
    ("SpatialBench q10 (the packaged SQL, spatialbench/q10.sql): every zone with the trips within "
     "it (LEFT join on ST_Within), zones without trips NULL-extended (AVG NULL, COUNT 0, last)",
     Q10),
    ("AVG(TIMESTAMP - TIMESTAMP) per group, ordered by it as DuckDB orders intervals (normalized "
     "months, days, micros: group 3 above group 4), NULL last",
     f"SELECT g, {A} AS m, COUNT(a - b) AS n FROM gqex_temporal GROUP BY g ORDER BY m DESC NULLS "
     "LAST, g"),
    ("The same ascending: the order is not the order of the totals",
     f"SELECT g, {A} AS m FROM gqex_temporal WHERE g <> 7 GROUP BY g ORDER BY m, g"),
    ("AVG over all rows (one group)", f"SELECT {A} AS m, COUNT(*) AS n FROM gqex_temporal"),
    ("AVG over no rows: NULL", f"SELECT {A} AS m FROM gqex_temporal WHERE k < 0"),
    ("No groups", f"SELECT g, {A} AS m FROM gqex_temporal WHERE k < 0 GROUP BY g"),
    ("TIMESTAMP - TIMESTAMP as an output and an ORDER BY key",
     "SELECT k, a - b AS d FROM gqex_temporal WHERE g IN (2, 3, 8, 9) ORDER BY d DESC, k"),
    ("DATE_TRUNC('month', TIMESTAMP): month boundaries, leap days, dates before 1970",
     "SELECT k, DATE_TRUNC('month', a) AS mo FROM gqex_temporal WHERE g = 10 ORDER BY k"),
    ("DATE_TRUNC('month', TIMESTAMP) as a grouping key, NULL first",
     "SELECT DATE_TRUNC('month', a) AS mo, COUNT(*) AS n FROM gqex_temporal GROUP BY mo ORDER BY mo "
     "NULLS FIRST"),
    ("ST_DWithin(point, constant POLYGON) as a value; the polygon as the first argument",
     f"SELECT t.t_tripkey, ST_DWithin(ST_GeomFromText('{FLAGSTAFF}'), "
     "ST_GeomFromWKB(t.t_pickuploc), 0.02) AS w FROM trip AS t WHERE t.t_tripkey <= 12 ORDER BY "
     "t.t_tripkey"),
    ("ST_DWithin with a POLYGON with a hole: inside the hole only within the distance of its ring",
     "SELECT COUNT(*) AS n FROM trip AS t WHERE ST_DWithin(ST_GeomFromWKB(t.t_pickuploc), "
     "ST_GeomFromText('POLYGON ((-112.3 34.9, -111.3 34.9, -111.3 35.7, -112.3 35.7, -112.3 34.9), "
     "(-112.0 35.1, -111.6 35.1, -111.6 35.5, -112.0 35.5, -112.0 35.1))'), 0.01)"),
    ("A LEFT join on ST_Within with the points preserved: points outside every zone NULL-extended",
     "SELECT t.t_tripkey, z.z_zonekey FROM trip AS t LEFT JOIN zone AS z ON "
     "ST_Within(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromWKB(z.z_boundary)) WHERE t.t_tripkey <= "
     "20 ORDER BY t.t_tripkey, z.z_zonekey"),
    ("Semantic fixture: q10's LEFT join counted. Zone 434037 matches 498 trips, zone 2 270 (one "
     "probe row repeated in many pairs); every pair is kept and only the 4 zones without a trip "
     "are NULL-extended",
     f"SELECT COUNT(*) AS n, COUNT(t.t_tripkey) AS trips, COUNT(DISTINCT z.z_zonekey) AS zones "
     f"{Q10_JOIN}"),
    ("Semantic fixture: q10's LEFT join, count only", f"SELECT COUNT(*) AS n {Q10_JOIN}"),
    ("Semantic fixture: the matches per zone of q10's LEFT join (NULL-extended zones count 1 row, "
     "0 trips)",
     f"SELECT z.z_zonekey, COUNT(*) AS n, COUNT(t.t_tripkey) AS trips {Q10_JOIN} GROUP BY "
     "z.z_zonekey ORDER BY z.z_zonekey"),
    ("Semantic fixture: a LEFT join without probe rows",
     "SELECT COUNT(*) AS n FROM (SELECT * FROM zone WHERE z_zonekey < 0) AS z LEFT JOIN trip AS t "
     "ON ST_Within(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromWKB(z.z_boundary))"),
    ("A LEFT join on ST_Intersects of the zones with no trip: every zone NULL-extended",
     "SELECT z.z_zonekey, COUNT(t.t_tripkey) AS n FROM zone AS z LEFT JOIN (SELECT * FROM trip "
     "WHERE t_tripkey < 0) AS t ON ST_Intersects(ST_GeomFromWKB(t.t_pickuploc), "
     "ST_GeomFromWKB(z.z_boundary)) GROUP BY z.z_zonekey ORDER BY z.z_zonekey"),
]
# (what, sql, kind): kind "refused" at planning, "fails" at execution as DuckDB does.
REFUSED = [
    ("DATE_TRUNC('month') of a TIMESTAMP WITH TIME ZONE (DuckDB truncates in its time zone)",
     "SELECT DATE_TRUNC('month', z) AS mo FROM gqex_temporal", "refused"),
    ("DATE_TRUNC('month') of a DATE (DuckDB returns a TIMESTAMP)",
     "SELECT DATE_TRUNC('month', d) AS mo FROM gqex_temporal", "refused"),
    ("DATE_TRUNC('year')", "SELECT DATE_TRUNC('year', a) AS y FROM gqex_temporal", "refused"),
    ("TIMESTAMP WITH TIME ZONE - TIMESTAMP WITH TIME ZONE",
     "SELECT AVG(z - z) AS m FROM gqex_temporal", "refused"),
    ("an INTERVAL compared", "SELECT k FROM gqex_temporal WHERE a - b > INTERVAL '1 hour'", "refused"),
    ("an INTERVAL in arithmetic", "SELECT AVG(a - b) + INTERVAL '1 day' AS m FROM gqex_temporal",
     "refused"),
    ("SUM of an INTERVAL", "SELECT SUM(a - b) AS s FROM gqex_temporal", "refused"),
    ("AVG(DISTINCT) of an INTERVAL", "SELECT AVG(DISTINCT a - b) AS m FROM gqex_temporal", "refused"),
    ("an INTERVAL as a grouping key",
     "SELECT a - b AS iv, COUNT(*) AS n FROM gqex_temporal GROUP BY iv", "refused"),
    ("an AVG of an INTERVAL in a HAVING",
     "SELECT g FROM gqex_temporal GROUP BY g HAVING AVG(a - b) > INTERVAL '1 day'", "refused"),
    ("ST_DWithin of a point and a constant MULTIPOLYGON",
     "SELECT COUNT(*) AS n FROM trip AS t WHERE ST_DWithin(ST_GeomFromWKB(t.t_pickuploc), "
     "ST_GeomFromText('MULTIPOLYGON (((0 0, 1 0, 1 1, 0 0)))'), 1.0)", "refused"),
    ("a constant POLYGON with an open ring",
     "SELECT COUNT(*) AS n FROM trip AS t WHERE ST_DWithin(ST_GeomFromWKB(t.t_pickuploc), "
     "ST_GeomFromText('POLYGON ((0 0, 1 0, 1 1, 0 1))'), 1.0)", "refused"),
    ("ST_Within of a point and a constant POLYGON (S2b supports ST_DWithin only)",
     f"SELECT COUNT(*) AS n FROM trip AS t WHERE ST_Within(ST_GeomFromWKB(t.t_pickuploc), "
     f"ST_GeomFromText('{FLAGSTAFF}'))", "refused"),
    ("a LEFT join on ST_Within and a condition on the preserved side",
     "SELECT COUNT(*) AS n FROM zone AS z LEFT JOIN trip AS t ON ST_Within(ST_GeomFromWKB("
     "t.t_pickuploc), ST_GeomFromWKB(z.z_boundary)) AND z.z_zonekey > 2", "refused"),
    ("a difference outside INT64", "SELECT AVG(a - b) AS m FROM gqex_temporal_bad WHERE k = 1",
     "fails"),
    ("the INT32 sum of the days overflows",
     "SELECT AVG(a - b) AS m FROM gqex_temporal_bad WHERE k > 1", "fails"),
]
RUST = [("Q03", Q03), ("Q10", Q10), ("GROUPS", FLIGHT[2][1]), ("DIFFERENCES", FLIGHT[7][1]),
        ("MONTHS", FLIGHT[8][1])]


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    fixture = args[0] if args else os.path.dirname(os.path.abspath(__file__))
    con = duckdb.connect()
    con.execute("SET memory_limit = '2GB'")
    con.execute("SET threads = 4")
    con.execute("SET TimeZone = 'UTC'")
    con.execute("LOAD spatial")
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    sys.dont_write_bytecode = True
    import spatial_polygons_duckdb as s2  # noqa: E402 (the S2 zones and trips)

    con.execute("CREATE TABLE zone (z_zonekey BIGINT NOT NULL, z_name VARCHAR, z_boundary BLOB)")
    con.executemany("INSERT INTO zone VALUES (?, ?, ?)", s2.zones())
    trips = s2.trips()
    times = trip_times([k for k, _, _ in trips])
    con.execute("CREATE TABLE trip (t_tripkey BIGINT NOT NULL, t_tip DOUBLE, t_pickuploc BLOB, "
                "t_pickuptime TIMESTAMP, t_dropofftime TIMESTAMP, t_distance DECIMAL(15,5), "
                "t_fare DECIMAL(15,5))")
    con.executemany("INSERT INTO trip VALUES (?, ?, ?, make_timestamp(?), make_timestamp(?), "
                    "CAST(? AS DECIMAL(15,5)), CAST(? AS DECIMAL(15,5)))",
                    [(k, tip, wkb) + times[k] for k, tip, wkb in trips])
    con.execute("CREATE TABLE gqex_temporal (k BIGINT NOT NULL, g BIGINT, a TIMESTAMP, "
                "b TIMESTAMP, z TIMESTAMP WITH TIME ZONE, d DATE)")
    con.executemany("INSERT INTO gqex_temporal VALUES (?, ?, make_timestamp(?), make_timestamp(?), "
                    "make_timestamp(?)::TIMESTAMPTZ, NULL)",
                    [(k, g, a, b, z) for k, g, a, b, z, _ in temporal_rows()])
    # The DATE column: the date of a.
    con.execute("UPDATE gqex_temporal SET d = CAST(a AS DATE)")
    con.execute("CREATE TABLE gqex_temporal_bad (k BIGINT NOT NULL, a TIMESTAMP, b TIMESTAMP)")
    bad = bad_rows()
    con.executemany("INSERT INTO gqex_temporal_bad VALUES (?, make_timestamp(?), make_timestamp(?))",
                    bad[1:])
    con.execute("INSERT INTO gqex_temporal_bad VALUES (1, TIMESTAMP '294247-01-10 04:00:54.775806', "
                "TIMESTAMP '290309-12-22 (BC) 00:00:00')")

    # The port of DuckDB's interval arithmetic equals DuckDB: per group the parts of AVG, the
    # differences and the order.
    rows = con.execute("SELECT g, epoch_us(a), epoch_us(b) FROM gqex_temporal").fetchall()
    groups = {}
    for g, a, b in rows:
        groups.setdefault(g, [])
        if a is not None and b is not None:
            groups[g].append(difference(a, b))
    parts_sql = ("SELECT g, datepart('month', m), datepart('day', m), datepart('hour', m) * 3600000000 "
                 "+ datepart('minute', m) * 60000000 + datepart('microsecond', m) FROM (SELECT g, "
                 "AVG(a - b) AS m FROM gqex_temporal GROUP BY g)")
    for g, months, days, micros in con.execute(parts_sql).fetchall():
        port = interval_avg(groups[g])
        if port is None:
            assert months is None, g
            continue
        assert (months, days, micros) == (0,) + port, (g, months, days, micros, port)
    order = [g for g, in con.execute("SELECT g FROM gqex_temporal GROUP BY g ORDER BY AVG(a - b) "
                                     "DESC NULLS LAST, g").fetchall()]
    port_order = sorted(groups, key=lambda g: (groups[g] == [],
                                               -encode(*interval_avg(groups[g])) if groups[g] else 0,
                                               g))
    assert order == port_order, (order, port_order)
    totals = {g: folded(*interval_avg(v)) for g, v in groups.items() if v}
    assert totals[3] < totals[4] and order.index(3) < order.index(4), totals
    for (k, a, b) in con.execute("SELECT k, epoch_us(a), epoch_us(b) FROM gqex_temporal WHERE a IS "
                                 "NOT NULL AND b IS NOT NULL").fetchall():
        d = con.execute(f"SELECT datepart('day', a - b), datepart('hour', a - b) * 3600000000 + "
                        f"datepart('minute', a - b) * 60000000 + datepart('microsecond', a - b) "
                        f"FROM gqex_temporal WHERE k = {k}").fetchone()
        assert tuple(d) == difference(a, b), (k, d)
    print(f"// the interval port equals DuckDB: {len(groups)} groups, order {order}")
    trip_rows = con.execute("SELECT epoch_us(t_pickuptime), epoch_us(t_dropofftime) FROM trip").fetchall()
    assert all(difference(a, b) is not None for a, b in trip_rows if a is not None and b is not None)

    if "--write" in sys.argv:
        manifest_path = os.path.join(fixture, "load_manifest_spatial.json")
        with open(manifest_path) as f:
            manifest = json.load(f)
        names = ("trip", "gqex_temporal", "gqex_temporal_bad")
        manifest["tables"] = [t for t in manifest["tables"] if t["gqe_name"] not in names]

        def column(name, duckdb_type, gqe_type, rule=None):
            quoted = f'"{name}"'
            export = {"L3": f"CAST({quoted} AS VARCHAR)", "L2": f"epoch_us({quoted})",
                      "L1": f"CAST({quoted} AS DOUBLE)"}.get(rule, quoted)
            parquet = {"BIGINT": "int64", "DOUBLE": "double", "VARCHAR": "string",
                       "DATE": "date32[day]"}[gqe_type]
            return {"name": name, "source_name": name, "duckdb_type": duckdb_type,
                    "gqe_type": gqe_type, "parquet_type": parquet, "export_expr": export,
                    "rule": rule}

        layouts = {
            "trip": (2, "t_tripkey", [
                column("t_tripkey", "BIGINT", "BIGINT"), column("t_tip", "DOUBLE", "DOUBLE"),
                column("t_pickuploc", "BLOB", "VARCHAR", "L3"),
                column("t_pickuptime", "TIMESTAMP", "BIGINT", "L2"),
                column("t_dropofftime", "TIMESTAMP", "BIGINT", "L2"),
                column("t_distance", "DECIMAL(15,5)", "DOUBLE", "L1"),
                column("t_fare", "DECIMAL(15,5)", "DOUBLE", "L1")]),
            "gqex_temporal": (1, "k", [
                column("k", "BIGINT", "BIGINT"), column("g", "BIGINT", "BIGINT"),
                column("a", "TIMESTAMP", "BIGINT", "L2"), column("b", "TIMESTAMP", "BIGINT", "L2"),
                column("z", "TIMESTAMP WITH TIME ZONE", "BIGINT", "L2"),
                column("d", "DATE", "DATE")]),
            "gqex_temporal_bad": (1, "k", [
                column("k", "BIGINT", "BIGINT"), column("a", "TIMESTAMP", "BIGINT", "L2"),
                column("b", "TIMESTAMP", "BIGINT", "L2")]),
        }
        for name, (part_count, key, columns) in layouts.items():
            directory = os.path.join(fixture, name)
            os.makedirs(directory, exist_ok=True)
            for f in os.listdir(directory):
                os.remove(os.path.join(directory, f))
            select = ", ".join(f"{c['export_expr']} AS \"{c['name']}\"" for c in columns)
            parts, total = [], 0
            for part in range(part_count):
                file = f"{name}_{part}.parquet"
                path = os.path.join(directory, file)
                con.execute(f"COPY (SELECT {select} FROM {name} WHERE {key} % {part_count} = {part} "
                            f"ORDER BY {key}) TO '{path}' (FORMAT parquet, COMPRESSION zstd)")
                rows_in = con.execute(f"SELECT count(*) FROM read_parquet('{path}')").fetchone()[0]
                total += rows_in
                with open(path, "rb") as fh:
                    digest = hashlib.sha256(fh.read()).hexdigest()
                parts.append({"relative": f"{name}/{file}", "remote_path": f"@DATA@/{name}/{file}",
                              "sha256": digest, "rows": rows_in, "bytes": os.path.getsize(path)})
            ddl = ", ".join(f"{c['name']} {c['gqe_type']}" for c in columns)
            manifest["tables"].append({
                "gqe_name": name, "duckdb_ident": name, "rows": total,
                "statements": [f"DROP TABLE IF EXISTS {name}", f"CREATE TABLE {name} ({ddl})",
                               f"COPY {name} FROM '@DATA@/{name}' (FORMAT parquet)"],
                "columns": columns, "parts": parts})
        with open(manifest_path, "w") as f:
            json.dump(manifest, f, indent=1)
            f.write("\n")

    print("// Flight: ExecutesSpatialTemporal")
    for comment, sql in FLIGHT:
        result = con.execute(sql)
        name = next((n for n in PACKAGED if packaged(n) == sql), None)
        columns = [d[0] for d in result.description]
        table = pretty(columns, result.fetchall())
        print("\n".join(textwrap.wrap(comment, 96, initial_indent="    // ",
                                       subsequent_indent="    // ")))
        # The packaged queries are the test's std::string variables q03 and q10 (the file stems).
        print(f"    {{{os.path.splitext(name)[0]},  // read by the test" if name
              else cpp_string(sql, "    {", "     ") + ",")
        print("\n".join(f'     "{t}\\n"' for t in table[:-1]))
        print(f'     "{table[-1]}\\n"}},')

    print("// Flight: RejectsSpatialTemporalOutsideTheScope (DuckDB's outcome)")
    for what, sql, kind in REFUSED:
        try:
            outcome = con.execute(sql).fetchall()
        except duckdb.Error as e:
            outcome = f"{type(e).__name__}: {str(e).splitlines()[0]}"
        print(f"//   [{kind}] {what}: {sql} -> {str(outcome)[:160]}")

    print("// Rust: tests/spatial_temporal.rs")
    for name, sql in RUST:
        print(f"// {name}: {sql}")
        for row in con.execute(sql).fetchall():
            print("    &[" + ", ".join('"NULL"' if v is None else f'"{text(v)}"' for v in row)
                  + "],")

    print("// C++: test/executor/spatial_temporal_test.cpp")
    print("// (a, b) -> (days, micros, E) of a - b:")
    for k, g, a, b, _, _ in temporal_rows():
        if a is not None and b is not None:
            d, u = difference(a, b)
            print(f"  {{{a}LL, {b}LL, {d}LL, {u}LL, {encode(d, u)}LL}},")
    # ST_DWithin(point, constant POLYGON, r) at r = DuckDB's ST_Distance and the double below it,
    # one query per sample (a constant distance: DuckDB's prepared path, as in q03). r is a cast
    # string: a long decimal literal is a DECIMAL(18, 18) whose DOUBLE is rounded twice.
    import math
    hole = ("POLYGON ((-112.3 34.9, -111.3 34.9, -111.3 35.7, -112.3 35.7, -112.3 34.9), "
            "(-112.0 35.1, -111.6 35.1, -111.6 35.5, -112.0 35.5, -112.0 35.1))")
    print("// (polygon, trip key, distance bits, DWithin at it, DWithin below it):")
    for pi, polygon in enumerate((FLAGSTAFF, hole)):
        near = con.execute(
            f"SELECT t_tripkey, ST_Distance(ST_GeomFromWKB(t_pickuploc), ST_GeomFromText('{polygon}'))"
            " AS d FROM trip WHERE t_pickuploc IS NOT NULL AND d < 0.6 AND d > 0 ORDER BY "
            "t_tripkey LIMIT 40").fetchall()
        for key, d in near:
            below = math.nextafter(d, 0.0)
            got = []
            for r in (d, below):
                got.append(con.execute(
                    f"SELECT ST_DWithin(ST_GeomFromWKB(t_pickuploc), ST_GeomFromText('{polygon}'), "
                    f"'{r!r}'::DOUBLE) FROM trip WHERE t_tripkey = {key}").fetchone()[0])
            bits = struct.unpack("<Q", struct.pack("<d", d))[0]
            print(f"  {{{pi}, {key}, 0x{bits:016X}ULL, {str(got[0]).lower()}, "
                  f"{str(got[1]).lower()}}},")
    print("// (P, N, U, n) -> (E, folded micros) of AVG:")
    for g, v in sorted(groups.items()):
        if not v:
            continue
        P = sum(max(d, 0) for d, _ in v)
        N = sum(min(d, 0) for d, _ in v)
        U = sum(u for _, u in v)
        r = interval_avg(v)
        print(f"  {{{P}LL, {N}LL, {U}LL, {len(v)}LL, {encode(*r)}LL, {folded(*r)}LL}},  // g = {g}")


if __name__ == "__main__":
    main()
