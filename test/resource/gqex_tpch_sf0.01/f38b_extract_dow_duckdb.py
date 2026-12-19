# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""F38b: the DuckDB 1.5.6 results of ExecutesExtractDayOfWeek in flight_sql_tpch_test.cpp.

Run: python -I f38b_extract_dow_duckdb.py [FIXTURE_DIR] (default: this directory). Prints the
`exact_case` entry (gqe-cli's arrow pretty table) of every case, as f38_collate_c_duckdb.py does:
first ExecutesExtractDayOfWeek (orders, DATE), then ExecutesExtractDayOfWeekOfTimestamps (the
spatial fixture's TIMESTAMP columns, Int64 microseconds loaded by rule L2: gqex_temporal.a has
negative values, -1, 0 and NULLs, trip.t_pickuptime 1,150 values and NULLs).

MLFE uc08: `EXTRACT(DOW FROM date)` (uc03 extracts WEEK, MONTH and YEAR, not DOW). DuckDB numbers the days of the week from Sunday = 0 to
Saturday = 6 (DOW, and its alias WEEKDAY), ISODOW from Monday = 1 to Sunday = 7, for a DATE and a
TIMESTAMP alike, as BIGINT (as every date part; F38b r2). The script asserts these conventions on
two known dates and that every case covers all seven days.
"""

import os
import sys

import duckdb

CASES = [
    # every day of the week over all orders, exact counts
    ("e_dow", "SELECT EXTRACT(DOW FROM o_orderdate) AS d, count(*) AS n, min(o_orderdate) AS f FROM "
     "orders GROUP BY d ORDER BY d"),
    # a TIMESTAMP
    ("e_dow_ts", "SELECT EXTRACT(DOW FROM CAST(o_orderdate AS TIMESTAMP)) AS d, count(*) AS n FROM "
     "orders GROUP BY d ORDER BY d"),
    # uc08's weekday_number
    ("e_uc08", "SELECT CASE WHEN EXTRACT(DOW FROM o_orderdate) = 0 THEN 7 ELSE EXTRACT(DOW FROM "
     "o_orderdate) END AS w, count(*) AS n FROM orders GROUP BY w ORDER BY w"),
    # F38b r2 (Codex review-f38b-r1): uc08's weekday_number with the THEN literal typed INTEGER;
    # DuckDB's CASE is BIGINT
    ("e_uc08_int", "SELECT CASE WHEN EXTRACT(DOW FROM o_orderdate) = 0 THEN 7::INTEGER ELSE "
     "EXTRACT(DOW FROM o_orderdate) END AS w, count(*) AS n FROM orders GROUP BY w ORDER BY w"),
    # F38b r2 (Codex review-f38b-r1): an ISODOW that DataFusion's optimizer folds (2024-06-02 is a
    # Sunday: 7)
    ("e_isodow_folded", "SELECT EXTRACT(ISODOW FROM CASE WHEN TRUE THEN DATE '2024-06-02' ELSE "
     "o_orderdate END) AS i, count(*) AS n FROM orders GROUP BY i"),
    # F38b r2: Codex's G-CF r2 counterexample, formerly refused (RejectsConstantsFoldedUnlikeDuckDB):
    # with EXTRACT BIGINT the sum is DuckDB's BIGINT 2147483648, not DataFusion's wrapped Int32
    ("e_gcf_sum", "SELECT count(*) AS c FROM orders WHERE o_orderkey < 2147483647::INTEGER + "
     "EXTRACT(MONTH FROM DATE '2000-01-01')"),
    # WEEKDAY is DOW in DuckDB
    ("e_weekday", "SELECT EXTRACT(WEEKDAY FROM o_orderdate) AS d, count(*) AS n FROM orders GROUP "
     "BY d ORDER BY d"),
    # ISODOW: Monday = 1 to Sunday = 7
    ("e_isodow", "SELECT EXTRACT(ISODOW FROM o_orderdate) AS d, count(*) AS n FROM orders GROUP BY "
     "d ORDER BY d"),
    # a filter on Sunday, and rows
    ("e_sunday", "SELECT o_orderkey, o_orderdate FROM orders WHERE EXTRACT(DOW FROM o_orderdate) = "
     "0 ORDER BY o_orderkey LIMIT 5"),
    # empty input
    ("e_empty", "SELECT EXTRACT(DOW FROM o_orderdate) AS d, count(*) AS n FROM orders WHERE "
     "o_orderkey < 0 GROUP BY d"),
]

TIMESTAMP_CASES = [
    # every row of gqex_temporal: TIMESTAMP a (before 1970, -1, 0, NULL). A DATE part beside
    # timestamp columns (EXTRACT(DOW FROM d)) is refused by the timestamp lowering, a scope limit
    # older than F38b; the Flight test checks that refusal.
    ("t_rows", "SELECT k, EXTRACT(DOW FROM a) AS dow, EXTRACT(WEEKDAY FROM a) AS wd, EXTRACT(ISODOW "
     "FROM a) AS iso FROM gqex_temporal ORDER BY k"),
    # trip: every day of the week and the NULL group
    ("t_trip", "SELECT EXTRACT(DOW FROM t_pickuptime) AS d, count(*) AS n FROM trip GROUP BY d ORDER "
     "BY d NULLS LAST"),
    # uc08's weekday_number of a TIMESTAMP
    ("t_uc08", "SELECT CASE WHEN EXTRACT(DOW FROM t_pickuptime) = 0 THEN 7 ELSE EXTRACT(DOW FROM "
     "t_pickuptime) END AS w, count(*) AS n FROM trip GROUP BY w ORDER BY w NULLS LAST"),
]


def text(v):
    """arrow-rs's display of a value; NULL prints as an empty cell."""
    return "" if v is None else str(v)


def pretty(columns, rows):
    """gqe-cli's result banner and arrow pretty table (no table for zero rows)."""
    if not rows:
        return [f"Results ({len(rows)} rows):"]
    cells = [[text(v) for v in row] for row in rows]
    widths = [max([len(c)] + [len(r[i]) for r in cells]) for i, c in enumerate(columns)]
    line = "+" + "+".join("-" * (w + 2) for w in widths) + "+"
    out = [f"Results ({len(rows)} rows):", line,
           "|" + "|".join(f" {c.ljust(w)} " for c, w in zip(columns, widths)) + "|", line]
    out += ["|" + "|".join(f" {v.ljust(w)} " for v, w in zip(r, widths)) + "|" for r in cells]
    out.append(line)
    return out


def cpp_string(sql, first, rest):
    """`sql` as adjacent C++ string literals of at most 100 columns, split after spaces."""
    lines, current, indent = [], "", first
    for word in sql.split(" "):
        piece = word if not current else current + " " + word
        if current and len(indent) + len(piece) + 3 > 100:
            lines.append(indent + '"' + current + ' "')
            current, indent = word, rest
        else:
            current = piece
    lines.append(indent + '"' + current + '"')
    return "\n".join(lines)


def main():
    fixture = sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(os.path.abspath(__file__))
    con = duckdb.connect()
    con.execute(f"CREATE VIEW orders AS SELECT * FROM read_parquet('{fixture}/orders/*.parquet')")
    # The L2 columns as DuckDB's TIMESTAMP (load_manifest_spatial.json: duckdb_type TIMESTAMP).
    con.execute("CREATE VIEW gqex_temporal AS SELECT k, g, make_timestamp(a) AS a, d FROM "
                f"read_parquet('{fixture}/gqex_temporal/*.parquet')")
    con.execute("CREATE VIEW trip AS SELECT make_timestamp(t_pickuptime) AS t_pickuptime FROM "
                f"read_parquet('{fixture}/trip/*.parquet')")
    # 2024-06-02 is a Sunday, 2024-06-03 a Monday.
    for value in ["DATE '2024-06-02'", "TIMESTAMP '2024-06-02 23:59:59'"]:
        assert con.execute(f"SELECT EXTRACT(DOW FROM {value}), EXTRACT(WEEKDAY FROM {value}), "
                           f"EXTRACT(ISODOW FROM {value})").fetchone() == (0, 0, 7), value
    assert con.execute("SELECT EXTRACT(DOW FROM DATE '2024-06-03'), "
                       "EXTRACT(ISODOW FROM DATE '2024-06-03')").fetchone() == (1, 1)
    for name, sql in CASES + TIMESTAMP_CASES:
        if name == TIMESTAMP_CASES[0][0]:
            print("    // ExecutesExtractDayOfWeekOfTimestamps")
        result = con.execute(sql)
        columns = [d[0] for d in result.description]
        # Every date part is BIGINT in DuckDB (F38b r2).
        assert str(result.description[0][1]) == "BIGINT" or name == "t_rows", (name, result.description)
        rows = result.fetchall()
        assert con.execute(sql).fetchall() == rows, name
        if name in ("t_trip", "t_uc08"):
            assert len(rows) == 8 and rows[-1][0] is None, name
        elif name == "e_empty":
            assert not rows, name
        elif name == "e_gcf_sum":
            assert rows == [(15000,)], name
        elif name == "e_isodow_folded":
            assert len(rows) == 1 and rows[0][0] == 7, name
        elif name not in ("e_sunday", "t_rows"):
            assert len(rows) == 7, name
        table = pretty(columns, rows)
        print(f"    // {name}")
        print(cpp_string(sql, "    {", "     ") + ",")
        if len(table) > 1:
            print("\n".join(f'     "{line}\\n"' for line in table[:-1]))
        print(f'     "{table[-1]}\\n"}},')


if __name__ == "__main__":
    main()
