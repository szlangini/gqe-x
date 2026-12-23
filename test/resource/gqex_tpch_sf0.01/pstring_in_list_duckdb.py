# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""P-STRING (perf phase H4 #8): the DuckDB 1.5.6 results of ExecutesLongInLists in
flight_sql_tpch_test.cpp.

Run: python -I pstring_in_list_duckdb.py [FIXTURE_DIR] (default: this directory). Prints the
`exact_case` entry (gqe-cli's arrow pretty table) of every case, as f43a_anchored_regexp_duckdb.py
does.

Long IN lists (17 to 20 options; DataFusion sends them as a Substrait SingularOrList): a substring
of a column as the value in a filter (Prod-DS query_63's shape) and under COUNT(*), a VARCHAR column
in a projection, and SQL's three-valued result: a NULL value gives NULL, no match against a list
with a NULL option gives NULL (FALSE without it), a match gives TRUE, and NOT IN negates it; two
CASE values that differ only in a NULL against a '' branch stay two values. The script asserts these
properties on DuckDB's rows before printing them.
"""

import os
import sys

import duckdb

PREFIXES = ", ".join(f"'{p}'" for p in ("ALG", "ARG", "BRA", "CAN", "EGY", "ETH", "FRA", "GER",
                                       "IND", "IDN", "IRA", "IRQ", "JAP", "JOR", "KEN", "MOR",
                                       "XYZ", "ABC", "PER", "ROM"))
NAMES = ", ".join(f"'{n}'" for n in ("ALGERIA", "BRAZIL", "EGYPT", "FRANCE", "INDIA", "IRAN",
                                    "JAPAN", "KENYA", "PERU", "CHINA", "ROMANIA", "RUSSIA",
                                    "VIETNAM", "algeria", "BRAZI", "BRAZIL ", "UNITED STATES",
                                    "GERMANY", "ATLANTIS", "MOZAMBIQUE"))
WITH_NULL = "1, 2, 3, 5, 7, 9, 10, 13, 14, 15, 17, 18, 19, NULL, 21, 22, 23"
NO_NULL = "1, 2, 3, 5, 7, 9, 10, 13, 14, 15, 17, 18, 19, 20, 21, 22, 23"
LETTERS = ", ".join(f"'{c}'" for c in "ABCDEFGHIJKLMNO")
PHONES = ", ".join(f"'{v}'" for v in range(10, 30))

# (name, SQL)
CASES = [
    ("in_substr_filter", f"SELECT n_nationkey AS k, n_name AS n FROM nation WHERE substr(n_name, 1, "
     f"3) IN ({PREFIXES}) ORDER BY k"),
    ("in_substr_count", f"SELECT count(*) AS c, count(DISTINCT c_nationkey) AS d FROM customer "
     f"WHERE substr(c_phone, 1, 2) IN ({PHONES})"),
    ("in_column_projection", f"SELECT n_nationkey AS k, n_name IN ({NAMES}) AS m FROM nation "
     "ORDER BY k"),
    ("in_three_valued", "SELECT n_nationkey AS k, CASE WHEN n_nationkey % 4 = 0 THEN NULL ELSE "
     f"n_nationkey END IN ({WITH_NULL}) AS m, CASE WHEN n_nationkey % 4 = 0 THEN NULL ELSE "
     f"n_nationkey END NOT IN ({WITH_NULL}) AS o, CASE WHEN n_nationkey % 4 = 0 THEN NULL ELSE "
     f"n_nationkey END IN ({NO_NULL}) AS p FROM nation WHERE n_nationkey < 12 ORDER BY k"),
    # Codex CP1 r1: values that differ only in a NULL against a '' CASE branch are not one IN
    # list (16 equalities; collapsed, region 1 would give NULL instead of TRUE)
    ("in_null_vs_empty_case", "SELECT n_nationkey AS k, CASE WHEN n_regionkey = 1 THEN NULL ELSE "
     f"substr(n_name, 1, 1) END IN ({LETTERS}) OR CASE WHEN n_regionkey = 1 THEN '' ELSE "
     "substr(n_name, 1, 1) END = '' AS m FROM nation ORDER BY k"),
]


def text(v):
    """arrow-rs's display of a value; NULL prints as an empty cell."""
    if v is None:
        return ""
    if isinstance(v, bool):
        return "true" if v else "false"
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


def main():
    fixture = sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(os.path.abspath(__file__))
    con = duckdb.connect()
    for table in ("nation", "customer"):
        con.execute(f"CREATE VIEW {table} AS SELECT * FROM read_parquet('{fixture}/{table}/*.parquet')")
    results = {}
    for name, sql in CASES:
        result = con.execute(sql)
        results[name] = ([d[0] for d in result.description], result.fetchall())
    names = [n for _, n in results["in_substr_filter"][1]]
    assert "MOROCCO" in names and "MOZAMBIQUE" not in names and "CHINA" not in names, names
    c, d = results["in_substr_count"][1][0]
    assert 0 < c < 1500 and d == 20, (c, d)
    m = dict(results["in_column_projection"][1])
    assert m[0] and m[2] and m[24] and not m[1] and not m[23], m  # ALGERIA, BRAZIL, UNITED STATES; ARGENTINA, UNITED KINGDOM
    for k, m, o, q in results["in_three_valued"][1]:
        matched = k in (1, 2, 3, 5, 7, 9, 10)
        assert m == (None if k % 4 == 0 else (True if matched else None)), (k, m)
        assert o == (None if m is None else not m), (k, o)
        assert q == (None if k % 4 == 0 else matched), (k, q)
    assert {k for k, m, _, q in results["in_three_valued"][1] if m is None and q is False} == {6, 11}
    m = dict(results["in_null_vs_empty_case"][1])
    assert all(m[k] is True for k in (1, 2, 3, 17, 24)) and m[19] is False, m
    for name, sql in CASES:
        print(f"    // {name}")
        print("    {\"" + sql.replace('"', '\\"') + "\",")
        for line in pretty(*results[name]):
            print(f'     "{line}\\n"')
        print("    },")


if __name__ == "__main__":
    main()
