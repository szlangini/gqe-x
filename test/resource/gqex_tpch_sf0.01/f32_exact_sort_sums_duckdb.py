# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""F32: the DuckDB 1.5.6 results of ExecutesExactSortSums in flight_sql_tpch_test.cpp.

Run: python -I f32_exact_sort_sums_duckdb.py [FIXTURE_DIR] (default: this directory). Prints the
`exact_case` entry (gqe-cli's arrow pretty table) of every case over the fixture's DECIMAL(15,2)
columns (GQE stores them as DOUBLE; the F22 manifest declares them rule-L1 DECIMAL sources), as
f31_sum_minus_window_avg_duckdb.py does.

Prod-DS query_10's plan shape on TPC-H tables: the final sort orders by COALESCE(S1, 0) +/-
COALESCE(S2, 0) of two DECIMAL SUMs reached through LEFT joins, and by bare DECIMAL SUMs. DuckDB
sums and compares them exactly (DECIMAL(38,2)); gqe-cli lowers them to the checked exact sums K of
the cents, sorts by K and outputs RN(K / 100). The script checks that every printed DECIMAL value is
RN(K / 100) and counts the printed values that a FLOAT64 sum of the stored DOUBLEs (correctly
rounded, `math.fsum`) would change: each case must contain such a value, so the GPU result checks
the exact sums bit for bit.
"""

import decimal
import math
import os
import sys

import duckdb

# (name, SQL, per DECIMAL SUM output column the SQL of its stored DOUBLEs and exact cents for one
# output row, the row's key column, the last column as (S1, +1 or -1, S2)).
CASES = [
    # Two channels per nation (customers of one segment, two nations without any: NULL-extended
    # sums), their total as the first key and a bare SUM as the second.
    ("f32_nation_channels",
     "WITH cb AS (SELECT c_nationkey AS cn, SUM(c_acctbal) AS c_bal FROM customer WHERE "
     "c_mktsegment = 'BUILDING' AND c_nationkey NOT IN (4, 10) GROUP BY c_nationkey), sb AS "
     "(SELECT s_nationkey AS sn, SUM(s_acctbal) AS s_bal FROM supplier GROUP BY s_nationkey) "
     "SELECT n_nationkey, n_name, c_bal, s_bal, COALESCE(c_bal, 0) + COALESCE(s_bal, 0) AS total "
     "FROM nation LEFT JOIN cb ON cn = n_nationkey LEFT JOIN sb ON sn = n_nationkey ORDER BY "
     "total DESC, c_bal DESC NULLS LAST, n_nationkey",
     {"c_bal": "SELECT list(c_acctbal::DOUBLE), CAST(SUM(c_acctbal) * 100 AS HUGEINT) FROM "
               "customer WHERE c_mktsegment = 'BUILDING' AND c_nationkey NOT IN (4, 10) AND "
               "c_nationkey = ?",
      "s_bal": "SELECT list(s_acctbal::DOUBLE), CAST(SUM(s_acctbal) * 100 AS HUGEINT) FROM "
               "supplier WHERE s_nationkey = ?"},
     "n_nationkey", ("c_bal", 1, "s_bal")),
    # Orders minus balance per customer of one nation (customers without orders: a NULL SUM and
    # the key minus their balance).
    ("f32_customer_orders",
     "WITH o AS (SELECT o_custkey AS ok, SUM(o_totalprice) AS spent FROM orders GROUP BY "
     "o_custkey), c AS (SELECT c_custkey AS ck, SUM(c_acctbal) AS bal FROM customer WHERE "
     "c_nationkey = 1 AND c_custkey < 400 GROUP BY c_custkey) SELECT ck, bal, spent, "
     "COALESCE(spent, 0) - COALESCE(bal, 0) AS net FROM c LEFT JOIN o ON ok = ck ORDER BY net "
     "DESC, spent DESC NULLS LAST, ck",
     {"bal": "SELECT list(c_acctbal::DOUBLE), CAST(SUM(c_acctbal) * 100 AS HUGEINT) FROM customer "
             "WHERE c_nationkey = 1 AND c_custkey = ?",
      "spent": "SELECT list(o_totalprice::DOUBLE), CAST(SUM(o_totalprice) * 100 AS HUGEINT) FROM "
               "orders WHERE o_custkey = ?"},
     "ck", ("spent", -1, "bal")),
]


def text(v):
    """arrow-rs's display of a value; NULL prints as an empty cell. A DECIMAL prints as the DOUBLE
    that gqe-cli outputs, RN(K / 100) (Python's float() of the Decimal is correctly rounded)."""
    if v is None:
        return ""
    if isinstance(v, decimal.Decimal):
        v = float(v)
    if isinstance(v, float):
        return repr(v)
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


def check(con, columns, rows, sums, key, total):
    """Every DECIMAL output is RN(K / 100) of its exact cents; the outputs (sums and the sum of two)
    that a FLOAT64 sum of the stored DOUBLEs would change."""
    differs = 0
    at = {c: i for i, c in enumerate(columns)}
    for row in rows:
        exact, naive = {}, {}
        for column, sql in sums.items():
            xs, k = con.execute(sql, [row[at[key]]]).fetchone()
            xs = [x for x in (xs or []) if x is not None]
            exact[column] = k
            naive[column] = math.fsum(xs) if xs else None
            value = row[at[column]]
            assert (value is None) == (k is None), (column, row)
            if k is None:
                continue
            assert decimal.Decimal(k) / 100 == value, (column, row, k)
            if naive[column] != float(value):
                differs += 1
        # The sum of two (the last column): COALESCE(S1, 0) +/- COALESCE(S2, 0).
        first, sign, second = total
        k = (exact[first] or 0) + sign * (exact[second] or 0)
        assert decimal.Decimal(k) / 100 == row[-1], ("total", row, k)
        if (naive[first] or 0.0) + sign * (naive[second] or 0.0) != float(row[-1]):
            differs += 1
    return differs


def main():
    fixture = sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(os.path.abspath(__file__))
    con = duckdb.connect()
    for table in ["nation", "region", "customer", "orders", "part", "supplier"]:
        con.execute(f"CREATE VIEW {table} AS SELECT * FROM read_parquet('{fixture}/{table}/*.parquet')")
    for name, sql, sums, key, total in CASES:
        result = con.execute(sql)
        columns = [d[0] for d in result.description]
        rows = result.fetchall()
        differs = check(con, columns, rows, sums, key, total)
        assert differs > 0, (name, differs)
        table = pretty(columns, rows)
        print(f"    // {name}: FLOAT64 sums change {differs} printed values")
        print(cpp_string(sql, "    {", "     ") + ",")
        print("\n".join(f'     "{line}\\n"' for line in table[:-1]))
        print(f'     "{table[-1]}\\n"}},')


if __name__ == "__main__":
    main()
