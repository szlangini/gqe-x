# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""F24: the DuckDB 1.5.6 results of the guard-batch cases in flight_sql_tpch_test.cpp.

Run: python -I f24_guard_batch_duckdb.py [FIXTURE_DIR] (default: this directory). Prints, for every
case of ExecutesRoundOfIntegerSumRatios and ExecutesDistinctNextToFloatAggregates, the
`exact_case` entry (gqe-cli's arrow pretty table), and for every refused case the SQL and the
number of rows that DuckDB returns; GQE refuses them instead. Every ORDER BY is total.
"""

import math
import os
import sys

import duckdb

# Prod-DS query_10's shape: round of a quotient of INTEGER sums (the analyzer widens each SUM
# argument to BIGINT), with LEFT JOIN NULLs (brands without a match on either side, Codex F24 r1
# #4), a zero denominator (inf, -inf, NaN as in DuckDB).
ROUND = [
    ("round_query10_shape",
     "WITH a AS (SELECT p_brand AS b, sum(p_size) AS q FROM part GROUP BY p_brand), w AS (SELECT "
     "p_brand AS b, sum(p_size) AS q FROM part WHERE p_size < 2 GROUP BY p_brand), c AS (SELECT "
     "p_brand AS b, sum(p_size) AS q FROM part WHERE p_size > 49 GROUP BY p_brand) SELECT a.b, "
     "a.q, coalesce(w.q, 0) + coalesce(c.q, 0) AS other, round(CAST(a.q AS DOUBLE) / "
     "CAST(coalesce(w.q, 0) + coalesce(c.q, 0) AS DOUBLE), 2) AS ratio FROM a LEFT JOIN w ON w.b "
     "= a.b LEFT JOIN c ON c.b = a.b ORDER BY a.b"),
    ("round_division_by_zero",
     "WITH a AS (SELECT o_custkey AS k, sum(o_shippriority) AS z, count(*) AS n FROM orders GROUP "
     "BY o_custkey) SELECT k, z, round(CAST(n AS DOUBLE) / CAST(z AS DOUBLE), 2) AS r_inf, "
     "round(CAST(z - n AS DOUBLE) / CAST(z AS DOUBLE), 2) AS r_minf, round(CAST(z AS DOUBLE) / "
     "CAST(z AS DOUBLE), 2) AS r_nan FROM a WHERE k < 8 ORDER BY k"),
    ("round_empty_input",
     "SELECT round(CAST(sum(p_size) AS DOUBLE) / CAST(count(*) AS DOUBLE), 2) AS r FROM part "
     "WHERE p_size < 0"),
]

# Casts that stay outside the Round policy (Round's reason).
ROUND_REFUSED = [
    ("round_written_bigint_cast",
     "SELECT round(CAST(sum(CAST(p_size AS BIGINT)) AS DOUBLE) / CAST(count(*) AS DOUBLE), 2) AS r "
     "FROM part"),
    ("round_sum_of_computed_integer",
     "SELECT round(CAST(sum(p_size + p_size) AS DOUBLE) / CAST(count(*) AS DOUBLE), 2) AS r FROM "
     "part"),
    ("round_sum_of_decimal_cast",
     "SELECT round(CAST(sum(CAST(p_size AS DECIMAL(10, 0))) AS DOUBLE) / CAST(count(*) AS "
     "DOUBLE), 2) AS r FROM part"),
    ("round_widening_outside_sum",
     "SELECT round(CAST(coalesce(p_size, p_partkey) AS DOUBLE), 1) AS r FROM part WHERE "
     "p_partkey < 3"),
    ("round_avg_of_integer",
     "SELECT round(avg(p_size), 2) AS r FROM part"),
    # Codex F24 r1 #2: the engine's INT64 sum of a subquery in a column that DataFusion types
    # INTEGER.
    ("round_sum_of_projected_integer",
     "SELECT round(CAST(sum(q) AS DOUBLE) / CAST(count(*) AS DOUBLE), 2) AS r FROM (SELECT p_size "
     "+ p_size AS q FROM part) s"),
]

# Prod-DS query_92 / query_69 shapes: DISTINCT aggregates over an input with a DOUBLE sum that
# only a plain aggregate reads. The DOUBLE sums add integers, so every order gives one value.
DISTINCT = [
    ("distinct_query92_shape",
     "WITH s AS (SELECT c_mktsegment AS seg, c_nationkey AS nk, c_name AS nm, "
     "sum(CAST(c_custkey AS DOUBLE)) AS paid FROM customer GROUP BY c_mktsegment, c_nationkey, "
     "c_name) SELECT seg, sum(paid) AS p, count(DISTINCT nk) AS dn, count(DISTINCT nm) AS dm "
     "FROM s GROUP BY seg HAVING sum(paid) > 0 ORDER BY seg"),
    ("distinct_query69_shape",
     "SELECT ch, nk, sum(sales) AS s, sum(cnt) AS n, any_value(nn) AS name, count(DISTINCT seg) "
     "AS ds FROM (SELECT 'c' AS ch, c_nationkey AS nk, n_name AS nn, c_mktsegment AS seg, "
     "sum(CAST(c_custkey AS DOUBLE)) AS sales, count(*) AS cnt FROM customer, nation WHERE "
     "c_nationkey = n_nationkey GROUP BY c_nationkey, n_name, c_mktsegment UNION ALL SELECT 's' "
     "AS ch, s_nationkey AS nk, n_name AS nn, substr(s_phone, 1, 2) AS seg, "
     "sum(CAST(s_suppkey AS DOUBLE)) AS sales, count(*) AS cnt FROM supplier, nation WHERE "
     "s_nationkey = n_nationkey GROUP BY s_nationkey, n_name, substr(s_phone, 1, 2)) y WHERE nk "
     "< 4 GROUP BY ch, nk ORDER BY ch, nk"),
    ("distinct_null_keys",
     "WITH s AS (SELECT CASE WHEN c_nationkey < 3 THEN NULL ELSE c_mktsegment END AS seg, "
     "c_nationkey AS nk, c_name AS nm, sum(CAST(c_custkey AS DOUBLE)) AS paid FROM customer "
     "GROUP BY 1, c_nationkey, c_name) SELECT seg, sum(paid) AS p, count(DISTINCT nk) AS dn, "
     "count(DISTINCT nm) AS dm FROM s GROUP BY seg ORDER BY seg NULLS LAST"),
    ("distinct_empty_input",
     "WITH s AS (SELECT c_mktsegment AS seg, c_nationkey AS nk, c_name AS nm, "
     "sum(CAST(c_custkey AS DOUBLE)) AS paid FROM customer WHERE c_custkey < 0 GROUP BY "
     "c_mktsegment, c_nationkey, c_name) SELECT sum(paid) AS p, count(DISTINCT nk) AS dn, "
     "count(DISTINCT nm) AS dm FROM s"),
]

# A DOUBLE aggregate that selects rows or forms keys below the rewrite stays refused.
DISTINCT_REFUSED = [
    ("distinct_float_in_where",
     "SELECT count(DISTINCT nk) AS dn, count(DISTINCT seg) AS ds FROM (SELECT c_mktsegment AS "
     "seg, c_nationkey AS nk, sum(CAST(c_acctbal AS DOUBLE)) AS s FROM customer GROUP BY "
     "c_mktsegment, c_nationkey) q WHERE s > 50000"),
    ("distinct_float_in_having_below",
     "SELECT count(DISTINCT nk) AS dn, count(DISTINCT seg) AS ds FROM (SELECT c_mktsegment AS "
     "seg, c_nationkey AS nk FROM customer GROUP BY c_mktsegment, c_nationkey HAVING "
     "sum(CAST(c_acctbal AS DOUBLE)) > 50000) q"),
    ("distinct_float_join_key",
     "SELECT count(DISTINCT q.nk) AS dn, count(DISTINCT c.c_name) AS dc FROM (SELECT c_nationkey "
     "AS nk, max(c_custkey) AS m, sum(CAST(c_custkey AS DOUBLE)) AS s FROM customer GROUP BY "
     "c_nationkey) q JOIN customer c ON CAST(c.c_custkey AS DOUBLE) = q.s"),
    ("distinct_float_grouping_key",
     "SELECT s, count(DISTINCT nk) AS dn, count(DISTINCT seg) AS ds FROM (SELECT c_mktsegment AS "
     "seg, c_nationkey AS nk, sum(CAST(c_acctbal AS DOUBLE)) AS s FROM customer GROUP BY "
     "c_mktsegment, c_nationkey) q GROUP BY s"),
    ("distinct_float_window_order",
     "SELECT count(DISTINCT nk) AS dn, count(DISTINCT seg) AS ds FROM (SELECT seg, nk, rank() "
     "OVER (ORDER BY s) AS r FROM (SELECT c_mktsegment AS seg, c_nationkey AS nk, "
     "sum(CAST(c_acctbal AS DOUBLE)) AS s FROM customer GROUP BY c_mktsegment, c_nationkey) q) w "
     "WHERE r < 20"),
    # Codex F24 r1 #1: a COUNT whose argument's NULLs depend on the DOUBLE sum, as a grouping key
    # (grouped and windowed).
    ("distinct_float_count_key",
     "SELECT n, count(DISTINCT nk) AS dn, count(DISTINCT seg) AS ds FROM (SELECT seg, nk, "
     "count(CASE WHEN s > 50000 THEN 1 END) AS n FROM (SELECT c_mktsegment AS seg, c_nationkey AS "
     "nk, sum(CAST(c_acctbal AS DOUBLE)) AS s FROM customer GROUP BY c_mktsegment, c_nationkey) q "
     "GROUP BY seg, nk) w GROUP BY n"),
    ("distinct_float_window_count_key",
     "SELECT n, count(DISTINCT nk) AS dn, count(DISTINCT seg) AS ds FROM (SELECT seg, nk, "
     "count(CASE WHEN s > 50000 THEN 1 END) OVER (PARTITION BY nk) AS n FROM (SELECT c_mktsegment "
     "AS seg, c_nationkey AS nk, sum(CAST(c_acctbal AS DOUBLE)) AS s FROM customer GROUP BY "
     "c_mktsegment, c_nationkey) q) w GROUP BY n"),
    # Codex F24 r1 #3: a subquery in a plain aggregate's argument.
    ("distinct_float_subquery_in_plain_aggregate",
     "SELECT sum(CASE WHEN EXISTS (SELECT 1 FROM customer u WHERE CAST(u.c_acctbal AS DOUBLE) = "
     "q.s) THEN 1 ELSE 0 END) AS e, count(DISTINCT nk) AS dn, count(DISTINCT seg) AS ds FROM "
     "(SELECT c_mktsegment AS seg, c_nationkey AS nk, sum(CAST(c_acctbal AS DOUBLE)) AS s FROM "
     "customer GROUP BY c_mktsegment, c_nationkey) q"),
]


def text(v):
    """arrow-rs's display of a value; NULL prints as an empty cell."""
    if v is None:
        return ""
    if isinstance(v, float):
        if math.isnan(v):
            return "NaN"
        if math.isinf(v):
            return "inf" if v > 0 else "-inf"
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


def main():
    fixture = sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(os.path.abspath(__file__))
    con = duckdb.connect()
    for table in ["nation", "region", "customer", "orders", "part", "supplier"]:
        con.execute(f"CREATE VIEW {table} AS SELECT * FROM read_parquet('{fixture}/{table}/*.parquet')")
    for title, cases in [("ExecutesRoundOfIntegerSumRatios", ROUND),
                         ("ExecutesDistinctNextToFloatAggregates", DISTINCT)]:
        print(f"// {title}")
        for name, sql in cases:
            result = con.execute(sql)
            columns = [d[0] for d in result.description]
            rows = result.fetchall()
            print(f"    // {name}")
            print(cpp_string(sql, "    {", "     ") + ",")
            print("\n".join('     "' + l + '\\n"' for l in pretty(columns, rows)) + "},")
    for title, cases in [("RejectsRoundOfOtherIntegerCasts", ROUND_REFUSED),
                         ("RejectsDistinctOverFloatSelections", DISTINCT_REFUSED)]:
        print(f"// {title} (DuckDB rows)")
        for name, sql in cases:
            print(f"    // {name} (DuckDB 1.5.6: {len(con.execute(sql).fetchall())} rows)")
            print(cpp_string(sql, "    {", "     ") + ",")


if __name__ == "__main__":
    main()
