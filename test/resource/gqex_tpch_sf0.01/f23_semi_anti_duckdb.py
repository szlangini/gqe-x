# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""F23a: the DuckDB 1.5.6 results of the semi/anti-join cases in flight_sql_tpch_test.cpp.

Run: python -I f23_semi_anti_duckdb.py [FIXTURE_DIR] (default: this directory). Prints, for every
case of ExecutesSemiAntiJoinsOnStringKeys, the `exact_case` entry (gqe-cli's arrow pretty
table), and for every case of RefusesUnsoundSubqueriesOnStringKeys and
RejectsStringSemiAntiResidualsWithCasts the DuckDB rows that GQE would have to return; GQE
refuses them instead. Every ORDER BY is total.
"""

import os
import sys

import duckdb

EXECUTES = [
    # semi_string_key_small_left: customer (1500 rows) < orders (15000 rows), VARCHAR key
    ("semi_string_key_small_left",
     "SELECT c_mktsegment AS seg, count(*) AS c FROM customer WHERE c_mktsegment IN (SELECT "
     "CASE WHEN o_orderstatus = 'F' THEN 'BUILDING' ELSE 'MACHINERY' END FROM orders) GROUP BY "
     "c_mktsegment ORDER BY seg"),
    ("anti_string_key_small_left",
     "SELECT c_mktsegment AS seg, count(*) AS c FROM customer WHERE NOT EXISTS (SELECT 1 FROM "
     "(SELECT CASE WHEN o_orderstatus = 'F' THEN 'BUILDING' ELSE 'MACHINERY' END AS seg FROM "
     "orders) o WHERE o.seg = c_mktsegment) GROUP BY c_mktsegment ORDER BY seg"),
    # BIGINT and VARCHAR keys
    ("semi_mixed_keys_small_left",
     "SELECT count(*) AS c, sum(c_custkey) AS s FROM customer WHERE EXISTS (SELECT 1 FROM "
     "(SELECT o_custkey, CASE WHEN o_orderstatus = 'F' THEN 'BUILDING' ELSE 'MACHINERY' END AS "
     "seg FROM orders) o WHERE o.o_custkey = c_custkey AND o.seg = c_mktsegment)"),
    ("anti_mixed_keys_small_left",
     "SELECT count(*) AS c, sum(c_custkey) AS s FROM customer WHERE NOT EXISTS (SELECT 1 FROM "
     "(SELECT o_custkey, CASE WHEN o_orderstatus = 'F' THEN 'BUILDING' ELSE 'MACHINERY' END AS "
     "seg FROM orders) o WHERE o.o_custkey = c_custkey AND o.seg = c_mktsegment)"),
    ("semi_string_key_empty_right",
     "SELECT count(*) AS c FROM customer WHERE c_mktsegment IN (SELECT o_orderstatus FROM "
     "orders WHERE o_orderkey < 0)"),
    ("anti_string_key_empty_right",
     "SELECT count(*) AS c FROM customer WHERE NOT EXISTS (SELECT 1 FROM orders WHERE "
     "o_orderkey < 0 AND o_orderstatus = c_mktsegment)"),
    # region (5 rows) < nation (25 rows), computed VARCHAR key
    ("semi_string_key_region_nation",
     "SELECT r_name FROM (SELECT r_name, substr(r_name, 1, 1) AS f FROM region) r WHERE f IN "
     "(SELECT substr(n_name, 1, 1) FROM nation WHERE n_nationkey < 10) ORDER BY r_name"),
    ("anti_string_key_region_nation",
     "SELECT r_name FROM (SELECT r_name, substr(r_name, 1, 1) AS f FROM region) r WHERE NOT "
     "EXISTS (SELECT 1 FROM (SELECT substr(n_name, 1, 1) AS f FROM nation WHERE n_nationkey < "
     "10) n WHERE n.f = r.f) ORDER BY r_name"),
    # Codex F8 r6: NOT EXISTS with a NULL on the right returns every row
    ("anti_string_not_exists_null",
     "SELECT r_regionkey AS k FROM region WHERE NOT EXISTS (SELECT 1 FROM (SELECT CASE WHEN "
     "n_nationkey = 0 THEN NULL ELSE n_name END AS m FROM nation WHERE n_nationkey < 1) n WHERE "
     "n.m = r_name) ORDER BY k"),
    # Codex F8 r7: the NOT EXISTS control of the composite numeric and VARCHAR key
    ("anti_not_exists_correlated_varchar",
     "SELECT r.k FROM (SELECT r_regionkey AS k, substr(r_name, 1, 1) AS f FROM region) r WHERE "
     "NOT EXISTS (SELECT 1 FROM (SELECT CASE WHEN n_nationkey = 0 THEN NULL ELSE n_nationkey END "
     "AS m, substr(n_name, 1, 1) AS f FROM nation) n WHERE n.m = r.k AND n.f = r.f) ORDER BY k"),
    # INTERSECT and EXCEPT: semi and anti joins with NULL = NULL keys over a DISTINCT left input
    ("intersect_string_nulls",
     "SELECT CASE WHEN r_regionkey = 0 THEN NULL ELSE substr(r_name, 1, 1) END AS f FROM region "
     "INTERSECT SELECT CASE WHEN n_nationkey < 3 THEN NULL ELSE substr(n_name, 1, 1) END FROM "
     "nation ORDER BY f"),
    ("except_string_nulls",
     "SELECT CASE WHEN r_regionkey = 0 THEN NULL ELSE substr(r_name, 1, 1) END AS f FROM region "
     "EXCEPT SELECT CASE WHEN n_nationkey < 3 THEN NULL ELSE substr(n_name, 1, 1) END FROM "
     "nation WHERE n_nationkey < 20 ORDER BY f"),
    # Prod-DS query_68 shape: positive top-level IN subqueries on VARCHAR keys under UNION ALL
    ("semi_string_in_union_all",
     "SELECT count(*) AS c, sum(k) AS s FROM (SELECT c_custkey AS k FROM customer WHERE "
     "c_mktsegment IN (SELECT CASE WHEN o_orderstatus = 'F' THEN 'BUILDING' ELSE 'HOUSEHOLD' END "
     "FROM orders) AND c_name IN (SELECT c_name FROM customer WHERE c_nationkey < 5) UNION ALL "
     "SELECT c_custkey AS k FROM customer WHERE c_mktsegment IN (SELECT CASE WHEN o_orderstatus "
     "= 'P' THEN 'AUTOMOBILE' ELSE 'MACHINERY' END FROM orders))"),
]

REFUSED = [
    # Codex F8 r6/r7: NOT IN, `= FALSE` and `<> TRUE` reach GQE as the anti join of NOT EXISTS
    ("anti_not_in_null",
     "SELECT r_regionkey AS k FROM region WHERE r_name NOT IN (SELECT CASE WHEN n_nationkey = 0 "
     "THEN NULL ELSE n_name END FROM nation) ORDER BY k"),
    ("anti_in_eq_false",
     "SELECT r_regionkey AS k FROM region WHERE (r_name IN (SELECT CASE WHEN n_nationkey = 0 "
     "THEN NULL ELSE n_name END FROM nation)) = FALSE ORDER BY k"),
    ("anti_in_ne_true",
     "SELECT r_regionkey AS k FROM region WHERE (r_name IN (SELECT CASE WHEN n_nationkey = 0 "
     "THEN NULL ELSE n_name END FROM nation)) <> TRUE ORDER BY k"),
    # Codex F8 r7: a numeric NOT IN operand with a correlated VARCHAR equality
    ("anti_not_in_correlated_varchar",
     "SELECT r.k FROM (SELECT r_regionkey AS k, substr(r_name, 1, 1) AS f FROM region) r WHERE "
     "r.k NOT IN (SELECT n.m FROM (SELECT CASE WHEN n_nationkey = 0 THEN NULL ELSE n_nationkey "
     "END AS m, substr(n_name, 1, 1) AS f FROM nation) n WHERE n.f = r.f) ORDER BY k"),
    # Codex F8 r7 #3: NOT IN over non-NULL strings; refused since F23a (fail closed)
    ("anti_not_in_is_not_null",
     "SELECT n_nationkey AS k FROM nation WHERE n_name IS NOT NULL AND n_name NOT IN (SELECT "
     "r_name FROM region WHERE r_name IS NOT NULL) ORDER BY k"),
    # Codex F8 r8 #2: an IN list whose CASE becomes a scalar subquery, then an IN subquery
    ("anti_not_in_list_case_subquery",
     "SELECT r_regionkey AS k FROM region WHERE r_name NOT IN (CASE WHEN true THEN (SELECT CASE "
     "WHEN n_nationkey = 0 THEN NULL ELSE n_name END AS m FROM nation WHERE n_nationkey = 0) "
     "ELSE r_name END) ORDER BY k"),
    # Codex F8 r8 #3: a correlated ungrouped COUNT(*) has one row (0) over an empty input
    ("semi_in_ungrouped_count",
     "SELECT r_regionkey AS k FROM region WHERE r_regionkey IN (SELECT count(*) FROM nation "
     "WHERE n_name = r_name) ORDER BY k"),
    ("semi_zero_in_ungrouped_count",
     "SELECT r_regionkey AS k FROM region WHERE 0 IN (SELECT count(*) FROM nation WHERE n_name "
     "= r_name) ORDER BY k"),
    ("semi_exists_ungrouped_count",
     "SELECT r_regionkey AS k FROM region WHERE EXISTS (SELECT count(*) FROM nation WHERE n_name "
     "= r_name) ORDER BY k"),
    ("anti_not_exists_ungrouped_count",
     "SELECT r_regionkey AS k FROM region WHERE NOT EXISTS (SELECT count(*) FROM nation WHERE "
     "n_name = r_name) ORDER BY k"),
    # Codex F23a r1 A1: GROUPING SETS with an empty set, ROLLUP and CUBE (one row over an empty
    # input)
    ("exists_grouping_sets_empty",
     "SELECT count(*) AS c FROM customer WHERE EXISTS (SELECT count(*) FROM orders WHERE "
     "o_orderstatus = c_mktsegment GROUP BY GROUPING SETS (()))"),
    ("not_exists_grouping_sets_with_empty",
     "SELECT count(*) AS c FROM customer WHERE NOT EXISTS (SELECT count(*) FROM orders WHERE "
     "o_orderstatus = c_mktsegment GROUP BY GROUPING SETS ((o_custkey), ()))"),
    ("exists_rollup",
     "SELECT count(*) AS c FROM customer WHERE EXISTS (SELECT count(*) FROM orders WHERE "
     "o_orderstatus = c_mktsegment GROUP BY ROLLUP (o_custkey))"),
    ("exists_cube",
     "SELECT count(*) AS c FROM customer WHERE EXISTS (SELECT count(*) FROM orders WHERE "
     "o_orderstatus = c_mktsegment GROUP BY CUBE (o_custkey))"),
    # Codex F23a r1 B: INTERSECT ALL and EXCEPT ALL ignore the right multiplicity as semi/anti
    # joins
    ("intersect_all_string",
     "SELECT substr(r_name, 1, 1) AS f FROM region INTERSECT ALL SELECT substr(n_name, 1, 1) "
     "FROM nation WHERE n_nationkey < 1 ORDER BY f"),
    ("except_all_string",
     "SELECT substr(n_name, 1, 1) AS f FROM nation EXCEPT ALL SELECT substr(r_name, 1, 1) FROM "
     "region ORDER BY f"),
    # IN subqueries inside an expression of a WHERE or HAVING clause
    ("in_subquery_in_case",
     "SELECT r_regionkey AS k FROM region WHERE CASE WHEN r_name IN (SELECT n_name FROM nation) "
     "THEN false ELSE true END ORDER BY k"),
    ("having_not_in_subquery",
     "SELECT n_name AS k, count(*) AS c FROM nation GROUP BY n_name HAVING NOT (n_name IN "
     "(SELECT r_name FROM region)) ORDER BY k"),
    ("in_subquery_in_or",
     "SELECT r_regionkey AS k FROM region WHERE r_regionkey > 0 OR r_name IN (SELECT n_name FROM "
     "nation) ORDER BY k"),
]

RESIDUAL_CASTS = [
    # Codex F8 r5: a VARCHAR semi/anti key with a cast residual; the base mark join fails loudly
    ("semi_string_key_boolean_cast",
     "SELECT r.r_regionkey AS k FROM (SELECT r_regionkey, substr(r_name, 1, 1) AS f FROM region) "
     "r WHERE EXISTS (SELECT 1 FROM (SELECT n_nationkey, substr(n_name, 1, 1) AS f FROM nation) n "
     "WHERE n.f = r.f AND CAST(n.n_nationkey - 8 AS BOOLEAN) <> CAST(r.r_regionkey - 2 AS "
     "BOOLEAN)) ORDER BY k"),
    ("anti_string_key_real_cast",
     "SELECT r.r_regionkey AS k FROM (SELECT r_regionkey, substr(r_name, 1, 1) AS f FROM region) "
     "r WHERE NOT EXISTS (SELECT 1 FROM (SELECT n_nationkey, substr(n_name, 1, 1) AS f FROM "
     "nation) n WHERE n.f = r.f AND CAST(n.n_nationkey AS REAL) / 3 > CAST(r.r_regionkey AS "
     "REAL)) ORDER BY k"),
]


def pretty(columns, rows):
    """gqe-cli's result banner and arrow pretty table; NULL prints as an empty cell."""
    cells = [["" if v is None else str(v) for v in row] for row in rows]
    widths = [max([len(c)] + [len(r[i]) for r in cells]) for i, c in enumerate(columns)]
    line = "+" + "+".join("-" * (w + 2) for w in widths) + "+"
    out = [f"Results ({len(rows)} rows):", line,
           "|" + "|".join(f" {c.ljust(w)} " for c, w in zip(columns, widths)) + "|", line]
    out += ["|" + "|".join(f" {v.ljust(w)} " for v, w in zip(r, widths)) + "|" for r in cells]
    out.append(line)
    return out


def cpp_string(text, first, rest):
    """`text` as adjacent C++ string literals of at most 100 columns, split after spaces."""
    lines, current, indent = [], "", first
    for word in text.split(" "):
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
    for table in ["nation", "region", "customer", "orders"]:
        con.execute(f"CREATE VIEW {table} AS SELECT * FROM read_parquet('{fixture}/{table}/*.parquet')")
    print("// ExecutesSemiAntiJoinsOnStringKeys")
    for name, sql in EXECUTES:
        result = con.execute(sql)
        columns = [d[0] for d in result.description]
        rows = result.fetchall()
        print(f"    // {name}")
        print(cpp_string(sql, "    {", "     ") + ",")
        print("\n".join('     "' + l + '\\n"' for l in pretty(columns, rows)) + "},")
    for title, cases in [("RefusesUnsoundSubqueriesOnStringKeys", REFUSED),
                         ("RejectsStringSemiAntiResidualsWithCasts", RESIDUAL_CASTS)]:
        print(f"// {title} (DuckDB rows)")
        for name, sql in cases:
            print(f"    // {name} (DuckDB 1.5.6: {con.execute(sql).fetchall()})")


if __name__ == "__main__":
    main()
