# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""F43b: the DuckDB 1.5.6 results of the product cases (Prod-DS query_35's
`sum(coalesce(ss_sales_price * ss_quantity, 0))`, a DECIMAL(7,2) times an INTEGER).

Run: python -I f43b_product_rank_duckdb.py [FIXTURE_DIR] (default: this directory).

First the rows of rust/gqe-cli/tests/grouping_rank.rs (the tables prod_sales, prod_big, prod_over,
prod_edge, prod_types and big, built here as that test builds them), then the `exact_case` entries
(gqe-cli's arrow pretty table) of ExecutesProductSumRanks (FLIGHT_CASES) and of
ExecutesComputedKeyLeftJoinsOnTheLegacyBackend (LEGACY_CASES) in flight_sql_tpch_test.cpp over the
fixture, whose p_retailprice the F43b manifest (load_manifest_f43b.json) declares DECIMAL(7,2): its
values fit (asserted), so DuckDB computes over exactly the declared type. Every ORDER BY is total.
"""

import decimal
import math
import os
import sys

import duckdb


def rust_rows():
    c = duckdb.connect()
    c.execute("CREATE TABLE prod_sales(ps_item_sk VARCHAR, ps_cat VARCHAR, ps_quantity INTEGER, ps_price DECIMAL(7,2))")
    c.execute("""INSERT INTO prod_sales VALUES
     ('p1','A',3,1.00),('p1','A',1,1.00),('p2','A',4,2.50),
     ('p3','B',2,2.50),('p3','B',NULL,5.00),('p4','B',7,NULL),('p4','B',5,1.00),
     ('p5',NULL,0,3.00),('p6',NULL,-5,3.00)""")
    c.execute("CREATE TABLE prod_big(ps_item_sk VARCHAR, ps_cat VARCHAR, ps_quantity INTEGER, ps_price DECIMAL(7,2))")
    c.execute("INSERT INTO prod_big VALUES ('p7','C',2147483647,99999.99),('p8','C',2147483647,99999.99),('p8','C',1,0.01),('p9','C',-2147483647,99999.99)")
    c.execute("CREATE TABLE prod_over AS SELECT 'p0' AS ps_item_sk, 'D' AS ps_cat, 2147483647 AS ps_quantity, 99999.99::DECIMAL(7,2) AS ps_price FROM range(215)")
    def show(sql):
        print(sql)
        for r in c.execute(sql).fetchall():
            print('   ', '|'.join('NULL' if v is None else (repr(float(v)) if not isinstance(v,(str,int)) else str(v)) for v in r))
    show("SELECT * FROM (SELECT ps_cat, ps_item_sk, sumsales, rank() OVER (PARTITION BY ps_cat ORDER BY sumsales DESC) AS rk FROM (SELECT ps_cat, ps_item_sk, sum(coalesce(ps_price * ps_quantity, 0)) AS sumsales FROM prod_sales GROUP BY ROLLUP (ps_cat, ps_item_sk)) AS dw1) AS dw2 WHERE rk <= 3 ORDER BY ps_cat, ps_item_sk, sumsales, rk")
    show("SELECT ps_item_sk, rank() OVER (ORDER BY sum(ps_quantity * ps_price) DESC) AS r FROM prod_big GROUP BY ps_item_sk ORDER BY r")
    show("SELECT ps_item_sk, sum(ps_quantity * ps_price) AS s, CAST(sum(ps_quantity * ps_price) AS DOUBLE) AS d FROM prod_big GROUP BY ps_item_sk ORDER BY 1")
    show("SELECT ps_item_sk, rank() OVER (ORDER BY sum(ps_price * ps_quantity)) AS r FROM prod_over GROUP BY ps_item_sk")
    show("SELECT typeof(any_value(ps_price * ps_quantity)), typeof(sum(coalesce(ps_price * ps_quantity, 0))) FROM prod_sales")
    # The `big` table of grouping_rank.rs: a sort key over a ranked SUM orders by the exact DECIMAL.
    c.execute("CREATE TABLE big(g VARCHAR, k INTEGER, v DECIMAL(15,2))")
    c.execute("INSERT INTO big SELECT 'a', 1, 9000000000000.00 FROM range(8)")
    c.execute("INSERT INTO big VALUES ('a', 1, 8000000000000.01)")
    c.execute("INSERT INTO big SELECT 'a', 2, 9000000000000.00 FROM range(8)")
    c.execute("INSERT INTO big VALUES ('a', 2, 8000000000000.02)")
    c.execute("INSERT INTO big SELECT 'a', 3, -9000000000000.00 FROM range(8)")
    c.execute("INSERT INTO big VALUES ('a', 3, -8000000000000.00)")
    show("SELECT k, rank() OVER (ORDER BY sum(v)) AS r FROM big GROUP BY k ORDER BY sum(v) DESC, k")
    # Codex F43b r1: the bound's edge (214 rows pass, 215 fail above), a COALESCE default of 5,
    # and DuckDB's product widths (prod_types).
    c.execute("CREATE TABLE prod_edge AS SELECT * FROM prod_over LIMIT 214")
    show("SELECT ps_item_sk, rank() OVER (ORDER BY sum(ps_price * ps_quantity)) AS r FROM prod_edge GROUP BY ps_item_sk")
    show("SELECT ps_item_sk, sum(coalesce(ps_price * ps_quantity, 5)) AS s, rank() OVER (ORDER BY sum(coalesce(ps_price * ps_quantity, 5)) DESC) AS r FROM prod_sales GROUP BY ps_item_sk ORDER BY r, ps_item_sk")
    c.execute("CREATE TABLE prod_types(pt_item VARCHAR, pt_small SMALLINT, pt_long BIGINT, pt_quantity INTEGER, pt_price8 DECIMAL(8,2), pt_price9 DECIMAL(9,2))")
    c.execute("""INSERT INTO prod_types VALUES
     ('t1', 32767, 5, 2147483647, 999999.99, 9999999.99), ('t1', -1, 1, -1, 0.01, 0.01),
     ('t2', 32767, 5, 2147483647, 999999.99, 9999999.99), ('t3', NULL, 7, 3, NULL, 1.00),
     ('t3', 2, NULL, NULL, 2.50, 2.50)""")
    show("SELECT typeof(any_value(pt_price9 * pt_small)), typeof(any_value(pt_quantity * pt_price8)), typeof(any_value(pt_price9 * pt_quantity)), typeof(any_value(pt_price8 * pt_long)) FROM prod_types")
    show("SELECT pt_item, rank() OVER (ORDER BY sum(pt_price9 * pt_small) DESC) AS r FROM prod_types GROUP BY pt_item ORDER BY r, pt_item")
    show("SELECT pt_item, rank() OVER (ORDER BY sum(pt_quantity * pt_price8)) AS r FROM prod_types GROUP BY pt_item ORDER BY r, pt_item")
    show("SELECT pt_item, sum(pt_quantity * pt_price8) AS s, CAST(sum(pt_quantity * pt_price8) AS DOUBLE) AS d FROM prod_types GROUP BY pt_item ORDER BY 1")
    try:
        c.execute("SELECT pt_item, rank() OVER (ORDER BY sum(pt_price9 * pt_quantity)) AS r FROM prod_types GROUP BY pt_item").fetchall()
        raise AssertionError("DECIMAL(9,2) * INTEGER did not overflow")
    except duckdb.OutOfRangeException as e:
        print("    DECIMAL(9,2) * INTEGER:", str(e).splitlines()[0])


FLIGHT_CASES = [
    # Prod-DS query_35's shape: RANK within the first ROLLUP key of the SUM of a DECIMAL(7,2) times
    # an INTEGER, filtered on the rank and ordered by the sum (the root's exact DECIMAL output).
    ("f43b_query35_shape",
     "SELECT * FROM (SELECT p_mfgr, p_brand, sumsales, rank() OVER (PARTITION BY p_mfgr ORDER BY "
     "sumsales DESC) AS rk FROM (SELECT p_mfgr, p_brand, sum(coalesce(p_retailprice * p_size, 0)) "
     "AS sumsales FROM part GROUP BY ROLLUP (p_mfgr, p_brand)) AS dw1) AS dw2 WHERE rk <= 3 ORDER "
     "BY p_mfgr, p_brand, sumsales, rk"),
    # NULL products (the LEFT JOIN on the keys matches the parts 1..24 smaller than 25 only):
    # COALESCE gives 0, the 13 nations without a part tie at 0; the integer factor first; the final
    # ORDER BY over the ranked sum. (r2, build-092: the former `ON p_partkey = n_nationkey + 1990`
    # is a LEFT join on a computed key, which GQE's keyless broadcast join refuses; Prod-DS
    # query_35 joins inner on columns.)
    ("f43b_null_products",
     "SELECT n_name, sum(coalesce(p_size * p_retailprice, 0)) AS s, rank() OVER (ORDER BY "
     "sum(coalesce(p_size * p_retailprice, 0)) DESC) AS r FROM nation LEFT JOIN (SELECT "
     "p_partkey, p_size, p_retailprice FROM part WHERE p_size < 25) AS p ON p_partkey = "
     "n_nationkey GROUP BY n_name ORDER BY s DESC, n_name"),
]


# b093: the computed-key LEFT join of RejectsComputedKeyLeftJoins, whose plain form
# legacy_task_graph runs (build-093 observed these rows on legacy_task_graph: that test did not
# select its backend). The `exact_case` of ExecutesComputedKeyLeftJoinsOnTheLegacyBackend; n_name
# is unique, so the ORDER BY is total. On qep_task_graph the join is refused (a LEFT join with a
# computed key has no join key, and the keyless broadcast join takes inner predicates only).
LEGACY_CASES = [
    ("b093_computed_key_left_join",
     "SELECT n_name, p_size FROM nation LEFT JOIN part ON p_partkey = n_nationkey + 1990 ORDER BY "
     "n_name"),
]


def text(v):
    """arrow-rs's display of a value; NULL prints as an empty cell."""
    if v is None:
        return ""
    if isinstance(v, decimal.Decimal):
        v = float(v)
    if isinstance(v, float):
        if math.isnan(v):
            return "NaN"
        if math.isinf(v):
            return "inf" if v > 0 else "-inf"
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


def flight(fixture):
    con = duckdb.connect()
    for table in ["nation", "part"]:
        con.execute(f"CREATE VIEW raw_{table} AS SELECT * FROM read_parquet('{fixture}/{table}/*.parquet')")
    con.execute("CREATE VIEW nation AS SELECT * FROM raw_nation")
    assert con.execute("SELECT count(*) FROM raw_part WHERE p_retailprice <> "
                       "CAST(p_retailprice AS DECIMAL(7,2))").fetchone()[0] == 0
    con.execute("CREATE VIEW part AS SELECT * REPLACE (CAST(p_retailprice AS DECIMAL(7,2)) AS "
                "p_retailprice) FROM raw_part")
    for name, sql in FLIGHT_CASES + LEGACY_CASES:
        result = con.execute(sql)
        columns = [d[0] for d in result.description]
        table = pretty(columns, result.fetchall())
        print(f"    // {name}")
        print(cpp_string(sql, "    {", "     ") + ",")
        print("\n".join(f'     "{line}\\n"' for line in table[:-1]))
        print(f'     "{table[-1]}\\n"}},')


if __name__ == "__main__":
    rust_rows()
    flight(sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(os.path.abspath(__file__)))
