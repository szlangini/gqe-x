# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""F28a: the DuckDB 1.5.6 results of ExecutesRanksOverRollups in flight_sql_tpch_test.cpp.

Run: python -I f28_rollup_rank_duckdb.py [FIXTURE_DIR] (default: this directory). Prints the
`exact_case` entry (gqe-cli's arrow pretty table) of every case, over the fixture's DECIMAL(15,2)
columns (GQE stores them as DOUBLE; the F22 manifest declares them rule-L1 DECIMAL sources). A
DECIMAL sum prints as the DOUBLE nearest to it, as gqe-cli returns it. Every ORDER BY is total.
"""

import decimal
import math
import os
import sys

import duckdb

CASES = [
    # Prod-DS query_11's shape: RANK of a DECIMAL SUM within the ROLLUP level and the parent key,
    # ordered by the level, the CASE over GROUPING() and the rank. The LEFT JOIN gives the
    # customers of regions 3 and 4 a data NULL region: their level-0 and level-1 rows stand next to
    # the padding NULLs of the higher levels.
    ("f28_query11_shape",
     "SELECT sum(c_acctbal) AS total_sum, n_regionkey, c_mktsegment, grouping(n_regionkey) + "
     "grouping(c_mktsegment) AS lochierarchy, rank() OVER (PARTITION BY grouping(n_regionkey) + "
     "grouping(c_mktsegment), CASE WHEN grouping(c_mktsegment) = 0 THEN n_regionkey END ORDER BY "
     "sum(c_acctbal) DESC) AS rank_within_parent FROM customer LEFT JOIN nation ON c_nationkey = "
     "n_nationkey AND n_regionkey < 3 GROUP BY ROLLUP (n_regionkey, c_mktsegment) ORDER BY "
     "grouping(n_regionkey) + grouping(c_mktsegment) DESC, CASE WHEN grouping(n_regionkey) + "
     "grouping(c_mktsegment) = 0 THEN n_regionkey END, rank_within_parent, n_regionkey, "
     "c_mktsegment"),
    # Prod-DS query_21's shape: RANK of the quotient of two DECIMAL SUMs cast to DOUBLE (each part
    # joins the supplier whose key is its size: 2000 rows, below the 4611 values per group of an
    # exact DECIMAL(15,2) sum).
    ("f28_query21_shape",
     "SELECT CAST(SUM(s_acctbal) AS DOUBLE) / CAST(SUM(p_retailprice) AS DOUBLE) AS margin, "
     "p_mfgr, p_brand, grouping(p_mfgr) + grouping(p_brand) AS lochierarchy, rank() OVER "
     "(PARTITION BY grouping(p_mfgr) + grouping(p_brand), CASE WHEN grouping(p_brand) = 0 THEN "
     "p_mfgr END ORDER BY CAST(SUM(s_acctbal) AS DOUBLE) / CAST(SUM(p_retailprice) AS DOUBLE) "
     "ASC) AS rank_within_parent FROM part, supplier WHERE p_size = s_suppkey GROUP BY ROLLUP "
     "(p_mfgr, p_brand) ORDER BY grouping(p_mfgr) + grouping(p_brand) DESC, CASE WHEN "
     "grouping(p_mfgr) + grouping(p_brand) = 0 THEN p_mfgr END, rank_within_parent, p_mfgr, "
     "p_brand"),
    # Ties: every supplier once per region 0 and 1 (a cross join), so each level-0 sum has a peer.
    ("f28_tied_sums",
     "SELECT sum(s_acctbal) AS s, r_name, s_nationkey, rank() OVER (PARTITION BY grouping(r_name) "
     "+ grouping(s_nationkey) ORDER BY sum(s_acctbal) DESC) AS r FROM supplier, region WHERE "
     "r_regionkey < 2 GROUP BY ROLLUP (r_name, s_nationkey) ORDER BY grouping(r_name) + "
     "grouping(s_nationkey), r, r_name, s_nationkey"),
    # A bare DECIMAL SUM ranked outside grouping sets (F22a refused it as F22b).
    ("f28_plain_sum",
     "SELECT k, rank() OVER (ORDER BY s DESC) AS r FROM (SELECT c_nationkey AS k, "
     "sum(c_acctbal) AS s FROM customer GROUP BY c_nationkey) AS t ORDER BY r, k"),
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


def main():
    fixture = sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(os.path.abspath(__file__))
    con = duckdb.connect()
    for table in ["nation", "region", "customer", "orders", "part", "supplier"]:
        con.execute(f"CREATE VIEW {table} AS SELECT * FROM read_parquet('{fixture}/{table}/*.parquet')")
    for name, sql in CASES:
        result = con.execute(sql)
        columns = [d[0] for d in result.description]
        table = pretty(columns, result.fetchall())
        print(f"    // {name}")
        print(cpp_string(sql, "    {", "     ") + ",")
        print("\n".join(f'     "{line}\\n"' for line in table[:-1]))
        print(f'     "{table[-1]}\\n"}},')


if __name__ == "__main__":
    main()
