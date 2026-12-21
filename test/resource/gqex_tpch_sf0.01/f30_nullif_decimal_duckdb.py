# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""F30: the DuckDB 1.5.6 results of ExecutesNullIfOfExactDecimals in flight_sql_tpch_test.cpp.

Run: python -I f30_nullif_decimal_duckdb.py [FIXTURE_DIR] (default: this directory). Prints the
`exact_case` entry of every case, as f29r_materialized_duckdb.py does.

Prod-DS query_76's NULLIF: `CAST(NULLIF(MAX(CASE WHEN ... THEN <DECIMAL> END), 0) AS DOUBLE)` as a
divisor, compared in HAVING, also over query_76's UNION ALL CTE (text constant columns, CASE
predicates with AND and an INTEGER key = an integer literal). c_acctbal and p_retailprice are
DECIMAL(15,2), rule L1 (FLOAT64 in GQE) in the fixture's load_manifest_f22.json, which the
Flight test selects. The script asserts that
the two DOUBLE ratios of every group are NULL or apart by a relative gap of at least 1e-9 (no
near-tie that FLOAT64 could decide otherwise) and prints the smallest gap.
"""

import os
import sys

import duckdb

RATIO = ("CAST(max(CASE WHEN c_mktsegment = '{a}' THEN c_acctbal END) AS DOUBLE) / "
         "CAST(NULLIF(max(CASE WHEN c_mktsegment = '{b}' THEN c_acctbal END), 0) AS DOUBLE)")
R1 = RATIO.format(a="MACHINERY", b="BUILDING")
R2 = RATIO.format(a="HOUSEHOLD", b="AUTOMOBILE")

# query_76's CTE: two branches (p_partkey <= 1000 and > 1000) with a text constant column, a MAX
# of a DECIMAL per (manufacturer, size), CASE predicates with AND and an INTEGER key against an
# integer literal. (No `%`: GQE's Substrait parser has no modulus.)
CTE = ("WITH yt AS (SELECT p_mfgr AS mfgr, p_size AS size, max(p_retailprice) AS m, 's' AS t "
       "FROM part WHERE p_partkey <= 1000 GROUP BY p_mfgr, p_size UNION ALL SELECT p_mfgr AS "
       "mfgr, p_size AS size, max(p_retailprice) AS m, 'w' AS t FROM part WHERE p_partkey > 1000 "
       "GROUP BY p_mfgr, p_size) ")
CTE_RATIO = ("CAST(max(CASE WHEN t = '{t}' AND size = 2 THEN m END) AS DOUBLE) / "
             "CAST(NULLIF(max(CASE WHEN t = '{t}' AND size = 1 THEN m END), 0) AS DOUBLE)")
C1 = CTE_RATIO.format(t="w")
C2 = CTE_RATIO.format(t="s")

CASES = [
    ("n_q76_cte",
     CTE + "SELECT mfgr FROM yt GROUP BY mfgr HAVING max(CASE WHEN t = 's' AND size = 1 THEN m "
     f"END) > 0 AND {C1} > {C2} ORDER BY mfgr"),
    ("n_q76_shape",
     "SELECT c_nationkey FROM customer GROUP BY c_nationkey HAVING max(CASE WHEN c_mktsegment = "
     f"'BUILDING' THEN c_acctbal END) > 0 AND {R1} > {R2} ORDER BY c_nationkey"),
    ("n_counts",
     "SELECT count(*) AS n, count(r) AS m FROM (SELECT c_nationkey, CAST(NULLIF(min(CASE WHEN "
     "c_mktsegment = 'BUILDING' AND c_nationkey <> 3 THEN c_acctbal END), 0) AS DOUBLE) AS r FROM "
     "customer GROUP BY c_nationkey) AS x"),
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
    con.execute(f"CREATE VIEW customer AS SELECT * FROM read_parquet('{fixture}/customer/*.parquet')")
    gaps = con.execute(f"SELECT {R1} AS a, {R2} AS b FROM customer GROUP BY c_nationkey").fetchall()
    con.execute(f"CREATE VIEW part AS SELECT * FROM read_parquet('{fixture}/part/*.parquet')")
    gaps += con.execute(CTE + f"SELECT {C1} AS a, {C2} AS b FROM yt GROUP BY mfgr").fetchall()
    rel = [abs(a - b) / max(abs(a), abs(b)) for a, b in gaps if a is not None and b is not None]
    assert min(rel) >= 1e-9, min(rel)
    print(f"// smallest relative gap of the ratios: {min(rel):.3g} over {len(rel)} groups")
    for name, sql in CASES:
        result = con.execute(sql)
        columns = [d[0] for d in result.description]
        rows = result.fetchall()
        table = pretty(columns, rows)
        print(f"    // {name}")
        print(cpp_string(sql, "    {", "     ") + ",")
        print("\n".join(f'     "{line}\\n"' for line in table[:-1]))
        print(f'     "{table[-1]}\\n"}},')


if __name__ == "__main__":
    main()
