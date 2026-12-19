# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""F31: the DuckDB 1.5.6 results of ExecutesSumMinusWindowAvg in flight_sql_tpch_test.cpp.

Run: python -I f31_sum_minus_window_avg_duckdb.py [FIXTURE_DIR] (default: this directory). Prints
the `exact_case` entry (gqe-cli's arrow pretty table) of every case over the fixture's
DECIMAL(15,2) columns (GQE stores them as DOUBLE; the F22 manifest declares them rule-L1 DECIMAL
sources), as f28_rollup_rank_duckdb.py does.

Prod-DS query_42/56/70 compare `sum_sales - avg_monthly_sales`, a DECIMAL(38,2) SUM minus the
DOUBLE window AVG of such SUMs (x87 long double division), and order by it. The script also checks
that the exact form (RN(K / 100) minus the x87 AVG of the exact cents) reproduces DuckDB's bits in
every row, and it reports the rows whose key or filter outcome differs when the sums and the
average are computed in FLOAT64 (each sum correctly rounded, `math.fsum`): the cases must contain
such a row, so the GPU result checks the exact arithmetic (and correct rounding) bit for bit.
"""

import decimal
import math
import os
import struct
import sys

import duckdb
import numpy

# The threshold is written CAST(0.1 AS DOUBLE): gqe-cli's client parses 0.1 as a DECIMAL
# (`parse_float_as_decimal`), and DataFusion then compares the DOUBLE ratio as CAST(.. AS
# DECIMAL(30,15)), a cast GQE refuses. DuckDB compares DOUBLE > DECIMAL 0.1 in DOUBLE, with the
# DOUBLE of 0.1, so the written cast keeps DuckDB's meaning (the batch client of the campaign parses
# 0.1 as a DOUBLE and plans the benchmark text unchanged).
# (name, SQL, exact key columns): the window AVG partitions, the groups and the SUM, for the check.
CASES = [
    # Prod-DS query_56's shape: the CASE filter on |sum - avg| / avg and the key sum - avg.
    ("f31_query56_shape",
     "SELECT c_nationkey, c_mktsegment, sum_sales, avg_monthly_sales, sum_sales - avg_monthly_sales "
     "AS d FROM (SELECT c_nationkey, c_mktsegment, SUM(c_acctbal) AS sum_sales, AVG(SUM(c_acctbal)) "
     "OVER (PARTITION BY c_nationkey) AS avg_monthly_sales FROM customer GROUP BY c_nationkey, "
     "c_mktsegment) AS tmp1 WHERE CASE WHEN (avg_monthly_sales <> 0) THEN "
     "(CAST(ABS(sum_sales - avg_monthly_sales) AS DOUBLE) / CAST(avg_monthly_sales AS DOUBLE)) "
     "ELSE NULL END > CAST(0.1 AS DOUBLE) ORDER BY sum_sales - avg_monthly_sales, c_nationkey, "
     "c_mktsegment"),
    # Prod-DS query_42/70's shape: the CTE read three times, its RANK (a VARCHAR order key) joined
    # with rn + 1 and rn - 1, the filters on avg > 0 and the ratio, the keys sum - avg and avg.
    # The neighbours' segments stand for query_42's psum and nsum: those SUMs are not in an F31
    # key's lineage, so GQE sums them in FLOAT64 (compared with a tolerance, not bit for bit).
    ("f31_query42_shape",
     "WITH v1 AS (SELECT c_nationkey, c_mktsegment, SUM(c_acctbal) AS sum_sales, "
     "AVG(SUM(c_acctbal)) OVER (PARTITION BY c_nationkey) AS avg_monthly_sales, RANK() OVER "
     "(PARTITION BY c_nationkey ORDER BY c_mktsegment) AS rn FROM customer GROUP BY c_nationkey, "
     "c_mktsegment), v2 AS (SELECT v1.c_nationkey, v1.c_mktsegment, v1.avg_monthly_sales, "
     "v1.sum_sales, v1_lag.c_mktsegment AS pseg, v1_lead.c_mktsegment AS nseg FROM v1, v1 AS "
     "v1_lag, v1 "
     "AS v1_lead WHERE v1.c_nationkey = v1_lag.c_nationkey AND v1.c_nationkey = "
     "v1_lead.c_nationkey AND v1.rn = v1_lag.rn + 1 AND v1.rn = v1_lead.rn - 1) SELECT * FROM v2 "
     "WHERE avg_monthly_sales > 0 AND CASE WHEN avg_monthly_sales > 0 THEN "
     "CAST(ABS(sum_sales - avg_monthly_sales) AS DOUBLE) / CAST(avg_monthly_sales AS DOUBLE) ELSE "
     "NULL END > CAST(0.1 AS DOUBLE) ORDER BY sum_sales - avg_monthly_sales, avg_monthly_sales, "
     "c_nationkey, "
     "c_mktsegment"),
    # The ratio at two filter boundaries (Codex F31 r1 m7): the lower bound is the FLOAT64 ratio
    # of nation 0's BUILDING group, the upper DuckDB's ratio of nation 1's FURNITURE group, so
    # DuckDB keeps both groups and FLOAT64 sums and means drop both (> and <=, a ratio 1 ulp above
    # resp. below the FLOAT64 one); the ratio is an output.
    ("f31_ratio_boundary",
     "SELECT c_nationkey, c_mktsegment, sum_sales - avg_monthly_sales AS d, CASE WHEN "
     "(avg_monthly_sales <> 0) THEN (CAST(ABS(sum_sales - avg_monthly_sales) AS DOUBLE) / "
     "CAST(avg_monthly_sales AS DOUBLE)) ELSE NULL END AS r FROM (SELECT c_nationkey, "
     "c_mktsegment, SUM(c_acctbal) AS sum_sales, AVG(SUM(c_acctbal)) OVER (PARTITION BY "
     "c_nationkey) AS avg_monthly_sales FROM customer GROUP BY c_nationkey, c_mktsegment) AS tmp1 "
     "WHERE CASE WHEN (avg_monthly_sales <> 0) THEN (CAST(ABS(sum_sales - avg_monthly_sales) AS "
     "DOUBLE) / CAST(avg_monthly_sales AS DOUBLE)) ELSE NULL END > CAST(0.14202547753710712 AS "
     "DOUBLE) AND CASE WHEN (avg_monthly_sales <> 0) THEN (CAST(ABS(sum_sales - avg_monthly_sales) "
     "AS DOUBLE) / CAST(avg_monthly_sales AS DOUBLE)) ELSE NULL END <= CAST(0.14794827341986988 AS "
     "DOUBLE) ORDER BY sum_sales - avg_monthly_sales, c_nationkey, c_mktsegment"),
    # NULL group sums and an all-NULL partition: region 4's nations join no customer, so their
    # sums and their partition's AVG are NULL (sorted last); the other regions' AVG skips the NULL
    # sums of nations without customers.
    ("f31_null_partition",
     "SELECT n_regionkey, n_nationkey, sum_sales - avg_monthly_sales AS d, avg_monthly_sales FROM "
     "(SELECT n_regionkey, n_nationkey, SUM(c_acctbal) AS sum_sales, AVG(SUM(c_acctbal)) OVER "
     "(PARTITION BY n_regionkey) AS avg_monthly_sales FROM nation LEFT JOIN customer ON "
     "c_nationkey = n_nationkey AND c_nationkey NOT IN (4, 10, 11, 13, 20) AND c_nationkey <> 7 "
     "GROUP BY n_regionkey, n_nationkey) AS t ORDER BY sum_sales - avg_monthly_sales, n_nationkey"),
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


def bits(x):
    return struct.unpack("<q", struct.pack("<d", x))[0]


# The filter of each case on the ratio |S - A| / A (None: no filter).
FILTERS = {
    "f31_query56_shape": lambda r: r > 0.1,
    "f31_query42_shape": lambda r: r > 0.1,
    "f31_ratio_boundary": lambda r: 0.14202547753710712 < r <= 0.14794827341986988,
    "f31_null_partition": None,
}


def check(con, name):
    """The exact form vs DuckDB (key, AVG and ratio bits), and the rows where FLOAT64 sums/means
    change the key or the filter outcome, per group sum."""
    partition, groups, source, join = {
        "f31_query56_shape": ("c_nationkey", "c_nationkey, c_mktsegment", "c_acctbal", "customer"),
        "f31_query42_shape": ("c_nationkey", "c_nationkey, c_mktsegment", "c_acctbal", "customer"),
        "f31_ratio_boundary": ("c_nationkey", "c_nationkey, c_mktsegment", "c_acctbal", "customer"),
        "f31_null_partition": (
            "n_regionkey", "n_regionkey, n_nationkey", "c_acctbal",
            "nation LEFT JOIN customer ON c_nationkey = n_nationkey AND c_nationkey NOT IN "
            "(4, 10, 11, 13, 20) AND c_nationkey <> 7"),
    }[name]
    rows = con.execute(
        f"SELECT {partition} AS p, CAST(SUM({source}) * 100 AS HUGEINT) AS k, "
        f"list({source}::DOUBLE) AS xs, SUM({source}) - AVG(SUM({source})) OVER (PARTITION BY "
        f"{partition}) AS d, AVG(SUM({source})) OVER (PARTITION BY {partition}) AS a, "
        f"CAST(ABS(SUM({source}) - AVG(SUM({source})) OVER (PARTITION BY {partition})) AS DOUBLE) "
        f"/ CAST(AVG(SUM({source})) OVER (PARTITION BY {partition}) AS DOUBLE) AS r "
        f"FROM {join} GROUP BY {groups}").fetchall()
    keep = FILTERS[name]
    parts = {}
    for p, k, xs, d, a, r in rows:
        parts.setdefault(p, []).append((k, [x for x in xs if x is not None], d, a, r))
    exact_mismatch, key_differs, filter_differs = 0, 0, 0
    for members in parts.values():
        ks = [k for k, _, _, _, _ in members if k is not None]
        n = len(ks)
        avg = float(numpy.longdouble(sum(ks)) / numpy.longdouble(n * 100)) if n else None
        sums = [math.fsum(xs) if xs else None for _, xs, _, _, _ in members]
        valid = [s for s in sums if s is not None]
        avg64 = sum(valid) / len(valid) if valid else None
        for (k, _, d, a, r), s64 in zip(members, sums):
            if (a is None) != (avg is None) or (a is not None and bits(a) != bits(avg)):
                exact_mismatch += 1
            if k is None or a is None:
                continue
            exact = float(k) / 100.0 - avg
            if bits(exact) != bits(d):
                exact_mismatch += 1
            naive = s64 - avg64
            if bits(naive) != bits(exact):
                key_differs += 1
            if avg == 0 or avg64 == 0:
                continue
            # DuckDB's ratio: one IEEE division of the exact key's abs by the AVG.
            if bits(abs(exact) / avg) != bits(r):
                exact_mismatch += 1
            if keep is not None and keep(abs(exact) / avg) != keep(abs(naive) / avg64):
                filter_differs += 1
    return exact_mismatch, key_differs, filter_differs


def main():
    fixture = sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(os.path.abspath(__file__))
    con = duckdb.connect()
    for table in ["nation", "region", "customer", "orders", "part", "supplier"]:
        con.execute(f"CREATE VIEW {table} AS SELECT * FROM read_parquet('{fixture}/{table}/*.parquet')")
    for name, sql in CASES:
        result = con.execute(sql)
        columns = [d[0] for d in result.description]
        table = pretty(columns, result.fetchall())
        exact_mismatch, key_differs, filter_differs = check(con, name)
        assert exact_mismatch == 0, (name, exact_mismatch)
        # Each case must tell the exact form from FLOAT64 sums and means (Codex F31 r1 m7): in its
        # keys, and in its filter outcome for the boundary case.
        assert key_differs > 0, (name, key_differs)
        assert name != "f31_ratio_boundary" or filter_differs > 0, (name, filter_differs)
        print(f"    // {name}: FLOAT64 sums and mean differ in {key_differs} keys and "
              f"{filter_differs} filter outcomes of the exact form")
        print(cpp_string(sql, "    {", "     ") + ",")
        print("\n".join(f'     "{line}\\n"' for line in table[:-1]))
        print(f'     "{table[-1]}\\n"}},')


if __name__ == "__main__":
    main()
