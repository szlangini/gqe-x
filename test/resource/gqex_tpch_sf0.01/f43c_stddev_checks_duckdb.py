# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""F43c: the DuckDB 1.5.6 results of ExecutesStddevComparisons in flight_sql_tpch_test.cpp.

Run: python -I f43c_stddev_checks_duckdb.py [FIXTURE_DIR] (default: this directory). Prints the
`exact_case` entry (gqe-cli's arrow pretty table) of every case, as f38_collate_c_duckdb.py does,
the literal of the margin case of RejectsStddevComparisonsOutsideTheChecks, and (F43c r1) the
entry of ExecutesSimpleCase's `case_operand_null_operand_else`.

Prod-DS query_5: STDDEV_SAMP of an INTEGER column per group, the coefficient of variation
`CASE mean WHEN 0 THEN NULL ELSE sd / mean END` (a simple CASE) compared with a literal, two
groups joined, sorted by exact keys and then the coefficients. GQE's STDDEV may differ from
DuckDB's in the last bits: gqe-cli checks at run time that no compared coefficient lies within
1e-9 relative of its literal and that the exact sort keys before a coefficient are unique. The
script asserts the premises: equal results at 1, 4 and 16 threads, every compared coefficient
farther than 1e-6 relative from its literal, unique sort runs, and the margin case's literal at
one coefficient. The results are compared within the strict-pass tolerance (expect_close_results).

F43c r1: the comparisons carry their group's COUNT(*), mean and standard deviation into an
analytic error bound (part's groups: at most 12 rows, kappa below 3, far inside); a coefficient may
be divided only by a COUNT, an INTEGER SUM or AVG or an INTEGER group key of its own aggregate
(`sd_divisors`); a NULL exact sort key is one value of the run (`sd_null_run` passes with one NULL
run, the tie case `TIE_NULL` has two).
"""

import os
import sys

import duckdb

LITERAL = 0.4

DIVISORS = (
    "WITH d AS (SELECT p_mfgr, p_container, stddev_samp(p_size) AS sd, count(*) AS n, "
    "sum(p_size) AS t FROM part GROUP BY p_mfgr, p_container) "
)

COEFFICIENTS = (
    "WITH s AS (SELECT p_mfgr, p_container, stddev_samp(p_size) AS sd, avg(p_size) AS mean FROM "
    "part GROUP BY p_mfgr, p_container), c AS (SELECT p_mfgr, p_container, mean, CASE mean WHEN 0 "
    "THEN NULL ELSE sd / mean END AS cov FROM s WHERE CASE mean WHEN 0 THEN 0 ELSE sd / mean END > "
    "{literal}) "
)

CASES = [
    # query_5's shape: two containers joined per manufacturer, sorted by keys that end in the
    # coefficients
    ("sd_query5_shape", COEFFICIENTS.format(literal=LITERAL) + "SELECT a.p_mfgr, a.mean, a.cov, b.mean AS "
     "mean2, b.cov AS cov2 FROM c AS a JOIN c AS b ON a.p_mfgr = b.p_mfgr WHERE a.p_container = "
     "'SM BOX' AND b.p_container = 'LG BOX' ORDER BY a.p_mfgr, a.p_container, a.mean, a.cov, "
     "b.mean, b.cov"),
    # a coefficient as the last sort key, below a second comparison
    ("sd_sorted", COEFFICIENTS.format(literal=LITERAL) + "SELECT p_mfgr, p_container, cov FROM c "
     "WHERE cov < 0.45 ORDER BY p_mfgr, p_container, cov DESC"),
    # an integer STDDEV as a plain output, through a join
    ("sd_output", "SELECT a.p_mfgr, a.sd, b.sd AS sd2 FROM (SELECT p_mfgr, stddev_samp(p_size) AS sd "
     "FROM part WHERE p_container = 'SM BOX' GROUP BY p_mfgr) AS a JOIN (SELECT p_mfgr, "
     "stddev_samp(p_size) AS sd FROM part WHERE p_container = 'LG BOX' GROUP BY p_mfgr) AS b ON "
     "a.p_mfgr = b.p_mfgr ORDER BY a.p_mfgr"),
    # r1: a NULL exact sort key before the coefficient, unique in the sorted rows
    ("sd_null_run", COEFFICIENTS.format(literal=LITERAL) + "SELECT k, cov FROM (SELECT CASE WHEN "
     "p_mfgr = 'Manufacturer#3' THEN NULL ELSE p_mfgr END AS k, cov FROM c WHERE p_container = "
     "'SM BOX') AS t ORDER BY k NULLS FIRST, cov"),
    # r1: coefficients over a COUNT(*) and an INTEGER SUM of their own aggregate
    ("sd_divisors", DIVISORS + "SELECT p_mfgr, p_container, sd / CAST(n AS DOUBLE) AS r FROM d "
     "WHERE sd / CAST(n AS DOUBLE) > 2.3 AND sd / CAST(t AS DOUBLE) > 0.08 ORDER BY p_mfgr, "
     "p_container"),
]

# r1: the simple CASE with a NULL operand takes its ELSE (ExecutesSimpleCase).
SIMPLE_CASES = [
    ("case_operand_null_operand_else", "WITH t AS (SELECT n_name, CASE WHEN n_nationkey > 18 THEN "
     "NULL ELSE n_regionkey END AS rk FROM nation) SELECT n_name, rk, CASE rk WHEN 0 THEN 'zero' "
     "WHEN 4 THEN 'four' ELSE 'other' END AS v FROM t WHERE n_name > 'J' ORDER BY n_name"),
]

# The tie case orders by a run of one key that several rows share.
TIE = COEFFICIENTS.format(literal=LITERAL) + "SELECT p_mfgr, cov FROM c ORDER BY p_mfgr, cov"
# r1: two NULL runs tie (RejectsStddevComparisonsOutsideTheChecks).
TIE_NULL = COEFFICIENTS.format(literal=LITERAL) + ("SELECT k, cov FROM (SELECT CASE WHEN p_mfgr "
    "IN ('Manufacturer#3', 'Manufacturer#4') THEN NULL ELSE p_mfgr END AS k, cov FROM c WHERE "
    "p_container = 'SM BOX') AS t ORDER BY k NULLS FIRST, cov")


def text(v):
    """arrow-rs's display of a value; NULL prints as an empty cell."""
    if v is None:
        return ""
    if isinstance(v, float):
        return repr(v)
    return str(v)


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
    for table in ["nation", "part"]:
        con.execute(f"CREATE VIEW {table} AS SELECT * FROM read_parquet('{fixture}/{table}/*.parquet')")
    coefficients = con.execute(
        "SELECT p_mfgr, p_container, stddev_samp(p_size) / avg(p_size) FROM part GROUP BY ALL "
        "ORDER BY ALL").fetchall()
    for literal in (LITERAL, 0.45):
        nearest = min(abs(c - literal) / literal for _, _, c in coefficients if c is not None)
        assert nearest > 1e-6, (literal, nearest)
    # r1: the divisor case's quotients are far from their literals, and every compared group's
    # error bound (gqe-cli stddev_checks::error_bound) far below half the margin 1e-9.
    quotients = con.execute(
        DIVISORS + "SELECT sd / n, sd / t FROM d WHERE sd IS NOT NULL").fetchall()
    for i, literal in ((0, 2.3), (1, 0.08)):
        nearest = min(abs(q[i] - literal) / literal for q in quotients)
        assert nearest > 1e-6, (literal, nearest)
    u = 2.0 ** -53
    for n, mean, sd in con.execute(
            "SELECT count(*), avg(p_size), stddev_samp(p_size) FROM part GROUP BY p_mfgr, "
            "p_container").fetchall():
        if n >= 2 and sd > 0:
            kappa2 = 1.0 + n * mean * mean / ((n - 1.0) * sd * sd)
            bound = (8.0 * n * kappa2 ** 0.5 + 16.0) * u + 2.0 * n * n * kappa2 * u * u
            assert bound < 1e-13, (n, mean, sd, bound)
    for name, sql in CASES:
        result = con.execute(sql)
        columns = [d[0] for d in result.description]
        rows = result.fetchall()
        for threads in (1, 4, 16):
            con.execute(f"SET threads = {threads}")
            again = con.execute(sql).fetchall()
            assert len(again) == len(rows), name
            for a, b in zip(again, rows):
                for x, y in zip(a, b):
                    assert x == y or abs(x - y) <= 1e-12 * abs(y), (name, x, y)
        con.execute("RESET threads")
        assert rows, name
        table = pretty(columns, rows)
        print(f"    // {name}")
        print(cpp_string(sql.replace('"', '\\"'), "    {", "     ") + ",")
        print("\n".join(f'     "{line}\\n"' for line in table[:-1]))
        print(f'     "{table[-1]}\\n"}},')
    ties = con.execute(TIE).fetchall()
    assert len({m for m, _ in ties}) < len(ties)
    null_ties = con.execute(TIE_NULL).fetchall()
    assert sum(k is None for k, _ in null_ties) == 2, null_ties
    # The margin case: the literal is one compared coefficient to 15 significant digits (gqe-cli
    # admits no longer DOUBLE literal), well within the margin 1e-9; DuckDB answers it.
    target = [c for m, k, c in coefficients if (m, k) == ("Manufacturer#3", "SM BOX")][0]
    literal = f"{target:.15g}"
    assert abs(float(literal) - target) <= 1e-12 * target, (literal, target)
    margin_sql = COEFFICIENTS.format(literal=literal) + "SELECT p_mfgr, p_container, cov FROM c"
    answered = len(con.execute(margin_sql).fetchall())
    print(f"// margin literal: {literal} (DuckDB answers the margin case with {answered} rows)")
    con.execute(f"CREATE VIEW region AS SELECT * FROM read_parquet('{fixture}/region/*.parquet')")
    for name, sql in SIMPLE_CASES:
        result = con.execute(sql)
        table = pretty([d[0] for d in result.description], result.fetchall())
        print(f"    // {name}")
        print(cpp_string(sql.replace('"', '\\"'), "    {", "     ") + ",")
        print("\n".join(f'     "{line}\\n"' for line in table[:-1]))
        print(f'     "{table[-1]}\\n"}},')

if __name__ == "__main__":
    main()
