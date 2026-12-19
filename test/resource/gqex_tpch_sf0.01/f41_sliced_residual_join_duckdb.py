# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""F41: the DuckDB 1.5.6 results of ExecutesSlicedResidualJoin in flight_sql_tpch_test.cpp.

Run: python -I f41_sliced_residual_join_duckdb.py [FIXTURE_DIR] (default: this directory). Prints
the `exact_case` entry (gqe-cli's arrow pretty table) of every case, as f38_collate_c_duckdb.py
does.

Prod-DS query_87: an equi-join whose candidate pairs exceed cudf::size_type before its residual
runs. The engine slices a probe batch only above `join_probe_slice_above` candidates (default
2^31 - 1, F41 r3); the Flight test lowers it and `join_probe_max_pairs` to 1024, so the probe of
every partition slices its rows and applies the residual per slice. The script asserts the
premises: every case has far more candidate pairs than 8 partitions x 1024, no probe row of a
sliced case has more than 1024 candidates, the residual removes candidates, and in each LEFT case
some probe rows keep no candidate. The skew case has probe rows with more than 1024 candidates but
fewer than 2^31 - 1 per batch: it cannot be sliced and runs unsliced, as before F41 (r3).
"""

import os
import sys

import duckdb

BOUND = 1024
# build-091: the skew case reads the orders below this key; its candidate positions (two 4-byte
# row indices per pair) stay far below the test server's 1 GiB pool.
SKEW_KEYS = 10000

CASES = [
    # INNER, exact COUNT(*) and sums over the full result
    ("s_inner", "SELECT count(*) AS c, sum(o1.o_orderkey) AS s1, sum(o2.o_orderkey) AS s2 FROM orders "
     "AS o1 JOIN orders AS o2 ON o1.o_custkey = o2.o_custkey AND o1.o_orderkey < o2.o_orderkey"),
    # INNER, grouped by a probe-side column
    ("s_inner_groups", "SELECT o1.o_orderpriority AS p, count(*) AS c, sum(o2.o_orderkey - "
     "o1.o_orderkey) AS d FROM orders AS o1 JOIN orders AS o2 ON o1.o_custkey = o2.o_custkey AND "
     "o1.o_orderkey < o2.o_orderkey GROUP BY o1.o_orderpriority ORDER BY p"),
    # LEFT: the last order of each customer keeps no candidate
    ("s_left", "SELECT count(*) AS c, count(o2.o_orderkey) AS m, sum(o2.o_orderkey) AS s2 FROM orders "
     "AS o1 LEFT JOIN orders AS o2 ON o1.o_custkey = o2.o_custkey AND o1.o_orderkey < o2.o_orderkey"),
    # LEFT with a residual most candidates fail
    ("s_left_groups", "SELECT o1.o_orderpriority AS p, count(*) AS c, count(o2.o_orderkey) AS m FROM "
     "orders AS o1 LEFT JOIN orders AS o2 ON o1.o_custkey = o2.o_custkey AND o1.o_orderkey + 40000 < "
     "o2.o_orderkey GROUP BY o1.o_orderpriority ORDER BY p"),
    # empty probe input
    ("s_empty_probe", "SELECT count(*) AS c FROM orders AS o1 JOIN orders AS o2 ON o1.o_custkey = "
     "o2.o_custkey AND o1.o_orderkey < o2.o_orderkey WHERE o1.o_orderkey < 0"),
    # F41 r3: a LEFT probe input filtered first (a relation mask the lowering gathers)
    ("s_masked_left", "SELECT count(*) AS c, count(o2.o_orderkey) AS m, sum(o2.o_orderkey) AS s2 FROM "
     "(SELECT o_custkey, o_orderkey FROM orders WHERE o_orderdate < DATE '1995-01-01') AS o1 LEFT JOIN "
     "orders AS o2 ON o1.o_custkey = o2.o_custkey AND o1.o_orderkey < o2.o_orderkey"),
    # F41 r3: probe columns inherited from an earlier join (indirect; Prod-DS query_71's shape)
    ("s_indirect_probe", "SELECT count(*) AS c, count(o2.o_orderkey) AS m, sum(o2.o_orderkey) AS s2 "
     "FROM (SELECT o.o_custkey, o.o_orderkey FROM orders AS o JOIN customer AS c ON o.o_custkey = "
     "c.c_custkey WHERE c.c_mktsegment = 'BUILDING') AS o1 LEFT JOIN orders AS o2 ON o1.o_custkey = "
     "o2.o_custkey AND o1.o_orderkey < o2.o_orderkey"),
    # F41 r3 follow-up (Codex review-f41-r3): INNER with probe columns inherited from an earlier
    # join (no boundary gather for INNER), against a smaller build of one order priority
    ("s_inner_indirect_probe", "SELECT count(*) AS c, sum(o1.o_orderkey) AS s1, sum(o2.o_orderkey) AS "
     "s2 FROM (SELECT o.o_custkey, o.o_orderkey FROM orders AS o JOIN customer AS c ON o.o_custkey = "
     "c.c_custkey) AS o1 JOIN (SELECT o_custkey, o_orderkey FROM orders WHERE o_orderpriority = "
     "'1-URGENT') AS o2 ON o1.o_custkey = o2.o_custkey AND o1.o_orderkey < o2.o_orderkey"),
    # F41 r3: probe rows with more than the bound's candidates: not sliceable, run unsliced.
    # build-091: over the orders below SKEW_KEYS only, so that the unsliced candidate positions fit
    # the test server's 1 GiB memory pool (all 15000 orders give 107 million candidates).
    ("s_skew", "SELECT count(*) AS c FROM (SELECT o_orderstatus, o_orderkey FROM orders WHERE "
     "o_orderkey < 10000) AS o1 JOIN (SELECT o_orderstatus, o_orderkey FROM orders WHERE o_orderkey "
     "< 10000) AS o2 ON o1.o_orderstatus = o2.o_orderstatus AND o1.o_orderkey < o2.o_orderkey"),
    # empty build input of a LEFT join
    ("s_empty_build", "SELECT count(*) AS c, count(o2.o_orderkey) AS m FROM orders AS o1 LEFT JOIN "
     "(SELECT o_custkey, o_orderkey FROM orders WHERE o_orderkey < 0) AS o2 ON o1.o_custkey = "
     "o2.o_custkey AND o1.o_orderkey < o2.o_orderkey"),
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


def candidates(con, key, where="TRUE"):
    """Total candidate pairs and the largest candidate count of one probe row for an equi-key."""
    return con.execute(
        f"SELECT sum(n * n), max(n) FROM (SELECT count(*) AS n FROM orders WHERE {where} GROUP BY "
        f"{key})"
    ).fetchone()


def main():
    fixture = sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(os.path.abspath(__file__))
    con = duckdb.connect()
    for table in ["orders", "customer"]:
        con.execute(
            f"CREATE VIEW {table} AS SELECT * FROM read_parquet('{fixture}/{table}/*.parquet')")

    # F41 r2 (Codex review-f41-r1): the custkey and orderstatus totals stay apart.
    custkey_total, custkey_widest = candidates(con, "o_custkey")
    assert custkey_total > 64 * BOUND and custkey_widest <= BOUND, (custkey_total, custkey_widest)
    status_total, status_widest = candidates(con, "o_orderstatus", f"o_orderkey < {SKEW_KEYS}")
    # F41 r3: wider than the bound, yet far below 2^31 - 1 candidates in one batch; build-091:
    # their positions take less than 64 MiB.
    assert status_widest > BOUND and status_total * 8 < 64 * 2**20, (status_total, status_widest)
    for residual in ["o1.o_orderkey < o2.o_orderkey", "o1.o_orderkey + 40000 < o2.o_orderkey"]:
        kept, unmatched = con.execute(
            "SELECT count(o2.o_orderkey), count(*) - count(o2.o_orderkey) FROM orders AS o1 LEFT "
            f"JOIN orders AS o2 ON o1.o_custkey = o2.o_custkey AND {residual}").fetchone()
        assert 0 < kept < custkey_total and unmatched > 0, (residual, kept, unmatched)

    for name, sql in CASES:
        result = con.execute(sql)
        columns = [d[0] for d in result.description]
        rows = result.fetchall()
        assert con.execute(sql).fetchall() == rows, name
        table = pretty(columns, rows)
        print(f"    // {name}")
        print(cpp_string(sql, "    {", "     ") + ",")
        print("\n".join(f'     "{line}\\n"' for line in table[:-1]))
        print(f'     "{table[-1]}\\n"}},')


if __name__ == "__main__":
    main()
