# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""F23b: the DuckDB 1.5.6 results of ExecutesDistinctOn in flight_sql_tpch_test.cpp.

Run: python -I f23b_distinct_on_duckdb.py [FIXTURE_DIR] (default: this directory). Prints the
`exact_case` entry (gqe-cli's arrow pretty table) of every case, as
f25b_exists_expressions_duckdb.py does.

`SELECT DISTINCT ON (k) ... ORDER BY k, o`, which gqe-cli plans as F19a's ordered
`ROW_NUMBER() OVER (PARTITION BY k ORDER BY k, o) = 1` (SNB bi-14a/b). Every case has unique
(ON, ORDER BY) tuples, which the script asserts (the engine raises otherwise): the latest order
per customer (exact COUNT(*) at full fetch), a VARCHAR ON key, a NULL ON key, and bi-14's shape
(an aggregate's count as a DESC key, in a CTE under an outer ORDER BY ... LIMIT).
"""

import os
import sys

import duckdb

# (name, SQL, (ON keys, ORDER BY keys, FROM) whose uniqueness the script asserts)
CASES = [
    ("d_latest_order",
     "SELECT count(*) AS n, sum(x.o_orderkey) AS s, sum(x.o_custkey) AS c FROM (SELECT DISTINCT "
     "ON (o_custkey) o_custkey, o_orderkey FROM orders ORDER BY o_custkey, o_orderdate DESC, "
     "o_orderkey) AS x",
     ("o_custkey", "o_orderdate, o_orderkey", "orders")),
    ("d_varchar_on",
     "SELECT DISTINCT ON (c_mktsegment) c_mktsegment, c_custkey, c_nationkey FROM customer ORDER "
     "BY c_mktsegment, c_nationkey DESC, c_custkey",
     ("c_mktsegment", "c_nationkey, c_custkey", "customer")),
    ("d_null_on",
     "SELECT DISTINCT ON (p) p, o_orderkey FROM (SELECT CASE WHEN o_orderpriority = '5-LOW' THEN "
     "NULL ELSE o_orderpriority END AS p, o_orderkey FROM orders) AS o ORDER BY p, o_orderkey",
     ("p", "o_orderkey", "(SELECT CASE WHEN o_orderpriority = '5-LOW' THEN NULL ELSE "
      "o_orderpriority END AS p, o_orderkey FROM orders)")),
    ("d_bi14_shape",
     "WITH s AS (SELECT o_custkey AS k, count(*) AS n FROM orders WHERE o_orderpriority = "
     "'1-URGENT' GROUP BY o_custkey), c AS (SELECT c_custkey, c_nationkey, s.n FROM customer JOIN s "
     "ON s.k = c_custkey), x AS (SELECT DISTINCT ON (c_nationkey) c_nationkey, c_custkey, n FROM c "
     "ORDER BY c_nationkey, n DESC, c_custkey) SELECT x.c_nationkey, x.c_custkey, x.n FROM x ORDER "
     "BY x.n DESC, x.c_custkey LIMIT 10",
     None),
    # bi-14's Flipped and EXISTS: ROW_NUMBER keys through CASE WHEN <boolean literal column of a
    # UNION ALL> and CASE WHEN EXISTS (...)
    ("d_flipped_exists",
     "WITH p AS (SELECT o_custkey AS a, o_orderkey AS b, false AS f FROM orders WHERE o_orderkey < "
     "200 UNION ALL SELECT o_orderkey AS a, o_custkey AS b, true AS f FROM orders WHERE o_orderkey "
     "< 200), s AS (SELECT CASE WHEN f THEN b ELSE a END AS c, CASE WHEN f THEN a ELSE b END AS o, "
     "sum(CASE WHEN EXISTS (SELECT 1 FROM orders AS q WHERE q.o_custkey = a AND q.o_orderpriority "
     "= '1-URGENT') THEN (CASE WHEN f THEN 1 ELSE 4 END) ELSE 0 END) AS score FROM p GROUP "
     "BY 1, 2), x AS (SELECT DISTINCT ON (c) c, o, score FROM s ORDER BY c, score DESC, o) SELECT "
     "count(*) AS n, sum(x.o) AS so, sum(x.score) AS ss, sum(x.c) AS sc FROM x",
     None),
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
    for table in ["customer", "orders"]:
        con.execute(f"CREATE VIEW {table} AS SELECT * FROM read_parquet('{fixture}/{table}/*.parquet')")
    for name, sql, unique in CASES:
        if unique is not None:
            on, order, source = unique
            total, distinct = con.execute(f"SELECT count(*), count(DISTINCT ({on}, {order})) FROM {source}").fetchone()
            assert total == distinct, (name, total, distinct)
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
