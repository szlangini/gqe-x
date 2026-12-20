# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""F27: the DuckDB 1.5.6 results of ExecutesRecursiveCtes in flight_sql_tpch_test.cpp.

Run: python -I f27_recursive_cte_duckdb.py [FIXTURE_DIR] (default: this directory). Prints the
`exact_case` entry (gqe-cli's arrow pretty table) of every case, as
f25b_exists_expressions_duckdb.py does.

WITH RECURSIVE, as SNB bi-15, bi-19 and bi-20 use it: UNION ALL until an iteration is empty, UNION
(distinct) whose iterations end once they find no new row, also with a VARCHAR column and a NULL
(UNION's duplicate test matches NULL with NULL), duplicates within the static term, a CTE read
twice, a CTE that reads another one, and a sort with a fetch in the recursive term. Every case
aggregates or sorts on a unique key so that the comparison does not depend on row order.
"""

import os
import sys

import duckdb

# Nation keys plus 5 until past 24, with the depth.
CHAIN = ("WITH RECURSIVE t(k, d) AS (SELECT n_nationkey, 0 FROM nation WHERE n_nationkey < 3 "
         "UNION ALL SELECT n.n_nationkey, t.d + 1 FROM t JOIN nation AS n ON n.n_nationkey = t.k + "
         "5) ")

CASES = [
    # UNION ALL: three chains, ends at the first empty iteration.
    ("f27_union_all_chain",
     CHAIN + "SELECT count(*) AS n, sum(k) AS sk, sum(d) AS sd, max(d) AS md FROM t"),
    # UNION: the nations of the regions reached, from a static term with duplicates; the
    # iterations end only because rows found again are not new.
    ("f27_union_reachable",
     "WITH RECURSIVE r(k) AS (SELECT n_regionkey FROM nation WHERE n_nationkey IN (1, 2, 3) UNION "
     "SELECT n.n_nationkey FROM r JOIN nation AS n ON n.n_regionkey = r.k) SELECT k FROM r ORDER BY "
     "k"),
    # UNION over a VARCHAR column with a NULL: (0, NULL) found again is not new.
    ("f27_union_null_varchar",
     "WITH RECURSIVE w(k, nm) AS (SELECT n_nationkey, CASE WHEN n_nationkey = 0 THEN NULL ELSE "
     "n_name END FROM nation WHERE n_nationkey < 2 UNION SELECT n.n_regionkey, CASE WHEN "
     "n.n_regionkey = 0 THEN NULL ELSE r.r_name END FROM w JOIN nation AS n ON n.n_nationkey = w.k "
     "JOIN region AS r ON r.r_regionkey = n.n_regionkey) SELECT k, nm FROM w ORDER BY k, nm NULLS "
     "FIRST"),
    # The CTE read twice.
    ("f27_read_twice",
     CHAIN + "SELECT count(*) AS n, sum(a.d + b.d) AS s FROM t AS a JOIN t AS b ON a.k = b.k"),
    # A CTE whose static and recursive terms read another recursive CTE.
    ("f27_two_ctes",
     "WITH RECURSIVE a(k) AS (SELECT n_nationkey FROM nation WHERE n_nationkey < 3 UNION ALL "
     "SELECT k + 5 FROM a WHERE k + 5 < 25), b(k, d) AS (SELECT k, 0 FROM a WHERE k < 5 UNION ALL "
     "SELECT b.k + 1, b.d + 1 FROM b JOIN a ON a.k = b.k + 1 WHERE b.d < 3) SELECT count(*) AS n, "
     "sum(k) AS sk, sum(d) AS sd FROM b"),
    # A sort with a fetch in the recursive term: the next nation of the region.
    ("f27_sorted_fetch",
     "WITH RECURSIVE p(k, r) AS (SELECT n_nationkey, n_regionkey FROM nation WHERE n_nationkey = 0 "
     "UNION ALL SELECT x.k, x.r FROM (SELECT n.n_nationkey AS k, n.n_regionkey AS r FROM p JOIN "
     "nation AS n ON n.n_regionkey = p.r AND n.n_nationkey > p.k ORDER BY n.n_nationkey LIMIT 1) "
     "AS x) SELECT k, r FROM p ORDER BY k"),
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
    for table in ["nation", "region"]:
        con.execute(f"CREATE VIEW {table} AS SELECT * FROM read_parquet('{fixture}/{table}/*.parquet')")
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
