# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""F37: the DuckDB 1.5.6 results of ExecutesAnyValueWindows in flight_sql_tpch_test.cpp.

Run: python -I f37_any_value_windows_duckdb.py [FIXTURE_DIR] (default: this directory). Prints the
`exact_case` entry (gqe-cli's arrow pretty table) of every case, as f35_rank_semi_anti_duckdb.py
does.

Prod-DS query_62: `ANY_VALUE(x) OVER ()` of a VARCHAR column. DuckDB may return any non-null value
of the input (NULL if there is none), the same on every row; GQE returns the MIN (F17's frame-only
path). Each case is deterministic: the argument has one non-null value, none, or no rows, or the
query asks only that the value is one value of the column (a_member). The script runs every case
twice and asserts equal results, and asserts that a_member's window value is constant and a member.
"""

import decimal
import os
import sys

import duckdb

CASES = [
    # q62's shape: DISTINCT over ANY_VALUE and MAX OVER () (one non-null value: AMERICA)
    ("a_q62", "SELECT DISTINCT n_regionkey AS k, r_name AS r, any_value(r_name) OVER () AS a, "
     "max(n_name) OVER () AS m FROM nation JOIN region ON n_regionkey = r_regionkey WHERE "
     "n_regionkey = 1 ORDER BY k DESC"),
    # NULLs are ignored: AMERICA on every row
    ("a_nulls", "SELECT n_nationkey AS k, any_value(r_name) OVER () AS a FROM nation LEFT JOIN "
     "(SELECT r_regionkey, r_name FROM region WHERE r_regionkey = 1) AS r ON n_regionkey = "
     "r_regionkey WHERE n_nationkey < 4 ORDER BY k"),
    # an all-NULL argument: NULL on every row
    ("a_all_null", "SELECT k, CASE WHEN a IS NULL THEN 1 ELSE 0 END AS a_is_null FROM (SELECT "
     "n_nationkey AS k, any_value(r_name) OVER () AS a FROM nation LEFT JOIN (SELECT r_regionkey, "
     "r_name FROM region WHERE r_regionkey = 9) AS r ON n_regionkey = r_regionkey WHERE "
     "n_nationkey < 3) AS t ORDER BY k"),
    # a filter that selects no row at run time: no rows
    ("a_empty", "SELECT n_nationkey AS k, any_value(n_name) OVER () AS a FROM nation WHERE "
     "n_nationkey < n_regionkey - 100 ORDER BY k"),
    # 25 different names: one value on every row, a name of the column
    ("a_member", "SELECT count(*) AS c FROM (SELECT DISTINCT any_value(n_name) OVER () AS a FROM "
     "nation) AS d JOIN nation ON a = n_name"),
]


def text(v):
    """arrow-rs's display of a value; NULL prints as an empty cell."""
    if v is None:
        return ""
    if isinstance(v, decimal.Decimal):
        v = float(v)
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
    for table in ["nation", "region"]:
        con.execute(f"CREATE VIEW {table} AS SELECT * FROM read_parquet('{fixture}/{table}/*.parquet')")
    # a_member's premise: the window value is constant across rows.
    assert con.execute("SELECT count(DISTINCT a) FROM (SELECT any_value(n_name) OVER () AS a FROM "
                       "nation)").fetchall() == [(1,)]
    for name, sql in CASES:
        result = con.execute(sql)
        columns = [d[0] for d in result.description]
        rows = result.fetchall()
        assert con.execute(sql).fetchall() == rows, name
        table = pretty(columns, rows)
        print(f"    // {name}")
        print(cpp_string(sql, "    {", "     ") + ",")
        if len(table) == 1:
            print(f'     "{table[0]}\\n"}},')
            continue
        print("\n".join(f'     "{line}\\n"' for line in table[:-1]))
        print(f'     "{table[-1]}\\n"}},')


if __name__ == "__main__":
    main()
