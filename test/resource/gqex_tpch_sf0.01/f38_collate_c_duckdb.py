# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""F38: the DuckDB 1.5.6 results of ExecutesCollateC in flight_sql_tpch_test.cpp.

Run: python -I f38_collate_c_duckdb.py [FIXTURE_DIR] (default: this directory). Prints the
`exact_case` entry (gqe-cli's arrow pretty table) of every case, as f37_any_value_windows_duckdb.py
does.

MLFE uc08: `ROW_NUMBER() OVER (ORDER BY department COLLATE "C")`. DuckDB orders a VARCHAR under
the collation C by its bytes, as without a collation under the binary default collation; GQE sorts
strings bytewise. The keys are plain table columns (F38 r2 admits nothing else) whose addresses
mix upper and lower case, and the script asserts that NOCASE orders each nonempty case differently
and that the rows without the collation are equal. No expression outside the engine's Substrait
grammar is used (Codex review-f38-r1, major 6).
"""

import decimal
import os
import sys

import duckdb

CASES = [
    # uc08's shape: the rank of each distinct value of a plain table column
    ("c_ranks", "SELECT s_address, row_number() OVER (ORDER BY s_address COLLATE \"C\") AS r FROM "
     "(SELECT DISTINCT s_address FROM supplier WHERE s_suppkey <= 12) AS u ORDER BY r"),
    # a query ORDER BY item, descending
    ("c_desc", "SELECT s_suppkey, s_address FROM supplier WHERE s_suppkey <= 12 ORDER BY s_address "
     "COLLATE \"C\" DESC LIMIT 6"),
    # a sort after a join (customer is one parquet file of one row group: one input partition)
    ("c_join", "SELECT c_custkey, c_address FROM customer JOIN nation ON c_nationkey = n_nationkey "
     "WHERE c_custkey <= 40 ORDER BY c_address COLLATE \"C\" LIMIT 8"),
    # empty input
    ("c_empty", "SELECT s_address, row_number() OVER (ORDER BY s_address COLLATE \"C\") AS r FROM "
     "supplier WHERE s_suppkey < 0"),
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
    for table in ["nation", "supplier", "customer"]:
        con.execute(f"CREATE VIEW {table} AS SELECT * FROM read_parquet('{fixture}/{table}/*.parquet')")
    for name, sql in CASES:
        result = con.execute(sql)
        columns = [d[0] for d in result.description]
        rows = result.fetchall()
        assert con.execute(sql).fetchall() == rows, name
        assert con.execute(sql.replace(' COLLATE "C"', "")).fetchall() == rows, name
        nocase = con.execute(sql.replace(' COLLATE "C"', " COLLATE NOCASE")).fetchall()
        assert (nocase != rows) == (name != "c_empty"), name
        table = pretty(columns, rows)
        print(f"    // {name}")
        print(cpp_string(sql.replace('"', '\\"'), "    {", "     ") + ",")
        if table[:-1]:
            print("\n".join(f'     "{line}\\n"' for line in table[:-1]))
        print(f'     "{table[-1]}\\n"}},')


if __name__ == "__main__":
    main()
