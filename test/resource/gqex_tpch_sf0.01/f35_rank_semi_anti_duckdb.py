# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""F35: the DuckDB 1.5.6 results of ExecutesRanksAboveSemiAntiJoins in flight_sql_tpch_test.cpp.

Run: python -I f35_rank_semi_anti_duckdb.py [FIXTURE_DIR] (default: this directory). Prints the
`exact_case` entry (gqe-cli's arrow pretty table) of every case, as f34_running_windows_duckdb.py
does.

Prod-DS query_34's plan shape (experiment/design/F35-Q34.md): a RANK over SUM of a rule-L1 DECIMAL
(F22 manifest) whose aggregate reads a semi join (`IN (SELECT ...)`) or an anti join (`NOT
EXISTS`). DuckDB sums exactly; gqe-cli ranks the checked exact sums K of the cents and outputs
RN(K / 100). The groups are parts by two string keys; each case prints groups whose exact sums
tie. The script counts the printed groups whose rank a FLOAT64 sum of the stored DOUBLEs in
the fixture's row order (`p_partkey`) changes: each case must have one. (A correctly rounded sum
keeps these ties; GQE's FLOAT64 sum order is unspecified, and the sequential one breaks them.) The COUNT(*) case ranks every group of
the anti join (full fetch).
"""

import decimal
import os
import sys

import duckdb


def ranked(keys, where):
    return (f"SELECT {keys}, sum(p_retailprice) AS total, rank() OVER (ORDER BY sum(p_retailprice) "
            f"DESC) AS r FROM part WHERE {where} GROUP BY {keys}")


SEMI = "p_partkey IN (SELECT o_custkey FROM orders WHERE o_orderpriority = '4-NOT SPECIFIED')"
ANTI = "NOT EXISTS (SELECT 1 FROM orders WHERE o_custkey = p_partkey)"
SEMI_KEYS = "p_container, p_mfgr"
ANTI_KEYS = "p_brand, p_container"

# (name, SQL, the keys and the filter of the ranked groups or None). The printed rank ranges hold
# the ties that FLOAT64 sums break.
CASES = [
    ("f35_semi", f"SELECT * FROM ({ranked(SEMI_KEYS, SEMI)}) AS v WHERE r BETWEEN 119 AND 126 "
     f"ORDER BY r, {SEMI_KEYS}", (SEMI_KEYS, SEMI)),
    ("f35_anti", f"SELECT * FROM ({ranked(ANTI_KEYS, ANTI)}) AS v WHERE r BETWEEN 173 AND 186 "
     f"ORDER BY r, {ANTI_KEYS}", (ANTI_KEYS, ANTI)),
    ("f35_anti_count", f"SELECT count(*) AS c, sum(r) AS s FROM ({ranked(ANTI_KEYS, ANTI)}) AS v",
     None),
]


def text(v):
    """arrow-rs's display of a value; NULL prints as an empty cell. A DECIMAL prints as the DOUBLE
    that gqe-cli outputs, RN(K / 100) (Python's float() of the Decimal is correctly rounded)."""
    if v is None:
        return ""
    if isinstance(v, decimal.Decimal):
        v = float(v)
    if isinstance(v, float):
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


def float_ranks(con, keys, where):
    """The DESC ranks of the groups by the sequential FLOAT64 sums of the stored DOUBLEs."""
    groups = con.execute(f"SELECT {keys}, list(p_retailprice::DOUBLE ORDER BY p_partkey) FROM part "
                         f"WHERE {where} GROUP BY {keys}").fetchall()
    sums = {}
    for *g, xs in groups:
        total = 0.0
        for x in xs:
            total += x
        sums[tuple(g)] = total
    return {g: 1 + sum(1 for t in sums.values() if t > s) for g, s in sums.items()}


def main():
    fixture = sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(os.path.abspath(__file__))
    con = duckdb.connect()
    for table in ["nation", "region", "customer", "orders", "part", "supplier"]:
        con.execute(f"CREATE VIEW {table} AS SELECT * FROM read_parquet('{fixture}/{table}/*.parquet')")
    for name, sql, ranks in CASES:
        result = con.execute(sql)
        columns = [d[0] for d in result.description]
        rows = result.fetchall()
        note = ""
        if ranks is not None:
            naive = float_ranks(con, *ranks)
            differs = sum(1 for *g, _, r in rows if naive[tuple(g)] != r)
            assert differs > 0, (name, differs)
            note = f": FLOAT64 sums change the rank of {differs} groups"
        table = pretty(columns, rows)
        print(f"    // {name}{note}")
        print(cpp_string(sql, "    {", "     ") + ",")
        print("\n".join(f'     "{line}\\n"' for line in table[:-1]))
        print(f'     "{table[-1]}\\n"}},')


if __name__ == "__main__":
    main()
