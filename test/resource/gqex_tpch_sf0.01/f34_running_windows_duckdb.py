# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""F34: the DuckDB 1.5.6 results of ExecutesRunningWindows in flight_sql_tpch_test.cpp.

Run: python -I f34_running_windows_duckdb.py [FIXTURE_DIR] (default: this directory). Prints the
`exact_case` entry (gqe-cli's arrow pretty table) of every case, as f32_exact_sort_sums_duckdb.py
does.

Prod-DS query_46's plan shape on TPC-H orders (experiment/design/F34-Q46-RUNNING-WINDOWS.md): two
channels (URGENT and HIGH orders) summed per (customer, date) of DECIMAL(15,2) prices, a running
SUM(SUM(price)) per customer ordered by date, a FULL join on (customer, date), the running MAX of
both channels and the filter `web_cumulative > store_cumulative`. DuckDB sums, takes the maximum
and compares exactly (DECIMAL(38,2)); gqe-cli lowers the sums to the checked exact sums K of the
cents (F22 manifest: rule-L1 sources), runs the windows and the comparison over K and outputs
RN(K / 100). The script checks every printed DECIMAL against the exact cents and counts the
printed values that a FLOAT64 running sum of the stored DOUBLEs (correctly rounded, `math.fsum`
of each prefix) would change, and the rows whose filter outcome it would change: each DECIMAL case
must contain such a value or row. The COUNT(*) case runs the shape over every customer (full
fetch). The integer cases (running SUM of BIGINT, MAX of a DATE over NULL-extended rows, the
default RANGE frame, a window without PARTITION BY) are exact in FLOAT64-free arithmetic already.
"""

import decimal
import math
import os
import sys

import duckdb

R = "ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW"


def channel(name, priority, where):
    return (f"{name} AS (SELECT o_custkey AS item, o_orderdate AS d, sum(sum(o_totalprice)) OVER "
            f"(PARTITION BY o_custkey ORDER BY o_orderdate {R}) AS cume FROM orders WHERE "
            f"o_orderpriority = '{priority}'{where} GROUP BY o_custkey, o_orderdate)")


def q46(select, where, order):
    return (f"WITH {channel('web_v1', '1-URGENT', where)}, "
            f"{channel('store_v1', '2-HIGH', where)} "
            f"SELECT {select} FROM (SELECT item, d, web_sales, store_sales, max(web_sales) OVER "
            f"(PARTITION BY item ORDER BY d {R}) AS web_cumulative, max(store_sales) OVER "
            f"(PARTITION BY item ORDER BY d {R}) AS store_cumulative FROM (SELECT CASE WHEN "
            f"web.item IS NOT NULL THEN web.item ELSE store.item END AS item, CASE WHEN web.d IS "
            f"NOT NULL THEN web.d ELSE store.d END AS d, web.cume AS web_sales, store.cume AS "
            f"store_sales FROM web_v1 AS web FULL JOIN store_v1 AS store ON (web.item = store.item "
            f"AND web.d = store.d)) AS x) AS y WHERE web_cumulative > store_cumulative{order}")


# (name, SQL, whether the printed DECIMALs are the running sums of the two channels).
CASES = [
    ("f34_q46_orders", q46("*", " AND o_custkey < 20", " ORDER BY item, d"), True),
    ("f34_q46_count", q46("count(*) AS c", "", ""), False),
    ("f34_integer_running",
     "SELECT c.c_mktsegment AS g, c.c_custkey AS ck, o.o_orderkey AS ok, sum(o.o_orderkey) OVER "
     "(PARTITION BY c.c_mktsegment ORDER BY c.c_custkey, o.o_orderkey) AS s, max(o.o_orderdate) "
     f"OVER (PARTITION BY c.c_mktsegment ORDER BY c.c_custkey, o.o_orderkey {R}) AS m FROM "
     "customer AS c LEFT JOIN orders AS o ON o.o_custkey = c.c_custkey AND o.o_orderdate < DATE "
     "'1993-01-01' WHERE c.c_custkey < 12 ORDER BY g, ck, ok",
     False),
    ("f34_whole_input",
     "SELECT n_nationkey, n_regionkey, sum(n_nationkey) OVER (ORDER BY n_nationkey) AS s, "
     "min(n_regionkey) OVER (ORDER BY n_nationkey DESC) AS lo FROM nation WHERE n_nationkey < 8 "
     "ORDER BY n_nationkey",
     False),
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


def prefix(con, priority, item, day):
    """The stored DOUBLEs of the channel's orders of `item` up to `day`, and their exact cents."""
    xs, k = con.execute(
        "SELECT list(o_totalprice::DOUBLE), CAST(SUM(o_totalprice) * 100 AS HUGEINT) FROM orders "
        "WHERE o_orderpriority = ? AND o_custkey = ? AND o_orderdate <= ?",
        [priority, item, day]).fetchone()
    xs = [x for x in (xs or []) if x is not None]
    return (math.fsum(xs) if xs else None), k


def check(con, rows, every):
    """Every printed DECIMAL is RN(K / 100) of the exact cents of its prefix; the printed values
    and the filter outcomes (of `every` row of the unfiltered shape) that FLOAT64 running sums
    change. The prices are positive, so a running maximum is the running sum up to the row."""
    differs = 0
    for row in rows:
        item, day, web, store, wc, sc = row
        naive = {}
        for priority, value, cumulative in (("1-URGENT", web, wc), ("2-HIGH", store, sc)):
            x, k = prefix(con, priority, item, day)
            assert (cumulative is None) == (k is None), row
            if k is not None:
                assert decimal.Decimal(k) / 100 == cumulative, (row, k)
                differs += x != float(cumulative)
                if value is not None:
                    assert value == cumulative, row
                    differs += x != float(value)
            naive[priority] = x
    exact = {(r[0], r[1]) for r in rows}
    for item, day, wc, sc in every:
        w, _ = prefix(con, "1-URGENT", item, day)
        s, _ = prefix(con, "2-HIGH", item, day)
        kept = w is not None and s is not None and w > s
        differs += kept != ((item, day) in exact)
    return differs


def main():
    fixture = sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(os.path.abspath(__file__))
    con = duckdb.connect()
    for table in ["nation", "region", "customer", "orders", "part", "supplier"]:
        con.execute(f"CREATE VIEW {table} AS SELECT * FROM read_parquet('{fixture}/{table}/*.parquet')")
    for name, sql, decimals in CASES:
        result = con.execute(sql)
        columns = [d[0] for d in result.description]
        rows = result.fetchall()
        note = ""
        if decimals:
            every = con.execute(
                sql.replace("SELECT * FROM (SELECT item", "SELECT item, d, web_cumulative, "
                            "store_cumulative FROM (SELECT item")
                .replace(" WHERE web_cumulative > store_cumulative", "")).fetchall()
            differs = check(con, rows, every)
            assert differs > 0, (name, differs)
            note = f": FLOAT64 running sums change {differs} printed values or rows"
        table = pretty(columns, rows)
        print(f"    // {name}{note}")
        print(cpp_string(sql, "    {", "     ") + ",")
        print("\n".join(f'     "{line}\\n"' for line in table[:-1]))
        print(f'     "{table[-1]}\\n"}},')


if __name__ == "__main__":
    main()
