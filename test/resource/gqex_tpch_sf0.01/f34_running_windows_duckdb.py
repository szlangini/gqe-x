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
of each prefix) would change, and, separately, the rows whose filter outcome it would change (the
orders data has no exact tie: 0 rows). The r2 cases (Codex review-f34-r1) run the shape over part
prices, whose running sums tie exactly for Brand#51 at size 9: FLOAT64 sums (sequential, computed
by the script) change the membership of that row for >, >= and =, and the COUNT(*) over every
brand. The COUNT(*) case runs the shape over every customer (full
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


# (name, SQL, kind): "q46" checks the printed running sums of the orders channels; "membership"
# requires that FLOAT64 sums change the rows; None checks nothing more.
CASES = [
    ("f34_q46_orders", q46("*", " AND o_custkey < 20", " ORDER BY item, d"), "q46"),
    ("f34_q46_count", q46("count(*) AS c", "", ""), None),
    ("f34_integer_running",
     "SELECT c.c_mktsegment AS g, c.c_custkey AS ck, o.o_orderkey AS ok, sum(o.o_orderkey) OVER "
     "(PARTITION BY c.c_mktsegment ORDER BY c.c_custkey, o.o_orderkey) AS s, max(o.o_orderdate) "
     f"OVER (PARTITION BY c.c_mktsegment ORDER BY c.c_custkey, o.o_orderkey {R}) AS m FROM "
     "customer AS c LEFT JOIN orders AS o ON o.o_custkey = c.c_custkey AND o.o_orderdate < DATE "
     "'1993-01-01' WHERE c.c_custkey < 12 ORDER BY g, ck, ok",
     None),
    ("f34_whole_input",
     "SELECT n_nationkey, n_regionkey, sum(n_nationkey) OVER (ORDER BY n_nationkey) AS s, "
     "min(n_regionkey) OVER (ORDER BY n_nationkey DESC) AS lo FROM nation WHERE n_nationkey < 8 "
     "ORDER BY n_nationkey",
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


def prefix(con, priority, item, day):
    """The stored DOUBLEs of the channel's orders of `item` up to `day`, and their exact cents."""
    xs, k = con.execute(
        "SELECT list(o_totalprice::DOUBLE), CAST(SUM(o_totalprice) * 100 AS HUGEINT) FROM orders "
        "WHERE o_orderpriority = ? AND o_custkey = ? AND o_orderdate <= ?",
        [priority, item, day]).fetchone()
    xs = [x for x in (xs or []) if x is not None]
    return (math.fsum(xs) if xs else None), k


def check(con, rows, every):
    """Every printed DECIMAL is RN(K / 100) of the exact cents of its prefix. Returns, separately,
    the printed values that FLOAT64 running sums change and the filter outcomes (of `every` row of
    the unfiltered shape) that they change. The prices are positive, so a running maximum is the
    running sum up to the row."""
    display = 0
    for row in rows:
        item, day, web, store, wc, sc = row
        for priority, value, cumulative in (("1-URGENT", web, wc), ("2-HIGH", store, sc)):
            x, k = prefix(con, priority, item, day)
            assert (cumulative is None) == (k is None), row
            if k is not None:
                assert decimal.Decimal(k) / 100 == cumulative, (row, k)
                display += x != float(cumulative)
                if value is not None:
                    assert value == cumulative, row
                    display += x != float(value)
    exact = {(r[0], r[1]) for r in rows}
    membership = 0
    for item, day, wc, sc in every:
        w, _ = prefix(con, "1-URGENT", item, day)
        s, _ = prefix(con, "2-HIGH", item, day)
        kept = w is not None and s is not None and w > s
        membership += kept != ((item, day) in exact)
    return display, membership


R2_CHANNEL = ("{name} AS (SELECT p_brand AS item, p_size AS d, sum(sum(p_retailprice)) OVER "
              "(PARTITION BY p_brand ORDER BY p_size " + R + ") AS cume FROM part WHERE "
              "p_container IN ({containers}){where} GROUP BY p_brand, p_size)")
CANS = "'SM CAN', 'LG CAN', 'MED CAN', 'JUMBO CAN', 'WRAP CAN'"
JARS = "'SM JAR', 'LG JAR', 'MED JAR', 'JUMBO JAR', 'WRAP JAR'"


def r2_shape(select, where, condition, order):
    """query_46's shape over part (r2, Codex review-f34-r1): CAN and JAR parts summed per (brand,
    size), running sums per brand ordered by size. Brand#51's running sums tie at size 9 (exact
    4386.68 each); sequential FLOAT64 sums give 4386.68 and 4386.679999999999."""
    web = R2_CHANNEL.format(name="web_v1", containers=CANS, where=where)
    store = R2_CHANNEL.format(name="store_v1", containers=JARS, where=where)
    return (f"WITH {web}, {store} SELECT {select} FROM (SELECT item, d, web_sales, store_sales, "
            f"max(web_sales) OVER (PARTITION BY item ORDER BY d {R}) AS web_cumulative, "
            f"max(store_sales) OVER (PARTITION BY item ORDER BY d {R}) AS store_cumulative FROM "
            f"(SELECT CASE WHEN web.item IS NOT NULL THEN web.item ELSE store.item END AS item, "
            f"CASE WHEN web.d IS NOT NULL THEN web.d ELSE store.d END AS d, web.cume AS web_sales, "
            f"store.cume AS store_sales FROM web_v1 AS web FULL JOIN store_v1 AS store ON "
            f"(web.item = store.item AND web.d = store.d)) AS x) AS y WHERE {condition}{order}")


# r2 (Codex review-f34-r1): the exact tie of Brand#51 at size 9 decides the membership for >, >=
# and = (FLOAT64 sums would keep it for > and drop it for >= and =); the COUNT(*) case over every
# brand (full fetch).
CASES += [
    ("f34_r2_greater", r2_shape("*", " AND p_brand = 'Brand#51'",
                                "web_cumulative > store_cumulative", " ORDER BY item, d"),
     ("Brand#51", "web_cumulative > store_cumulative", lambda w, s: w > s)),
    ("f34_r2_at_least", r2_shape("*", " AND p_brand = 'Brand#51'",
                                 "store_cumulative >= web_cumulative", " ORDER BY item, d"),
     ("Brand#51", "store_cumulative >= web_cumulative", lambda w, s: s >= w)),
    ("f34_r2_equal", r2_shape("*", " AND p_brand = 'Brand#51'",
                              "web_cumulative = store_cumulative", " ORDER BY item, d"),
     ("Brand#51", "web_cumulative = store_cumulative", lambda w, s: w == s)),
    ("f34_r2_greater_count", r2_shape("count(*) AS c", "", "web_cumulative > store_cumulative", ""),
     (None, "web_cumulative > store_cumulative", lambda w, s: w > s)),
]


def float_rows(con, brand, condition):
    """The (item, d) rows that the r2 shape keeps when every sum and comparison is FLOAT64: the
    stored DOUBLEs summed sequentially in p_partkey order per (brand, size), then in size order per
    brand (computed here: DuckDB's DOUBLE window sums have no defined order)."""
    parts = con.execute("SELECT p_partkey, p_brand, p_size, p_container, p_retailprice::DOUBLE "
                        "FROM part ORDER BY p_partkey").fetchall()
    cans = {c.strip("'") for c in CANS.split(", ")}
    jars = {c.strip("'") for c in JARS.split(", ")}

    def channel(containers):
        groups = {}
        for _, b, size, container, price in parts:
            if container in containers and (brand is None or b == brand):
                groups[(b, size)] = groups.get((b, size), 0.0) + price
        running, total = {}, {}
        for b, size in sorted(groups):
            total[b] = total.get(b, 0.0) + groups[(b, size)]
            running[(b, size)] = total[b]
        return running

    web, store = channel(cans), channel(jars)
    kept, wc, sc = set(), {}, {}
    for b, size in sorted(set(web) | set(store)):
        if (b, size) in web:
            wc[b] = max(wc.get(b, web[(b, size)]), web[(b, size)])
        if (b, size) in store:
            sc[b] = max(sc.get(b, store[(b, size)]), store[(b, size)])
        if b in wc and b in sc and condition(wc[b], sc[b]):
            kept.add((b, size))
    return kept


def main():
    fixture = sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(os.path.abspath(__file__))
    con = duckdb.connect()
    for table in ["nation", "region", "customer", "orders", "part", "supplier"]:
        con.execute(f"CREATE VIEW {table} AS SELECT * FROM read_parquet('{fixture}/{table}/*.parquet')")
    for name, sql, kind in CASES:
        result = con.execute(sql)
        columns = [d[0] for d in result.description]
        rows = result.fetchall()
        note = ""
        if kind == "q46":
            every = con.execute(
                sql.replace("SELECT * FROM (SELECT item", "SELECT item, d, web_cumulative, "
                            "store_cumulative FROM (SELECT item")
                .replace(" WHERE web_cumulative > store_cumulative", "")).fetchall()
            display, membership = check(con, rows, every)
            assert display + membership > 0, (name, display, membership)
            note = (f": FLOAT64 running sums change {display} printed values and the membership "
                    f"of {membership} rows")
        elif kind is not None:
            brand, condition, keep = kind
            exact = {(r[0], r[1]) for r in con.execute(
                r2_shape("item, d", "" if brand is None else f" AND p_brand = '{brand}'",
                         condition, "")).fetchall()}
            membership = len(exact ^ float_rows(con, brand, keep))
            assert membership > 0, (name, membership)
            note = f": FLOAT64 running sums change the membership of {membership} rows"
        table = pretty(columns, rows)
        print(f"    // {name}{note}")
        print(cpp_string(sql, "    {", "     ") + ",")
        print("\n".join(f'     "{line}\\n"' for line in table[:-1]))
        print(f'     "{table[-1]}\\n"}},')


if __name__ == "__main__":
    main()
