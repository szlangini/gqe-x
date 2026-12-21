# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""F27e: the DuckDB 1.5.6 results of `least`, `greatest`, outer and semi joins on computed keys
and SNB bi-15's search (rust/gqe-cli/tests/least_greatest.rs, ExecutesLeastGreatest,
ExecutesComputedKeyLeftJoins and ExecutesWeightedSearches in flight_sql_tpch_test.cpp).

Run: python -I f27e_least_greatest_duckdb.py [FIXTURE_DIR] (default: this directory). Prints the
Rust rows (`|`-joined, NULL as NULL), then the `exact_case` entry (gqe-cli's arrow pretty table)
of every Flight case.

bi-15 runs verbatim over a graph of the nations (its last SELECT aliased `w`): Person_knows_Person, Message and Forum are CTEs
over nation, orders and customer. Its toExplore (`ORDER BY w LIMIT n`) may cut through rows of
equal weight; the script replays the recursion with several total orders of those rows and asserts
that each case's result is the same for all of them and for DuckDB at 1 and 4 threads.
"""

import importlib.util
import os
import re
import sys

import duckdb

HERE = os.path.dirname(os.path.abspath(__file__))
sys.dont_write_bytecode = True
SPEC = importlib.util.spec_from_file_location(
    "f27b", os.path.join(HERE, "f27b_recursive_guard_duckdb.py"))
F27B = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(F27B)
SPEC = importlib.util.spec_from_file_location(
    "f43b", os.path.join(HERE, "f43b_product_rank_duckdb.py"))
F43B = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(F43B)

# rust/gqe-cli/tests/least_greatest.rs: k (i INTEGER, a BIGINT, b BIGINT, s VARCHAR, t VARCHAR,
# d DOUBLE) and m (src BIGINT, dst BIGINT, n BIGINT).
K_ROWS = ("(1, 1, 2, 'x', 'y', 1.5), (2, 5, 3, 'b', 'a', 2.5), (3, 4, 4, 'm', 'm', 0.5), "
          "(4, NULL, 7, NULL, 'q', NULL), (5, 8, NULL, 'r', NULL, 1.0), "
          "(6, NULL, NULL, NULL, NULL, 3.0), (7, 6, 2, 'zz', 'z', 0.0)")
M_ROWS = "(1, 2, 10), (3, 5, 20), (4, 4, 30), (2, 6, 40), (7, 7, 50), (9, 1, 60)"

RUST_CASES = [
    ("two", "SELECT i, least(a, b) AS l, greatest(a, b) AS g, least(s, t) AS ls, greatest(s, t) "
     "AS gs FROM k ORDER BY i"),
    ("three", "SELECT i, least(a, b, i) AS l, greatest(b, i, a) AS g FROM k ORDER BY i"),
    ("left_join", "SELECT k.i, m.n FROM k LEFT JOIN m ON least(k.a, k.b) = m.src AND "
     "greatest(k.a, k.b) = m.dst ORDER BY k.i"),
    ("left_join_sum", "SELECT k.i, m.n FROM k LEFT JOIN m ON k.a + 1 = m.src ORDER BY k.i, m.n"),
    ("right_join", "SELECT k.i, m.n FROM k RIGHT JOIN m ON least(k.a, k.b) = m.src AND "
     "greatest(k.a, k.b) = m.dst ORDER BY m.n"),
    ("semi", "SELECT i FROM k WHERE EXISTS (SELECT 1 FROM m WHERE m.src = least(k.a, k.b)) "
     "ORDER BY i"),
    ("anti", "SELECT i FROM k WHERE NOT EXISTS (SELECT 1 FROM m WHERE m.src = greatest(k.a, k.b)) "
     "ORDER BY i"),
    ("sum_plus_literal", "SELECT b, coalesce(sum(a), 0) + 10 AS s FROM k GROUP BY b ORDER BY "
     "coalesce(sum(a), 0) + 10, b"),
    ("sum_plus_column_plus_literal", "SELECT b, sum(a) + b + 10 AS s FROM k GROUP BY b ORDER BY "
     "sum(a) + b + 10, b"),
    ("computed_keys_schema", "SELECT * FROM (SELECT i, a, b FROM k) AS x LEFT JOIN (SELECT src AS "
     "i, n AS yn FROM m) AS y USING (i) LEFT JOIN m AS z ON least(x.a, x.b) = greatest(z.src, "
     "z.dst) AND z.n > 10 ORDER BY x.i, z.n"),
    ("bi15_weights", "SELECT k.i, 10::DOUBLE PRECISION / (coalesce(x.w, 0) + 10) AS w FROM k LEFT "
     "JOIN (SELECT least(src, dst) AS lo, greatest(src, dst) AS hi, sum(n) AS w FROM m GROUP BY "
     "lo, hi) AS x ON least(k.a, k.b) = x.lo AND greatest(k.a, k.b) = x.hi ORDER BY k.i"),
]

FLIGHT_CASES = [
    ("f27e_least_greatest",
     "SELECT n_nationkey, least(n_nationkey, n_regionkey) AS l, greatest(n_nationkey, "
     "n_regionkey) AS g, least(n_name, r_name) AS ln, greatest(n_name, r_name) AS gn FROM nation "
     "JOIN region ON n_regionkey = r_regionkey ORDER BY n_nationkey"),
    ("f27e_least_join",
     "SELECT n.n_nationkey, x.c FROM nation AS n LEFT JOIN (SELECT least(c_nationkey, "
     "s_nationkey) AS lo, greatest(c_nationkey, s_nationkey) AS hi, count(*) AS c FROM customer "
     "JOIN supplier ON c_custkey = s_suppkey GROUP BY lo, hi) AS x ON least(n.n_nationkey, "
     "n.n_regionkey) = x.lo AND greatest(n.n_nationkey, n.n_regionkey) = x.hi ORDER BY "
     "n.n_nationkey"),
    ("f27e_semi_anti",
     "SELECT n_nationkey, n_name FROM nation WHERE EXISTS (SELECT 1 FROM region WHERE r_regionkey "
     "= least(n_nationkey, n_regionkey)) AND NOT EXISTS (SELECT 1 FROM supplier WHERE s_suppkey = "
     "greatest(n_nationkey, n_regionkey)) ORDER BY n_nationkey"),
]

# The former RejectsComputedKeyLeftJoins cases (F43 r2), with the F43b manifest.
F43B_CASES = [
    ("f27e_f43b_null_products",
     "SELECT n_name, sum(coalesce(p_size * p_retailprice, 0)) AS s, rank() OVER (ORDER BY "
     "sum(coalesce(p_size * p_retailprice, 0)) DESC) AS r FROM nation LEFT JOIN part ON p_partkey "
     "= n_nationkey + 1990 GROUP BY n_name ORDER BY s DESC, n_name"),
    ("f27e_f43b_left_rows",
     "SELECT n_name, p_size FROM nation LEFT JOIN part ON p_partkey = n_nationkey + 1990 ORDER BY "
     "n_name"),
]

# F27e review: computed keys on both sides, a join filter and a USING join whose keys differ in
# type (the analyzer casts one: a computed key); SELECT * shows the written columns only.
SHAPE_CASES = [
    ("f27e_computed_key_shapes",
     "SELECT * FROM (SELECT n_nationkey AS k, n_name FROM nation) AS x LEFT JOIN (SELECT "
     "CAST(r_regionkey AS INTEGER) AS k, r_name FROM region) AS y USING (k) LEFT JOIN (SELECT "
     "s_suppkey, s_nationkey FROM supplier) AS z ON x.k + 1 = z.s_nationkey + 1 AND "
     "z.s_suppkey < 30 ORDER BY k, s_suppkey"),
]

# F27e review (F44 replacement): top-1 LATERAL subqueries ordered by a row-wise DOUBLE, unique per
# customer.
LATERAL_CASES = [
    ("f27e_lateral_double",
     "SELECT count(*) AS n, sum(b.o_orderkey) AS s FROM customer AS c JOIN LATERAL (SELECT "
     "o_orderkey, CAST(o_orderkey AS DOUBLE) / 7 AS x FROM orders AS o WHERE o.o_custkey = "
     "c.c_custkey ORDER BY x DESC LIMIT 1) AS b ON true"),
    ("f27e_lateral_double_left",
     "SELECT count(*) AS n, count(b.o_orderkey) AS m, sum(b.o_orderkey) AS s FROM customer AS "
     "c LEFT JOIN LATERAL (SELECT o_orderkey FROM orders AS o WHERE o.o_custkey = c.c_custkey "
     "AND o.o_orderpriority = '1-URGENT' ORDER BY CAST(o_orderkey AS DOUBLE) / 3 LIMIT 1) AS b"
     " ON true"),
]

# Refused (DuckDB's rows are printed for reference): a computed DOUBLE key of a LEFT and of an anti
# join (gqe-cli), a DOUBLE top-1 order with ties and one that is -0.0 in every row (the engine's
# ordered window).
REFUSED_CASES = [
    ("f27e_double_key_left",
     "SELECT n_nationkey, x.d FROM nation LEFT JOIN (SELECT CAST(r_regionkey AS DOUBLE) * -1.0"
     " AS d FROM region) AS x ON CAST(n_regionkey AS DOUBLE) * -1.0 = x.d ORDER BY n_nationkey"),
    ("f27e_double_key_anti",
     "SELECT n_nationkey FROM nation WHERE NOT EXISTS (SELECT 1 FROM region WHERE "
     "CAST(r_regionkey AS DOUBLE) * -1.0 = CAST(n_regionkey AS DOUBLE) * -1.0) ORDER BY "
     "n_nationkey"),
    ("f27e_lateral_double_ties",
     "SELECT count(*) AS n, sum(b.o_orderkey) AS s FROM customer AS c JOIN LATERAL (SELECT "
     "o_orderkey FROM orders AS o WHERE o.o_custkey = c.c_custkey ORDER BY CAST(o_custkey AS "
     "DOUBLE) / 7 LIMIT 1) AS b ON true"),
    ("f27e_lateral_negative_zero",
     "SELECT count(*) AS n, sum(b.o_orderkey) AS s FROM customer AS c JOIN LATERAL (SELECT "
     "o_orderkey FROM orders AS o WHERE o.o_custkey = c.c_custkey AND o.o_orderkey > "
     "o.o_custkey ORDER BY CAST(o_orderkey - o_orderkey AS DOUBLE) / CAST(o_custkey - "
     "o_orderkey AS DOUBLE), o_orderkey LIMIT 1) AS b ON true"),
]


# SNB bi-15 (verbatim from `mm` on) over the nations: a person is a nation; two nations know
# each other within a region and across a region border of neighbouring keys; an order is a
# message by its customer's nation in the forum of its own key, a reply (unless finished) to the
# message whose key is its customer key.
GRAPH = ("Person_knows_Person (person1id, person2id) AS (SELECT a.n_nationkey, b.n_nationkey FROM "
         "nation AS a JOIN nation AS b ON a.n_regionkey = b.n_regionkey AND a.n_nationkey <> "
         "b.n_nationkey UNION ALL SELECT a.n_nationkey, b.n_nationkey FROM nation AS a JOIN nation "
         "AS b ON b.n_nationkey = a.n_nationkey + 1 AND a.n_regionkey <> b.n_regionkey UNION ALL "
         "SELECT b.n_nationkey, a.n_nationkey FROM nation AS a JOIN nation AS b ON b.n_nationkey = "
         "a.n_nationkey + 1 AND a.n_regionkey <> b.n_regionkey), Forum (id, creationDate) AS "
         "(SELECT o_orderkey, o_orderdate FROM orders), Message (MessageId, CreatorPersonId, "
         "ParentMessageId, containerforumid) AS (SELECT o_orderkey, c_nationkey, CASE WHEN "
         "o_orderstatus = 'F' THEN NULL ELSE o_custkey END, o_orderkey FROM orders JOIN customer "
         "ON o_custkey = c_custkey)")
BI15 = (
    "WITH RECURSIVE " + GRAPH + ", srcs (f) AS (SELECT {src}::BIGINT), dsts (t) AS (SELECT "
    "{dst}::BIGINT), myForums (id) AS (SELECT id FROM Forum AS f WHERE f.creationDate BETWEEN "
    "'{start}'::DATE AND '{end}'::DATE), "
    "mm AS (SELECT least(msg.CreatorPersonId, reply.CreatorPersonId) AS src, "
    "greatest(msg.CreatorPersonId, reply.CreatorPersonId) AS dst, sum(CASE WHEN "
    "msg.ParentMessageId IS NULL THEN 10 ELSE 5 END) AS w FROM Person_knows_Person AS pp, Message "
    "AS msg, Message AS reply WHERE true AND pp.person1id = msg.CreatorPersonId AND pp.person2id "
    "= reply.CreatorPersonId AND reply.ParentMessageId = msg.MessageId AND EXISTS (SELECT * FROM "
    "myForums AS f WHERE f.id = msg.containerforumid) AND EXISTS (SELECT * FROM myForums AS f "
    "WHERE f.id = reply.containerforumid) GROUP BY src, dst), path (src, dst, w) AS (SELECT "
    "pp.person1id, pp.person2id, 10::DOUBLE PRECISION / (coalesce(w, 0) + 10) FROM "
    "Person_knows_Person AS pp LEFT JOIN mm ON least(pp.person1id, pp.person2id) = mm.src AND "
    "greatest(pp.person1id, pp.person2id) = mm.dst), pexists (src, dir) AS ((SELECT f, true FROM "
    "srcs UNION ALL SELECT t, false FROM dsts) UNION (WITH ss (src, dir) AS (SELECT src, dir FROM "
    "pexists), ns (src, dir) AS (SELECT p.dst, ss.dir FROM ss, path AS p WHERE ss.src = p.src), "
    "bb (src, dir) AS (SELECT src, dir FROM ns UNION ALL SELECT src, dir FROM ss), found AS "
    "(SELECT 1 FROM bb AS b1, bb AS b2 WHERE b1.dir AND (NOT b2.dir) AND b1.src = b2.src) SELECT "
    "src, dir FROM ns WHERE NOT EXISTS (SELECT 1 FROM found) UNION ALL SELECT -1, true WHERE "
    "EXISTS (SELECT 1 FROM found))), pathfound (c) AS (SELECT 1 FROM pexists WHERE src = -1 AND "
    "dir), shorts (dir, gsrc, dst, w, dead, iter) AS ((SELECT false, f, f, 0::DOUBLE PRECISION, "
    "false, 0 FROM srcs WHERE EXISTS (SELECT 1 FROM pathfound) UNION ALL SELECT true, t, t, "
    "0::DOUBLE PRECISION, false, 0 FROM dsts WHERE EXISTS (SELECT 1 FROM pathfound)) UNION ALL "
    "(WITH ss AS (SELECT * FROM shorts), toExplore AS (SELECT * FROM ss WHERE dead = false ORDER "
    "BY w LIMIT {limit}), newPoints (dir, gsrc, dst, w, dead) AS (SELECT e.dir, e.gsrc AS gsrc, "
    "p.dst AS dst, e.w + p.w AS w, false AS dead FROM path AS p JOIN toExplore AS e ON (e.dst = "
    "p.src) UNION ALL SELECT dir, gsrc, dst, w, dead OR EXISTS (SELECT * FROM toExplore AS e WHERE "
    "e.dir = o.dir AND e.gsrc = o.gsrc AND e.dst = o.dst) FROM ss AS o), fullTable AS (SELECT "
    "DISTINCT ON (dir, gsrc, dst) dir, gsrc, dst, w, dead FROM newPoints ORDER BY dir, gsrc, dst, "
    "w, dead DESC), found AS (SELECT min(l.w + r.w) AS w FROM fullTable AS l, fullTable AS r WHERE "
    "l.dir = false AND r.dir = true AND l.dst = r.dst) SELECT dir, gsrc, dst, w, dead OR "
    "(coalesce(t.w > (SELECT f.w / 2 FROM found AS f), false)), e.iter + 1 AS iter FROM fullTable "
    "AS t, (SELECT iter FROM toExplore LIMIT 1) AS e)), ss (dir, gsrc, dst, w, iter) AS (SELECT "
    "dir, gsrc, dst, w, iter FROM shorts WHERE iter = (SELECT max(iter) FROM shorts)), results "
    "(f, t, w) AS (SELECT l.gsrc, r.gsrc, min(l.w + r.w) FROM ss AS l, ss AS r WHERE l.dir = "
    "false AND r.dir = true AND l.dst = r.dst GROUP BY l.gsrc, r.gsrc) SELECT coalesce(min(w), -1) "
    "AS w FROM results")


def bi15(src, dst, start, end, limit):
    return BI15.format(src=src, dst=dst, start=start, end=end, limit=limit)


SEARCH_CASES = [
    ("f27e_bi15_long", bi15(7, 21, "1992-01-01", "1998-12-31", 1)),
    ("f27e_bi15_mid", bi15(1, 12, "1994-01-01", "1996-12-31", 1)),
    # Most weights 1.0 (few messages): ties at toExplore's limit in most iterations.
    ("f27e_bi15_ties", bi15(5, 22, "1994-01-01", "1996-12-31", 1)),
    ("f27e_bi15_short", bi15(3, 18, "1992-01-01", "1998-12-31", 2)),
    # No path to a nation outside the graph's keys: -1.
    ("f27e_bi15_none", bi15(0, 99, "1995-01-01", "1996-12-31", 2)),
]

ORDERS = ["w, dir, gsrc, dst, dead, iter",
          "w, dir DESC, gsrc DESC, dst DESC, dead DESC, iter DESC",
          "w, dst DESC, gsrc, dir DESC, dead, iter"]


def split_top(s, start):
    depth = 0
    for i in range(start, len(s)):
        if s[i] == "(":
            depth += 1
        elif s[i] == ")":
            depth -= 1
            if depth == 0:
                return i
    raise ValueError(s[start:start + 40])


def replay(con, sql, order):
    """The result of `sql` with toExplore's ties in `order`, replaying the recursion of shorts."""
    m = sql.index("shorts (dir, gsrc, dst, w, dead, iter) AS (")
    prefix = sql[len("WITH RECURSIVE "):m].rstrip().rstrip(",")
    body_open = m + len("shorts (dir, gsrc, dst, w, dead, iter) AS ")
    body_close = split_top(sql, body_open)
    body = sql[body_open + 1:body_close]
    static_close = split_top(body, 0)
    static = body[1:static_close]
    rest = body[static_close + 1:].strip()
    assert rest.startswith("UNION ALL")
    rest = rest[len("UNION ALL"):].strip()
    term = rest[1:split_top(rest, 0)]
    limit = re.search(r"ORDER BY w LIMIT (\d+)", term)
    term = term.replace(limit.group(0), f"ORDER BY {order} LIMIT {limit.group(1)}")
    con.execute(f"CREATE OR REPLACE TEMP TABLE r0 AS WITH RECURSIVE {prefix} SELECT * FROM "
                f"({static}) AS s(dir, gsrc, dst, w, dead, iter)")
    k, ties = 0, 0
    while con.execute(f"SELECT count(*) FROM r{k}").fetchone()[0] and k < 500:
        cut = con.execute(
            f"WITH live AS (SELECT w, row_number() OVER (ORDER BY {order}) AS rn FROM r{k} WHERE "
            f"dead = false) SELECT count(*) FROM live WHERE rn > {limit.group(1)} AND w = (SELECT "
            f"w FROM live WHERE rn = {limit.group(1)})").fetchone()[0]
        ties += cut > 0
        step = term.replace("SELECT * FROM shorts", f"SELECT * FROM r{k}")
        con.execute(f"CREATE OR REPLACE TEMP TABLE r{k + 1} AS WITH RECURSIVE {prefix} SELECT * "
                    f"FROM ({step}) AS s(dir, gsrc, dst, w, dead, iter)")
        k += 1
    rows = " UNION ALL ".join(f"SELECT * FROM r{i}" for i in range(k + 1))
    tail = sql[body_close + 1:]
    return con.execute(f"WITH RECURSIVE {prefix}, shorts AS ({rows}){tail}").fetchall(), k, ties


def rust_rows():
    con = duckdb.connect()
    con.execute("CREATE TABLE k (i INTEGER, a BIGINT, b BIGINT, s VARCHAR, t VARCHAR, d DOUBLE)")
    con.execute(f"INSERT INTO k VALUES {K_ROWS}")
    con.execute("CREATE TABLE m (src BIGINT, dst BIGINT, n BIGINT)")
    con.execute(f"INSERT INTO m VALUES {M_ROWS}")
    for name, sql in RUST_CASES:
        rows = con.execute(sql).fetchall()
        print(f"// {name}: {sql}")
        print("    " + ", ".join(
            '"' + "|".join("NULL" if v is None else (repr(v) if isinstance(v, float) else str(v))
                           for v in row) + '"' for row in rows))


def entry(con, name, sql, pretty=F27B.pretty):
    result = con.execute(sql)
    columns = [d[0] for d in result.description]
    table = pretty(columns, result.fetchall())
    print(f"    // {name}")
    print(F27B.cpp_string(sql, "    {", "     ") + ",")
    print("\n".join(f'     "{line}\\n"' for line in table[:-1]))
    print(f'     "{table[-1]}\\n"}},')


def main():
    fixture = sys.argv[1] if len(sys.argv) > 1 else HERE
    rust_rows()
    con = duckdb.connect()
    for table in ["nation", "region", "customer", "supplier", "orders", "raw_part"]:
        source = table.removeprefix("raw_")
        con.execute(f"CREATE VIEW {table} AS SELECT * FROM read_parquet('{fixture}/{source}/*.parquet')")
    print("// ExecutesLeastGreatest")
    for name, sql in FLIGHT_CASES:
        entry(con, name, sql)
    print("// ExecutesWeightedSearches")
    for name, sql in SEARCH_CASES:
        expected = con.execute(sql).fetchall()
        for threads in (1, 4):
            con.execute(f"SET threads = {threads}")
            assert con.execute(sql).fetchall() == expected, (name, threads)
        for order in ORDERS:
            rows, iterations, ties = replay(con, sql, order)
            assert rows == expected, (name, order, rows, expected)
        print(f"    // {iterations} iterations, {ties} with toExplore ties at its limit")
        entry(con, name, sql)
    print("// ExecutesComputedKeyJoinShapes")
    for name, sql in SHAPE_CASES:
        entry(con, name, sql)
    print("// ExecutesLateralTopOneOverDoubles")
    for name, sql in LATERAL_CASES:
        entry(con, name, sql)
    print("// Refused (DuckDB rows for reference)")
    for name, sql in REFUSED_CASES:
        print(f"    // {name}: {con.execute(sql).fetchall()[:5]}")
    print("// ExecutesComputedKeyLeftJoins (load_manifest_f43b.json)")
    con.execute("CREATE VIEW part AS SELECT * REPLACE (CAST(p_retailprice AS DECIMAL(7,2)) AS "
                "p_retailprice) FROM raw_part")
    for name, sql in F43B_CASES:
        entry(con, name, sql, F43B.pretty)


if __name__ == "__main__":
    main()
