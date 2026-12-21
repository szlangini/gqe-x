# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""F27b: the DuckDB 1.5.6 results of ExecutesRecursiveSearches in flight_sql_tpch_test.cpp.

Run: python -I f27b_recursive_guard_duckdb.py [FIXTURE_DIR] (default: this directory). Prints the
`exact_case` entry (gqe-cli's arrow pretty table) of every case, as f27_recursive_cte_duckdb.py
does.

The bidirectional shortest-path searches of SNB bi-19 and bi-20, verbatim but over a graph of the
nations: an edge joins two nations of one region and each nation to the next one of another
region. bi-19 weighs an edge with a DOUBLE and takes its sources and destinations from the table;
bi-20 weighs it with a BIGINT, starts at a FROM-less source and runs only if a recursive UNION
(distinct) reachability search finds a destination (`pathExists`, a FROM-less SELECT WHERE EXISTS).
The cases differ in the endpoints and toExplore's LIMIT; one has no path.

The engine plans each DISTINCT ON as F23b's ROW_NUMBER, which raises on a tie in (ON, ORDER BY).
The script checks that no iteration has one: it replays the recursion iteration by iteration with
toExplore in GQE's F27-T order (ORDER BY w and then every column) and counts the groups of equal
(dir, gsrc, dst, w, dead) rows of newPoints. It also checks that DuckDB's own toExplore order
gives the same rows.
"""

import os
import re
import sys

import duckdb

# The edges: (src, dst, w) over nations, DOUBLE (bi-19) or BIGINT (bi-20) weights.
EDGES = ("pq (src, dst, w) AS (SELECT a.n_nationkey, b.n_nationkey, {same} FROM nation AS a JOIN "
         "nation AS b ON a.n_regionkey = b.n_regionkey AND a.n_nationkey <> b.n_nationkey UNION "
         "ALL SELECT a.n_nationkey, b.n_nationkey, {next} FROM nation AS a JOIN nation AS b ON "
         "b.n_nationkey = a.n_nationkey + 1 AND a.n_regionkey <> b.n_regionkey)")
EDGES19 = EDGES.format(same="CAST(a.n_nationkey + b.n_nationkey AS DOUBLE) / 7",
                       next="CAST(b.n_nationkey AS DOUBLE) / 3")
EDGES20 = EDGES.format(same="a.n_nationkey + b.n_nationkey", next="b.n_nationkey + a.n_regionkey")

# SNB bi-19/bi-20's `shorts`, with `pq` for PathQ19/PathQ20.
SHORTS = ("shorts (dir, gsrc, dst, w, dead, iter) AS ((SELECT false, f, f, {zero}, false, 0 FROM "
          "srcs{exists} UNION ALL SELECT true, t, t, {zero}, false, 0 FROM dsts{exists}) UNION ALL "
          "(WITH ss AS (SELECT * FROM shorts), toExplore AS (SELECT * FROM ss WHERE dead = false "
          "ORDER BY w LIMIT {limit}), newPoints (dir, gsrc, dst, w, dead) AS (SELECT e.dir, e.gsrc "
          "AS gsrc, p.dst AS dst, e.w + p.w AS w, false AS dead FROM pq AS p JOIN toExplore AS e "
          "ON (e.dst = p.src) UNION ALL SELECT dir, gsrc, dst, w, dead OR EXISTS (SELECT * FROM "
          "toExplore AS e WHERE e.dir = o.dir AND e.gsrc = o.gsrc AND e.dst = o.dst) FROM ss AS "
          "o), fullTable AS (SELECT DISTINCT ON (dir, gsrc, dst) dir, gsrc, dst, w, dead FROM "
          "newPoints ORDER BY dir, gsrc, dst, w, dead DESC), found AS (SELECT min(l.w + r.w) AS w "
          "FROM fullTable AS l, fullTable AS r WHERE l.dir = false AND r.dir = true AND l.dst = "
          "r.dst) SELECT dir, gsrc, dst, w, dead OR (coalesce(t.w > (SELECT f.w / 2 FROM found AS "
          "f), false)), e.iter + 1 AS iter FROM fullTable AS t, (SELECT iter FROM toExplore LIMIT "
          "1) AS e))")
RESULTS = ("ss (dir, gsrc, dst, w, iter) AS (SELECT dir, gsrc, dst, w, iter FROM shorts WHERE iter "
           "= (SELECT max(iter) FROM shorts)), results (f, t, w) AS (SELECT l.gsrc, r.gsrc, "
           "min(l.w + r.w) FROM ss AS l, ss AS r WHERE l.dir = false AND r.dir = true AND l.dst = "
           "r.dst GROUP BY l.gsrc, r.gsrc)")


def bi19(sources, destinations, limit):
    return (f"WITH RECURSIVE {EDGES19}, srcs (f) AS (SELECT n_nationkey FROM nation WHERE "
            f"{sources}), dsts (t) AS (SELECT n_nationkey FROM nation WHERE {destinations}), "
            + SHORTS.format(zero="0::DOUBLE PRECISION", exists="", limit=limit)
            + f", {RESULTS} SELECT * FROM results WHERE w = (SELECT min(w) FROM results) ORDER BY "
            "f, t")


def bi20(source, destinations, limit):
    exists = " WHERE EXISTS (SELECT 1 FROM pathExists)"
    return (f"WITH RECURSIVE {EDGES20}, srcs (f) AS (SELECT {source}::BIGINT), dsts (t) AS (SELECT "
            f"n_nationkey FROM nation WHERE {destinations}), anyPath (pos) AS (SELECT f FROM srcs "
            "UNION (WITH ss AS (SELECT pos FROM anyPath) SELECT dst FROM ss, pq WHERE pos = src AND "
            "NOT EXISTS (SELECT 1 FROM ss, dsts WHERE ss.pos = dsts.t))), pathExists AS (SELECT 1 "
            "WHERE EXISTS (SELECT 1 FROM anyPath AS ss, dsts WHERE ss.pos = dsts.t)), "
            + SHORTS.format(zero="0", exists=exists, limit=limit)
            + f", {RESULTS} SELECT t, w FROM results WHERE w = (SELECT min(w) FROM results) ORDER "
            "BY t LIMIT 20")


CASES = [
    ("f27b_bi19_one_pair", bi19("n_nationkey = 0", "n_nationkey = 24", 3)),
    ("f27b_bi19_region", bi19("n_regionkey = 1", "n_nationkey IN (12, 20)", 4)),
    ("f27b_bi20_region", bi20(0, "n_regionkey = 3", 3)),
    ("f27b_bi20_two", bi20(7, "n_nationkey IN (2, 21)", 1000)),
    ("f27b_bi20_same", bi20(5, "n_nationkey = 5", 2)),
    ("f27b_bi20_no_path", bi20(3, "n_nationkey > 30", 1000)),
]


def closing(s, start):
    """The index of the parenthesis that closes the one at s[start]."""
    depth = 0
    for i in range(start, len(s)):
        depth += {"(": 1, ")": -1}.get(s[i], 0)
        if depth == 0 and s[i] == ")":
            return i
    raise ValueError(s[start:start + 40])


def top_level(prefix):
    """The CTE definitions of a WITH list (split at top-level commas)."""
    pieces, depth, current = [], 0, ""
    for ch in prefix:
        depth += {"(": 1, ")": -1}.get(ch, 0)
        if ch == "," and depth == 0:
            pieces.append(current)
            current = ""
        else:
            current += ch
    return pieces + [current]


def ties(con, sql):
    """Per iteration of `shorts`, the groups of equal newPoints rows, toExplore in F27-T order."""
    total = re.sub(r"ORDER BY w LIMIT (\d+)", r"ORDER BY w, dir, gsrc, dst, dead, iter LIMIT \1",
                   sql)
    start = total.index("shorts (dir, gsrc, dst, w, dead, iter) AS (")
    body_open = start + len("shorts (dir, gsrc, dst, w, dead, iter) AS ")
    body = total[body_open + 1:closing(total, body_open)]
    static = body[1:closing(body, 0)]
    rest = body[closing(body, 0) + 1:].strip()
    assert rest.startswith("UNION ALL")
    rest = rest[len("UNION ALL"):].strip()
    term = rest[1:closing(rest, 0)]
    prefix = total[len("WITH RECURSIVE "):start].rstrip().rstrip(",")
    for piece in top_level(prefix):
        name = re.match(r"\s*(\w+)", piece).group(1)
        con.execute(f"CREATE OR REPLACE TEMP TABLE {name} AS WITH RECURSIVE {prefix} SELECT * FROM "
                    f"{name}")
    con.execute(f"CREATE OR REPLACE TEMP TABLE w0 AS SELECT * FROM ({static}) AS s(dir, gsrc, "
                "dst, w, dead, iter)")
    groups, k = [], 0
    while con.execute(f"SELECT count(*) FROM w{k}").fetchone()[0] > 0:
        assert k < 100
        step = term.replace("SELECT * FROM shorts", f"SELECT * FROM w{k}")
        head = step[:step.index("fullTable AS")].rstrip().rstrip(",")
        groups.append(con.execute(
            f"{head} SELECT count(*) FROM (SELECT 1 FROM newPoints GROUP BY dir, gsrc, dst, w, dead "
            "HAVING count(*) > 1)").fetchone()[0])
        con.execute(f"CREATE OR REPLACE TEMP TABLE w{k + 1} AS SELECT * FROM ({step}) AS s(dir, "
                    "gsrc, dst, w, dead, iter)")
        k += 1
    return groups, con.execute(total).fetchall()


def text(v):
    """arrow-rs's display of a value; NULL prints as an empty cell."""
    if v is None:
        return ""
    if isinstance(v, bool):
        return "true" if v else "false"
    return str(v)


def pretty(columns, rows):
    """gqe-cli's result banner and arrow pretty table (only the banner without rows)."""
    if not rows:
        return [f"Results (0 rows):"]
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
        groups, total_rows = ties(con, sql)
        assert not any(groups), (name, groups)
        assert total_rows == rows, (name, total_rows, rows)
        table = pretty(columns, rows)
        print(f"    // {name}")
        print(cpp_string(sql, "    {", "     ") + ",")
        for line in table[:-1]:
            print(f'     "{line}\\n"')
        print(f'     "{table[-1]}\\n"}},')


if __name__ == "__main__":
    main()
