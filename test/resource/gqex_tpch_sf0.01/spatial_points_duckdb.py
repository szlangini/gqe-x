# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Spatial S0/S1: the point tables of the Flight SQL tests and the DuckDB 1.5.6 results of the
spatial tests (spatial extension 04270fe).

Run: python -I spatial_points_duckdb.py [FIXTURE_DIR] [--write]. With --write it writes the tables
`gqex_spatial_points` (three parquet files: several partitions) and `gqex_spatial_line` (one
LINESTRING) and `load_manifest_spatial.json` (the fixture's manifest plus both tables, whose `g`
is a DuckDB BLOB loaded as its text by rule L3). It prints, from DuckDB over the same values:
- the `exact_case` entries of ExecutesSpatialPointFunctions in flight_sql_tpch_test.cpp;
- the rows of rust/gqe-cli/tests/spatial_points.rs;
- the DuckDB samples of test/executor/spatial_points_test.cpp (bit patterns).

The loader stores a BLOB as its DuckDB VARCHAR text (rule L3: `CAST(g AS VARCHAR)`), so the tables
hold that text; DuckDB reads them back with `CAST(g AS BLOB)`. The script checks that DuckDB's
distances are the IEEE `sqrt(dx * dx + dy * dy)` without fused multiply-add on every row, and that
a fused multiply-add would change some printed distances (the sample tells the two apart).
"""

import json
import math
import os
import struct
import sys
from fractions import Fraction

import duckdb

CENTER = (-111.7610, 34.8697)  # SpatialBench q01: POINT (-111.7610 34.8697)
NAN = 0x7FF8000000000000


def le(x, y):
    """Little-endian 2D POINT WKB of two doubles or raw 64-bit patterns."""
    bits = lambda v: v if isinstance(v, int) else struct.unpack("<Q", struct.pack("<d", v))[0]
    return b"\x01" + struct.pack("<I", 1) + struct.pack("<QQ", bits(x), bits(y))


def be(x, y):
    bits = lambda v: v if isinstance(v, int) else struct.unpack("<Q", struct.pack("<d", v))[0]
    return b"\x00" + struct.pack(">I", 1) + struct.pack(">QQ", bits(x), bits(y))


def with_low_bytes(value, low):
    """`value` with its lowest bytes (little endian) replaced by `low`."""
    raw = bytearray(struct.pack("<d", value))
    raw[: len(low)] = low
    return struct.unpack("<d", bytes(raw))[0]


def splitmix64(state):
    while True:
        state = (state + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
        z = state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
        yield z ^ (z >> 31)


def points():
    """(k, WKB or None): the center, near and far points of both byte orders, POINT EMPTY of
    both orders and another NaN payload, NULL, a point whose WKB has the bytes `"`, `'` and `\\`
    (escaped by rule L3), 32 seeded points with full 53-bit significands around the center, and a
    point with one NaN coordinate (k = 42, not printed by the Flight cases)."""
    rows = [
        (1, le(*CENTER)),
        (2, le(-111.75, 34.87)),
        (3, be(-111.9, 34.6)),
        (4, le(-112.3, 34.8697)),
        (5, le(NAN, NAN)),
        (6, None),
        (7, le(with_low_bytes(-111.661, b'"\'\\'), with_low_bytes(34.9697, b"\\'\""))),
        (8, be(NAN, NAN)),
        (9, le(0x7FF0000000000001, 0xFFF8000000000000)),
    ]
    rng = splitmix64(2026)
    for k in range(10, 42):
        u = (next(rng) >> 11) / 2.0**53
        v = (next(rng) >> 11) / 2.0**53
        point = (CENTER[0] + (u * 1.2 - 0.6), CENTER[1] + (v * 1.2 - 0.6))
        rows.append((k, le(*point) if k % 3 else be(*point)))
    # Not POINT EMPTY: one NaN coordinate (ST_X NaN, ST_Distance +infinity, not within).
    rows.append((42, le(NAN, 1.0)))
    return rows


def blob_text(b):
    """DuckDB's VARCHAR of a BLOB (rule L3)."""
    out = []
    for c in b:
        out.append(chr(c) if 0x20 <= c <= 0x7E and c not in (0x22, 0x27, 0x5C) else f"\\x{c:02X}")
    return "".join(out)


def text(v):
    """arrow-rs's display of a value (gqe-cli's table); NULL prints as an empty cell. Every
    printed DOUBLE is 0.0 or between 1e-3 and 1e4, where arrow-rs and Python print alike."""
    if v is None:
        return ""
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, float):
        assert v == 0.0 or 1e-3 <= abs(v) < 1e4, v
        return repr(v)
    return str(v)


def pretty(columns, rows):
    if not rows:
        # gqe-cli receives no record batch for an empty result, so arrow's pretty format has no
        # columns (as printed by build-087).
        return ["Results (0 rows):", "++", "++", "++"]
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


Q = "POINT (-111.7610 34.8697)"
FLIGHT = [
    ("q01 shape: ST_X, ST_Y, ST_Distance, ST_DWithin filter, ORDER BY distance",
     "SELECT k, ST_X(ST_GeomFromWKB(g)) AS lon, ST_Y(ST_GeomFromWKB(g)) AS lat, "
     f"ST_Distance(ST_GeomFromWKB(g), ST_GeomFromText('{Q}')) AS d FROM gqex_spatial_points "
     f"WHERE ST_DWithin(ST_GeomFromWKB(g), ST_GeomFromText('{Q}'), 0.45) ORDER BY d, k"),
    ("every row (NULL, POINT EMPTY of both orders, NaN payloads), the constant first",
     "SELECT k, ST_X(ST_GeomFromWKB(g)) AS x, ST_Y(ST_GeomFromWKB(g)) AS y, "
     "ST_Distance(ST_GeomFromText('POINT (0 0)'), ST_GeomFromWKB(g)) AS d0, "
     f"ST_DWithin(ST_GeomFromText('{Q}'), ST_GeomFromWKB(g), 0.45) AS w FROM gqex_spatial_points "
     "WHERE k <= 41 ORDER BY k"),
    ("POINT EMPTY constant: distance 0.0, never within",
     "SELECT k, ST_Distance(ST_GeomFromWKB(g), ST_GeomFromText('POINT EMPTY')) AS d, "
     "ST_DWithin(ST_GeomFromWKB(g), ST_GeomFromText('POINT EMPTY'), 1.5) AS w FROM "
     "gqex_spatial_points WHERE k <= 9 ORDER BY k"),
    ("COUNT(*) under the q01 filter",
     "SELECT count(*) AS c FROM gqex_spatial_points WHERE ST_DWithin(ST_GeomFromWKB(g), "
     f"ST_GeomFromText('{Q}'), 0.45)"),
    ("empty input",
     "SELECT k, ST_X(ST_GeomFromWKB(g)) AS x, ST_Distance(ST_GeomFromWKB(g), "
     f"ST_GeomFromText('{Q}')) AS d FROM gqex_spatial_points WHERE k < 0 ORDER BY k"),
    ("a projected geometry (ST_GeomFromWKB alone) under a CTE",
     "WITH p AS (SELECT k, ST_GeomFromWKB(g) AS geom FROM gqex_spatial_points WHERE k > 1) "
     f"SELECT k, ST_X(geom) AS x, ST_Distance(geom, ST_GeomFromText('{Q}')) AS d FROM p WHERE "
     "k <= 12 ORDER BY k"),
    ("the geometry string through a join",
     "SELECT n_name, ST_Y(ST_GeomFromWKB(g)) AS y FROM gqex_spatial_points JOIN nation ON "
     "n_nationkey = k WHERE k BETWEEN 1 AND 4 ORDER BY n_name"),
]


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    fixture = args[0] if args else os.path.dirname(os.path.abspath(__file__))
    con = duckdb.connect()
    con.execute("SET memory_limit = '2GB'")
    con.execute("LOAD spatial")
    con.execute("CREATE TABLE gqex_spatial_points (k BIGINT NOT NULL, g BLOB)")
    con.executemany("INSERT INTO gqex_spatial_points VALUES (?, ?)", points())
    line = b"\x01" + struct.pack("<II", 2, 2) + struct.pack("<4d", 0.0, 0.0, 1.0, 1.0)
    con.execute("CREATE TABLE gqex_spatial_line (k BIGINT NOT NULL, g BLOB)")
    con.execute("INSERT INTO gqex_spatial_line VALUES (1, ?)", [line])
    con.execute(f"CREATE VIEW nation AS SELECT * FROM read_parquet('{fixture}/nation/*.parquet')")

    # Rule L3 round trip, and the NaN/escape rows are what they claim.
    for k, wkb in points():
        if wkb is None:
            continue
        got = con.execute("SELECT CAST(g AS VARCHAR), CAST(CAST(g AS VARCHAR) AS BLOB) = g FROM "
                          "gqex_spatial_points WHERE k = ?", [k]).fetchone()
        assert got == (blob_text(wkb), True), (k, got)
    assert "\\x22\\x27\\x5C" in blob_text(dict(points())[7])

    # DuckDB's distances are the IEEE formula without FMA; FMA changes some of them.
    rows = con.execute(f"SELECT k, ST_X(ST_GeomFromWKB(g)), ST_Y(ST_GeomFromWKB(g)), "
                       f"ST_Distance(ST_GeomFromWKB(g), ST_GeomFromText('{Q}')) FROM "
                       f"gqex_spatial_points WHERE ST_X(ST_GeomFromWKB(g)) IS NOT NULL AND k <> 42 "
                       f"ORDER BY k").fetchall()

    def fma(a, b, c):
        exact = Fraction(a) * Fraction(b) + Fraction(c)
        return float(exact)  # correctly rounded

    changed = 0
    for k, x, y, d in rows:
        dx, dy = x - CENTER[0], y - CENTER[1]
        assert math.sqrt(dx * dx + dy * dy) == d, k
        fused = {math.sqrt(fma(dx, dx, dy * dy)), math.sqrt(fma(dy, dy, dx * dx))}
        changed += any(f != d for f in fused)
    assert changed > 0, changed
    print(f"// {len(rows)} distances: IEEE without FMA; FMA would change {changed}")

    if "--write" in sys.argv:
        for name, parts in (("gqex_spatial_points", 3), ("gqex_spatial_line", 1)):
            os.makedirs(os.path.join(fixture, name), exist_ok=True)
            for part in range(parts):
                path = os.path.join(fixture, name, f"{name}_{part}.parquet")
                con.execute(f"COPY (SELECT k, CAST(g AS VARCHAR) AS g FROM {name} WHERE k % "
                            f"{parts} = {part} ORDER BY k) TO '{path}' (FORMAT parquet, "
                            f"COMPRESSION zstd)")
        with open(os.path.join(fixture, "load_manifest.json")) as f:
            manifest = json.load(f)
        manifest["family"] = "gqex_tpch_sf0.01_spatial"
        for name in ("gqex_spatial_points", "gqex_spatial_line"):
            manifest["tables"].append({"gqe_name": name, "duckdb_ident": name, "columns": [
                {"name": "k", "source_name": "k", "duckdb_type": "BIGINT", "gqe_type": "BIGINT",
                 "export_expr": '"k"', "rule": None},
                {"name": "g", "source_name": "g", "duckdb_type": "BLOB", "gqe_type": "VARCHAR",
                 "export_expr": 'CAST("g" AS VARCHAR)', "rule": "L3"}]})
        with open(os.path.join(fixture, "load_manifest_spatial.json"), "w") as f:
            json.dump(manifest, f, indent=1)
            f.write("\n")

    print("// Flight: ExecutesSpatialPointFunctions")
    for comment, sql in FLIGHT:
        result = con.execute(sql)
        columns = [d[0] for d in result.description]
        table = pretty(columns, result.fetchall())
        print(f"    // {comment}")
        print(cpp_string(sql, "    {", "     ") + ",")
        print("\n".join(f'     "{t}\\n"' for t in table[:-1]))
        print(f'     "{table[-1]}\\n"}},')
    for sql in ["SELECT ST_X(ST_GeomFromWKB(g)) FROM gqex_spatial_line",
                "SELECT ST_Distance(ST_GeomFromWKB(g), ST_GeomFromText('POINT (0 0)')) FROM "
                "gqex_spatial_line"]:
        try:
            print(f"// DuckDB: {sql} -> {con.execute(sql).fetchall()}")
        except duckdb.Error as e:
            print(f"// DuckDB: {sql} -> {type(e).__name__}: {str(e).splitlines()[0]}")

    print("// Rust: tests/spatial_points.rs")
    for name, sql in [
        ("Q01", "SELECT t.t_tripkey, ST_X(ST_GeomFromWKB(t.t_pickuploc)) AS pickup_lon, "
                "ST_Y(ST_GeomFromWKB(t.t_pickuploc)) AS pickup_lat, t.t_pickuptime, "
                f"ST_Distance(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromText('{Q}')) AS "
                "distance_to_center FROM trip t WHERE ST_DWithin(ST_GeomFromWKB(t.t_pickuploc), "
                f"ST_GeomFromText('{Q}'), 0.45) ORDER BY distance_to_center ASC, t.t_tripkey ASC"),
        ("ALL", "SELECT t_tripkey, ST_X(ST_GeomFromWKB(t_pickuploc)) AS x, "
                "ST_Y(ST_GeomFromWKB(t_pickuploc)) AS y, ST_Distance(ST_GeomFromWKB(t_pickuploc), "
                f"ST_GeomFromText('{Q}')) AS d, ST_DWithin(ST_GeomFromText('{Q}'), "
                "ST_GeomFromWKB(t_pickuploc), 0.45) AS w FROM trip ORDER BY t_tripkey"),
    ]:
        con.execute("CREATE OR REPLACE VIEW trip AS SELECT k AS t_tripkey, g AS t_pickuploc, "
                    "k * 1000 AS t_pickuptime FROM gqex_spatial_points")
        rows = con.execute(sql).fetchall()
        print(f"// {name}: {sql}")
        for row in rows:
            cells = []
            for v in row:
                if v is None:
                    cells.append('"NULL"')
                elif isinstance(v, float) and math.isnan(v):
                    cells.append('"NaN"')
                elif isinstance(v, float) and math.isinf(v):
                    cells.append('"inf"' if v > 0 else '"-inf"')
                elif isinstance(v, bool):
                    cells.append('"true"' if v else '"false"')
                else:
                    cells.append(f'"{v!r}"' if isinstance(v, float) else f'"{v}"')
            print("    &[" + ", ".join(cells) + "],")

    print("// C++: test/executor/spatial_points_test.cpp (k, x bits, y bits, ST_Distance to the "
          "q01 center bits, ST_DWithin 0.45; DuckDB)")
    rows = con.execute(
        f"SELECT k, ST_X(ST_GeomFromWKB(g)), ST_Y(ST_GeomFromWKB(g)), ST_Distance("
        f"ST_GeomFromWKB(g), ST_GeomFromText('{Q}')), ST_DWithin(ST_GeomFromWKB(g), "
        f"ST_GeomFromText('{Q}'), 0.45) FROM gqex_spatial_points WHERE ST_X(ST_GeomFromWKB(g)) IS "
        f"NOT NULL ORDER BY k").fetchall()
    bits = lambda v: "0x%016XULL" % struct.unpack("<Q", struct.pack("<d", v))[0]
    for k, x, y, d, w in rows:
        print(f"  {{{k}, {bits(x)}, {bits(y)}, {bits(d)}, {'true' if w else 'false'}}},")


if __name__ == "__main__":
    main()
