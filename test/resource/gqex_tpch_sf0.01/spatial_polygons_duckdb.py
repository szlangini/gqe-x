# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Spatial S2: the point-in-polygon tables of the Flight SQL tests and the DuckDB 1.5.6 results
(spatial extension 04270fe, GEOS 3.14.1) of ST_Within and ST_Intersects of a point and a polygon.

Run after spatial_points_duckdb.py: python -I spatial_polygons_duckdb.py [FIXTURE_DIR] [--write].
With --write it writes the tables `trip` (t_tripkey, t_tip, t_pickuploc; two parquet files),
`zone` (z_zonekey, z_name, z_boundary) and `gqex_spatial_badzone` (k, g: values GQE refuses) and
adds them to `load_manifest_spatial.json` (each geometry a DuckDB BLOB loaded as its text by rule
L3). It prints, from DuckDB over the same values:
- the `exact_case` entries of ExecutesSpatialPolygonPredicates in flight_sql_tpch_test.cpp, the
  first two SpatialBench q02 and q04 verbatim;
- the rows of rust/gqe-cli/tests/spatial_polygons.rs;
- the DuckDB samples of test/executor/spatial_polygons_test.cpp.

DuckDB evaluates both predicates with GEOS (geos_module.cpp: `ST_Within` is
`AsymmetricPreparedBinaryFunction`, `ST_Intersects` `SymmetricPreparedBinaryFunction`; without a
constant operand both call GEOSWithin_r / GEOSIntersects_r). For a point and a polygon GEOS 3.14.1
locates the point with `SimplePointInAreaLocator` (RelateNG, not prepared): the envelope, then per
polygon the shell and the holes with `RayCrossingCounter` and `CGAlgorithmsDD::orientationIndex`
(a floating-point filter, then double-double arithmetic); `Geometry::intersects` first answers a
rectangle POLYGON by its envelope. This script holds a port of exactly that (`geos_*` below) and
checks that it agrees with DuckDB on every (trip, zone) pair; the fixture has points where the
double-double sign differs from the plain double determinant (`dd_points`), so a port that skips
the filter or the double-double arithmetic fails here. All arithmetic is IEEE double precision
without fused multiply-add (Python floats; DuckDB's x86-64 GEOS).
"""

import json
import math
import os
import struct
import sys
import textwrap
from fractions import Fraction

import duckdb

EXTERIOR, BOUNDARY, INTERIOR = "E", "B", "I"
SPLIT = 134217729.0  # GEOS DD::SPLIT, 2^27 + 1


def dd_add(ahi, alo, yhi, ylo):
    """GEOS DD::selfAdd(yhi, ylo) of (ahi, alo)."""
    S = ahi + yhi
    T = alo + ylo
    e = S - ahi
    f = T - alo
    s = S - e
    t = T - f
    s = (yhi - e) + (ahi - s)
    t = (ylo - f) + (alo - t)
    e = s + T
    H = S + e
    h = e + (S - H)
    e = t + h
    zhi = H + e
    return zhi, e + (H - zhi)


def dd_mul(ahi, alo, yhi, ylo):
    """GEOS DD::selfMultiply(yhi, ylo) of (ahi, alo)."""
    C = SPLIT * ahi
    hx = C - ahi
    c = SPLIT * yhi
    hx = C - hx
    tx = ahi - hx
    hy = c - yhi
    C = ahi * yhi
    hy = c - hy
    ty = yhi - hy
    c = ((((hx * hy - C) + hx * ty) + tx * hy) + tx * ty) + (ahi * ylo + alo * yhi)
    zhi = C + c
    hx = C - zhi
    return zhi, c + hx


def orientation_filter(pax, pay, pbx, pby, pcx, pcy):
    """GEOS CGAlgorithmsDD::orientationIndexFilter; 2 if it cannot decide."""
    detleft = (pax - pcx) * (pby - pcy)
    detright = (pay - pcy) * (pbx - pcx)
    det = detleft - detright
    error = abs(detleft + detright) * 3.3306690621773724e-16
    if abs(det) >= error:
        return (det > 0) - (det < 0)
    return 2


def orientation_index(p1x, p1y, p2x, p2y, qx, qy):
    """GEOS CGAlgorithmsDD::orientationIndex: the filter, then double-double arithmetic."""
    assert math.isfinite(qx) and math.isfinite(qy)
    index = orientation_filter(p1x, p1y, p2x, p2y, qx, qy)
    if index <= 1:
        return index
    dx1 = dd_add(p2x, 0.0, -p1x, 0.0)
    dy1 = dd_add(p2y, 0.0, -p1y, 0.0)
    dx2 = dd_add(qx, 0.0, -p2x, 0.0)
    dy2 = dd_add(qy, 0.0, -p2y, 0.0)
    m1 = dd_mul(*dx1, *dy2)
    m2 = dd_mul(*dy1, *dx2)
    hi, lo = dd_add(m1[0], m1[1], -1 * m2[0], -1 * m2[1])
    if hi < 0.0 or (hi == 0.0 and lo < 0.0):
        return -1
    if hi > 0.0 or (hi == 0.0 and lo > 0.0):
        return 1
    return 0


def naive_orientation(p1x, p1y, p2x, p2y, qx, qy):
    d = (p2x - p1x) * (qy - p2y) - (p2y - p1y) * (qx - p2x)
    return (d > 0) - (d < 0)


def exact_orientation(p1x, p1y, p2x, p2y, qx, qy):
    F = Fraction
    d = (F(p2x) - F(p1x)) * (F(qy) - F(p2y)) - (F(p2y) - F(p1y)) * (F(qx) - F(p2x))
    return (d > 0) - (d < 0)


def geos_locate_in_ring(px, py, ring, orientation=orientation_index):
    """GEOS RayCrossingCounter::locatePointInRing."""
    crossings = 0
    for (x1, y1), (x2, y2) in zip(ring, ring[1:]):
        if x1 < px and x2 < px:
            continue
        if px == x2 and py == y2:
            return BOUNDARY
        if y1 == py and y2 == py:
            lo, hi = (x2, x1) if x1 > x2 else (x1, x2)
            if lo <= px <= hi:
                return BOUNDARY
            continue
        if (y1 > py and y2 <= py) or (y2 > py and y1 <= py):
            sign = orientation(x1, y1, x2, y2, px, py)
            if sign == 0:
                return BOUNDARY
            if y2 < y1:
                sign = -sign
            if sign > 0:
                crossings += 1
    return INTERIOR if crossings % 2 == 1 else EXTERIOR


def envelope(points):
    return (min(p[0] for p in points), min(p[1] for p in points),
            max(p[0] for p in points), max(p[1] for p in points))


def covers(env, px, py):
    return env is not None and env[0] <= px <= env[2] and env[1] <= py <= env[3]


def geos_locate_in_polygon(px, py, rings, orientation):
    """GEOS SimplePointInAreaLocator::locatePointInSurface (an empty polygon is exterior)."""
    if not rings or not covers(envelope(rings[0]), px, py):
        return EXTERIOR
    location = geos_locate_in_ring(px, py, rings[0], orientation)
    if location != INTERIOR:
        return location
    for hole in rings[1:]:
        if covers(envelope(hole), px, py):
            in_hole = geos_locate_in_ring(px, py, hole, orientation)
            if in_hole == BOUNDARY:
                return BOUNDARY
            if in_hole == INTERIOR:
                return EXTERIOR
    return INTERIOR


def geometry_envelope(polygons):
    """A polygon's envelope is its shell's; a multipolygon's spans its non-empty parts."""
    shells = [envelope(rings[0]) for rings in polygons if rings]
    if not shells:
        return None
    return (min(e[0] for e in shells), min(e[1] for e in shells),
            max(e[2] for e in shells), max(e[3] for e in shells))


def geos_locate(px, py, polygons, orientation):
    """GEOS SimplePointInAreaLocator::locateInGeometry over a POLYGON or MULTIPOLYGON."""
    if not covers(geometry_envelope(polygons), px, py):
        return EXTERIOR
    for rings in polygons:
        location = geos_locate_in_polygon(px, py, rings, orientation)
        if location != EXTERIOR:
            return location
    return EXTERIOR


def is_rectangle(kind, polygons):
    """GEOS Polygon::isRectangle (only a POLYGON)."""
    if kind != "POLYGON" or len(polygons[0]) != 1 or len(polygons[0][0]) != 5:
        return False
    ring = polygons[0][0]
    env = envelope(ring)
    if any(x not in (env[0], env[2]) or y not in (env[1], env[3]) for x, y in ring):
        return False
    return all((a[0] != b[0]) != (a[1] != b[1]) for a, b in zip(ring, ring[1:]))


def geos_predicates(point, geometry, orientation=orientation_index):
    """(ST_Within(point, geometry), ST_Intersects(point, geometry)); None for NULL. `orientation`
    replaced by the plain double determinant shows that the fixture tells the two apart."""
    if point is None or geometry is None:
        return None, None
    (px, py, point_empty), (kind, polygons) = point, geometry
    if point_empty or geometry_envelope(polygons) is None:
        return False, False
    location = geos_locate(px, py, polygons, orientation)
    intersects = (covers(geometry_envelope(polygons), px, py) if is_rectangle(kind, polygons)
                  else location != EXTERIOR)
    return location == INTERIOR, intersects


# --- WKB ---------------------------------------------------------------------------------------

NAN_BITS = 0x7FF8000000000000


def f64(v, big):
    if isinstance(v, int):
        return struct.pack(">Q" if big else "<Q", v)
    return struct.pack(">d" if big else "<d", v)


def head(kind, big):
    return bytes([0 if big else 1]) + struct.pack(">I" if big else "<I", kind)


def u32(v, big):
    return struct.pack(">I" if big else "<I", v)


def wkb_point(x, y, big=False):
    return head(1, big) + f64(x, big) + f64(y, big)


def wkb_rings(rings, big):
    out = u32(len(rings), big)
    for ring in rings:
        out += u32(len(ring), big) + b"".join(f64(x, big) + f64(y, big) for x, y in ring)
    return out


def wkb_polygon(rings, big=False):
    return head(3, big) + wkb_rings(rings, big)


def wkb_multipolygon(polygons, big=False):
    return head(6, big) + u32(len(polygons), big) + b"".join(
        wkb_polygon(rings, big) for rings in polygons)


def decode_point(wkb):
    if wkb is None:
        return None
    big = wkb[0] == 0
    x, y = struct.unpack(">dd" if big else "<dd", wkb[5:21])
    return x, y, math.isnan(x) and math.isnan(y)


def decode_polygonal(wkb):
    """(kind, [rings of each polygon]) of the POLYGON or MULTIPOLYGON WKB built here."""
    if wkb is None:
        return None
    at = 0

    def take(fmt, big):
        nonlocal at
        size = struct.calcsize(fmt)
        value = struct.unpack((">" if big else "<") + fmt, wkb[at:at + size])
        at += size
        return value

    def polygon():
        nonlocal at
        big = wkb[at] == 0
        at += 1
        assert take("I", big)[0] == 3
        rings = []
        for _ in range(take("I", big)[0]):
            n = take("I", big)[0]
            rings.append([take("dd", big) for _ in range(n)])
        return rings

    big = wkb[0] == 0
    kind = struct.unpack(">I" if big else "<I", wkb[1:5])[0]
    if kind == 3:
        return "POLYGON", [polygon()]
    at = 5
    return "MULTIPOLYGON", [polygon() for _ in range(take("I", big)[0])]


def blob_text(b):
    """DuckDB's VARCHAR of a BLOB (rule L3)."""
    return "".join(chr(c) if 0x20 <= c <= 0x7E and c not in (0x22, 0x27, 0x5C) else f"\\x{c:02X}"
                   for c in b)


# --- data --------------------------------------------------------------------------------------

def splitmix64(state):
    while True:
        state = (state + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
        z = state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
        yield z ^ (z >> 31)


def uniform(rng):
    """A double in [0, 1) with a full 53-bit significand draw."""
    return (next(rng) >> 11) / 2.0**53


CENTER = (-111.65, 35.35)


def coconino_shell():
    """A star-shaped ring of 24 vertices with full-precision coordinates around CENTER (clockwise,
    as the real zone's), with a horizontal edge (vertices 5, 6) and a vertical edge (12, 13)."""
    rng = splitmix64(434037)
    vertices = []
    for i in range(24):
        angle = -2.0 * math.pi * i / 24
        radius = 0.62 + 0.2 * uniform(rng)
        vertices.append((CENTER[0] + radius * math.cos(angle), CENTER[1] + radius * math.sin(angle)))
    vertices[6] = (vertices[6][0], vertices[5][1])
    vertices[13] = (vertices[12][0], vertices[13][1])
    return vertices + [vertices[0]]


COCONINO_HOLE = [(-111.6, 35.3), (-111.45, 35.3), (-111.52, 35.41), (-111.6, 35.3)]
SQUARE = [(0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (0.0, 10.0), (0.0, 0.0)]
SQUARE_HOLE = [(4.0, 4.0), (4.0, 6.0), (6.0, 6.0), (6.0, 4.0), (4.0, 4.0)]
NEXT_SQUARE = [(10.0, 0.0), (20.0, 0.0), (20.0, 10.0), (10.0, 10.0), (10.0, 0.0)]
FAR_SQUARE = [(30.0, 0.0), (40.0, 0.0), (40.0, 10.0), (30.0, 10.0), (30.0, 0.0)]
L_SHAPE = [(50.0, 0.0), (60.0, 0.0), (60.0, 5.0), (55.0, 5.0), (55.0, 10.0), (50.0, 10.0), (50.0, 0.0)]
DIAMOND = [(75.0, 0.0), (80.0, 5.0), (75.0, 10.0), (70.0, 5.0), (75.0, 0.0)]
# Dyadic vertices: points at k/8 of an edge are exactly on it.
TRIANGLE = [(100.5, 0.25), (110.75, 1.5), (103.125, 7.0), (100.5, 0.25)]
SLIVER = [(120.0, 0.0), (130.0, 1.0), (120.0, 0.0)]  # 3 points: GEOS's smallest ring
TOUCHING_SHELL = [(140.0, 0.0), (150.0, 0.0), (150.0, 10.0), (140.0, 10.0), (140.0, 0.0)]
TOUCHING_HOLE = [(140.0, 5.0), (145.0, 3.0), (145.0, 7.0), (140.0, 5.0)]  # touches the shell
RECTANGLE = [(-112.3, 34.9), (-111.3, 34.9), (-111.3, 35.7), (-112.3, 35.7), (-112.3, 34.9)]


def zones():
    """(z_zonekey, z_name, z_boundary WKB or None)."""
    shell = coconino_shell()
    return [
        (434037, "Coconino County", wkb_polygon([shell, COCONINO_HOLE], big=True)),
        (2, "Rectangle", wkb_polygon([RECTANGLE])),
        (3, "Square with hole", wkb_polygon([SQUARE, SQUARE_HOLE], big=True)),
        (4, "Multi", wkb_multipolygon([[SQUARE, SQUARE_HOLE], [], [NEXT_SQUARE], [FAR_SQUARE]])),
        (5, "L shape", wkb_polygon([L_SHAPE])),
        (6, "Diamond", wkb_polygon([DIAMOND])),
        (7, "Triangle", wkb_polygon([TRIANGLE], big=True)),
        (8, "Sliver", wkb_polygon([SLIVER])),
        (9, "Touching hole", wkb_polygon([TOUCHING_SHELL, TOUCHING_HOLE])),
        (10, "Polygon empty", wkb_polygon([])),
        (11, "Multipolygon empty", wkb_multipolygon([])),
        (12, "No boundary", None),
        (13, "Square rectangle", wkb_polygon([list(reversed(SQUARE))], big=True)),
    ]


def dd_points(ring, count, seed):
    """Points next to edges of `ring` (a few ulps off the rounded point at a seeded fraction of the
    edge) where the orientation filter fails and the double-double sign differs from the sign of
    the plain double determinant (which is 0 or the other sign there)."""
    rng = splitmix64(seed)
    found = []
    edges = list(zip(ring, ring[1:]))
    attempts = 0
    while len(found) < count:
        attempts += 1
        assert attempts < 5_000_000
        (x1, y1), (x2, y2) = edges[next(rng) % len(edges)]
        t = uniform(rng)
        qx = x1 + t * (x2 - x1)
        qy = y1 + t * (y2 - y1)
        qx += (int(next(rng) % 7) - 3) * math.ulp(qx)
        if orientation_filter(x1, y1, x2, y2, qx, qy) != 2:
            continue
        dd = orientation_index(x1, y1, x2, y2, qx, qy)
        if dd == naive_orientation(x1, y1, x2, y2, qx, qy):
            continue
        assert dd == exact_orientation(x1, y1, x2, y2, qx, qy)
        found.append((qx, qy))
    return found


def designed_points():
    """(label, WKB or None) of the boundary cases, in t_tripkey order from 1."""
    shell = coconino_shell()
    hole = COCONINO_HOLE
    mid = lambda a, b: ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
    rows = [
        ("Coconino: center", wkb_point(*CENTER)),
        ("Coconino: inside, big endian", wkb_point(-111.9, 35.5, big=True)),
        ("Coconino: shell vertex 0", wkb_point(*shell[0])),
        ("Coconino: shell vertex 5 (horizontal edge)", wkb_point(*shell[5])),
        ("Coconino: on the horizontal edge", wkb_point(mid(shell[5], shell[6])[0], shell[5][1])),
        ("Coconino: left of the horizontal edge, on its line", wkb_point(shell[6][0] - 0.01, shell[5][1])),
        ("Coconino: right of the horizontal edge, on its line", wkb_point(shell[5][0] + 0.01, shell[5][1])),
        ("Coconino: on the vertical edge", wkb_point(shell[12][0], mid(shell[12], shell[13])[1])),
        ("Coconino: ray through vertex 9", wkb_point(CENTER[0], shell[9][1])),
        ("Coconino: ray through vertex 3", wkb_point(CENTER[0] - 0.3, shell[3][1])),
        ("Coconino: in the hole", wkb_point(-111.53, 35.33)),
        ("Coconino: hole vertex", wkb_point(*hole[1])),
        ("Coconino: on the hole's horizontal edge", wkb_point(-111.5, 35.3)),
        ("Coconino: hole edge line, outside the hole", wkb_point(-111.4, 35.3)),
        ("Coconino: far outside", wkb_point(-109.0, 30.0)),
        ("POINT EMPTY", wkb_point(NAN_BITS, NAN_BITS)),
        ("POINT EMPTY, big endian", wkb_point(NAN_BITS, NAN_BITS, big=True)),
        ("NULL", None),
        ("Rectangle: corner", wkb_point(-112.3, 34.9)),
        ("Rectangle: on the edge", wkb_point(-111.3, 35.2)),
        ("Square: inside", wkb_point(1.0, 1.0)),
        ("Square: on the bottom edge", wkb_point(5.0, 0.0)),
        ("Square: vertex", wkb_point(0.0, 0.0)),
        ("Square: shared edge with the next part", wkb_point(10.0, 5.0)),
        ("Square: in the hole", wkb_point(5.0, 5.0)),
        ("Square: on the hole edge", wkb_point(4.0, 5.0)),
        ("Square: hole vertex", wkb_point(6.0, 6.0)),
        ("Multi: next part", wkb_point(15.0, 5.0)),
        ("Multi: shared vertex", wkb_point(10.0, 10.0)),
        ("Multi: far part, big endian", wkb_point(35.0, 2.5, big=True)),
        ("Multi: between the parts", wkb_point(25.0, 5.0)),
        ("L shape: on the inner horizontal edge", wkb_point(57.0, 5.0)),
        ("L shape: right of the inner horizontal edge, inside", wkb_point(52.0, 5.0)),
        ("L shape: outside, on the edge line", wkb_point(62.0, 5.0)),
        ("L shape: left, on the edge line", wkb_point(49.0, 5.0)),
        ("Diamond: ray through two vertices", wkb_point(72.0, 5.0)),
        ("Diamond: center", wkb_point(75.0, 5.0)),
        ("Diamond: left vertex", wkb_point(70.0, 5.0)),
        ("Diamond: on a slanted edge", wkb_point(72.5, 2.5)),
        ("Triangle: on edge 1 at 3/8", wkb_point(100.5 + 3 * 10.25 / 8, 0.25 + 3 * 1.25 / 8)),
        ("Triangle: on edge 2 at 5/8", wkb_point(110.75 - 5 * 7.625 / 8, 1.5 + 5 * 5.5 / 8)),
        ("Triangle: inside", wkb_point(104.0, 3.0, big=True)),
        ("Triangle: next to edge 1", wkb_point(math.nextafter(100.5 + 3 * 10.25 / 8, 0.0),
                                               0.25 + 3 * 1.25 / 8)),
        ("Sliver: on the sliver", wkb_point(125.0, 0.5)),
        ("Sliver: off the sliver", wkb_point(125.0, 0.25)),
        ("Touching hole: the touching vertex", wkb_point(140.0, 5.0)),
        ("Touching hole: in the hole", wkb_point(143.0, 5.0)),
        ("Touching hole: inside", wkb_point(148.0, 5.0)),
    ]
    for i, (x, y) in enumerate(dd_points(shell, 8, 7)):
        rows.append((f"Coconino: next to a shell edge, double-double sign {i}", wkb_point(x, y)))
    for i, (x, y) in enumerate(dd_points(hole, 4, 11)):
        rows.append((f"Coconino: next to a hole edge, double-double sign {i}", wkb_point(x, y, big=True)))
    for i, (x, y) in enumerate(dd_points(TRIANGLE, 4, 13)):
        rows.append((f"Triangle: next to an edge, double-double sign {i}", wkb_point(x, y)))
    return rows


def trips():
    """(t_tripkey, t_tip, t_pickuploc): the designed points first with the highest tips, then
    1100 seeded points over Coconino County and the rectangle with tips in [0, 400) (cents), so
    that the top 1,000 by tip (q04) are the designed points and part of the seeded ones."""
    rows = []
    for k, (_, wkb) in enumerate(designed_points(), start=1):
        rows.append((k, 900.0 - 0.5 * k, wkb))
    rng = splitmix64(2026)
    for k in range(len(rows) + 1, len(rows) + 1101):
        x = -112.6 + 2.0 * uniform(rng)
        y = 34.4 + 1.9 * uniform(rng)
        tip = (next(rng) % 40000) / 100
        rows.append((k, tip, wkb_point(x, y, big=k % 4 == 0)))
    return rows


def bad_zones():
    """(k, what, WKB): values GQE fails on loudly (DuckDB's behaviour is printed)."""
    line = head(2, False) + u32(2, False) + struct.pack("<4d", 0.0, 0.0, 1.0, 1.0)
    polygon_z = head(1003, False) + u32(1, False) + u32(4, False) + b"".join(
        struct.pack("<3d", x, y, 0.0) for x, y in [(0, 0), (10, 0), (0, 10), (0, 0)])
    collection = head(7, False) + u32(1, False) + wkb_polygon([SQUARE])
    line_part = head(6, False) + u32(1, False) + line
    return [
        (1, "LINESTRING", line),
        (2, "POINT", wkb_point(5.0, 5.0)),
        (3, "POLYGON Z", polygon_z),
        (4, "unclosed ring", wkb_polygon([SQUARE[:-1]])),
        (5, "ring of 2 points", wkb_polygon([[(0.0, 0.0), (0.0, 0.0)]])),
        (6, "NaN coordinate", wkb_polygon([[(0.0, 0.0), (10.0, 0.0), (float("nan"), 10.0),
                                            (0.0, 10.0), (0.0, 0.0)]])),
        (7, "infinite coordinate", wkb_polygon([[(0.0, 0.0), (10.0, 0.0), (float("inf"), 10.0),
                                                 (0.0, 10.0), (0.0, 0.0)]])),
        (8, "empty ring", wkb_polygon([[]])),
        (9, "MULTIPOLYGON with a LINESTRING part", line_part),
        (10, "GEOMETRYCOLLECTION", collection),
        (11, "trailing byte", wkb_polygon([SQUARE]) + b"\x00"),
        (12, "truncated", wkb_polygon([SQUARE])[:-8]),
    ]


# --- printing ----------------------------------------------------------------------------------

def text(v):
    """arrow-rs's display of a value (gqe-cli's table); NULL prints as an empty cell."""
    if v is None:
        return ""
    if isinstance(v, bool):
        return "true" if v else "false"
    assert not isinstance(v, float), v
    return str(v)


def pretty(columns, rows):
    if not rows:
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
            lines.append(indent + '"' + current.replace("\\", "\\\\") + ' "')
            current, indent = word, rest
        else:
            current = piece
    lines.append(indent + '"' + current.replace("\\", "\\\\") + '"')
    return "\n".join(lines)


Q02 = ("SELECT COUNT(*) AS trip_count_in_coconino_county FROM trip AS t WHERE "
       "ST_Intersects(ST_GeomFromWKB(t.t_pickuploc), (SELECT ST_GeomFromWKB(z.z_boundary) FROM zone "
       "AS z WHERE z.z_name = 'Coconino County' LIMIT 1))")
Q04 = ("SELECT z.z_zonekey, z.z_name, COUNT(*) AS trip_count FROM zone AS z JOIN (SELECT "
       "t.t_pickuploc FROM trip AS t ORDER BY t.t_tip DESC, t.t_tripkey ASC LIMIT 1000) AS top_trips "
       "ON ST_Within(ST_GeomFromWKB(top_trips.t_pickuploc), ST_GeomFromWKB(z.z_boundary)) GROUP BY "
       "z.z_zonekey, z.z_name ORDER BY trip_count DESC, z.z_zonekey ASC")
W = "ST_Within(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromWKB(z.z_boundary))"
I = "ST_Intersects(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromWKB(z.z_boundary))"
FLIGHT = [
    ("SpatialBench q02 (verbatim): ST_Intersects with a scalar subquery, LIMIT 1 without ORDER BY "
     "(one 'Coconino County' row)", Q02),
    ("SpatialBench q04 (verbatim): the top 1,000 trips by tip within the zones", Q04),
    ("q02's shape without a matching zone: the subquery is empty, so no trip intersects NULL",
     Q02.replace("'Coconino County'", "'Nowhere'")),
    ("ST_Within join, zones built (the smaller input), per zone the count and the sum of the "
     "trip keys", f"SELECT z.z_zonekey, COUNT(*) AS n, SUM(t.t_tripkey) AS keys FROM trip AS t "
     f"JOIN zone AS z ON {W} GROUP BY z.z_zonekey ORDER BY z.z_zonekey"),
    ("ST_Intersects join, zones built", f"SELECT z.z_zonekey, COUNT(*) AS n, SUM(t.t_tripkey) AS "
     f"keys FROM trip AS t JOIN zone AS z ON {I} GROUP BY z.z_zonekey ORDER BY z.z_zonekey"),
    ("ST_Intersects join, the 8 points built (the smaller input), the pairs",
     "SELECT t.t_tripkey, z.z_zonekey FROM zone AS z JOIN (SELECT t_tripkey, t_pickuploc FROM "
     "trip ORDER BY t_tripkey LIMIT 8) AS t ON ST_Intersects(ST_GeomFromWKB(t.t_pickuploc), "
     "ST_GeomFromWKB(z.z_boundary)) ORDER BY t.t_tripkey, z.z_zonekey"),
    ("ST_Within and ST_Intersects as values over every designed (trip, zone) pair, grouped: NULL "
     "for a NULL point or boundary",
     f"SELECT z.z_zonekey, {W} AS w, {I} AS i, COUNT(*) AS n, SUM(t.t_tripkey) AS keys FROM trip "
     f"AS t CROSS JOIN zone AS z WHERE t.t_tripkey <= 64 GROUP BY z.z_zonekey, w, i ORDER BY "
     f"z.z_zonekey, w, i"),
]
REJECTED = [
    # (what, sql); DuckDB's outcome is printed next to each.
    ("a LINESTRING as the polygon",
     "SELECT COUNT(*) AS n FROM trip AS t JOIN gqex_spatial_badzone AS b ON "
     "ST_Within(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromWKB(b.g)) WHERE b.k = {k}"),
    ("a polygon as the point",
     "SELECT COUNT(*) AS n FROM zone AS z JOIN zone AS y ON ST_Intersects(ST_GeomFromWKB(z.z_boundary), "
     "ST_GeomFromWKB(y.z_boundary)) WHERE z.z_zonekey = 2 AND y.z_zonekey = 2"),
    ("a point with one NaN coordinate",
     "SELECT COUNT(*) AS n FROM gqex_spatial_points AS p JOIN zone AS z ON "
     "ST_Within(ST_GeomFromWKB(p.g), ST_GeomFromWKB(z.z_boundary)) WHERE p.k = 42"),
]


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    fixture = args[0] if args else os.path.dirname(os.path.abspath(__file__))
    con = duckdb.connect()
    con.execute("SET memory_limit = '2GB'")
    con.execute("SET threads = 4")
    con.execute("LOAD spatial")
    con.execute("CREATE TABLE zone (z_zonekey BIGINT NOT NULL, z_name VARCHAR, z_boundary BLOB)")
    con.executemany("INSERT INTO zone VALUES (?, ?, ?)", zones())
    con.execute("CREATE TABLE trip (t_tripkey BIGINT NOT NULL, t_tip DOUBLE, t_pickuploc BLOB)")
    con.executemany("INSERT INTO trip VALUES (?, ?, ?)", trips())
    con.execute("CREATE TABLE gqex_spatial_badzone (k BIGINT NOT NULL, g BLOB)")
    con.executemany("INSERT INTO gqex_spatial_badzone VALUES (?, ?)",
                    [(k, wkb) for k, _, wkb in bad_zones()])
    points_py = os.path.join(os.path.dirname(os.path.abspath(__file__)), "spatial_points_duckdb.py")
    sys.path.insert(0, os.path.dirname(points_py))
    sys.dont_write_bytecode = True
    import spatial_points_duckdb  # noqa: E402 (the S1 points, for the NaN-coordinate case)
    con.execute("CREATE TABLE gqex_spatial_points (k BIGINT NOT NULL, g BLOB)")
    con.executemany("INSERT INTO gqex_spatial_points VALUES (?, ?)", spatial_points_duckdb.points())

    # The valid zones are valid (ST_IsValid) except the degenerate ones; rule L3 round-trips.
    validity = dict(con.execute("SELECT z_zonekey, ST_IsValid(ST_GeomFromWKB(z_boundary)) FROM "
                                "zone").fetchall())
    for key in (434037, 2, 3, 5, 6, 7, 9, 13):
        assert validity[key] is True, (key, validity[key])
    for table, column in (("zone", "z_boundary"), ("trip", "t_pickuploc"),
                          ("gqex_spatial_badzone", "g")):
        bad = con.execute(f"SELECT count(*) FROM {table} WHERE CAST(CAST({column} AS VARCHAR) AS "
                          f"BLOB) <> {column}").fetchone()[0]
        assert bad == 0, table
    print("// zone validity:", validity)

    # Every (trip, zone) pair: DuckDB without a constant operand (the pairs are materialized, so
    # neither argument vector is constant: GEOS's plain predicates) equals the port.
    con.execute("CREATE TABLE pairs AS SELECT t.t_tripkey, z.z_zonekey, t.t_pickuploc, "
                "z.z_boundary FROM trip t CROSS JOIN zone z")
    result = con.execute(f"SELECT t_tripkey, z_zonekey, ST_Within(ST_GeomFromWKB(t_pickuploc), "
                         f"ST_GeomFromWKB(z_boundary)), ST_Intersects(ST_GeomFromWKB(t_pickuploc), "
                         f"ST_GeomFromWKB(z_boundary)) FROM pairs ORDER BY 1, 2").fetchall()
    trip_wkb = {k: wkb for k, _, wkb in trips()}
    zone_wkb = {k: wkb for k, _, wkb in zones()}
    for t, z, within, intersects in result:
        port = geos_predicates(decode_point(trip_wkb[t]), decode_polygonal(zone_wkb[z]))
        assert port == (within, intersects), (t, z, port, within, intersects)
    print(f"// {len(result)} (trip, zone) pairs: the GEOS port equals DuckDB")
    # The double-double points matter: a plain double determinant changes some predicates.
    designed = designed_points()
    dd_rows = [k for k, (label, _) in enumerate(designed, start=1) if "double-double" in label]
    changed = [(t, z) for t, z, within, intersects in result
               if geos_predicates(decode_point(trip_wkb[t]), decode_polygonal(zone_wkb[z]),
                                  naive_orientation) != (within, intersects)]
    assert changed and all(t in dd_rows for t, _ in changed), changed
    print(f"// double-double points: trip keys {dd_rows[0]}..{dd_rows[-1]}; a plain double "
          f"determinant changes {len(changed)} of their pairs: {changed}")

    if "--write" in sys.argv:
        for name, parts, key in (("trip", 2, "t_tripkey"), ("zone", 1, "z_zonekey"),
                                 ("gqex_spatial_badzone", 1, "k")):
            os.makedirs(os.path.join(fixture, name), exist_ok=True)
            columns = {"trip": "t_tripkey, t_tip, CAST(t_pickuploc AS VARCHAR) AS t_pickuploc",
                       "zone": "z_zonekey, z_name, CAST(z_boundary AS VARCHAR) AS z_boundary",
                       "gqex_spatial_badzone": "k, CAST(g AS VARCHAR) AS g"}[name]
            for part in range(parts):
                path = os.path.join(fixture, name, f"{name}_{part}.parquet")
                con.execute(f"COPY (SELECT {columns} FROM {name} WHERE {key} % {parts} = {part} "
                            f"ORDER BY {key}) TO '{path}' (FORMAT parquet, COMPRESSION zstd)")
        manifest_path = os.path.join(fixture, "load_manifest_spatial.json")
        with open(manifest_path) as f:
            manifest = json.load(f)
        names = ("trip", "zone", "gqex_spatial_badzone")
        manifest["tables"] = [t for t in manifest["tables"] if t["gqe_name"] not in names]

        def column(name, duckdb_type, gqe_type, rule=None):
            quoted = f'"{name}"'
            export = f"CAST({quoted} AS VARCHAR)" if rule == "L3" else quoted
            return {"name": name, "source_name": name, "duckdb_type": duckdb_type,
                    "gqe_type": gqe_type, "export_expr": export, "rule": rule}

        manifest["tables"] += [
            {"gqe_name": "trip", "duckdb_ident": "trip", "columns": [
                column("t_tripkey", "BIGINT", "BIGINT"), column("t_tip", "DOUBLE", "DOUBLE"),
                column("t_pickuploc", "BLOB", "VARCHAR", "L3")]},
            {"gqe_name": "zone", "duckdb_ident": "zone", "columns": [
                column("z_zonekey", "BIGINT", "BIGINT"), column("z_name", "VARCHAR", "VARCHAR"),
                column("z_boundary", "BLOB", "VARCHAR", "L3")]},
            {"gqe_name": "gqex_spatial_badzone", "duckdb_ident": "gqex_spatial_badzone",
             "columns": [column("k", "BIGINT", "BIGINT"), column("g", "BLOB", "VARCHAR", "L3")]},
        ]
        with open(manifest_path, "w") as f:
            json.dump(manifest, f, indent=1)
            f.write("\n")

    print("// Flight: ExecutesSpatialPolygonPredicates")
    for comment, sql in FLIGHT:
        result = con.execute(sql)
        columns = [d[0] for d in result.description]
        table = pretty(columns, result.fetchall())
        print("\n".join(textwrap.wrap(comment, 100, initial_indent="    // ",
                                       subsequent_indent="    // ")))
        print(cpp_string(sql, "    {", "     ") + ",")
        print("\n".join(f'     "{t}\\n"' for t in table[:-1]))
        print(f'     "{table[-1]}\\n"}},')

    print("// Flight: RejectsSpatialPolygonsOutsideTheScope (DuckDB's outcome)")
    for k, what, _ in bad_zones():
        sql = REJECTED[0][1].format(k=k)
        try:
            outcome = con.execute(sql).fetchall()
        except duckdb.Error as e:
            outcome = f"{type(e).__name__}: {str(e).splitlines()[0]}"
        print(f"//   badzone {k} ({what}): {outcome}")
    for what, sql in REJECTED[1:]:
        try:
            outcome = con.execute(sql).fetchall()
        except duckdb.Error as e:
            outcome = f"{type(e).__name__}: {str(e).splitlines()[0]}"
        print(f"//   {what}: {sql} -> {outcome}")

    print("// Rust: tests/spatial_polygons.rs")
    for name, sql in [("Q02", Q02), ("Q04", Q04), ("PAIRS", FLIGHT[6][1])]:
        rows = con.execute(sql).fetchall()
        print(f"// {name}: {sql}")
        for row in rows:
            print("    &[" + ", ".join('"NULL"' if v is None else f'"{text(v)}"' for v in row)
                  + "],")

    print("// C++: test/executor/spatial_polygons_test.cpp")
    print("// Per zone (z_zonekey order), one character per designed trip (t_tripkey 1, 2, ...):")
    print("// N NULL, 0 neither, 1 intersects only, 3 within and intersects (DuckDB)")
    keys = [k for k, _, _ in zones()]
    matrix = {}
    for t, z, within, intersects in result_designed(con, len(designed)):
        matrix.setdefault(z, []).append("N" if within is None else str(int(within) * 2 +
                                                                        int(intersects)))
    for z in sorted(keys):
        print(f'  {{{z}, "{"".join(matrix[z])}"}},')
    print("// The double-double orientation samples (p1, p2, q, GEOS sign, plain double sign):")
    bits = lambda v: "0x%016XULL" % struct.unpack("<Q", struct.pack("<d", v))[0]
    shell = coconino_shell()
    for ring, count, seed in ((shell, 8, 7), (COCONINO_HOLE, 4, 11), (TRIANGLE, 4, 13)):
        for qx, qy in dd_points(ring, count, seed):
            for (x1, y1), (x2, y2) in zip(ring, ring[1:]):
                if orientation_filter(x1, y1, x2, y2, qx, qy) == 2:
                    dd = orientation_index(x1, y1, x2, y2, qx, qy)
                    nv = naive_orientation(x1, y1, x2, y2, qx, qy)
                    if dd != nv:
                        print(f"  {{{bits(x1)}, {bits(y1)}, {bits(x2)}, {bits(y2)}, {bits(qx)}, "
                              f"{bits(qy)}, {dd}, {nv}}},")
                        break


def result_designed(con, n):
    return con.execute(
        "SELECT t_tripkey, z_zonekey, ST_Within(ST_GeomFromWKB(t_pickuploc), "
        "ST_GeomFromWKB(z_boundary)), ST_Intersects(ST_GeomFromWKB(t_pickuploc), "
        f"ST_GeomFromWKB(z_boundary)) FROM pairs WHERE t_tripkey <= {n} ORDER BY 2, 1").fetchall()


if __name__ == "__main__":
    main()
