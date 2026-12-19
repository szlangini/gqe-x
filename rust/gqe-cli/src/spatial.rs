// Licensed to the Apache Software Foundation (ASF) under one
// or more contributor license agreements.  See the NOTICE file
// distributed with this work for additional information
// regarding copyright ownership.  The ASF licenses this file
// to you under the Apache License, Version 2.0 (the
// "License"); you may not use this file except in compliance
// with the License.  You may obtain a copy of the License at
//
//   http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing,
// software distributed under the License is distributed on an
// "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
// KIND, either express or implied.  See the License for the
// specific language governing permissions and limitations
// under the License.

//! Spatial S0/S1 (experiment/design/SPATIAL-DESIGN.md): DuckDB spatial's point functions
//! `ST_GeomFromWKB`, `ST_GeomFromText`, `ST_X`, `ST_Y`, `ST_Distance` and `ST_DWithin` over 2D
//! points, evaluated by GQE on the GPU (SpatialBench q01).
//!
//! **Carrier.** GQE has no geometry type. The loader stores a DuckDB BLOB column as its DuckDB
//! VARCHAR text (rule L3: the bytes 0x20 to 0x7E stand for themselves except `"`, `'` and `\`,
//! every other byte is `\xHH`), so a geometry travels through GQE's scans and projections as that
//! string, and the consumer decodes it on the GPU. In the plan that gqe-cli builds, a geometry is
//! a `Binary` value (DataFusion's type of the written functions); after the checks below the
//! plan is lowered to `gqe_st_*` functions over the L3 string, and a constant geometry becomes the
//! L3 string literal of its WKB.
//!
//! **Values (DuckDB 1.5.6, spatial 04270fe, measured).** A geometry here is a 2D POINT: exactly
//! 21 bytes of WKB, byte order 0 (big endian) or 1 (little endian), type 1; both coordinates NaN
//! (any payload) is POINT EMPTY. Every other WKB value fails loudly (DuckDB accepts some of them,
//! e.g. POINT Z or an EWKB SRID; it fails on others). Then, with NULL for a NULL geometry:
//! - `ST_X`, `ST_Y`: the coordinate; NULL for POINT EMPTY.
//! - `ST_Distance(a, b)`: `sqrt(dx * dx + dy * dy)` with `dx = a.x - b.x`, `dy = a.y - b.y` in
//!   IEEE double precision, each operation rounded on its own (no fused multiply-add; sgl
//!   `vertex_distance`); DuckDB keeps the smallest distance starting from +infinity with
//!   `!(d < best) ? best : d`, so a NaN distance is +infinity. 0.0 if either point is empty.
//! - `ST_DWithin(a, b, r)`: `ST_Distance(a, b) <= r` (that distance, +infinity for NaN); false
//!   if either point is empty; NULL for a NULL `r`.
//! - `ST_GeomFromText`: the WKT `POINT (x y)` or `POINT EMPTY` (whitespace and case as DuckDB's
//!   reader takes them), each number a plain decimal (`[+-]`, digits with an optional fraction,
//!   an optional exponent) that rounds to a finite double; DuckDB parses with `strtod` and Rust
//!   with `str::parse`, both correctly rounded. Its WKB is little endian with NaN coordinates for
//!   POINT EMPTY, as DuckDB writes it.
//!
//! **Scope (S1, checked before and after DataFusion's optimizer).** `ST_GeomFromWKB` only of a
//! column whose source is a BLOB loaded by rule L3; `ST_GeomFromText` only of a POINT literal
//! (G-CF folds it, [`crate::folding`]); a geometry only as an argument of `ST_X`, `ST_Y`,
//! `ST_Distance` or `ST_DWithin`, or as a column that projections, filters, sorts, limits and
//! joins pass through (never in the result, a key, a comparison or an aggregate);
//! `ST_Distance` and `ST_DWithin` between one geometry and one constant POINT; the distance of
//! `ST_DWithin` a constant; no spatial function in a join condition. A query outside it fails at
//! planning with GQE's reason. SQL cannot call the `gqe_st_*` functions.
//!
//! **Spatial S2 (SpatialBench q02, q04).** `ST_Within(a, b)` and `ST_Intersects(a, b)` of a 2D
//! POINT `a` and a POLYGON or MULTIPOLYGON `b`, as DuckDB evaluates them with GEOS
//! ([`crate::spatial_polygons`]); a value of another type fails loudly when it is evaluated. Both
//! arguments are geometry columns (`ST_GeomFromWKB` of a BLOB column, through pass-through nodes,
//! or a scalar subquery of one), never a constant. In a join condition such a predicate is only
//! the whole condition of an inner join without equality keys whose two arguments come one from
//! each side: GQE runs it as a spatial join. A filter whose conjunct is the predicate over a
//! keyless LEFT join without a condition (a scalar subquery, q02), with one argument from each
//! side, is that inner join: the predicate is NULL, so the filter false, for a row without a
//! match. Elsewhere (a projection, a filter) it is a value of two columns of the same row.

use std::any::Any;
use std::sync::Arc;

use datafusion::arrow::array::{
    Array, ArrayRef, AsArray, BinaryBuilder, BooleanBuilder, Float64Builder, StringBuilder,
};
use datafusion::arrow::datatypes::{DataType, Field};
use datafusion::common::tree_node::{Transformed, TreeNode, TreeNodeRecursion};
use datafusion::common::{DFSchema, Result, ScalarValue, exec_err, plan_err};
use datafusion::logical_expr::expr::ScalarFunction;
use datafusion::logical_expr::expr_rewriter::NamePreserver;
use datafusion::logical_expr::{
    ColumnarValue, Expr, ExprSchemable, LogicalPlan, ScalarFunctionArgs, ScalarUDF, ScalarUDFImpl,
    Signature, Volatility,
};

/// The DuckDB VARCHAR text of a BLOB (DuckDB `Blob::ToString`): a byte from 0x20 to 0x7E other
/// than `"`, `'` and `\` stands for itself, every other byte is `\x` and two uppercase hex
/// digits. The loader's rule L3 stores a BLOB column so.
pub fn blob_text(bytes: &[u8]) -> String {
    let mut text = String::with_capacity(bytes.len() * 4);
    for &b in bytes {
        if (0x20..=0x7E).contains(&b) && b != b'"' && b != b'\'' && b != b'\\' {
            text.push(b as char);
        } else {
            text.push_str(&format!("\\x{b:02X}"));
        }
    }
    text
}

/// The BLOB of a DuckDB VARCHAR text (DuckDB's VARCHAR to BLOB cast): `\x` and two hex digits
/// (either case) is one byte, another `\` is an error, any other ASCII byte stands for itself, a
/// byte above 0x7F is an error.
pub fn text_blob(text: &[u8]) -> std::result::Result<Vec<u8>, String> {
    let hex = |c: u8| match c {
        b'0'..=b'9' => Some(c - b'0'),
        b'a'..=b'f' => Some(c - b'a' + 10),
        b'A'..=b'F' => Some(c - b'A' + 10),
        _ => None,
    };
    let mut bytes = Vec::with_capacity(text.len());
    let mut i = 0;
    while i < text.len() {
        match text[i] {
            b'\\' => {
                let (Some(&b'x'), Some(high), Some(low)) = (
                    text.get(i + 1),
                    text.get(i + 2).and_then(|&c| hex(c)),
                    text.get(i + 3).and_then(|&c| hex(c)),
                ) else {
                    return Err("an invalid escape in the text of a BLOB".to_string());
                };
                bytes.push(high * 16 + low);
                i += 4;
            }
            b if b <= 0x7F => {
                bytes.push(b);
                i += 1;
            }
            _ => return Err("a byte above 0x7F in the text of a BLOB".to_string()),
        }
    }
    Ok(bytes)
}

/// A 2D POINT: its coordinates, or POINT EMPTY.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Point {
    Empty,
    At(f64, f64),
}

/// The bits of DuckDB's NaN coordinates of POINT EMPTY.
const EMPTY_COORDINATE: u64 = 0x7FF8_0000_0000_0000;

/// The point of a 21-byte 2D POINT WKB value; anything else is an error.
pub fn wkb_point(bytes: &[u8]) -> std::result::Result<Point, String> {
    if bytes.len() != 21 {
        return Err(format!(
            "GQE supports only 2D POINT geometries (21 bytes of WKB), not a WKB value of {} bytes",
            bytes.len()
        ));
    }
    let big = match bytes[0] {
        0 => true,
        1 => false,
        order => {
            return Err(format!(
                "GQE supports only 2D POINT geometries (21 bytes of WKB), not WKB byte order {order}"
            ));
        }
    };
    let word = |at: usize, n: usize| -> u64 {
        let mut v = 0u64;
        for k in 0..n {
            let b = match big {
                true => bytes[at + k],
                false => bytes[at + n - 1 - k],
            };
            v = (v << 8) | u64::from(b);
        }
        v
    };
    let kind = word(1, 4);
    if kind != 1 {
        return Err(format!(
            "GQE supports only 2D POINT geometries (21 bytes of WKB), not WKB type {kind}"
        ));
    }
    let (x, y) = (f64::from_bits(word(5, 8)), f64::from_bits(word(13, 8)));
    Ok(match x.is_nan() && y.is_nan() {
        true => Point::Empty,
        false => Point::At(x, y),
    })
}

/// DuckDB's WKB of `point`: little endian, NaN coordinates for POINT EMPTY.
pub fn point_wkb(point: Point) -> Vec<u8> {
    let (x, y) = match point {
        Point::Empty => (EMPTY_COORDINATE, EMPTY_COORDINATE),
        Point::At(x, y) => (x.to_bits(), y.to_bits()),
    };
    let mut bytes = vec![1u8, 1, 0, 0, 0];
    bytes.extend_from_slice(&x.to_le_bytes());
    bytes.extend_from_slice(&y.to_le_bytes());
    bytes
}

/// The point of a WKT `POINT (x y)` or `POINT EMPTY` of the grammar of the module documentation,
/// or None.
pub fn wkt_point(text: &str) -> Option<Point> {
    // DuckDB's reader skips C `isspace` characters.
    let space = |c: char| matches!(c, ' ' | '\t' | '\n' | '\x0B' | '\x0C' | '\r');
    let keyword = |s: &'static str, t: &str| -> Option<usize> {
        (t.len() >= s.len() && t.as_bytes()[..s.len()].eq_ignore_ascii_case(s.as_bytes()))
            .then_some(s.len())
    };
    let text = text.trim_matches(space);
    let rest = text[keyword("POINT", text)?..].trim_start_matches(space);
    if let Some(n) = keyword("EMPTY", rest) {
        return rest[n..].is_empty().then_some(Point::Empty);
    }
    let inner = rest.strip_prefix('(')?.strip_suffix(')')?;
    let mut numbers = inner.split(space).filter(|s| !s.is_empty());
    let (x, y) = (number(numbers.next()?)?, number(numbers.next()?)?);
    numbers.next().is_none().then_some(Point::At(x, y))
}

/// A plain decimal `[+-]?(d+(.d*)?|.d+)([eE][+-]?d+)?` that rounds to a finite double.
fn number(text: &str) -> Option<f64> {
    let b = text.as_bytes();
    let mut i = usize::from(matches!(b.first(), Some(b'+' | b'-')));
    let digits = |i: &mut usize| {
        let start = *i;
        while *i < b.len() && b[*i].is_ascii_digit() {
            *i += 1;
        }
        *i - start
    };
    let mut mantissa = digits(&mut i);
    if b.get(i) == Some(&b'.') {
        i += 1;
        mantissa += digits(&mut i);
    }
    if mantissa == 0 {
        return None;
    }
    if matches!(b.get(i), Some(b'e' | b'E')) {
        i += 1;
        if matches!(b.get(i), Some(b'+' | b'-')) {
            i += 1;
        }
        if digits(&mut i) == 0 {
            return None;
        }
    }
    if i != b.len() {
        return None;
    }
    text.parse::<f64>().ok().filter(|v| v.is_finite())
}

/// DuckDB's `ST_Distance` of two points (module documentation).
pub fn distance(a: Point, b: Point) -> f64 {
    match (a, b) {
        (Point::At(ax, ay), Point::At(bx, by)) => {
            let dx = ax - bx;
            let dy = ay - by;
            // Rust never contracts `dx * dx + dy * dy` to a fused multiply-add.
            let d = (dx * dx + dy * dy).sqrt();
            if d < f64::INFINITY { d } else { f64::INFINITY }
        }
        _ => 0.0,
    }
}

/// DuckDB's `ST_DWithin` of two points (module documentation).
pub fn dwithin(a: Point, b: Point, limit: f64) -> bool {
    match (a, b) {
        (Point::At(..), Point::At(..)) => distance(a, b) <= limit,
        _ => false,
    }
}

/// S2b: the rings and vertices of a constant POLYGON (`ST_GeomFromText`), which GQE passes to its
/// kernel as parameters.
pub const MAX_POLYGON_RINGS: usize = 16;
pub const MAX_POLYGON_VERTICES: usize = 64;

/// S2b: the rings of a WKT `POLYGON ((x y, ...), ...)` (the module documentation's whitespace,
/// case and numbers), each closed (its last point equals its first) with at least 4 points, at
/// most [`MAX_POLYGON_RINGS`] rings and [`MAX_POLYGON_VERTICES`] points; None otherwise (also for
/// POLYGON EMPTY, Z or M).
pub fn wkt_polygon(text: &str) -> Option<Vec<Vec<(f64, f64)>>> {
    let space = |c: char| matches!(c, ' ' | '\t' | '\n' | '\x0B' | '\x0C' | '\r');
    let text = text.trim_matches(space);
    let keyword = "POLYGON";
    if text.len() < keyword.len()
        || !text.as_bytes()[..keyword.len()].eq_ignore_ascii_case(keyword.as_bytes())
    {
        return None;
    }
    let body = text[keyword.len()..].trim_start_matches(space);
    let body = body
        .strip_prefix('(')?
        .strip_suffix(')')?
        .trim_matches(space);
    let mut rings = vec![];
    let mut rest = body;
    loop {
        let inner_start = rest.strip_prefix('(')?;
        let end = inner_start.find(')')?;
        let ring_text = &inner_start[..end];
        let mut ring = vec![];
        for vertex in ring_text.split(',') {
            let mut numbers = vertex.split(space).filter(|s| !s.is_empty());
            let (x, y) = (number(numbers.next()?)?, number(numbers.next()?)?);
            if numbers.next().is_some() {
                return None;
            }
            ring.push((x, y));
        }
        let closed = ring
            .first()
            .zip(ring.last())
            .is_some_and(|(f, l)| f.0.to_bits() == l.0.to_bits() && f.1.to_bits() == l.1.to_bits());
        if ring.len() < 4 || !closed {
            return None;
        }
        rings.push(ring);
        rest = inner_start[end + 1..].trim_start_matches(space);
        if rest.is_empty() {
            break;
        }
        rest = rest.strip_prefix(',')?.trim_start_matches(space);
    }
    let vertices: usize = rings.iter().map(Vec::len).sum();
    (rings.len() <= MAX_POLYGON_RINGS && vertices <= MAX_POLYGON_VERTICES).then_some(rings)
}

/// DuckDB's WKB of a POLYGON: little endian.
pub fn polygon_wkb(rings: &[Vec<(f64, f64)>]) -> Vec<u8> {
    let mut bytes = vec![1u8, 3, 0, 0, 0];
    bytes.extend_from_slice(&(rings.len() as u32).to_le_bytes());
    for ring in rings {
        bytes.extend_from_slice(&(ring.len() as u32).to_le_bytes());
        for (x, y) in ring {
            bytes.extend_from_slice(&x.to_le_bytes());
            bytes.extend_from_slice(&y.to_le_bytes());
        }
    }
    bytes
}

/// The WKB of a WKT POINT ([`wkt_point`]) or POLYGON ([`wkt_polygon`]) of the grammar.
pub fn wkt_geometry(text: &str) -> Option<Vec<u8>> {
    match wkt_point(text) {
        Some(point) => Some(point_wkb(point)),
        None => wkt_polygon(text).map(|rings| polygon_wkb(&rings)),
    }
}

/// The rings of a constant POLYGON's WKB ([`polygon_wkb`] of [`wkt_polygon`]); None otherwise.
pub fn constant_polygon(bytes: &[u8]) -> Option<Vec<Vec<(f64, f64)>>> {
    let polygonal = crate::spatial_polygons::wkb_polygonal(bytes).ok()?;
    let [rings] = polygonal.polygons.as_slice() else {
        return None;
    };
    let vertices: usize = rings.iter().map(Vec::len).sum();
    let valid = !polygonal.multi
        && !rings.is_empty()
        && rings.len() <= MAX_POLYGON_RINGS
        && vertices <= MAX_POLYGON_VERTICES
        && rings.iter().all(|r| r.len() >= 4 && r.first() == r.last());
    valid.then(|| rings.clone())
}

/// sgl's `orient2d_fast` sign.
fn orient(p: (f64, f64), q: (f64, f64), r: (f64, f64)) -> i32 {
    let det = (p.0 - r.0) * (q.1 - r.1) - (p.1 - r.1) * (q.0 - r.0);
    (det > 0.0) as i32 - (det < 0.0) as i32
}

/// sgl's `raycast_fast` of the segment `prev`-`next` and the vertex `v`: 0 none, 1 a crossing,
/// 2 the boundary.
fn raycast(prev: (f64, f64), next: (f64, f64), v: (f64, f64)) -> u32 {
    if prev.0 < v.0 && next.0 < v.0 {
        return 0;
    }
    if next.0 == v.0 && next.1 == v.1 {
        return 2;
    }
    if prev.1 == v.1 && next.1 == v.1 {
        let (lo, hi) = if prev.0 > next.0 {
            (next.0, prev.0)
        } else {
            (prev.0, next.0)
        };
        return if lo <= v.0 && v.0 <= hi { 2 } else { 0 };
    }
    if (prev.1 > v.1 && next.1 <= v.1) || (next.1 > v.1 && prev.1 <= v.1) {
        let mut side = orient(prev, next, v);
        if side == 0 {
            return 2;
        }
        if next.1 < prev.1 {
            side = -side;
        }
        if side > 0 {
            return 1;
        }
    }
    0
}

/// sgl's `vertex_in_ring`: 0 exterior, 1 interior, 2 boundary.
fn in_ring(v: (f64, f64), ring: &[(f64, f64)]) -> u32 {
    let mut crossings = 0u32;
    for pair in ring.windows(2) {
        match raycast(pair[0], pair[1], v) {
            2 => return 2,
            c => crossings += c,
        }
    }
    crossings % 2
}

/// sgl's `vertex_segment_distance`.
fn segment_distance(p: (f64, f64), v: (f64, f64), w: (f64, f64)) -> f64 {
    let (dx, dy) = (v.0 - w.0, v.1 - w.1);
    let l2 = dx * dx + dy * dy;
    if l2 == 0.0 {
        let (a, b) = (p.0 - v.0, p.1 - v.1);
        return (a * a + b * b).sqrt();
    }
    let t = ((p.0 - v.0) * (w.0 - v.0) + (p.1 - v.1) * (w.1 - v.1)) / l2;
    // sgl math::min / math::max: `a < b ? a : b`, `a > b ? a : b`.
    let t = if 1.0 < t { 1.0 } else { t };
    let t = if 0.0 > t { 0.0 } else { t };
    let x = v.0 + t * (w.0 - v.0);
    let y = v.1 + t * (w.1 - v.1);
    let (a, b) = (p.0 - x, p.1 - y);
    (a * a + b * b).sqrt()
}

/// sgl's `distance_point_lines`: the smallest segment distance, `e < d ? e : d` from +infinity.
fn lines_distance(p: (f64, f64), ring: &[(f64, f64)]) -> f64 {
    let mut d = f64::INFINITY;
    for pair in ring.windows(2) {
        let e = segment_distance(p, pair[0], pair[1]);
        if e < d {
            d = e;
        }
    }
    d
}

/// S2b: DuckDB's `ST_Distance` of a point and a POLYGON (sgl `distance_point_polyg`): outside the
/// shell the distance to it; inside, the distance to the first hole that does not leave the
/// point outside; otherwise (inside, or on the shell) 0.
pub fn polygon_distance(p: (f64, f64), rings: &[Vec<(f64, f64)>]) -> f64 {
    match in_ring(p, &rings[0]) {
        0 => lines_distance(p, &rings[0]),
        1 => rings[1..]
            .iter()
            .find(|hole| in_ring(p, hole) != 0)
            .map_or(0.0, |hole| lines_distance(p, hole)),
        _ => 0.0,
    }
}

/// S2b: DuckDB's `ST_DWithin(point, polygon, limit)` (a constant distance): the distance of
/// [`polygon_distance`] at most `limit`; false for POINT EMPTY.
pub fn polygon_dwithin(point: Point, rings: &[Vec<(f64, f64)>], limit: f64) -> bool {
    match point {
        Point::Empty => false,
        Point::At(x, y) => polygon_distance((x, y), rings) <= limit,
    }
}

/// A spatial function.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Kind {
    GeomFromWkb,
    GeomFromText,
    X,
    Y,
    Distance,
    DWithin,
    Within,
    Intersects,
}

const KINDS: [Kind; 8] = [
    Kind::GeomFromWkb,
    Kind::GeomFromText,
    Kind::X,
    Kind::Y,
    Kind::Distance,
    Kind::DWithin,
    Kind::Within,
    Kind::Intersects,
];

impl Kind {
    /// The written name (DataFusion lowercases `ST_X`).
    fn written(self) -> &'static str {
        match self {
            Kind::GeomFromWkb => "st_geomfromwkb",
            Kind::GeomFromText => "st_geomfromtext",
            Kind::X => "st_x",
            Kind::Y => "st_y",
            Kind::Distance => "st_distance",
            Kind::DWithin => "st_dwithin",
            Kind::Within => "st_within",
            Kind::Intersects => "st_intersects",
        }
    }

    /// The name of the lowered function that GQE evaluates (`ST_GeomFromText` is folded).
    fn lowered(self) -> Option<&'static str> {
        match self {
            Kind::GeomFromWkb => Some("gqe_st_geomfromwkb"),
            Kind::GeomFromText => None,
            Kind::X => Some("gqe_st_x"),
            Kind::Y => Some("gqe_st_y"),
            Kind::Distance => Some("gqe_st_distance"),
            Kind::DWithin => Some("gqe_st_dwithin"),
            Kind::Within => Some("gqe_st_within"),
            Kind::Intersects => Some("gqe_st_intersects"),
        }
    }

    fn of_written(name: &str) -> Option<Kind> {
        KINDS.into_iter().find(|k| k.written() == name)
    }

    /// The number of geometry arguments of a consumer (`ST_X` ... `ST_Intersects`); 0 otherwise.
    fn geometries(self) -> usize {
        match self {
            Kind::X | Kind::Y => 1,
            Kind::Distance | Kind::DWithin | Kind::Within | Kind::Intersects => 2,
            Kind::GeomFromWkb | Kind::GeomFromText => 0,
        }
    }
}

/// The prefix of the lowered functions, which SQL cannot call.
const LOWERED_PREFIX: &str = "gqe_st_";

/// A spatial function: written (DataFusion's planning, geometries as WKB `Binary`; constant
/// folding of `ST_GeomFromText`) or lowered (the plan for GQE, geometries as L3 strings). Its
/// DataFusion evaluation is for gqe-cli's test server and the folding; GQE evaluates the lowered
/// functions in eval.cpp.
#[derive(Debug, PartialEq, Eq, Hash)]
pub struct SpatialFunction {
    kind: Kind,
    lowered: bool,
    signature: Signature,
}

impl SpatialFunction {
    fn new(kind: Kind, lowered: bool) -> Self {
        let geometry = match lowered {
            true => DataType::Utf8,
            false => DataType::Binary,
        };
        let types = match kind {
            Kind::GeomFromWkb | Kind::GeomFromText => vec![DataType::Utf8],
            Kind::X | Kind::Y => vec![geometry],
            Kind::Distance | Kind::Within | Kind::Intersects => vec![geometry.clone(), geometry],
            Kind::DWithin => vec![geometry.clone(), geometry, DataType::Float64],
        };
        let signature = match lowered {
            true => Signature::any(types.len(), Volatility::Immutable),
            false => Signature::exact(types, Volatility::Immutable),
        };
        Self {
            kind,
            lowered,
            signature,
        }
    }
}

/// The geometry of row `row` of a WKB (`Binary`) or L3 (string) array; None for NULL.
fn geometry_at(array: &ArrayRef, row: usize) -> Result<Option<Point>> {
    if array.is_null(row) {
        return Ok(None);
    }
    let bytes = match array.data_type() {
        DataType::Binary => Ok(array.as_binary::<i32>().value(row).to_vec()),
        DataType::LargeBinary => Ok(array.as_binary::<i64>().value(row).to_vec()),
        DataType::BinaryView => Ok(array.as_binary_view().value(row).to_vec()),
        DataType::Utf8 => text_blob(array.as_string::<i32>().value(row).as_bytes()),
        DataType::LargeUtf8 => text_blob(array.as_string::<i64>().value(row).as_bytes()),
        DataType::Utf8View => text_blob(array.as_string_view().value(row).as_bytes()),
        other => return exec_err!("a geometry of type {other}"),
    }
    .or_else(|e| exec_err!("{e}"))?;
    wkb_point(&bytes).map(Some).or_else(|e| exec_err!("{e}"))
}

/// The reason of a value that `ST_Within` and `ST_Intersects` do not take.
fn predicate_error<T>(reason: String) -> Result<T> {
    exec_err!(
        "GQE supports ST_Within and ST_Intersects only of a 2D POINT and a POLYGON or \
         MULTIPOLYGON of closed rings of at least 3 finite points (the rule-L3 text of their WKB), \
         not {reason}"
    )
}

/// The WKB bytes of row `row` of a WKB (`Binary`) or L3 (string) array; None for NULL.
fn wkb_at(array: &ArrayRef, row: usize) -> Result<Option<Vec<u8>>> {
    if array.is_null(row) {
        return Ok(None);
    }
    match array.data_type() {
        DataType::Binary => Ok(array.as_binary::<i32>().value(row).to_vec()),
        DataType::LargeBinary => Ok(array.as_binary::<i64>().value(row).to_vec()),
        DataType::BinaryView => Ok(array.as_binary_view().value(row).to_vec()),
        DataType::Utf8 => text_blob(array.as_string::<i32>().value(row).as_bytes()),
        DataType::LargeUtf8 => text_blob(array.as_string::<i64>().value(row).as_bytes()),
        DataType::Utf8View => text_blob(array.as_string_view().value(row).as_bytes()),
        other => return exec_err!("a geometry of type {other}"),
    }
    .map(Some)
    .or_else(predicate_error)
}

/// The point argument of `ST_Within` and `ST_Intersects` at `row`: None for NULL, Some(None)
/// for POINT EMPTY, else its finite coordinates.
#[allow(clippy::type_complexity)]
fn predicate_point_at(array: &ArrayRef, row: usize) -> Result<Option<Option<(f64, f64)>>> {
    let Some(bytes) = wkb_at(array, row)? else {
        return Ok(None);
    };
    match wkb_point(&bytes) {
        Ok(Point::Empty) => Ok(Some(None)),
        Ok(Point::At(x, y)) if x.is_finite() && y.is_finite() => Ok(Some(Some((x, y)))),
        Ok(Point::At(..)) => predicate_error("a POINT with a coordinate that is not finite".into()),
        Err(e) => predicate_error(format!("a first argument that is not a 2D POINT: {e}")),
    }
}

/// The polygonal argument of `ST_Within` and `ST_Intersects` at `row`; None for NULL.
fn predicate_polygonal_at(
    array: &ArrayRef,
    row: usize,
) -> Result<Option<crate::spatial_polygons::Polygonal>> {
    let Some(bytes) = wkb_at(array, row)? else {
        return Ok(None);
    };
    crate::spatial_polygons::wkb_polygonal(&bytes)
        .map(Some)
        .or_else(|e| predicate_error(format!("a second argument with {e}")))
}

/// The text of row `row` of a string array; None for NULL.
fn text_at(array: &ArrayRef, row: usize) -> Result<Option<String>> {
    if array.is_null(row) {
        return Ok(None);
    }
    Ok(Some(match array.data_type() {
        DataType::Utf8 => array.as_string::<i32>().value(row).to_string(),
        DataType::LargeUtf8 => array.as_string::<i64>().value(row).to_string(),
        DataType::Utf8View => array.as_string_view().value(row).to_string(),
        other => return exec_err!("a text of type {other}"),
    }))
}

impl ScalarUDFImpl for SpatialFunction {
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn name(&self) -> &str {
        match self.lowered {
            true => self.kind.lowered().unwrap_or("gqe_st_unlowered"),
            false => self.kind.written(),
        }
    }

    fn signature(&self) -> &Signature {
        &self.signature
    }

    fn return_type(&self, _arg_types: &[DataType]) -> Result<DataType> {
        Ok(match self.kind {
            Kind::GeomFromWkb | Kind::GeomFromText if self.lowered => DataType::Utf8,
            Kind::GeomFromWkb | Kind::GeomFromText => DataType::Binary,
            Kind::X | Kind::Y | Kind::Distance => DataType::Float64,
            Kind::DWithin | Kind::Within | Kind::Intersects => DataType::Boolean,
        })
    }

    fn invoke_with_args(&self, args: ScalarFunctionArgs) -> Result<ColumnarValue> {
        let rows = args.number_rows;
        let arrays = args
            .args
            .iter()
            .map(|a| a.to_array(rows))
            .collect::<Result<Vec<ArrayRef>>>()?;
        let array: ArrayRef = match self.kind {
            Kind::GeomFromWkb => {
                let mut out_text = StringBuilder::new();
                let mut out_wkb = BinaryBuilder::new();
                for row in 0..rows {
                    let Some(text) = text_at(&arrays[0], row)? else {
                        out_text.append_null();
                        out_wkb.append_null();
                        continue;
                    };
                    let bytes = text_blob(text.as_bytes()).or_else(|e| exec_err!("{e}"))?;
                    // S2: a POINT, a POLYGON or a MULTIPOLYGON (the consumers check the type).
                    if let Err(e) = wkb_point(&bytes) {
                        crate::spatial_polygons::wkb_polygonal(&bytes).or_else(|p| {
                            exec_err!(
                                "GQE supports ST_GeomFromWKB only of a 2D POINT, a POLYGON or a \
                                 MULTIPOLYGON (ST_Within and ST_Intersects only of a 2D POINT and \
                                 a POLYGON or MULTIPOLYGON), not a value with {p} ({e})"
                            )
                        })?;
                    }
                    out_text.append_value(&text);
                    out_wkb.append_value(&bytes);
                }
                match self.lowered {
                    true => Arc::new(out_text.finish()),
                    false => Arc::new(out_wkb.finish()),
                }
            }
            Kind::GeomFromText => {
                let mut out = BinaryBuilder::new();
                for row in 0..rows {
                    match text_at(&arrays[0], row)? {
                        None => out.append_null(),
                        Some(text) => match wkt_geometry(&text) {
                            Some(wkb) => out.append_value(wkb),
                            None => {
                                return exec_err!(
                                    "GQE supports ST_GeomFromText only of a POINT or POLYGON \
                                     literal, not '{text}'"
                                );
                            }
                        },
                    }
                }
                Arc::new(out.finish())
            }
            Kind::X | Kind::Y => {
                let mut out = Float64Builder::new();
                for row in 0..rows {
                    match geometry_at(&arrays[0], row)? {
                        Some(Point::At(x, y)) => {
                            out.append_value(if self.kind == Kind::X { x } else { y })
                        }
                        _ => out.append_null(),
                    }
                }
                Arc::new(out.finish())
            }
            Kind::Distance => {
                let mut out = Float64Builder::new();
                for row in 0..rows {
                    match (geometry_at(&arrays[0], row)?, geometry_at(&arrays[1], row)?) {
                        (Some(a), Some(b)) => out.append_value(distance(a, b)),
                        _ => out.append_null(),
                    }
                }
                Arc::new(out.finish())
            }
            Kind::DWithin => {
                let limits = arrays[2].as_primitive::<datafusion::arrow::datatypes::Float64Type>();
                let mut out = BooleanBuilder::new();
                for row in 0..rows {
                    // S2b: a constant POLYGON with a point (either order).
                    let polygon = |array: &ArrayRef| -> Result<Option<Vec<Vec<(f64, f64)>>>> {
                        Ok(wkb_at(array, row)?.and_then(|bytes| constant_polygon(&bytes)))
                    };
                    let limit = limits.is_valid(row).then(|| limits.value(row));
                    let value = match (polygon(&arrays[0])?, polygon(&arrays[1])?) {
                        (Some(rings), None) => geometry_at(&arrays[1], row)?
                            .zip(limit)
                            .map(|(p, limit)| polygon_dwithin(p, &rings, limit)),
                        (None, Some(rings)) => geometry_at(&arrays[0], row)?
                            .zip(limit)
                            .map(|(p, limit)| polygon_dwithin(p, &rings, limit)),
                        (Some(_), Some(_)) => {
                            return exec_err!("GQE supports ST_DWithin of at most one POLYGON");
                        }
                        (None, None) => match (
                            geometry_at(&arrays[0], row)?,
                            geometry_at(&arrays[1], row)?,
                            limit,
                        ) {
                            (Some(a), Some(b), Some(limit)) => Some(dwithin(a, b, limit)),
                            _ => None,
                        },
                    };
                    out.append_option(value);
                }
                Arc::new(out.finish())
            }
            Kind::Within | Kind::Intersects => {
                let mut out = BooleanBuilder::new();
                for row in 0..rows {
                    match (
                        predicate_point_at(&arrays[0], row)?,
                        predicate_polygonal_at(&arrays[1], row)?,
                    ) {
                        (Some(point), Some(geometry)) => {
                            let (within, intersects) =
                                crate::spatial_polygons::predicates(point, &geometry);
                            out.append_value(match self.kind {
                                Kind::Within => within,
                                _ => intersects,
                            })
                        }
                        _ => out.append_null(),
                    }
                }
                Arc::new(out.finish())
            }
        };
        Ok(ColumnarValue::Array(array))
    }
}

/// The written and the lowered spatial functions, for `functions::register_gqe_functions`.
pub fn spatial_udfs() -> Vec<ScalarUDF> {
    let mut udfs = vec![];
    for kind in KINDS {
        udfs.push(ScalarUDF::new_from_impl(SpatialFunction::new(kind, false)));
        if kind.lowered().is_some() {
            udfs.push(ScalarUDF::new_from_impl(SpatialFunction::new(kind, true)));
        }
    }
    udfs
}

/// Rejects a statement that calls a lowered function (`gqe_st_*`): only the lowering may.
pub fn check_statement_functions(
    statement: &datafusion::sql::sqlparser::ast::Statement,
) -> Result<()> {
    use datafusion::sql::sqlparser::ast::{Expr as SqlExpr, ObjectNamePart, visit_expressions};
    use std::ops::ControlFlow;
    let found = visit_expressions(statement, |expr| match expr {
        SqlExpr::Function(f) => {
            let name = match f.name.0.last() {
                Some(ObjectNamePart::Identifier(ident)) => ident.value.to_ascii_lowercase(),
                Some(part) => part.to_string().to_ascii_lowercase(),
                None => String::new(),
            };
            match name.starts_with(LOWERED_PREFIX) {
                true => ControlFlow::Break(name),
                false => ControlFlow::Continue(()),
            }
        }
        _ => ControlFlow::Continue(()),
    });
    match found {
        ControlFlow::Break(name) => {
            plan_err!("GQE plans {name} only for the spatial functions (ST_X, ...)")
        }
        ControlFlow::Continue(()) => Ok(()),
    }
}

fn strip_alias(e: &Expr) -> &Expr {
    match e {
        Expr::Alias(alias) => strip_alias(&alias.expr),
        e => e,
    }
}

/// The spatial function that `e` calls, if any.
fn spatial_call(e: &Expr) -> Option<(Kind, &[Expr])> {
    match e {
        Expr::ScalarFunction(f) => Kind::of_written(f.name()).map(|k| (k, f.args.as_slice())),
        _ => None,
    }
}

const MAX_DEPTH: usize = 128;

/// Where output column `index` of `plan` comes from, through the nodes that pass a row's values
/// through unchanged.
enum Origin<'a> {
    /// A column of a scan.
    Scan(&'a Field),
    /// The expression of a projection, over the plan that its columns refer to.
    Computed(&'a Expr, &'a LogicalPlan),
    /// A value that a node computes (an aggregate, a window function, a join mark) or the output
    /// of a node that reads all its input columns (a union, a DISTINCT; the L3 guard checks those
    /// inputs), or of a relation without a scan.
    Other,
    /// Not traced: deeper than [`MAX_DEPTH`], a column that does not resolve, or another node.
    /// Never a geometry source; the L3 guard treats it as an L3 column (Codex review-spatial-r2).
    Unknown,
}

fn origin(plan: &LogicalPlan, index: usize, depth: usize) -> Origin<'_> {
    if depth > MAX_DEPTH {
        return Origin::Unknown;
    }
    match plan {
        LogicalPlan::Projection(p) => match p.expr.get(index) {
            Some(e) => match strip_alias(e) {
                Expr::Column(c) => match p.input.schema().index_of_column(c) {
                    Ok(i) => origin(&p.input, i, depth + 1),
                    Err(_) => Origin::Unknown,
                },
                _ => Origin::Computed(e, &p.input),
            },
            None => Origin::Unknown,
        },
        LogicalPlan::Filter(_)
        | LogicalPlan::Sort(_)
        | LogicalPlan::Limit(_)
        | LogicalPlan::SubqueryAlias(_) => origin(plan.inputs()[0], index, depth + 1),
        LogicalPlan::Window(w) => match index < w.input.schema().fields().len() {
            true => origin(&w.input, index, depth + 1),
            false => match index < w.schema.fields().len() {
                true => Origin::Other,
                false => Origin::Unknown,
            },
        },
        LogicalPlan::Join(j) => {
            use datafusion::logical_expr::JoinType;
            let left = j.left.schema().fields().len();
            let right = j.right.schema().fields().len();
            // Semi, anti and mark joins output one side (and the mark).
            let (side, side_len) = match j.join_type {
                JoinType::LeftSemi | JoinType::LeftAnti | JoinType::LeftMark => (&j.left, left),
                JoinType::RightSemi | JoinType::RightAnti | JoinType::RightMark => {
                    (&j.right, right)
                }
                _ => {
                    if j.schema.fields().len() != left + right {
                        return Origin::Unknown;
                    }
                    return match index < left {
                        true => origin(&j.left, index, depth + 1),
                        false => origin(&j.right, index - left, depth + 1),
                    };
                }
            };
            match (index < side_len, index < j.schema.fields().len()) {
                (true, _) => origin(side, index, depth + 1),
                // The mark.
                (false, true) => Origin::Other,
                (false, false) => Origin::Unknown,
            }
        }
        LogicalPlan::TableScan(scan) => match index < scan.projected_schema.fields().len() {
            true => Origin::Scan(scan.projected_schema.field(index)),
            false => Origin::Unknown,
        },
        LogicalPlan::Aggregate(_)
        | LogicalPlan::Union(_)
        | LogicalPlan::Distinct(_)
        | LogicalPlan::Values(_)
        | LogicalPlan::EmptyRelation(_) => Origin::Other,
        _ => Origin::Unknown,
    }
}

/// The plan that the expressions of `node` refer to: its only input, or the node itself (a join's
/// conditions refer to both sides).
fn scope(node: &LogicalPlan) -> &LogicalPlan {
    match node.inputs().as_slice() {
        [input] => input,
        _ => node,
    }
}

/// Whether the column `e` (under aliases) is a column whose source is a BLOB loaded by rule L3.
fn is_l3_blob(e: &Expr, scope: &LogicalPlan) -> bool {
    let Expr::Column(c) = strip_alias(e) else {
        return false;
    };
    let Ok(index) = scope.schema().index_of_column(c) else {
        return false;
    };
    is_l3_output(scope, index)
}

/// Whether output column `index` of `plan` is a BLOB column loaded by rule L3, passed through.
fn is_l3_output(plan: &LogicalPlan, index: usize) -> bool {
    let Origin::Scan(field) = origin(plan, index, 0) else {
        return false;
    };
    is_l3_field(field)
}

/// For the L3 guard ([`check_l3_uses`]): whether output column `index` of `plan` may be an L3
/// column, that is, it is one or its origin is not traced (fail closed).
fn may_be_l3_output(plan: &LogicalPlan, index: usize) -> bool {
    match origin(plan, index, 0) {
        Origin::Scan(field) => is_l3_field(field),
        Origin::Unknown => true,
        Origin::Computed(..) | Origin::Other => false,
    }
}

fn is_l3_field(field: &Field) -> bool {
    let metadata = field.metadata();
    let get = |k: &str| metadata.get(k).map(String::as_str);
    field.data_type() == &DataType::Utf8
        && get(crate::guard::SOURCE_TYPE_KEY) == Some("BLOB")
        && get(crate::guard::LOAD_RULE_KEY) == Some("L3")
        && get(crate::guard::GQE_TYPE_KEY) == Some("VARCHAR")
}

/// Whether the geometry argument `e` is `ST_GeomFromWKB(...)`, `ST_GeomFromText(...)` (checked on
/// their own) or a column defined by one of them, through pass-through nodes.
fn is_geometry_source(e: &Expr, scope: &LogicalPlan, depth: usize) -> bool {
    if depth > MAX_DEPTH {
        return false;
    }
    match strip_alias(e) {
        e if matches!(
            spatial_call(e),
            Some((Kind::GeomFromWkb | Kind::GeomFromText, _))
        ) =>
        {
            true
        }
        Expr::Column(c) => match scope.schema().index_of_column(c) {
            Ok(index) => match origin(scope, index, 0) {
                Origin::Computed(d, s) => is_geometry_source(d, s, depth + 1),
                _ => false,
            },
            Err(_) => false,
        },
        _ => false,
    }
}

fn refuse_l3<T>(what: impl std::fmt::Display) -> Result<T> {
    plan_err!(
        "GQE supports a BLOB column (loaded as its text by rule L3) only as the argument of \
         ST_GeomFromWKB, not {what}"
    )
}

/// Codex review-spatial-r1 F4: GQE holds a BLOB column as its L3 text (`\xNN` escapes), so its
/// value, length, order and comparisons are the text's, not DuckDB's bytes. In the optimized plan
/// such a column is read only as the argument of `ST_GeomFromWKB`, carried as a bare column
/// through projections and the nodes that pass rows through, and not output.
fn check_l3_uses(plan: &LogicalPlan) -> Result<()> {
    // Without an L3 column in any scan there is nothing to guard.
    let mut l3 = false;
    plan.apply_with_subqueries(|node| {
        if let LogicalPlan::TableScan(scan) = node {
            l3 |= scan
                .projected_schema
                .fields()
                .iter()
                .any(|f| is_l3_field(f));
        }
        Ok(match l3 {
            true => TreeNodeRecursion::Stop,
            false => TreeNodeRecursion::Continue,
        })
    })?;
    if !l3 {
        return Ok(());
    }
    for (index, field) in plan.schema().fields().iter().enumerate() {
        if may_be_l3_output(plan, index) {
            return refuse_l3(format!("the output column {}", field.name()));
        }
    }
    plan.apply_with_subqueries(|node| {
        // The nodes that read every column of their inputs without expressions.
        if matches!(
            node,
            LogicalPlan::Union(_)
                | LogicalPlan::Distinct(_)
                | LogicalPlan::RecursiveQuery(_)
                | LogicalPlan::Extension(_)
        ) {
            for input in node.inputs() {
                for (index, field) in input.schema().fields().iter().enumerate() {
                    if may_be_l3_output(input, index) {
                        return refuse_l3(format!("{} in {}", field.name(), node.display()));
                    }
                }
            }
        }
        let projection = matches!(node, LogicalPlan::Projection(_));
        node.apply_expressions(|expr| {
            check_l3_expr(expr, node, projection)?;
            Ok(TreeNodeRecursion::Continue)
        })
    })
    .map(|_| ())
}

/// Whether the column `e` (under aliases), an expression of `node`, is an L3 column (`strict`) or
/// may be one (otherwise: an untraced or unresolved column too). A join's expressions refer to
/// either input (the schema of a semi or anti join holds one side).
fn is_l3_column_of(e: &Expr, node: &LogicalPlan, strict: bool) -> bool {
    let Expr::Column(c) = strip_alias(e) else {
        return false;
    };
    let scopes: Vec<&LogicalPlan> = match node {
        LogicalPlan::Join(join) => vec![&join.left, &join.right],
        node => vec![scope(node)],
    };
    let mut resolved = false;
    for scope in scopes {
        if let Ok(index) = scope.schema().index_of_column(c) {
            resolved = true;
            let l3 = match strict {
                true => is_l3_output(scope, index),
                false => may_be_l3_output(scope, index),
            };
            if l3 {
                return true;
            }
        }
    }
    !strict && !resolved
}

/// The uses of L3 columns in `e`, an expression of `node` ([`check_l3_uses`]); `carried`: `e` is
/// a projected expression.
fn check_l3_expr(e: &Expr, node: &LogicalPlan, carried: bool) -> Result<()> {
    if let Some((Kind::GeomFromWkb, [arg])) = spatial_call(e) {
        if is_l3_column_of(arg, node, true) {
            return Ok(());
        }
    }
    let subquery = match e {
        Expr::Alias(alias) => return check_l3_expr(&alias.expr, node, carried),
        Expr::Column(_) if is_l3_column_of(e, node, false) => {
            return match carried {
                true => Ok(()),
                false => refuse_l3(e),
            };
        }
        Expr::ScalarSubquery(subquery) => Some(subquery),
        Expr::InSubquery(in_subquery) => Some(&in_subquery.subquery),
        _ => None,
    };
    if let Some(subquery) = subquery {
        let plan = subquery.subquery.as_ref();
        if (0..plan.schema().fields().len()).any(|index| may_be_l3_output(plan, index)) {
            return refuse_l3(e);
        }
    }
    let mut result = Ok(());
    e.apply_children(|child| {
        result = check_l3_expr(child, node, false);
        Ok(match result.is_ok() {
            true => TreeNodeRecursion::Continue,
            false => TreeNodeRecursion::Stop,
        })
    })?;
    result
}

/// Whether `plan` returns at most one row whatever its input: a LIMIT of at most one row, a
/// sort that keeps at most one row, or an aggregate without grouping keys, under projections,
/// filters, sorts and aliases (Codex review-spatial-r1 F2: DataFusion decorrelates a scalar
/// subquery into a keyless LEFT join without DuckDB's check that it returns at most one row).
fn at_most_one_row(plan: &LogicalPlan, depth: usize) -> bool {
    use datafusion::logical_expr::FetchType;
    if depth > MAX_DEPTH {
        return false;
    }
    match plan {
        LogicalPlan::Limit(limit) => {
            matches!(limit.get_fetch_type(), Ok(FetchType::Literal(Some(n))) if n <= 1)
                || at_most_one_row(&limit.input, depth + 1)
        }
        LogicalPlan::Sort(sort) => {
            sort.fetch.is_some_and(|n| n <= 1) || at_most_one_row(&sort.input, depth + 1)
        }
        LogicalPlan::Aggregate(aggregate) => aggregate.group_expr.is_empty(),
        LogicalPlan::Projection(_) | LogicalPlan::Filter(_) | LogicalPlan::SubqueryAlias(_) => {
            at_most_one_row(plan.inputs()[0], depth + 1)
        }
        _ => false,
    }
}

/// Whether `e` is a scalar subquery of one geometry column ([`is_geometry_source`]; q02); whether
/// it returns at most one row is checked apart ([`at_most_one_row`]).
fn is_subquery_geometry(e: &Expr) -> bool {
    match strip_alias(e) {
        Expr::ScalarSubquery(subquery) => {
            let plan = subquery.subquery.as_ref();
            plan.schema().fields().len() == 1
                && match origin(plan, 0, 0) {
                    Origin::Computed(d, s) => is_geometry_source(d, s, 1),
                    _ => false,
                }
        }
        _ => false,
    }
}

/// Every spatial call of `plan` and its subqueries with the node that holds it.
fn for_each_call(
    plan: &LogicalPlan,
    mut f: impl FnMut(&LogicalPlan, &Expr, Kind, &[Expr]) -> Result<()>,
) -> Result<()> {
    plan.apply_with_subqueries(|node| {
        node.apply_expressions(|expr| {
            expr.apply(|e| {
                if let Some((kind, args)) = spatial_call(e) {
                    f(node, e, kind, args)?;
                }
                Ok(TreeNodeRecursion::Continue)
            })
        })
    })
    .map(|_| ())
}

/// The analyzed plan (before DataFusion folds and moves expressions): the arguments of every
/// spatial call. [`crate::validate::gqe_plan`] calls it after the G-CF check.
pub fn check_coerced(plan: &LogicalPlan) -> Result<()> {
    for_each_call(plan, |node, e, kind, args| {
        // S2: ST_Within and ST_Intersects (of ST_GeomFromWKB) may be a join condition;
        // check_optimized decides which.
        let predicate = matches!(kind, Kind::Within | Kind::Intersects);
        if matches!(node, LogicalPlan::Join(_)) && !(predicate || kind == Kind::GeomFromWkb) {
            return plan_err!(
                "GQE does not support the spatial function {} in a join condition: {e}",
                kind.written()
            );
        }
        let scope = scope(node);
        match kind {
            Kind::GeomFromWkb => match args {
                [arg] if is_l3_blob(arg, scope) => Ok(()),
                _ => plan_err!(
                    "GQE supports ST_GeomFromWKB only of a BLOB column (loaded as its text by \
                     rule L3), not {e}"
                ),
            },
            Kind::GeomFromText => match args.iter().map(strip_alias).collect::<Vec<_>>()[..] {
                [Expr::Literal(ScalarValue::Utf8(Some(text)), _)]
                    if wkt_geometry(text).is_some() =>
                {
                    Ok(())
                }
                _ => plan_err!(
                    "GQE supports ST_GeomFromText only of a literal 'POINT (x y)', 'POINT EMPTY' \
                     or 'POLYGON ((x y, ...), ...)' (closed rings, at most \
                     {MAX_POLYGON_RINGS} rings and {MAX_POLYGON_VERTICES} points) with plain \
                     decimal coordinates, not {e}"
                ),
            },
            _ => {
                for arg in &args[..kind.geometries().min(args.len())] {
                    if predicate && is_subquery_geometry(arg) {
                        let Expr::ScalarSubquery(subquery) = strip_alias(arg) else {
                            unreachable!("is_subquery_geometry holds only for a scalar subquery");
                        };
                        if !at_most_one_row(&subquery.subquery, 0) {
                            return plan_err!(
                                "GQE supports a scalar subquery of a geometry only when it \
                                 returns at most one row (a LIMIT 1 or an aggregate without \
                                 GROUP BY), not {arg}"
                            );
                        }
                        continue;
                    }
                    if !is_geometry_source(arg, scope, 0) {
                        return plan_err!(
                            "GQE supports the geometry argument of {} only as ST_GeomFromWKB of a \
                             BLOB column or ST_GeomFromText of a POINT literal, not {arg}",
                            kind.written()
                        );
                    }
                }
                Ok(())
            }
        }
    })
}

fn is_binary(t: &DataType) -> bool {
    matches!(
        t,
        DataType::Binary
            | DataType::LargeBinary
            | DataType::BinaryView
            | DataType::FixedSizeBinary(_)
    )
}

/// The merged schema of `node`'s inputs (its own for a scan), as G-CF reads expression types.
fn expression_schema(node: &LogicalPlan) -> DFSchema {
    match node.inputs().as_slice() {
        [] => node.schema().as_ref().clone(),
        [first, rest @ ..] => {
            let mut schema = first.schema().as_ref().clone();
            for input in rest {
                schema.merge(input.schema());
            }
            schema
        }
    }
}

/// Whether `e` is a WKB literal (a folded `ST_GeomFromText`; [`check_coerced`] admits no other).
fn wkb_literal(e: &Expr) -> Option<&[u8]> {
    match strip_alias(e) {
        Expr::Literal(ScalarValue::Binary(Some(bytes)), _) => Some(bytes.as_slice()),
        _ => None,
    }
}

/// The checks of the optimized plan ([`lower_spatial`]): where a geometry may be, and the S1
/// forms of the calls.
fn check_optimized(plan: &LogicalPlan) -> Result<()> {
    if plan
        .schema()
        .fields()
        .iter()
        .any(|f| is_binary(f.data_type()))
    {
        return plan_err!(
            "GQE does not output geometry values (only ST_X, ST_Y, ST_Distance and ST_DWithin of \
             them)"
        );
    }
    plan.apply_with_subqueries(|node| {
        let carrier = matches!(
            node,
            LogicalPlan::Projection(_)
                | LogicalPlan::Filter(_)
                | LogicalPlan::Sort(_)
                | LogicalPlan::Limit(_)
                | LogicalPlan::SubqueryAlias(_)
                | LogicalPlan::Join(_)
                | LogicalPlan::Window(_)
                | LogicalPlan::TableScan(_)
        );
        if !carrier
            && node
                .schema()
                .fields()
                .iter()
                .any(|f| is_binary(f.data_type()))
        {
            return plan_err!(
                "GQE passes a geometry only through projections, filters, sorts, limits and \
                 joins, not through {}",
                node.display()
            );
        }
        let schema = expression_schema(node);
        let projection = matches!(node, LogicalPlan::Projection(_));
        // S2: the spatial join's predicate (checked by spatial_join_predicate).
        let spatial = match node {
            LogicalPlan::Join(join) => spatial_join_predicate(join)?,
            _ => None,
        };
        node.apply_expressions(|expr| {
            if spatial.is_some_and(|predicate| std::ptr::eq(predicate, expr)) {
                return Ok(TreeNodeRecursion::Continue);
            }
            check_position(
                expr,
                projection,
                &schema,
                matches!(node, LogicalPlan::Join(_)),
            )?;
            Ok(TreeNodeRecursion::Continue)
        })
    })
    .map(|_| ())
}

/// The column of a geometry argument: a column, or `ST_GeomFromWKB` of a column.
fn geometry_column(arg: &Expr) -> Option<&datafusion::common::Column> {
    match strip_alias(arg) {
        Expr::Column(c) => Some(c),
        e => match spatial_call(e) {
            Some((Kind::GeomFromWkb, [inner])) => match strip_alias(inner) {
                Expr::Column(c) => Some(c),
                _ => None,
            },
            _ => None,
        },
    }
}

/// Whether the two geometry arguments `args` are columns one of each side of `join`.
fn one_of_each_side(join: &datafusion::logical_expr::Join, args: &[Expr]) -> bool {
    let [a, b] = args else {
        return false;
    };
    let (Some(a), Some(b)) = (geometry_column(a), geometry_column(b)) else {
        return false;
    };
    let side = |c: &datafusion::common::Column| match (
        join.left.schema().has_column(c),
        join.right.schema().has_column(c),
    ) {
        (true, false) => Some(true),
        (false, true) => Some(false),
        _ => None,
    };
    matches!((side(a), side(b)), (Some(x), Some(y)) if x != y)
}

/// S2: the filter of `join` if it is a spatial join (an inner join without equality keys whose
/// whole condition is `ST_Within` or `ST_Intersects` of a geometry column of each side); None if
/// its filter is not a spatial predicate; an error if it is one in another form.
fn spatial_join_predicate(join: &datafusion::logical_expr::Join) -> Result<Option<&Expr>> {
    let Some(filter) = &join.filter else {
        return Ok(None);
    };
    let Some((kind, args)) = spatial_call(strip_alias(filter)) else {
        return Ok(None);
    };
    if !matches!(kind, Kind::Within | Kind::Intersects) {
        return Ok(None);
    }
    // S2b (q10): also a LEFT join, whose unmatched left rows GQE extends with NULLs.
    let join_type = join.join_type;
    if !matches!(
        join_type,
        datafusion::logical_expr::JoinType::Inner | datafusion::logical_expr::JoinType::Left
    ) || !join.on.is_empty()
        || !one_of_each_side(join, args)
    {
        return plan_err!(
            "GQE supports {} in a join condition only as the whole condition of an inner or \
             LEFT join without equality keys, of a geometry column of each side, not {} join on \
             [{}] with {filter}",
            kind.written(),
            join.join_type,
            join.on
                .iter()
                .map(|(l, r)| format!("{l} = {r}"))
                .collect::<Vec<_>>()
                .join(", ")
        );
    }
    Ok(Some(filter))
}

/// The S1 rules of [`check_optimized`] for `e`: `top` if `e` is a whole projection expression.
fn check_position(e: &Expr, top: bool, schema: &DFSchema, join: bool) -> Result<()> {
    // A projection names its expressions.
    let e = match top {
        true => strip_alias(e),
        false => e,
    };
    if let Some((kind, args)) = spatial_call(e) {
        if join {
            return plan_err!(
                "GQE does not support the spatial function {} in a join condition: {e}",
                kind.written()
            );
        }
        match kind {
            Kind::GeomFromWkb => {
                return match top {
                    true => Ok(()),
                    false => plan_err!(
                        "GQE supports a geometry only as the argument of ST_X, ST_Y, ST_Distance \
                         or ST_DWithin, or as a projected column, not {e}"
                    ),
                };
            }
            Kind::GeomFromText => {
                return plan_err!("GQE cannot fold {e}: ST_GeomFromText only of a POINT literal");
            }
            _ => {}
        }
        let geometries = &args[..kind.geometries().min(args.len())];
        for arg in geometries {
            let arg = strip_alias(arg);
            let column =
                matches!(arg, Expr::Column(_)) && arg.get_type(schema).is_ok_and(|t| is_binary(&t));
            let wkb = matches!(spatial_call(arg), Some((Kind::GeomFromWkb, _)));
            if !(column || wkb || wkb_literal(arg).is_some()) {
                return plan_err!(
                    "GQE supports the geometry argument of {} only as ST_GeomFromWKB of a BLOB \
                     column or ST_GeomFromText of a POINT literal, not {arg}",
                    kind.written()
                );
            }
        }
        let constants = geometries
            .iter()
            .filter(|a| wkb_literal(a).is_some())
            .count();
        // S2b: a constant POLYGON only in ST_DWithin (with a point).
        let polygons = geometries
            .iter()
            .filter(|a| wkb_literal(a).is_some_and(|bytes| constant_polygon(bytes).is_some()))
            .count();
        if polygons > 0 && kind == Kind::Distance {
            return plan_err!(
                "GQE supports ST_Distance only between a geometry and a constant POINT (a \
                 constant POLYGON only in ST_DWithin), not {e}"
            );
        }
        match kind {
            Kind::X | Kind::Y if constants > 0 => {
                return plan_err!("GQE does not support {e} of a constant geometry");
            }
            Kind::Within | Kind::Intersects if constants > 0 => {
                return plan_err!(
                    "GQE supports ST_Within and ST_Intersects only of two geometry columns, not \
                     {e}"
                );
            }
            Kind::Distance | Kind::DWithin if constants != 1 => {
                return plan_err!(
                    "GQE supports {} only between a geometry and a constant POINT, not {e}",
                    kind.written()
                );
            }
            _ => {}
        }
        if kind == Kind::DWithin {
            match args.get(2).map(strip_alias) {
                Some(Expr::Literal(ScalarValue::Float64(Some(_)), _)) => {}
                _ => {
                    return plan_err!(
                        "GQE supports ST_DWithin only with a constant non-NULL distance, not {e}"
                    );
                }
            }
        }
        return Ok(());
    }
    let binary = e.get_type(schema).is_ok_and(|t| is_binary(&t));
    if binary {
        let carried = top && matches!(strip_alias(e), Expr::Column(_));
        if !carried {
            return plan_err!(
                "GQE supports a geometry only as the argument of ST_X, ST_Y, ST_Distance or \
                 ST_DWithin, or as a projected column, not {e}"
            );
        }
        return Ok(());
    }
    let mut result = Ok(());
    e.apply_children(|child| {
        result = check_position(child, false, schema, join);
        Ok(match result.is_ok() {
            true => TreeNodeRecursion::Continue,
            false => TreeNodeRecursion::Stop,
        })
    })?;
    result
}

/// `e` with the spatial calls lowered: `gqe_st_*` over L3 strings, a WKB literal as its L3 text.
fn lower_call(e: Expr) -> Result<Transformed<Expr>> {
    let Some((kind, _)) = spatial_call(&e) else {
        return Ok(Transformed::no(e));
    };
    let Expr::ScalarFunction(call) = e else {
        unreachable!("spatial_call holds only for a function call");
    };
    if kind.lowered().is_none() {
        return plan_err!("GQE cannot lower {}", Expr::ScalarFunction(call));
    }
    let args = call
        .args
        .into_iter()
        .map(|a| match wkb_literal(&a) {
            Some(bytes) => Expr::Literal(ScalarValue::Utf8(Some(blob_text(bytes))), None),
            None => a,
        })
        .collect();
    Ok(Transformed::yes(Expr::ScalarFunction(
        ScalarFunction::new_udf(
            Arc::new(ScalarUDF::new_from_impl(SpatialFunction::new(kind, true))),
            args,
        ),
    )))
}

/// S2: a filter over a keyless LEFT join without a condition whose conjunct is `ST_Within` or
/// `ST_Intersects` of a geometry column of each side (q02's scalar subquery) is an inner join on
/// that conjunct, under a filter of the other conjuncts: a row of the left side without a match
/// has NULL right columns, so the predicate is NULL and the filter drops the row.
fn spatial_left_joins(plan: LogicalPlan) -> Result<LogicalPlan> {
    use datafusion::logical_expr::utils::{conjunction, split_conjunction};
    use datafusion::logical_expr::{Filter, JoinType};
    Ok(plan
        .transform_up_with_subqueries(|node| {
            let LogicalPlan::Filter(filter) = &node else {
                return Ok(Transformed::no(node));
            };
            let LogicalPlan::Join(join) = filter.input.as_ref() else {
                return Ok(Transformed::no(node));
            };
            if join.join_type != JoinType::Left || !join.on.is_empty() || join.filter.is_some() {
                return Ok(Transformed::no(node));
            }
            let conjuncts = split_conjunction(&filter.predicate);
            let Some(at) = conjuncts.iter().position(|c| {
                matches!(spatial_call(c), Some((Kind::Within | Kind::Intersects, args))
                    if one_of_each_side(join, args))
            }) else {
                return Ok(Transformed::no(node));
            };
            let mut inner = join.clone();
            inner.join_type = JoinType::Inner;
            inner.filter = Some(conjuncts[at].clone());
            let inner = LogicalPlan::Join(inner).recompute_schema()?;
            let rest = conjuncts
                .iter()
                .enumerate()
                .filter(|(i, _)| *i != at)
                .map(|(_, c)| (*c).clone())
                .collect::<Vec<_>>();
            Ok(Transformed::yes(match conjunction(rest) {
                Some(rest) => LogicalPlan::Filter(Filter::try_new(rest, Arc::new(inner))?),
                None => inner,
            }))
        })?
        .data)
}

/// The plan for GQE ([`crate::validate::gqe_plan`], after DataFusion's optimizer): a plan without
/// spatial calls unchanged; otherwise checked ([`check_optimized`]) and lowered to the `gqe_st_*`
/// functions over L3 strings, with the schemas above them recomputed (a geometry column becomes
/// Utf8). A plan that keeps a geometry is an error.
pub fn lower_spatial(plan: LogicalPlan) -> Result<LogicalPlan> {
    check_l3_uses(&plan)?;
    let mut calls = false;
    for_each_call(&plan, |_, _, _, _| {
        calls = true;
        Ok(())
    })?;
    if !calls {
        return Ok(plan);
    }
    let plan = spatial_left_joins(plan)?;
    check_optimized(&plan)?;
    let lowered = plan
        .transform_up_with_subqueries(|node| {
            let preserver = NamePreserver::new(&node);
            let node = node
                .map_expressions(|e| {
                    let saved = preserver.save(&e);
                    Ok(e.transform_up(lower_call)?
                        .update_data(|e| saved.restore(e)))
                })?
                .data;
            node.recompute_schema().map(Transformed::yes)
        })?
        .data;
    let mut left = None;
    lowered.apply_with_subqueries(|node| {
        if node
            .schema()
            .fields()
            .iter()
            .any(|f| is_binary(f.data_type()))
        {
            left = Some(node.display().to_string());
            return Ok(TreeNodeRecursion::Stop);
        }
        node.apply_expressions(|expr| {
            expr.apply(|e| {
                if spatial_call(e).is_some() {
                    left = Some(e.to_string());
                    return Ok(TreeNodeRecursion::Stop);
                }
                Ok(TreeNodeRecursion::Continue)
            })
        })
    })?;
    match left {
        Some(what) => plan_err!("GQE cannot lower every geometry of the plan: {what}"),
        None => Ok(lowered),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Codex review-spatial-r2: the L3 guard fails closed where `origin` stops tracing (deeper
    /// than MAX_DEPTH): such a column counts as an L3 column.
    #[test]
    fn l3_guard_fails_closed_beyond_the_trace_depth() {
        use datafusion::logical_expr::{LogicalPlanBuilder, LogicalTableSource, col};
        use std::collections::HashMap;
        let l3 = HashMap::from([
            (
                crate::guard::SOURCE_TYPE_KEY.to_string(),
                "BLOB".to_string(),
            ),
            (crate::guard::LOAD_RULE_KEY.to_string(), "L3".to_string()),
            (
                crate::guard::GQE_TYPE_KEY.to_string(),
                "VARCHAR".to_string(),
            ),
        ]);
        let schema = datafusion::arrow::datatypes::Schema::new(vec![
            Field::new("k", DataType::Int64, true),
            Field::new("g", DataType::Utf8, true).with_metadata(l3),
        ]);
        let chain = |aliases: usize, column: &str| {
            let mut builder = LogicalPlanBuilder::scan(
                "t",
                Arc::new(LogicalTableSource::new(Arc::new(schema.clone()))),
                None,
            )
            .unwrap();
            for i in 0..aliases {
                builder = builder.alias(format!("a{i}")).unwrap();
            }
            builder.project(vec![col(column)]).unwrap().build().unwrap()
        };
        assert!(check_l3_uses(&chain(3, "k")).is_ok());
        let traced = check_l3_uses(&chain(3, "g")).unwrap_err().to_string();
        assert!(
            traced.contains("only as the argument of ST_GeomFromWKB"),
            "{traced}"
        );
        // Beyond the depth: refused, the L3 column and (not traced) the other one too.
        for column in ["g", "k"] {
            let deep = check_l3_uses(&chain(2 * MAX_DEPTH, column))
                .unwrap_err()
                .to_string();
            assert!(
                deep.contains("only as the argument of ST_GeomFromWKB"),
                "{deep}"
            );
        }
        // Without an L3 column in a scan nothing is guarded.
        let plain = LogicalPlanBuilder::scan(
            "t",
            Arc::new(LogicalTableSource::new(Arc::new(
                datafusion::arrow::datatypes::Schema::new(vec![Field::new(
                    "k",
                    DataType::Int64,
                    true,
                )]),
            ))),
            None,
        )
        .unwrap();
        let mut builder = plain;
        for i in 0..2 * MAX_DEPTH {
            builder = builder.alias(format!("a{i}")).unwrap();
        }
        assert!(check_l3_uses(&builder.project(vec![col("k")]).unwrap().build().unwrap()).is_ok());
    }

    #[test]
    fn blob_text_round_trips_every_byte() {
        let bytes: Vec<u8> = (0..=255u8).collect();
        let text = blob_text(&bytes);
        assert!(text.contains(" !\\x22#") && text.contains("&\\x27(") && text.contains("[\\x5C]"));
        assert!(text.contains("\\x7F\\x80") && text.contains("\\xFF"));
        assert_eq!(text_blob(text.as_bytes()).unwrap(), bytes);
        // DuckDB's cast also reads lowercase hex digits; not `\X`, a short escape or non-ASCII.
        assert_eq!(text_blob(b"\\x9f\\x9F").unwrap(), vec![0x9F, 0x9F]);
        assert!(text_blob(b"\\X9F").is_err());
        assert!(text_blob(b"\\x5").is_err());
        assert!(text_blob(b"a\\b").is_err());
        assert!(text_blob("\u{e9}".as_bytes()).is_err());
    }

    #[test]
    fn wkb_points_of_both_byte_orders() {
        // DuckDB 1.5.6: ST_X, ST_Y of these values.
        let le = point_wkb(Point::At(-111.761, 34.8697));
        assert_eq!(wkb_point(&le), Ok(Point::At(-111.761, 34.8697)));
        let mut be = vec![0u8, 0, 0, 0, 1];
        be.extend_from_slice(&1.5f64.to_be_bytes());
        be.extend_from_slice(&(-2.25f64).to_be_bytes());
        assert_eq!(wkb_point(&be), Ok(Point::At(1.5, -2.25)));
        // POINT EMPTY: both NaN, any payload, either order.
        assert_eq!(
            blob_text(&point_wkb(Point::Empty)),
            "\\x01\\x01\\x00\\x00\\x00\\x00\\x00\\x00\\x00\\x00\\x00\\xF8\\x7F\\x00\\x00\\x00\\x00\\x00\\x00\\xF8\\x7F"
        );
        let mut odd = vec![1u8, 1, 0, 0, 0];
        odd.extend_from_slice(&0x7FF0_0000_0000_0001u64.to_le_bytes());
        odd.extend_from_slice(&0xFFF8_0000_0000_0000u64.to_le_bytes());
        assert_eq!(wkb_point(&odd), Ok(Point::Empty));
        let mut half = vec![1u8, 1, 0, 0, 0];
        half.extend_from_slice(&f64::NAN.to_le_bytes());
        half.extend_from_slice(&1.0f64.to_le_bytes());
        assert!(matches!(wkb_point(&half), Ok(Point::At(x, y)) if x.is_nan() && y == 1.0));
        // Fails loudly: a trailing byte, byte order 2, POINT Z, an EWKB SRID, a LINESTRING.
        let mut long = le.clone();
        long.push(0);
        assert!(wkb_point(&long).is_err());
        let mut order = le.clone();
        order[0] = 2;
        assert!(wkb_point(&order).is_err());
        let mut z = le.clone();
        z[1..5].copy_from_slice(&1001u32.to_le_bytes());
        assert!(wkb_point(&z).is_err());
        let mut srid = le.clone();
        srid[1..5].copy_from_slice(&0x2000_0001u32.to_le_bytes());
        assert!(wkb_point(&srid).is_err());
        assert!(wkb_point(&[]).is_err());
    }

    #[test]
    fn wkt_points_of_the_grammar() {
        assert_eq!(
            wkt_point("POINT (-111.7610 34.8697)"),
            Some(Point::At(-111.761, 34.8697))
        );
        assert_eq!(wkt_point("  point(+1 .5) \n"), Some(Point::At(1.0, 0.5)));
        assert_eq!(
            wkt_point("POINT ( 1e2   -2.5E-1 )"),
            Some(Point::At(100.0, -0.25))
        );
        assert_eq!(wkt_point("POINT EMPTY"), Some(Point::Empty));
        assert_eq!(wkt_point("POINTEMPTY"), Some(Point::Empty));
        assert!(matches!(wkt_point("POINT (-0 2)"), Some(Point::At(x, _)) if x.is_sign_negative()));
        // Refused (DuckDB accepts some: trailing text, SRID, overflow to infinity, `1-2`).
        for text in [
            "POINT (1 2)extra",
            "SRID=4326;POINT (1 2)",
            "POINT (1e400 2)",
            "POINT (1-2)",
            "POINT Z (1 2 3)",
            "POINT (1 2 3)",
            "POINT (1, 2)",
            "POINT (nan 2)",
            "POINT (inf 2)",
            "POINT (0x10 2)",
            "POINT (1e 2)",
            "POINT (. 2)",
            "LINESTRING (0 0, 1 1)",
            "POINT EMPTY x",
            "",
        ] {
            assert_eq!(wkt_point(text), None, "{text}");
        }
    }

    #[test]
    fn distances_as_duckdb() {
        let p = |x, y| Point::At(x, y);
        assert_eq!(distance(p(0.0, 0.0), p(3.0, 4.0)), 5.0);
        assert!(dwithin(p(0.0, 0.0), p(3.0, 4.0), 5.0));
        assert!(!dwithin(p(0.0, 0.0), p(3.0, 4.0), 4.999999999));
        assert!(!dwithin(p(0.0, 0.0), p(0.0, 0.0), -1.0));
        // Empty: 0.0 and false (also at an infinite distance limit).
        assert_eq!(distance(Point::Empty, p(1.0, 1.0)), 0.0);
        assert!(!dwithin(Point::Empty, Point::Empty, f64::INFINITY));
        // NaN is +infinity; within an infinite limit.
        let nan = p(f64::NAN, 1.0);
        assert_eq!(distance(nan, p(0.0, 0.0)), f64::INFINITY);
        assert!(dwithin(nan, p(0.0, 0.0), f64::INFINITY));
        assert!(!dwithin(nan, p(0.0, 0.0), 1e308));
        assert_eq!(distance(p(1e308, 0.0), p(-1e308, 0.0)), f64::INFINITY);
    }
}
