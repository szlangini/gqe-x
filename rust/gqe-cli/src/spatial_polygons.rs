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

//! Spatial S2 (experiment/design/SPATIAL-DESIGN.md): `ST_Within(point, polygonal)` and
//! `ST_Intersects(point, polygonal)` as DuckDB 1.5.6 (spatial 04270fe, GEOS 3.14.1) evaluates
//! them, for gqe-cli's evaluation of the lowered functions (its test server); GQE evaluates them
//! on the GPU (`include/gqe/executor/spatial_polygons.hpp`, the same port).
//!
//! **Values.** The point is a 2D POINT WKB value ([`crate::spatial::wkb_point`]) with finite
//! coordinates, or POINT EMPTY. The polygonal geometry is a POLYGON (type 3) or MULTIPOLYGON
//! (type 6, whose parts are POLYGONs) of 2D rings, each byte order 0 or 1, every ring closed (first
//! point equal to the last) with at least 3 points of finite coordinates, and no byte after the
//! value. A POLYGON of no rings and a MULTIPOLYGON of no parts (or of empty parts only) are
//! empty. Every other value fails loudly (DuckDB fails on some, e.g. an unclosed ring, and returns
//! a value for others, e.g. a LINESTRING, a POLYGON Z or a NaN coordinate).
//!
//! **Predicates (GEOS source, cited by function).** DuckDB's `ST_Within(a, b)` is
//! `GEOSWithin_r(a, b)` and `ST_Intersects(a, b)` is `GEOSIntersects_r(a, b)`
//! (spatial `geos_module.cpp`, `geos_geometry.hpp`; prepared for a constant argument, which gives
//! the same answers for valid polygons). In GEOS 3.14.1 (`Geometry.cpp`, `SHORTCIRCUIT_PREDICATES`
//! and `USE_RELATENG`):
//! - both are false if either geometry is empty;
//! - `intersects` is false if the envelopes do not intersect; for a POLYGON that is a rectangle
//!   (`Polygon::isRectangle`: no holes, 5 points on the envelope's sides, each step axis-parallel)
//!   it is whether the envelope covers the point (`RectangleIntersects`); otherwise
//!   `RelateNG::intersects`, which locates the point with `SimplePointInAreaLocator` and is true
//!   unless the location is EXTERIOR;
//! - `within` is `RelateNG::within`: the location is INTERIOR.
//!
//! `SimplePointInAreaLocator::locateInGeometry`: EXTERIOR outside the geometry's envelope (the
//! union of the parts' shell envelopes, closed); otherwise the location in the first part (in WKB
//! order) where it is not EXTERIOR. `locatePointInSurface`: an empty part is EXTERIOR; outside the
//! shell's envelope EXTERIOR; the shell's location (`RayCrossingCounter::locatePointInRing`) if it
//! is not INTERIOR; then for each hole whose envelope covers the point, BOUNDARY on its boundary
//! and EXTERIOR in its interior; else INTERIOR. `RayCrossingCounter::countSegment` and
//! `CGAlgorithmsDD::orientationIndex` (the filter, then double-double arithmetic,
//! `DD::selfAdd` and `DD::selfMultiply`) are ported operation by operation, each rounded on its
//! own: Rust never fuses a multiply and an add, and GEOS on x86-64 without FMA does not either.

/// The location of a point relative to an area.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Location {
    Interior,
    Boundary,
    Exterior,
}

/// A double-double value (GEOS `DD`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Dd {
    pub hi: f64,
    pub lo: f64,
}

/// GEOS `DD::SPLIT`, 2^27 + 1.
const SPLIT: f64 = 134217729.0;

/// GEOS `DD::selfAdd(y)` of `a`.
pub fn dd_add(a: Dd, y: Dd) -> Dd {
    let big_s = a.hi + y.hi;
    let big_t = a.lo + y.lo;
    let mut e = big_s - a.hi;
    let f = big_t - a.lo;
    let mut s = big_s - e;
    let mut t = big_t - f;
    s = (y.hi - e) + (a.hi - s);
    t = (y.lo - f) + (a.lo - t);
    e = s + big_t;
    let big_h = big_s + e;
    let h = e + (big_s - big_h);
    e = t + h;
    let zhi = big_h + e;
    Dd {
        hi: zhi,
        lo: e + (big_h - zhi),
    }
}

/// GEOS `DD::selfMultiply(y)` of `a`.
pub fn dd_mul(a: Dd, y: Dd) -> Dd {
    let mut big_c = SPLIT * a.hi;
    let mut hx = big_c - a.hi;
    let mut c = SPLIT * y.hi;
    hx = big_c - hx;
    let tx = a.hi - hx;
    let mut hy = c - y.hi;
    big_c = a.hi * y.hi;
    hy = c - hy;
    let ty = y.hi - hy;
    c = ((((hx * hy - big_c) + hx * ty) + tx * hy) + tx * ty) + (a.hi * y.lo + a.lo * y.hi);
    let zhi = big_c + c;
    hx = big_c - zhi;
    Dd {
        hi: zhi,
        lo: c + hx,
    }
}

/// GEOS `CGAlgorithmsDD::orientationIndexFilter`: the sign of the determinant, or 2 if the
/// filter cannot decide it.
pub fn orientation_filter(pax: f64, pay: f64, pbx: f64, pby: f64, pcx: f64, pcy: f64) -> i32 {
    let detleft = (pax - pcx) * (pby - pcy);
    let detright = (pay - pcy) * (pbx - pcx);
    let det = detleft - detright;
    let error = (detleft + detright).abs() * 3.3306690621773724e-16;
    if det.abs() >= error {
        return (det > 0.0) as i32 - (det < 0.0) as i32;
    }
    2
}

/// The double-double determinant of `CGAlgorithmsDD::orientationIndex`.
pub fn orientation_determinant(p1x: f64, p1y: f64, p2x: f64, p2y: f64, qx: f64, qy: f64) -> Dd {
    let d = |v: f64| Dd { hi: v, lo: 0.0 };
    let dx1 = dd_add(d(p2x), d(-p1x));
    let dy1 = dd_add(d(p2y), d(-p1y));
    let dx2 = dd_add(d(qx), d(-p2x));
    let dy2 = dd_add(d(qy), d(-p2y));
    let m1 = dd_mul(dx1, dy2);
    let m2 = dd_mul(dy1, dx2);
    dd_add(
        m1,
        Dd {
            hi: -m2.hi,
            lo: -m2.lo,
        },
    )
}

/// GEOS `CGAlgorithmsDD::orientationIndex(p1, p2, q)`: 1 left, -1 right, 0 collinear (`q`
/// finite; the callers check it).
pub fn orientation_index(p1x: f64, p1y: f64, p2x: f64, p2y: f64, qx: f64, qy: f64) -> i32 {
    let index = orientation_filter(p1x, p1y, p2x, p2y, qx, qy);
    if index <= 1 {
        return index;
    }
    let det = orientation_determinant(p1x, p1y, p2x, p2y, qx, qy);
    if det.hi < 0.0 || (det.hi == 0.0 && det.lo < 0.0) {
        -1
    } else if det.hi > 0.0 || (det.hi == 0.0 && det.lo > 0.0) {
        1
    } else {
        0
    }
}

/// GEOS `RayCrossingCounter::locatePointInRing` of a closed ring.
pub fn locate_in_ring(px: f64, py: f64, ring: &[(f64, f64)]) -> Location {
    let mut crossings = 0u64;
    for pair in ring.windows(2) {
        let ((x1, y1), (x2, y2)) = (pair[0], pair[1]);
        if x1 < px && x2 < px {
            continue;
        }
        if px == x2 && py == y2 {
            return Location::Boundary;
        }
        if y1 == py && y2 == py {
            let (lo, hi) = if x1 > x2 { (x2, x1) } else { (x1, x2) };
            if lo <= px && px <= hi {
                return Location::Boundary;
            }
            continue;
        }
        if (y1 > py && y2 <= py) || (y2 > py && y1 <= py) {
            let mut sign = orientation_index(x1, y1, x2, y2, px, py);
            if sign == 0 {
                return Location::Boundary;
            }
            if y2 < y1 {
                sign = -sign;
            }
            if sign > 0 {
                crossings += 1;
            }
        }
    }
    match crossings % 2 {
        1 => Location::Interior,
        _ => Location::Exterior,
    }
}

/// An envelope: min x, min y, max x, max y.
pub type Envelope = (f64, f64, f64, f64);

fn envelope(points: &[(f64, f64)]) -> Envelope {
    points.iter().fold(
        (
            f64::INFINITY,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NEG_INFINITY,
        ),
        |(a, b, c, d), &(x, y)| (a.min(x), b.min(y), c.max(x), d.max(y)),
    )
}

fn covers(env: Envelope, px: f64, py: f64) -> bool {
    env.0 <= px && px <= env.2 && env.1 <= py && py <= env.3
}

/// A POLYGON or MULTIPOLYGON: its polygons, each its rings (shell first), each its points.
#[derive(Clone, Debug, PartialEq)]
pub struct Polygonal {
    pub multi: bool,
    pub polygons: Vec<Vec<Vec<(f64, f64)>>>,
}

impl Polygonal {
    /// The envelope of the non-empty parts' shells; None if the geometry is empty.
    pub fn envelope(&self) -> Option<Envelope> {
        self.polygons
            .iter()
            .filter(|rings| !rings.is_empty())
            .map(|rings| envelope(&rings[0]))
            .reduce(|a, b| (a.0.min(b.0), a.1.min(b.1), a.2.max(b.2), a.3.max(b.3)))
    }

    /// GEOS `Polygon::isRectangle` (only a POLYGON).
    pub fn is_rectangle(&self) -> bool {
        if self.multi || self.polygons.len() != 1 || self.polygons[0].len() != 1 {
            return false;
        }
        let ring = &self.polygons[0][0];
        if ring.len() != 5 {
            return false;
        }
        let env = envelope(ring);
        if ring
            .iter()
            .any(|&(x, y)| (x != env.0 && x != env.2) || (y != env.1 && y != env.3))
        {
            return false;
        }
        ring.windows(2)
            .all(|p| (p[0].0 != p[1].0) != (p[0].1 != p[1].1))
    }

    /// GEOS `SimplePointInAreaLocator::locateInGeometry`.
    pub fn locate(&self, px: f64, py: f64) -> Location {
        match self.envelope() {
            Some(env) if covers(env, px, py) => {}
            _ => return Location::Exterior,
        }
        for rings in &self.polygons {
            let location = locate_in_polygon(px, py, rings);
            if location != Location::Exterior {
                return location;
            }
        }
        Location::Exterior
    }
}

/// GEOS `SimplePointInAreaLocator::locatePointInSurface`.
fn locate_in_polygon(px: f64, py: f64, rings: &[Vec<(f64, f64)>]) -> Location {
    let Some(shell) = rings.first() else {
        return Location::Exterior;
    };
    if !covers(envelope(shell), px, py) {
        return Location::Exterior;
    }
    let location = locate_in_ring(px, py, shell);
    if location != Location::Interior {
        return location;
    }
    for hole in &rings[1..] {
        if covers(envelope(hole), px, py) {
            match locate_in_ring(px, py, hole) {
                Location::Boundary => return Location::Boundary,
                Location::Interior => return Location::Exterior,
                Location::Exterior => {}
            }
        }
    }
    Location::Interior
}

/// `(ST_Within(point, geometry), ST_Intersects(point, geometry))` of a point (None for POINT
/// EMPTY; finite coordinates) and a polygonal geometry.
pub fn predicates(point: Option<(f64, f64)>, geometry: &Polygonal) -> (bool, bool) {
    let (Some((px, py)), Some(env)) = (point, geometry.envelope()) else {
        return (false, false);
    };
    let location = geometry.locate(px, py);
    let intersects = match geometry.is_rectangle() {
        true => covers(env, px, py),
        false => location != Location::Exterior,
    };
    (location == Location::Interior, intersects)
}

/// The polygonal geometry of a WKB value (module documentation); anything else is an error with
/// its reason.
pub fn wkb_polygonal(bytes: &[u8]) -> Result<Polygonal, String> {
    struct Reader<'a> {
        bytes: &'a [u8],
        at: usize,
    }
    impl Reader<'_> {
        fn take(&mut self, n: usize) -> Result<&[u8], String> {
            match self.bytes.get(self.at..self.at + n) {
                Some(s) => {
                    self.at += n;
                    Ok(s)
                }
                None => Err(format!(
                    "a WKB value that ends after {} bytes",
                    self.bytes.len()
                )),
            }
        }
        fn order(&mut self) -> Result<bool, String> {
            match self.take(1)?[0] {
                0 => Ok(true),
                1 => Ok(false),
                order => Err(format!("WKB byte order {order}")),
            }
        }
        fn u32(&mut self, big: bool) -> Result<u32, String> {
            let b: [u8; 4] = self.take(4)?.try_into().unwrap();
            Ok(match big {
                true => u32::from_be_bytes(b),
                false => u32::from_le_bytes(b),
            })
        }
        fn f64(&mut self, big: bool) -> Result<f64, String> {
            let b: [u8; 8] = self.take(8)?.try_into().unwrap();
            Ok(match big {
                true => f64::from_be_bytes(b),
                false => f64::from_le_bytes(b),
            })
        }
        fn polygon(&mut self, big: bool) -> Result<Vec<Vec<(f64, f64)>>, String> {
            let count = self.u32(big)?;
            let mut rings = vec![];
            for _ in 0..count {
                let n = self.u32(big)? as usize;
                if n < 3 {
                    return Err(format!("a ring of {n} points"));
                }
                // The bytes must be there before the points are allocated.
                if self.bytes.len() - self.at < n.saturating_mul(16) {
                    return Err(format!(
                        "a WKB value that ends after {} bytes",
                        self.bytes.len()
                    ));
                }
                let mut ring = Vec::with_capacity(n);
                for _ in 0..n {
                    let (x, y) = (self.f64(big)?, self.f64(big)?);
                    if !x.is_finite() || !y.is_finite() {
                        return Err("a coordinate that is not finite".to_string());
                    }
                    ring.push((x, y));
                }
                if ring[0] != ring[n - 1] {
                    return Err("a ring that is not closed".to_string());
                }
                rings.push(ring);
            }
            Ok(rings)
        }
    }
    let mut reader = Reader { bytes, at: 0 };
    let big = reader.order()?;
    let geometry = match reader.u32(big)? {
        3 => Polygonal {
            multi: false,
            polygons: vec![reader.polygon(big)?],
        },
        6 => {
            let parts = reader.u32(big)?;
            let mut polygons = vec![];
            for _ in 0..parts {
                let part_big = reader.order()?;
                match reader.u32(part_big)? {
                    3 => polygons.push(reader.polygon(part_big)?),
                    kind => return Err(format!("a MULTIPOLYGON part of WKB type {kind}")),
                }
            }
            Polygonal {
                multi: true,
                polygons,
            }
        }
        kind => return Err(format!("WKB type {kind}")),
    };
    if reader.at != bytes.len() {
        return Err(format!(
            "a WKB value with {} bytes after the geometry",
            bytes.len() - reader.at
        ));
    }
    Ok(geometry)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn polygon(rings: &[&[(f64, f64)]]) -> Polygonal {
        Polygonal {
            multi: false,
            polygons: vec![rings.iter().map(|r| r.to_vec()).collect()],
        }
    }

    const SQUARE: &[(f64, f64)] = &[
        (0.0, 0.0),
        (10.0, 0.0),
        (10.0, 10.0),
        (0.0, 10.0),
        (0.0, 0.0),
    ];
    const HOLE: &[(f64, f64)] = &[(4.0, 4.0), (4.0, 6.0), (6.0, 6.0), (6.0, 4.0), (4.0, 4.0)];
    const L_SHAPE: &[(f64, f64)] = &[
        (50.0, 0.0),
        (60.0, 0.0),
        (60.0, 5.0),
        (55.0, 5.0),
        (55.0, 10.0),
        (50.0, 10.0),
        (50.0, 0.0),
    ];

    #[test]
    fn locations_as_geos() {
        let square = polygon(&[SQUARE, HOLE]);
        let p = |x, y| Some((x, y));
        // Interior, vertex, edge, hole boundary, hole interior, outside.
        assert_eq!(predicates(p(1.0, 1.0), &square), (true, true));
        assert_eq!(predicates(p(0.0, 0.0), &square), (false, true));
        assert_eq!(predicates(p(5.0, 0.0), &square), (false, true));
        assert_eq!(predicates(p(4.0, 5.0), &square), (false, true));
        assert_eq!(predicates(p(5.0, 5.0), &square), (false, false));
        assert_eq!(predicates(p(11.0, 5.0), &square), (false, false));
        assert_eq!(predicates(None, &square), (false, false));
        // A rectangle: closed envelope (the same here, through RectangleIntersects).
        let rectangle = polygon(&[SQUARE]);
        assert!(rectangle.is_rectangle() && !square.is_rectangle());
        assert_eq!(predicates(p(10.0, 3.0), &rectangle), (false, true));
        // On the line of a horizontal edge, beyond it; a ray through a vertex.
        let l = polygon(&[L_SHAPE]);
        assert_eq!(predicates(p(57.0, 5.0), &l), (false, true));
        assert_eq!(predicates(p(52.0, 5.0), &l), (true, true));
        assert_eq!(predicates(p(45.0, 5.0), &l), (false, false));
        assert_eq!(predicates(p(58.0, 7.0), &l), (false, false));
        // Empty geometries.
        let empty = Polygonal {
            multi: true,
            polygons: vec![vec![]],
        };
        assert_eq!(empty.envelope(), None);
        assert_eq!(predicates(p(0.0, 0.0), &empty), (false, false));
    }

    #[test]
    fn double_double_where_doubles_are_wrong() {
        // spatial_polygons_duckdb.py, the triangle samples: the filter fails, the plain double
        // determinant is 0 and GEOS's is positive.
        let b = f64::from_bits;
        let (p1x, p1y, p2x, p2y) = (
            b(0x4059200000000000),
            b(0x3FD0000000000000),
            b(0x405BB00000000000),
            b(0x3FF8000000000000),
        );
        let (qx, qy) = (b(0x4059AAE127666BA8), b(0x3FE077E00F9C6B07));
        assert_eq!(orientation_filter(p1x, p1y, p2x, p2y, qx, qy), 2);
        assert_eq!(orientation_index(p1x, p1y, p2x, p2y, qx, qy), 1);
        assert_eq!((p2x - p1x) * (qy - p2y) - (p2y - p1y) * (qx - p2x), 0.0);
    }

    #[test]
    fn decodes_only_closed_finite_polygonal_values() {
        let ring = |big: bool, points: &[(f64, f64)]| {
            let mut out = vec![];
            let u = |v: u32| match big {
                true => v.to_be_bytes(),
                false => v.to_le_bytes(),
            };
            out.extend(u(points.len() as u32));
            for &(x, y) in points {
                out.extend(match big {
                    true => x.to_be_bytes(),
                    false => x.to_le_bytes(),
                });
                out.extend(match big {
                    true => y.to_be_bytes(),
                    false => y.to_le_bytes(),
                });
            }
            out
        };
        let poly = |big: bool, rings: &[&[(f64, f64)]]| {
            let mut out = vec![u8::from(!big)];
            let u = |v: u32| match big {
                true => v.to_be_bytes(),
                false => v.to_le_bytes(),
            };
            out.extend(u(3));
            out.extend(u(rings.len() as u32));
            for r in rings {
                out.extend(ring(big, r));
            }
            out
        };
        for big in [false, true] {
            assert_eq!(
                wkb_polygonal(&poly(big, &[SQUARE, HOLE])),
                Ok(polygon(&[SQUARE, HOLE]))
            );
        }
        // A MULTIPOLYGON of a big-endian and a little-endian part and an empty part.
        let mut multi = vec![1u8, 6, 0, 0, 0, 3, 0, 0, 0];
        multi.extend(poly(true, &[SQUARE]));
        multi.extend(poly(false, &[HOLE]));
        multi.extend(poly(false, &[]));
        let decoded = wkb_polygonal(&multi).unwrap();
        assert!(decoded.multi && decoded.polygons.len() == 3);
        assert_eq!(decoded.envelope(), Some((0.0, 0.0, 10.0, 10.0)));
        // Errors: unclosed, 2 points, NaN, trailing byte, truncated, a POINT, a LINESTRING part.
        let open: &[(f64, f64)] = &[(0.0, 0.0), (1.0, 0.0), (1.0, 1.0)];
        assert!(wkb_polygonal(&poly(false, &[open])).is_err());
        assert!(wkb_polygonal(&poly(false, &[&[(0.0, 0.0), (0.0, 0.0)]])).is_err());
        let nan: &[(f64, f64)] = &[(0.0, 0.0), (f64::NAN, 0.0), (1.0, 1.0), (0.0, 0.0)];
        assert!(wkb_polygonal(&poly(false, &[nan])).is_err());
        let mut long = poly(false, &[SQUARE]);
        long.push(0);
        assert!(wkb_polygonal(&long).is_err());
        let short = poly(false, &[SQUARE]);
        assert!(wkb_polygonal(&short[..short.len() - 1]).is_err());
        assert!(
            wkb_polygonal(&crate::spatial::point_wkb(crate::spatial::Point::At(
                1.0, 2.0
            )))
            .is_err()
        );
        let mut line_part = vec![1u8, 6, 0, 0, 0, 1, 0, 0, 0, 1, 2, 0, 0, 0];
        line_part.extend(ring(false, SQUARE));
        assert!(wkb_polygonal(&line_part).is_err());
        // A huge count without its bytes.
        assert!(wkb_polygonal(&[1, 3, 0, 0, 0, 1, 0, 0, 0, 255, 255, 255, 255]).is_err());
    }
}
