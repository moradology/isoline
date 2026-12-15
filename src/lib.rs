#![doc = include_str!("../README.md")]
#![forbid(unsafe_code)]
#![warn(missing_docs, missing_debug_implementations, unreachable_pub)]
#![cfg_attr(docsrs, feature(doc_cfg))]

mod contours;
mod error;
#[cfg(feature = "geo-types")]
mod geo;
mod geom;
mod grid;
mod isobands;
mod limits;
#[cfg(feature = "mvt")]
#[cfg_attr(docsrs, doc(cfg(feature = "mvt")))]
pub mod mvt;
mod polygonize;
pub mod rows;
#[cfg(feature = "mvt")]
mod varint;

pub use contours::ContourScratch;
pub use error::{Error, Resource};
pub use geom::clip_ring;
pub use grid::{Bbox, CellGrid, GridError, GridValues, NodeGrid, Scalar};
pub use limits::Limits;

/// Isolines extracted at a single level by [`NodeGrid::contours`].
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Contour {
    /// Threshold this contour was extracted at.
    pub level: f64,
    /// Connected polylines `[[x, y], ...]` in world coordinates; closed loops satisfy
    /// `first == last`. Lines ending at the grid edge or at nodata stay open.
    pub lines: Vec<Vec<[f64; 2]>>,
}

/// Filled band `[lower, upper)` extracted by [`NodeGrid::isobands`].
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Isoband {
    /// Inclusive lower threshold.
    pub lower: f64,
    /// Exclusive upper threshold.
    pub upper: f64,
    /// Disjoint polygons covering the band.
    pub polygons: Vec<Polygon>,
}

/// All polygons of one discrete class, extracted by [`CellGrid::polygonize`].
///
/// Finite pixel values in `[i64::MIN as f64, 2^63)` are rounded to `i64` classes; non-finite
/// values (`NaN`, `±inf`) and finite values outside that range are treated as nodata and
/// excluded.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct ClassPolygons {
    /// Class ID (finite pixel value in `[i64::MIN as f64, 2^63)` rounded to `i64`).
    pub class: i64,
    /// One polygon per 4-connected component of the class.
    pub polygons: Vec<Polygon>,
}

/// A polygon with an exterior ring and zero or more holes.
///
/// # Winding order
///
/// Rings produced by [`NodeGrid::isobands`] and [`CellGrid::polygonize`] are closed
/// (`first == last`) and follow the **RFC 7946 right-hand rule** in north-up (Y-up) world
/// coordinates:
///
/// - `exterior` is **counter-clockwise** (positive signed area);
/// - each ring in `holes` is **clockwise** (negative signed area).
///
/// Conversions into `geo_types::Polygon` preserve this RFC 7946 winding directly. The MVT
/// encoder (`isoline::mvt`) accepts open or closed rings in any orientation and reorients
/// them into MVT 2.1 Y-down winding automatically.
///
/// Use [`Polygon::orient_ccw`] or [`Polygon::into_ccw`] to enforce RFC 7946 winding on
/// user-constructed or externally transformed polygons.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Polygon {
    /// Outer boundary (counter-clockwise in Y-up world coordinates).
    pub exterior: Vec<[f64; 2]>,
    /// Inner boundaries, each lying inside `exterior` (clockwise in Y-up world coordinates).
    pub holes: Vec<Vec<[f64; 2]>>,
}

impl Polygon {
    /// Orient rings in place to follow the RFC 7946 right-hand rule in north-up (Y-up) world
    /// coordinates: counter-clockwise `exterior` (`signed area > 0`), clockwise `holes`
    /// (`signed area < 0`).
    ///
    /// Polygons extracted by [`NodeGrid::isobands`] and [`CellGrid::polygonize`] already
    /// follow this convention; this method is idempotent and handles both open and closed
    /// rings.
    #[inline]
    #[doc(alias = "orient_rfc7946")]
    pub fn orient_ccw(&mut self) {
        if geom::shoelace_sign_f64(&self.exterior) < 0 {
            self.exterior.reverse();
        }
        for hole in &mut self.holes {
            if geom::shoelace_sign_f64(hole) > 0 {
                hole.reverse();
            }
        }
    }

    /// Consume and return this polygon oriented to RFC 7946 winding (see
    /// [`Self::orient_ccw`]).
    #[inline]
    #[must_use]
    #[doc(alias = "into_rfc7946")]
    pub fn into_ccw(mut self) -> Self {
        self.orient_ccw();
        self
    }
}

/// Choose the smallest positive turn from the backward edge in Y-down grid coordinates.
fn take_rightmost_unvisited(
    prev: [f64; 2],
    cur: [f64; 2],
    candidates: &[usize],
    visited: &mut [bool],
    endpoint: impl Fn(usize) -> [f64; 2],
) -> Option<usize> {
    // Fast path: >99% of vertices have a single unvisited outgoing edge; skip `atan2`.
    let mut unvisited = candidates.iter().copied().filter(|&idx| !visited[idx]);
    let first = unvisited.next()?;
    let Some(second) = unvisited.next() else {
        visited[first] = true;
        return Some(first);
    };

    let angle = |p: [f64; 2]| (p[1] - cur[1]).atan2(p[0] - cur[0]);
    let base = angle(prev);
    let turn_of = |idx: usize| {
        let mut turn = base - angle(endpoint(idx));
        if turn <= 0.0 {
            turn += std::f64::consts::TAU;
        }
        turn
    };
    let mut best = first;
    let mut best_turn = turn_of(first);
    for idx in std::iter::once(second).chain(unvisited) {
        let turn = turn_of(idx);
        if turn < best_turn {
            best = idx;
            best_turn = turn;
        }
    }
    visited[best] = true;
    Some(best)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn polygon_orient_ccw_enforces_rfc7946_winding() {
        // CW exterior and CCW hole in Y-up (reversed from RFC 7946).
        let cw_ext = vec![
            [0.0, 0.0],
            [0.0, 10.0],
            [10.0, 10.0],
            [10.0, 0.0],
            [0.0, 0.0],
        ];
        let ccw_hole = vec![[2.0, 2.0], [8.0, 2.0], [8.0, 8.0], [2.0, 8.0], [2.0, 2.0]];
        let poly = Polygon {
            exterior: cw_ext,
            holes: vec![ccw_hole],
        }
        .into_ccw();
        assert!(geom::shoelace_2x_f64(&poly.exterior) > 0.0);
        assert_eq!(poly.exterior.first(), poly.exterior.last());
        assert!(geom::shoelace_2x_f64(&poly.holes[0]) < 0.0);
        assert_eq!(poly.holes[0].first(), poly.holes[0].last());

        // Idempotent when already RFC 7946.
        let mut again = poly.clone();
        again.orient_ccw();
        assert_eq!(again, poly);
    }

    #[test]
    fn polygon_orient_ccw_reverses_underflowing_and_overflowing_rings() {
        // Open CW triangle whose unscaled cross product underflows to 0.0.
        let mut poly = Polygon {
            exterior: vec![[0.0, 0.0], [0.0, 1e-200], [1e-200, 0.0]],
            holes: vec![vec![[0.0, 0.0], [1e-200, 0.0], [0.0, 1e-200]]],
        };
        poly.orient_ccw();
        assert_eq!(
            poly.exterior,
            vec![[1e-200, 0.0], [0.0, 1e-200], [0.0, 0.0]]
        );
        assert_eq!(
            poly.holes[0],
            vec![[0.0, 1e-200], [1e-200, 0.0], [0.0, 0.0]]
        );
        assert_eq!(geom::shoelace_sign_f64(&poly.exterior), 1);
        assert_eq!(geom::shoelace_sign_f64(&poly.holes[0]), -1);

        // Huge CW triangle spanning [-1e308, 1e308].
        let mut huge = Polygon {
            exterior: vec![[-1e308, -1e308], [-1e308, 1e308], [1e308, -1e308]],
            holes: Vec::new(),
        };
        huge.orient_ccw();
        assert_eq!(geom::shoelace_sign_f64(&huge.exterior), 1);
    }

    #[test]
    fn output_structs_implement_default() {
        let c = Contour::default();
        assert_eq!(c.level, 0.0);
        assert!(c.lines.is_empty());
        let b = Isoband::default();
        assert_eq!((b.lower, b.upper), (0.0, 0.0));
        assert!(b.polygons.is_empty());
        let cls = ClassPolygons::default();
        assert_eq!(cls.class, 0);
        assert!(cls.polygons.is_empty());
    }
}
