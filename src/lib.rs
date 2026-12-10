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
#[cfg(feature = "mvt")]
mod varint;

pub use error::{Error, Resource};
pub use grid::{Bbox, CellGrid, GridError, GridValues, NodeGrid, Scalar};
pub use limits::Limits;

/// Isolines extracted at a single level by [`NodeGrid::contours`].
#[derive(Debug, Clone, PartialEq)]
pub struct Contour {
    /// Threshold this contour was extracted at.
    pub level: f64,
    /// Connected polylines `[[x, y], ...]` in world coordinates; closed loops satisfy
    /// `first == last`. Lines ending at the grid edge or at nodata stay open.
    pub lines: Vec<Vec<[f64; 2]>>,
}

/// Filled band `[lower, upper)` extracted by [`NodeGrid::isobands`].
#[derive(Debug, Clone, PartialEq)]
pub struct Isoband {
    /// Inclusive lower threshold.
    pub lower: f64,
    /// Exclusive upper threshold.
    pub upper: f64,
    /// Disjoint polygons covering the band.
    pub polygons: Vec<Polygon>,
}

/// All polygons of one discrete class, extracted by [`CellGrid::polygonize`].
#[derive(Debug, Clone, PartialEq)]
pub struct ClassPolygons {
    /// Class ID (finite pixel value rounded to `i64`).
    pub class: i64,
    /// One polygon per 4-connected component of the class.
    pub polygons: Vec<Polygon>,
}

/// A polygon with an exterior ring and zero or more holes.
///
/// Rings produced by this crate are closed (`first == last`). In north-up world coordinates
/// exteriors are clockwise and holes counter-clockwise (the reverse of RFC 7946); the MVT
/// encoder reorients rings itself, and accepts open or closed rings.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Polygon {
    /// Outer boundary.
    pub exterior: Vec<[f64; 2]>,
    /// Inner boundaries, each lying inside `exterior`.
    pub holes: Vec<Vec<[f64; 2]>>,
}

/// Choose the smallest positive turn from the backward edge in Y-down grid coordinates.
fn take_rightmost_unvisited(
    prev: [f64; 2],
    cur: [f64; 2],
    candidates: &[usize],
    visited: &mut [bool],
    endpoint: impl Fn(usize) -> [f64; 2],
) -> Option<usize> {
    let angle = |p: [f64; 2]| (p[1] - cur[1]).atan2(p[0] - cur[0]);
    let base = angle(prev);
    let mut best = None;
    let mut best_turn = f64::INFINITY;
    for &idx in candidates {
        if visited[idx] {
            continue;
        }
        let mut turn = base - angle(endpoint(idx));
        if turn <= 0.0 {
            turn += std::f64::consts::TAU;
        }
        if turn < best_turn {
            best = Some(idx);
            best_turn = turn;
        }
    }
    let idx = best?;
    visited[idx] = true;
    Some(idx)
}
