#![doc = include_str!("../README.md")]
#![forbid(unsafe_code)]
#![warn(missing_docs, missing_debug_implementations, unreachable_pub)]
#![cfg_attr(docsrs, feature(doc_cfg))]

pub mod contours;
#[cfg(feature = "geo-types")]
mod geo;
mod geom;
pub mod isobands;
#[cfg(feature = "mvt")]
pub mod mvt;
pub mod polygonize;
#[cfg(feature = "mvt")]
mod varint;

pub use contours::{
    ContourGrid, ContourLevel, DEFAULT_EDGES_PER_VERTEX, DEFAULT_MAX_CONTOUR_VERTICES,
    ExtractLimits, GridError, march_contours, march_contours_with_limits,
};
pub use geom::{orient_ring_y_up, shoelace_2x_f64, shoelace_2x_i64, shoelace_2x_i128};
pub use isobands::{IsobandLevel, march_isobands, march_isobands_with_limits};
#[cfg(feature = "mvt")]
pub use mvt::{
    DEFAULT_MVT_BUFFER, DEFAULT_MVT_EXTENT, GeomType, MvtFeature, MvtLayer, MvtValue,
    encode_lines_mvt, encode_mvt_tile, encode_polygons_mvt,
};
pub use polygonize::{PolygonizedClass, polygonize_grid, polygonize_grid_with_limits};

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
