//! Fuzz contours, isobands, and polygonize over adversarial grids.
//!
//! Inputs: checkerboards, nested rings (holes / islands), exact level ties, NaN / ±inf values
//! and nodata masks, tiny and larger grids, and small vertex / edge caps.
//!
//! Invariants:
//! - no panic; unlimited extraction of a well-formed grid with finite (and, for isobands,
//!   strictly increasing) levels always succeeds, and invalid levels fail with the exact
//!   `NonFiniteLevel` / `UnsortedBreaks` index before any limit is charged;
//! - caps are honored: a capped `Ok` equals the unlimited result and fits the vertex cap, and a
//!   capped `Err` is only returned when a cap is genuinely exceeded;
//! - every polygon ring is closed and simple, exteriors and holes have opposite (consistent)
//!   winding, and holes lie inside their exterior;
//! - polygonize covers every finite pixel exactly once with its own class, every polygon is one
//!   4-connected component, and 4-adjacent same-class pixels share a polygon;
//! - isobands spanning the value range conserve the valid-cell area.
#![no_main]

use arbitrary::Arbitrary;
use isoline::{CellGrid, ClassPolygons, Contour, Error, Isoband, Limits, NodeGrid, Polygon};
use libfuzzer_sys::fuzz_target;
use num_rational::BigRational;
use std::cmp::Ordering;

const MAX_SIDE: usize = 24;

#[derive(Arbitrary, Debug)]
enum Pattern {
    /// Blocks of `period` alternating between `classes` values.
    Checkerboard { period: u8, classes: u8 },
    /// Concentric square rings (value = ring depth mod `modulus`): nested holes and islands.
    Nested { modulus: u8 },
    /// Arbitrary half-integer values in `[-64, 63.5]`, so levels tie exactly with nodes.
    Cells(Vec<i8>),
    /// Arbitrary `f64` bit patterns (huge, subnormal, `NaN`, `±inf`).
    Raw(Vec<u64>),
}

#[derive(Arbitrary, Debug, Clone, Copy)]
enum NoData {
    Nan,
    PosInf,
    NegInf,
}

#[derive(Arbitrary, Debug)]
struct Input {
    width: u8,
    height: u8,
    pattern: Pattern,
    /// Cells overwritten with nodata.
    mask: Vec<(u16, NoData)>,
    /// Levels / breaks as half-integers (exact ties with `Cells` values).
    levels: Vec<i8>,
    /// Extra arbitrary level bit patterns (`NaN`, `±inf`, huge).
    raw_levels: Vec<u64>,
    /// `None` leaves the cap unlimited.
    max_vertices: Option<u16>,
    max_edges: Option<u16>,
}

fn half(v: i8) -> f64 {
    f64::from(v) / 2.0
}

fn build_values(input: &Input, w: usize, h: usize) -> (Vec<f64>, bool) {
    let n = w * h;
    let (mut vals, bounded): (Vec<f64>, bool) = match &input.pattern {
        Pattern::Checkerboard { period, classes } => {
            let p = usize::from(*period).max(1);
            let k = usize::from(*classes).max(2);
            let v = (0..n)
                .map(|i| ((i / w / p + i % w / p) % k) as f64)
                .collect();
            (v, true)
        }
        Pattern::Nested { modulus } => {
            let m = usize::from(*modulus).max(2);
            let v = (0..n)
                .map(|i| {
                    let (r, c) = (i / w, i % w);
                    let depth = r.min(c).min(h - 1 - r).min(w - 1 - c);
                    (depth % m) as f64
                })
                .collect();
            (v, true)
        }
        Pattern::Cells(cells) => {
            let v = (0..n)
                .map(|i| cells.get(i % cells.len().max(1)).map_or(0.0, |&c| half(c)))
                .collect();
            (v, true)
        }
        Pattern::Raw(bits) => {
            let v = (0..n)
                .map(|i| {
                    bits.get(i % bits.len().max(1))
                        .map_or(0.0, |&b| f64::from_bits(b))
                })
                .collect();
            (v, false)
        }
    };
    for &(idx, kind) in input.mask.iter().take(n) {
        vals[usize::from(idx) % n] = match kind {
            NoData::Nan => f64::NAN,
            NoData::PosInf => f64::INFINITY,
            NoData::NegInf => f64::NEG_INFINITY,
        };
    }
    (vals, bounded)
}

/// Signed `2 * area` of an open ring; `> 0` is CW in Y-down coordinates.
///
/// Summed relative to `ring[0]` so the rounding error scales with the ring's extent rather
/// than its distance from the origin.
fn shoelace_2x_f64(ring: &[[f64; 2]]) -> f64 {
    let [x0, y0] = ring[0];
    let n = ring.len();
    (0..n)
        .map(|i| {
            let ([a, b], [c, d]) = (ring[i], ring[(i + 1) % n]);
            (a - x0) * (d - y0) - (c - x0) * (b - y0)
        })
        .sum()
}

/// Winding of a closed world ring. Even the origin-shifted products can underflow
/// (e.g. a checkerboard corner cut at f64::from_bits(65311)).
fn winding(ring: &[[f64; 2]], area2: f64) -> Ordering {
    // Unit grid deltas are bounded by MAX_SIDE. Allow for O(n) rounded operations
    // on a sum of O(n) products. This bound only selects the exact fallback.
    let scale = ring.len() as f64 * MAX_SIDE as f64;
    if area2.abs() > 8.0 * f64::EPSILON * scale * scale {
        return area2.total_cmp(&0.0);
    }

    // Check the original coordinates independently of the library's winding predicate.
    let exact = |v| BigRational::from_float(v).expect("finite ring coordinate");
    let sum: BigRational = ring
        .windows(2)
        .map(|edge| {
            let [x, y] = edge[0];
            let [u, v] = edge[1];
            exact(x) * exact(v) - exact(y) * exact(u)
        })
        .sum();
    sum.cmp(&BigRational::ZERO)
}

/// Map north-up world coordinates (`y = top - row`) back to Y-down grid coordinates, so
/// world coordinates equal grid coordinates exactly.
fn flip(ring: &[[f64; 2]], top: f64) -> Vec<[f64; 2]> {
    ring.iter().map(|&[x, y]| [x, top - y]).collect()
}

fn flip_polygon(poly: &Polygon, top: f64) -> Vec<Vec<[f64; 2]>> {
    std::iter::once(&poly.exterior)
        .chain(&poly.holes)
        .map(|r| flip(r, top))
        .collect()
}

/// Unit lattice: node `(c, r)` sits at world `(c, h - 1 - r)`.
fn node_grid(width: usize, height: usize, values: &[f64]) -> NodeGrid<'_> {
    let bbox = [0.0, 0.0, (width - 1) as f64, (height - 1) as f64];
    NodeGrid::vertices(bbox, width, height, values).expect("valid unit node grid")
}

/// Unit pixels: corner `(c, r)` sits at world `(c, h - r)`.
fn cell_grid(width: usize, height: usize, values: &[f64]) -> CellGrid<'_> {
    let bbox = [0.0, 0.0, width as f64, height as f64];
    CellGrid::new(bbox, width, height, values).expect("valid unit cell grid")
}

fn limits(input: &Input) -> Limits {
    let cap = |c: Option<u16>| c.map_or(usize::MAX, usize::from);
    Limits::vertices(cap(input.max_vertices)).with_max_edges(cap(input.max_edges))
}

fn exceeds(count: usize, cap: usize) -> bool {
    count > cap
}

/// Even-odd ray cast; callers only query points that cannot lie on a ring edge.
fn inside(pt: [f64; 2], ring: &[[f64; 2]]) -> bool {
    let n = ring.len() - 1;
    let mut inside = false;
    let mut j = n - 1;
    for i in 0..n {
        let ([xi, yi], [xj, yj]) = (ring[i], ring[j]);
        if (yi > pt[1]) != (yj > pt[1]) && pt[0] < (xj - xi) * (pt[1] - yi) / (yj - yi) + xi {
            inside = !inside;
        }
        j = i;
    }
    inside
}

fn check_ring_closed(ring: &[[f64; 2]]) {
    assert!(ring.len() >= 4, "ring too short: {ring:?}");
    assert_eq!(ring.first(), ring.last(), "ring not closed");
    assert!(ring.iter().flatten().all(|v| v.is_finite()));
}

fn class_of(v: f64) -> Option<i64> {
    (v.is_finite() && v >= i64::MIN as f64 && v < -(i64::MIN as f64)).then(|| v.round() as i64)
}

fn check_polygonize(input: &Input, w: usize, h: usize, vals: &[f64]) {
    let g = cell_grid(w, h, vals);
    let full: Vec<ClassPolygons> = g
        .polygonize_with_limits(Limits::UNLIMITED)
        .expect("unlimited polygonize must succeed");

    let classes: Vec<Option<i64>> = vals.iter().map(|&v| class_of(v)).collect();
    let mut boundary_edges = 0usize;
    for r in 0..h {
        for c in 0..w {
            let Some(k) = classes[r * w + c] else {
                continue;
            };
            let differs = |rr: Option<usize>, cc: Option<usize>| match (rr, cc) {
                (Some(rr), Some(cc)) if rr < h && cc < w => classes[rr * w + cc] != Some(k),
                _ => true,
            };
            boundary_edges += [
                differs(r.checked_sub(1), Some(c)),
                differs(Some(r + 1), Some(c)),
                differs(Some(r), c.checked_sub(1)),
                differs(Some(r), Some(c + 1)),
            ]
            .into_iter()
            .filter(|&d| d)
            .count();
        }
    }

    let mut out_vertices = 0usize;
    // owner[pixel] = (class index, polygon index)
    let mut owner: Vec<Option<(usize, usize)>> = vec![None; w * h];
    let mut prev_value = None;
    for (ci, class) in full.iter().enumerate() {
        assert!(
            prev_value < Some(class.class),
            "classes must be sorted and unique"
        );
        prev_value = Some(class.class);
        assert!(!class.polygons.is_empty());
        for (pi, poly) in class.polygons.iter().enumerate() {
            let rings = flip_polygon(poly, h as f64);
            let (ext, holes) = rings.split_first().expect("polygon without exterior");
            for (ri, ring) in rings.iter().enumerate() {
                check_ring_closed(ring);
                out_vertices += ring.len();
                for p in ring {
                    assert!(
                        p[0].fract() == 0.0 && p[1].fract() == 0.0,
                        "off-corner vertex"
                    );
                    assert!((0.0..=w as f64).contains(&p[0]) && (0.0..=h as f64).contains(&p[1]));
                }
                // Simple: no repeated vertex except the closing one.
                let open = &ring[..ring.len() - 1];
                let mut sorted: Vec<_> = open.iter().map(|p| p.map(f64::to_bits)).collect();
                sorted.sort_unstable();
                sorted.dedup();
                assert_eq!(sorted.len(), open.len(), "ring revisits a vertex: {ring:?}");
                let area = shoelace_2x_f64(open);
                if ri == 0 {
                    // RFC 7946 CCW in Y-up flips to CCW (< 0) in Y-down grid coordinates.
                    assert!(area < 0.0, "exterior must be CCW in Y-up (area {area})");
                } else {
                    assert!(area > 0.0, "hole must be CW in Y-up (area {area})");
                }
            }
            for hole in holes {
                // Every hole edge midpoint lies strictly inside the exterior (pixel-corner
                // geometry: a shared corner is allowed, a shared edge is not).
                for e in hole.windows(2) {
                    let mid = [0.5 * (e[0][0] + e[1][0]), 0.5 * (e[0][1] + e[1][1])];
                    let nudge = [mid[0] + 1e-3, mid[1] + 2e-3];
                    assert!(inside(nudge, ext), "hole escapes its exterior");
                }
            }
            for r in 0..h {
                for c in 0..w {
                    let pt = [c as f64 + 0.5, r as f64 + 0.5];
                    if inside(pt, ext) && !holes.iter().any(|hole| inside(pt, hole)) {
                        assert_eq!(owner[r * w + c], None, "pixel ({c},{r}) covered twice");
                        owner[r * w + c] = Some((ci, pi));
                    }
                }
            }
        }
    }

    for i in 0..w * h {
        match (classes[i], owner[i]) {
            (None, None) => {}
            (Some(k), Some((ci, _))) => assert_eq!(full[ci].class, k, "pixel {i} wrong class"),
            other => panic!("pixel {i} coverage mismatch: {other:?}"),
        }
    }
    // Maximal 4-connected components: 4-neighbors of one class share a polygon...
    for r in 0..h {
        for c in 0..w {
            let i = r * w + c;
            for j in [(c + 1 < w).then_some(i + 1), (r + 1 < h).then_some(i + w)]
                .into_iter()
                .flatten()
            {
                if classes[i].is_some() && classes[i] == classes[j] {
                    assert_eq!(owner[i], owner[j], "4-adjacent pixels {i},{j} split");
                }
            }
        }
    }
    // ...and every polygon is itself 4-connected.
    let mut seen = vec![false; w * h];
    let mut components = 0usize;
    for start in 0..w * h {
        if seen[start] || owner[start].is_none() {
            continue;
        }
        components += 1;
        seen[start] = true;
        let mut stack = vec![start];
        while let Some(i) = stack.pop() {
            let (r, c) = (i / w, i % w);
            let nbrs = [
                (c > 0).then(|| i - 1),
                (c + 1 < w).then(|| i + 1),
                (r > 0).then(|| i - w),
                (r + 1 < h).then(|| i + w),
            ];
            for j in nbrs.into_iter().flatten() {
                if !seen[j] && owner[j] == owner[i] {
                    seen[j] = true;
                    stack.push(j);
                }
            }
        }
    }
    let polygons: usize = full.iter().map(|c| c.polygons.len()).sum();
    assert_eq!(
        components, polygons,
        "polygons must be 4-connected components"
    );

    let lim = limits(input);
    match g.polygonize_with_limits(lim) {
        Ok(capped) => {
            assert_eq!(capped, full);
            assert!(!exceeds(out_vertices, lim.max_vertices()));
            assert!(!exceeds(boundary_edges, lim.max_edges()));
        }
        Err(Error::LimitExceeded { .. }) => assert!(
            exceeds(out_vertices, lim.max_vertices()) || exceeds(boundary_edges, lim.max_edges()),
            "capped polygonize failed without exceeding a cap"
        ),
        Err(other) => panic!("unexpected polygonize error: {other}"),
    }
}

fn check_contours(input: &Input, w: usize, h: usize, vals: &[f64], levels: &[f64]) {
    let g = node_grid(w, h, vals);
    let top = (h - 1) as f64;
    let lim = limits(input);
    if let Some(index) = levels.iter().position(|z| !z.is_finite()) {
        let err = Err(Error::NonFiniteLevel { index });
        assert_eq!(g.contours_with_limits(levels, Limits::UNLIMITED), err);
        assert_eq!(g.contours_with_limits(levels, lim), err);
        return;
    }
    let full: Vec<Contour> = g
        .contours_with_limits(levels, Limits::UNLIMITED)
        .expect("unlimited contours must succeed");
    let mut out_vertices = 0;
    // Output segments are a lower bound on the segments charged to the edge budget (chaining
    // and de-duplication only ever merge or drop segments).
    let mut out_edges = 0;
    let mut li = 0;
    for contour in &full {
        // Output levels are a subsequence of the requested levels, in order.
        while levels[li].to_bits() != contour.level.to_bits() {
            li += 1;
        }
        li += 1;
        assert!(!contour.lines.is_empty());
        for line in &contour.lines {
            out_vertices += line.len();
            out_edges += line.len() - 1;
            assert!(line.len() >= 2);
            assert!(
                line.windows(2).all(|s| s[0] != s[1]),
                "consecutive duplicate"
            );
            for p in flip(line, top) {
                assert!(p[0].is_finite() && p[1].is_finite());
                assert!(
                    (0.0..=(w - 1) as f64).contains(&p[0]),
                    "x out of grid: {p:?}"
                );
                assert!((0.0..=top).contains(&p[1]), "y out of grid: {p:?}");
            }
        }
    }
    match g.contours_with_limits(levels, lim) {
        Ok(capped) => {
            assert_eq!(capped, full);
            assert!(!exceeds(out_vertices, lim.max_vertices()));
            assert!(!exceeds(out_edges, lim.max_edges()), "edge cap ignored");
        }
        Err(Error::LimitExceeded { .. }) => {}
        Err(other) => panic!("unexpected contour error: {other}"),
    }
}

/// The validation error `isobands` must report for `breaks`, if any.
fn break_error(breaks: &[f64]) -> Option<Error> {
    if let Some(index) = breaks.iter().position(|z| !z.is_finite()) {
        return Some(Error::NonFiniteLevel { index });
    }
    let index = breaks.windows(2).position(|p| p[0] >= p[1])?;
    Some(Error::UnsortedBreaks { index: index + 1 })
}

fn check_isobands(input: &Input, w: usize, h: usize, vals: &[f64], breaks: &[f64], bounded: bool) {
    let g = node_grid(w, h, vals);
    let top = (h - 1) as f64;
    let full: Vec<Isoband> = g
        .isobands_with_limits(breaks, Limits::UNLIMITED)
        .expect("unlimited isobands must succeed");
    let mut out_vertices = 0;
    let mut out_edges = 0;
    let mut total_area = 0.0;
    for band in &full {
        assert!(band.lower < band.upper);
        for poly in &band.polygons {
            // Orientation is checked on the world rings themselves (RFC 7946 north-up:
            // exteriors are CCW with positive area, holes are CW with negative area).
            let world = std::iter::once(&poly.exterior).chain(&poly.holes);
            let mut area = 0.0;
            for (ri, ring) in world.enumerate() {
                check_ring_closed(ring);
                out_vertices += ring.len();
                out_edges += ring.len() - 1;
                let area2 = shoelace_2x_f64(&ring[..ring.len() - 1]);
                let sign = winding(ring, area2);
                if ri == 0 {
                    assert_eq!(
                        sign,
                        Ordering::Greater,
                        "isoband exterior must be CCW in Y-up world space"
                    );
                } else {
                    assert_eq!(
                        sign,
                        Ordering::Less,
                        "isoband hole must be CW in Y-up world space"
                    );
                }
                area += 0.5 * area2;
            }
            let rings = flip_polygon(poly, top);
            let (ext, holes) = rings.split_first().expect("polygon without exterior");
            let ext_area = 0.5 * shoelace_2x_f64(&poly.exterior[..poly.exterior.len() - 1]);
            assert!(
                area > -1e-9 * ext_area.max(1.0),
                "holes exceed exterior area"
            );
            for hole in holes {
                for p in hole {
                    let [minx, miny, maxx, maxy] = bbox(ext);
                    assert!(p[0] >= minx && p[0] <= maxx && p[1] >= miny && p[1] <= maxy);
                }
            }
            total_area += area;
        }
    }
    if bounded {
        let valid_cells = (0..h - 1)
            .flat_map(|r| (0..w - 1).map(move |c| (r, c)))
            .filter(|&(r, c)| {
                [
                    r * w + c,
                    r * w + c + 1,
                    (r + 1) * w + c,
                    (r + 1) * w + c + 1,
                ]
                .iter()
                .all(|&i| vals[i].is_finite())
            })
            .count() as f64;
        assert!(
            (total_area - valid_cells).abs() <= 1e-6 * valid_cells.max(1.0),
            "isobands area {total_area} != valid cell area {valid_cells}"
        );
    }
    let lim = limits(input);
    match g.isobands_with_limits(breaks, lim) {
        Ok(capped) => {
            assert_eq!(capped, full);
            assert!(!exceeds(out_vertices, lim.max_vertices()));
            assert!(!exceeds(out_edges, lim.max_edges()), "edge cap ignored");
        }
        Err(Error::LimitExceeded { .. }) => {}
        Err(other) => panic!("unexpected isoband error: {other}"),
    }
}

fn bbox(ring: &[[f64; 2]]) -> [f64; 4] {
    ring.iter().fold(
        [
            f64::INFINITY,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NEG_INFINITY,
        ],
        |[a, b, c, d], &[x, y]| [a.min(x), b.min(y), c.max(x), d.max(y)],
    )
}

fuzz_target!(|input: Input| {
    let w = usize::from(input.width) % MAX_SIDE + 1;
    let h = usize::from(input.height) % MAX_SIDE + 1;
    let (vals, bounded) = build_values(&input, w, h);

    check_polygonize(&input, w, h, &vals);

    if w < 2 || h < 2 {
        return;
    }
    let mut levels: Vec<f64> = input.levels.iter().take(8).map(|&l| half(l)).collect();
    levels.extend(input.raw_levels.iter().take(2).map(|&b| f64::from_bits(b)));
    check_contours(&input, w, h, &vals, &levels);
    let finite: Vec<f64> = levels.iter().copied().filter(|z| z.is_finite()).collect();
    if finite.len() < levels.len() {
        check_contours(&input, w, h, &vals, &finite);
    }

    // Raw (unsorted, possibly non-finite) breaks fail validation with the exact index.
    let raw = node_grid(w, h, &vals).isobands_with_limits(&levels, limits(&input));
    match break_error(&levels) {
        Some(err) => assert_eq!(raw, Err(err)),
        None => assert!(matches!(raw, Ok(_) | Err(Error::LimitExceeded { .. }))),
    }

    // Sorted finite breaks; bounded patterns also get breaks spanning every value, so band
    // areas must sum to the valid-cell area.
    let mut breaks: Vec<f64> = levels.iter().copied().filter(|v| v.is_finite()).collect();
    if bounded {
        // Bounded patterns stay within [-64, 255).
        breaks.extend([-1000.0, 1000.0]);
    }
    breaks.sort_by(f64::total_cmp);
    breaks.dedup();
    check_isobands(&input, w, h, &vals, &breaks, bounded);
});
