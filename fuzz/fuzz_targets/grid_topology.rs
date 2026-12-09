//! Fuzz contours, isobands, and polygonize over adversarial grids.
//!
//! Inputs: checkerboards, nested rings (holes / islands), exact level ties, NaN / ±inf values
//! and nodata masks, tiny and larger grids, and small vertex / edge caps.
//!
//! Invariants:
//! - no panic; unlimited extraction of a well-formed grid always succeeds;
//! - caps are honored: a capped `Ok` equals the unlimited result and fits the vertex cap, and a
//!   capped `Err` is only returned when a cap is genuinely exceeded;
//! - every polygon ring is closed and simple, exteriors and holes have opposite (consistent)
//!   winding, and holes lie inside their exterior;
//! - polygonize covers every finite pixel exactly once with its own class, every polygon is one
//!   4-connected component, and 4-adjacent same-class pixels share a polygon;
//! - isobands spanning the value range conserve the valid-cell area.
#![no_main]

use arbitrary::Arbitrary;
use isoline::{
    ContourGrid, ExtractLimits, march_contours_with_limits, march_isobands_with_limits,
    polygonize_grid_with_limits, shoelace_2x_f64,
};
use libfuzzer_sys::fuzz_target;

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
    max_vertices: u16,
    max_edges: u16,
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

fn grid(width: usize, height: usize, origin: f64, values: Vec<f64>) -> ContourGrid {
    // Y-down unit grid so world coordinates equal grid coordinates exactly.
    ContourGrid {
        width,
        height,
        origin_x: origin,
        origin_y: origin,
        step_x: 1.0,
        step_y: 1.0,
        values,
    }
}

fn limits(input: &Input) -> ExtractLimits {
    ExtractLimits {
        max_vertices: usize::from(input.max_vertices),
        max_edges: usize::from(input.max_edges),
    }
}

fn exceeds(count: usize, cap: usize) -> bool {
    cap != 0 && count > cap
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
    let g = grid(w, h, 0.5, vals.to_vec());
    let full = polygonize_grid_with_limits(&g, ExtractLimits::UNLIMITED)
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
            prev_value < Some(class.value),
            "classes must be sorted and unique"
        );
        prev_value = Some(class.value);
        assert!(!class.polygons.is_empty());
        for (pi, poly) in class.polygons.iter().enumerate() {
            let (ext, holes) = poly.split_first().expect("polygon without exterior");
            for (ri, ring) in poly.iter().enumerate() {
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
                    assert!(area > 0.0, "exterior must be CW in Y-down (area {area})");
                } else {
                    assert!(area < 0.0, "hole must be CCW in Y-down (area {area})");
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
            (Some(k), Some((ci, _))) => assert_eq!(full[ci].value, k, "pixel {i} wrong class"),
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
    match polygonize_grid_with_limits(&g, lim) {
        Ok(capped) => {
            assert_eq!(capped, full);
            assert!(!exceeds(out_vertices, lim.max_vertices));
            assert!(!exceeds(boundary_edges, lim.max_edges));
        }
        Err(_) => assert!(
            exceeds(out_vertices, lim.max_vertices) || exceeds(boundary_edges, lim.max_edges),
            "capped polygonize failed without exceeding a cap"
        ),
    }
}

fn check_contours(input: &Input, w: usize, h: usize, vals: &[f64], levels: &[f64]) {
    let g = grid(w, h, 0.0, vals.to_vec());
    let full = march_contours_with_limits(&g, levels, ExtractLimits::UNLIMITED)
        .expect("unlimited contours must succeed");
    let finite: Vec<f64> = levels.iter().copied().filter(|z| z.is_finite()).collect();
    let mut out_vertices = 0;
    // Output segments are a lower bound on the segments charged to the edge budget (chaining
    // and de-duplication only ever merge or drop segments).
    let mut out_edges = 0;
    let mut li = 0;
    for level in &full {
        // Output levels are a subsequence of the finite requested levels, in order.
        while finite[li].to_bits() != level.elevation.to_bits() {
            li += 1;
        }
        li += 1;
        assert!(!level.lines.is_empty());
        for line in &level.lines {
            out_vertices += line.len();
            out_edges += line.len() - 1;
            assert!(line.len() >= 2);
            assert!(
                line.windows(2).all(|s| s[0] != s[1]),
                "consecutive duplicate"
            );
            for p in line {
                assert!(p[0].is_finite() && p[1].is_finite());
                assert!(
                    (0.0..=(w - 1) as f64).contains(&p[0]),
                    "x out of grid: {p:?}"
                );
                assert!(
                    (0.0..=(h - 1) as f64).contains(&p[1]),
                    "y out of grid: {p:?}"
                );
            }
        }
    }
    let lim = limits(input);
    if let Ok(capped) = march_contours_with_limits(&g, levels, lim) {
        assert_eq!(capped, full);
        assert!(!exceeds(out_vertices, lim.max_vertices));
        assert!(!exceeds(out_edges, lim.max_edges), "edge cap ignored");
    }
}

fn check_isobands(input: &Input, w: usize, h: usize, vals: &[f64], breaks: &[f64], bounded: bool) {
    let g = grid(w, h, 0.0, vals.to_vec());
    let full = march_isobands_with_limits(&g, breaks, ExtractLimits::UNLIMITED)
        .expect("unlimited isobands must succeed");
    let mut out_vertices = 0;
    let mut out_edges = 0;
    let mut total_area = 0.0;
    for band in &full {
        assert!(band.min_elevation < band.max_elevation);
        for poly in &band.polygons {
            let (ext, holes) = poly.split_first().expect("polygon without exterior");
            let mut area = 0.0;
            for (ri, ring) in poly.iter().enumerate() {
                check_ring_closed(ring);
                out_vertices += ring.len();
                out_edges += ring.len() - 1;
                let a = 0.5 * shoelace_2x_f64(&ring[..ring.len() - 1]);
                if ri == 0 {
                    assert!(a > 0.0, "isoband exterior must be CW in Y-down");
                } else {
                    assert!(a < 0.0, "isoband hole must be CCW in Y-down");
                }
                area += a;
            }
            let ext_area = 0.5 * shoelace_2x_f64(&ext[..ext.len() - 1]);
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
    if let Ok(capped) = march_isobands_with_limits(&g, breaks, lim) {
        assert_eq!(capped, full);
        assert!(!exceeds(out_vertices, lim.max_vertices));
        assert!(!exceeds(out_edges, lim.max_edges), "edge cap ignored");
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

    // Breaks spanning every finite value so band areas must sum to the valid-cell area.
    let mut breaks: Vec<f64> = levels.iter().copied().filter(|v| v.is_finite()).collect();
    let span = bounded;
    if span {
        // Bounded patterns stay within [-64, 255).
        breaks.extend([-1000.0, 1000.0]);
        breaks.sort_by(f64::total_cmp);
        breaks.dedup();
    }
    check_isobands(&input, w, h, &vals, &breaks, span);
    // Also exercise raw (unsorted, possibly non-finite) breaks for panics.
    let _ = march_isobands_with_limits(&grid(w, h, 0.0, vals), &levels, limits(&input));
});
