//! Deterministic topological invariant oracle for `NodeGrid::contours`.
//!
//! Covers both targeted exact-level (`v == z`) ridge/spike configurations and a
//! 500-grid seeded sweep (seed `2026_1213_1235`) across discrete integer DEMs,
//! quantized plateaus, saddle checkerboards, and NaN-masked grids.
//!
//! For every emitted contour polyline, verifies:
//! 1. All vertices are finite and within the grid bounding box.
//! 2. No consecutive duplicate vertices (`pts[i] != pts[i + 1]`).
//! 3. No 180-degree backtracking spikes (`pts[i] != pts[i + 2]`, and for closed
//!    loops `pts[1] != pts[pts.len() - 2]` across the closing seam).
//! 4. Every closed loop (`first == last`) has at least 4 vertices (3 distinct).
//! 5. Every open polyline (`first != last`) has at least 2 vertices and both
//!    endpoints lie on the grid boundary or adjacent to a non-finite node.
//! 6. Every vertex lies on the exact bilinear iso-level `z` within `1e-9`.

use isoline::NodeGrid;

const SEED: u64 = 2026_1213_1235;
const SWEEP_GRIDS: usize = 500;

struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn range_usize(&mut self, lo: usize, hi_excl: usize) -> usize {
        lo + (self.next_u64() as usize) % (hi_excl - lo)
    }

    fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }
}

fn bilinear_at(vals: &[f64], w: usize, h: usize, x: f64, y: f64) -> Option<f64> {
    let fx = x.clamp(0.0, (w - 1) as f64);
    let fy = ((h - 1) as f64 - y).clamp(0.0, (h - 1) as f64);
    let c_floor = (fx.floor() as usize).min(w - 2);
    let r_floor = (fy.floor() as usize).min(h - 2);

    let mut cols = [c_floor, c_floor];
    let mut n_cols = 1usize;
    if c_floor > 0 && (fx - c_floor as f64).abs() <= 1e-9 {
        cols[n_cols] = c_floor - 1;
        n_cols += 1;
    }
    let mut rows = [r_floor, r_floor];
    let mut n_rows = 1usize;
    if r_floor > 0 && (fy - r_floor as f64).abs() <= 1e-9 {
        rows[n_rows] = r_floor - 1;
        n_rows += 1;
    }

    for &r0 in &rows[..n_rows] {
        for &c0 in &cols[..n_cols] {
            let v00 = vals[r0 * w + c0];
            let v10 = vals[r0 * w + c0 + 1];
            let v01 = vals[(r0 + 1) * w + c0];
            let v11 = vals[(r0 + 1) * w + c0 + 1];
            if !(v00.is_finite() && v10.is_finite() && v01.is_finite() && v11.is_finite()) {
                continue;
            }
            let tx = (fx - c0 as f64).clamp(0.0, 1.0);
            let ty = (fy - r0 as f64).clamp(0.0, 1.0);
            return Some(
                (1.0 - ty) * ((1.0 - tx) * v00 + tx * v10) + ty * ((1.0 - tx) * v01 + tx * v11),
            );
        }
    }
    None
}

fn on_boundary_or_nan(vals: &[f64], w: usize, h: usize, [x, y]: [f64; 2]) -> bool {
    let eps = 1e-6;
    if x <= eps || x >= (w - 1) as f64 - eps || y <= eps || y >= (h - 1) as f64 - eps {
        return true;
    }
    let rf = (h - 1) as f64 - y;
    let c_lo = (x.floor() as isize - 1).max(0) as usize;
    let c_hi = (x.ceil() as isize + 1).min((w - 1) as isize) as usize;
    let r_lo = (rf.floor() as isize - 1).max(0) as usize;
    let r_hi = (rf.ceil() as isize + 1).min((h - 1) as isize) as usize;
    for r in r_lo..=r_hi {
        for c in c_lo..=c_hi {
            if !vals[r * w + c].is_finite() {
                return true;
            }
        }
    }
    false
}

#[derive(Default)]
struct Violations {
    total_lines: usize,
    non_finite_or_oob: usize,
    consec_dup: usize,
    degen_closed: usize,
    backtrack_spike: usize,
    dangling_open: usize,
    level_mismatch: usize,
}

impl Violations {
    fn total(&self) -> usize {
        self.non_finite_or_oob
            + self.consec_dup
            + self.degen_closed
            + self.backtrack_spike
            + self.dangling_open
            + self.level_mismatch
    }
}

fn check_contours(vals: &[f64], w: usize, h: usize, levels: &[f64], v: &mut Violations) {
    let grid = NodeGrid::vertices([0.0, 0.0, (w - 1) as f64, (h - 1) as f64], w, h, vals).unwrap();
    let contours = grid.contours(levels).unwrap();
    for cnt in contours {
        for pts in cnt.lines {
            v.total_lines += 1;
            if pts.len() < 2 {
                v.dangling_open += 1;
                continue;
            }
            if pts.iter().any(|&[x, y]| {
                !x.is_finite()
                    || !y.is_finite()
                    || x < -1e-6
                    || x > (w - 1) as f64 + 1e-6
                    || y < -1e-6
                    || y > (h - 1) as f64 + 1e-6
            }) {
                v.non_finite_or_oob += 1;
                continue;
            }
            if pts.windows(2).any(|w| w[0] == w[1]) {
                v.consec_dup += 1;
            }
            let closed = pts.first() == pts.last();
            if closed {
                if pts.len() < 4 {
                    v.degen_closed += 1;
                }
                let has_spike = pts.windows(3).any(|w| w[0] == w[2])
                    || (pts.len() >= 4 && pts[1] == pts[pts.len() - 2]);
                if has_spike {
                    v.backtrack_spike += 1;
                }
            } else {
                if pts.windows(3).any(|w| w[0] == w[2]) {
                    v.backtrack_spike += 1;
                }
                if !on_boundary_or_nan(vals, w, h, pts[0])
                    || !on_boundary_or_nan(vals, w, h, *pts.last().unwrap())
                {
                    v.dangling_open += 1;
                }
            }
            if pts.iter().any(|&[x, y]| {
                bilinear_at(vals, w, h, x, y).is_none_or(|val| (val - cnt.level).abs() > 1e-9)
            }) {
                v.level_mismatch += 1;
            }
        }
    }
}

#[test]
fn targeted_threshold_tie_ridges_and_spikes() {
    // 1. 2-node interior ridge equal to z=1.0 surrounded by 0.0 -> 0 lines (no [A, B, A] loop).
    let two_node = vec![
        0.0, 0.0, 0.0, 0.0, //
        0.0, 1.0, 1.0, 0.0, //
        0.0, 0.0, 0.0, 0.0, //
    ];
    let g = NodeGrid::vertices([0.0, 0.0, 3.0, 2.0], 4, 3, &two_node).unwrap();
    assert!(
        g.contours(&[1.0]).unwrap().is_empty(),
        "2-node threshold-tie ridge must not emit a degenerate closed loop"
    );

    // 2. 3-node interior ridge equal to z=1.0 -> 0 lines (no [A, B, C, B, A] folded loop).
    let three_node = vec![
        0.0, 0.0, 0.0, 0.0, 0.0, //
        0.0, 1.0, 1.0, 1.0, 0.0, //
        0.0, 0.0, 0.0, 0.0, 0.0, //
    ];
    let g = NodeGrid::vertices([0.0, 0.0, 4.0, 2.0], 5, 3, &three_node).unwrap();
    assert!(
        g.contours(&[1.0]).unwrap().is_empty(),
        "3-node threshold-tie ridge must not emit a folded closed loop"
    );

    // 3. 4-node vertical interior ridge equal to z=1.0 -> 0 lines.
    let four_node_vert = vec![
        0.0, 0.0, 0.0, //
        0.0, 1.0, 0.0, //
        0.0, 1.0, 0.0, //
        0.0, 1.0, 0.0, //
        0.0, 1.0, 0.0, //
        0.0, 0.0, 0.0, //
    ];
    let g = NodeGrid::vertices([0.0, 0.0, 2.0, 5.0], 3, 6, &four_node_vert).unwrap();
    assert!(
        g.contours(&[1.0]).unwrap().is_empty(),
        "4-node vertical threshold-tie ridge must not emit a folded closed loop"
    );

    // 3b. T-shaped ridge with 3-corner cells forms a real non-degenerate triangle without spikes.
    let t_ridge = vec![
        0.0, 0.0, 0.0, 0.0, 0.0, //
        0.0, 1.0, 1.0, 1.0, 0.0, //
        0.0, 0.0, 1.0, 0.0, 0.0, //
        0.0, 0.0, 0.0, 0.0, 0.0, //
    ];
    let mut v = Violations::default();
    check_contours(&t_ridge, 5, 4, &[1.0], &mut v);
    assert_eq!(v.total_lines, 1);
    assert_eq!(v.total(), 0);

    // 4. Boundary-poking ridge equal to z=1.0 -> 0 lines.
    let boundary_poke = vec![
        0.0, 0.0, 0.0, 0.0, //
        1.0, 1.0, 1.0, 0.0, //
        0.0, 0.0, 0.0, 0.0, //
    ];
    let g = NodeGrid::vertices([0.0, 0.0, 3.0, 2.0], 4, 3, &boundary_poke).unwrap();
    assert!(
        g.contours(&[1.0]).unwrap().is_empty(),
        "boundary-poking threshold-tie ridge must not emit a folded spike"
    );

    // 5. Real contour with attached interior threshold-tie spike -> clean closed ring, no spike.
    let attached_interior = vec![
        0.0, 0.0, 0.0, 0.0, 0.0, //
        0.0, 2.0, 1.0, 1.0, 0.0, //
        0.0, 2.0, 0.0, 0.0, 0.0, //
        0.0, 0.0, 0.0, 0.0, 0.0, //
    ];
    let mut v = Violations::default();
    check_contours(&attached_interior, 5, 4, &[1.0], &mut v);
    assert_eq!(v.total_lines, 1, "expected 1 clean closed contour loop");
    assert_eq!(
        v.total(),
        0,
        "attached interior spike violated invariants: spikes={} degen={}",
        v.backtrack_spike,
        v.degen_closed
    );

    // 6. Real contour with boundary-attached threshold-tie spike (straddling seam!) -> clean ring.
    let attached_boundary = vec![
        0.0, 0.0, 0.0, 0.0, //
        1.0, 1.0, 2.0, 0.0, //
        0.0, 0.0, 0.0, 0.0, //
    ];
    let mut v = Violations::default();
    check_contours(&attached_boundary, 4, 3, &[1.0], &mut v);
    assert_eq!(v.total_lines, 1, "expected 1 clean closed contour loop");
    assert_eq!(
        v.total(),
        0,
        "boundary-attached spike violated invariants: spikes={} degen={}",
        v.backtrack_spike,
        v.degen_closed
    );

    // 7. Valid 2x2 plateau equal to z=1.0 still produces its clean 5-vertex closed square ring.
    let plateau = vec![
        0.0, 0.0, 0.0, 0.0, //
        0.0, 1.0, 1.0, 0.0, //
        0.0, 1.0, 1.0, 0.0, //
        0.0, 0.0, 0.0, 0.0, //
    ];
    let g = NodeGrid::vertices([0.0, 0.0, 3.0, 3.0], 4, 4, &plateau).unwrap();
    let res = g.contours(&[1.0]).unwrap();
    assert_eq!(res.len(), 1);
    assert_eq!(res[0].lines.len(), 1);
    assert_eq!(res[0].lines[0].len(), 5);
    assert_eq!(res[0].lines[0].first(), res[0].lines[0].last());
}

#[test]
fn seeded_500_grid_contour_topology_sweep() {
    let mut rng = SplitMix64(SEED);
    let mut v = Violations::default();

    for i in 0..SWEEP_GRIDS {
        let w = rng.range_usize(3, 12);
        let h = rng.range_usize(3, 12);
        let mut vals = Vec::with_capacity(w * h);
        let levels: Vec<f64> = match i % 4 {
            0 => {
                // Discrete integer DEM (0..5) with exact-hit levels
                for _ in 0..w * h {
                    vals.push(rng.range_usize(0, 5) as f64);
                }
                vec![1.0, 2.0, 3.0]
            }
            1 => {
                // Discrete integer DEM with ~20% NaN voids
                for _ in 0..w * h {
                    if rng.next_f64() < 0.2 {
                        vals.push(f64::NAN);
                    } else {
                        vals.push(rng.range_usize(0, 4) as f64);
                    }
                }
                vec![0.5, 1.0, 2.0]
            }
            2 => {
                // Saddle-heavy checkerboard with occasional exact-level ties
                for r in 0..h {
                    for c in 0..w {
                        let base = if (r + c) % 2 == 0 { 1.0 } else { -1.0 };
                        let val = if rng.next_f64() < 0.15 { 0.0 } else { base };
                        vals.push(val);
                    }
                }
                vec![-0.5, 0.0, 0.5]
            }
            _ => {
                // Continuous random values with quantized flat patches
                for _ in 0..w * h {
                    let u = rng.next_f64();
                    vals.push(if u < 0.3 { 0.0 } else { u * 4.0 - 1.0 });
                }
                vec![0.0, 1.0, 2.0]
            }
        };
        check_contours(&vals, w, h, &levels, &mut v);
    }

    assert!(v.total_lines > 5_000, "expected thousands of contour lines");
    assert_eq!(
        v.total(),
        0,
        "contour topology violations across {SWEEP_GRIDS} grids ({} lines): \
         oob={} dup={} degen_closed={} backtrack_spike={} dangling={} level_mismatch={}",
        v.total_lines,
        v.non_finite_or_oob,
        v.consec_dup,
        v.degen_closed,
        v.backtrack_spike,
        v.dangling_open,
        v.level_mismatch,
    );
}

/// Regression oracle for #48: two contour lobes joined by a zero-width threshold-equal
/// ridge must split into 2 separate closed loops with no self-retracing bridge segment
/// `(2, 1) <-> (3, 1)`.
#[test]
fn threshold_tie_bridge_between_two_lobes_splits_into_two_loops_48() {
    let grid = NodeGrid::vertices(
        [0.0, 0.0, 5.0, 2.0],
        6,
        3,
        vec![
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2.0, 1.0, 1.0, 2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            0.0,
        ],
    )
    .unwrap();
    let contours = grid.contours(&[1.0]).unwrap();
    assert_eq!(contours.len(), 1);
    assert_eq!(
        contours[0].lines.len(),
        2,
        "two peaks joined by a zero-width z=1 ridge must emit 2 separate loops, got {:?}",
        contours[0].lines
    );
}

fn has_antiparallel_retrace(lines: &[Vec<[f64; 2]>]) -> bool {
    let mut segs: Vec<([u64; 2], [u64; 2])> = Vec::new();
    for line in lines {
        for w in line.windows(2) {
            let a = [w[0][0].to_bits(), w[0][1].to_bits()];
            let b = [w[1][0].to_bits(), w[1][1].to_bits()];
            if segs.iter().any(|&(u, v)| u == b && v == a) {
                return true;
            }
            segs.push((a, b));
        }
    }
    false
}

#[test]
fn threshold_tie_connectivity_controls_and_perturbations_48() {
    fn shoelace_2x_f64(ring: &[[f64; 2]]) -> f64 {
        let n = ring.len();
        (0..n)
            .map(|i| {
                let (a, b) = (ring[i], ring[(i + 1) % n]);
                a[0] * b[1] - b[0] * a[1]
            })
            .sum()
    }

    // Positive controls: zero-width threshold-tie bridges and single-vertex pinches split
    // into 2 simple loops with consistent high-on-right orientation and no retracing.
    let vertical_bridge = vec![
        0.0, 0.0, 0.0, //
        0.0, 2.0, 0.0, //
        0.0, 1.0, 0.0, //
        0.0, 1.0, 0.0, //
        0.0, 2.0, 0.0, //
        0.0, 0.0, 0.0, //
    ];
    let g = NodeGrid::vertices([0.0, 0.0, 2.0, 5.0], 3, 6, &vertical_bridge).unwrap();
    let res = g.contours(&[1.0]).unwrap();
    assert_eq!(res[0].lines.len(), 2);
    assert!(!has_antiparallel_retrace(&res[0].lines));
    for ring in &res[0].lines {
        assert_eq!(ring.first(), ring.last());
        assert!(
            shoelace_2x_f64(ring) < 0.0,
            "peak loop must be CW (high on right) in Y-up"
        );
    }

    let three_node_bridge = vec![
        0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, //
        0.0, 2.0, 1.0, 1.0, 1.0, 2.0, 0.0, //
        0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, //
    ];
    let g = NodeGrid::vertices([0.0, 0.0, 6.0, 2.0], 7, 3, &three_node_bridge).unwrap();
    let res = g.contours(&[1.0]).unwrap();
    assert_eq!(res[0].lines.len(), 2);
    assert!(!has_antiparallel_retrace(&res[0].lines));

    // L-shaped bridge has a 3-corner cell at the bend (like `t_ridge`), so marching squares
    // forms 2 peak loops + 1 clean corner triangle, with zero retracing edges.
    let l_bridge = vec![
        0.0, 0.0, 0.0, 0.0, 0.0, //
        0.0, 2.0, 1.0, 1.0, 0.0, //
        0.0, 0.0, 0.0, 1.0, 0.0, //
        0.0, 0.0, 0.0, 2.0, 0.0, //
        0.0, 0.0, 0.0, 0.0, 0.0, //
    ];
    let g = NodeGrid::vertices([0.0, 0.0, 4.0, 4.0], 5, 5, &l_bridge).unwrap();
    let res = g.contours(&[1.0]).unwrap();
    assert_eq!(res[0].lines.len(), 3);
    assert!(!has_antiparallel_retrace(&res[0].lines));
    for ring in &res[0].lines {
        assert_eq!(ring.first(), ring.last());
        assert!(shoelace_2x_f64(ring) < 0.0);
    }

    // Single-vertex pinch between two peaks -> 2 CW loops.
    let peak_pinch = vec![
        0.0, 0.0, 0.0, 0.0, 0.0, //
        0.0, 2.0, 1.0, 2.0, 0.0, //
        0.0, 0.0, 0.0, 0.0, 0.0, //
    ];
    let g = NodeGrid::vertices([0.0, 0.0, 4.0, 2.0], 5, 3, &peak_pinch).unwrap();
    let res = g.contours(&[1.0]).unwrap();
    assert_eq!(res[0].lines.len(), 2);
    assert!(!has_antiparallel_retrace(&res[0].lines));
    for ring in &res[0].lines {
        assert_eq!(ring.first(), ring.last());
        assert!(shoelace_2x_f64(ring) < 0.0);
    }

    // Single-vertex pinch between two depressions -> 2 CCW loops (high outside on right).
    let hole_pinch = vec![
        2.0, 2.0, 2.0, 2.0, 2.0, //
        2.0, 0.0, 1.0, 0.0, 2.0, //
        2.0, 2.0, 2.0, 2.0, 2.0, //
    ];
    let g = NodeGrid::vertices([0.0, 0.0, 4.0, 2.0], 5, 3, &hole_pinch).unwrap();
    let res = g.contours(&[1.0]).unwrap();
    assert_eq!(res[0].lines.len(), 2);
    assert!(!has_antiparallel_retrace(&res[0].lines));
    for ring in &res[0].lines {
        assert_eq!(ring.first(), ring.last());
        assert!(
            shoelace_2x_f64(ring) > 0.0,
            "depression loop must be CCW (high on right) in Y-up"
        );
    }

    // Negative controls: genuine positive-width bridges stay 1 single loop.
    let wide_bridge = vec![
        0.0, 0.0, 0.0, 0.0, 0.0, 0.0, //
        0.0, 2.0, 1.5, 1.5, 2.0, 0.0, //
        0.0, 0.0, 0.0, 0.0, 0.0, 0.0, //
    ];
    let g = NodeGrid::vertices([0.0, 0.0, 5.0, 2.0], 6, 3, &wide_bridge).unwrap();
    let res = g.contours(&[1.0]).unwrap();
    assert_eq!(res[0].lines.len(), 1);
    assert!(shoelace_2x_f64(&res[0].lines[0]) < 0.0);

    let diag_connected = vec![
        0.0, 0.0, 0.0, 0.0, //
        0.0, 2.0, 1.0, 0.0, //
        0.0, 1.0, 2.0, 0.0, //
        0.0, 0.0, 0.0, 0.0, //
    ];
    let g = NodeGrid::vertices([0.0, 0.0, 3.0, 3.0], 4, 4, &diag_connected).unwrap();
    let res = g.contours(&[1.0]).unwrap();
    assert_eq!(res[0].lines.len(), 1);
    assert!(shoelace_2x_f64(&res[0].lines[0]) < 0.0);

    // Threshold perturbations on the #48 bridge and pinch grids:
    // z < 1 merges into 1 loop; z == 1 and z > 1 split into 2 loops.
    let bridge_48 = vec![
        0.0, 0.0, 0.0, 0.0, 0.0, 0.0, //
        0.0, 2.0, 1.0, 1.0, 2.0, 0.0, //
        0.0, 0.0, 0.0, 0.0, 0.0, 0.0, //
    ];
    let g_bridge = NodeGrid::vertices([0.0, 0.0, 5.0, 2.0], 6, 3, &bridge_48).unwrap();
    let g_pinch = NodeGrid::vertices([0.0, 0.0, 4.0, 2.0], 5, 3, &peak_pinch).unwrap();
    for g in [&g_bridge, &g_pinch] {
        assert_eq!(g.contours(&[1.0 - 1e-6]).unwrap()[0].lines.len(), 1);
        assert_eq!(g.contours(&[1.0]).unwrap()[0].lines.len(), 2);
        assert_eq!(g.contours(&[1.0 + 1e-6]).unwrap()[0].lines.len(), 2);
    }

    // Open-line orientation control: high side is always on the right in Y-up world space.
    let right_high =
        NodeGrid::vertices([0.0, 0.0, 1.0, 1.0], 2, 2, vec![0.0, 2.0, 0.0, 2.0]).unwrap();
    assert_eq!(
        right_high.contours(&[1.0]).unwrap()[0].lines,
        vec![vec![[0.5, 0.0], [0.5, 1.0]]]
    );
    let left_high =
        NodeGrid::vertices([0.0, 0.0, 1.0, 1.0], 2, 2, vec![2.0, 0.0, 2.0, 0.0]).unwrap();
    assert_eq!(
        left_high.contours(&[1.0]).unwrap()[0].lines,
        vec![vec![[0.5, 1.0], [0.5, 0.0]]]
    );
}

#[test]
fn nodata_adjacent_vertex_level_check_48() {
    let vals = vec![0.0, 0.0, f64::NAN, 2.0, 2.0, f64::NAN];
    assert_eq!(bilinear_at(&vals, 3, 2, 1.0, 0.5), Some(1.0));
    let mut v = Violations::default();
    check_contours(&vals, 3, 2, &[1.0], &mut v);
    assert_eq!(v.total_lines, 1);
    assert_eq!(v.total(), 0);
}
