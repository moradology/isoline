//! Integer-grid MVT polygon topology validation and snap-rounding repair.
//!
//! Quantizing floating-point polygon coordinates onto the integer MVT grid can introduce:
//! - self-intersections within a single ring (issue #34),
//! - hole vertices that round outside their exterior ring and cross it (issue #49),
//! - overlapping holes / escaped degenerate holes, or
//! - rings of one feature that touch along a 1D edge or at a T-junction, or polygons of a
//!   `MultiPolygon` that overlap (issue #70).
//!
//! Validation runs once per feature over the rings of all of its polygons. Features whose
//! rings neither cross nor touch (other than at shared vertices) and whose face winding numbers
//! stay within `{0, 1}` pass an exact `O(n log n)` sweep-line check and are preserved
//! untouched. Otherwise iterative exact `i128` snap-rounding subdivides crossing and touching
//! edges onto the integer grid, builds the resulting planar subdivision, computes exact face
//! winding numbers, and extracts the simple MVT 2.1 boundary rings of the positive-winding
//! (`w > 0`) solid region, so that the decoded feature is a valid OGC `Polygon` /
//! `MultiPolygon`.

use std::cmp::{Ordering, Reverse};
use std::collections::{BTreeMap, BTreeSet, BinaryHeap, HashMap, HashSet, VecDeque};
use std::ops::Bound::{Excluded, Included};

use crate::geom::shoelace_2x_i128;

use super::sanitize_int_ring;

const MAX_SNAP_PASSES: usize = 8;
const MAX_PAIR_CHECKS_PER_PASS: usize = 5_000_000;
const MAX_REPAIR_EDGES: usize = 500_000;

pub(super) type IntRing = Vec<[i32; 2]>;
pub(super) type IntPolygon = (IntRing, Vec<IntRing>);

/// Exact integer orientation `(b - a) x (c - a)` in `i128`.
///
/// In Y-down coordinates: `> 0` means `c` is to the right of `a -> b`, `< 0` to the left,
/// `0` collinear.
#[inline]
fn orient_i128(a: [i32; 2], b: [i32; 2], c: [i32; 2]) -> i128 {
    (i128::from(b[0]) - i128::from(a[0])) * (i128::from(c[1]) - i128::from(a[1]))
        - (i128::from(b[1]) - i128::from(a[1])) * (i128::from(c[0]) - i128::from(a[0]))
}

#[inline]
fn point_on_open_segment(p: [i32; 2], a: [i32; 2], b: [i32; 2]) -> bool {
    if p == a || p == b {
        return false;
    }
    p[0] >= a[0].min(b[0])
        && p[0] <= a[0].max(b[0])
        && p[1] >= a[1].min(b[1])
        && p[1] <= a[1].max(b[1])
        && orient_i128(a, b, p) == 0
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum SegRelation {
    /// Segments are disjoint or meet only at a single shared endpoint without collinear overlap.
    Disjoint,
    /// Segments properly cross in their open interiors.
    ProperCrossing,
    /// Collinear interior overlap, duplicate/antiparallel edges, or an endpoint strictly inside
    /// the other segment (T-junction).
    TouchOrOverlap,
}

#[inline]
fn segment_relation(a: [i32; 2], b: [i32; 2], c: [i32; 2], d: [i32; 2]) -> SegRelation {
    if a[0].max(b[0]) < c[0].min(d[0])
        || c[0].max(d[0]) < a[0].min(b[0])
        || a[1].max(b[1]) < c[1].min(d[1])
        || c[1].max(d[1]) < a[1].min(b[1])
    {
        return SegRelation::Disjoint;
    }

    let o1 = orient_i128(a, b, c);
    let o2 = orient_i128(a, b, d);
    let o3 = orient_i128(c, d, a);
    let o4 = orient_i128(c, d, b);

    if o1 != 0 && o2 != 0 && o3 != 0 && o4 != 0 && (o1 > 0) != (o2 > 0) && (o3 > 0) != (o4 > 0) {
        return SegRelation::ProperCrossing;
    }

    if o1 == 0 && o2 == 0 {
        let overlap = if a[0] != b[0] {
            a[0].min(b[0]).max(c[0].min(d[0])) < a[0].max(b[0]).min(c[0].max(d[0]))
        } else {
            a[1].min(b[1]).max(c[1].min(d[1])) < a[1].max(b[1]).min(c[1].max(d[1]))
        };
        return if overlap {
            SegRelation::TouchOrOverlap
        } else {
            SegRelation::Disjoint
        };
    }

    if (o1 == 0 && point_on_open_segment(c, a, b))
        || (o2 == 0 && point_on_open_segment(d, a, b))
        || (o3 == 0 && point_on_open_segment(a, c, d))
        || (o4 == 0 && point_on_open_segment(b, c, d))
    {
        return SegRelation::TouchOrOverlap;
    }

    SegRelation::Disjoint
}

/// Exact integer point-in-or-on-ring test for a point expressed in doubled coordinates `2 * p`,
/// allowing exact midpoint tests (`a + b`) with zero floating-point error.
fn point_in_or_on_int_ring_2x(pt2: [i64; 2], ring: &[[i32; 2]]) -> bool {
    let n = ring.len();
    if n < 3 {
        return false;
    }
    let px = i128::from(pt2[0]);
    let py = i128::from(pt2[1]);
    let mut inside = false;
    let mut j = n - 1;
    for i in 0..n {
        let xi = i128::from(ring[i][0]) * 2;
        let yi = i128::from(ring[i][1]) * 2;
        let xj = i128::from(ring[j][0]) * 2;
        let yj = i128::from(ring[j][1]) * 2;

        let cross = (px - xj) * (yi - yj) - (py - yj) * (xi - xj);
        if cross == 0
            && px >= xi.min(xj)
            && px <= xi.max(xj)
            && py >= yi.min(yj)
            && py <= yi.max(yj)
        {
            return true;
        }

        if (yi > py) != (yj > py) {
            let dy = yj - yi;
            let lhs = (px - xi) * dy;
            let rhs = (xj - xi) * (py - yi);
            let crosses = if dy > 0 { lhs < rhs } else { lhs > rhs };
            if crosses {
                inside = !inside;
            }
        }
        j = i;
    }
    inside
}

#[inline]
fn ring_bbox(ring: &[[i32; 2]]) -> ([i32; 2], [i32; 2]) {
    let mut min_x = i32::MAX;
    let mut min_y = i32::MAX;
    let mut max_x = i32::MIN;
    let mut max_y = i32::MIN;
    for &[x, y] in ring {
        min_x = min_x.min(x);
        min_y = min_y.min(y);
        max_x = max_x.max(x);
        max_y = max_y.max(y);
    }
    ([min_x, min_y], [max_x, max_y])
}

#[inline]
fn bbox_contains(outer: ([i32; 2], [i32; 2]), inner: ([i32; 2], [i32; 2])) -> bool {
    inner.0[0] >= outer.0[0]
        && inner.0[1] >= outer.0[1]
        && inner.1[0] <= outer.1[0]
        && inner.1[1] <= outer.1[1]
}

// ---------------------------------------------------------------------------
// O(n log n) Shamos-Hoey sweep-line intersection detector (deterministic treap)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
struct SweepSeg {
    p: [i32; 2],
    q: [i32; 2],
    ring_idx: usize,
    /// Winding change when crossing the segment towards larger `y`: `+1` if the ring
    /// traverses it `p -> q`, `-1` if `q -> p`.
    dir: i32,
}

#[derive(Clone, Copy)]
struct TreapNode {
    seg_id: usize,
    prio: u64,
    left: usize,
    right: usize,
}

const NIL: usize = usize::MAX;

struct Treap {
    nodes: Vec<TreapNode>,
    root: usize,
}

impl Treap {
    fn with_capacity(cap: usize) -> Self {
        Self {
            nodes: Vec::with_capacity(cap),
            root: NIL,
        }
    }

    #[inline]
    fn prio(seg_id: usize) -> u64 {
        (seg_id as u64)
            .wrapping_mul(0x9E37_79B9_7F4A_7C15)
            .rotate_left(17)
            ^ 0xBF58_476D_1CE4_E5B9
    }

    fn split_by(&mut self, node: usize, go_right: &impl Fn(usize) -> bool) -> (usize, usize) {
        if node == NIL {
            return (NIL, NIL);
        }
        if go_right(self.nodes[node].seg_id) {
            let r = self.nodes[node].right;
            let (rl, rr) = self.split_by(r, go_right);
            self.nodes[node].right = rl;
            (node, rr)
        } else {
            let l = self.nodes[node].left;
            let (ll, lr) = self.split_by(l, go_right);
            self.nodes[node].left = lr;
            (ll, node)
        }
    }

    fn merge(&mut self, a: usize, b: usize) -> usize {
        if a == NIL {
            return b;
        }
        if b == NIL {
            return a;
        }
        if self.nodes[a].prio > self.nodes[b].prio {
            let ar = self.nodes[a].right;
            self.nodes[a].right = self.merge(ar, b);
            a
        } else {
            let bl = self.nodes[b].left;
            self.nodes[b].left = self.merge(a, bl);
            b
        }
    }

    fn min_seg(&self, mut node: usize) -> Option<usize> {
        if node == NIL {
            return None;
        }
        while self.nodes[node].left != NIL {
            node = self.nodes[node].left;
        }
        Some(self.nodes[node].seg_id)
    }

    fn max_seg(&self, mut node: usize) -> Option<usize> {
        if node == NIL {
            return None;
        }
        while self.nodes[node].right != NIL {
            node = self.nodes[node].right;
        }
        Some(self.nodes[node].seg_id)
    }

    fn insert(
        &mut self,
        seg_id: usize,
        cmp: impl Fn(usize, usize) -> Ordering,
    ) -> (Option<usize>, Option<usize>) {
        let root = self.root;
        let (l, r) = self.split_by(root, &|other| cmp(other, seg_id) == Ordering::Less);
        let prev = self.max_seg(l);
        let next = self.min_seg(r);
        let idx = self.nodes.len();
        self.nodes.push(TreapNode {
            seg_id,
            prio: Self::prio(seg_id),
            left: NIL,
            right: NIL,
        });
        let lr = self.merge(l, idx);
        self.root = self.merge(lr, r);
        (prev, next)
    }

    fn remove(
        &mut self,
        seg_id: usize,
        cmp: impl Fn(usize, usize) -> Ordering,
    ) -> (Option<usize>, Option<usize>) {
        let root = self.root;
        let (l, mr) = self.split_by(root, &|other| cmp(other, seg_id) == Ordering::Less);
        let (_m, r) = self.split_by(mr, &|other| cmp(other, seg_id) == Ordering::Equal);
        let prev = self.max_seg(l);
        let next = self.min_seg(r);
        self.root = self.merge(l, r);
        (prev, next)
    }

    /// Visit active segments in order starting from the first with `y(x) >= y_lo`, stopping once
    /// `visit` returns `false`.
    fn for_each_in_y_range(
        &mut self,
        y_lt_lo: impl Fn(usize) -> bool,
        mut visit: impl FnMut(usize) -> bool,
    ) {
        let root = self.root;
        let (l, r) = self.split_by(root, &y_lt_lo);
        let mut stack = Vec::new();
        let mut cur = r;
        while cur != NIL || !stack.is_empty() {
            while cur != NIL {
                stack.push(cur);
                cur = self.nodes[cur].left;
            }
            let n = stack.pop().unwrap();
            if !visit(self.nodes[n].seg_id) {
                break;
            }
            cur = self.nodes[n].right;
        }
        self.root = self.merge(l, r);
    }
}

/// Compare two active non-vertical segments at `sweep_x`.
///
/// Both segments satisfy `p[0] < q[0]` and `p[0] <= sweep_x <= q[0]`.
#[inline]
fn cmp_segs_at_x(
    segs: &[SweepSeg],
    a: usize,
    b: usize,
    sweep_x: i32,
    approach_from_left: bool,
) -> Ordering {
    if a == b {
        return Ordering::Equal;
    }
    let sa = segs[a];
    let sb = segs[b];
    let dxa = i128::from(sa.q[0]) - i128::from(sa.p[0]);
    let dya = i128::from(sa.q[1]) - i128::from(sa.p[1]);
    let dxb = i128::from(sb.q[0]) - i128::from(sb.p[0]);
    let dyb = i128::from(sb.q[1]) - i128::from(sb.p[1]);

    let ya_num = i128::from(sa.p[1]) * dxa + (i128::from(sweep_x) - i128::from(sa.p[0])) * dya;
    let yb_num = i128::from(sb.p[1]) * dxb + (i128::from(sweep_x) - i128::from(sb.p[0])) * dyb;

    let ord = (ya_num * dxb).cmp(&(yb_num * dxa));
    if ord != Ordering::Equal {
        return ord;
    }
    let slope_ord = (dya * dxb).cmp(&(dyb * dxa));
    if slope_ord != Ordering::Equal {
        return if approach_from_left {
            slope_ord.reverse()
        } else {
            slope_ord
        };
    }
    a.cmp(&b)
}

/// Compare `y_seg(sweep_x)` against integer `y`.
#[inline]
fn seg_y_cmp_at_x(seg: SweepSeg, sweep_x: i32, y: i32) -> Ordering {
    let dx = i128::from(seg.q[0]) - i128::from(seg.p[0]);
    let dy = i128::from(seg.q[1]) - i128::from(seg.p[1]);
    let lhs = i128::from(seg.p[1]) * dx + (i128::from(sweep_x) - i128::from(seg.p[0])) * dy;
    let rhs = i128::from(y) * dx;
    lhs.cmp(&rhs)
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum ScanOutcome {
    /// No crossings, no touches other than shared vertices, and every face has winding number
    /// `0` or `1`: exteriors are not nested inside solid area and every hole lies in solid area.
    Clean,
    /// Every ring is simple and no two rings properly cross, but two rings touch at a
    /// T-junction or along a collinear 1D overlap, or some face has a winding number outside
    /// `{0, 1}` (overlapping polygons, a hole outside any exterior, or nested holes).
    Suspect,
    /// A ring self-intersects or self-touches, or two rings properly cross.
    NeedsRepair,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum EventKind {
    End,
    Vertical,
    Start,
}

#[derive(Clone, Copy)]
struct SweepEvent {
    x: i32,
    kind: EventKind,
    seg_id: usize,
}

fn scan_rings_topology<R: AsRef<[[i32; 2]]>>(rings: &[R]) -> ScanOutcome {
    let total_edges: usize = rings.iter().map(|r| r.as_ref().len()).sum();
    if total_edges < 3 {
        return ScanOutcome::Clean;
    }

    let mut segs = Vec::with_capacity(total_edges);
    let mut events = Vec::with_capacity(total_edges * 2);

    for (ring_idx, ring) in rings.iter().enumerate() {
        let ring = ring.as_ref();
        let n = ring.len();
        for i in 0..n {
            let a = ring[i];
            let b = ring[(i + 1) % n];
            if a == b {
                continue;
            }
            let (p, q, dir) = if (a[0], a[1]) < (b[0], b[1]) {
                (a, b, 1)
            } else {
                (b, a, -1)
            };
            let seg_id = segs.len();
            segs.push(SweepSeg {
                p,
                q,
                ring_idx,
                dir,
            });
            if p[0] == q[0] {
                events.push(SweepEvent {
                    x: p[0],
                    kind: EventKind::Vertical,
                    seg_id,
                });
            } else {
                events.push(SweepEvent {
                    x: p[0],
                    kind: EventKind::Start,
                    seg_id,
                });
                events.push(SweepEvent {
                    x: q[0],
                    kind: EventKind::End,
                    seg_id,
                });
            }
        }
    }

    events.sort_unstable_by_key(|e| {
        let k = match e.kind {
            EventKind::End => 0u8,
            EventKind::Vertical => 1u8,
            EventKind::Start => 2u8,
        };
        (e.x, k)
    });

    let mut treap = Treap::with_capacity(segs.len());
    let mut has_cross_ring_touch = false;

    let check_pair = |a: usize, b: usize, cross_touch: &mut bool| -> bool {
        let sa = segs[a];
        let sb = segs[b];
        match segment_relation(sa.p, sa.q, sb.p, sb.q) {
            SegRelation::Disjoint => false,
            SegRelation::ProperCrossing => true,
            SegRelation::TouchOrOverlap => {
                if sa.ring_idx == sb.ring_idx {
                    true
                } else {
                    *cross_touch = true;
                    false
                }
            }
        }
    };

    // Winding number of the face directly above (towards larger `y`) each non-vertical
    // segment, valid whenever no crossing or touch has been seen so far.
    let mut winding_above = vec![0i32; segs.len()];
    let mut bad_winding = false;
    let mut starts: Vec<usize> = Vec::new();

    let mut verticals: Vec<usize> = Vec::new();
    let mut endpoint_ys: Vec<(i32, usize)> = Vec::new();

    let mut idx = 0;
    while idx < events.len() {
        let x = events[idx].x;
        let group_start = idx;
        while idx < events.len() && events[idx].x == x {
            idx += 1;
        }
        let group = &events[group_start..idx];

        verticals.clear();
        endpoint_ys.clear();

        // Phase A: Remove all End events at `x` (tree order uses approach-from-left).
        for ev in group {
            match ev.kind {
                EventKind::End => {
                    let s = ev.seg_id;
                    endpoint_ys.push((segs[s].q[1], segs[s].ring_idx));
                    let (prev, next) = treap.remove(s, |a, b| cmp_segs_at_x(&segs, a, b, x, true));
                    if let Some(p) = prev
                        && check_pair(p, s, &mut has_cross_ring_touch)
                    {
                        return ScanOutcome::NeedsRepair;
                    }
                    if let Some(n) = next
                        && check_pair(s, n, &mut has_cross_ring_touch)
                    {
                        return ScanOutcome::NeedsRepair;
                    }
                    if let (Some(p), Some(n)) = (prev, next)
                        && check_pair(p, n, &mut has_cross_ring_touch)
                    {
                        return ScanOutcome::NeedsRepair;
                    }
                }
                EventKind::Vertical => verticals.push(ev.seg_id),
                EventKind::Start => {
                    endpoint_ys.push((segs[ev.seg_id].p[1], segs[ev.seg_id].ring_idx))
                }
            }
        }

        // Phase B: Check Vertical segments at `x` against each other, endpoints at `x`, and
        // active continuing segments strictly spanning `x`.
        if !verticals.is_empty() {
            verticals.sort_unstable_by_key(|&id| (segs[id].p[1], segs[id].q[1]));
            for w in verticals.windows(2) {
                if check_pair(w[0], w[1], &mut has_cross_ring_touch) {
                    return ScanOutcome::NeedsRepair;
                }
            }
            if !endpoint_ys.is_empty() {
                endpoint_ys.sort_unstable_by_key(|&(y, _)| y);
                let mut vi = 0usize;
                for &(ey, ering) in &endpoint_ys {
                    while vi < verticals.len() && segs[verticals[vi]].q[1] <= ey {
                        vi += 1;
                    }
                    for &vid in &verticals[vi..] {
                        let vs = segs[vid];
                        if vs.p[1] >= ey {
                            break;
                        }
                        if ey >= vs.q[1] {
                            continue;
                        }
                        // `vs.p[1] < ey < vs.q[1]`: endpoint strictly inside vertical segment.
                        if vs.ring_idx == ering {
                            return ScanOutcome::NeedsRepair;
                        }
                        has_cross_ring_touch = true;
                    }
                }
            }
            for &vid in &verticals {
                let vs = segs[vid];
                let mut needs_repair = false;
                treap.for_each_in_y_range(
                    |sid| seg_y_cmp_at_x(segs[sid], x, vs.p[1]) == Ordering::Less,
                    |sid| {
                        let c_hi = seg_y_cmp_at_x(segs[sid], x, vs.q[1]);
                        if c_hi == Ordering::Greater {
                            return false;
                        }
                        if check_pair(vid, sid, &mut has_cross_ring_touch) {
                            needs_repair = true;
                            return false;
                        }
                        true
                    },
                );
                if needs_repair {
                    return ScanOutcome::NeedsRepair;
                }
            }
        }

        // Phase C: Insert all Start events at `x` (tree order uses advance-to-right), bottom
        // to top so that each segment's predecessor at insertion time is its final lower
        // neighbour just right of `x`. The face below the new segment is then the face above
        // that neighbour, which propagates exact winding numbers through the sweep.
        starts.clear();
        starts.extend(
            group
                .iter()
                .filter(|ev| ev.kind == EventKind::Start)
                .map(|ev| ev.seg_id),
        );
        if starts.len() > 1 {
            starts.sort_unstable_by(|&a, &b| cmp_segs_at_x(&segs, a, b, x, false));
        }
        for &s in &starts {
            let (prev, next) = treap.insert(s, |a, b| cmp_segs_at_x(&segs, a, b, x, false));
            if let Some(p) = prev
                && check_pair(p, s, &mut has_cross_ring_touch)
            {
                return ScanOutcome::NeedsRepair;
            }
            if let Some(n) = next
                && check_pair(s, n, &mut has_cross_ring_touch)
            {
                return ScanOutcome::NeedsRepair;
            }
            let below = prev.map_or(0, |p| winding_above[p]);
            let above = below + segs[s].dir;
            winding_above[s] = above;
            bad_winding |= !(0..=1).contains(&below) || !(0..=1).contains(&above);
        }
    }

    if has_cross_ring_touch || bad_winding {
        ScanOutcome::Suspect
    } else {
        ScanOutcome::Clean
    }
}

// ---------------------------------------------------------------------------
// Exact i128 snap-rounding + planar face winding extraction
// ---------------------------------------------------------------------------

#[inline]
fn canonical_edge(a: [i32; 2], b: [i32; 2]) -> (([i32; 2], [i32; 2]), i32) {
    if (a[0], a[1]) < (b[0], b[1]) {
        ((a, b), 1)
    } else {
        ((b, a), -1)
    }
}

fn add_weighted_edge(
    weights: &mut BTreeMap<([i32; 2], [i32; 2]), i32>,
    a: [i32; 2],
    b: [i32; 2],
    w: i32,
) {
    if a == b || w == 0 {
        return;
    }
    let (key, sign) = canonical_edge(a, b);
    let delta = w.saturating_mul(sign);
    let entry = weights.entry(key).or_insert(0);
    *entry = entry.saturating_add(delta);
    if *entry == 0 {
        weights.remove(&key);
    }
}

/// Exact rounded integer intersection point of two properly crossing integer segments.
fn round_intersection_i32(a: [i32; 2], b: [i32; 2], c: [i32; 2], d: [i32; 2]) -> [i32; 2] {
    // Canonicalize segment order so the rounded grid point is symmetric in `(a,b)` and `(c,d)`.
    let (a, b, c, d) = if (a, b) <= (c, d) {
        (a, b, c, d)
    } else {
        (c, d, a, b)
    };
    let ax = i128::from(a[0]);
    let ay = i128::from(a[1]);
    let d1x = i128::from(b[0]) - ax;
    let d1y = i128::from(b[1]) - ay;
    let d2x = i128::from(d[0]) - i128::from(c[0]);
    let d2y = i128::from(d[1]) - i128::from(c[1]);
    let mut denom = d1x * d2y - d1y * d2x;
    let mut num_t = (i128::from(c[0]) - ax) * d2y - (i128::from(c[1]) - ay) * d2x;
    if denom < 0 {
        denom = -denom;
        num_t = -num_t;
    }
    let round_div = |num: i128, den: i128| -> i128 {
        if num >= 0 {
            (num + den / 2) / den
        } else {
            (num - den / 2) / den
        }
    };
    let ix = ax + round_div(num_t * d1x, denom);
    let iy = ay + round_div(num_t * d1y, denom);
    let lo_x = i128::from(a[0].min(b[0]).max(c[0].min(d[0])));
    let hi_x = i128::from(a[0].max(b[0]).min(c[0].max(d[0])));
    let lo_y = i128::from(a[1].min(b[1]).max(c[1].min(d[1])));
    let hi_y = i128::from(a[1].max(b[1]).min(c[1].max(d[1])));
    [ix.clamp(lo_x, hi_x) as i32, iy.clamp(lo_y, hi_y) as i32]
}

/// Outcome of one snap-rounding pass over the current edge set.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum SnapStep {
    /// Every candidate pair was examined and no edge needs splitting: the edge set is planar.
    Converged,
    /// Every candidate pair was examined and at least one split point was recorded.
    SplitFound,
    /// The pair-check budget ran out before every candidate pair was examined. The edge set
    /// may still hold unresolved crossings or overlaps and must never be treated as planar.
    BudgetExhausted,
}

type IntBox = ([i32; 2], [i32; 2]);

/// Call `visit(i, j)` exactly once for every unordered pair of `boxes` whose closed bounding
/// boxes intersect, in `O((n + k) log n)` for `k` reported pairs regardless of how box sizes
/// are distributed (no global cell size is involved).
///
/// Boxes are swept by ascending `x_min`. The boxes still alive in `x` are kept in two
/// structures over `y`: an ordered set of their `y_min` (reports the boxes starting strictly
/// inside the new box's `y` span) and a segment tree over the distinct `y_min` values
/// (reports the boxes whose `y` span contains the new box's `y_min`).
///
/// Returns `false` as soon as more than `max_pairs` pairs would be reported; the pairs
/// visited up to then are an arbitrary subset.
fn for_each_bbox_overlap(
    boxes: &[IntBox],
    max_pairs: usize,
    mut visit: impl FnMut(usize, usize),
) -> bool {
    let n = boxes.len();
    let mut pairs = 0usize;

    if n <= 128 {
        for i in 0..n {
            for j in (i + 1)..n {
                let (a, b) = (boxes[i], boxes[j]);
                if a.0[0] <= b.1[0] && b.0[0] <= a.1[0] && a.0[1] <= b.1[1] && b.0[1] <= a.1[1] {
                    pairs += 1;
                    if pairs > max_pairs {
                        return false;
                    }
                    visit(i, j);
                }
            }
        }
        return true;
    }

    let mut ys: Vec<i32> = boxes.iter().map(|b| b.0[1]).collect();
    ys.sort_unstable();
    ys.dedup();
    let m = ys.len();
    let mut order: Vec<u32> = (0..n as u32).collect();
    order.sort_unstable_by_key(|&i| boxes[i as usize].0[0]);

    // `stab[node]` lists boxes whose `y` span covers the node's whole leaf range; entries
    // that have expired in `x` are dropped lazily when the node is next visited.
    let mut stab: Vec<Vec<u32>> = vec![Vec::new(); 2 * m];
    let mut by_y_min: BTreeSet<(i32, u32)> = BTreeSet::new();
    let mut expiry: BinaryHeap<Reverse<(i32, u32)>> = BinaryHeap::new();

    for &i in &order {
        let (lo, hi) = boxes[i as usize];
        while let Some(&Reverse((x_max, j))) = expiry.peek() {
            if x_max >= lo[0] {
                break;
            }
            expiry.pop();
            by_y_min.remove(&(boxes[j as usize].0[1], j));
        }

        // Alive boxes with `lo.y < y_min <= hi.y`.
        let inside = (Excluded((lo[1], u32::MAX)), Included((hi[1], u32::MAX)));
        for &(_, j) in by_y_min.range(inside) {
            pairs += 1;
            if pairs > max_pairs {
                return false;
            }
            visit(j as usize, i as usize);
        }

        // Alive boxes with `y_min <= lo.y <= y_max`.
        let leaf = ys.partition_point(|&y| y < lo[1]);
        let mut node = leaf + m;
        while node >= 1 {
            let list = &mut stab[node];
            list.retain(|&j| boxes[j as usize].1[0] >= lo[0]);
            for &j in list.iter() {
                pairs += 1;
                if pairs > max_pairs {
                    return false;
                }
                visit(j as usize, i as usize);
            }
            node /= 2;
        }

        by_y_min.insert((lo[1], i));
        expiry.push(Reverse((hi[0], i)));
        let mut l = leaf + m;
        let mut r = ys.partition_point(|&y| y <= hi[1]) + m;
        while l < r {
            if l & 1 == 1 {
                stab[l].push(i);
                l += 1;
            }
            if r & 1 == 1 {
                r -= 1;
                stab[r].push(i);
            }
            l /= 2;
            r /= 2;
        }
    }
    true
}

/// Record, for every edge, the grid points at which other edges cross or touch its open
/// interior. Candidate pairs are the edges whose bounding boxes intersect, found by a
/// scale-invariant sweep, so a few huge edges cannot degrade the search for many tiny ones.
///
/// At most `max_pair_checks` candidate pairs are examined; running out is reported as
/// [`SnapStep::BudgetExhausted`], never as convergence.
fn collect_snap_splits(
    edges: &[([i32; 2], [i32; 2], i32)],
    splits: &mut [Vec<[i32; 2]>],
    max_pair_checks: usize,
) -> SnapStep {
    let mut any_hit = false;
    let boxes: Vec<IntBox> = edges
        .iter()
        .map(|&(a, b, _)| {
            (
                [a[0].min(b[0]), a[1].min(b[1])],
                [a[0].max(b[0]), a[1].max(b[1])],
            )
        })
        .collect();

    let complete = for_each_bbox_overlap(&boxes, max_pair_checks, |i, j| {
        let (a, b, _) = edges[i];
        let (c, d, _) = edges[j];
        match segment_relation(a, b, c, d) {
            SegRelation::Disjoint => {}
            SegRelation::ProperCrossing => {
                let p = round_intersection_i32(a, b, c, d);
                if p != a && p != b {
                    splits[i].push(p);
                }
                if p != c && p != d {
                    splits[j].push(p);
                }
                any_hit = true;
            }
            SegRelation::TouchOrOverlap => {
                if point_on_open_segment(c, a, b) {
                    splits[i].push(c);
                    any_hit = true;
                }
                if point_on_open_segment(d, a, b) {
                    splits[i].push(d);
                    any_hit = true;
                }
                if point_on_open_segment(a, c, d) {
                    splits[j].push(a);
                    any_hit = true;
                }
                if point_on_open_segment(b, c, d) {
                    splits[j].push(b);
                    any_hit = true;
                }
            }
        }
    });

    if !complete {
        SnapStep::BudgetExhausted
    } else if any_hit {
        SnapStep::SplitFound
    } else {
        SnapStep::Converged
    }
}

/// Exact CW angular ordering of vectors around the origin in Y-down coordinates
/// (`East -> South -> West -> North`).
#[inline]
fn cmp_cw_angle_y_down(a: [i64; 2], b: [i64; 2]) -> Ordering {
    let half = |v: [i64; 2]| v[1] < 0 || (v[1] == 0 && v[0] < 0);
    let ha = half(a);
    let hb = half(b);
    if ha != hb {
        return ha.cmp(&hb);
    }
    let cross = i128::from(a[0]) * i128::from(b[1]) - i128::from(a[1]) * i128::from(b[0]);
    0i128.cmp(&cross)
}

/// Exact integer ray-casting winding contribution of undirected edge `(a, b)` with signed
/// weight `w` (for `a -> b`) to a horizontal ray extending from `pt` to `-inf`.
#[inline]
fn ray_winding_delta(pt: [i32; 2], a: [i32; 2], b: [i32; 2], w: i32) -> i32 {
    let y = pt[1];
    if a[1] <= y && b[1] > y {
        if orient_i128(a, b, pt) < 0 {
            return -w;
        }
    } else if b[1] <= y && a[1] > y && orient_i128(a, b, pt) > 0 {
        return w;
    }
    0
}

/// Repair a set of quantized integer rings via iterative exact `i128` snap-rounding and
/// positive-winding (`w > 0`) planar face boundary extraction.
///
/// Returns `None` if snap-rounding did not converge to a planar edge set (pair-check budget,
/// pass limit or edge limit hit): face extraction is only meaningful on a planar subdivision,
/// so nothing is extracted from an incomplete one.
fn repair_int_rings(rings: &[IntRing], max_pair_checks: usize) -> Option<Vec<IntRing>> {
    let mut edge_weights: BTreeMap<([i32; 2], [i32; 2]), i32> = BTreeMap::new();
    for ring in rings {
        let n = ring.len();
        for i in 0..n {
            add_weighted_edge(&mut edge_weights, ring[i], ring[(i + 1) % n], 1);
        }
    }
    if edge_weights.is_empty() {
        return Some(Vec::new());
    }

    let mut converged = false;
    for _ in 0..MAX_SNAP_PASSES {
        let edges: Vec<([i32; 2], [i32; 2], i32)> =
            edge_weights.iter().map(|(&(a, b), &w)| (a, b, w)).collect();
        let mut splits: Vec<Vec<[i32; 2]>> = vec![Vec::new(); edges.len()];
        match collect_snap_splits(&edges, &mut splits, max_pair_checks) {
            SnapStep::Converged => {
                converged = true;
                break;
            }
            // Incomplete pass: the edge set is not known to be planar.
            SnapStep::BudgetExhausted => break,
            SnapStep::SplitFound => {}
        }

        let mut next_weights: BTreeMap<([i32; 2], [i32; 2]), i32> = BTreeMap::new();
        for ((a, b, w), mut pts) in edges.into_iter().zip(splits) {
            if pts.is_empty() {
                add_weighted_edge(&mut next_weights, a, b, w);
                continue;
            }
            let dx = i128::from(b[0]) - i128::from(a[0]);
            let dy = i128::from(b[1]) - i128::from(a[1]);
            pts.sort_unstable_by(|&p1, &p2| {
                let t1 = (i128::from(p1[0]) - i128::from(a[0])) * dx
                    + (i128::from(p1[1]) - i128::from(a[1])) * dy;
                let t2 = (i128::from(p2[0]) - i128::from(a[0])) * dx
                    + (i128::from(p2[1]) - i128::from(a[1])) * dy;
                t1.cmp(&t2).then_with(|| p1.cmp(&p2))
            });
            pts.dedup();
            let mut prev = a;
            for p in pts {
                if p != prev && p != b {
                    add_weighted_edge(&mut next_weights, prev, p, w);
                    prev = p;
                }
            }
            add_weighted_edge(&mut next_weights, prev, b, w);
        }
        edge_weights = next_weights;
        if edge_weights.is_empty() {
            return Some(Vec::new());
        }
        if edge_weights.len() > MAX_REPAIR_EDGES {
            break;
        }
    }
    if !converged {
        return None;
    }

    // Build half-edge planar subdivision.
    let undir: Vec<([i32; 2], [i32; 2], i32)> = edge_weights
        .into_iter()
        .map(|((a, b), w)| (a, b, w))
        .collect();
    let num_he = undir.len() * 2;
    let mut he_from = Vec::with_capacity(num_he);
    let mut he_to = Vec::with_capacity(num_he);
    let mut he_dw = Vec::with_capacity(num_he);
    let mut out_adj: BTreeMap<[i32; 2], Vec<usize>> = BTreeMap::new();

    for (k, &(u, v, w)) in undir.iter().enumerate() {
        let h_fwd = 2 * k;
        let h_rev = 2 * k + 1;
        he_from.push(u);
        he_to.push(v);
        he_dw.push(w);
        he_from.push(v);
        he_to.push(u);
        he_dw.push(-w);
        out_adj.entry(u).or_default().push(h_fwd);
        out_adj.entry(v).or_default().push(h_rev);
    }

    // Sort incident outgoing half-edges around every vertex in CW Y-down angular order.
    let mut pos_in_adj = vec![0usize; num_he];
    for (&v, list) in &mut out_adj {
        list.sort_unstable_by(|&h1, &h2| {
            let d1 = [
                i64::from(he_to[h1][0]) - i64::from(v[0]),
                i64::from(he_to[h1][1]) - i64::from(v[1]),
            ];
            let d2 = [
                i64::from(he_to[h2][0]) - i64::from(v[0]),
                i64::from(he_to[h2][1]) - i64::from(v[1]),
            ];
            cmp_cw_angle_y_down(d1, d2).then_with(|| h1.cmp(&h2))
        });
        for (pos, &h) in list.iter().enumerate() {
            pos_in_adj[h] = pos;
        }
    }

    // Link `next_he[h]` around the face on the right of `h` (in Y-down).
    let mut next_he = vec![0usize; num_he];
    for h in 0..num_he {
        let v = he_to[h];
        let twin = h ^ 1;
        let list = &out_adj[&v];
        let idx = pos_in_adj[twin];
        next_he[h] = list[(idx + list.len() - 1) % list.len()];
    }

    // Trace all planar faces.
    let mut face_of = vec![usize::MAX; num_he];
    let mut face_edges: Vec<Vec<usize>> = Vec::new();
    let mut face_area2: Vec<i128> = Vec::new();
    let mut pts_buf: Vec<[i32; 2]> = Vec::new();
    for start in 0..num_he {
        if face_of[start] != usize::MAX {
            continue;
        }
        let fid = face_edges.len();
        let mut cycle = Vec::new();
        pts_buf.clear();
        let mut cur = start;
        while face_of[cur] == usize::MAX {
            face_of[cur] = fid;
            cycle.push(cur);
            pts_buf.push(he_from[cur]);
            cur = next_he[cur];
        }
        face_area2.push(shoelace_2x_i128(&pts_buf));
        face_edges.push(cycle);
    }

    // Partition undirected edges into connected components and compute exact face winding numbers.
    let mut edge_comp = vec![usize::MAX; undir.len()];
    let mut visited_v: HashMap<[i32; 2], usize> = HashMap::with_capacity(out_adj.len());
    let mut comp_min_v: Vec<[i32; 2]> = Vec::new();
    let mut comp_outer_face: Vec<usize> = Vec::new();
    let mut v_queue: VecDeque<[i32; 2]> = VecDeque::new();

    for &start_v in out_adj.keys() {
        if visited_v.contains_key(&start_v) {
            continue;
        }
        let cid = comp_min_v.len();
        let mut min_v = start_v;
        let mut outer_f = usize::MAX;
        let mut min_area2 = i128::MAX;
        visited_v.insert(start_v, cid);
        v_queue.push_back(start_v);
        while let Some(v) = v_queue.pop_front() {
            if (v[0], v[1]) < (min_v[0], min_v[1]) {
                min_v = v;
            }
            for &h in &out_adj[&v] {
                edge_comp[h / 2] = cid;
                let f = face_of[h];
                if face_area2[f] < min_area2 {
                    min_area2 = face_area2[f];
                    outer_f = f;
                }
                let u = he_to[h];
                if let std::collections::hash_map::Entry::Vacant(e) = visited_v.entry(u) {
                    e.insert(cid);
                    v_queue.push_back(u);
                }
            }
        }
        comp_min_v.push(min_v);
        comp_outer_face.push(outer_f);
    }

    // Winding number of each component's outer face: cast a ray from the component's minimum
    // vertex against the edges of all other components. Components are visited in ascending
    // `y` while an active list holds only the edges whose half-open `y` span contains the
    // ray, keeping this near-linear for features with many disjoint parts.
    let mut comp_base_w = vec![0i32; comp_min_v.len()];
    if comp_min_v.len() > 1 {
        let y_span = |k: usize| {
            let (a, b, _) = undir[k];
            (a[1].min(b[1]), a[1].max(b[1]))
        };
        let mut by_min_y: Vec<usize> = (0..undir.len())
            .filter(|&k| undir[k].0[1] != undir[k].1[1])
            .collect();
        by_min_y.sort_unstable_by_key(|&k| y_span(k).0);
        let mut comp_order: Vec<usize> = (0..comp_min_v.len()).collect();
        comp_order.sort_unstable_by_key(|&cid| comp_min_v[cid][1]);
        let mut active: Vec<usize> = Vec::new();
        let mut next = 0usize;
        for cid in comp_order {
            let v_min = comp_min_v[cid];
            while next < by_min_y.len() && y_span(by_min_y[next]).0 <= v_min[1] {
                active.push(by_min_y[next]);
                next += 1;
            }
            active.retain(|&k| y_span(k).1 > v_min[1]);
            let mut base_w = 0i32;
            for &k in &active {
                if edge_comp[k] != cid {
                    let (a, b, w) = undir[k];
                    base_w = base_w.saturating_add(ray_winding_delta(v_min, a, b, w));
                }
            }
            comp_base_w[cid] = base_w;
        }
    }

    let mut face_winding = vec![0i32; face_edges.len()];
    let mut face_visited = vec![false; face_edges.len()];
    let mut f_queue: VecDeque<usize> = VecDeque::new();

    for cid in 0..comp_min_v.len() {
        let outer_f = comp_outer_face[cid];
        if outer_f == usize::MAX || face_visited[outer_f] {
            continue;
        }
        face_winding[outer_f] = comp_base_w[cid];
        face_visited[outer_f] = true;
        f_queue.push_back(outer_f);
        while let Some(f) = f_queue.pop_front() {
            let wf = face_winding[f];
            for &h in &face_edges[f] {
                let f2 = face_of[h ^ 1];
                if !face_visited[f2] {
                    face_visited[f2] = true;
                    face_winding[f2] = wf.saturating_sub(he_dw[h]);
                    f_queue.push_back(f2);
                }
            }
        }
    }

    // Keep directed half-edges with solid (`w > 0`) on the right and void (`w <= 0`) on the left.
    let mut dir_edges: Vec<([i32; 2], [i32; 2])> = Vec::new();
    for h in 0..num_he {
        if face_winding[face_of[h]] > 0 && face_winding[face_of[h ^ 1]] <= 0 {
            dir_edges.push((he_from[h], he_to[h]));
        }
    }
    if dir_edges.is_empty() {
        return Some(Vec::new());
    }

    Some(trace_simple_rings(&dir_edges))
}

/// Trace simple closed rings from balanced boundary directed edges, splitting pinch vertices
/// via rightmost-turn pairing and sanitizing each emitted ring.
fn trace_simple_rings(dir_edges: &[([i32; 2], [i32; 2])]) -> Vec<Vec<[i32; 2]>> {
    let mut out_adj: BTreeMap<[i32; 2], Vec<usize>> = BTreeMap::new();
    for (idx, &(u, _)) in dir_edges.iter().enumerate() {
        out_adj.entry(u).or_default().push(idx);
    }

    let emit_if_valid = |pts: &[[i32; 2]], out: &mut Vec<Vec<[i32; 2]>>| {
        let clean = sanitize_int_ring(pts);
        if clean.len() >= 3 && shoelace_2x_i128(&clean) != 0 {
            out.push(clean);
        }
    };

    let as_f64 = |p: [i32; 2]| [f64::from(p[0]), f64::from(p[1])];
    let mut visited = vec![false; dir_edges.len()];
    let mut out = Vec::new();
    let mut pos_map: HashMap<[i32; 2], usize> = HashMap::new();

    for start_idx in 0..dir_edges.len() {
        if visited[start_idx] {
            continue;
        }
        visited[start_idx] = true;
        let (start, first) = dir_edges[start_idx];
        let mut loop_pts = vec![start];
        pos_map.clear();
        pos_map.insert(start, 0);
        let mut prev = start;
        let mut cur = first;
        loop {
            if cur == start {
                break;
            }
            if let Some(&pos) = pos_map.get(&cur) {
                let lobe = loop_pts.split_off(pos);
                for p in &lobe {
                    pos_map.remove(p);
                }
                emit_if_valid(&lobe, &mut out);
            }
            pos_map.insert(cur, loop_pts.len());
            loop_pts.push(cur);
            let cands = out_adj.get(&cur).map_or(&[][..], Vec::as_slice);
            let next = crate::take_rightmost_unvisited(
                as_f64(prev),
                as_f64(cur),
                cands,
                &mut visited,
                |i| as_f64(dir_edges[i].1),
            );
            let Some(next) = next else {
                break;
            };
            prev = cur;
            cur = dir_edges[next].1;
        }
        emit_if_valid(&loop_pts, &mut out);
    }
    out
}

/// Check whether `hole` lies inside `ext`, given that the two rings neither cross nor overlap
/// along an edge (they may share isolated boundary points).
///
/// The hole is then connected and never crosses `ext`'s boundary, and no hole edge midpoint
/// can lie on that boundary, so a single edge midpoint decides containment exactly in
/// `O(ext.len())`.
fn hole_inside_exterior(hole: &[[i32; 2]], ext: &[[i32; 2]]) -> bool {
    if hole.len() < 3 || ext.len() < 3 {
        return false;
    }
    let a = hole[0];
    let b = hole[1];
    let mid2 = [
        i64::from(a[0]) + i64::from(b[0]),
        i64::from(a[1]) + i64::from(b[1]),
    ];
    point_in_or_on_int_ring_2x(mid2, ext)
}

/// Group `rings` into `(exterior, holes)` polygons by attaching every hole (`area < 0`) to the
/// innermost (smallest-area) exterior (`area > 0`) containing it, appending to `out`.
///
/// Returns `false` if some hole lies inside no exterior and was dropped.
fn assign_holes_to_exteriors(rings: Vec<IntRing>, out: &mut Vec<IntPolygon>) -> bool {
    let (exteriors, holes): (Vec<_>, Vec<_>) = rings
        .into_iter()
        .partition(|ring| shoelace_2x_i128(ring) > 0);
    if exteriors.is_empty() {
        return holes.is_empty();
    }
    let base = out.len();
    if holes.is_empty() {
        out.extend(exteriors.into_iter().map(|e| (e, Vec::new())));
        return true;
    }

    let ext_bboxes: Vec<([i32; 2], [i32; 2])> = exteriors.iter().map(|e| ring_bbox(e)).collect();
    // Nested exteriors (an island inside a hole) need the innermost match; a lone exterior
    // needs no area ranking.
    let ext_areas: Vec<i128> = if exteriors.len() > 1 {
        exteriors.iter().map(|e| shoelace_2x_i128(e)).collect()
    } else {
        vec![0]
    };
    out.extend(exteriors.into_iter().map(|e| (e, Vec::new())));

    let mut all_assigned = true;
    for hole in holes {
        let h_bbox = ring_bbox(&hole);
        let innermost = out[base..]
            .iter()
            .enumerate()
            .filter(|&(ei, (ext, _))| {
                bbox_contains(ext_bboxes[ei], h_bbox) && hole_inside_exterior(&hole, ext)
            })
            .min_by_key(|&(ei, _)| ext_areas[ei])
            .map(|(ei, _)| ei);
        match innermost {
            Some(ei) => out[base + ei].1.push(hole),
            None => all_assigned = false,
        }
    }
    all_assigned
}

/// Validate the quantized integer rings of one feature (`polygons[i]` holds the oriented
/// exterior and hole rings of the feature's `i`-th polygon) and repair any self-intersections,
/// exterior/hole crossings, escaped holes, rings touching along an edge or at a T-junction,
/// and overlapping or edge-sharing polygons on the integer grid.
///
/// Returns `(exterior, holes)` groups ready for MVT 2.1 command emission that decode to a
/// valid OGC `Polygon` / `MultiPolygon`. Features that are already valid are returned
/// untouched in input order.
pub(super) fn validate_and_repair_feature(mut polygons: Vec<Vec<IntRing>>) -> Vec<IntPolygon> {
    polygons.retain(|rings| !rings.is_empty());
    if polygons.is_empty() {
        return Vec::new();
    }

    let outcome = {
        let all: Vec<&[[i32; 2]]> = polygons.iter().flatten().map(Vec::as_slice).collect();
        scan_rings_topology(&all)
    };
    let multi = polygons.len() > 1;
    let mut rings: Vec<IntRing> = Vec::new();
    if outcome == ScanOutcome::Clean {
        // Fast path: holes stay with their own polygon's exterior(s).
        let mut out = Vec::with_capacity(polygons.len());
        let mut all_assigned = true;
        for poly in polygons {
            all_assigned &= assign_holes_to_exteriors(poly, &mut out);
        }
        if all_assigned {
            return out;
        }
        // A hole fitting none of its own polygon's exteriors was dropped; whatever it used to
        // cut out of a sibling polygon is re-validated below.
        for (ext, holes) in out {
            rings.push(ext);
            rings.extend(holes);
        }
    } else {
        // Repair every polygon on its own first so that a polygon's negative-winding
        // artefacts (e.g. the escaped part of a hole) cannot erase area of a sibling polygon,
        // then union the per-polygon solid regions if they still touch or overlap each other.
        for poly in polygons {
            if multi && scan_rings_topology(&poly) == ScanOutcome::Clean {
                rings.extend(poly);
            } else {
                rings.extend(repair_and_filter(poly, MAX_PAIR_CHECKS_PER_PASS));
            }
        }
    }
    if multi && scan_rings_topology(&rings) != ScanOutcome::Clean {
        rings = repair_and_filter(rings, MAX_PAIR_CHECKS_PER_PASS);
    }
    let mut out = Vec::new();
    assign_holes_to_exteriors(rings, &mut out);
    out
}

/// Planar repair that never lets an incomplete repair through.
///
/// A converged repair is exact and is accepted unless the sweep still finds a crossing. If
/// snap-rounding did not converge (pair-check budget, pass limit or edge limit), only the
/// input rings that are provably valid as they are get kept.
fn repair_and_filter(rings: Vec<IntRing>, max_pair_checks: usize) -> Vec<IntRing> {
    match repair_int_rings(&rings, max_pair_checks) {
        Some(repaired) if scan_rings_topology(&repaired) != ScanOutcome::NeedsRepair => repaired,
        Some(repaired) => salvage_valid_rings(repaired),
        None => salvage_valid_rings(rings),
    }
}

/// Conservative fallback for rings without a validity guarantee: keep only groups of rings
/// that are provably valid on their own and cannot interact with anything else.
///
/// Rings are clustered by transitive bounding-box intersection. A cluster is kept only if its
/// rings are simple, pairwise disjoint (not even sharing a vertex) and have face winding
/// numbers within `{0, 1}`; every other cluster is dropped whole. Kept clusters have disjoint
/// bounding boxes, so their union is a valid OGC `MultiPolygon`.
fn salvage_valid_rings(rings: Vec<IntRing>) -> Vec<IntRing> {
    let n = rings.len();
    let boxes: Vec<IntBox> = rings.iter().map(|r| ring_bbox(r)).collect();
    let mut parent: Vec<usize> = (0..n).collect();
    fn find(parent: &mut [usize], mut x: usize) -> usize {
        while parent[x] != x {
            parent[x] = parent[parent[x]];
            x = parent[x];
        }
        x
    }
    let complete = for_each_bbox_overlap(&boxes, MAX_PAIR_CHECKS_PER_PASS, |i, j| {
        let (ri, rj) = (find(&mut parent, i), find(&mut parent, j));
        parent[ri] = rj;
    });
    if !complete {
        return Vec::new();
    }

    let mut clusters: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for i in 0..n {
        clusters.entry(find(&mut parent, i)).or_default().push(i);
    }
    let mut keep = vec![false; n];
    let mut seen: HashSet<[i32; 2]> = HashSet::new();
    for members in clusters.values() {
        let group: Vec<&[[i32; 2]]> = members.iter().map(|&i| rings[i].as_slice()).collect();
        seen.clear();
        let valid = group.iter().all(|r| r.len() >= 3)
            && scan_rings_topology(&group) == ScanOutcome::Clean
            && group.iter().all(|r| r.iter().all(|&p| seen.insert(p)));
        if valid {
            for &i in members {
                keep[i] = true;
            }
        }
    }
    let mut keep = keep.into_iter();
    rings
        .into_iter()
        .filter(|_| keep.next() == Some(true))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn square(x: i32, y: i32, size: i32) -> IntRing {
        vec![[x, y], [x + size, y], [x + size, y + size], [x, y + size]]
    }

    fn ring_edges(rings: &[IntRing]) -> Vec<([i32; 2], [i32; 2], i32)> {
        let mut edges = Vec::new();
        for ring in rings {
            for i in 0..ring.len() {
                edges.push((ring[i], ring[(i + 1) % ring.len()], 1));
            }
        }
        edges
    }

    fn canonical(ring: &[[i32; 2]]) -> IntRing {
        let mut pts = ring.to_vec();
        pts.sort_unstable();
        pts
    }

    /// The mixed-scale layout of the #70 review: 800 unit squares, one huge square and two
    /// rectangles sharing part of an edge.
    fn mixed_scale_rings() -> Vec<IntRing> {
        let mut rings = Vec::new();
        for row in 0..20 {
            for col in 0..40 {
                rings.push(square(col * 2, row * 2, 1));
            }
        }
        rings.push(square(100_000, 100_000, 100_000));
        rings.push(square(1000, 1000, 10));
        rings.push(square(1010, 1005, 10));
        rings
    }

    #[test]
    fn bbox_overlap_sweep_matches_brute_force_on_mixed_scales() {
        let mut state = 0x2545_F491_4F6C_DD1Du64;
        let mut next = |n: u64| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state % n) as i32
        };
        let mut boxes: Vec<IntBox> = Vec::new();
        for k in 0..600 {
            // Sizes from degenerate points to boxes covering everything.
            let size = [0, 1, 3, 40, 2_000][k % 5];
            let (x, y) = (next(2_000) - 1_000, next(2_000) - 1_000);
            boxes.push(([x, y], [x + next(size + 1), y + next(size + 1)]));
        }
        let mut expected = Vec::new();
        for i in 0..boxes.len() {
            for j in (i + 1)..boxes.len() {
                let (a, b) = (boxes[i], boxes[j]);
                if a.0[0] <= b.1[0] && b.0[0] <= a.1[0] && a.0[1] <= b.1[1] && b.0[1] <= a.1[1] {
                    expected.push((i, j));
                }
            }
        }
        let mut got = Vec::new();
        assert!(for_each_bbox_overlap(&boxes, usize::MAX, |i, j| {
            got.push((i.min(j), i.max(j)));
        }));
        got.sort_unstable();
        assert_eq!(got, expected);
        assert!(expected.len() > 1_000);

        // The budget is exact: one pair short is reported as incomplete.
        assert!(for_each_bbox_overlap(&boxes, expected.len(), |_, _| {}));
        assert!(!for_each_bbox_overlap(
            &boxes,
            expected.len() - 1,
            |_, _| {}
        ));
        assert!(!for_each_bbox_overlap(&boxes[..100], 0, |_, _| {}));
    }

    #[test]
    fn snap_splits_are_scale_invariant_and_report_budget_exhaustion() {
        let edges = ring_edges(&mixed_scale_rings());
        let mut splits = vec![Vec::new(); edges.len()];
        // Only edges meeting at ring corners plus the two rectangles are candidates: far
        // below the production budget, and far below the 5,118,400 same-bucket pairs.
        assert_eq!(
            collect_snap_splits(&edges, &mut splits, 10_000),
            SnapStep::SplitFound
        );
        let mut found: Vec<[i32; 2]> = splits.into_iter().flatten().collect();
        found.sort_unstable();
        found.dedup();
        assert_eq!(found, [[1010, 1005], [1010, 1010]]);

        // Running out of budget is never reported as convergence, hit or no hit.
        let mut splits = vec![Vec::new(); edges.len()];
        assert_eq!(
            collect_snap_splits(&edges, &mut splits, 100),
            SnapStep::BudgetExhausted
        );
        let clean = ring_edges(&[square(0, 0, 4), square(10, 0, 4)]);
        let mut splits = vec![Vec::new(); clean.len()];
        assert_eq!(
            collect_snap_splits(&clean, &mut splits, 7),
            SnapStep::BudgetExhausted
        );
        assert_eq!(
            collect_snap_splits(&clean, &mut splits, 8),
            SnapStep::Converged
        );
    }

    #[test]
    fn budget_exhausted_repair_keeps_only_provably_valid_rings() {
        let rings = mixed_scale_rings();
        assert!(repair_int_rings(&rings, 100).is_none());

        let out = repair_and_filter(rings.clone(), 100);
        assert_eq!(scan_rings_topology(&out), ScanOutcome::Clean);
        // The unrepaired edge-sharing rectangles are dropped, everything else survives.
        assert_eq!(out.len(), 801);
        let kept: HashSet<IntRing> = out.iter().map(|r| canonical(r)).collect();
        for ring in &rings[..801] {
            assert!(kept.contains(&canonical(ring)), "lost {ring:?}");
        }

        // With the production budget the same input is fully repaired.
        let out = repair_and_filter(rings, MAX_PAIR_CHECKS_PER_PASS);
        assert_eq!(scan_rings_topology(&out), ScanOutcome::Clean);
        assert_eq!(out.len(), 802);
        let area: i128 = out.iter().map(|r| shoelace_2x_i128(r)).sum();
        assert_eq!(area, 2 * (800 + 100_000 * 100_000 + 200));
    }
}
