//! Exact ring-area helpers shared by the extractors and the MVT encoder.
//!
//! Both take **open** rings (no repeated closing vertex); a closed ring's duplicate closing
//! vertex contributes a zero-length edge and does not change the result.

/// Exact signed `2 * area` in integer coordinates via the shoelace formula, accumulated in
/// `i128` (cannot overflow for any `i32` ring shorter than `2^62` vertices).
///
/// `> 0` is CW in Y-down screen space, `< 0` is CCW in Y-down screen space.
#[inline]
pub(crate) fn shoelace_2x_i128(ring: &[[i32; 2]]) -> i128 {
    let n = ring.len();
    if n < 3 {
        return 0;
    }
    let mut sum = 0i128;
    for i in 0..n {
        let a = ring[i];
        let b = ring[(i + 1) % n];
        sum += i128::from(a[0]) * i128::from(b[1]) - i128::from(b[0]) * i128::from(a[1]);
    }
    sum
}

/// Signed `2 * area` in floating-point coordinates via the shoelace formula.
#[inline]
#[cfg(test)]
pub(crate) fn shoelace_2x_f64(ring: &[[f64; 2]]) -> f64 {
    let n = ring.len();
    if n < 3 {
        return 0.0;
    }
    let [x, y] = ring[0];
    ring[1..]
        .windows(2)
        .map(|edge| {
            let [a, b] = edge[0];
            let [c, d] = edge[1];
            (a - x) * (d - y) - (c - x) * (b - y)
        })
        .sum()
}

/// Exact power-of-two normalization factor for a positive `max_delta` (or `(true, 2^-1022)` when
/// `max_delta` overflowed to `+inf` and coordinates must be halved before subtraction).
#[inline]
fn axis_pow2_scale(max_delta: f64) -> (bool, f64) {
    if !max_delta.is_finite() {
        return (true, f64::from_bits(1u64 << 52));
    }
    let exp = ((max_delta.to_bits() >> 52) & 0x7ff) as i32 - 1023;
    let shift = (-exp).clamp(-1022, 1023);
    (false, f64::from_bits(((shift + 1023) as u64) << 52))
}

/// Signed `2 * area` in power-of-two axis-normalized coordinates together with a practical
/// rounding-noise threshold (`4 * n * EPS * scaled_max_dx * scaled_max_dy`) in the same scaled
/// units.
///
/// Normalizes each axis independently by an exact power of two before multiplying so tiny
/// (e.g. `1e-200`), huge (e.g. `1e200`, `[-1e308, 1e308]`), and extreme-aspect rings neither
/// underflow to zero nor overflow to infinity. Returns `(0.0, 0.0)` for rings with fewer than 3
/// vertices, zero span along either axis, or non-finite coordinates.
fn shoelace_2x_scaled_f64(ring: &[[f64; 2]]) -> (f64, f64) {
    if ring.len() < 3 {
        return (0.0, 0.0);
    }
    let [x0, y0] = ring[0];
    if !(x0.is_finite() && y0.is_finite()) {
        return (0.0, 0.0);
    }
    let mut max_dx = 0.0_f64;
    let mut max_dy = 0.0_f64;
    for &[x, y] in &ring[1..] {
        if !(x.is_finite() && y.is_finite()) {
            return (0.0, 0.0);
        }
        max_dx = max_dx.max((x - x0).abs());
        max_dy = max_dy.max((y - y0).abs());
    }
    if max_dx == 0.0 || max_dy == 0.0 {
        return (0.0, 0.0);
    }

    let (hx, sx) = axis_pow2_scale(max_dx);
    let (hy, sy) = axis_pow2_scale(max_dy);
    let ox = if hx { 0.5 * x0 } else { x0 };
    let oy = if hy { 0.5 * y0 } else { y0 };
    let dx = |x: f64| ((if hx { 0.5 * x } else { x }) - ox) * sx;
    let dy = |y: f64| ((if hy { 0.5 * y } else { y }) - oy) * sy;

    let scaled_max_dx = if hx {
        ring[1..]
            .iter()
            .fold(0.0_f64, |m, &[x, _]| m.max(dx(x).abs()))
    } else {
        max_dx * sx
    };
    let scaled_max_dy = if hy {
        ring[1..]
            .iter()
            .fold(0.0_f64, |m, &[_, y]| m.max(dy(y).abs()))
    } else {
        max_dy * sy
    };

    let sum: f64 = ring[1..]
        .windows(2)
        .map(|edge| {
            let [a, b] = edge[0];
            let [c, d] = edge[1];
            dx(a) * dy(d) - dx(c) * dy(b)
        })
        .sum();
    let noise = 4.0 * ring.len() as f64 * f64::EPSILON * scaled_max_dx * scaled_max_dy;
    (sum, noise)
}

/// Scale-safe winding sign of a floating-point ring: `+1` for CCW (positive signed area in Y-up),
/// `-1` for CW, and `0` for degenerate, zero-area, or non-finite rings.
///
/// Normalizes each axis by an exact power of two before multiplying so tiny (e.g. `1e-200`) and
/// huge (e.g. `1e200`, `[-1e308, 1e308]`) rings neither underflow to zero nor overflow to infinity.
pub(crate) fn shoelace_sign_f64(ring: &[[f64; 2]]) -> i8 {
    // Resolve cancellation near the error bound with expansion arithmetic.
    let (sum, noise) = shoelace_2x_scaled_f64(ring);
    if sum.is_finite() && sum.abs() > noise {
        if sum > 0.0 { 1 } else { -1 }
    } else {
        shoelace_2x_exact_f64(ring).1
    }
}

/// Error-free difference `a - b = s + e` (Knuth's TwoDiff).
#[inline]
fn two_diff(a: f64, b: f64) -> (f64, f64) {
    let s = a - b;
    let bv = a - s;
    let e = (a - (s + bv)) + (bv - b);
    (s, e)
}

/// Add scalar `q` into a non-overlapping Shewchuk floating-point expansion `exp`
/// (increasing magnitude, zero-eliminated).
fn grow_expansion(exp: &mut Vec<f64>, mut q: f64) {
    if q == 0.0 {
        return;
    }
    let mut write = 0;
    for read in 0..exp.len() {
        let (new_q, h) = two_sum(q, exp[read]);
        q = new_q;
        if h != 0.0 {
            exp[write] = h;
            write += 1;
        }
    }
    exp.truncate(write);
    if q != 0.0 {
        exp.push(q);
    }
}

#[inline]
fn pow2_f64(exp: i32) -> f64 {
    debug_assert!((-1022..=1023).contains(&exp));
    f64::from_bits(((exp + 1023) as u64) << 52)
}

#[inline]
fn scale_by_pow2(mut val: f64, mut exp: i32) -> f64 {
    while exp > 1023 {
        val *= pow2_f64(1023);
        exp -= 1023;
    }
    while exp < -1022 {
        val *= pow2_f64(-1022);
        exp += 1022;
    }
    val * pow2_f64(exp)
}

/// Exact power-of-two normalization for origin-shifted differences along one axis.
#[derive(Clone, Copy)]
struct AxisExactScale {
    halve: bool,
    subnormal_lift: bool,
    scale: f64,
    total_shift: i32,
}

impl AxisExactScale {
    fn from_max_delta(max_delta: f64) -> Self {
        if !max_delta.is_finite() {
            Self {
                halve: true,
                subnormal_lift: false,
                scale: pow2_f64(-1022),
                total_shift: -1023,
            }
        } else if max_delta < f64::MIN_POSITIVE {
            let lifted = max_delta * pow2_f64(512);
            let exp = ((lifted.to_bits() >> 52) & 0x7ff) as i32 - 1023;
            let shift = (-exp).clamp(-1022, 1022);
            Self {
                halve: false,
                subnormal_lift: true,
                scale: pow2_f64(shift),
                total_shift: 512 + shift,
            }
        } else {
            let exp = ((max_delta.to_bits() >> 52) & 0x7ff) as i32 - 1023;
            let shift = (-exp).clamp(-1022, 1022);
            Self {
                halve: false,
                subnormal_lift: false,
                scale: pow2_f64(shift),
                total_shift: shift,
            }
        }
    }

    #[inline]
    fn diff(self, a: f64, a0: f64) -> (f64, f64) {
        let (hi, lo) = if self.halve {
            two_diff(0.5 * a, 0.5 * a0)
        } else {
            two_diff(a, a0)
        };
        if self.subnormal_lift {
            let lift = pow2_f64(512);
            (hi * lift * self.scale, lo * lift * self.scale)
        } else {
            (hi * self.scale, lo * self.scale)
        }
    }
}

/// Exact signed `2 * area` and exact winding sign (`-1`, `0`, `+1`) via origin-shifted,
/// power-of-two normalized Shewchuk expansion arithmetic.
///
/// Zero-width out-and-back rings cancel identically to `(0.0, 0)`, while arbitrarily long,
/// thin, or diagonal non-degenerate rings preserve their exact area and sign without
/// `O(n * L^2)` cancellation noise.
pub(crate) fn shoelace_2x_exact_f64(ring: &[[f64; 2]]) -> (f64, i8) {
    if ring.len() < 3 {
        return (0.0, 0);
    }
    let [x0, y0] = ring[0];
    if !(x0.is_finite() && y0.is_finite()) {
        return (0.0, 0);
    }
    let mut max_dx = 0.0_f64;
    let mut max_dy = 0.0_f64;
    for &[x, y] in &ring[1..] {
        if !(x.is_finite() && y.is_finite()) {
            return (0.0, 0);
        }
        max_dx = max_dx.max((x - x0).abs());
        max_dy = max_dy.max((y - y0).abs());
    }
    if max_dx == 0.0 || max_dy == 0.0 {
        return (0.0, 0);
    }

    let sx = AxisExactScale::from_max_delta(max_dx);
    let sy = AxisExactScale::from_max_delta(max_dy);

    let mut exp: Vec<f64> = Vec::with_capacity(8);
    let (mut ax_hi, mut ax_lo) = sx.diff(ring[1][0], x0);
    let (mut ay_hi, mut ay_lo) = sy.diff(ring[1][1], y0);
    for &[bx, by] in &ring[2..] {
        let (bx_hi, bx_lo) = sx.diff(bx, x0);
        let (by_hi, by_lo) = sy.diff(by, y0);
        for (u, v) in [
            (ax_hi, by_hi),
            (ax_hi, by_lo),
            (ax_lo, by_hi),
            (ax_lo, by_lo),
            (-bx_hi, ay_hi),
            (-bx_hi, ay_lo),
            (-bx_lo, ay_hi),
            (-bx_lo, ay_lo),
        ] {
            if u != 0.0 && v != 0.0 {
                let (p, e) = two_prod(u, v);
                grow_expansion(&mut exp, p);
                grow_expansion(&mut exp, e);
            }
        }
        ax_hi = bx_hi;
        ax_lo = bx_lo;
        ay_hi = by_hi;
        ay_lo = by_lo;
    }

    let Some(&top) = exp.last() else {
        return (0.0, 0);
    };
    let sign = if top > 0.0 { 1 } else { -1 };
    let scaled_sum: f64 = exp.iter().copied().sum();
    let mut unscaled = scale_by_pow2(scaled_sum, -(sx.total_shift + sy.total_shift));
    if unscaled == 0.0 {
        unscaled = f64::from(sign) * f64::from_bits(1);
    }
    (unscaled, sign)
}

/// One half-plane of an axis-aligned clip rectangle.
#[derive(Clone, Copy)]
pub(crate) enum ClipEdge {
    Left(f64),
    Right(f64),
    Top(f64),
    Bottom(f64),
}

impl ClipEdge {
    #[inline]
    pub(crate) fn inside(self, p: [f64; 2]) -> bool {
        match self {
            Self::Left(x) => p[0] >= x,
            Self::Right(x) => p[0] <= x,
            Self::Top(y) => p[1] >= y,
            Self::Bottom(y) => p[1] <= y,
        }
    }

    #[inline]
    pub(crate) fn intersect(self, a: [f64; 2], b: [f64; 2]) -> [f64; 2] {
        match self {
            Self::Left(x) | Self::Right(x) => [x, intersect_axis(a[0], a[1], b[0], b[1], x)],
            Self::Top(y) | Self::Bottom(y) => [intersect_axis(a[1], a[0], b[1], b[0], y), y],
        }
    }
}

/// Error-free transformation: `a + b == s + e` exactly in IEEE 754 `f64`.
#[inline]
fn two_sum(a: f64, b: f64) -> (f64, f64) {
    let s = a + b;
    let v = s - a;
    (s, (a - (s - v)) + (b - v))
}

/// Error-free transformation: `a * b == p + e` exactly in IEEE 754 `f64`.
#[inline]
fn two_prod(a: f64, b: f64) -> (f64, f64) {
    let p = a * b;
    (p, a.mul_add(b, -p))
}

/// Double-double addition `(a.0 + a.1) + (b.0 + b.1)`.
#[inline]
fn dd_add(a: (f64, f64), b: (f64, f64)) -> (f64, f64) {
    let (s, e) = two_sum(a.0, b.0);
    let (t, f) = two_sum(a.1, b.1);
    let (s, e) = two_sum(s, e + t);
    two_sum(s, e + f)
}

/// Exact power-of-two scaling factor (and its exact inverse) that keeps a coordinate group's
/// magnitude within `[~2e-143, ~4.3e127]` so pairwise products never overflow or underflow.
#[inline]
fn axis_scale(max_abs: f64) -> (f64, f64) {
    const SCALE_UP: f64 = f64::from_bits((1023u64 + 600) << 52);
    const SCALE_DOWN: f64 = f64::from_bits((1023u64 - 600) << 52);
    if max_abs > 1e100 {
        (SCALE_DOWN, SCALE_UP)
    } else if max_abs > 0.0 && max_abs < 1e-100 {
        (SCALE_UP, SCALE_DOWN)
    } else {
        (1.0, 1.0)
    }
}

/// Intersect the segment `(ax, ay) -> (bx, by)` with the line `X = x`, returning `y(x)`.
///
/// Evaluates `((ay * bx - by * ax) + x * (by - ay)) / (bx - ax)` using exact power-of-two
/// scaling and double-double arithmetic so long-span segments (`|coord| >= 1e16` up to `f64::MAX`)
/// and sub-`1e-30` boundary crossings neither cancel nor overflow/underflow.
#[inline]
pub(crate) fn intersect_axis(ax: f64, ay: f64, bx: f64, by: f64, x: f64) -> f64 {
    if ax == x {
        return ay;
    }
    if bx == x {
        return by;
    }
    if ay == by {
        return ay;
    }
    if ax == bx {
        return 0.5 * ay + 0.5 * by;
    }

    let (sx, _) = axis_scale(ax.abs().max(bx.abs()).max(x.abs()));
    let (sy, inv_sy) = axis_scale(ay.abs().max(by.abs()));

    let ax_s = ax * sx;
    let bx_s = bx * sx;
    let x_s = x * sx;
    let ay_s = ay * sy;
    let by_s = by * sy;

    let d1 = dd_add(two_prod(ay_s, bx_s), two_prod(-by_s, ax_s));
    let d2 = dd_add(two_prod(x_s, by_s), two_prod(-x_s, ay_s));
    let num = dd_add(d1, d2);
    let den = two_sum(bx_s, -ax_s);

    let q1 = num.0 / den.0;
    let p = two_prod(q1, den.0);
    let r = dd_add(num, (-p.0, -p.1));
    let r = dd_add(r, (-q1 * den.1, 0.0));
    let y = (q1 + (r.0 + r.1) / den.0) * inv_sy;

    y.clamp(ay.min(by), ay.max(by))
}

/// Run the 4-edge Sutherland-Hodgman pass on `input` against `rect = [min_x, min_y, max_x, max_y]`,
/// ping-ponging into `output`. `input` must be an open ring of finite vertices. On return, `input`
/// holds the clipped open ring (empty if clipped away).
pub(crate) fn sutherland_hodgman_edges(
    rect: [f64; 4],
    input: &mut Vec<[f64; 2]>,
    output: &mut Vec<[f64; 2]>,
) {
    for edge in [
        ClipEdge::Left(rect[0]),
        ClipEdge::Right(rect[2]),
        ClipEdge::Top(rect[1]),
        ClipEdge::Bottom(rect[3]),
    ] {
        if input.len() < 3 {
            input.clear();
            return;
        }
        output.clear();
        let Some(&last) = input.last() else {
            input.clear();
            return;
        };
        let mut prev = last;
        let mut prev_in = edge.inside(prev);
        for &curr in input.iter() {
            let curr_in = edge.inside(curr);
            if curr_in {
                if !prev_in {
                    output.push(edge.intersect(prev, curr));
                }
                output.push(curr);
            } else if prev_in {
                output.push(edge.intersect(prev, curr));
            }
            prev = curr;
            prev_in = curr_in;
        }
        std::mem::swap(input, output);
    }
    if input.len() < 3 {
        input.clear();
    }
}

/// Copy the finite vertices of `ring` into `out` as an open ring (closing duplicate removed).
/// Leaves `out` empty when fewer than 3 finite vertices remain.
pub(crate) fn load_open_finite_ring(ring: &[[f64; 2]], out: &mut Vec<[f64; 2]>) {
    out.clear();
    out.extend(
        ring.iter()
            .copied()
            .filter(|p| p[0].is_finite() && p[1].is_finite()),
    );
    if out.len() >= 2 && out.first() == out.last() {
        out.pop();
    }
    if out.len() < 3 {
        out.clear();
    }
}

/// Clip a polygon ring to the axis-aligned rectangle `rect = [min_x, min_y, max_x, max_y]` with
/// the Sutherland-Hodgman algorithm. Accepts a [`crate::Bbox`] or an array.
/// Inverted bounds, zero spans and NaN bounds return an empty ring.
///
/// Accepts open or closed rings; non-finite (`NaN` / `±inf`) vertices are skipped. Boundary
/// crossings are computed with exact-scaling arithmetic, so long-span and extreme-magnitude
/// segments do not overflow or cancel. Returns an open ring (no repeated closing vertex), or an
/// empty `Vec` if the ring is degenerate or lies entirely outside `rect`. A clipped result
/// with zero signed area, including contact at only a point or along an edge, is empty.
///
/// ```
/// let square = [[0.0, 0.0], [2.0, 0.0], [2.0, 2.0], [0.0, 2.0], [0.0, 0.0]];
/// let clipped = isoline::clip_ring(&square, [0.5, 0.5, 1.5, 1.5]);
/// assert_eq!(clipped.len(), 4);
/// assert!(isoline::clip_ring(&square, [10.0, 10.0, 20.0, 20.0]).is_empty());
/// ```
#[must_use]
pub fn clip_ring(ring: &[[f64; 2]], rect: impl Into<crate::Bbox>) -> Vec<[f64; 2]> {
    let rect = rect.into().to_array();
    if !(rect[0] < rect[2] && rect[1] < rect[3]) {
        return Vec::new();
    }
    let mut input = Vec::with_capacity(ring.len() + 4);
    load_open_finite_ring(ring, &mut input);
    if input.is_empty() {
        return input;
    }
    let mut output = Vec::with_capacity(input.capacity());
    sutherland_hodgman_edges(rect, &mut input, &mut output);
    // A crossing at an existing vertex can emit it twice, including across the seam.
    input.dedup();
    if input.len() > 1 && input.first() == input.last() {
        input.pop();
    }
    if input.len() < 3 || shoelace_sign_f64(&input) == 0 {
        input.clear();
    }
    input
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Independent trapezoid-rule area for cross-checking.
    fn trapezoid_2x(ring: &[[i32; 2]]) -> i128 {
        let n = ring.len();
        (0..n)
            .map(|i| {
                let (a, b) = (ring[i], ring[(i + 1) % n]);
                (i128::from(a[0]) - i128::from(b[0])) * (i128::from(a[1]) + i128::from(b[1]))
            })
            .sum()
    }

    #[test]
    fn integer_shoelace_is_exact_at_i32_extremes() {
        let (lo, hi) = (i32::MIN, i32::MAX);
        let square = [[lo, lo], [hi, lo], [hi, hi], [lo, hi]];
        let side = i128::from(hi) - i128::from(lo);
        assert_eq!(shoelace_2x_i128(&square), 2 * side * side);
        assert_eq!(shoelace_2x_i128(&square), trapezoid_2x(&square));
        let mut reversed = square;
        reversed.reverse();
        assert_eq!(shoelace_2x_i128(&reversed), -2 * side * side);
        let ring = [[3, -7], [hi, 0], [-11, hi], [lo, 5], [0, lo]];
        assert_eq!(shoelace_2x_i128(&ring), trapezoid_2x(&ring));
        assert_eq!(shoelace_2x_i128(&[[0, 0], [1, 1]]), 0);
    }

    #[test]
    fn float_shoelace_ignores_closing_vertex() {
        let open = [[0.0, 0.0], [0.0, 1.0], [1.0, 0.0]];
        let closed = [open[0], open[1], open[2], open[0]];
        assert_eq!(shoelace_2x_f64(&open), shoelace_2x_f64(&closed));
        assert_eq!(shoelace_2x_f64(&open), -1.0);
        assert_eq!(shoelace_2x_f64(&open[..2]), 0.0);
    }

    #[test]
    fn shoelace_sign_handles_underflow_and_overflow_scales() {
        // Underflow in unscaled shoelace (`1e-200 * 1e-200 == 0.0`).
        let tiny_cw = [[0.0, 0.0], [0.0, 1e-200], [1e-200, 0.0]];
        assert_eq!(shoelace_2x_f64(&tiny_cw), 0.0);
        assert_eq!(shoelace_sign_f64(&tiny_cw), -1);
        let tiny_ccw = [[0.0, 0.0], [1e-200, 0.0], [0.0, 1e-200]];
        assert_eq!(shoelace_sign_f64(&tiny_ccw), 1);

        // Smallest subnormal positive f64.
        let sub = f64::from_bits(1);
        assert_eq!(shoelace_sign_f64(&[[0.0, 0.0], [0.0, sub], [sub, 0.0]]), -1);
        assert_eq!(shoelace_sign_f64(&[[0.0, 0.0], [sub, 0.0], [0.0, sub]]), 1);

        // Overflow in unscaled shoelace (`1e200 * 1e200 == inf`) and in delta (`1e308 - -1e308`).
        let huge_cw = [[0.0, 0.0], [0.0, 1e200], [1e200, 0.0]];
        assert_eq!(shoelace_sign_f64(&huge_cw), -1);
        let extreme_cw = [[-1e308, -1e308], [-1e308, 1e308], [1e308, -1e308]];
        assert_eq!(shoelace_sign_f64(&extreme_cw), -1);
        let extreme_ccw = [[-1e308, -1e308], [1e308, -1e308], [-1e308, 1e308]];
        assert_eq!(shoelace_sign_f64(&extreme_ccw), 1);

        // Degenerate / non-finite rings return 0.
        assert_eq!(shoelace_sign_f64(&[[0.0, 0.0], [1.0, 1.0]]), 0);
        assert_eq!(shoelace_sign_f64(&[[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]]), 0);
        assert_eq!(
            shoelace_sign_f64(&[[0.0, 0.0], [0.0, f64::NAN], [1.0, 0.0]]),
            0
        );
    }

    #[test]
    fn clip_ring_discards_boundary_contacts_and_collinear_rings_73() {
        let triangle = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]];
        assert!(clip_ring(&triangle, [1.0, 0.0, 2.0, 1.0]).is_empty());
        assert!(clip_ring(&triangle, [0.0, -1.0, 1.0, 0.0]).is_empty());
        let line = [[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]];
        assert!(clip_ring(&line, [0.0, 0.0, 2.0, 2.0]).is_empty());
    }

    #[test]
    fn clip_ring_discards_closed_collinear_ring() {
        let ring = [[0.0, 0.0], [1.0, 1.0], [2.0, 2.0], [0.0, 0.0]];
        assert!(clip_ring(&ring, [0.0, 0.0, 2.0, 2.0]).is_empty());
    }

    #[test]
    fn clip_ring_keeps_open_triangle_at_boundary_73() {
        let ring = [[0.0, 0.0], [1.0, 1.0], [-1.0, 1.0]];
        let clipped = clip_ring(&ring, [0.0, 0.0, 1.0, 1.0]);
        assert_eq!(clipped.len(), 3);
        assert_eq!(shoelace_2x_f64(&clipped), 1.0);
    }

    #[test]
    fn clip_ring_basic_and_closed_input() {
        let cw = [[0.0, 0.0], [0.0, 2.0], [2.0, 2.0], [2.0, 0.0], [0.0, 0.0]];
        let clipped = clip_ring(&cw, [0.5, 0.5, 1.5, 1.5]);
        assert_eq!(
            clipped,
            clip_ring(&cw, crate::Bbox::new(0.5, 0.5, 1.5, 1.5))
        );
        assert!(clip_ring(&cw, [1., 0., 0., 1.]).is_empty());
        assert!(clip_ring(&cw, [0., f64::NAN, 1., 1.]).is_empty());
        assert_eq!(clipped.len(), 4);
        assert!((shoelace_2x_f64(&clipped).abs() - 2.0).abs() < 1e-12);
        assert!(clip_ring(&cw, [10.0, 10.0, 20.0, 20.0]).is_empty());
        assert!(clip_ring(&cw[..2], [0.0, 0.0, 1.0, 1.0]).is_empty());
    }

    #[test]
    fn clip_ring_skips_non_finite_vertices() {
        // A finite vertex followed by NaN must not leak `[x, NaN]` intersections.
        let ring = [
            [0.0, 0.0],
            [4.0, 0.0],
            [f64::NAN, 1.0],
            [4.0, 4.0],
            [f64::INFINITY, f64::NAN],
            [0.0, 4.0],
        ];
        let clipped = clip_ring(&ring, [1.0, 1.0, 3.0, 3.0]);
        assert_eq!(clipped.len(), 4);
        assert!(clipped.iter().all(|p| p[0].is_finite() && p[1].is_finite()));
        assert!((shoelace_2x_f64(&clipped).abs() - 8.0).abs() < 1e-12);
        assert!(clip_ring(&[[f64::NAN, 0.0]; 5], [0.0, 0.0, 1.0, 1.0]).is_empty());
    }

    #[test]
    fn clip_ring_handles_extreme_scales_and_cancellation() {
        // Long-span cancellation: diagonal y = x across [-1e20, 1e20] clipped to [-64, 4160].
        let diag = [[-1e20, -1e20], [1e20, -1e20], [1e20, 1e20]];
        let clipped = clip_ring(&diag, [-64.0, -64.0, 4160.0, 4160.0]);
        assert!(clipped.iter().all(|p| p[0].is_finite() && p[1].is_finite()));
        assert!(
            clipped
                .iter()
                .any(|p| (p[0] - 4160.0).abs() < 1e-6 && (p[1] - 4160.0).abs() < 1e-6),
            "expected (4160, 4160) on diagonal, got {clipped:?}"
        );

        // Overflow-free clipping at ±1e308 (no NaN vertices).
        let huge = [[-1e308, -1e308], [1e308, -1e308], [1e308, 1e308]];
        let clipped_huge = clip_ring(&huge, [-10.0, -10.0, 10.0, 10.0]);
        assert!(!clipped_huge.is_empty());
        assert!(
            clipped_huge
                .iter()
                .all(|p| p[0].is_finite() && p[1].is_finite())
        );

        // Sub-1e-30 crossing must not snap to t = 0.5.
        let y = intersect_axis(-1e-35, 100.0, 9e-35, 3100.0, 0.0);
        assert!((y - 400.0).abs() < 1e-9, "got {y}");
    }
}
