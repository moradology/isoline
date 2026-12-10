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

/// Scale-safe winding sign of a floating-point ring: `+1` for CCW (positive signed area in Y-up),
/// `-1` for CW, and `0` for degenerate, zero-area, or non-finite rings.
///
/// Normalizes each axis by an exact power of two before multiplying so tiny (e.g. `1e-200`) and
/// huge (e.g. `1e200`, `[-1e308, 1e308]`) rings neither underflow to zero nor overflow to infinity.
pub(crate) fn shoelace_sign_f64(ring: &[[f64; 2]]) -> i8 {
    if ring.len() < 3 {
        return 0;
    }
    let [x0, y0] = ring[0];
    if !(x0.is_finite() && y0.is_finite()) {
        return 0;
    }
    let mut max_dx = 0.0_f64;
    let mut max_dy = 0.0_f64;
    for &[x, y] in &ring[1..] {
        if !(x.is_finite() && y.is_finite()) {
            return 0;
        }
        max_dx = max_dx.max((x - x0).abs());
        max_dy = max_dy.max((y - y0).abs());
    }
    if max_dx == 0.0 || max_dy == 0.0 {
        return 0;
    }

    let (hx, sx) = axis_pow2_scale(max_dx);
    let (hy, sy) = axis_pow2_scale(max_dy);
    let ox = if hx { 0.5 * x0 } else { x0 };
    let oy = if hy { 0.5 * y0 } else { y0 };
    let dx = |x: f64| ((if hx { 0.5 * x } else { x }) - ox) * sx;
    let dy = |y: f64| ((if hy { 0.5 * y } else { y }) - oy) * sy;

    let sum: f64 = ring[1..]
        .windows(2)
        .map(|edge| {
            let [a, b] = edge[0];
            let [c, d] = edge[1];
            dx(a) * dy(d) - dx(c) * dy(b)
        })
        .sum();
    if sum > 0.0 {
        1
    } else if sum < 0.0 {
        -1
    } else {
        0
    }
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
}
