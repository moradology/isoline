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
}
