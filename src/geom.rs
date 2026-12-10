//! Exact ring-area and orientation helpers shared by the extractors and the MVT encoder.

/// Signed `2 * area` in integer coordinates via the shoelace formula:
/// `> 0` is CW in Y-down screen space (`0..4096`), `< 0` is CCW in Y-down screen space.
///
/// Accumulates in `i128` so full-range `i32` coordinates cannot overflow, then saturates to
/// `i64`; the sign (orientation) is always exact. Use [`shoelace_2x_i128`] for the exact value.
#[inline]
pub fn shoelace_2x_i64(ring: &[[i32; 2]]) -> i64 {
    let area2 = shoelace_2x_i128(ring);
    i64::try_from(area2).unwrap_or(if area2 < 0 { i64::MIN } else { i64::MAX })
}

/// Exact signed `2 * area` in integer coordinates via the shoelace formula, accumulated in
/// `i128` (cannot overflow for any `i32` ring shorter than `2^62` vertices).
///
/// `> 0` is CW in Y-down screen space, `< 0` is CCW in Y-down screen space.
#[inline]
pub fn shoelace_2x_i128(ring: &[[i32; 2]]) -> i128 {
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
pub fn shoelace_2x_f64(ring: &[[f64; 2]]) -> f64 {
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

/// Orient a ring for RFC 7946 GeoJSON (Y-up coordinate space):
/// `is_exterior == true` -> CCW (`area > 0`), `is_exterior == false` (hole) -> CW (`area < 0`).
///
/// # Ring conventions
///
/// Both ring forms are accepted and the form is preserved:
/// * **closed** (`first == last`, as emitted by `march_contours`, `march_isobands` and
///   `polygonize_grid`): the repeated closing vertex is excluded from the area computation;
/// * **open** (no repeated closing vertex, as used internally by the MVT encoder before
///   `ClosePath`): every vertex counts, so a 3-vertex open triangle is oriented like any other.
///
/// Rings with fewer than 3 distinct vertices have no area and are left untouched.
pub fn orient_ring_y_up(ring: &mut [[f64; 2]], is_exterior: bool) {
    let open_len = if ring.len() >= 2 && ring.first() == ring.last() {
        ring.len() - 1
    } else {
        ring.len()
    };
    if open_len < 3 {
        return;
    }
    let area2 = shoelace_2x_f64(&ring[..open_len]);
    let flip = if is_exterior {
        area2 < 0.0
    } else {
        area2 > 0.0
    };
    if flip {
        ring.reverse();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const CW_TRI: [[f64; 2]; 3] = [[0.0, 0.0], [0.0, 1.0], [1.0, 0.0]];

    #[test]
    fn open_triangle_is_oriented() {
        let mut ring = CW_TRI;
        orient_ring_y_up(&mut ring, true);
        assert!(shoelace_2x_f64(&ring) > 0.0);
        let mut hole = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]];
        orient_ring_y_up(&mut hole, false);
        assert!(shoelace_2x_f64(&hole) < 0.0);
    }

    #[test]
    fn closed_triangle_is_oriented_and_stays_closed() {
        let mut ring = vec![CW_TRI[0], CW_TRI[1], CW_TRI[2], CW_TRI[0]];
        orient_ring_y_up(&mut ring, true);
        assert_eq!(ring.first(), ring.last());
        assert!(shoelace_2x_f64(&ring[..3]) > 0.0);
    }

    #[test]
    fn degenerate_rings_untouched() {
        let mut two = [[0.0, 0.0], [1.0, 1.0]];
        orient_ring_y_up(&mut two, true);
        assert_eq!(two, [[0.0, 0.0], [1.0, 1.0]]);
        let mut closed_two = [[0.0, 0.0], [1.0, 1.0], [0.0, 0.0]];
        orient_ring_y_up(&mut closed_two, true);
        assert_eq!(closed_two, [[0.0, 0.0], [1.0, 1.0], [0.0, 0.0]]);
        let mut empty: [[f64; 2]; 0] = [];
        orient_ring_y_up(&mut empty, true);
    }
}
