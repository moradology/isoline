//! Resource caps ([`Limits`]) and the single running [`Budget`] every extractor charges.

use crate::{Error, Resource};

/// Default output-vertex cap used by [`Limits::default`].
const DEFAULT_MAX_VERTICES: usize = 500_000;

/// Intermediate edges allowed per output vertex when derived by [`Limits::vertices`].
///
/// Polygonization collects one directed pixel edge per boundary pixel side before collinear
/// runs are merged, so the edge count can legitimately exceed the final vertex count. Eight
/// edges per output vertex leaves room for long straight runs while still bounding memory.
const EDGES_PER_VERTEX: usize = 8;

/// Resource caps for grid extraction.
///
/// Two caps are enforced while geometry is being built, so hostile inputs (for example a
/// checkerboard) fail early with bounded memory:
///
/// - **vertices**: total output vertices across all levels, bands, or classes;
/// - **edges**: total intermediate edges (marching-squares segments or directed pixel edges)
///   collected before chaining.
///
/// The default is 500 000 vertices and 4 000 000 edges.
///
/// ```
/// use isoline::Limits;
///
/// let strict = Limits::vertices(10_000); // edges = 80_000
/// let custom = Limits::vertices(10_000).with_max_edges(20_000);
/// assert_eq!(custom.max_edges(), 20_000);
/// let _ = (strict, Limits::UNLIMITED);
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Limits {
    max_vertices: usize,
    max_edges: usize,
}

impl Limits {
    /// No vertex or edge cap.
    pub const UNLIMITED: Self = Self {
        max_vertices: usize::MAX,
        max_edges: usize::MAX,
    };

    /// Cap output at `max` vertices, with an edge budget of `max * 8`.
    #[inline]
    pub const fn vertices(max: usize) -> Self {
        Self {
            max_vertices: max,
            max_edges: max.saturating_mul(EDGES_PER_VERTEX),
        }
    }

    /// Replace the intermediate edge cap.
    #[inline]
    #[must_use]
    pub const fn with_max_edges(self, max: usize) -> Self {
        Self {
            max_edges: max,
            ..self
        }
    }

    /// Output vertex cap (`usize::MAX` when unlimited).
    #[inline]
    pub const fn max_vertices(&self) -> usize {
        self.max_vertices
    }

    /// Intermediate edge cap (`usize::MAX` when unlimited).
    #[inline]
    pub const fn max_edges(&self) -> usize {
        self.max_edges
    }
}

impl Default for Limits {
    fn default() -> Self {
        Self::vertices(DEFAULT_MAX_VERTICES)
    }
}

/// Single running budget shared by every extraction path (contour, isoband, polygonize).
pub(crate) struct Budget {
    edges: usize,
    vertices: usize,
    limits: Limits,
    /// Whether every collected edge is guaranteed to become at least one output vertex, in
    /// which case exceeding the vertex cap while collecting edges is a certain (early) failure.
    edges_are_vertices: bool,
}

impl Budget {
    pub(crate) fn new(limits: Limits, edges_are_vertices: bool) -> Self {
        Self {
            edges: 0,
            vertices: 0,
            limits,
            edges_are_vertices,
        }
    }

    fn exceeded(resource: Resource, limit: usize) -> Error {
        Error::LimitExceeded { resource, limit }
    }

    /// Charge `n` newly collected intermediate edges, failing as soon as a cap is exceeded.
    #[inline]
    pub(crate) fn charge_edges(&mut self, n: usize) -> Result<(), Error> {
        self.edges = self.edges.saturating_add(n);
        if self.edges > self.limits.max_edges {
            return Err(Self::exceeded(Resource::Edges, self.limits.max_edges));
        }
        if self.edges_are_vertices && self.edges > self.limits.max_vertices {
            return Err(Self::exceeded(Resource::Vertices, self.limits.max_vertices));
        }
        Ok(())
    }

    /// Charge `n` output vertices, failing as soon as the vertex cap is exceeded.
    #[inline]
    pub(crate) fn charge_vertices(&mut self, n: usize) -> Result<(), Error> {
        self.vertices = self.vertices.saturating_add(n);
        if self.vertices > self.limits.max_vertices {
            return Err(Self::exceeded(Resource::Vertices, self.limits.max_vertices));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vertex_cap_derives_edge_budget() {
        let l = Limits::vertices(10);
        assert_eq!((l.max_vertices(), l.max_edges()), (10, 80));
        assert_eq!(Limits::vertices(usize::MAX).max_edges(), usize::MAX);
        assert_eq!(Limits::vertices(0).max_edges(), 0);
        assert_eq!(Limits::default(), Limits::vertices(500_000));
        let l = Limits::UNLIMITED.with_max_edges(7);
        assert_eq!((l.max_vertices(), l.max_edges()), (usize::MAX, 7));
    }

    #[test]
    fn budget_reports_the_exhausted_resource() {
        let mut b = Budget::new(Limits::vertices(2).with_max_edges(3), false);
        assert!(b.charge_edges(3).is_ok());
        assert_eq!(
            b.charge_edges(1),
            Err(Error::LimitExceeded {
                resource: Resource::Edges,
                limit: 3
            })
        );
        assert!(b.charge_vertices(2).is_ok());
        assert_eq!(
            b.charge_vertices(1),
            Err(Error::LimitExceeded {
                resource: Resource::Vertices,
                limit: 2
            })
        );
        // When edges are vertices, the vertex cap also bounds edge collection.
        let mut b = Budget::new(Limits::vertices(2), true);
        assert_eq!(
            b.charge_edges(3),
            Err(Error::LimitExceeded {
                resource: Resource::Vertices,
                limit: 2
            })
        );
        // Zero caps are real caps, not "unlimited".
        let mut b = Budget::new(Limits::vertices(0), false);
        assert!(b.charge_vertices(0).is_ok());
        assert!(b.charge_vertices(1).is_err());
    }
}
