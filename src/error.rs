//! Extraction error type.

/// A resource capped by [`Limits`](crate::Limits).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Resource {
    /// Output vertices.
    Vertices,
    /// Intermediate edges collected before chaining.
    Edges,
}

impl std::fmt::Display for Resource {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Vertices => "vertex",
            Self::Edges => "edge",
        })
    }
}

/// Error returned by [`NodeGrid::contours`](crate::NodeGrid::contours),
/// [`NodeGrid::isobands`](crate::NodeGrid::isobands) and
/// [`CellGrid::polygonize`](crate::CellGrid::polygonize).
///
/// Grid construction errors are reported separately as [`GridError`](crate::GridError).
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum Error {
    /// The level or break at `index` is `NaN` or infinite.
    NonFiniteLevel {
        /// Position in the `levels` / `breaks` slice.
        index: usize,
    },
    /// `breaks[index]` is not strictly greater than `breaks[index - 1]`.
    UnsortedBreaks {
        /// Position in the `breaks` slice.
        index: usize,
    },
    /// Extraction stopped because a cap in [`Limits`](crate::Limits) was exceeded.
    LimitExceeded {
        /// The exhausted resource.
        resource: Resource,
        /// The cap that was exceeded.
        limit: usize,
    },
    /// An internal topology invariant failed (a bug in `isoline`; please report it).
    Topology(&'static str),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NonFiniteLevel { index } => write!(f, "level at index {index} is not finite"),
            Self::UnsortedBreaks { index } => write!(
                f,
                "break at index {index} is not greater than the previous break"
            ),
            Self::LimitExceeded { resource, limit } => {
                write!(f, "{resource} count exceeds cap ({limit})")
            }
            Self::Topology(what) => write!(f, "internal topology error: {what}"),
        }
    }
}

impl std::error::Error for Error {}

/// Reject non-finite levels before any work is done.
pub(crate) fn check_finite(levels: &[f64]) -> Result<(), Error> {
    match levels.iter().position(|z| !z.is_finite()) {
        Some(index) => Err(Error::NonFiniteLevel { index }),
        None => Ok(()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_error<T: std::error::Error + Send + Sync + 'static>() {}

    #[test]
    fn errors_are_send_sync_and_displayable() {
        assert_error::<Error>();
        assert_error::<crate::GridError>();
        #[cfg(feature = "mvt")]
        assert_error::<crate::mvt::MvtError>();
        let e = Error::LimitExceeded {
            resource: Resource::Edges,
            limit: 3,
        };
        assert_eq!(e.to_string(), "edge count exceeds cap (3)");
        assert_eq!(
            Error::UnsortedBreaks { index: 2 }.to_string(),
            "break at index 2 is not greater than the previous break"
        );
        assert_eq!(
            check_finite(&[0.0, 1.0, f64::NAN]),
            Err(Error::NonFiniteLevel { index: 2 })
        );
    }
}
