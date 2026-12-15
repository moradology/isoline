//! Incremental F32 input. Keep global indices for stitching and world registration,
//! translating only sample indices into a sliding window.
use crate::{
    grid::{Layout, Raster},
    limits::Budget,
    *,
};

/// Extraction requested for a north-up pixel raster.
#[derive(Debug, Clone)]
pub enum Operation {
    /// Pixel centers, one result per nonempty level.
    Contours(Vec<f64>),
    /// Pixel centers, one result per nonempty interval.
    Isobands(Vec<f64>),
    /// Four-connected pixel areas.
    Polygonize,
}

/// Completed, globally stitched features.
#[derive(Debug, Clone)]
pub enum Features {
    /// Lines by threshold.
    Contours(Vec<Contour>),
    /// Polygons by interval.
    Isobands(Vec<Isoband>),
    /// Polygons by value.
    Classes(Vec<ClassPolygons>),
}

enum Graph {
    Lines(Vec<(f64, ContourScratch)>),
    Bands(Vec<([f64; 2], isobands::BandScratch)>),
    Classes(polygonize::Edges),
}

/// Push exactly height rows, north to south. Discard the stream after any error.
#[allow(missing_debug_implementations)]
pub struct Rows {
    grid: Raster<'static, f32>,
    graph: Graph,
    valid: Vec<bool>,
    received: usize,
    next: usize,
    budget: Budget,
    err: Option<Error>,
}

fn validate_op(op: &Operation) -> Option<Error> {
    match op {
        Operation::Contours(levels) => crate::error::check_finite(levels).err(),
        Operation::Isobands(breaks) => {
            if let Err(e) = crate::error::check_finite(breaks) {
                return Some(e);
            }
            for (i, w) in breaks.windows(2).enumerate() {
                if w[1] <= w[0] {
                    return Some(Error::UnsortedBreaks { index: i + 1 });
                }
            }
            None
        }
        Operation::Polygonize => None,
    }
}

impl Rows {
    /// Allocate at most four sample and three cell-validity rows. Bands need
    /// validity on both sides of a cell to distinguish holes from seams.
    pub fn new(
        bbox: Bbox,
        width: usize,
        height: usize,
        op: Operation,
        limits: Limits,
    ) -> Result<Self, GridError> {
        let err = validate_op(&op);
        let layout = if matches!(op, Operation::Polygonize) {
            Layout::Cells
        } else {
            Layout::PixelCenters
        };
        let mut grid = Raster::registered(layout, bbox, width, height, None)?;
        let graph = match op {
            Operation::Contours(levels) => Graph::Lines(
                levels
                    .into_iter()
                    .map(|z| (z, ContourScratch::default()))
                    .collect(),
            ),
            Operation::Isobands(breaks) => Graph::Bands(
                breaks
                    .windows(2)
                    .map(|p| ([p[0], p[1]], isobands::BandScratch::new()))
                    .collect(),
            ),
            Operation::Polygonize => Graph::Classes(Default::default()),
        };
        grid.values.to_mut().reserve_exact(width * 4);
        Ok(Self {
            grid,
            graph,
            valid: vec![false; 3 * (width - 1)],
            received: 0,
            next: 0,
            budget: Budget::new(limits),
            err,
        })
    }

    /// Append one complete row. Nonfinite samples are invalid.
    pub fn push(&mut self, row: &[f32]) -> Result<(), Error> {
        if let Some(err) = self.err.clone() {
            return Err(err);
        }
        let w = self.grid.width;
        let h = self.grid.height;
        if row.len() != w || self.received >= h {
            return Err(Error::Topology("unexpected row"));
        }
        let samples = self.grid.values.to_mut();
        if self.received >= 4 {
            samples.copy_within(w.., 0);
            samples.truncate(3 * w);
            self.valid.copy_within(w - 1.., 0);
        }
        samples.extend_from_slice(row);
        self.received += 1;
        let offset = self.received.saturating_sub(4);
        let cells = self.received - offset - 1;
        if cells > 0 && matches!(self.graph, Graph::Bands(_)) {
            for c in 0..w - 1 {
                self.valid[(cells - 1) * (w - 1) + c] = self
                    .grid
                    .corners((cells - 1) * w + c)
                    .into_iter()
                    .all(f64::is_finite);
            }
        }
        let end = match self.graph {
            Graph::Lines(_) => self.received - 1,
            Graph::Bands(_) => {
                if self.received == h {
                    h - 1
                } else {
                    self.received.saturating_sub(2)
                }
            }
            Graph::Classes(_) => {
                if self.received == h {
                    h
                } else {
                    self.received - 1
                }
            }
        };
        let rows = self.next..end;
        if rows.is_empty() {
            return Ok(());
        }
        match &mut self.graph {
            Graph::Lines(lines) => {
                let (mut low, mut high) = (f32::INFINITY, f32::NEG_INFINITY);
                for &v in &self.grid.values[(self.next - offset) * w..] {
                    if v.is_finite() {
                        low = low.min(v);
                        high = high.max(v)
                    }
                }
                for (z, s) in lines {
                    if f64::from(low) < *z && *z <= f64::from(high) {
                        contours::collect(
                            &self.grid,
                            rows.clone(),
                            offset,
                            *z,
                            s,
                            &mut self.budget,
                        )?;
                    }
                }
            }
            Graph::Bands(bands) => {
                for (pair, s) in bands {
                    isobands::collect(
                        &self.grid,
                        rows.clone(),
                        offset,
                        &self.valid,
                        *pair,
                        s,
                        &mut self.budget,
                    )?;
                }
            }
            Graph::Classes(edges) => {
                polygonize::collect(&self.grid, rows, offset, edges, &mut self.budget)?
            }
        }
        self.next = end;
        Ok(())
    }

    /// Chain and nest once across the entire raster.
    pub fn finish(mut self) -> Result<Features, Error> {
        if let Some(err) = self.err {
            return Err(err);
        }
        if self.received != self.grid.height {
            return Err(Error::Topology("incomplete raster"));
        }
        Ok(match self.graph {
            Graph::Lines(graphs) => {
                let mut result = Vec::new();
                for (level, mut s) in graphs {
                    let mut lines = Vec::new();
                    contours::chain_segments(&mut s, &mut self.budget, &mut |line| {
                        lines.push(line.to_vec())
                    })?;
                    if !lines.is_empty() {
                        result.push(Contour { level, lines })
                    }
                }
                Features::Contours(result)
            }
            Graph::Bands(graphs) => {
                let mut result = Vec::new();
                for ([lower, upper], mut s) in graphs {
                    let mut polygons = Vec::new();
                    isobands::finish(&mut s, &mut self.budget, |p| polygons.push(p))?;
                    if !polygons.is_empty() {
                        result.push(Isoband {
                            lower,
                            upper,
                            polygons,
                        })
                    }
                }
                Features::Isobands(result)
            }
            Graph::Classes(edges) => {
                Features::Classes(polygonize::finish(&self.grid, edges, &mut self.budget)?)
            }
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rows_validates_levels_and_breaks_like_whole_grid() {
        let bbox = Bbox::new(0.0, 0.0, 2.0, 2.0);
        let mut c = Rows::new(
            bbox,
            2,
            2,
            Operation::Contours(vec![f64::NAN]),
            Limits::default(),
        )
        .unwrap();
        assert_eq!(c.push(&[0.0, 1.0]), Err(Error::NonFiniteLevel { index: 0 }));

        let mut b = Rows::new(
            bbox,
            2,
            2,
            Operation::Isobands(vec![2.0, 1.0]),
            Limits::default(),
        )
        .unwrap();
        assert_eq!(b.push(&[0.0, 1.0]), Err(Error::UnsortedBreaks { index: 1 }));
    }

    #[test]
    fn rows_isobands_edge_budget_matches_whole_grid_across_cancellation() {
        let bbox = Bbox::new(0.0, 0.0, 2.0, 5.0);
        let values: Vec<f32> = vec![0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0];
        let limits = Limits::default().with_max_edges(1);
        let whole = NodeGrid::pixel_centers_f32(bbox, 2, 5, values.as_slice())
            .unwrap()
            .isobands_with_limits(&[1.0, 2.0], limits);
        let mut stream =
            Rows::new(bbox, 2, 5, Operation::Isobands(vec![1.0, 2.0]), limits).unwrap();
        let mut streamed: Result<Vec<Isoband>, Error> = Ok(Vec::new());
        for row in values.as_chunks::<2>().0 {
            if let Err(e) = stream.push(row) {
                streamed = Err(e);
                break;
            }
        }
        if streamed.is_ok() {
            streamed = stream.finish().map(|f| match f {
                Features::Isobands(b) => b,
                _ => unreachable!(),
            });
        }
        assert_eq!(streamed.is_ok(), whole.is_ok());
    }
}
