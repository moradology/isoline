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

    // Rows takes f32 samples. Compare the complete, ordered output for each reflection
    // with both in-memory sample types before checking the geometry itself.
    fn check_reflections(
        w: usize,
        samples: &[f32],
        breaks: &[f64],
        check: impl Fn(&[Contour], &[Isoband], bool, bool),
    ) {
        let h = samples.len() / w;
        let bbox = Bbox::new(0., 0., w as f64, h as f64);
        for (flip_x, flip_y) in [(false, false), (true, false), (false, true), (true, true)] {
            let values: Vec<_> = (0..samples.len())
                .map(|i| {
                    let x = if flip_x { w - 1 - i % w } else { i % w };
                    let y = if flip_y { h - 1 - i / w } else { i / w };
                    samples[y * w + x]
                })
                .collect();
            let stream = |op| {
                let mut rows = Rows::new(bbox, w, h, op, Limits::default()).unwrap();
                for row in values.chunks_exact(w) {
                    rows.push(row).unwrap();
                }
                rows.finish().unwrap()
            };
            let Features::Contours(lines) = stream(Operation::Contours(vec![0.])) else {
                unreachable!()
            };
            let Features::Isobands(bands) = stream(Operation::Isobands(breaks.to_vec())) else {
                unreachable!()
            };
            let grid = NodeGrid::pixel_centers_f32(bbox, w, h, &values).unwrap();
            let wide = values.iter().copied().map(f64::from).collect::<Vec<_>>();
            let grid64 = NodeGrid::pixel_centers(bbox, w, h, wide).unwrap();
            assert_eq!(lines, grid.contours(&[0.]).unwrap());
            assert_eq!(lines, grid64.contours(&[0.]).unwrap());
            assert_eq!(bands, grid.isobands(breaks).unwrap());
            assert_eq!(bands, grid64.isobands(breaks).unwrap());
            check(&lines, &bands, flip_x, flip_y);
        }
    }

    fn check_ring(ring: &[[f64; 2]], area2: f64) {
        assert_eq!(ring.first(), ring.last());
        let vertices = &ring[..ring.len() - 1];
        for (i, p) in vertices.iter().enumerate() {
            assert!(!vertices[..i].contains(p), "repeated point in {ring:?}");
        }
        assert_eq!(crate::geom::shoelace_2x_f64(ring), area2);
    }

    #[test]
    fn rounded_border_pinch_splits_band_88() {
        for mid in [2f32.powi(-60), 0., 2f32.powi(-20)] {
            let values = [-1., -1., -1., 1., mid, 1.];
            check_reflections(3, &values, &[0., 2.], |lines, bands, _, flip_y| {
                let pinch = [1.5, if flip_y { 1.5 } else { 0.5 }];
                assert_eq!(lines.len(), 1);
                assert_eq!(lines[0].lines.len(), 1);
                assert_eq!(bands.len(), 1);
                let polys = &bands[0].polygons;
                if mid == 2f32.powi(-20) {
                    assert_ne!(lines[0].lines[0][1], pinch);
                    assert_eq!(polys.len(), 1);
                } else {
                    assert_eq!(lines[0].lines[0][1], pinch);
                    assert_eq!(polys.len(), 2, "{polys:?}");
                    for poly in polys {
                        assert!(poly.holes.is_empty());
                        assert_eq!(poly.exterior.len(), 4);
                        assert!(poly.exterior.contains(&pinch));
                        check_ring(&poly.exterior, 0.5);
                    }
                }
            });
        }
    }

    #[test]
    fn rounded_ridge_cancels_opposite_edges_88() {
        for mid in [2f32.powi(-60), 0., 2f32.powi(-20)] {
            let values = [-1., -1., mid, mid, -1., -1.];
            check_reflections(2, &values, &[-2., 0.], |lines, bands, _, _| {
                assert_eq!(bands.len(), 1);
                let polys = &bands[0].polygons;
                if mid == 2f32.powi(-20) {
                    assert_eq!(lines[0].lines.len(), 2);
                    assert_ne!(lines[0].lines[0][0][1], lines[0].lines[1][0][1]);
                    assert_eq!(polys.len(), 2);
                } else {
                    assert!(lines.is_empty(), "{lines:?}");
                    assert_eq!(polys.len(), 1, "{polys:?}");
                    assert!(polys[0].holes.is_empty());
                    check_ring(&polys[0].exterior, 4.);
                }
            });
        }
    }

    #[test]
    fn rounded_ridges_cancel_across_sliding_row_windows_88() {
        let mut samples = [-1.; 14];
        samples[4..6].fill(2f32.powi(-60));
        samples[8..10].fill(2f32.powi(-60));
        check_reflections(2, &samples, &[-2., 0., 2.], |lines, bands, _, _| {
            assert!(lines.is_empty());
            assert_eq!(bands.len(), 1);
            assert_eq!(bands[0].upper, 0.);
            assert_eq!(bands[0].polygons.len(), 1);
            let poly = &bands[0].polygons[0];
            assert!(poly.holes.is_empty());
            check_ring(&poly.exterior, 12.);
        });
    }

    #[test]
    fn nodata_pinch_splits_terminal_revisit_88() {
        let samples = [-1., -1., -1., -1., 1., -1., -1., 0., -1., -1., 1., f32::NAN];
        check_reflections(3, &samples, &[0., 2.], |lines, _, flip_x, flip_y| {
            let pinch = [1.5, if flip_y { 2.5 } else { 1.5 }];
            let end = [if flip_x { 2. } else { 1. }, if flip_y { 3.5 } else { 0.5 }];
            assert_eq!(lines.len(), 1);
            let lines = &lines[0].lines;
            assert_eq!(lines.len(), 2, "{lines:?}");
            let ring = lines.iter().find(|l| l.first() == l.last()).unwrap();
            assert_eq!(ring.len(), 5);
            assert!(ring.contains(&pinch));
            check_ring(ring, -1.5);
            let open = lines.iter().find(|l| l.first() != l.last()).unwrap();
            assert_eq!(
                *open,
                if flip_x ^ flip_y {
                    [pinch, end]
                } else {
                    [end, pinch]
                }
            );
        });
    }

    #[test]
    fn coincident_band_crossings_inside_an_edge_88() {
        // Both thresholds cross the middle row at x=1 after rounding.
        let samples = [-1., 1., -1e20, 1e20, -1., 1.];
        check_reflections(2, &samples, &[-0.5, 0.5], |_, bands, _, _| {
            assert_eq!(bands.len(), 1);
            assert_eq!(bands[0].polygons.len(), 2);
            for poly in &bands[0].polygons {
                assert!(poly.holes.is_empty());
                assert_eq!(poly.exterior.len(), 4);
                assert!(poly.exterior.contains(&[1., 1.5]));
                check_ring(&poly.exterior, 0.5);
            }
        });
    }

    #[test]
    fn four_saddles_round_to_one_corner_88() {
        // A positive center times the opposite high value beats the
        // negative diagonal product. All four saddles connect through the
        // center, then the eight half-edges cancel in opposite pairs.
        let high = 2f32.powi(70);
        let samples = [high, -1., high, -1., 2f32.powi(-60), -1., high, -1., high];
        check_reflections(3, &samples, &[0., 2.], |lines, bands, _, _| {
            assert!(lines.is_empty());
            assert_eq!(bands.len(), 1);
            assert_eq!(bands[0].polygons.len(), 1);
            check_ring(&bands[0].polygons[0].exterior, 4.);
        });
    }
}
