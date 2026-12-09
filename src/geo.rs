//! Optional [`geo_types`] conversions (enabled by the `geo-types` feature).
//!
//! Rings are emitted closed (`first == last`) exactly as the extractors produce them;
//! [`geo_types::LineString`] keeps them that way.

use geo_types::{Coord, LineString, MultiLineString, MultiPolygon, Polygon};

use crate::{ContourLevel, IsobandLevel, PolygonizedClass};

fn line(points: &[[f64; 2]]) -> LineString<f64> {
    points.iter().map(|&[x, y]| Coord { x, y }).collect()
}

fn multi_polygon(polygons: &[Vec<Vec<[f64; 2]>>]) -> MultiPolygon<f64> {
    polygons
        .iter()
        .filter_map(|rings| {
            let (exterior, holes) = rings.split_first()?;
            Some(Polygon::new(
                line(exterior),
                holes.iter().map(|h| line(h)).collect(),
            ))
        })
        .collect()
}

impl From<&ContourLevel> for MultiLineString<f64> {
    /// Convert every contour chain at this level into one `LineString`.
    fn from(level: &ContourLevel) -> Self {
        level.lines.iter().map(|l| line(l)).collect()
    }
}

impl From<ContourLevel> for MultiLineString<f64> {
    fn from(level: ContourLevel) -> Self {
        Self::from(&level)
    }
}

impl From<&IsobandLevel> for MultiPolygon<f64> {
    /// Convert `[exterior, hole1, ...]` polygons of this band into a `MultiPolygon`.
    fn from(band: &IsobandLevel) -> Self {
        multi_polygon(&band.polygons)
    }
}

impl From<IsobandLevel> for MultiPolygon<f64> {
    fn from(band: IsobandLevel) -> Self {
        Self::from(&band)
    }
}

impl From<&PolygonizedClass> for MultiPolygon<f64> {
    /// Convert `[exterior, hole1, ...]` polygons of this class into a `MultiPolygon`.
    fn from(class: &PolygonizedClass) -> Self {
        multi_polygon(&class.polygons)
    }
}

impl From<PolygonizedClass> for MultiPolygon<f64> {
    fn from(class: PolygonizedClass) -> Self {
        Self::from(&class)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{ContourGrid, march_contours, march_isobands, polygonize_grid};

    #[test]
    fn conversions_preserve_rings_and_holes() {
        // 3x3 ring of 1s around a 0 hole.
        let vals = vec![1.0, 1.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0];
        let grid =
            ContourGrid::from_pixel_classes([0.0, 0.0, 3.0, 3.0], 3, 3, vals.clone()).unwrap();
        let classes = polygonize_grid(&grid, 0).unwrap();
        let one = classes.iter().find(|c| c.value == 1).unwrap();
        let mp = MultiPolygon::from(one);
        assert_eq!(mp.0.len(), 1);
        assert_eq!(mp.0[0].interiors().len(), 1);
        assert!(mp.0[0].exterior().is_closed());

        let grid = ContourGrid::from_vertex_corners([0.0, 0.0, 2.0, 2.0], 3, 3, vals).unwrap();
        let level = &march_contours(&grid, &[0.5], 0).unwrap()[0];
        let mls = MultiLineString::from(level);
        assert_eq!(mls.0.len(), level.lines.len());
        let band = &march_isobands(&grid, &[0.5, 2.0], 0).unwrap()[0];
        assert_eq!(MultiPolygon::from(band).0.len(), band.polygons.len());
    }
}
