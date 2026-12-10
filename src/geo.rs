//! Optional [`geo_types`] conversions (enabled by the `geo-types` feature).
//!
//! # Winding order
//!
//! Rings are emitted closed (`first == last`) exactly as the extractors produce them,
//! following the **RFC 7946 right-hand rule** in north-up (Y-up) world coordinates
//! (counter-clockwise exteriors, clockwise holes). [`geo_types::LineString`] and
//! [`geo_types::Polygon`] preserve that orientation directly.

use geo_types::{Coord, LineString, MultiLineString, MultiPolygon};

use crate::{ClassPolygons, Contour, Isoband, Polygon};

fn line(points: &[[f64; 2]]) -> LineString<f64> {
    points.iter().map(|&[x, y]| Coord { x, y }).collect()
}

fn multi_polygon(polygons: &[Polygon]) -> MultiPolygon<f64> {
    polygons.iter().map(geo_types::Polygon::from).collect()
}

impl From<&Polygon> for geo_types::Polygon<f64> {
    fn from(polygon: &Polygon) -> Self {
        Self::new(
            line(&polygon.exterior),
            polygon.holes.iter().map(|h| line(h)).collect(),
        )
    }
}

impl From<Polygon> for geo_types::Polygon<f64> {
    fn from(polygon: Polygon) -> Self {
        Self::from(&polygon)
    }
}

impl From<&Contour> for MultiLineString<f64> {
    /// Convert every line at this level into one `LineString`.
    fn from(contour: &Contour) -> Self {
        contour.lines.iter().map(|l| line(l)).collect()
    }
}

impl From<Contour> for MultiLineString<f64> {
    fn from(contour: Contour) -> Self {
        Self::from(&contour)
    }
}

impl From<&Isoband> for MultiPolygon<f64> {
    fn from(band: &Isoband) -> Self {
        multi_polygon(&band.polygons)
    }
}

impl From<Isoband> for MultiPolygon<f64> {
    fn from(band: Isoband) -> Self {
        Self::from(&band)
    }
}

impl From<&ClassPolygons> for MultiPolygon<f64> {
    fn from(class: &ClassPolygons) -> Self {
        multi_polygon(&class.polygons)
    }
}

impl From<ClassPolygons> for MultiPolygon<f64> {
    fn from(class: ClassPolygons) -> Self {
        Self::from(&class)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{CellGrid, Limits, NodeGrid};

    #[test]
    fn conversions_preserve_rings_and_holes() {
        // 3x3 ring of 1s around a 0 hole.
        let vals = [1.0, 1.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0];
        let grid = CellGrid::new([0.0, 0.0, 3.0, 3.0], 3, 3, &vals).unwrap();
        let classes = grid.polygonize_with_limits(Limits::UNLIMITED).unwrap();
        let one = classes.iter().find(|c| c.class == 1).unwrap();
        let mp = MultiPolygon::from(one);
        assert_eq!(mp.0.len(), 1);
        assert_eq!(mp.0[0].interiors().len(), 1);
        assert!(mp.0[0].exterior().is_closed());
        // Verify RFC 7946 winding is preserved through geo_types conversion (CCW ext, CW hole).
        let signed = |ls: &LineString<f64>| -> f64 {
            let pts: Vec<[f64; 2]> = ls.0.iter().map(|c| [c.x, c.y]).collect();
            crate::geom::shoelace_2x_f64(&pts)
        };
        assert!(signed(mp.0[0].exterior()) > 0.0);
        assert!(signed(&mp.0[0].interiors()[0]) < 0.0);

        let grid = NodeGrid::vertices([0.0, 0.0, 2.0, 2.0], 3, 3, &vals).unwrap();
        let contour = &grid
            .contours_with_limits(&[0.5], Limits::UNLIMITED)
            .unwrap()[0];
        let mls = MultiLineString::from(contour);
        assert_eq!(mls.0.len(), contour.lines.len());
        let band = &grid
            .isobands_with_limits(&[0.5, 2.0], Limits::UNLIMITED)
            .unwrap()[0];
        assert_eq!(MultiPolygon::from(band).0.len(), band.polygons.len());
    }
}
