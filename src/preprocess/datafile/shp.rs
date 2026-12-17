//! ESRI Shapefiles, written from the published technical description: a `.shp` of shape
//! records, its `.shx` index, the `.dbf` attribute table whose record `k` belongs to
//! shape `k`, a `.prj` naming the coordinate system and a `.cpg` naming the code page.
//!
//! Every shape is one row: the attribute table's fields, then `geometry_type` (named as
//! the GeoJSON reader names it: `Point`, `MultiPoint`, `LineString`, `MultiLineString`,
//! `Polygon`, `MultiPolygon`), the point's `lon`/`lat` (`x`/`y` in a projected system,
//! `z` and `m` for Z and M shapes), or a `bbox` `[xmin,ymin,xmax,ymax]` and the number
//! of `vertices`, rounded to 6 places as the GeoJSON reader writes them. A layer read
//! without its `.dbf` or `.shx` keeps what it has, with a warning.

use tracing::{debug, info, warn};

use super::dbf::Table;
use super::{num_text, Column, Columns, Layer, Read};
use crate::config::PreprocessingConfig;
use crate::error::{EngineError, Result};
use crate::preprocess::columnar::{Rows, V};

const FILE_CODE: i32 = 9994;
const VERSION: i32 = 1000;
/// M values below this are "no data".
const NO_DATA: f64 = -1e38;

fn be_i32(d: &[u8], at: usize) -> Option<i32> {
    Some(i32::from_be_bytes(d.get(at..at + 4)?.try_into().ok()?))
}

fn le_i32(d: &[u8], at: usize) -> Option<i32> {
    Some(i32::from_le_bytes(d.get(at..at + 4)?.try_into().ok()?))
}

fn le_f64(d: &[u8], at: usize) -> Option<f64> {
    Some(f64::from_le_bytes(d.get(at..at + 8)?.try_into().ok()?))
}

fn known_type(t: i32) -> bool {
    matches!(
        t,
        0 | 1 | 3 | 5 | 8 | 11 | 13 | 15 | 18 | 21 | 23 | 25 | 28 | 31
    )
}

/// True for a Shapefile main file or index header.
pub fn sniff(data: &[u8]) -> bool {
    data.len() >= 100
        && be_i32(data, 0) == Some(FILE_CODE)
        && le_i32(data, 28) == Some(VERSION)
        && le_i32(data, 32).is_some_and(known_type)
}

/// True for a `.shx` index: its first record points at byte 100 (offset 50 words),
/// where a `.shp` has its first record number, 1.
fn is_index(data: &[u8]) -> bool {
    be_i32(data, 100) == Some(50) && be_i32(data, 104).is_some_and(|l| l >= 2)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Family {
    Point,
    Other,
}

fn family(t: i32) -> Family {
    if matches!(t, 1 | 11 | 21) {
        Family::Point
    } else {
        Family::Other
    }
}

fn has_z(t: i32) -> bool {
    matches!(t, 11 | 13 | 15 | 18 | 31)
}

fn has_m(t: i32) -> bool {
    matches!(t, 21 | 23 | 25 | 28)
}

/// One shape, summarized.
#[derive(Debug, Default, PartialEq)]
struct Geom {
    kind: &'static str,
    point: Option<(f64, f64)>,
    z: Option<f64>,
    m: Option<f64>,
    bbox: Option<[f64; 4]>,
    vertices: usize,
}

/// Reads one record's content: `None` for a Null shape, an error for one that does not
/// fit its bytes.
fn shape(c: &[u8]) -> std::result::Result<Option<Geom>, String> {
    let t = le_i32(c, 0).ok_or("no shape type")?;
    let short = || "shape cut off".to_string();
    match t {
        0 => Ok(None),
        1 | 11 | 21 => {
            let (x, y) = (
                le_f64(c, 4).ok_or_else(short)?,
                le_f64(c, 12).ok_or_else(short)?,
            );
            let (z, m) = match t {
                11 => (le_f64(c, 20), le_f64(c, 28)),
                21 => (None, le_f64(c, 20)),
                _ => (None, None),
            };
            Ok(Some(Geom {
                kind: "Point",
                point: Some((x, y)),
                z: z.filter(|v| v.is_finite()),
                m: m.filter(|v| v.is_finite() && *v > NO_DATA),
                ..Geom::default()
            }))
        }
        8 | 18 | 28 => {
            let n = le_i32(c, 36).ok_or_else(short)?;
            let n = usize::try_from(n).map_err(|_| "negative point count".to_string())?;
            if n.checked_mul(16)
                .and_then(|b| b.checked_add(40))
                .is_none_or(|e| e > c.len())
            {
                return Err(short());
            }
            Ok(Some(Geom {
                kind: "MultiPoint",
                bbox: bbox(c, 4),
                vertices: n,
                ..Geom::default()
            }))
        }
        3 | 5 | 13 | 15 | 23 | 25 | 31 => {
            let parts = le_i32(c, 36).ok_or_else(short)?;
            let points = le_i32(c, 40).ok_or_else(short)?;
            let (Ok(parts), Ok(points)) = (usize::try_from(parts), usize::try_from(points)) else {
                return Err("negative part or point count".to_string());
            };
            let types = if t == 31 { parts } else { 0 };
            let start = parts
                .checked_add(types)
                .and_then(|p| p.checked_mul(4))
                .and_then(|p| p.checked_add(44))
                .ok_or_else(short)?;
            let end = points
                .checked_mul(16)
                .and_then(|p| p.checked_add(start))
                .ok_or_else(short)?;
            if end > c.len() || parts > points.max(1) {
                return Err(short());
            }
            let kind = match t {
                3 | 13 | 23 => {
                    if parts <= 1 {
                        "LineString"
                    } else {
                        "MultiLineString"
                    }
                }
                31 => "MultiPatch",
                _ => {
                    // Outer rings run clockwise, holes counter-clockwise.
                    let offsets: Vec<usize> = (0..parts)
                        .filter_map(|i| le_i32(c, 44 + 4 * i))
                        .map(|o| (o.max(0) as usize).min(points))
                        .collect();
                    let mut outer = 0usize;
                    for (i, &from) in offsets.iter().enumerate() {
                        let to = offsets.get(i + 1).copied().unwrap_or(points).max(from);
                        let mut area = 0.0;
                        for k in from..to {
                            let j = if k + 1 < to { k + 1 } else { from };
                            let (x1, y1) =
                                (le_f64(c, start + 16 * k), le_f64(c, start + 16 * k + 8));
                            let (x2, y2) =
                                (le_f64(c, start + 16 * j), le_f64(c, start + 16 * j + 8));
                            if let (Some(x1), Some(y1), Some(x2), Some(y2)) = (x1, y1, x2, y2) {
                                area += x1 * y2 - x2 * y1;
                            }
                        }
                        if area < 0.0 {
                            outer += 1;
                        }
                    }
                    if outer <= 1 {
                        "Polygon"
                    } else {
                        "MultiPolygon"
                    }
                }
            };
            Ok(Some(Geom {
                kind,
                bbox: bbox(c, 4),
                vertices: points,
                ..Geom::default()
            }))
        }
        other => Err(format!("unknown shape type {other}")),
    }
}

fn bbox(c: &[u8], at: usize) -> Option<[f64; 4]> {
    let b = [
        le_f64(c, at)?,
        le_f64(c, at + 8)?,
        le_f64(c, at + 16)?,
        le_f64(c, at + 24)?,
    ];
    b.iter().all(|v| v.is_finite()).then_some(b)
}

fn round6(v: f64) -> f64 {
    (v * 1e6).round() / 1e6
}

/// The coordinate system a `.prj` names, and whether it is geographic (degrees).
pub fn crs(prj: &[u8]) -> Option<(String, bool)> {
    let text = String::from_utf8_lossy(prj);
    let t = text.trim();
    let open = t.find('[')?;
    let kind = t[..open].trim().to_ascii_uppercase();
    let rest = &t[open + 1..];
    let q1 = rest.find('"')?;
    let q2 = rest[q1 + 1..].find('"')? + q1 + 1;
    let name = rest[q1 + 1..q2].trim().to_string();
    let geographic = matches!(kind.as_str(), "GEOGCS" | "GEOGCRS" | "GEODCRS");
    (!name.is_empty()).then_some((name, geographic))
}

/// Where each record's bytes are: from the index when there is a sound one, else read in
/// file order.
struct Records<'a> {
    shp: &'a [u8],
    index: Option<&'a [u8]>,
    pos: usize,
    k: usize,
    end: usize,
}

enum Next<'a> {
    Record(u32, &'a [u8]),
    End,
    /// Cut off at record `k`, byte `at`.
    Cut(u32, usize),
}

impl<'a> Records<'a> {
    fn next(&mut self) -> Next<'a> {
        self.k += 1;
        let k = self.k as u32;
        let at = match self.index {
            Some(idx) => {
                let slot = 100 + 8 * (self.k - 1);
                if slot >= idx.len() {
                    return if self.pos >= self.end {
                        Next::End
                    } else {
                        // The index ends before the shapes do: read on in file order.
                        self.index = None;
                        self.k -= 1;
                        return self.next();
                    };
                }
                match be_i32(idx, slot) {
                    Some(o) if o >= 50 => o as usize * 2,
                    _ => return Next::Cut(k, slot),
                }
            }
            None => {
                if self.pos >= self.end {
                    return Next::End;
                }
                self.pos
            }
        };
        let Some(len) = be_i32(self.shp, at + 4) else {
            return Next::Cut(k, at);
        };
        let Ok(len) = usize::try_from(len) else {
            return Next::Cut(k, at);
        };
        let Some(content) = self.shp.get(at + 8..at + 8 + len * 2) else {
            return Next::Cut(k, at);
        };
        self.pos = at + 8 + len * 2;
        Next::Record(k, content)
    }
}

/// Reads a layer: its shapes, each paired with its attribute record.
pub(crate) fn read(layer: &Layer<'_>, cfg: &PreprocessingConfig) -> Result<Read> {
    let shp = layer.shp.unwrap_or_default();
    let name = layer.name.unwrap_or("layer.shp");
    let base = name.rsplit(['/', '\\']).next().unwrap_or(name);
    if !sniff(shp) {
        return Err(EngineError::InvalidMedia(format!(
            "{base} is not a Shapefile: it does not open with file code 9994 and version 1000 ({} bytes read)",
            shp.len()
        )));
    }
    if is_index(shp) {
        return Err(EngineError::InvalidMedia(format!(
            "{base} is a Shapefile index (.shx); read the .shp with it (a ZIP or folder of the layer's files)"
        )));
    }
    let layer_type = le_i32(shp, 32).unwrap_or(0);
    let mut warnings: Vec<String> = Vec::new();
    let mut notes: Vec<String> = Vec::new();
    let geographic = match layer.prj.and_then(crs) {
        Some((crs_name, geographic)) => {
            info!(layer = base, crs = %crs_name, geographic, "shapefile coordinate system");
            notes.push(format!(
                "{base}: coordinate system {crs_name} (from its .prj)"
            ));
            geographic
        }
        None => true,
    };
    let mut table = match layer.dbf {
        Some(d) => {
            let dbf_name = format!("{}.dbf", base.rsplit_once('.').map_or(base, |(s, _)| s));
            match Table::open(d, &dbf_name, layer.cpg, layer.memo, cfg) {
                Ok(t) => Some(t),
                Err(e) => {
                    warnings.push(format!(
                        "{base}: attribute table not read ({e}); shapes read without attributes"
                    ));
                    None
                }
            }
        }
        None => None,
    };
    let index = layer.shx.filter(|x| sniff(x));
    if layer.shx.is_some() && index.is_none() {
        warnings.push(format!(
            "{base}: its .shx index is damaged; records read in file order"
        ));
    }
    if layer.shx.is_none() {
        warnings.push(format!(
            "{base}: no .shx index beside it; records read in file order"
        ));
    }

    // Columns: the attribute table's, then the geometry's.
    let mut cols: Vec<Column> = table.as_ref().map(|t| t.columns()).unwrap_or_default();
    let n_attrs = cols.len();
    let geo = |n: &str| Column {
        name: n.to_string(),
        plain: true,
        ..Column::default()
    };
    let fam = family(layer_type);
    let (xn, yn) = if geographic {
        ("lon", "lat")
    } else {
        ("x", "y")
    };
    let mut geo_cols = vec!["geometry_type"];
    match fam {
        Family::Point => {
            geo_cols.extend([xn, yn]);
            if has_z(layer_type) {
                geo_cols.push("z");
            }
            if has_z(layer_type) || has_m(layer_type) {
                geo_cols.push("m");
            }
        }
        Family::Other => geo_cols.extend(["bbox", "vertices"]),
    }
    // A geometry column named like an attribute field gets a suffix, as headers do.
    for g in &geo_cols {
        let mut n = g.to_string();
        let mut i = 2;
        while cols.iter().any(|c| c.name.eq_ignore_ascii_case(&n)) {
            n = format!("{g}_{i}");
            i += 1;
        }
        cols.push(geo(&n));
    }
    let mut rows = Rows::named(
        "Shapefile",
        cols.iter().map(|c| c.name.clone()).collect(),
        false,
        cfg,
    );

    let mut recs = Records {
        shp,
        index,
        pos: 100,
        k: 0,
        end: shp.len(),
    };
    let mut pending: Option<(u32, Vec<V>)> = None;
    let mut dbf_done = table.is_none();
    let (mut read, mut bad, mut no_attrs, mut deleted) = (0usize, 0usize, 0usize, 0usize);
    let mut full = false;
    let mut values: Vec<V> = Vec::with_capacity(cols.len());
    let mut cut: Option<(u32, usize)> = None;
    loop {
        let (k, content) = match recs.next() {
            Next::Record(k, c) => (k, c),
            Next::End => break,
            Next::Cut(k, at) => {
                cut = Some((k, at));
                break;
            }
        };
        // The attribute record of shape `k`: a deleted one removes the shape.
        let mut attrs: Option<Vec<V>> = None;
        if let Some(t) = table.as_mut() {
            while !dbf_done && pending.as_ref().is_none_or(|(n, _)| *n < k) {
                pending = t.next_record();
                if pending.is_none() {
                    dbf_done = true;
                }
            }
            match &pending {
                Some((n, _)) if *n == k => attrs = pending.take().map(|(_, a)| a),
                Some(_) => {
                    deleted += 1;
                    continue;
                }
                None => no_attrs += 1,
            }
        }
        let g = match shape(content) {
            Ok(g) => g,
            Err(e) => {
                bad += 1;
                debug!(layer = base, record = k, error = %e, "shape not read");
                if bad <= 3 {
                    warnings.push(format!("{base}: record {k} not read ({e})"));
                }
                continue;
            }
        };
        read += 1;
        if full {
            rows.skip(1);
            continue;
        }
        values.clear();
        match attrs {
            Some(a) => values.extend(a),
            None => values.extend(std::iter::repeat_n(V::Null, n_attrs)),
        }
        let g = g.unwrap_or_default();
        values.push(if g.kind.is_empty() {
            V::Null
        } else {
            V::Str(g.kind.to_string())
        });
        match fam {
            Family::Point => {
                let (x, y) = g
                    .point
                    .map_or((V::Null, V::Null), |(x, y)| (super::num(x), super::num(y)));
                values.extend([x, y]);
                if has_z(layer_type) {
                    values.push(g.z.map_or(V::Null, super::num));
                }
                if has_z(layer_type) || has_m(layer_type) {
                    values.push(g.m.map_or(V::Null, super::num));
                }
            }
            Family::Other => {
                values.push(g.bbox.map_or(V::Null, |b| {
                    V::Str(format!(
                        "[{},{},{},{}]",
                        num_text(round6(b[0])),
                        num_text(round6(b[1])),
                        num_text(round6(b[2])),
                        num_text(round6(b[3]))
                    ))
                }));
                values.push(if g.kind.is_empty() {
                    V::Null
                } else {
                    V::Int(g.vertices as i64)
                });
            }
        }
        full = !rows.push_record(&values, k);
    }
    if let Some((k, at)) = cut {
        warn!(layer = base, record = k, at, read, "shapefile cut off");
        warnings.push(format!(
            "{base} is cut off at record {k} (byte {at}); the {read} complete shapes before it were read"
        ));
    }
    if bad > 3 {
        warnings.push(format!("{base}: {bad} records not read in all"));
    }
    match &mut table {
        None if layer.dbf.is_none() => {
            warnings.push(format!(
                "{base}: no .dbf attribute table beside it; its {read} shapes were read without attributes"
            ));
        }
        None => {}
        Some(t) => {
            if no_attrs > 0 {
                warnings.push(format!(
                    "{base}: {no_attrs} shapes have no attribute record in the .dbf (it holds fewer records than the .shp)"
                ));
            }
            if deleted > 0 {
                debug!(
                    layer = base,
                    deleted, "shapes of deleted attribute records left out"
                );
            }
            let mut extra = 0usize;
            if !dbf_done {
                extra += pending.is_some() as usize;
                while t.next_record().is_some() {
                    extra += 1;
                }
            }
            if extra > 0 {
                warnings.push(format!(
                    "{base}: the .dbf holds {extra} attribute records with no shape; they were not read"
                ));
            }
            warnings.extend(t.finish_warnings(read));
        }
    }
    rows.warnings.extend(warnings);
    let encoding = table.as_ref().and_then(|t| t.decision);
    Ok(Read {
        rows,
        columns: Columns {
            format: "Shapefile",
            cols,
        },
        encoding,
        records: read,
        notes,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prj_names_its_system() {
        let wgs = br#"GEOGCS["GCS_WGS_1984",DATUM["D_WGS_1984",SPHEROID["WGS_1984",6378137,298.257223563]],PRIMEM["Greenwich",0],UNIT["Degree",0.0174532925199433]]"#;
        assert_eq!(crs(wgs), Some(("GCS_WGS_1984".to_string(), true)));
        let utm = br#"PROJCS["Korea_2000_Korea_Central_Belt_2010",GEOGCS["GCS_Korea_2000"]]"#;
        assert_eq!(
            crs(utm),
            Some(("Korea_2000_Korea_Central_Belt_2010".to_string(), false))
        );
    }
}
