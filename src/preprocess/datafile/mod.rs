//! Statistics and GIS files read without a model: dBase tables (`.dbf`, dBase III/IV and
//! FoxPro), ESRI Shapefiles (`.shp` with its `.shx`, `.dbf`, `.prj` and `.cpg`), SPSS
//! system files (`.sav`, plain or bytecode-compressed, and `.zsav`) and Stata datasets
//! (`.dta`, formats 114, 115, 117, 118 and 119).
//!
//! Each file is a flat table, so its rows are written as CSV (see
//! [`super::columnar::Rows`]) and read by [`crate::schema::table_induce`] like any other
//! table: foreign keys, dates and units work the same. What the file says about its
//! columns rides along as [`Columns`]: a variable label becomes the induced property's
//! `description`, value labels its `enum_values`, and a coded cell (`1`) is read as its
//! label (`Male`) while its evidence keeps the code as written. Every fact cites the
//! file, the source record number as its `line` and the field as its `pointer`.
//!
//! Input is untrusted: no declared record count or length reserves memory before the
//! bytes behind it are checked, and a file cut short keeps its complete records with a
//! warning naming the record where it breaks.

pub mod dbf;
pub mod dta;
pub mod sav;
pub mod shp;

use std::sync::Arc;
use std::time::Instant;

use tracing::{info, warn};

use crate::config::PreprocessingConfig;
use crate::error::{EngineError, Result};
use crate::preprocess::columnar::{Rows, V};
use crate::preprocess::LocatedInput;

pub const DBF_MIME: &str = "application/x-dbf";
pub const SHP_MIME: &str = "application/vnd.shp";
pub const SAV_MIME: &str = "application/x-spss-sav";
pub const DTA_MIME: &str = "application/x-stata-dta";

/// Sidecar extensions of a Shapefile layer besides `.shp` (attribute table, index,
/// projection, code page, and the dBase memo files).
pub const LAYER_SIDECARS: &[&str] = &["shx", "dbf", "prj", "cpg", "dbt", "fpt"];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    Dbf,
    Shapefile,
    Sav,
    Dta,
}

impl Kind {
    pub fn name(self) -> &'static str {
        match self {
            Kind::Dbf => "dBase",
            Kind::Shapefile => "Shapefile",
            Kind::Sav => "SPSS",
            Kind::Dta => "Stata",
        }
    }

    pub fn mime(self) -> &'static str {
        match self {
            Kind::Dbf => DBF_MIME,
            Kind::Shapefile => SHP_MIME,
            Kind::Sav => SAV_MIME,
            Kind::Dta => DTA_MIME,
        }
    }

    /// The kind a MIME type names, aliases included (`application/dbase`,
    /// `application/x-spss-sav`, `application/x-stata`, `application/x-esri-shape`).
    pub fn from_mime(mime: &str) -> Option<Kind> {
        let base = mime
            .split(';')
            .next()
            .unwrap_or("")
            .trim()
            .to_ascii_lowercase();
        Some(match base.as_str() {
            DBF_MIME
            | "application/dbf"
            | "application/dbase"
            | "application/x-dbase"
            | "application/vnd.dbf" => Kind::Dbf,
            SHP_MIME
            | "application/x-shapefile"
            | "application/x-esri-shape"
            | "application/x-shp" => Kind::Shapefile,
            SAV_MIME | "application/x-spss" | "application/spss" | "application/x-spss-zsav" => {
                Kind::Sav
            }
            DTA_MIME | "application/x-stata" | "application/stata" | "application/x-dta" => {
                Kind::Dta
            }
            _ => return None,
        })
    }
}

/// True for the MIME types of the files this module reads.
pub fn is_datafile_mime(mime: &str) -> bool {
    Kind::from_mime(mime).is_some()
}

/// The format the bytes say: SPSS (`$FL2`, `$FL3`), Stata (`<stata_dta>` or a 114/115
/// header), a Shapefile main file or index (file code 9994, version 1000), or a dBase
/// table whose header and field descriptors check out (dBase has no magic bytes).
pub fn sniff(data: &[u8]) -> Option<Kind> {
    if data.starts_with(b"$FL2") || data.starts_with(b"$FL3") {
        return Some(Kind::Sav);
    }
    if dta::sniff(data) {
        return Some(Kind::Dta);
    }
    if shp::sniff(data) {
        return Some(Kind::Shapefile);
    }
    if dbf::sniff(data) {
        return Some(Kind::Dbf);
    }
    None
}

// ---------------------------------------------------------------------------------------
// Column metadata
// ---------------------------------------------------------------------------------------

/// What a file says about one column.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Column {
    /// The column's header in the CSV text.
    pub name: String,
    /// The variable label (`Respondent sex`).
    pub label: Option<String>,
    /// Value labels in file order: the code as the CSV cell writes it, and its label.
    pub values: Vec<(String, String)>,
    /// A column the file computes rather than states (a shape's type, bbox or point):
    /// never split into list values, nor made an entity type of its own.
    pub plain: bool,
}

impl Column {
    /// The label of a coded cell, when the column has one for it.
    pub fn label_of(&self, code: &str) -> Option<&str> {
        let code = code.trim();
        self.values
            .iter()
            .find(|(c, _)| c == code)
            .map(|(_, l)| l.as_str())
    }

    /// The labels, in file order and without repeats: the column's `enum_values`.
    pub fn enum_values(&self) -> Vec<String> {
        let mut out: Vec<String> = Vec::new();
        for (_, l) in &self.values {
            if !out.contains(l) {
                out.push(l.clone());
            }
        }
        out
    }
}

/// The columns of one table read from a statistics or GIS file.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Columns {
    /// `dBase`, `SPSS`, `Stata` or `Shapefile`.
    pub format: &'static str,
    pub cols: Vec<Column>,
}

impl Columns {
    /// The column with this header.
    pub fn get(&self, header: &str) -> Option<&Column> {
        let h = header.trim();
        self.cols.iter().find(|c| c.name == h)
    }

    /// A cell's value as read: its label when the column has one, else the cell.
    pub fn read<'a>(&'a self, header: &str, cell: &'a str) -> &'a str {
        self.get(header)
            .and_then(|c| c.label_of(cell))
            .unwrap_or(cell)
    }

    /// True when no column has a label, value labels or a computed value.
    pub fn is_empty(&self) -> bool {
        self.cols
            .iter()
            .all(|c| c.label.is_none() && c.values.is_empty() && !c.plain)
    }
}

// ---------------------------------------------------------------------------------------
// Shared reading
// ---------------------------------------------------------------------------------------

/// Text of a number as a CSV cell and a value-label code: integers without a fraction
/// (`1`, not `1.0`), others in the shortest form that reads back the same.
pub fn num_text(v: f64) -> String {
    if v.fract() == 0.0 && v.abs() < 1e15 {
        format!("{}", v as i64)
    } else {
        format!("{v}")
    }
}

/// A number cell, or null for NaN and infinity.
pub fn num(v: f64) -> V {
    if v.is_finite() {
        V::Num(num_text(v))
    } else {
        V::Null
    }
}

/// The days from 0001-01-01 (CE day 1) to `y-m-d`, for epoch arithmetic.
fn ce_days(y: i32, m: u32, d: u32) -> i64 {
    chrono::NaiveDate::from_ymd_opt(y, m, d)
        .map(|d| chrono::Datelike::num_days_from_ce(&d) as i64)
        .unwrap_or(0)
}

/// ISO 8601 date `days` after `epoch` (y, m, d), or `None` past the calendar.
pub fn date_from(epoch: (i32, u32, u32), days: i64) -> Option<String> {
    let ce = ce_days(epoch.0, epoch.1, epoch.2).checked_add(days)?;
    chrono::NaiveDate::from_num_days_from_ce_opt(i32::try_from(ce).ok()?).map(|d| d.to_string())
}

/// ISO 8601 date and time `ms` milliseconds after `epoch` midnight, or `None` past the
/// calendar. Whole seconds are written without a fraction.
pub fn datetime_from(epoch: (i32, u32, u32), ms: i64) -> Option<String> {
    let days = ms.div_euclid(86_400_000);
    let rest = ms.rem_euclid(86_400_000);
    let date = date_from(epoch, days)?;
    let (h, m, s, f) = (
        rest / 3_600_000,
        rest / 60_000 % 60,
        rest / 1000 % 60,
        rest % 1000,
    );
    Some(if f == 0 {
        format!("{date}T{h:02}:{m:02}:{s:02}")
    } else {
        format!("{date}T{h:02}:{m:02}:{s:02}.{f:03}")
    })
}

/// The encoding a file's text is decoded with: the one the caller forces, else the one
/// the file declares, else UTF-8 when `sample` is UTF-8, else the legacy encoding that
/// reads `sample` best. The decision is kept (for `meta.source_encoding`) unless UTF-8.
pub(crate) fn pick_encoding(
    forced: Option<&'static oa_charset::Encoding>,
    declared: Option<&'static oa_charset::Encoding>,
    sample: &[u8],
) -> (&'static oa_charset::Encoding, Option<oa_charset::Decision>) {
    use oa_charset::{encoding_rs::UTF_8, Decision, Method};
    let kept = |e: &'static oa_charset::Encoding, method| {
        (e != UTF_8).then_some(Decision {
            encoding: e,
            method,
            runner_up: None,
            margin: f32::INFINITY,
        })
    };
    if let Some(e) = forced {
        return (e, kept(e, Method::Override));
    }
    if let Some(e) = declared {
        return (e, kept(e, Method::Declared));
    }
    if std::str::from_utf8(sample).is_ok() {
        return (UTF_8, None);
    }
    match oa_charset::detect_and_decode(sample) {
        Some((_, d)) => (d.encoding, Some(d)),
        None => {
            let e = oa_charset::encoding_rs::WINDOWS_1252;
            (e, kept(e, Method::Detected))
        }
    }
}

/// A file read into rows, with what it says about its columns.
pub(crate) struct Read {
    pub rows: Rows,
    pub columns: Columns,
    /// The encoding the file's text was read with, when it was not UTF-8.
    pub encoding: Option<oa_charset::Decision>,
    /// Records the file holds that were read (deleted and cut-off ones aside).
    pub records: usize,
    /// Notes for `meta.warnings` that lose nothing (a coordinate system's name).
    pub notes: Vec<String>,
}

/// The part a read file makes, with its column metadata, encoding and notes; logs the
/// format, the records, the warnings and the time taken.
pub(crate) fn finish(
    read: Read,
    kind: Kind,
    file: Option<&str>,
    started: Instant,
) -> Result<Vec<LocatedInput>> {
    let Read {
        rows,
        columns,
        encoding,
        records,
        notes,
    } = read;
    let warnings = rows.warnings.len();
    let mut part = rows.finish_part(started)?;
    if !columns.is_empty() {
        part.input.columns = Some(Arc::new(columns));
    }
    part.encoding = encoding;
    part.notes.extend(notes);
    // Every fact names the file it was read from, uploaded alone or not.
    part.file = file.filter(|f| !f.is_empty()).map(str::to_string);
    info!(
        format = kind.name(),
        file = file.unwrap_or(""),
        records,
        warnings,
        encoding = encoding.map(|d| d.name()).unwrap_or("UTF-8"),
        elapsed_ms = started.elapsed().as_millis() as u64,
        "data file read without a model"
    );
    Ok(vec![part])
}

/// A file named `name` inside a layer, by its extension, case-insensitively.
fn ext_of(name: &str) -> Option<String> {
    let base = name.rsplit(['/', '\\']).next().unwrap_or(name);
    base.rsplit_once('.').map(|(_, e)| e.to_ascii_lowercase())
}

/// The files of one Shapefile layer or one dBase table, by extension.
#[derive(Debug, Default, Clone, Copy)]
pub struct Layer<'a> {
    /// The main file's name, which facts cite (`cities.shp`, `cities.dbf`).
    pub name: Option<&'a str>,
    pub shp: Option<&'a [u8]>,
    pub shx: Option<&'a [u8]>,
    pub dbf: Option<&'a [u8]>,
    pub prj: Option<&'a [u8]>,
    pub cpg: Option<&'a [u8]>,
    /// A dBase (`.dbt`) or FoxPro (`.fpt`) memo file.
    pub memo: Option<(&'a [u8], dbf::MemoKind)>,
}

impl<'a> Layer<'a> {
    /// The layer of `files` (name and bytes) whose stem is `stem`.
    pub fn of<B: AsRef<[u8]>>(stem: &str, files: &'a [(String, B)]) -> Layer<'a> {
        let mut layer = Layer::default();
        for (name, data) in files {
            let base = name.rsplit(['/', '\\']).next().unwrap_or(name);
            let Some((s, _)) = base.rsplit_once('.') else {
                continue;
            };
            if s != stem {
                continue;
            }
            let d = data.as_ref();
            match ext_of(name).as_deref() {
                Some("shp") => {
                    layer.shp = Some(d);
                    layer.name = Some(name);
                }
                Some("shx") => layer.shx = Some(d),
                Some("dbf") => {
                    layer.dbf = Some(d);
                    layer.name.get_or_insert(name);
                }
                Some("prj") => layer.prj = Some(d),
                Some("cpg") => layer.cpg = Some(d),
                Some("dbt") => layer.memo = Some((d, dbf::MemoKind::Dbt)),
                Some("fpt") => layer.memo = Some((d, dbf::MemoKind::Fpt)),
                _ => {}
            }
        }
        layer
    }
}

/// Reads one file of a kind this module knows. A Shapefile read alone has no attribute
/// table; [`preprocess_layer`] reads it with its sidecar files.
pub fn preprocess(
    data: &[u8],
    kind: Kind,
    file: Option<&str>,
    cfg: &PreprocessingConfig,
) -> Result<Vec<LocatedInput>> {
    let layer = match kind {
        Kind::Shapefile => Layer {
            name: file,
            shp: Some(data),
            ..Layer::default()
        },
        Kind::Dbf => Layer {
            name: file,
            dbf: Some(data),
            ..Layer::default()
        },
        Kind::Sav | Kind::Dta => Layer {
            name: file,
            ..Layer::default()
        },
    };
    match kind {
        Kind::Sav => guarded(kind, data.len(), || sav::read(data, file, cfg))
            .and_then(|(r, t)| finish(r, kind, file, t)),
        Kind::Dta => guarded(kind, data.len(), || dta::read(data, file, cfg))
            .and_then(|(r, t)| finish(r, kind, file, t)),
        _ => preprocess_layer(layer, cfg),
    }
}

/// Reads a Shapefile layer (its `.shp` with whatever sidecars are there) or a dBase
/// table (its `.dbf` with a `.cpg` code page and a memo file).
pub fn preprocess_layer(layer: Layer<'_>, cfg: &PreprocessingConfig) -> Result<Vec<LocatedInput>> {
    let (kind, bytes) = match (layer.shp, layer.dbf) {
        (Some(s), _) => (Kind::Shapefile, s.len()),
        (None, Some(d)) => (Kind::Dbf, d.len()),
        (None, None) => {
            return Err(EngineError::InvalidMedia(
                "a Shapefile layer needs its .shp file (or a .dbf table)".to_string(),
            ))
        }
    };
    let (read, started) = guarded(kind, bytes, || match kind {
        Kind::Shapefile => shp::read(&layer, cfg),
        _ => dbf::read_table(&layer, cfg),
    })?;
    finish(read, kind, layer.name, started)
}

/// Runs a reader, turning a panic on damaged input into an error.
fn guarded(kind: Kind, bytes: usize, f: impl FnOnce() -> Result<Read>) -> Result<(Read, Instant)> {
    let started = Instant::now();
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)) {
        Ok(r) => r.map(|r| (r, started)),
        Err(p) => {
            let msg = p
                .downcast_ref::<String>()
                .map(String::as_str)
                .or_else(|| p.downcast_ref::<&str>().copied())
                .unwrap_or("unknown");
            warn!(
                format = kind.name(),
                bytes,
                panic = msg,
                "data file reader panicked on damaged input"
            );
            Err(EngineError::InvalidMedia(format!(
                "{} file is damaged ({bytes} bytes): {msg}",
                kind.name()
            )))
        }
    }
}

/// Takes every Shapefile layer and every dBase table with its sidecars (`.cpg`, `.dbt`,
/// `.fpt`) out of an archive's or a folder's entries, and reads each as one input: its
/// `.shp` paired with the `.dbf` of the same name, record by record. Entries of other
/// kinds stay. A layer that fails is reported in `warnings`.
pub fn take_layers<B: AsRef<[u8]>>(
    entries: &mut Vec<(String, B)>,
    cfg: &PreprocessingConfig,
    warnings: &mut Vec<String>,
) -> Vec<LocatedInput> {
    // Layers by folder and stem: every `.shp`, and every `.dbf` without one.
    let key = |name: &str| -> Option<(String, String)> {
        let (dir, base) = match name.rfind(['/', '\\']) {
            Some(i) => (&name[..i], &name[i + 1..]),
            None => ("", name),
        };
        let (stem, _) = base.rsplit_once('.')?;
        Some((dir.to_string(), stem.to_string()))
    };
    let mut mains: Vec<(String, String, String)> = Vec::new();
    for (name, _) in entries.iter() {
        let ext = ext_of(name);
        if matches!(ext.as_deref(), Some("shp") | Some("dbf")) {
            if let Some((dir, stem)) = key(name) {
                if !mains.iter().any(|(d, s, _)| *d == dir && *s == stem) {
                    mains.push((dir, stem, name.clone()));
                }
            }
        }
    }
    if mains.is_empty() {
        return Vec::new();
    }
    let has_sidecar = |dir: &str, stem: &str| {
        entries.iter().any(|(n, _)| {
            key(n).is_some_and(|(d, s)| d == dir && s == stem)
                && ext_of(n).is_some_and(|e| e == "shp" || LAYER_SIDECARS.contains(&e.as_str()))
                && ext_of(n).as_deref() != Some("dbf")
        })
    };
    // A lone `.dbf` is read on its own by the normal path, unless it has a sidecar.
    mains.retain(|(dir, stem, _)| has_sidecar(dir, stem));
    if mains.is_empty() {
        return Vec::new();
    }
    let mut taken: Vec<usize> = Vec::new();
    let mut parts = Vec::new();
    for (dir, stem, _) in &mains {
        let idx: Vec<usize> = entries
            .iter()
            .enumerate()
            .filter(|(_, (n, _))| {
                key(n).is_some_and(|(d, s)| d == *dir && s == *stem)
                    && ext_of(n).is_some_and(|e| e == "shp" || LAYER_SIDECARS.contains(&e.as_str()))
            })
            .map(|(i, _)| i)
            .collect();
        let files: Vec<(String, &[u8])> = idx
            .iter()
            .map(|&i| (entries[i].0.clone(), entries[i].1.as_ref()))
            .collect();
        let layer = Layer::of(stem, &files);
        let name = layer.name.unwrap_or(stem).to_string();
        info!(layer = %name, files = files.len(), "shapefile layer files read together");
        match preprocess_layer(layer, cfg) {
            Ok(inner) => {
                for mut p in inner {
                    if p.file.is_none() {
                        p.file = Some(name.clone());
                    }
                    parts.push(p);
                }
            }
            Err(e) => {
                warn!(layer = %name, error = %e, "layer not read");
                warnings.push(format!("{name} not read: {e}"));
            }
        }
        taken.extend(idx);
    }
    taken.sort_unstable();
    taken.dedup();
    for i in taken.into_iter().rev() {
        entries.remove(i);
    }
    parts
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn numbers_and_dates() {
        assert_eq!(num_text(1.0), "1");
        assert_eq!(num_text(-2.5), "-2.5");
        assert_eq!(date_from((1960, 1, 1), 0).as_deref(), Some("1960-01-01"));
        assert_eq!(
            date_from((1960, 1, 1), 23_131).as_deref(),
            Some("2023-05-01")
        );
        assert_eq!(
            datetime_from((1582, 10, 14), 13_879_000_000_000).as_deref(),
            Some("2022-08-04T13:46:40")
        );
    }

    #[test]
    fn mimes_and_aliases() {
        assert_eq!(Kind::from_mime("application/x-dbf"), Some(Kind::Dbf));
        assert_eq!(
            Kind::from_mime("application/x-stata-dta; x=1"),
            Some(Kind::Dta)
        );
        assert_eq!(Kind::from_mime("application/x-spss-sav"), Some(Kind::Sav));
        assert_eq!(Kind::from_mime("text/csv"), None);
    }
}
