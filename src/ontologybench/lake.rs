//! Reads the files of one OntologyBench data-lake unit into column-major tables.
//!
//! The lake is masked: no keys, no descriptions, just raw files. Every reader here records
//! how the file has to be read (`parse` options in the EOB vocabulary: `skiprows`, `nrows`,
//! `thousands`, `delimiter`) so the scorer's verifier loads exactly the rows we profiled.

use serde_json::{json, Map, Value};
use std::path::{Path, PathBuf};
use tracing::{info, warn};

use crate::error::{EngineError, Result};
use crate::pipeline::grounded_v2::structured;

/// Rows profiled per table. Keys and joins are inferred on this prefix; the EOB note says so.
pub const MAX_ROWS: usize = 200_000;
/// Files larger than this are listed as skipped instead of being read into memory.
pub const MAX_TEXT_BYTES: u64 = 256 * 1024 * 1024;

/// Physical type a reader already knows (Parquet logical types). CSV columns have none.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TypeHint {
    Boolean,
    Integer,
    Decimal,
    Date,
    DateTime,
    String,
}

#[derive(Debug, Clone)]
pub struct RawTable {
    /// Path relative to the unit directory, with `/` separators.
    pub rel_path: String,
    /// EOB `source_kind`: `csv`, `json`, `parquet`.
    pub source_kind: &'static str,
    pub columns: Vec<String>,
    /// Column-major values; `None` is a null cell.
    pub values: Vec<Vec<Option<String>>>,
    pub type_hints: Vec<Option<TypeHint>>,
    /// EOB `parse` options needed to reproduce this table (empty when defaults work).
    pub parse: Map<String, Value>,
    /// Rows read (at most [`MAX_ROWS`]).
    pub rows: usize,
    /// True when the file has more rows than were profiled.
    pub truncated: bool,
}

#[derive(Debug, Clone)]
pub struct Skipped {
    pub rel_path: String,
    pub reason: String,
}

/// Reads every supported file under `dir`, sorted by path. Hidden files are ignored.
pub fn scan_unit(dir: &Path) -> Result<(Vec<RawTable>, Vec<Skipped>)> {
    if !dir.is_dir() {
        return Err(EngineError::NotFound(format!(
            "lake unit directory {} does not exist",
            dir.display()
        )));
    }
    let mut files = Vec::new();
    walk(dir, &mut files)?;
    files.sort();
    let mut tables = Vec::new();
    let mut skipped = Vec::new();
    for path in files {
        let rel = rel_path(dir, &path);
        match read_file(&path, &rel) {
            Ok(Some(t)) => {
                info!(file = %rel, kind = t.source_kind, columns = t.columns.len(), rows = t.rows, "lake file read");
                tables.push(t);
            }
            Ok(None) => {
                info!(file = %rel, "lake file skipped: unsupported format");
                skipped.push(Skipped {
                    rel_path: rel,
                    reason: "unsupported format".into(),
                });
            }
            Err(e) => {
                warn!(file = %rel, error = %e, "lake file skipped: unreadable");
                skipped.push(Skipped {
                    rel_path: rel,
                    reason: e.to_string(),
                });
            }
        }
    }
    Ok((tables, skipped))
}

fn walk(dir: &Path, out: &mut Vec<PathBuf>) -> Result<()> {
    let rd = std::fs::read_dir(dir)
        .map_err(|e| EngineError::Internal(format!("cannot list {}: {e}", dir.display())))?;
    for entry in rd.flatten() {
        let p = entry.path();
        if p.file_name()
            .and_then(|n| n.to_str())
            .is_some_and(|n| n.starts_with('.'))
        {
            continue;
        }
        if p.is_dir() {
            walk(&p, out)?;
        } else if p.is_file() {
            out.push(p);
        }
    }
    Ok(())
}

fn rel_path(root: &Path, p: &Path) -> String {
    p.strip_prefix(root)
        .unwrap_or(p)
        .components()
        .map(|c| c.as_os_str().to_string_lossy().into_owned())
        .collect::<Vec<_>>()
        .join("/")
}

/// Reads one file by its extension. `Ok(None)` for formats this adapter does not read.
pub fn read_file(path: &Path, rel: &str) -> Result<Option<RawTable>> {
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .map(|e| e.to_ascii_lowercase())
        .unwrap_or_default();
    match ext.as_str() {
        "parquet" => read_parquet(path, rel).map(Some),
        "csv" | "tsv" | "tab" | "json" | "jsonl" | "ndjson" => {
            let size = std::fs::metadata(path).map(|m| m.len()).unwrap_or(0);
            if size > MAX_TEXT_BYTES {
                return Err(EngineError::PayloadTooLarge(format!(
                    "{rel} is {size} bytes, above the {MAX_TEXT_BYTES}-byte profiling limit"
                )));
            }
            let bytes = std::fs::read(path)
                .map_err(|e| EngineError::Internal(format!("cannot read {rel}: {e}")))?;
            let (text, encoding) = decode_lake_text(&bytes).ok_or_else(|| {
                EngineError::InvalidMedia(format!("{rel} is not text in a known encoding"))
            })?;
            let delim = if matches!(ext.as_str(), "tsv" | "tab") {
                Some('\t')
            } else {
                None
            };
            let mut table = if ext.starts_with("json") || ext == "ndjson" {
                read_json(&text, rel, ext != "json")
            } else {
                read_delimited(&text, rel, delim)
            };
            if let (Some(t), Some(enc)) = (table.as_mut(), encoding) {
                t.parse.insert("encoding".into(), json!(enc));
            }
            Ok(table)
        }
        _ => Ok(None),
    }
}

/// Decodes a lake file and names the Python codec the scorer must use to read it the same
/// way (`None` for UTF-8). The encoding is the engine's own choice ([`oa_charset`]:
/// BOM, declared charset or the most plausible legacy encoding), so the lake and the
/// engine never read one file two ways.
pub fn decode_lake_text(bytes: &[u8]) -> Option<(String, Option<&'static str>)> {
    let d = oa_charset::decode(bytes, None, None)?;
    let codec = d.decision.map(python_codec);
    Some((d.text.into_owned(), codec))
}

/// The Python codec that reads bytes as `d.encoding` did (encoding_rs's EUC-KR is
/// CP949, its Shift_JIS is CP932, its GBK reads GB18030, its Big5 is Big5-HKSCS).
fn python_codec(d: oa_charset::Decision) -> &'static str {
    let bom = d.method == oa_charset::Method::Bom;
    match d.name() {
        "UTF-16LE" if bom => "utf-16",
        "UTF-16LE" => "utf-16-le",
        "UTF-16BE" => "utf-16-be",
        "EUC-KR" => "cp949",
        "Shift_JIS" => "cp932",
        "GBK" | "gb18030" => "gb18030",
        "Big5" => "big5hkscs",
        "EUC-JP" => "euc_jp",
        "KOI8-R" => "koi8_r",
        "KOI8-U" => "koi8_u",
        "windows-874" => "cp874",
        "windows-1250" => "cp1250",
        "windows-1251" => "cp1251",
        "windows-1252" => "cp1252",
        "windows-1253" => "cp1253",
        "windows-1254" => "cp1254",
        "windows-1255" => "cp1255",
        "windows-1256" => "cp1256",
        "windows-1257" => "cp1257",
        "windows-1258" => "cp1258",
        "ISO-8859-2" => "iso8859_2",
        "IBM866" => "cp866",
        "macintosh" => "mac_roman",
        _ => "utf-8",
    }
}

// ---------------------------------------------------------------------------
// Delimited text
// ---------------------------------------------------------------------------

/// One CSV record and the 0-based physical line it starts on.
struct Record {
    line: usize,
    cells: Vec<String>,
}

fn guess_delimiter(text: &str) -> char {
    let mut best = (',', 0usize);
    for d in [',', ';', '\t', '|'] {
        let counts: Vec<usize> = text
            .lines()
            .filter(|l| !l.trim().is_empty())
            .take(30)
            .map(|l| l.matches(d).count())
            .collect();
        // The delimiter that appears most often on the most common line shape wins.
        let mut freq: std::collections::BTreeMap<usize, usize> = Default::default();
        for c in counts.iter().filter(|c| **c > 0) {
            *freq.entry(*c).or_default() += 1;
        }
        let score = freq.values().max().copied().unwrap_or(0);
        if score > best.1 {
            best = (d, score);
        }
    }
    best.0
}

/// RFC 4180 records with quotes, embedded newlines and the start line of each record.
/// Lines with no characters at all are skipped, as pandas and DuckDB do.
fn records(text: &str, delim: char) -> Vec<Record> {
    let mut out = Vec::new();
    let mut cells: Vec<String> = Vec::new();
    let mut field = String::new();
    let mut in_q = false;
    let mut line = 0usize;
    let mut start_line = 0usize;
    let mut row_started = false;
    let mut chars = text.chars().peekable();
    while let Some(c) = chars.next() {
        if in_q {
            if c == '"' {
                if chars.peek() == Some(&'"') {
                    field.push('"');
                    chars.next();
                } else {
                    in_q = false;
                }
            } else {
                if c == '\n' {
                    line += 1;
                }
                field.push(c);
            }
            continue;
        }
        match c {
            '"' => {
                if !row_started {
                    start_line = line;
                    row_started = true;
                }
                in_q = true;
            }
            '\r' | '\n' => {
                if c == '\r' && chars.peek() == Some(&'\n') {
                    chars.next();
                }
                if row_started {
                    cells.push(std::mem::take(&mut field));
                    out.push(Record {
                        line: start_line,
                        cells: std::mem::take(&mut cells),
                    });
                    row_started = false;
                }
                line += 1;
            }
            _ => {
                if !row_started {
                    start_line = line;
                    row_started = true;
                }
                if c == delim {
                    cells.push(std::mem::take(&mut field));
                } else {
                    field.push(c);
                }
            }
        }
    }
    if row_started {
        cells.push(field);
        out.push(Record {
            line: start_line,
            cells,
        });
    }
    out
}

fn non_empty(r: &Record) -> usize {
    r.cells.iter().filter(|c| !c.trim().is_empty()).count()
}

/// Finds the header row and the data block of a (possibly decorated) CSV export:
/// title rows above the header and footnotes below the data are cut off and recorded
/// as `skiprows` / `nrows`.
pub fn read_delimited(text: &str, rel: &str, delim: Option<char>) -> Option<RawTable> {
    let delim = delim.unwrap_or_else(|| guess_delimiter(text));
    let recs = records(text, delim);
    if recs.is_empty() {
        return None;
    }
    // Width = the most common record width among records with at least two filled cells.
    let mut freq: std::collections::BTreeMap<usize, usize> = Default::default();
    for r in &recs {
        if non_empty(r) >= 2.min(r.cells.len()) {
            *freq.entry(r.cells.len()).or_default() += 1;
        }
    }
    let width = freq
        .iter()
        .max_by_key(|(w, n)| (**n, **w))
        .map(|(w, _)| *w)?;
    // An index column exported by pandas leaves its header cell empty.
    let allowed_empty = (width / 5).max(usize::from(width >= 3));
    let header_idx = recs
        .iter()
        .position(|r| r.cells.len() == width && non_empty(r) + allowed_empty >= width)?;
    let header = &recs[header_idx];
    let min_filled = if width == 1 { 1 } else { 2 };
    let last = recs
        .iter()
        .rposition(|r| non_empty(r) >= min_filled)
        .unwrap_or(header_idx);
    let data = &recs[header_idx + 1..=last.max(header_idx)];
    let trailing_cut = last + 1 < recs.len();

    let mut columns = Vec::with_capacity(width);
    let mut seen: std::collections::HashMap<String, usize> = Default::default();
    for (i, h) in header.cells.iter().enumerate() {
        let base = if h.trim().is_empty() {
            format!("Unnamed: {i}")
        } else {
            h.trim().to_string()
        };
        // pandas mangles duplicate headers as `X.1`, `X.2`.
        let n = seen.entry(base.clone()).or_insert(0);
        let name = if *n == 0 {
            base.clone()
        } else {
            format!("{base}.{n}")
        };
        *n += 1;
        columns.push(name);
    }
    let rows = data.len().min(MAX_ROWS);
    let mut values = vec![Vec::with_capacity(rows); width];
    for r in data.iter().take(rows) {
        for (i, col) in values.iter_mut().enumerate() {
            let v = r.cells.get(i).map(|s| s.trim()).unwrap_or("");
            // Sentinels such as `N/A` stay as text: the profiler declares them as na_values.
            col.push((!v.is_empty()).then(|| v.to_string()));
        }
    }
    let mut parse = Map::new();
    if delim != ',' {
        parse.insert("delimiter".into(), json!(delim.to_string()));
    }
    if header.line > 0 {
        parse.insert("skiprows".into(), json!(header.line));
    }
    if trailing_cut {
        parse.insert("nrows".into(), json!(data.len()));
    }
    // Thousands separators: strip them so the profile sees numbers, and tell the reader.
    let mut thousands = false;
    for col in values.iter_mut() {
        if is_thousands_column(col) {
            thousands = true;
            for v in col.iter_mut().flatten() {
                v.retain(|c| c != ',');
            }
        }
    }
    if thousands {
        parse.insert("thousands".into(), json!(","));
    }
    if values.iter().any(|c| c.iter().any(Option::is_none)) {
        parse.insert("na_values".into(), json!([""]));
    }
    Some(RawTable {
        rel_path: rel.to_string(),
        source_kind: "csv",
        type_hints: vec![None; width],
        columns,
        values,
        parse,
        rows,
        truncated: data.len() > rows,
    })
}

fn is_thousands_column(col: &[Option<String>]) -> bool {
    let mut grouped = false;
    for v in col.iter().flatten() {
        let s = v.strip_prefix('-').unwrap_or(v);
        let (int, frac) = s.split_once('.').unwrap_or((s, ""));
        if !frac.chars().all(|c| c.is_ascii_digit()) || int.is_empty() {
            return false;
        }
        let groups: Vec<&str> = int.split(',').collect();
        if groups.len() > 1 {
            if groups[0].is_empty()
                || groups[0].len() > 3
                || groups[1..].iter().any(|g| g.len() != 3)
            {
                return false;
            }
            grouped = true;
        }
        if !groups.iter().all(|g| g.chars().all(|c| c.is_ascii_digit())) {
            return false;
        }
    }
    grouped
}

// ---------------------------------------------------------------------------
// JSON / JSONL (the engine's structured parser)
// ---------------------------------------------------------------------------

fn read_json(text: &str, rel: &str, lines: bool) -> Option<RawTable> {
    let parsed = if lines {
        structured::parse_jsonl(text).or_else(|| structured::parse_json(text))
    } else {
        structured::parse_json(text).or_else(|| structured::parse_jsonl(text))
    }?;
    // The biggest table is the record array; smaller ones are nested side lists.
    let table = parsed.tables.into_iter().max_by_key(|t| t.rows.len())?;
    let width = table.headers.len();
    let rows = table.rows.len().min(MAX_ROWS);
    let mut values = vec![Vec::with_capacity(rows); width];
    for r in table.rows.iter().take(rows) {
        for (i, col) in values.iter_mut().enumerate() {
            col.push(
                r.get(i)
                    .cloned()
                    .flatten()
                    .map(|c| c.value)
                    .filter(|v| !v.is_empty()),
            );
        }
    }
    Some(RawTable {
        rel_path: rel.to_string(),
        source_kind: "json",
        type_hints: vec![None; width],
        columns: table.headers,
        values,
        parse: Map::new(),
        rows,
        truncated: table.rows.len() > rows,
    })
}

// ---------------------------------------------------------------------------
// Parquet
// ---------------------------------------------------------------------------

fn read_parquet(path: &Path, rel: &str) -> Result<RawTable> {
    use parquet::basic::{ConvertedType, LogicalType, Type as Physical};
    use parquet::file::reader::{FileReader, SerializedFileReader};

    let file = std::fs::File::open(path)
        .map_err(|e| EngineError::Internal(format!("cannot open {rel}: {e}")))?;
    let reader = SerializedFileReader::new(file)
        .map_err(|e| EngineError::InvalidMedia(format!("{rel} is not Parquet: {e}")))?;
    let meta = reader.metadata().file_metadata();
    let total = usize::try_from(meta.num_rows()).unwrap_or(0);
    let schema = meta.schema_descr();
    let root = schema.root_schema();
    let mut columns = Vec::new();
    let mut type_hints = Vec::new();
    for f in root.get_fields() {
        columns.push(f.name().to_string());
        let hint = if f.is_primitive() {
            let info = f.get_basic_info();
            match (
                info.logical_type_ref(),
                info.converted_type(),
                f.get_physical_type(),
            ) {
                (Some(LogicalType::Date), _, _) | (_, ConvertedType::DATE, _) => {
                    Some(TypeHint::Date)
                }
                (Some(LogicalType::Timestamp { .. }), _, _)
                | (_, ConvertedType::TIMESTAMP_MILLIS | ConvertedType::TIMESTAMP_MICROS, _)
                | (_, _, Physical::INT96) => Some(TypeHint::DateTime),
                (Some(LogicalType::Decimal { .. }), _, _) | (_, ConvertedType::DECIMAL, _) => {
                    Some(TypeHint::Decimal)
                }
                (Some(LogicalType::String), _, _) | (_, ConvertedType::UTF8, _) => {
                    Some(TypeHint::String)
                }
                (_, _, Physical::BOOLEAN) => Some(TypeHint::Boolean),
                (_, _, Physical::INT32 | Physical::INT64) => Some(TypeHint::Integer),
                (_, _, Physical::FLOAT | Physical::DOUBLE) => Some(TypeHint::Decimal),
                (_, _, Physical::BYTE_ARRAY) => Some(TypeHint::String),
                _ => None,
            }
        } else {
            None
        };
        type_hints.push(hint);
    }
    let width = columns.len();
    let rows = total.min(MAX_ROWS);
    let mut values: Vec<Vec<Option<String>>> = vec![Vec::with_capacity(rows); width];
    let iter = reader
        .get_row_iter(None)
        .map_err(|e| EngineError::InvalidMedia(format!("cannot read rows of {rel}: {e}")))?;
    for row in iter.take(rows) {
        let row = row.map_err(|e| EngineError::InvalidMedia(format!("bad row in {rel}: {e}")))?;
        for (i, (_, field)) in row.get_column_iter().enumerate() {
            if let Some(col) = values.get_mut(i) {
                col.push(field_text(field));
            }
        }
    }
    let read = values.first().map_or(0, Vec::len);
    Ok(RawTable {
        rel_path: rel.to_string(),
        source_kind: "parquet",
        columns,
        values,
        type_hints,
        parse: Map::new(),
        rows: read,
        truncated: total > read,
    })
}

pub(crate) fn field_text(f: &parquet::record::Field) -> Option<String> {
    use parquet::record::Field;
    let epoch = chrono::DateTime::UNIX_EPOCH;
    Some(match f {
        Field::Null => return None,
        Field::Bool(b) => b.to_string(),
        Field::Byte(v) => v.to_string(),
        Field::Short(v) => v.to_string(),
        Field::Int(v) => v.to_string(),
        Field::Long(v) => v.to_string(),
        Field::UByte(v) => v.to_string(),
        Field::UShort(v) => v.to_string(),
        Field::UInt(v) => v.to_string(),
        Field::ULong(v) => v.to_string(),
        Field::Float(v) if v.is_nan() => return None,
        Field::Double(v) if v.is_nan() => return None,
        Field::Float(v) => v.to_string(),
        Field::Double(v) => v.to_string(),
        Field::Str(s) => s.clone(),
        Field::Date(d) => (epoch + chrono::Duration::days(i64::from(*d)))
            .date_naive()
            .to_string(),
        Field::TimestampMillis(ms) => (epoch + chrono::Duration::milliseconds(*ms))
            .naive_utc()
            .to_string(),
        Field::TimestampMicros(us) => (epoch + chrono::Duration::microseconds(*us))
            .naive_utc()
            .to_string(),
        Field::Decimal(d) => {
            match crate::preprocess::columnar::decimal_from_be(d.data(), d.scale()) {
                crate::preprocess::columnar::V::Num(n) => n,
                _ => other_text(f),
            }
        }
        Field::Bytes(b) => match std::str::from_utf8(b.data()) {
            Ok(s) => s.to_string(),
            Err(_) => {
                use base64::Engine as _;
                base64::engine::general_purpose::STANDARD.encode(b.data())
            }
        },
        // Structs, lists and maps as JSON, not Rust's display form.
        Field::Group(_) | Field::ListInternal(_) | Field::MapInternal(_) => {
            f.to_json_value().to_string()
        }
        _ => other_text(f),
    })
}

fn other_text(f: &parquet::record::Field) -> String {
    match f.to_json_value() {
        serde_json::Value::String(s) => s,
        v => v.to_string(),
    }
}
