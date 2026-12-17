//! Columnar data files read without a model: Apache Parquet, Avro object container files
//! and Arrow IPC (Feather v2 files and streams).
//!
//! Every reader turns rows into one value model ([`V`]) and hands them to [`Rows`]:
//!
//! - a file with nested columns (struct, list, map) becomes JSON Lines, one row per line,
//!   which [`crate::schema::tree_induce`] reads as a tree: structs are objects, lists are
//!   arrays, maps are objects; every fact cites its row as `line` and its place as a
//!   JSON Pointer (`/0/items/1/sku`);
//! - a flat file becomes CSV for [`crate::schema::table_induce`] (foreign keys across
//!   tables), quoted only where a value needs it, so evidence keeps the value as it is.
//!
//! Decimals keep their scale (`12.50`), dates and timestamps are ISO 8601 (with the
//! time zone when the column has one), binary that is not UTF-8 is its length and base64,
//! and NaN or infinity is null. Rows stream batch by batch (Parquet row groups, Avro
//! blocks, Arrow record batches); nothing is cut at a row count. Input is untrusted: no
//! declared length or count reserves memory before the bytes behind it are checked, and
//! a file cut short keeps its complete row groups, blocks or batches with a warning, or
//! fails with the byte offset or block where it breaks.

use std::fmt::Write as _;
use std::time::Instant;

use arrow_array::cast::AsArray;
use arrow_array::types::*;
use arrow_array::{Array, RecordBatch};
use arrow_schema::{DataType, Schema, TimeUnit};
use base64::Engine as _;
use tracing::{info, warn};

use crate::config::PreprocessingConfig;
use crate::error::{EngineError, Result};
use crate::preprocess::{text, LocatedInput};

pub use super::parquet::PARQUET_MIME;
pub const AVRO_MIME: &str = "application/vnd.apache.avro";
pub const ARROW_FILE_MIME: &str = "application/vnd.apache.arrow.file";
pub const ARROW_STREAM_MIME: &str = "application/vnd.apache.arrow.stream";

/// The MIME type a nested columnar file is read as.
const JSONL_MIME: &str = "application/x-ndjson";

/// Text written from one file, at most: the largest upload the server takes
/// ([`crate::config::LimitsConfig::async_max_bytes`]). A file that decodes past it keeps
/// the rows before it, and the result says how many were left out.
pub fn max_text_bytes() -> usize {
    crate::config::LimitsConfig::default().async_max_bytes
}

/// Deepest nesting written; deeper values become null.
const MAX_DEPTH: usize = 128;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    Parquet,
    Avro,
    ArrowFile,
    ArrowStream,
}

impl Kind {
    pub fn name(self) -> &'static str {
        match self {
            Kind::Parquet => "parquet",
            Kind::Avro => "avro",
            Kind::ArrowFile => "arrow file",
            Kind::ArrowStream => "arrow stream",
        }
    }

    pub fn mime(self) -> &'static str {
        match self {
            Kind::Parquet => PARQUET_MIME,
            Kind::Avro => AVRO_MIME,
            Kind::ArrowFile => ARROW_FILE_MIME,
            Kind::ArrowStream => ARROW_STREAM_MIME,
        }
    }

    /// The magic bytes a file of this format opens with, as written in messages.
    pub fn magic(self) -> &'static str {
        match self {
            Kind::Parquet => "PAR1",
            Kind::Avro => "Obj\\x01",
            Kind::ArrowFile => "ARROW1",
            Kind::ArrowStream => "0xFFFFFFFF continuation",
        }
    }

    pub fn from_mime(mime: &str) -> Option<Kind> {
        [
            Kind::Parquet,
            Kind::Avro,
            Kind::ArrowFile,
            Kind::ArrowStream,
        ]
        .into_iter()
        .find(|k| k.mime() == mime)
    }
}

/// True for the MIME types of columnar files.
pub fn is_columnar_mime(mime: &str) -> bool {
    Kind::from_mime(mime).is_some()
}

/// The columnar format the magic bytes say, or an error for one that cannot be read
/// (Feather v1). A Parquet file cut short (no `PAR1` at its end) is still Parquet, so its
/// reader says where it breaks.
pub fn sniff(data: &[u8]) -> Option<Result<Kind>> {
    if data.len() >= 8 && data.starts_with(b"PAR1") {
        return Some(Ok(Kind::Parquet));
    }
    if data.starts_with(b"Obj\x01") {
        return Some(Ok(Kind::Avro));
    }
    if data.starts_with(b"ARROW1") {
        return Some(Ok(Kind::ArrowFile));
    }
    if data.starts_with(b"FEA1") {
        return Some(Err(EngineError::InvalidMedia(
            "Feather v1 (FEA1) is not supported: it predates the Arrow IPC format; \
             save it again as Feather v2 (pyarrow.feather.write_feather(df, path, version=2))"
                .to_string(),
        )));
    }
    // An Arrow IPC stream opens with the continuation marker and the schema message's
    // length, padded to 8 bytes.
    if data.len() >= 8 && data[..4] == [0xFF; 4] {
        let len = i32::from_le_bytes([data[4], data[5], data[6], data[7]]);
        if len > 0 && len % 8 == 0 && len < (1 << 24) {
            return Some(Ok(Kind::ArrowStream));
        }
    }
    None
}

/// Reads a columnar file into one part: JSON Lines when it has nested columns, CSV
/// otherwise. A reader that panics on damaged input fails with an error instead.
pub fn preprocess(data: &[u8], kind: Kind, cfg: &PreprocessingConfig) -> Result<Vec<LocatedInput>> {
    let started = Instant::now();
    let read = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| match kind {
        Kind::Parquet => super::parquet::read(data, cfg),
        Kind::Avro => super::avro::read(data, cfg),
        Kind::ArrowFile => read_arrow_file(data, cfg),
        Kind::ArrowStream => read_stream_as(data, 0, Kind::ArrowStream, cfg),
    }));
    let rows = match read {
        Ok(r) => r?,
        Err(p) => {
            let msg = p
                .downcast_ref::<String>()
                .map(String::as_str)
                .or_else(|| p.downcast_ref::<&str>().copied())
                .unwrap_or("unknown");
            warn!(
                format = kind.name(),
                bytes = data.len(),
                panic = msg,
                "columnar reader panicked on damaged input"
            );
            return Err(EngineError::InvalidMedia(format!(
                "{} file is damaged ({} bytes): {msg}",
                kind.name(),
                data.len()
            )));
        }
    };
    rows.finish(started)
}

// ---------------------------------------------------------------------------------------
// Values
// ---------------------------------------------------------------------------------------

/// One value of a row.
#[derive(Debug, Clone, PartialEq)]
pub enum V {
    Null,
    Bool(bool),
    Int(i64),
    UInt(u64),
    Float(f64),
    /// An exact number as written (a decimal with its scale: `12.50`).
    Num(String),
    Str(String),
    Bytes(Vec<u8>),
    List(Vec<V>),
    Obj(Vec<(String, V)>),
}

/// `unscaled` (decimal digits, maybe negative) with `scale` digits after the point:
/// `1250, 2` -> `12.50`, `-5, 3` -> `-0.005`, `12, -2` -> `1200`.
pub fn decimal_text(unscaled: &str, scale: i32) -> String {
    let (neg, digits) = match unscaled.strip_prefix('-') {
        Some(d) => (true, d),
        None => (false, unscaled),
    };
    let mut out = String::with_capacity(digits.len() + 4);
    if neg && digits.bytes().any(|b| b != b'0') {
        out.push('-');
    }
    if scale <= 0 {
        out.push_str(digits);
        if digits != "0" {
            out.extend(std::iter::repeat_n('0', scale.unsigned_abs() as usize));
        }
        return out;
    }
    let scale = scale as usize;
    if digits.len() > scale {
        let (int, frac) = digits.split_at(digits.len() - scale);
        out.push_str(int);
        out.push('.');
        out.push_str(frac);
    } else {
        out.push_str("0.");
        out.extend(std::iter::repeat_n('0', scale - digits.len()));
        out.push_str(digits);
    }
    out
}

/// A decimal stored as big-endian two's complement bytes (Parquet, Avro).
pub fn decimal_from_be(bytes: &[u8], scale: i32) -> V {
    if bytes.is_empty() {
        return V::Num("0".to_string());
    }
    if bytes.len() > 16 {
        return V::Bytes(bytes.to_vec());
    }
    let fill = if bytes[0] & 0x80 != 0 { 0xFF } else { 0 };
    let mut buf = [fill; 16];
    buf[16 - bytes.len()..].copy_from_slice(bytes);
    V::Num(decimal_text(&i128::from_be_bytes(buf).to_string(), scale))
}

fn float(f: f64) -> V {
    if f.is_finite() {
        V::Float(f)
    } else {
        V::Null
    }
}

const EPOCH_DAYS_CE: i32 = 719_163;

pub fn date_text(days: i64) -> V {
    i32::try_from(days)
        .ok()
        .and_then(|d| d.checked_add(EPOCH_DAYS_CE))
        .and_then(chrono::NaiveDate::from_num_days_from_ce_opt)
        .map_or(V::Int(days), |d| V::Str(d.to_string()))
}

/// A UTC instant `n` units after the epoch, ISO 8601: naive (`2024-05-01T09:30:00`) when
/// `tz` is `None`, else in that zone (`+09:00` kept, a named zone written in UTC, `Z`).
pub fn timestamp_text(n: i64, unit: TimeUnit, tz: Option<&str>) -> V {
    let (secs, nanos) = match unit {
        TimeUnit::Second => (n, 0),
        TimeUnit::Millisecond => (n.div_euclid(1_000), n.rem_euclid(1_000) * 1_000_000),
        TimeUnit::Microsecond => (n.div_euclid(1_000_000), n.rem_euclid(1_000_000) * 1_000),
        TimeUnit::Nanosecond => (n.div_euclid(1_000_000_000), n.rem_euclid(1_000_000_000)),
    };
    let Some(utc) = chrono::DateTime::from_timestamp(secs, nanos as u32) else {
        return V::Int(n);
    };
    let fmt = if nanos == 0 {
        "%Y-%m-%dT%H:%M:%S"
    } else {
        "%Y-%m-%dT%H:%M:%S%.f"
    };
    let Some(tz) = tz else {
        return V::Str(utc.naive_utc().format(fmt).to_string());
    };
    if let Ok(off) = tz.parse::<chrono::FixedOffset>() {
        let local = utc.with_timezone(&off);
        return V::Str(format!("{}{}", local.naive_local().format(fmt), off));
    }
    V::Str(format!("{}Z", utc.naive_utc().format(fmt)))
}

pub fn time_text(n: i64, unit: TimeUnit) -> V {
    let per = match unit {
        TimeUnit::Second => 1,
        TimeUnit::Millisecond => 1_000,
        TimeUnit::Microsecond => 1_000_000,
        TimeUnit::Nanosecond => 1_000_000_000,
    };
    let secs = n.div_euclid(per);
    let nanos = n.rem_euclid(per) * (1_000_000_000 / per);
    match chrono::NaiveTime::from_num_seconds_from_midnight_opt(secs as u32, nanos as u32) {
        Some(t) if (0..86_400).contains(&secs) => V::Str(if nanos == 0 {
            t.format("%H:%M:%S").to_string()
        } else {
            t.format("%H:%M:%S%.f").to_string()
        }),
        _ => V::Int(n),
    }
}

/// Binary as text: the text itself when it is UTF-8 (strings written without a UTF-8
/// annotation), else its length and base64.
fn bytes_text(b: &[u8]) -> String {
    match std::str::from_utf8(b) {
        Ok(s) => s.to_string(),
        Err(_) => format!(
            "base64:{} ({} bytes)",
            base64::engine::general_purpose::STANDARD.encode(b),
            b.len()
        ),
    }
}

// ---------------------------------------------------------------------------------------
// Arrow arrays
// ---------------------------------------------------------------------------------------

/// True when a column of this type holds structs, lists or maps.
pub fn is_nested(t: &DataType) -> bool {
    match t {
        DataType::Struct(_)
        | DataType::List(_)
        | DataType::LargeList(_)
        | DataType::ListView(_)
        | DataType::LargeListView(_)
        | DataType::FixedSizeList(_, _)
        | DataType::Map(_, _) => true,
        DataType::Dictionary(_, v) => is_nested(v),
        DataType::Union(fields, _) => fields.iter().any(|(_, f)| is_nested(f.data_type())),
        DataType::RunEndEncoded(_, v) => is_nested(v.data_type()),
        _ => false,
    }
}

/// The value at row `i` of an Arrow array.
pub fn cell(a: &dyn Array, i: usize, depth: usize) -> V {
    if depth > MAX_DEPTH || i >= a.len() || a.is_null(i) {
        return V::Null;
    }
    let d = depth + 1;
    match a.data_type() {
        DataType::Null => V::Null,
        DataType::Boolean => V::Bool(a.as_boolean().value(i)),
        DataType::Int8 => V::Int(a.as_primitive::<Int8Type>().value(i).into()),
        DataType::Int16 => V::Int(a.as_primitive::<Int16Type>().value(i).into()),
        DataType::Int32 => V::Int(a.as_primitive::<Int32Type>().value(i).into()),
        DataType::Int64 => V::Int(a.as_primitive::<Int64Type>().value(i)),
        DataType::UInt8 => V::UInt(a.as_primitive::<UInt8Type>().value(i).into()),
        DataType::UInt16 => V::UInt(a.as_primitive::<UInt16Type>().value(i).into()),
        DataType::UInt32 => V::UInt(a.as_primitive::<UInt32Type>().value(i).into()),
        DataType::UInt64 => V::UInt(a.as_primitive::<UInt64Type>().value(i)),
        DataType::Float16 => float(a.as_primitive::<Float16Type>().value(i).to_f64()),
        DataType::Float32 => float(a.as_primitive::<Float32Type>().value(i).into()),
        DataType::Float64 => float(a.as_primitive::<Float64Type>().value(i)),
        DataType::Decimal32(_, s) => V::Num(decimal_text(
            &a.as_primitive::<Decimal32Type>().value(i).to_string(),
            (*s).into(),
        )),
        DataType::Decimal64(_, s) => V::Num(decimal_text(
            &a.as_primitive::<Decimal64Type>().value(i).to_string(),
            (*s).into(),
        )),
        DataType::Decimal128(_, s) => V::Num(decimal_text(
            &a.as_primitive::<Decimal128Type>().value(i).to_string(),
            (*s).into(),
        )),
        DataType::Decimal256(_, s) => V::Num(decimal_text(
            &a.as_primitive::<Decimal256Type>().value(i).to_string(),
            (*s).into(),
        )),
        DataType::Utf8 => V::Str(a.as_string::<i32>().value(i).to_string()),
        DataType::LargeUtf8 => V::Str(a.as_string::<i64>().value(i).to_string()),
        DataType::Utf8View => V::Str(a.as_string_view().value(i).to_string()),
        DataType::Binary => V::Bytes(a.as_binary::<i32>().value(i).to_vec()),
        DataType::LargeBinary => V::Bytes(a.as_binary::<i64>().value(i).to_vec()),
        DataType::BinaryView => V::Bytes(a.as_binary_view().value(i).to_vec()),
        DataType::FixedSizeBinary(_) => V::Bytes(a.as_fixed_size_binary().value(i).to_vec()),
        DataType::Date32 => date_text(a.as_primitive::<Date32Type>().value(i).into()),
        DataType::Date64 => {
            let ms = a.as_primitive::<Date64Type>().value(i);
            if ms.rem_euclid(86_400_000) == 0 {
                date_text(ms.div_euclid(86_400_000))
            } else {
                timestamp_text(ms, TimeUnit::Millisecond, None)
            }
        }
        DataType::Timestamp(unit, tz) => {
            let n = match unit {
                TimeUnit::Second => a.as_primitive::<TimestampSecondType>().value(i),
                TimeUnit::Millisecond => a.as_primitive::<TimestampMillisecondType>().value(i),
                TimeUnit::Microsecond => a.as_primitive::<TimestampMicrosecondType>().value(i),
                TimeUnit::Nanosecond => a.as_primitive::<TimestampNanosecondType>().value(i),
            };
            timestamp_text(n, *unit, tz.as_deref())
        }
        DataType::Time32(unit) => {
            let n = match unit {
                TimeUnit::Second => a.as_primitive::<Time32SecondType>().value(i),
                _ => a.as_primitive::<Time32MillisecondType>().value(i),
            };
            time_text(n.into(), *unit)
        }
        DataType::Time64(unit) => {
            let n = match unit {
                TimeUnit::Microsecond => a.as_primitive::<Time64MicrosecondType>().value(i),
                _ => a.as_primitive::<Time64NanosecondType>().value(i),
            };
            time_text(n, *unit)
        }
        DataType::Duration(unit) => {
            let n = match unit {
                TimeUnit::Second => a.as_primitive::<DurationSecondType>().value(i),
                TimeUnit::Millisecond => a.as_primitive::<DurationMillisecondType>().value(i),
                TimeUnit::Microsecond => a.as_primitive::<DurationMicrosecondType>().value(i),
                TimeUnit::Nanosecond => a.as_primitive::<DurationNanosecondType>().value(i),
            };
            let digits = match unit {
                TimeUnit::Second => 0,
                TimeUnit::Millisecond => 3,
                TimeUnit::Microsecond => 6,
                TimeUnit::Nanosecond => 9,
            };
            V::Str(format!("PT{}S", decimal_text(&n.to_string(), digits)))
        }
        DataType::List(_) => {
            let l = a.as_list::<i32>();
            let o = l.value_offsets();
            list(l.values().as_ref(), o[i] as usize, o[i + 1] as usize, d)
        }
        DataType::LargeList(_) => {
            let l = a.as_list::<i64>();
            let o = l.value_offsets();
            list(l.values().as_ref(), o[i] as usize, o[i + 1] as usize, d)
        }
        DataType::ListView(_) => {
            let l = a.as_list_view::<i32>();
            let (o, s) = (l.value_offsets()[i] as usize, l.value_sizes()[i] as usize);
            list(l.values().as_ref(), o, o + s, d)
        }
        DataType::LargeListView(_) => {
            let l = a.as_list_view::<i64>();
            let (o, s) = (l.value_offsets()[i] as usize, l.value_sizes()[i] as usize);
            list(l.values().as_ref(), o, o + s, d)
        }
        DataType::FixedSizeList(_, n) => {
            let l = a.as_fixed_size_list();
            let start = l.value_offset_at(i);
            list(l.values().as_ref(), start, start + *n as usize, d)
        }
        DataType::Struct(fields) => {
            let s = a.as_struct();
            V::Obj(
                fields
                    .iter()
                    .zip(s.columns())
                    .map(|(f, c)| (f.name().clone(), cell(c.as_ref(), i, d)))
                    .collect(),
            )
        }
        DataType::Map(_, _) => {
            let m = a.as_map();
            let o = m.value_offsets();
            let (keys, vals) = (m.keys(), m.values());
            V::Obj(
                (o[i] as usize..o[i + 1] as usize)
                    .map(|j| {
                        (
                            key_text(cell(keys.as_ref(), j, d)),
                            cell(vals.as_ref(), j, d),
                        )
                    })
                    .collect(),
            )
        }
        DataType::Dictionary(_, _) => {
            let dict = a.as_any_dictionary();
            match cell(dict.keys(), i, d) {
                V::Int(k) if k >= 0 => cell(dict.values().as_ref(), k as usize, d),
                V::UInt(k) => cell(dict.values().as_ref(), k as usize, d),
                _ => V::Null,
            }
        }
        DataType::Union(_, _) => {
            let u = a.as_union();
            cell(u.child(u.type_id(i)).as_ref(), u.value_offset(i), d)
        }
        DataType::RunEndEncoded(k, _) => {
            let idx = match k.data_type() {
                DataType::Int16 => a.as_run::<Int16Type>().get_physical_index(i),
                DataType::Int32 => a.as_run::<Int32Type>().get_physical_index(i),
                _ => a.as_run::<Int64Type>().get_physical_index(i),
            };
            cell(a.as_any_ree().values().as_ref(), idx, d)
        }
        other => {
            tracing::debug!(datatype = %other, "arrow column type without a reader; value left out");
            V::Null
        }
    }
}

fn list(values: &dyn Array, start: usize, end: usize, depth: usize) -> V {
    V::List(
        (start..end.min(values.len()))
            .map(|j| cell(values, j, depth))
            .collect(),
    )
}

fn key_text(v: V) -> String {
    match v {
        V::Str(s) => s,
        V::Null => String::new(),
        other => {
            let mut s = String::new();
            scalar_text(&other, &mut s);
            s
        }
    }
}

// ---------------------------------------------------------------------------------------
// Writing rows
// ---------------------------------------------------------------------------------------

fn json_str(s: &str, out: &mut String) {
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

fn json(v: &V, out: &mut String) {
    match v {
        V::Null => out.push_str("null"),
        V::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        V::Int(n) => {
            let _ = write!(out, "{n}");
        }
        V::UInt(n) => {
            let _ = write!(out, "{n}");
        }
        V::Float(f) => {
            let _ = write!(out, "{f}");
        }
        V::Num(s) => out.push_str(s),
        V::Str(s) => json_str(s, out),
        V::Bytes(b) => json_str(&bytes_text(b), out),
        V::List(items) => {
            out.push('[');
            for (n, it) in items.iter().enumerate() {
                if n > 0 {
                    out.push(',');
                }
                json(it, out);
            }
            out.push(']');
        }
        V::Obj(fields) => json_obj(fields.iter().map(|(k, v)| (k.as_str(), v)), out),
    }
}

/// An object without its null fields.
fn json_obj<'a>(fields: impl Iterator<Item = (&'a str, &'a V)>, out: &mut String) {
    out.push('{');
    let mut first = true;
    for (k, v) in fields {
        if *v == V::Null {
            continue;
        }
        if !first {
            out.push(',');
        }
        first = false;
        json_str(k, out);
        out.push(':');
        json(v, out);
    }
    out.push('}');
}

fn scalar_text(v: &V, out: &mut String) {
    match v {
        V::Null => {}
        V::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        V::Int(n) => {
            let _ = write!(out, "{n}");
        }
        V::UInt(n) => {
            let _ = write!(out, "{n}");
        }
        V::Float(f) => {
            let _ = write!(out, "{f}");
        }
        V::Num(s) => out.push_str(s),
        V::Str(s) => out.push_str(s),
        V::Bytes(b) => out.push_str(&bytes_text(b)),
        V::List(_) | V::Obj(_) => json(v, out),
    }
}

/// A CSV cell quoted only when the reader needs it (a comma, a line break, or a quote
/// at its start), so a quote inside a value stays as it is in the evidence.
fn csv_cell(v: &V, out: &mut String) {
    match v {
        V::Str(s) => csv_str(s, out),
        V::Bytes(_) | V::List(_) | V::Obj(_) => {
            let mut s = String::new();
            scalar_text(v, &mut s);
            csv_str(&s, out);
        }
        // Numbers, booleans and null never need quotes.
        other => scalar_text(other, out),
    }
}

fn csv_str(s: &str, out: &mut String) {
    if s.contains([',', '\n', '\r']) || s.starts_with('"') {
        out.push('"');
        out.push_str(&s.replace('"', "\"\""));
        out.push('"');
    } else {
        out.push_str(s);
    }
}

/// Writes a flat cell straight from its array when it is text or an integer (no value
/// built); false for other types, which go through [`cell`].
fn csv_direct(a: &dyn Array, i: usize, out: &mut String) -> bool {
    if a.is_null(i) {
        return true;
    }
    match a.data_type() {
        DataType::Utf8 => csv_str(a.as_string::<i32>().value(i), out),
        DataType::LargeUtf8 => csv_str(a.as_string::<i64>().value(i), out),
        DataType::Utf8View => csv_str(a.as_string_view().value(i), out),
        DataType::Int32 => {
            let _ = write!(out, "{}", a.as_primitive::<Int32Type>().value(i));
        }
        DataType::Int64 => {
            let _ = write!(out, "{}", a.as_primitive::<Int64Type>().value(i));
        }
        _ => return false,
    }
    true
}

/// Rows of one columnar file, written as they are read: each row is cut into text chunks
/// as soon as it is written, so the file's whole text is never held beside its chunks.
pub struct Rows {
    /// The format's name, for logs and warnings (`parquet`, `dBase`).
    format: &'static str,
    columns: Vec<String>,
    nested: bool,
    out: text::Chunker,
    /// The row being written.
    line: String,
    /// Flat files: chars written so far and where each line starts, for row locators.
    chars: usize,
    line_starts: Vec<usize>,
    rows: usize,
    /// Rows the file says it holds, when it says.
    pub total: Option<usize>,
    /// Rows left out once the text reached [`max_text_bytes`].
    left_out: usize,
    cap: usize,
    pub warnings: Vec<String>,
    /// The source record number of each row, when rows were added with
    /// [`Self::push_record`]: facts then cite that number as their `line`.
    records: Vec<u32>,
}

impl Rows {
    pub fn new(kind: Kind, columns: Vec<String>, nested: bool, cfg: &PreprocessingConfig) -> Self {
        Self::named(kind.name(), columns, nested, cfg)
    }

    /// Rows of a format that is not a columnar [`Kind`] (dBase, SPSS, Stata).
    pub fn named(
        format: &'static str,
        columns: Vec<String>,
        nested: bool,
        cfg: &PreprocessingConfig,
    ) -> Self {
        let mut r = Rows {
            format,
            columns,
            nested,
            out: text::Chunker::new(cfg),
            line: String::with_capacity(256),
            chars: 0,
            line_starts: Vec::new(),
            rows: 0,
            total: None,
            left_out: 0,
            cap: max_text_bytes(),
            warnings: Vec::new(),
            records: Vec::new(),
        };
        // A flat file's header line.
        if !nested {
            for (n, c) in r.columns.iter().enumerate() {
                if n > 0 {
                    r.line.push(',');
                }
                csv_str(c, &mut r.line);
            }
            r.end_line();
        }
        r
    }

    /// Rows read so far.
    pub fn len(&self) -> usize {
        self.rows
    }

    pub fn is_empty(&self) -> bool {
        self.rows == 0
    }

    fn end_line(&mut self) {
        self.line.push('\n');
        if !self.nested {
            self.line_starts.push(self.chars);
            self.chars += self.line.chars().count();
        }
        self.out.push_str(&self.line);
        self.line.clear();
    }

    fn full(&self) -> bool {
        self.out.len() >= self.cap
    }

    /// Adds one row, its values in column order. False once the text is full.
    pub fn push(&mut self, values: &[V]) -> bool {
        if self.full() {
            self.left_out += 1;
            return false;
        }
        if self.nested {
            json_obj(
                self.columns.iter().map(String::as_str).zip(values.iter()),
                &mut self.line,
            );
        } else {
            for (n, v) in values.iter().enumerate() {
                if n > 0 {
                    self.line.push(',');
                }
                csv_cell(v, &mut self.line);
            }
        }
        self.end_line();
        self.rows += 1;
        true
    }

    /// Adds one flat row read from source record `record` (1-based), which its facts
    /// cite as their `line`. False once the text is full.
    pub fn push_record(&mut self, values: &[V], record: u32) -> bool {
        if !self.push(values) {
            return false;
        }
        if self.records.is_empty() {
            // The header line is no record.
            self.records.push(0);
        }
        self.records.push(record);
        true
    }

    /// Rows left out past the text limit so far.
    pub fn left_out(&self) -> usize {
        self.left_out
    }

    /// Adds every row of an Arrow record batch. False once the text is full.
    pub fn push_batch(&mut self, batch: &RecordBatch) -> bool {
        let cols = batch.columns();
        let mut values = Vec::with_capacity(cols.len());
        for i in 0..batch.num_rows() {
            if !self.nested {
                if self.full() {
                    self.left_out += batch.num_rows() - i;
                    return false;
                }
                let mut direct = true;
                for (n, c) in cols.iter().enumerate() {
                    if n > 0 {
                        self.line.push(',');
                    }
                    if !csv_direct(c.as_ref(), i, &mut self.line) {
                        direct = false;
                        break;
                    }
                }
                if direct {
                    self.end_line();
                    self.rows += 1;
                    continue;
                }
                self.line.clear();
            }
            values.clear();
            values.extend(cols.iter().map(|c| cell(c.as_ref(), i, 0)));
            if !self.push(&values) {
                self.left_out += batch.num_rows() - i - 1;
                return false;
            }
        }
        true
    }

    /// Notes rows the reader skipped without reading them (past the text limit).
    pub fn skip(&mut self, rows: usize) {
        self.left_out += rows;
    }

    fn finish(self, started: Instant) -> Result<Vec<LocatedInput>> {
        Ok(vec![self.finish_part(started)?])
    }

    /// The part the rows make: CSV for flat rows, JSON Lines for nested ones.
    pub fn finish_part(mut self, started: Instant) -> Result<LocatedInput> {
        if self.left_out > 0 {
            warn!(
                format = self.format,
                rows = self.rows,
                left_out = self.left_out,
                "columnar text limit reached"
            );
            self.warnings.push(format!(
                "{}: {} rows read; {} more left out past the {} MB text limit",
                self.format,
                self.rows,
                self.left_out,
                self.cap >> 20
            ));
        }
        info!(
            format = self.format,
            rows = self.rows,
            declared_rows = self.total,
            columns = self.columns.len(),
            nested = self.nested,
            text_bytes = self.out.len(),
            warnings = self.warnings.len(),
            elapsed_ms = started.elapsed().as_millis() as u64,
            "columnar file read"
        );
        if self.nested && self.rows == 0 {
            return Err(EngineError::InvalidMedia(format!(
                "{} file has no rows",
                self.format
            )));
        }
        let mime = if self.nested { JSONL_MIME } else { "text/csv" };
        // A flat file's facts cite their CSV line (line 1 is the header) in every mode; a
        // nested file's tree reader gives each fact its line and JSON Pointer itself.
        let locator = (!self.nested).then(|| crate::preprocess::LocatorMap {
            line_starts: std::mem::take(&mut self.line_starts),
            records: std::mem::take(&mut self.records),
            ..Default::default()
        });
        let mut part = LocatedInput::new(self.out.finish(mime.to_string())?, locator);
        part.warnings = self.warnings;
        Ok(part)
    }
}

/// Column names and nesting of an Arrow schema.
pub fn arrow_columns(schema: &Schema) -> (Vec<String>, bool) {
    (
        schema.fields().iter().map(|f| f.name().clone()).collect(),
        schema.fields().iter().any(|f| is_nested(f.data_type())),
    )
}

// ---------------------------------------------------------------------------------------
// Arrow IPC
// ---------------------------------------------------------------------------------------

/// How far the IPC messages of `data` are complete: every message's declared metadata and
/// body length checked against the bytes there, so the reader never reserves memory for
/// bytes that are not in the input. Returns the end of the last complete message and,
/// when the messages stop early, the offset and reason.
fn complete_messages(data: &[u8]) -> (usize, Option<(usize, String)>) {
    let mut pos = 0usize;
    let i32_at = |p: usize| i32::from_le_bytes([data[p], data[p + 1], data[p + 2], data[p + 3]]);
    loop {
        let left = data.len() - pos;
        if left == 0 {
            return (pos, None);
        }
        if left < 4 {
            return (pos, Some((pos, "message header cut off".to_string())));
        }
        let (mut len, mut head) = (i32_at(pos), 4usize);
        if len == -1 {
            if left < 8 {
                return (pos, Some((pos, "message header cut off".to_string())));
            }
            len = i32_at(pos + 4);
            head = 8;
        }
        if len == 0 {
            return (pos + head, None);
        }
        let Ok(len) = usize::try_from(len) else {
            return (pos, Some((pos, format!("negative message length {len}"))));
        };
        if len > left - head {
            return (pos, Some((pos, "message cut off".to_string())));
        }
        let meta = &data[pos + head..pos + head + len];
        let body = match arrow_ipc::root_as_message(meta) {
            Ok(m) => m.bodyLength(),
            Err(e) => return (pos, Some((pos, format!("damaged message ({e})")))),
        };
        let Ok(body) = usize::try_from(body) else {
            return (pos, Some((pos, format!("negative body length {body}"))));
        };
        if body > left - head - len {
            return (pos, Some((pos, "record batch cut off".to_string())));
        }
        pos += head + len + body;
    }
}

/// An Arrow IPC stream at byte `base` of the input.
fn read_stream_as(data: &[u8], base: usize, kind: Kind, cfg: &PreprocessingConfig) -> Result<Rows> {
    let (end, broken) = complete_messages(data);
    let fail = |at: usize, why: &str| {
        EngineError::InvalidMedia(format!(
            "{} is damaged at byte {}: {why}; no complete record batch to read",
            kind.name(),
            base + at
        ))
    };
    let mut reader =
        arrow_ipc::reader::StreamReader::try_new(std::io::Cursor::new(&data[..end]), None)
            .map_err(|e| match &broken {
                Some((at, why)) => fail(*at, why),
                None => fail(0, &format!("no schema ({e})")),
            })?;
    let (columns, nested) = arrow_columns(&reader.schema());
    let mut rows = Rows::new(kind, columns, nested, cfg);
    let mut batch_no = 0usize;
    let mut full = false;
    while let Some(b) = reader.next() {
        batch_no += 1;
        match b {
            Ok(b) if full => rows.skip(b.num_rows()),
            Ok(b) => full = !rows.push_batch(&b),
            Err(e) => {
                let at = base + reader.get_ref().position() as usize;
                warn!(format = kind.name(), batch = batch_no, at, error = %e, "arrow batch not read");
                if rows.is_empty() {
                    return Err(EngineError::InvalidMedia(format!(
                        "{} record batch {batch_no} at byte {at} is damaged: {e}",
                        kind.name()
                    )));
                }
                rows.warnings.push(format!(
                    "{}: record batch {batch_no} at byte {at} is damaged ({e}); {} rows before it read",
                    kind.name(),
                    rows.len()
                ));
                return Ok(rows);
            }
        }
    }
    if let Some((at, why)) = broken {
        let at = base + at;
        warn!(
            format = kind.name(),
            at,
            why,
            rows = rows.len(),
            "arrow input cut short"
        );
        if rows.is_empty() && batch_no == 0 {
            return Err(EngineError::InvalidMedia(format!(
                "{} is cut off at byte {at}: {why}; no complete record batch to read",
                kind.name()
            )));
        }
        rows.warnings.push(format!(
            "{} is cut off at byte {at} ({why}); the {} rows of the {batch_no} complete record batches before it were read",
            kind.name(),
            rows.len()
        ));
    }
    Ok(rows)
}

/// An Arrow IPC file (Feather v2): `ARROW1`, zero padding to 8 bytes or more (arrow-rs
/// pads to 64), the stream of messages, a footer and `ARROW1` again. The messages are
/// read in order, as a stream, so a file whose footer is cut off keeps its complete
/// record batches.
fn read_arrow_file(data: &[u8], cfg: &PreprocessingConfig) -> Result<Rows> {
    if data.len() < 8 {
        return Err(EngineError::InvalidMedia(format!(
            "arrow file is cut off at byte {}: the header needs 8 bytes",
            data.len()
        )));
    }
    let mut head = 8usize;
    while head < 64 && data.get(head..head + 8).is_some_and(|w| w == [0; 8]) {
        head += 8;
    }

    // The footer, when the file ends as one should: its length sits before the magic.
    let body_end = (data.len() >= head + 10 && data.ends_with(b"ARROW1"))
        .then(|| {
            let n = data.len() - 10;
            let footer = i32::from_le_bytes([data[n], data[n + 1], data[n + 2], data[n + 3]]);
            usize::try_from(footer)
                .ok()
                .and_then(|f| n.checked_sub(f))
                .filter(|&s| s >= head)
        })
        .flatten();
    let mut rows = read_stream_as(
        &data[head..body_end.unwrap_or(data.len())],
        head,
        Kind::ArrowFile,
        cfg,
    )?;
    if body_end.is_none() {
        warn!(bytes = data.len(), "arrow file without its footer");
        if !rows.warnings.iter().any(|w| w.contains("cut off")) {
            rows.warnings.push(format!(
                "arrow file has no footer (cut off at byte {}); its {} rows were read in order",
                data.len(),
                rows.len()
            ));
        }
    }
    Ok(rows)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decimals_keep_their_scale() {
        assert_eq!(decimal_text("1250", 2), "12.50");
        assert_eq!(decimal_text("-5", 3), "-0.005");
        assert_eq!(decimal_text("12", -2), "1200");
        assert_eq!(decimal_text("0", 2), "0.00");
        assert_eq!(decimal_from_be(&[0xFB, 0x2E], 2), V::Num("-12.34".into()));
    }

    #[test]
    fn times_are_iso_8601() {
        assert_eq!(date_text(19_844), V::Str("2024-05-01".into()));
        assert_eq!(
            timestamp_text(1_714_555_800_000, TimeUnit::Millisecond, Some("+09:00")),
            V::Str("2024-05-01T18:30:00+09:00".into())
        );
        assert_eq!(
            timestamp_text(1_714_555_800, TimeUnit::Second, Some("UTC")),
            V::Str("2024-05-01T09:30:00Z".into())
        );
        assert_eq!(
            timestamp_text(1_714_555_800_500, TimeUnit::Millisecond, None),
            V::Str("2024-05-01T09:30:00.500".into())
        );
    }

    #[test]
    fn csv_quotes_only_where_needed() {
        let mut s = String::new();
        csv_cell(&V::Str("The \"Best\" Co".into()), &mut s);
        assert_eq!(s, "The \"Best\" Co");
        s.clear();
        csv_cell(&V::Str("Kim, Alice".into()), &mut s);
        assert_eq!(s, "\"Kim, Alice\"");
    }
}
