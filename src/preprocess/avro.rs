//! Apache Avro object container files (`Obj\x01`), decoded here without a model and
//! without an Avro library: the header's schema and codec (null, deflate, snappy, zstd),
//! then block after block into the rows of [`super::columnar`].
//!
//! Records are objects, arrays are lists, maps are objects, a union takes its branch
//! (`null` included), enums are their symbol, and the logical types `decimal` (exact, with
//! its scale), `date`, `time-*`, `timestamp-*`, `local-timestamp-*` and `uuid` are written
//! as numbers and ISO 8601 text.
//!
//! Input is untrusted: every length and count is checked against the bytes left before
//! anything is read or reserved, values decoded from one file are bounded (zero-byte
//! items such as `null` cannot repeat without end), nesting is bounded, and a block's
//! decompressed size is bounded. A block that is cut off, damaged or followed by the
//! wrong sync marker ends the read: the complete blocks before it are kept with a
//! warning that names the block and its byte offset.

use std::collections::HashMap;
use std::io::Read;

use arrow_schema::TimeUnit;
use serde_json::Value;
use tracing::{debug, warn};

use crate::config::PreprocessingConfig;
use crate::error::{EngineError, Result};
use crate::preprocess::columnar::{self, Kind, Rows, V};

const MAGIC: &[u8] = b"Obj\x01";
/// Deepest nesting decoded (recursive record types included).
const MAX_DEPTH: usize = 128;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum IntLogical {
    None,
    Date,
    TimeMillis,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LongLogical {
    None,
    TimeMicros,
    Timestamp(TimeUnit),
    Local(TimeUnit),
}

#[derive(Debug, Clone)]
enum S {
    Null,
    Bool,
    Int(IntLogical),
    Long(LongLogical),
    Float,
    Double,
    /// `bytes`, with the scale of a `decimal` logical type.
    Bytes(Option<i32>),
    Str,
    /// A named type, by its index in [`Schema::named`].
    Ref(usize),
    Array(Box<S>),
    Map(Box<S>),
    Union(Vec<S>),
}

#[derive(Debug, Clone)]
enum Named {
    Record(Vec<(String, S)>),
    Enum(Vec<String>),
    /// Size and the scale of a `decimal` logical type.
    Fixed(usize, Option<i32>),
}

#[derive(Debug, Default)]
struct Schema {
    named: Vec<Named>,
    names: HashMap<String, usize>,
}

fn bad(msg: impl Into<String>) -> EngineError {
    EngineError::InvalidMedia(format!("avro: {}", msg.into()))
}

impl Schema {
    fn parse(&mut self, v: &Value, ns: Option<&str>, depth: usize) -> Result<S> {
        if depth > MAX_DEPTH {
            return Err(bad("schema nested too deeply"));
        }
        let d = depth + 1;
        match v {
            Value::String(name) => self.primitive(name, None, ns),
            Value::Array(branches) => Ok(S::Union(
                branches
                    .iter()
                    .map(|b| self.parse(b, ns, d))
                    .collect::<Result<_>>()?,
            )),
            Value::Object(o) => {
                let ty = o
                    .get("type")
                    .ok_or_else(|| bad("schema object without a type"))?;
                let logical = o.get("logicalType").and_then(Value::as_str);
                let scale = o.get("scale").and_then(Value::as_i64).unwrap_or(0) as i32;
                let Value::String(ty) = ty else {
                    // `{"type": {...}}` or `{"type": [...]}`: the inner schema.
                    return self.parse(ty, ns, d);
                };
                match ty.as_str() {
                    "record" | "error" | "enum" | "fixed" => {
                        let name = o.get("name").and_then(Value::as_str).unwrap_or("");
                        let space = o.get("namespace").and_then(Value::as_str).or(ns);
                        let full = full_name(name, space);
                        let inner_ns = full.rsplit_once('.').map(|(n, _)| n.to_string());
                        let idx = self.named.len();
                        self.named.push(Named::Enum(Vec::new()));
                        if !name.is_empty() {
                            self.names.insert(full.clone(), idx);
                            self.names
                                .entry(name.rsplit('.').next().unwrap_or(name).to_string())
                                .or_insert(idx);
                        }
                        self.named[idx] = match ty.as_str() {
                            "enum" => Named::Enum(
                                o.get("symbols")
                                    .and_then(Value::as_array)
                                    .map(|s| {
                                        s.iter()
                                            .filter_map(Value::as_str)
                                            .map(str::to_string)
                                            .collect()
                                    })
                                    .unwrap_or_default(),
                            ),
                            "fixed" => {
                                let size = o.get("size").and_then(Value::as_u64).unwrap_or(0);
                                Named::Fixed(
                                    usize::try_from(size)
                                        .map_err(|_| bad("fixed size too large"))?,
                                    (logical == Some("decimal")).then_some(scale),
                                )
                            }
                            _ => {
                                let mut fields = Vec::new();
                                for f in o
                                    .get("fields")
                                    .and_then(Value::as_array)
                                    .map(Vec::as_slice)
                                    .unwrap_or_default()
                                {
                                    let fname = f
                                        .get("name")
                                        .and_then(Value::as_str)
                                        .ok_or_else(|| bad("record field without a name"))?;
                                    let fty = f.get("type").ok_or_else(|| {
                                        bad(format!("field {fname} without a type"))
                                    })?;
                                    fields.push((
                                        fname.to_string(),
                                        self.parse(fty, inner_ns.as_deref(), d)?,
                                    ));
                                }
                                Named::Record(fields)
                            }
                        };
                        Ok(S::Ref(idx))
                    }
                    "array" => Ok(S::Array(Box::new(self.parse(
                        o.get("items").ok_or_else(|| bad("array without items"))?,
                        ns,
                        d,
                    )?))),
                    "map" => Ok(S::Map(Box::new(self.parse(
                        o.get("values").ok_or_else(|| bad("map without values"))?,
                        ns,
                        d,
                    )?))),
                    other => self.primitive(other, logical.map(|l| (l, scale)), ns),
                }
            }
            _ => Err(bad("schema is not JSON a schema can be")),
        }
    }

    fn primitive(&self, name: &str, logical: Option<(&str, i32)>, ns: Option<&str>) -> Result<S> {
        let l = logical.map(|(l, _)| l);
        Ok(match name {
            "null" => S::Null,
            "boolean" => S::Bool,
            "int" => S::Int(match l {
                Some("date") => IntLogical::Date,
                Some("time-millis") => IntLogical::TimeMillis,
                _ => IntLogical::None,
            }),
            "long" => S::Long(match l {
                Some("time-micros") => LongLogical::TimeMicros,
                Some("timestamp-millis") => LongLogical::Timestamp(TimeUnit::Millisecond),
                Some("timestamp-micros") => LongLogical::Timestamp(TimeUnit::Microsecond),
                Some("timestamp-nanos") => LongLogical::Timestamp(TimeUnit::Nanosecond),
                Some("local-timestamp-millis") => LongLogical::Local(TimeUnit::Millisecond),
                Some("local-timestamp-micros") => LongLogical::Local(TimeUnit::Microsecond),
                Some("local-timestamp-nanos") => LongLogical::Local(TimeUnit::Nanosecond),
                _ => LongLogical::None,
            }),
            "float" => S::Float,
            "double" => S::Double,
            "bytes" => S::Bytes(logical.filter(|(l, _)| *l == "decimal").map(|(_, s)| s)),
            "string" => S::Str,
            other => {
                let idx = self
                    .names
                    .get(&full_name(other, ns))
                    .or_else(|| self.names.get(other))
                    .ok_or_else(|| bad(format!("unknown type {other}")))?;
                S::Ref(*idx)
            }
        })
    }

    /// True when values of `s` are records, arrays or maps (a nested column).
    fn nested(&self, s: &S) -> bool {
        match s {
            S::Array(_) | S::Map(_) => true,
            S::Ref(i) => matches!(self.named[*i], Named::Record(_)),
            S::Union(b) => b.iter().any(|b| self.nested(b)),
            _ => false,
        }
    }
}

fn full_name(name: &str, ns: Option<&str>) -> String {
    match ns.filter(|n| !n.is_empty() && !name.contains('.')) {
        Some(ns) => format!("{ns}.{name}"),
        None => name.to_string(),
    }
}

/// Binary reader over one buffer; every read is checked against what is left.
struct Cur<'a> {
    b: &'a [u8],
    i: usize,
}

impl<'a> Cur<'a> {
    fn left(&self) -> usize {
        self.b.len() - self.i
    }

    fn long(&mut self) -> Result<i64> {
        let mut v: u64 = 0;
        for shift in (0..70).step_by(7) {
            let Some(&byte) = self.b.get(self.i) else {
                return Err(bad(format!("number cut off at byte {}", self.i)));
            };
            self.i += 1;
            if shift == 63 && byte > 1 {
                return Err(bad(format!("number too long at byte {}", self.i - 1)));
            }
            v |= u64::from(byte & 0x7F) << shift;
            if byte & 0x80 == 0 {
                return Ok((v >> 1) as i64 ^ -((v & 1) as i64));
            }
        }
        Err(bad(format!("number too long at byte {}", self.i)))
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        if n > self.left() {
            return Err(bad(format!(
                "{n} bytes declared at byte {} but only {} left",
                self.i,
                self.left()
            )));
        }
        let s = &self.b[self.i..self.i + n];
        self.i += n;
        Ok(s)
    }

    fn len(&mut self) -> Result<usize> {
        let n = self.long()?;
        usize::try_from(n).map_err(|_| bad(format!("negative length {n} at byte {}", self.i)))
    }

    fn bytes(&mut self) -> Result<&'a [u8]> {
        let n = self.len()?;
        self.take(n)
    }
}

struct Decoder<'s> {
    schema: &'s Schema,
    /// Values left to decode from the whole file.
    budget: usize,
}

impl Decoder<'_> {
    fn value(&mut self, c: &mut Cur<'_>, s: &S, depth: usize) -> Result<V> {
        if depth > MAX_DEPTH {
            return Err(bad("values nested too deeply"));
        }
        self.budget = self
            .budget
            .checked_sub(1)
            .ok_or_else(|| bad("more values than the input can hold"))?;
        let d = depth + 1;
        Ok(match s {
            S::Null => V::Null,
            S::Bool => V::Bool(c.take(1)?[0] != 0),
            S::Int(l) => {
                let n = c.long()?;
                match l {
                    IntLogical::Date => columnar::date_text(n),
                    IntLogical::TimeMillis => columnar::time_text(n, TimeUnit::Millisecond),
                    IntLogical::None => V::Int(n),
                }
            }
            S::Long(l) => {
                let n = c.long()?;
                match l {
                    LongLogical::None => V::Int(n),
                    LongLogical::TimeMicros => columnar::time_text(n, TimeUnit::Microsecond),
                    LongLogical::Timestamp(u) => columnar::timestamp_text(n, *u, Some("UTC")),
                    LongLogical::Local(u) => columnar::timestamp_text(n, *u, None),
                }
            }
            S::Float => {
                let b = c.take(4)?;
                let f = f32::from_le_bytes([b[0], b[1], b[2], b[3]]);
                if f.is_finite() {
                    V::Float(f.into())
                } else {
                    V::Null
                }
            }
            S::Double => {
                let b = c.take(8)?;
                let f = f64::from_le_bytes(b.try_into().unwrap_or([0; 8]));
                if f.is_finite() {
                    V::Float(f)
                } else {
                    V::Null
                }
            }
            S::Bytes(scale) => {
                let b = c.bytes()?;
                match scale {
                    Some(s) => columnar::decimal_from_be(b, *s),
                    None => V::Bytes(b.to_vec()),
                }
            }
            S::Str => {
                let at = c.i;
                let b = c.bytes()?;
                V::Str(
                    std::str::from_utf8(b)
                        .map_err(|_| bad(format!("string at byte {at} is not UTF-8")))?
                        .to_string(),
                )
            }
            S::Union(branches) => {
                let at = c.i;
                let k = c.long()?;
                let b = usize::try_from(k)
                    .ok()
                    .and_then(|k| branches.get(k))
                    .ok_or_else(|| bad(format!("union branch {k} at byte {at} does not exist")))?;
                self.value(c, b, d)?
            }
            S::Array(item) => {
                let mut out = Vec::new();
                self.blocks(c, |me, c| {
                    out.push(me.value(c, item, d)?);
                    Ok(())
                })?;
                V::List(out)
            }
            S::Map(val) => {
                let mut out = Vec::new();
                self.blocks(c, |me, c| {
                    let at = c.i;
                    let k = std::str::from_utf8(c.bytes()?)
                        .map_err(|_| bad(format!("map key at byte {at} is not UTF-8")))?
                        .to_string();
                    out.push((k, me.value(c, val, d)?));
                    Ok(())
                })?;
                V::Obj(out)
            }
            S::Ref(i) => match &self.schema.named[*i] {
                Named::Record(fields) => {
                    let mut out = Vec::with_capacity(fields.len());
                    for (name, fs) in fields {
                        out.push((name.clone(), self.value(c, fs, d)?));
                    }
                    V::Obj(out)
                }
                Named::Enum(symbols) => {
                    let at = c.i;
                    let k = c.long()?;
                    let sym = usize::try_from(k)
                        .ok()
                        .and_then(|k| symbols.get(k))
                        .ok_or_else(|| {
                            bad(format!("enum symbol {k} at byte {at} does not exist"))
                        })?;
                    V::Str(sym.clone())
                }
                Named::Fixed(size, scale) => {
                    let b = c.take(*size)?;
                    match scale {
                        Some(s) => columnar::decimal_from_be(b, *s),
                        None => V::Bytes(b.to_vec()),
                    }
                }
            },
        })
    }

    /// Array and map items, written in blocks: a count (negative: its absolute value,
    /// then the block's byte size), the items, and a zero count at the end. Counts reserve
    /// nothing; every item spends the value budget.
    fn blocks(
        &mut self,
        c: &mut Cur<'_>,
        mut item: impl FnMut(&mut Self, &mut Cur<'_>) -> Result<()>,
    ) -> Result<()> {
        loop {
            let at = c.i;
            let n = c.long()?;
            if n == 0 {
                return Ok(());
            }
            if n < 0 {
                c.len()?;
            }
            let n = n.unsigned_abs();
            if n > self.budget as u64 {
                return Err(bad(format!(
                    "{n} items declared at byte {at}; more than the input can hold"
                )));
            }
            for _ in 0..n {
                item(self, c)?;
            }
        }
    }
}

/// The header: magic, metadata (schema and codec) and the sync marker.
struct Header {
    schema: Schema,
    root: S,
    codec: String,
    sync: [u8; 16],
    end: usize,
}

fn header(data: &[u8]) -> Result<Header> {
    let mut c = Cur {
        b: data,
        i: MAGIC.len(),
    };
    let cut = |e: EngineError| {
        EngineError::InvalidMedia(format!(
            "avro header is cut off or damaged ({} bytes): {e}",
            data.len()
        ))
    };
    let mut meta: HashMap<String, &[u8]> = HashMap::new();
    loop {
        let n = c.long().map_err(cut)?;
        if n == 0 {
            break;
        }
        if n < 0 {
            c.len().map_err(cut)?;
        }
        for _ in 0..n.unsigned_abs() {
            let k = String::from_utf8_lossy(c.bytes().map_err(cut)?).into_owned();
            let v = c.bytes().map_err(cut)?;
            meta.insert(k, v);
        }
    }
    let sync: [u8; 16] = c
        .take(16)
        .map_err(cut)?
        .try_into()
        .map_err(|_| bad("sync marker"))?;
    let raw = meta
        .get("avro.schema")
        .ok_or_else(|| bad("header has no avro.schema"))?;
    let json: Value =
        serde_json::from_slice(raw).map_err(|e| bad(format!("header schema is not JSON: {e}")))?;
    let mut schema = Schema::default();
    let root = schema.parse(&json, None, 0)?;
    let codec = meta
        .get("avro.codec")
        .map(|c| String::from_utf8_lossy(c).into_owned())
        .unwrap_or_else(|| "null".to_string());
    Ok(Header {
        schema,
        root,
        codec,
        sync,
        end: c.i,
    })
}

/// A block's data, decompressed with the file's codec, at most `cap` bytes.
fn decompress<'a>(codec: &str, raw: &'a [u8], cap: usize) -> Result<std::borrow::Cow<'a, [u8]>> {
    fn bounded(mut r: impl Read, cap: usize) -> Result<Vec<u8>> {
        let mut out = Vec::new();
        r.by_ref()
            .take(cap as u64 + 1)
            .read_to_end(&mut out)
            .map_err(|e| bad(format!("block does not decompress: {e}")))?;
        if out.len() > cap {
            return Err(bad(format!("block decompresses past {} MB", cap >> 20)));
        }
        Ok(out)
    }
    Ok(match codec {
        "null" => std::borrow::Cow::Borrowed(raw),
        "deflate" => bounded(flate2::read::DeflateDecoder::new(raw), cap)?.into(),
        "zstandard" | "zstd" => bounded(
            zstd::stream::read::Decoder::new(raw)
                .map_err(|e| bad(format!("block does not decompress: {e}")))?,
            cap,
        )?
        .into(),
        "snappy" => {
            // Snappy data, then the CRC-32 of the uncompressed bytes, big endian.
            let (body, crc) = raw
                .split_at_checked(raw.len().saturating_sub(4))
                .filter(|(_, c)| c.len() == 4)
                .ok_or_else(|| bad("snappy block without its checksum"))?;
            let n = snap::raw::decompress_len(body)
                .map_err(|e| bad(format!("block does not decompress: {e}")))?;
            if n > cap {
                return Err(bad(format!("block decompresses past {} MB", cap >> 20)));
            }
            let out = snap::raw::Decoder::new()
                .decompress_vec(body)
                .map_err(|e| bad(format!("block does not decompress: {e}")))?;
            let mut sum = flate2::Crc::new();
            sum.update(&out);
            if sum.sum().to_be_bytes() != crc {
                return Err(bad("snappy block checksum does not match"));
            }
            out.into()
        }
        other => {
            return Err(bad(format!(
                "codec {other} is not supported (null, deflate, snappy and zstandard are)"
            )))
        }
    })
}

pub(crate) fn read(data: &[u8], cfg: &PreprocessingConfig) -> Result<Rows> {
    let h = header(data)?;
    let (columns, nested) = match &h.root {
        S::Ref(i) => match &h.schema.named[*i] {
            Named::Record(fields) => (
                fields.iter().map(|(n, _)| n.clone()).collect(),
                fields.iter().any(|(_, s)| h.schema.nested(s)),
            ),
            _ => (vec!["value".to_string()], false),
        },
        other => (vec!["value".to_string()], h.schema.nested(other)),
    };
    let record = matches!(&h.root, S::Ref(i) if matches!(h.schema.named[*i], Named::Record(_)));
    debug!(codec = %h.codec, columns = columns.len(), nested, "avro header read");
    let mut rows = Rows::new(Kind::Avro, columns, nested, cfg);
    let cap = columnar::max_text_bytes();
    let mut dec = Decoder {
        schema: &h.schema,
        budget: data.len().saturating_mul(4).saturating_add(1 << 20),
    };
    let mut c = Cur { b: data, i: h.end };
    let mut block = 0usize;
    let mut full = false;
    let mut values: Vec<V> = Vec::new();
    while c.left() > 0 {
        block += 1;
        let start = c.i;
        let stop = |rows: &mut Rows, why: String| -> Result<()> {
            warn!(
                block,
                at = start,
                rows = rows.len(),
                why,
                "avro block not read"
            );
            if rows.is_empty() {
                return Err(EngineError::InvalidMedia(format!(
                    "avro block {block} at byte {start} {why}; no complete block to read"
                )));
            }
            rows.warnings.push(format!(
                "avro: block {block} at byte {start} {why}; the {} rows of the blocks before it were read",
                rows.len()
            ));
            Ok(())
        };
        let framed = (|| -> Result<(u64, &[u8])> {
            let count = c.long()?;
            let size = c.len()?;
            let count = u64::try_from(count).map_err(|_| bad("negative row count"))?;
            let body = c.take(size)?;
            Ok((count, body))
        })();
        let (count, body) = match framed {
            Ok(f) => f,
            Err(_) => {
                stop(&mut rows, "is cut off".to_string())?;
                break;
            }
        };
        match c.take(16) {
            Ok(s) if s == h.sync => {}
            Ok(_) => {
                stop(
                    &mut rows,
                    "is followed by a sync marker that does not match the header's".to_string(),
                )?;
                break;
            }
            Err(_) => {
                stop(&mut rows, "is cut off before its sync marker".to_string())?;
                break;
            }
        }
        if full {
            rows.skip(usize::try_from(count).unwrap_or(usize::MAX));
            continue;
        }
        let decoded = decompress(&h.codec, body, cap).and_then(|plain| {
            let mut bc = Cur { b: &plain, i: 0 };
            if count > dec.budget as u64 {
                return Err(bad(format!(
                    "{count} rows declared; more than the input can hold"
                )));
            }
            let mut out = Vec::new();
            for _ in 0..count {
                out.push(dec.value(&mut bc, &h.root, 0)?);
            }
            Ok(out)
        });
        let decoded = match decoded {
            Ok(d) => d,
            Err(e) => {
                stop(&mut rows, format!("is damaged ({e})"))?;
                break;
            }
        };
        let mut n = 0usize;
        for v in decoded {
            n += 1;
            values.clear();
            match v {
                V::Obj(fields) if record => values.extend(fields.into_iter().map(|(_, v)| v)),
                other => values.push(other),
            }
            if !rows.push(&values) {
                full = true;
                rows.skip(count as usize - n);
                break;
            }
        }
    }
    debug!(blocks = block, rows = rows.len(), "avro blocks read");
    Ok(rows)
}
