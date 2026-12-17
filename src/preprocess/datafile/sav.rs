//! SPSS system files (`.sav`, and `.zsav` whose cases are zlib-compressed), written from
//! the published system-file layout.
//!
//! The dictionary gives each variable its name (long names from record 7.13), label,
//! user-missing values and print format; value-label records (3 and 4, and 7.21 for long
//! strings) give coded values their labels; record 7.20 (or the character code of 7.3)
//! names the text encoding. Cases follow: plain 8-byte slots, or bytecode-compressed
//! blocks of eight control codes. System-missing and user-missing values are null;
//! numbers with a date format (seconds since 1582-10-14) are ISO 8601.

use std::io::Read as _;

use tracing::{debug, warn};

use super::{num_text, Column, Columns, Read};
use crate::config::PreprocessingConfig;
use crate::error::{EngineError, Result};
use crate::preprocess::columnar::{Rows, V};

/// SPSS dates count seconds from 1582-10-14.
const EPOCH: (i32, u32, u32) = (1582, 10, 14);

struct Cur<'a> {
    d: &'a [u8],
    pos: usize,
    be: bool,
}

impl<'a> Cur<'a> {
    fn bytes(&mut self, n: usize) -> Option<&'a [u8]> {
        let b = self.d.get(self.pos..self.pos.checked_add(n)?)?;
        self.pos += n;
        Some(b)
    }

    fn i32(&mut self) -> Option<i32> {
        let b: [u8; 4] = self.bytes(4)?.try_into().ok()?;
        Some(if self.be {
            i32::from_be_bytes(b)
        } else {
            i32::from_le_bytes(b)
        })
    }

    fn f64_of(&self, b: &[u8]) -> f64 {
        let b: [u8; 8] = b.try_into().unwrap_or([0; 8]);
        if self.be {
            f64::from_be_bytes(b)
        } else {
            f64::from_le_bytes(b)
        }
    }

    fn f64(&mut self) -> Option<f64> {
        let b = self.bytes(8)?;
        Some(self.f64_of(b))
    }
}

#[derive(Debug, Default, Clone)]
struct Var {
    short: Vec<u8>,
    long: Option<String>,
    /// 0 for numbers, else the string width in bytes.
    width: usize,
    /// First 8-byte slot of the variable in a case.
    slot: usize,
    slots: usize,
    print: i32,
    label: Option<Vec<u8>>,
    /// Discrete user-missing values (numbers) or strings.
    missing: Vec<[u8; 8]>,
    /// A user-missing range, inclusive.
    range: Option<(f64, f64)>,
    /// Value labels: raw 8-byte value (or long string) and label.
    labels: Vec<(Vec<u8>, Vec<u8>)>,
    /// Segments after the first of a very long string (more variables).
    segments: Vec<usize>,
    /// A segment of another variable's very long string.
    is_segment: bool,
}

/// Format types that hold a date (`DATE`, `ADATE`, `EDATE`, `JDATE`, `SDATE`, `MOYR`,
/// `QYR`, `WKYR`), a date and time (`DATETIME`, `YMDHMS`) or a time (`TIME`, `DTIME`,
/// `MTIME`).
fn date_kind(print: i32) -> Option<u8> {
    match (print >> 16) & 0xFF {
        20 | 23 | 24 | 28 | 29 | 30 | 38 | 39 => Some(b'd'),
        22 | 41 => Some(b't'),
        21 | 25 | 40 => Some(b'h'),
        _ => None,
    }
}

fn trim_text(b: &[u8]) -> &[u8] {
    let end = b
        .iter()
        .rposition(|&c| c != b' ' && c != 0)
        .map_or(0, |i| i + 1);
    &b[..end]
}

/// Reads one `.sav` or `.zsav` file.
pub(crate) fn read(data: &[u8], file: Option<&str>, cfg: &PreprocessingConfig) -> Result<Read> {
    let name = file
        .map(|f| f.rsplit(['/', '\\']).next().unwrap_or(f))
        .unwrap_or("SPSS file");
    let bad = |at: usize, why: &str| {
        EngineError::InvalidMedia(format!(
            "{name} is not a readable SPSS file: {why} at byte {at}"
        ))
    };
    if data.len() < 176 {
        return Err(bad(data.len(), "header cut off"));
    }
    let zsav = data.starts_with(b"$FL3");
    let layout_le = i32::from_le_bytes([data[64], data[65], data[66], data[67]]);
    let be = !matches!(layout_le, 2 | 3);
    let mut c = Cur {
        d: data,
        pos: 64,
        be,
    };
    let _layout = c.i32();
    let nominal = c.i32().unwrap_or(-1);
    let compression = c.i32().unwrap_or(0);
    let _weight = c.i32();
    let ncases = c.i32().unwrap_or(-1);
    let bias = c.f64().unwrap_or(100.0);
    c.pos = 176;

    let mut vars: Vec<Var> = Vec::new();
    let mut slots = 0usize;
    let mut encoding_name: Option<String> = None;
    let mut char_code: Option<i32> = None;
    let mut sysmis = -f64::MAX;
    let mut long_names: Option<Vec<u8>> = None;
    let mut very_long: Option<Vec<u8>> = None;
    let mut long_labels: Vec<u8> = Vec::new();
    let mut pending_labels: Option<Vec<(Vec<u8>, Vec<u8>)>> = None;
    loop {
        let at = c.pos;
        let Some(rec) = c.i32() else {
            return Err(bad(at, "dictionary cut off"));
        };
        match rec {
            2 => {
                let (Some(ty), Some(has_label), Some(n_missing), Some(print), Some(_write)) =
                    (c.i32(), c.i32(), c.i32(), c.i32(), c.i32())
                else {
                    return Err(bad(at, "variable record cut off"));
                };
                let short = c
                    .bytes(8)
                    .ok_or_else(|| bad(at, "variable record cut off"))?;
                let label = if has_label == 1 {
                    let len = c.i32().ok_or_else(|| bad(at, "label cut off"))?;
                    let len = usize::try_from(len).map_err(|_| bad(at, "negative label length"))?;
                    let b = c
                        .bytes(len.div_ceil(4) * 4)
                        .ok_or_else(|| bad(at, "label cut off"))?;
                    Some(b[..len].to_vec())
                } else {
                    None
                };
                let n = n_missing.unsigned_abs() as usize;
                if n > 3 {
                    return Err(bad(at, "bad missing-value count"));
                }
                let mut values = Vec::new();
                for _ in 0..n {
                    let b = c
                        .bytes(8)
                        .ok_or_else(|| bad(at, "missing values cut off"))?;
                    values.push(<[u8; 8]>::try_from(b).unwrap_or([0; 8]));
                }
                slots += 1;
                if ty < 0 {
                    // A continuation slot of the string before it.
                    if let Some(v) = vars.last_mut() {
                        v.slots += 1;
                    }
                    continue;
                }
                let mut v = Var {
                    short: trim_text(short).to_vec(),
                    width: ty as usize,
                    slot: slots - 1,
                    slots: 1,
                    print,
                    label,
                    ..Var::default()
                };
                if n_missing < 0 && ty == 0 {
                    let lo = c.f64_of(&values[0]);
                    let hi = c.f64_of(&values[1]);
                    v.range = Some((lo, hi));
                    v.missing = values.into_iter().skip(2).collect();
                } else {
                    v.missing = values;
                }
                vars.push(v);
            }
            3 => {
                let n = c.i32().ok_or_else(|| bad(at, "value labels cut off"))?;
                let n = usize::try_from(n).map_err(|_| bad(at, "negative label count"))?;
                let mut labels = Vec::new();
                for _ in 0..n {
                    let value = c.bytes(8).ok_or_else(|| bad(at, "value labels cut off"))?;
                    let len = *c
                        .bytes(1)
                        .ok_or_else(|| bad(at, "value labels cut off"))?
                        .first()
                        .unwrap_or(&0) as usize;
                    let padded = (len + 1).div_ceil(8) * 8 - 1;
                    let text = c
                        .bytes(padded)
                        .ok_or_else(|| bad(at, "value labels cut off"))?;
                    labels.push((value.to_vec(), text[..len].to_vec()));
                }
                pending_labels = Some(labels);
            }
            4 => {
                let n = c
                    .i32()
                    .ok_or_else(|| bad(at, "value label variables cut off"))?;
                let n = usize::try_from(n).map_err(|_| bad(at, "negative variable count"))?;
                let labels = pending_labels.take().unwrap_or_default();
                for _ in 0..n {
                    let idx = c
                        .i32()
                        .ok_or_else(|| bad(at, "value label variables cut off"))?;
                    let slot = (idx as usize).wrapping_sub(1);
                    if let Some(v) = vars.iter_mut().find(|v| v.slot == slot) {
                        v.labels.extend(labels.iter().cloned());
                    }
                }
            }
            6 => {
                let n = c.i32().ok_or_else(|| bad(at, "document cut off"))?;
                let n = usize::try_from(n).map_err(|_| bad(at, "negative document size"))?;
                c.bytes(
                    n.checked_mul(80)
                        .ok_or_else(|| bad(at, "document too long"))?,
                )
                .ok_or_else(|| bad(at, "document cut off"))?;
            }
            7 => {
                let (Some(sub), Some(size), Some(count)) = (c.i32(), c.i32(), c.i32()) else {
                    return Err(bad(at, "extension record cut off"));
                };
                let len = usize::try_from(size)
                    .ok()
                    .zip(usize::try_from(count).ok())
                    .and_then(|(s, n)| s.checked_mul(n))
                    .ok_or_else(|| bad(at, "bad extension record size"))?;
                let body = c
                    .bytes(len)
                    .ok_or_else(|| bad(at, "extension record cut off"))?;
                let sub_cur = Cur {
                    d: body,
                    pos: 0,
                    be,
                };
                match sub {
                    3 if body.len() >= 32 => {
                        let mut s = sub_cur;
                        s.pos = 28;
                        char_code = s.i32();
                    }
                    4 if body.len() >= 8 => sysmis = sub_cur.f64_of(&body[..8]),
                    13 => long_names = Some(body.to_vec()),
                    14 => very_long = Some(body.to_vec()),
                    20 => encoding_name = Some(String::from_utf8_lossy(body).trim().to_string()),
                    21 => long_labels = body.to_vec(),
                    _ => debug!(subtype = sub, bytes = len, "spss extension record skipped"),
                }
            }
            999 => {
                c.i32();
                break;
            }
            other => return Err(bad(at, &format!("unknown record type {other}"))),
        }
    }
    if vars.is_empty() {
        return Err(bad(c.pos, "no variables"));
    }
    let case_slots = if nominal > 0 { nominal as usize } else { slots };

    // Long names (`SHORT=Long Name` separated by tabs) and very long strings
    // (`SHORT=00500` separated by NUL and tab).
    let mut warnings: Vec<String> = Vec::new();
    if let Some(b) = &long_names {
        for pair in b.split(|&x| x == b'\t') {
            if let Some(eq) = pair.iter().position(|&x| x == b'=') {
                let (k, v) = (&pair[..eq], &pair[eq + 1..]);
                if let Some(var) = vars.iter_mut().find(|x| x.short.eq_ignore_ascii_case(k)) {
                    var.long = Some(String::from_utf8_lossy(v).into_owned());
                }
            }
        }
    }
    if let Some(b) = &very_long {
        for pair in b.split(|&x| x == b'\t' || x == 0) {
            let Some(eq) = pair.iter().position(|&x| x == b'=') else {
                continue;
            };
            let k = &pair[..eq];
            let Ok(width) = std::str::from_utf8(&pair[eq + 1..])
                .unwrap_or("")
                .trim()
                .parse::<usize>()
            else {
                continue;
            };
            let Some(i) = vars.iter().position(|x| x.short.eq_ignore_ascii_case(k)) else {
                continue;
            };
            let segs = width.div_ceil(252).max(1);
            let rest: Vec<usize> = (i + 1..vars.len()).take(segs - 1).collect();
            for &j in &rest {
                vars[j].is_segment = true;
            }
            vars[i].width = width;
            vars[i].segments = rest;
        }
    }

    // The text encoding: record 7.20, else the character code of 7.3.
    let declared = encoding_name
        .as_deref()
        .and_then(oa_charset::label)
        .or_else(|| {
            char_code
                .and_then(|n| u32::try_from(n).ok())
                .and_then(super::dbf::code_page)
        });
    let mut sample: Vec<u8> = Vec::new();
    for v in &vars {
        sample.extend_from_slice(&v.short);
        sample.push(b'\n');
        if let Some(l) = &v.label {
            sample.extend_from_slice(l);
            sample.push(b'\n');
        }
        for (_, l) in &v.labels {
            sample.extend_from_slice(l);
            sample.push(b'\n');
        }
    }
    let (enc, decision) = super::pick_encoding(cfg.encoding, declared, &sample);
    let text = |b: &[u8]| -> String {
        let (t, _) = enc.decode_without_bom_handling(trim_text(b));
        t.trim().to_string()
    };

    // Long string value labels (7.21): name, width, then value and label pairs.
    if !long_labels.is_empty() {
        let mut l = Cur {
            d: &long_labels,
            pos: 0,
            be,
        };
        while l.pos < long_labels.len() {
            let Some(nlen) = l.i32() else { break };
            let Some(vname) = l.bytes(nlen.max(0) as usize) else {
                break;
            };
            let (Some(_width), Some(n)) = (l.i32(), l.i32()) else {
                break;
            };
            let mut labels = Vec::new();
            for _ in 0..n.max(0) {
                let Some(vl) = l.i32() else { break };
                let Some(value) = l.bytes(vl.max(0) as usize) else {
                    break;
                };
                let Some(ll) = l.i32() else { break };
                let Some(label) = l.bytes(ll.max(0) as usize) else {
                    break;
                };
                labels.push((value.to_vec(), label.to_vec()));
            }
            if let Some(v) = vars
                .iter_mut()
                .find(|x| x.short.eq_ignore_ascii_case(vname))
            {
                v.labels.extend(labels);
            }
        }
    }

    // Columns.
    let shown: Vec<usize> = (0..vars.len()).filter(|&i| !vars[i].is_segment).collect();
    let mut cols: Vec<Column> = Vec::new();
    for &i in &shown {
        let v = &vars[i];
        let mut name = v.long.clone().unwrap_or_else(|| text(&v.short));
        if name.is_empty() {
            name = format!("var{}", i + 1);
        }
        let values: Vec<(String, String)> = v
            .labels
            .iter()
            .filter(|(raw, _)| !is_missing_raw(v, raw, &c, sysmis))
            .map(|(raw, l)| {
                let code = if v.width == 0 {
                    num_text(c.f64_of(raw.get(..8).unwrap_or(&[0; 8])))
                } else {
                    text(raw)
                };
                (code, text(l))
            })
            .collect();
        cols.push(Column {
            name,
            label: v.label.as_deref().map(text).filter(|l| !l.is_empty()),
            values,
            plain: false,
        });
    }
    let mut rows = Rows::named(
        "SPSS",
        cols.iter().map(|c| c.name.clone()).collect(),
        false,
        cfg,
    );

    // Cases.
    let body_at = c.pos;
    let inflated;
    let (stream, compressed): (&[u8], bool) = match compression {
        0 => (&data[body_at..], false),
        1 => (&data[body_at..], true),
        2 if zsav => {
            inflated = inflate_zsav(&data[body_at..], be, &mut warnings, name);
            (&inflated[..], true)
        }
        other => {
            return Err(bad(64, &format!("unknown compression {other}")));
        }
    };
    let mut cases = Cases {
        d: stream,
        pos: 0,
        codes: [0; 8],
        ci: 8,
        bias,
        compressed,
        done: false,
    };
    let mut slot_buf: Vec<Slot> = Vec::with_capacity(case_slots.min(1 << 16));
    let mut values: Vec<V> = Vec::with_capacity(shown.len());
    let mut read = 0usize;
    let mut full = false;
    let mut cut: Option<u32> = None;
    loop {
        if ncases >= 0 && read >= ncases as usize {
            break;
        }
        slot_buf.clear();
        let mut ended = false;
        for _ in 0..case_slots {
            match cases.next() {
                Some(s) => slot_buf.push(s),
                None => {
                    ended = true;
                    break;
                }
            }
        }
        if ended {
            let case = read as u32 + 1;
            if !slot_buf.is_empty() || (ncases >= 0 && read < ncases as usize) {
                cut = Some(case);
            }
            break;
        }
        read += 1;
        if full {
            rows.skip(1);
            continue;
        }
        values.clear();
        for &i in &shown {
            values.push(cell(&vars, i, &slot_buf, &c, sysmis, &text));
        }
        full = !rows.push_record(&values, read as u32);
    }
    if let Some(case) = cut {
        warn!(
            file = name,
            case,
            read,
            declared = ncases,
            "spss cases cut off"
        );
        let of = if ncases >= 0 {
            format!(" of the {ncases} it declares")
        } else {
            String::new()
        };
        warnings.push(format!(
            "{name} is cut off at record {case}{of}; the {read} complete records before it were read"
        ));
    }
    rows.warnings.extend(warnings);
    Ok(Read {
        rows,
        columns: Columns {
            format: "SPSS",
            cols,
        },
        encoding: decision,
        records: read,
        notes: Vec::new(),
    })
}

fn is_missing_raw(v: &Var, raw: &[u8], c: &Cur<'_>, sysmis: f64) -> bool {
    if v.width == 0 {
        let x = c.f64_of(raw.get(..8).unwrap_or(&[0; 8]));
        x == sysmis
            || v.range.is_some_and(|(lo, hi)| x >= lo && x <= hi)
            || v.missing.iter().any(|m| c.f64_of(m) == x)
    } else {
        let t = trim_text(raw);
        v.missing.iter().any(|m| trim_text(m) == t)
    }
}

/// One 8-byte slot of a case.
#[derive(Clone, Copy)]
enum Slot {
    Raw([u8; 8]),
    Num(f64),
    Spaces,
    Sysmis,
}

struct Cases<'a> {
    d: &'a [u8],
    pos: usize,
    codes: [u8; 8],
    ci: usize,
    bias: f64,
    compressed: bool,
    /// The stream said it ended (code 252).
    done: bool,
}

impl Cases<'_> {
    fn raw(&mut self) -> Option<[u8; 8]> {
        let b = self.d.get(self.pos..self.pos + 8)?;
        self.pos += 8;
        b.try_into().ok()
    }

    fn next(&mut self) -> Option<Slot> {
        if self.done {
            return None;
        }
        if !self.compressed {
            return self.raw().map(Slot::Raw);
        }
        loop {
            if self.ci == 8 {
                self.codes = self.raw()?;
                self.ci = 0;
            }
            let code = self.codes[self.ci];
            self.ci += 1;
            return match code {
                0 => continue,
                252 => {
                    self.done = true;
                    None
                }
                253 => self.raw().map(Slot::Raw),
                254 => Some(Slot::Spaces),
                255 => Some(Slot::Sysmis),
                n => Some(Slot::Num(n as f64 - self.bias)),
            };
        }
    }
}

fn slot_bytes(s: Slot, c: &Cur<'_>) -> [u8; 8] {
    match s {
        Slot::Raw(b) => b,
        Slot::Spaces => [b' '; 8],
        Slot::Num(x) => {
            if c.be {
                x.to_be_bytes()
            } else {
                x.to_le_bytes()
            }
        }
        Slot::Sysmis => [b' '; 8],
    }
}

fn cell(
    vars: &[Var],
    i: usize,
    slots: &[Slot],
    c: &Cur<'_>,
    sysmis: f64,
    text: &dyn Fn(&[u8]) -> String,
) -> V {
    let v = &vars[i];
    if v.width == 0 {
        let x = match slots.get(v.slot) {
            Some(Slot::Raw(b)) => c.f64_of(b),
            Some(Slot::Num(x)) => *x,
            Some(Slot::Sysmis) | Some(Slot::Spaces) | None => return V::Null,
        };
        if !x.is_finite()
            || x == sysmis
            || is_missing_raw(
                v,
                &if c.be {
                    x.to_be_bytes()
                } else {
                    x.to_le_bytes()
                },
                c,
                sysmis,
            )
        {
            return V::Null;
        }
        return match date_kind(v.print) {
            Some(b'd') => {
                super::date_from(EPOCH, (x / 86_400.0).floor() as i64).map_or(V::Null, V::Str)
            }
            Some(b't') => {
                super::datetime_from(EPOCH, (x * 1000.0).round() as i64).map_or(V::Null, V::Str)
            }
            Some(_) => {
                let s = x.round() as i64;
                if (0..86_400).contains(&s) {
                    V::Str(format!("{:02}:{:02}:{:02}", s / 3600, s / 60 % 60, s % 60))
                } else {
                    V::Str(format!("PT{s}S"))
                }
            }
            None => super::num(x),
        };
    }
    // A string: its slots, and the slots of its very long segments, 252 bytes each.
    let mut bytes: Vec<u8> = Vec::new();
    let own = |var: &Var, keep: usize, out: &mut Vec<u8>| {
        let mut b = Vec::with_capacity(var.slots * 8);
        for k in 0..var.slots {
            if let Some(s) = slots.get(var.slot + k) {
                b.extend_from_slice(&slot_bytes(*s, c));
            }
        }
        b.truncate(keep);
        out.extend_from_slice(&b);
    };
    if v.segments.is_empty() {
        own(v, v.width, &mut bytes);
    } else {
        own(v, 252, &mut bytes);
        for (n, &j) in v.segments.iter().enumerate() {
            let last = n + 1 == v.segments.len();
            let keep = if last {
                v.width.saturating_sub(252 * (n + 1))
            } else {
                252
            };
            own(&vars[j], keep, &mut bytes);
        }
    }
    if v.missing.iter().any(|m| trim_text(m) == trim_text(&bytes)) {
        return V::Null;
    }
    let t = text(&bytes);
    if t.is_empty() {
        V::Null
    } else {
        V::Str(t)
    }
}

/// The bytecode stream of a `.zsav`: its header (offsets of itself and the trailer),
/// then zlib blocks up to the trailer, each inflated in turn. A damaged block ends the
/// stream there, with a warning; no block inflates past the server's text limit.
fn inflate_zsav(body: &[u8], be: bool, warnings: &mut Vec<String>, name: &str) -> Vec<u8> {
    let mut c = Cur {
        d: body,
        pos: 0,
        be,
    };
    let read_i64 = |c: &mut Cur<'_>| -> Option<i64> {
        let b: [u8; 8] = c.bytes(8)?.try_into().ok()?;
        Some(if c.be {
            i64::from_be_bytes(b)
        } else {
            i64::from_le_bytes(b)
        })
    };
    let (Some(zheader), Some(ztrailer)) = (read_i64(&mut c), read_i64(&mut c)) else {
        warnings.push(format!(
            "{name}: compressed data header cut off; no case read"
        ));
        return Vec::new();
    };
    let _ = read_i64(&mut c);
    // Offsets are from the start of the file; the body starts at `zheader`.
    let end = usize::try_from(ztrailer - zheader)
        .ok()
        .filter(|&e| e >= 24 && e <= body.len())
        .unwrap_or(body.len());
    let cap = super::super::columnar::max_text_bytes().saturating_mul(4);
    let mut out = Vec::new();
    let mut pos = 24usize;
    while pos < end {
        let mut z = flate2::read::ZlibDecoder::new(&body[pos..end]);
        let mut block = Vec::new();
        let left = cap.saturating_sub(out.len()) as u64;
        match (&mut z).take(left + 1).read_to_end(&mut block) {
            Ok(_) => {
                let used = z.total_in() as usize;
                out.extend_from_slice(&block);
                if used == 0 || out.len() > cap {
                    break;
                }
                pos += used;
            }
            Err(e) => {
                warn!(file = name, at = pos, error = %e, "zsav block not inflated");
                warnings.push(format!(
                    "{name}: compressed block at byte {pos} is damaged ({e}); cases after it were not read"
                ));
                out.extend_from_slice(&block);
                break;
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn date_formats_by_type() {
        assert_eq!(date_kind(20 << 16 | 11 << 8), Some(b'd'));
        assert_eq!(date_kind(22 << 16 | 20 << 8), Some(b't'));
        assert_eq!(date_kind(5 << 16 | 8 << 8 | 2), None);
    }
}
