//! Stata datasets (`.dta`), written from Stata's published file format descriptions:
//! formats 114 and 115 (a binary header) and 117, 118 and 119 (tagged sections:
//! `<stata_dta><header>...`).
//!
//! Variables keep their names and labels; a variable with a value label (`sexlbl`) reads
//! its codes as labels. Missing values (`.`, `.a` to `.z`) are null. `%td` dates (days
//! since 1960-01-01) and `%tc`/`%tC` date-times (milliseconds since then) are ISO 8601;
//! `%tm`, `%tq`, `%th` and `%tw` periods read as `1999-03`, `1999-Q1`, `1999-H1` and
//! `1999-W10`. Strings are UTF-8 in format 118 and later, and in the encoding that reads
//! them best before that. Long strings (`strL`) are read from the `<strls>` section.

use std::collections::HashMap;

use tracing::{debug, warn};

use super::{Column, Columns, Read};
use crate::config::PreprocessingConfig;
use crate::error::{EngineError, Result};
use crate::preprocess::columnar::{Rows, V};

/// Stata dates count from 1960-01-01.
const EPOCH: (i32, u32, u32) = (1960, 1, 1);

/// True for a Stata file: the tagged opening of format 117 or later, or a 114/115
/// header (format byte, byte order 1 or 2, file type 1, a zero byte).
pub fn sniff(data: &[u8]) -> bool {
    if data.starts_with(b"<stata_dta>") {
        return true;
    }
    data.len() >= 109
        && matches!(data[0], 113..=115)
        && matches!(data[1], 1 | 2)
        && data[2] == 1
        && data[3] == 0
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Ty {
    Str(usize),
    StrL,
    Double,
    Float,
    Long,
    Int,
    Byte,
}

impl Ty {
    fn width(self) -> usize {
        match self {
            Ty::Str(n) => n,
            Ty::StrL | Ty::Double => 8,
            Ty::Float | Ty::Long => 4,
            Ty::Int => 2,
            Ty::Byte => 1,
        }
    }

    fn old(code: u8) -> Option<Ty> {
        Some(match code {
            1..=244 => Ty::Str(code as usize),
            251 => Ty::Byte,
            252 => Ty::Int,
            253 => Ty::Long,
            254 => Ty::Float,
            255 => Ty::Double,
            _ => return None,
        })
    }

    fn new(code: u16) -> Option<Ty> {
        Some(match code {
            1..=2045 => Ty::Str(code as usize),
            32768 => Ty::StrL,
            65526 => Ty::Double,
            65527 => Ty::Float,
            65528 => Ty::Long,
            65529 => Ty::Int,
            65530 => Ty::Byte,
            _ => return None,
        })
    }
}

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

    fn uint(&self, b: &[u8]) -> u64 {
        let mut v = 0u64;
        if self.be {
            for &x in b {
                v = v << 8 | x as u64;
            }
        } else {
            for &x in b.iter().rev() {
                v = v << 8 | x as u64;
            }
        }
        v
    }

    fn u(&mut self, n: usize) -> Option<u64> {
        let b = self.bytes(n)?;
        Some(self.uint(b))
    }

    /// Expects `tag` at the cursor.
    fn tag(&mut self, tag: &str) -> Option<()> {
        let end = self.pos.checked_add(tag.len())?;
        if self.d.get(self.pos..end)? != tag.as_bytes() {
            return None;
        }
        self.pos = end;
        Some(())
    }
}

/// NUL-terminated text of a fixed-width field.
fn cstr(b: &[u8]) -> &[u8] {
    let end = b.iter().position(|&c| c == 0).unwrap_or(b.len());
    &b[..end]
}

struct Header {
    release: u16,
    be: bool,
    nvar: usize,
    nobs: u64,
    types: Vec<Ty>,
    names: Vec<Vec<u8>>,
    formats: Vec<String>,
    label_names: Vec<Vec<u8>>,
    var_labels: Vec<Vec<u8>>,
    /// Where the records start.
    data_at: usize,
}

/// Reads one `.dta` file.
pub(crate) fn read(data: &[u8], file: Option<&str>, cfg: &PreprocessingConfig) -> Result<Read> {
    let name = file
        .map(|f| f.rsplit(['/', '\\']).next().unwrap_or(f))
        .unwrap_or("Stata file");
    let bad = |at: usize, why: &str| {
        EngineError::InvalidMedia(format!(
            "{name} is not a readable Stata file: {why} at byte {at}"
        ))
    };
    let h = if data.starts_with(b"<stata_dta>") {
        tagged_header(data).map_err(|(at, why)| bad(at, &why))?
    } else {
        binary_header(data).map_err(|(at, why)| bad(at, &why))?
    };
    let release = h.release;
    let mut c = Cur {
        d: data,
        pos: h.data_at,
        be: h.be,
    };
    let width: usize = h.types.iter().map(|t| t.width()).sum();
    if width == 0 {
        return Err(bad(h.data_at, "records of zero width"));
    }
    let mut warnings: Vec<String> = Vec::new();
    let tagged = release >= 117;
    if tagged && c.tag("<data>").is_none() {
        return Err(bad(c.pos, "no <data> section"));
    }

    // Records stay as byte ranges until the encoding and labels after them are known.
    let mut starts: Vec<usize> = Vec::new();
    let mut cut: Option<(u64, usize)> = None;
    let mut k = 0u64;
    while k < h.nobs {
        if c.pos + width > data.len() {
            cut = Some((k + 1, c.pos));
            break;
        }
        starts.push(c.pos);
        c.pos += width;
        k += 1;
    }
    let complete = cut.is_none();

    // Long strings and value labels follow the records.
    let mut strls: HashMap<(u64, u64), Vec<u8>> = HashMap::new();
    let mut tables: HashMap<Vec<u8>, Vec<(i64, Vec<u8>)>> = HashMap::new();
    if complete {
        if tagged {
            let ok = c.tag("</data>").is_some() && c.tag("<strls>").is_some();
            if ok {
                read_strls(&mut c, release, &mut strls);
            }
            let found = find(data, c.pos, b"<value_labels>");
            if let Some(at) = found {
                c.pos = at + b"<value_labels>".len();
                let name_len = if release >= 118 { 129 } else { 33 };
                while c.tag("<lbl>").is_some() {
                    let Some(len) = c.u(4) else { break };
                    let Some(lname) = c.bytes(name_len) else {
                        break;
                    };
                    let Some(_) = c.bytes(3) else { break };
                    let Some(table) = c.bytes(len as usize) else {
                        break;
                    };
                    tables.insert(cstr(lname).to_vec(), label_table(table, h.be));
                    if c.tag("</lbl>").is_none() {
                        break;
                    }
                }
            } else {
                warnings.push(format!(
                    "{name}: no <value_labels> section; codes read as numbers"
                ));
            }
        } else {
            while let Some(len) = c.u(4) {
                let Some(lname) = c.bytes(33) else { break };
                let Some(_) = c.bytes(3) else { break };
                let Some(table) = c.bytes(len as usize) else {
                    warnings.push(format!(
                        "{name}: a value label table is cut off; its labels were not read"
                    ));
                    break;
                };
                tables.insert(cstr(lname).to_vec(), label_table(table, h.be));
            }
        }
    } else if h.label_names.iter().any(|n| !cstr(n).is_empty()) {
        warnings.push(format!(
            "{name}: its value labels come after the records that were cut off, so codes are read as numbers"
        ));
    }

    // The text encoding.
    let declared = (release >= 118).then_some(oa_charset::encoding_rs::UTF_8);
    let mut sample: Vec<u8> = Vec::new();
    for b in h.names.iter().chain(&h.var_labels) {
        sample.extend_from_slice(cstr(b));
        sample.push(b'\n');
    }
    for t in tables.values() {
        for (_, l) in t {
            sample.extend_from_slice(l);
            sample.push(b'\n');
        }
    }
    let (enc, decision) = super::pick_encoding(cfg.encoding, declared, &sample);
    let text = |b: &[u8]| -> String {
        let (t, _) = enc.decode_without_bom_handling(cstr(b));
        t.trim().to_string()
    };

    let mut cols: Vec<Column> = Vec::with_capacity(h.nvar.min(1 << 16));
    for i in 0..h.nvar {
        let mut n = text(&h.names[i]);
        if n.is_empty() {
            n = format!("var{}", i + 1);
        }
        let lname = cstr(&h.label_names[i]);
        let values = if lname.is_empty() {
            Vec::new()
        } else {
            match tables.get(lname) {
                Some(t) => t.iter().map(|(v, l)| (v.to_string(), text(l))).collect(),
                None => {
                    debug!(file = name, variable = %n, label = %String::from_utf8_lossy(lname), "value label not defined");
                    Vec::new()
                }
            }
        };
        cols.push(Column {
            name: n,
            label: Some(text(&h.var_labels[i])).filter(|l| !l.is_empty()),
            values,
            plain: false,
        });
    }
    let mut rows = Rows::named(
        "Stata",
        cols.iter().map(|c| c.name.clone()).collect(),
        false,
        cfg,
    );
    let mut values: Vec<V> = Vec::with_capacity(h.nvar.min(1 << 16));
    let mut full = false;
    let mut missing_strl = 0usize;
    for (n, &at) in starts.iter().enumerate() {
        if full {
            rows.skip(1);
            continue;
        }
        values.clear();
        let mut pos = at;
        for (i, ty) in h.types.iter().enumerate() {
            let b = &data[pos..pos + ty.width()];
            pos += ty.width();
            values.push(cell(
                *ty,
                b,
                &h,
                release,
                &h.formats[i],
                &strls,
                &text,
                &mut missing_strl,
            ));
        }
        full = !rows.push_record(&values, n as u32 + 1);
    }
    let read = starts.len();
    if missing_strl > 0 {
        warnings.push(format!(
            "{name}: {missing_strl} long string (strL) cells point at no string in <strls>; read as null"
        ));
    }
    if let Some((rec, at)) = cut {
        warn!(
            file = name,
            record = rec,
            at,
            read,
            declared = h.nobs,
            "stata records cut off"
        );
        warnings.push(format!(
            "{name} is cut off at record {rec} (byte {at}) of the {} it declares; the {read} complete records before it were read",
            h.nobs
        ));
    }
    rows.warnings.extend(warnings);
    debug!(
        file = name,
        release,
        variables = h.nvar,
        records = read,
        "stata file read"
    );
    Ok(Read {
        rows,
        columns: Columns {
            format: "Stata",
            cols,
        },
        encoding: decision,
        records: read,
        notes: Vec::new(),
    })
}

fn find(hay: &[u8], from: usize, needle: &[u8]) -> Option<usize> {
    hay.get(from..)?
        .windows(needle.len())
        .position(|w| w == needle)
        .map(|i| i + from)
}

/// A value label table: `n`, the text length, `n` offsets, `n` values, the texts.
fn label_table(t: &[u8], be: bool) -> Vec<(i64, Vec<u8>)> {
    let c = Cur { d: t, pos: 0, be };
    let i32_at = |p: usize| -> Option<i32> { t.get(p..p + 4).map(|b| c.uint(b) as u32 as i32) };
    let (Some(n), Some(txtlen)) = (i32_at(0), i32_at(4)) else {
        return Vec::new();
    };
    let (Ok(n), Ok(txtlen)) = (usize::try_from(n), usize::try_from(txtlen)) else {
        return Vec::new();
    };
    let Some(txt_at) = n.checked_mul(8).and_then(|x| x.checked_add(8)) else {
        return Vec::new();
    };
    let Some(txt) = t.get(txt_at..txt_at.saturating_add(txtlen)) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for k in 0..n {
        let (Some(off), Some(val)) = (i32_at(8 + 4 * k), i32_at(8 + 4 * n + 4 * k)) else {
            break;
        };
        let Some(s) = usize::try_from(off).ok().and_then(|o| txt.get(o..)) else {
            continue;
        };
        out.push((val as i64, cstr(s).to_vec()));
    }
    out
}

fn read_strls(c: &mut Cur<'_>, release: u16, out: &mut HashMap<(u64, u64), Vec<u8>>) {
    while c.d.get(c.pos..c.pos + 3) == Some(b"GSO") {
        c.pos += 3;
        let Some(v) = c.u(4) else { return };
        let Some(o) = c.u(if release >= 118 { 8 } else { 4 }) else {
            return;
        };
        let Some(t) = c.bytes(1).map(|b| b[0]) else {
            return;
        };
        let Some(len) = c.u(4) else { return };
        let Some(b) = c.bytes(len as usize) else {
            return;
        };
        // Type 130 is text with its NUL terminator; 129 is binary.
        let b = if t == 130 { cstr(b) } else { b };
        out.insert((v, o), b.to_vec());
    }
}

#[allow(clippy::too_many_arguments)]
fn cell(
    ty: Ty,
    b: &[u8],
    h: &Header,
    release: u16,
    format: &str,
    strls: &HashMap<(u64, u64), Vec<u8>>,
    text: &dyn Fn(&[u8]) -> String,
    missing_strl: &mut usize,
) -> V {
    let c = Cur {
        d: b,
        pos: 0,
        be: h.be,
    };
    let x: f64 = match ty {
        Ty::Str(_) => {
            let t = text(b);
            return if t.is_empty() { V::Null } else { V::Str(t) };
        }
        Ty::StrL => {
            let (v, o) = match release {
                117 => (c.uint(&b[..4]), c.uint(&b[4..])),
                118 => strl_key(&c, b, 2),
                _ => strl_key(&c, b, 3),
            };
            if v == 0 && o == 0 {
                return V::Null;
            }
            return match strls.get(&(v, o)) {
                Some(s) => {
                    let t = text(s);
                    if t.is_empty() {
                        V::Null
                    } else {
                        V::Str(t)
                    }
                }
                None => {
                    *missing_strl += 1;
                    V::Null
                }
            };
        }
        Ty::Byte => {
            let v = b[0] as i8;
            if v > 100 {
                return V::Null;
            }
            v as f64
        }
        Ty::Int => {
            let v = c.uint(b) as u16 as i16;
            if v > 32_740 {
                return V::Null;
            }
            v as f64
        }
        Ty::Long => {
            let v = c.uint(b) as u32 as i32;
            if v > 2_147_483_620 {
                return V::Null;
            }
            v as f64
        }
        Ty::Float => {
            let v = f32::from_bits(c.uint(b) as u32);
            if !v.is_finite() || v >= f32::from_bits(0x7F00_0000) {
                return V::Null;
            }
            v as f64
        }
        Ty::Double => {
            let v = f64::from_bits(c.uint(b));
            if !v.is_finite() || v >= f64::from_bits(0x7FE0_0000_0000_0000) {
                return V::Null;
            }
            v
        }
    };
    let f = format.trim_start_matches('%').trim_start_matches('-');
    let n = x.floor() as i64;
    if f.starts_with("td") || (f.starts_with('d') && !f.starts_with("dt")) {
        return super::date_from(EPOCH, n).map_or(V::Null, V::Str);
    }
    if f.starts_with("tc") || f.starts_with("tC") {
        return super::datetime_from(EPOCH, x.round() as i64).map_or(V::Null, V::Str);
    }
    if f.starts_with("tm") {
        let (y, m) = (1960 + n.div_euclid(12), n.rem_euclid(12) + 1);
        return V::Str(format!("{y}-{m:02}"));
    }
    if f.starts_with("tq") {
        return V::Str(format!(
            "{}-Q{}",
            1960 + n.div_euclid(4),
            n.rem_euclid(4) + 1
        ));
    }
    if f.starts_with("th") {
        return V::Str(format!(
            "{}-H{}",
            1960 + n.div_euclid(2),
            n.rem_euclid(2) + 1
        ));
    }
    if f.starts_with("tw") {
        return V::Str(format!(
            "{}-W{:02}",
            1960 + n.div_euclid(52),
            n.rem_euclid(52) + 1
        ));
    }
    super::num(x)
}

/// A format 118 or 119 strL reference: `v` in its first `vb` bytes and `o` in the other
/// `8 - vb`, each in the file's byte order.
fn strl_key(c: &Cur<'_>, b: &[u8], vb: usize) -> (u64, u64) {
    (c.uint(&b[..vb]), c.uint(&b[vb..]))
}

/// Formats 113 to 115: a 109-byte header, then fixed-width descriptor arrays.
fn binary_header(d: &[u8]) -> std::result::Result<Header, (usize, String)> {
    let release = d[0] as u16;
    if release == 113 {
        return Err((
            0,
            "format 113 (Stata 8/9) is not supported; save it again from Stata 10 or later"
                .to_string(),
        ));
    }
    let be = d[1] == 1;
    let mut c = Cur { d, pos: 4, be };
    let cut = |at: usize| (at, "header cut off".to_string());
    let nvar = c.u(2).ok_or_else(|| cut(4))? as usize;
    let nobs = c.u(4).ok_or_else(|| cut(6))?;
    c.pos = 109;
    let types_b = c.bytes(nvar).ok_or_else(|| cut(c.pos))?;
    let mut types = Vec::new();
    for &t in types_b {
        types.push(Ty::old(t).ok_or((109, format!("unknown variable type {t}")))?);
    }
    let names = fixed(&mut c, nvar, 33).ok_or_else(|| cut(c.pos))?;
    c.bytes((nvar + 1) * 2).ok_or_else(|| cut(c.pos))?;
    let formats = fixed(&mut c, nvar, 49).ok_or_else(|| cut(c.pos))?;
    let label_names = fixed(&mut c, nvar, 33).ok_or_else(|| cut(c.pos))?;
    let var_labels = fixed(&mut c, nvar, 81).ok_or_else(|| cut(c.pos))?;
    // Expansion fields: type and length, up to a zero pair.
    loop {
        let at = c.pos;
        let t = c.bytes(1).ok_or_else(|| cut(at))?[0];
        let len = c.u(4).ok_or_else(|| cut(at))? as usize;
        if t == 0 && len == 0 {
            break;
        }
        c.bytes(len).ok_or_else(|| cut(at))?;
    }
    Ok(Header {
        release,
        be,
        nvar,
        nobs,
        types,
        names,
        formats: formats
            .iter()
            .map(|f| String::from_utf8_lossy(cstr(f)).into_owned())
            .collect(),
        label_names,
        var_labels,
        data_at: c.pos,
    })
}

fn fixed(c: &mut Cur<'_>, n: usize, w: usize) -> Option<Vec<Vec<u8>>> {
    let all = c.bytes(n.checked_mul(w)?)?;
    Some(all.chunks(w).map(|b| b.to_vec()).collect())
}

/// Formats 117 to 119: tagged sections.
fn tagged_header(d: &[u8]) -> std::result::Result<Header, (usize, String)> {
    let mut c = Cur {
        d,
        pos: 0,
        be: false,
    };
    let expect = |c: &mut Cur<'_>, t: &str| -> std::result::Result<(), (usize, String)> {
        let at = c.pos;
        c.tag(t).ok_or((at, format!("expected {t}")))
    };
    expect(&mut c, "<stata_dta><header><release>")?;
    let rel = c.bytes(3).ok_or((c.pos, "header cut off".to_string()))?;
    let release: u16 = std::str::from_utf8(rel)
        .ok()
        .and_then(|s| s.parse().ok())
        .ok_or((c.pos, "bad release".to_string()))?;
    if !matches!(release, 117..=119) {
        return Err((c.pos, format!("format {release} is not supported")));
    }
    expect(&mut c, "</release><byteorder>")?;
    let order = c.bytes(3).ok_or((c.pos, "header cut off".to_string()))?;
    c.be = order == b"MSF";
    expect(&mut c, "</byteorder><K>")?;
    let cut = |at: usize| (at, "header cut off".to_string());
    let nvar = c
        .u(if release == 119 { 4 } else { 2 })
        .ok_or_else(|| cut(c.pos))? as usize;
    expect(&mut c, "</K><N>")?;
    let nobs = c
        .u(if release == 117 { 4 } else { 8 })
        .ok_or_else(|| cut(c.pos))?;
    expect(&mut c, "</N><label>")?;
    let llen = c
        .u(if release == 117 { 1 } else { 2 })
        .ok_or_else(|| cut(c.pos))? as usize;
    c.bytes(llen).ok_or_else(|| cut(c.pos))?;
    expect(&mut c, "</label><timestamp>")?;
    let tlen = c.u(1).ok_or_else(|| cut(c.pos))? as usize;
    c.bytes(tlen).ok_or_else(|| cut(c.pos))?;
    expect(&mut c, "</timestamp></header><map>")?;
    c.bytes(14 * 8).ok_or_else(|| cut(c.pos))?;
    expect(&mut c, "</map><variable_types>")?;
    let mut types = Vec::new();
    for _ in 0..nvar {
        let at = c.pos;
        let t = c.u(2).ok_or_else(|| cut(at))? as u16;
        types.push(Ty::new(t).ok_or((at, format!("unknown variable type {t}")))?);
    }
    let (nw, fw, lw) = if release == 117 {
        (33, 49, 81)
    } else {
        (129, 57, 321)
    };
    expect(&mut c, "</variable_types><varnames>")?;
    let names = fixed(&mut c, nvar, nw).ok_or_else(|| cut(c.pos))?;
    expect(&mut c, "</varnames><sortlist>")?;
    c.bytes((nvar + 1) * if release == 119 { 4 } else { 2 })
        .ok_or_else(|| cut(c.pos))?;
    expect(&mut c, "</sortlist><formats>")?;
    let formats = fixed(&mut c, nvar, fw).ok_or_else(|| cut(c.pos))?;
    expect(&mut c, "</formats><value_label_names>")?;
    let label_names = fixed(&mut c, nvar, nw).ok_or_else(|| cut(c.pos))?;
    expect(&mut c, "</value_label_names><variable_labels>")?;
    let var_labels = fixed(&mut c, nvar, lw).ok_or_else(|| cut(c.pos))?;
    expect(&mut c, "</variable_labels><characteristics>")?;
    while c.tag("<ch>").is_some() {
        let at = c.pos;
        let len = c.u(4).ok_or_else(|| cut(at))? as usize;
        c.bytes(len).ok_or_else(|| cut(at))?;
        expect(&mut c, "</ch>")?;
    }
    expect(&mut c, "</characteristics>")?;
    Ok(Header {
        release,
        be: c.be,
        nvar,
        nobs,
        types,
        names,
        formats: formats
            .iter()
            .map(|f| String::from_utf8_lossy(cstr(f)).into_owned())
            .collect(),
        label_names,
        var_labels,
        data_at: c.pos,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn types_by_code() {
        assert_eq!(Ty::old(251), Some(Ty::Byte));
        assert_eq!(Ty::old(10), Some(Ty::Str(10)));
        assert_eq!(Ty::new(65526), Some(Ty::Double));
        assert_eq!(Ty::new(32768), Some(Ty::StrL));
    }
}
