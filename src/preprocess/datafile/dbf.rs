//! dBase III, dBase IV and FoxPro tables (`.dbf`), written from the published file layout.
//!
//! A 32-byte header (version, record count, header and record length, language driver
//! id), 32-byte field descriptors ended by `0x0D`, then fixed-width records, each opened
//! by a deletion flag (`*` marks a deleted record, which is left out). Field types: `C`
//! text, `N`/`F` numbers as written, `D` dates (`YYYYMMDD`, written ISO 8601; blank is
//! null), `L` logicals, `I` 32-bit integers, `Y` currency, `T` date-times, `O`/`B`
//! doubles, `M` memos (read from a `.dbt` or `.fpt` beside the table; without one the
//! cell is null and a warning says so). Text is decoded with the code page the `.cpg`
//! file or the language driver byte names, else the one that reads it best.

use tracing::{debug, warn};

use super::{num_text, Column, Columns, Layer, Read};
use crate::config::PreprocessingConfig;
use crate::error::{EngineError, Result};
use crate::preprocess::columnar::{decimal_text, Rows, V};

/// dBase version bytes this reader opens.
const VERSIONS: &[u8] = &[
    0x02, 0x03, 0x04, 0x05, 0x30, 0x31, 0x32, 0x43, 0x63, 0x83, 0x8B, 0x8E, 0xCB, 0xE5, 0xF5, 0xFB,
];
/// Field types this reader knows (others are read as null with a warning).
const TYPES: &[u8] = b"CNFDLIMBYTOGPVWQ0@+";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MemoKind {
    /// dBase III or IV `.dbt`.
    Dbt,
    /// FoxPro `.fpt`.
    Fpt,
}

#[derive(Debug, Clone)]
pub struct Field {
    /// The name's bytes as stored (decoded with the table's code page).
    pub raw_name: Vec<u8>,
    pub ty: u8,
    pub len: usize,
    pub dec: u8,
    /// Byte offset of the field in its record (the deletion flag is byte 0).
    pub offset: usize,
}

#[derive(Debug, Clone)]
pub struct Header {
    pub version: u8,
    /// Records the header declares; never used to reserve memory.
    pub declared: u32,
    pub header_len: usize,
    pub record_len: usize,
    /// Language driver id: the code page the table's text is in (0 when unset).
    pub ldid: u8,
    pub fields: Vec<Field>,
}

impl Header {
    fn visual_foxpro(&self) -> bool {
        matches!(self.version, 0x30..=0x32)
    }
}

/// Reads and checks the header and field descriptors.
pub fn header(data: &[u8]) -> std::result::Result<Header, String> {
    if data.len() < 33 {
        return Err(format!("header cut off at byte {}", data.len()));
    }
    let version = data[0];
    if !VERSIONS.contains(&version) {
        return Err(format!("unknown version byte 0x{version:02X}"));
    }
    let (month, day) = (data[2], data[3]);
    if month > 12 || day > 31 || (month == 0) != (day == 0) {
        return Err("bad last-update date".to_string());
    }
    let declared = u32::from_le_bytes([data[4], data[5], data[6], data[7]]);
    let header_len = u16::from_le_bytes([data[8], data[9]]) as usize;
    let record_len = u16::from_le_bytes([data[10], data[11]]) as usize;
    if header_len < 33 || record_len < 2 {
        return Err("bad header or record length".to_string());
    }
    if header_len > data.len() {
        return Err(format!(
            "header of {header_len} bytes cut off at byte {}",
            data.len()
        ));
    }
    let mut fields = Vec::new();
    let mut pos = 32usize;
    let mut offset = 1usize;
    loop {
        if pos >= header_len {
            return Err("field descriptors have no terminator".to_string());
        }
        if data[pos] == 0x0D {
            break;
        }
        if pos + 32 > header_len {
            return Err("field descriptor cut off".to_string());
        }
        let d = &data[pos..pos + 32];
        let name_end = d[..11].iter().position(|&b| b == 0).unwrap_or(11);
        let raw_name = d[..name_end].to_vec();
        if raw_name.is_empty() || raw_name.iter().any(|&b| b < 0x20 || b == 0x7F) {
            return Err(format!("bad field name at byte {pos}"));
        }
        let ty = d[11].to_ascii_uppercase();
        if !TYPES.contains(&ty) {
            return Err(format!("unknown field type {:?} at byte {pos}", ty as char));
        }
        let (mut len, dec) = (d[16] as usize, d[17]);
        // A `C` field longer than 255 keeps its high byte in the decimal count.
        if ty == b'C' && version != 0x30 && dec > 0 && len + 256 * dec as usize <= record_len {
            len += 256 * dec as usize;
        }
        if len == 0 {
            return Err(format!("field of zero length at byte {pos}"));
        }
        fields.push(Field {
            raw_name,
            ty,
            len,
            dec: if ty == b'C' { 0 } else { dec },
            offset,
        });
        offset += len;
        pos += 32;
    }
    if fields.is_empty() {
        return Err("no fields".to_string());
    }
    let vfp = matches!(version, 0x30..=0x32);
    if offset != record_len && !(vfp && offset < record_len) {
        return Err(format!(
            "fields take {offset} bytes but records are {record_len}"
        ));
    }
    Ok(Header {
        version,
        declared,
        header_len,
        record_len,
        ldid: data[29],
        fields,
    })
}

/// True when the bytes open with a dBase header whose field descriptors check out.
pub fn sniff(data: &[u8]) -> bool {
    data.len() >= 65 && VERSIONS.contains(&data[0]) && header(data).is_ok()
}

/// The code page a language driver id names, as an encoding label, or `None` for an id
/// that names no code page (0, or `0x57`: the writer's "ANSI", whatever that was) or one
/// without a decoder here (DOS code pages 437, 850...).
pub fn ldid_label(ldid: u8) -> Option<&'static str> {
    Some(match ldid {
        0x03 | 0x58 | 0x59 => "windows-1252",
        0x04 | 0x96 => "macintosh",
        0x13 | 0x7B => "shift_jis",
        0x26 | 0x65 => "ibm866",
        0x4D | 0x7A => "gbk",
        0x4E | 0x79 => "euc-kr",
        0x4F | 0x78 => "big5",
        0x50 | 0x7C => "windows-874",
        0x7D => "windows-1255",
        0x7E => "windows-1256",
        0xC8 => "windows-1250",
        0xC9 => "windows-1251",
        0xCA => "windows-1254",
        0xCB => "windows-1253",
        0xCC => "windows-1257",
        _ => return None,
    })
}

/// The DOS code page a language driver id names when there is no decoder for it.
fn dos_code_page(ldid: u8) -> Option<u16> {
    Some(match ldid {
        0x01 | 0x09 | 0x0B | 0x0D | 0x0F | 0x11 | 0x15 | 0x18 | 0x19 | 0x1B => 437,
        0x02 | 0x0A | 0x0E | 0x10 | 0x12 | 0x14 | 0x16 | 0x1A | 0x1D | 0x25 | 0x37 => 850,
        0x1F | 0x22 | 0x23 | 0x40 | 0x64 | 0x87 => 852,
        0x6B | 0x88 => 857,
        0x08 | 0x17 | 0x66 => 865,
        0x6A | 0x86 => 737,
        0x67 => 861,
        0x1C | 0x6C => 863,
        0x24 => 860,
        _ => return None,
    })
}

/// The encoding a `.cpg` file names (`UTF-8`, `CP949`, `65001`, `1252`).
pub fn cpg_encoding(cpg: &[u8]) -> Option<&'static oa_charset::Encoding> {
    let text = String::from_utf8_lossy(cpg);
    let t = text.trim().trim_start_matches('\u{feff}');
    if let Ok(n) = t.parse::<u32>() {
        return code_page(n);
    }
    let t = t.to_ascii_lowercase();
    let t = t.strip_prefix("ansi ").unwrap_or(&t);
    oa_charset::label(t).or_else(|| t.parse::<u32>().ok().and_then(code_page))
}

/// The encoding of a Windows code page number.
pub fn code_page(n: u32) -> Option<&'static oa_charset::Encoding> {
    match n {
        65001 => Some(oa_charset::encoding_rs::UTF_8),
        20127 | 2 | 3 => Some(oa_charset::encoding_rs::WINDOWS_1252),
        28591 | 88591 => Some(oa_charset::encoding_rs::WINDOWS_1252),
        936 => Some(oa_charset::encoding_rs::GBK),
        51949 => Some(oa_charset::encoding_rs::EUC_KR),
        866 => Some(oa_charset::encoding_rs::IBM866),
        10000 => Some(oa_charset::encoding_rs::MACINTOSH),
        n if (1250..=1258).contains(&n) => oa_charset::label(&format!("windows-{n}")),
        n => oa_charset::label(&format!("cp{n}")),
    }
}

// ---------------------------------------------------------------------------------------
// Memo files
// ---------------------------------------------------------------------------------------

/// A `.dbt` or `.fpt` memo file.
struct Memo<'a> {
    data: &'a [u8],
    kind: MemoKind,
    block: usize,
}

impl<'a> Memo<'a> {
    fn new(data: &'a [u8], kind: MemoKind) -> Self {
        let block = match kind {
            MemoKind::Fpt if data.len() >= 8 => u16::from_be_bytes([data[6], data[7]]) as usize,
            // dBase IV writes its block size at byte 20; dBase III always uses 512.
            MemoKind::Dbt if data.len() >= 22 => {
                let b = u16::from_le_bytes([data[20], data[21]]) as usize;
                if b >= 64 {
                    b
                } else {
                    512
                }
            }
            _ => 512,
        };
        Memo {
            data,
            kind,
            block: block.max(1),
        }
    }

    /// The memo text bytes at block `n`, when the block is in the file.
    fn get(&self, n: usize) -> Option<&'a [u8]> {
        let at = n.checked_mul(self.block)?;
        let rest = self.data.get(at..)?;
        match self.kind {
            MemoKind::Fpt => {
                if rest.len() < 8 {
                    return None;
                }
                let len = u32::from_be_bytes([rest[4], rest[5], rest[6], rest[7]]) as usize;
                rest.get(8..8usize.checked_add(len)?)
            }
            MemoKind::Dbt => {
                // dBase IV: a block header `FF FF 08 00` and the length with it.
                if rest.len() >= 8 && rest[..4] == [0xFF, 0xFF, 0x08, 0x00] {
                    let len = u32::from_le_bytes([rest[4], rest[5], rest[6], rest[7]]) as usize;
                    return rest.get(8..len.max(8));
                }
                // dBase III: text up to `0x1A`.
                let end = rest.iter().position(|&b| b == 0x1A).unwrap_or(rest.len());
                Some(&rest[..end])
            }
        }
    }
}

// ---------------------------------------------------------------------------------------
// Reading
// ---------------------------------------------------------------------------------------

/// The records of a dBase file as they are read, for the Shapefile reader to pair with
/// its shapes: each record's number and its cells, deleted records left out.
pub(crate) struct Table<'a> {
    data: &'a [u8],
    pub header: Header,
    pub names: Vec<String>,
    /// Fields read into columns (a FoxPro `_NullFlags` field is not).
    pub shown: Vec<usize>,
    enc: &'static oa_charset::Encoding,
    pub decision: Option<oa_charset::Decision>,
    memo: Option<Memo<'a>>,
    pos: usize,
    /// The number of the next record (1-based).
    next: u32,
    pub deleted: usize,
    /// Where the records stop early: `(record, byte)`.
    pub cut: Option<(u32, usize)>,
    pub warnings: Vec<String>,
    name: String,
}

impl<'a> Table<'a> {
    pub fn open(
        data: &'a [u8],
        name: &str,
        cpg: Option<&[u8]>,
        memo: Option<(&'a [u8], MemoKind)>,
        cfg: &PreprocessingConfig,
    ) -> Result<Self> {
        let header = header(data).map_err(|e| {
            EngineError::InvalidMedia(format!("{name} is not a readable dBase table: {e}"))
        })?;
        let mut warnings = Vec::new();
        let declared = cpg.and_then(cpg_encoding);
        if let (Some(c), None) = (cpg, declared) {
            warnings.push(format!(
                "{name}: code page {:?} in the .cpg file is unknown; text encoding detected instead",
                String::from_utf8_lossy(c).trim()
            ));
        }
        let declared = declared.or_else(|| ldid_label(header.ldid).and_then(oa_charset::label));
        if declared.is_none() && cfg.encoding.is_none() {
            if let Some(cp) = dos_code_page(header.ldid) {
                warnings.push(format!(
                    "{name}: DOS code page {cp} (language driver 0x{:02X}) has no decoder here; text encoding detected instead",
                    header.ldid
                ));
            }
        }
        let sample = text_sample(data, &header);
        let (enc, decision) = super::pick_encoding(cfg.encoding, declared, &sample);
        let names: Vec<String> = header
            .fields
            .iter()
            .map(|f| {
                let (t, _) = enc.decode_without_bom_handling(&f.raw_name);
                t.trim().to_string()
            })
            .collect();
        let shown: Vec<usize> = header
            .fields
            .iter()
            .enumerate()
            .filter(|(_, f)| f.ty != b'0')
            .map(|(i, _)| i)
            .collect();
        let memo_missing = memo.is_none() && header.fields.iter().any(|f| is_memo(f, &header));
        if memo_missing {
            let memos: Vec<&str> = header
                .fields
                .iter()
                .zip(&names)
                .filter(|(f, _)| is_memo(f, &header))
                .map(|(_, n)| n.as_str())
                .collect();
            warn!(table = name, fields = ?memos, "memo fields without a .dbt or .fpt file");
            warnings.push(format!(
                "{name}: memo field{} {} not read: no .dbt or .fpt memo file beside the table",
                if memos.len() == 1 { "" } else { "s" },
                memos.join(", ")
            ));
        }
        for (f, n) in header.fields.iter().zip(&names) {
            if matches!(f.ty, b'G' | b'P' | b'W' | b'Q' | b'@') {
                warnings.push(format!(
                    "{name}: field {n} of type {} (binary or OLE object) not read",
                    f.ty as char
                ));
            }
        }
        debug!(
            table = name,
            version = header.version,
            fields = header.fields.len(),
            declared = header.declared,
            ldid = header.ldid,
            encoding = enc.name(),
            "dbase header read"
        );
        Ok(Table {
            data,
            pos: header.header_len,
            header,
            names,
            shown,
            enc,
            decision,
            memo: memo.map(|(d, k)| Memo::new(d, k)),
            next: 1,
            deleted: 0,
            cut: None,
            warnings,
            name: name.to_string(),
        })
    }

    /// The next record that is not deleted: its number and cells (one per shown
    /// field). `None` at the end of the table or where it is cut off.
    pub fn next_record(&mut self) -> Option<(u32, Vec<V>)> {
        let declared = self.header.declared;
        let rl = self.header.record_len;
        loop {
            let n = self.next;
            if declared > 0 && n > declared {
                return None;
            }
            let rest = self.data.len().saturating_sub(self.pos);
            // The end of the bytes, or the end-of-file mark, before the records the
            // header declares: the table is cut off there.
            if rest == 0 || (self.data[self.pos] == 0x1A && rest < rl) {
                if declared > 0 {
                    self.cut = Some((n, self.pos));
                }
                return None;
            }
            if rest < rl {
                self.cut = Some((n, self.pos));
                return None;
            }
            let rec = &self.data[self.pos..self.pos + rl];
            // No count declared: records run up to the end-of-file mark.
            if declared == 0 && !matches!(rec[0], b' ' | b'*') {
                return None;
            }
            self.pos += rl;
            self.next += 1;
            if rec[0] == b'*' {
                self.deleted += 1;
                continue;
            }
            let cells = self
                .shown
                .iter()
                .map(|&i| self.cell(&self.header.fields[i], rec))
                .collect();
            return Some((n, cells));
        }
    }

    fn text(&self, b: &[u8]) -> String {
        let (t, _) = self.enc.decode_without_bom_handling(b);
        t.trim_end_matches([' ', '\0']).trim_start().to_string()
    }

    fn cell(&self, f: &Field, rec: &[u8]) -> V {
        let Some(b) = rec.get(f.offset..f.offset + f.len) else {
            return V::Null;
        };
        let ascii = || {
            std::str::from_utf8(b)
                .unwrap_or("")
                .trim_matches([' ', '\0'])
        };
        match f.ty {
            b'C' | b'V' => {
                let t = self.text(b);
                if t.is_empty() {
                    V::Null
                } else {
                    V::Str(t)
                }
            }
            b'N' | b'F' => number(ascii()),
            b'D' => date(ascii()),
            b'L' => match ascii().chars().next() {
                Some('T' | 't' | 'Y' | 'y') => V::Bool(true),
                Some('F' | 'f' | 'N' | 'n') => V::Bool(false),
                _ => V::Null,
            },
            b'I' | b'+' if f.len == 4 => {
                let raw = [b[0], b[1], b[2], b[3]];
                // dBase 7 autoincrement is big-endian with its sign bit flipped.
                V::Int(if f.ty == b'+' {
                    (u32::from_be_bytes(raw) ^ 0x8000_0000) as i32 as i64
                } else {
                    i32::from_le_bytes(raw) as i64
                })
            }
            b'Y' if f.len == 8 => {
                let n = i64::from_le_bytes(b.try_into().unwrap_or([0; 8]));
                V::Num(decimal_text(&n.to_string(), 4))
            }
            b'O' if f.len == 8 => super::num(f64::from_le_bytes(b.try_into().unwrap_or([0; 8]))),
            b'B' if f.len == 8 && self.header.visual_foxpro() => {
                super::num(f64::from_le_bytes(b.try_into().unwrap_or([0; 8])))
            }
            b'T' if f.len == 8 => {
                let day = i32::from_le_bytes([b[0], b[1], b[2], b[3]]) as i64;
                let ms = i32::from_le_bytes([b[4], b[5], b[6], b[7]]) as i64;
                if day == 0 && ms == 0 {
                    return V::Null;
                }
                // Julian day 2440588 is 1970-01-01.
                super::datetime_from((1970, 1, 1), (day - 2_440_588) * 86_400_000 + ms)
                    .map_or(V::Null, V::Str)
            }
            _ if is_memo(f, &self.header) => self.memo_cell(b),
            _ => V::Null,
        }
    }

    fn memo_cell(&self, b: &[u8]) -> V {
        let Some(memo) = &self.memo else {
            return V::Null;
        };
        let block = if b.len() == 4 {
            u32::from_le_bytes([b[0], b[1], b[2], b[3]]) as usize
        } else {
            match std::str::from_utf8(b)
                .ok()
                .and_then(|s| s.trim().parse::<usize>().ok())
            {
                Some(n) => n,
                None => return V::Null,
            }
        };
        if block == 0 {
            return V::Null;
        }
        match memo.get(block) {
            Some(t) => {
                let t = self.text(t);
                if t.is_empty() {
                    V::Null
                } else {
                    V::Str(t)
                }
            }
            None => V::Null,
        }
    }

    /// Warnings for the records read: where the table stops early, and memo cells.
    pub fn finish_warnings(&mut self, read: usize) -> Vec<String> {
        let mut out = std::mem::take(&mut self.warnings);
        if let Some((rec, at)) = self.cut {
            warn!(table = %self.name, record = rec, at, read, declared = self.header.declared, "dbase table cut off");
            let of = if self.header.declared > 0 {
                format!(" of the {} it declares", self.header.declared)
            } else {
                String::new()
            };
            out.push(format!(
                "{} is cut off at record {rec} (byte {at}){of}; the {read} complete records before it were read",
                self.name
            ));
        }
        out
    }

    pub fn columns(&self) -> Vec<Column> {
        self.shown
            .iter()
            .map(|&i| Column {
                name: self.names[i].clone(),
                ..Column::default()
            })
            .collect()
    }
}

fn is_memo(f: &Field, h: &Header) -> bool {
    f.ty == b'M' || (f.ty == b'B' && !h.visual_foxpro())
}

/// Up to 64 KiB of the table's text fields, one line per cell, to choose the encoding.
fn text_sample(data: &[u8], h: &Header) -> Vec<u8> {
    let mut out = Vec::new();
    let text: Vec<&Field> = h.fields.iter().filter(|f| f.ty == b'C').collect();
    for f in &h.fields {
        out.extend_from_slice(&f.raw_name);
        out.push(b'\n');
    }
    let mut pos = h.header_len;
    while pos + h.record_len <= data.len() && out.len() < 64 * 1024 {
        let rec = &data[pos..pos + h.record_len];
        for f in &text {
            if let Some(b) = rec.get(f.offset..f.offset + f.len) {
                let b = b.trim_ascii_end();
                if !b.is_ascii() {
                    out.extend_from_slice(b);
                    out.push(b'\n');
                }
            }
        }
        pos += h.record_len;
    }
    out
}

/// A numeric cell as written (`  12.50` -> `12.50`, `.5` -> `0.5`); blank, `*` overflow
/// marks and text that is no number are null and text.
fn number(s: &str) -> V {
    let s = s.trim();
    if s.is_empty() || s.bytes().all(|b| b == b'*') || s == "-" || s == "." {
        return V::Null;
    }
    let s = s.strip_prefix('+').unwrap_or(s);
    let fixed = if let Some(r) = s.strip_prefix("-.") {
        format!("-0.{r}")
    } else if let Some(r) = s.strip_prefix('.') {
        format!("0.{r}")
    } else {
        s.to_string()
    };
    match fixed.parse::<f64>() {
        Ok(v) if v.is_finite() => {
            // Integers keep no fraction; decimals stay as written.
            if fixed.contains(['e', 'E']) {
                V::Num(num_text(v))
            } else {
                V::Num(fixed)
            }
        }
        _ => V::Str(s.to_string()),
    }
}

/// `YYYYMMDD` as ISO 8601; blank or zero dates are null, other text stays as written.
fn date(s: &str) -> V {
    let s = s.trim();
    if s.is_empty() || s.bytes().all(|b| b == b'0') {
        return V::Null;
    }
    if s.len() == 8 && s.bytes().all(|b| b.is_ascii_digit()) {
        let (y, m, d) = (&s[..4], &s[4..6], &s[6..]);
        if let (Ok(y), Ok(m), Ok(d)) = (y.parse::<i32>(), m.parse::<u32>(), d.parse::<u32>()) {
            if let Some(date) = chrono::NaiveDate::from_ymd_opt(y, m, d) {
                return V::Str(date.to_string());
            }
        }
    }
    V::Str(s.to_string())
}

/// Reads a dBase table on its own (with its `.cpg` and memo file when given).
pub(crate) fn read_table(layer: &Layer<'_>, cfg: &PreprocessingConfig) -> Result<Read> {
    let data = layer.dbf.unwrap_or_default();
    let name = layer.name.unwrap_or("table.dbf");
    let base = name.rsplit(['/', '\\']).next().unwrap_or(name);
    let mut t = Table::open(data, base, layer.cpg, layer.memo, cfg)?;
    let cols = t.columns();
    let mut rows = Rows::named(
        "dBase",
        cols.iter().map(|c| c.name.clone()).collect(),
        false,
        cfg,
    );
    let mut read = 0usize;
    let mut full = false;
    while let Some((n, cells)) = t.next_record() {
        read += 1;
        if full {
            rows.skip(1);
            continue;
        }
        full = !rows.push_record(&cells, n);
    }
    if t.deleted > 0 {
        debug!(
            table = base,
            deleted = t.deleted,
            "deleted dbase records left out"
        );
    }
    rows.warnings.extend(t.finish_warnings(read));
    Ok(Read {
        rows,
        columns: Columns {
            format: "dBase",
            cols,
        },
        encoding: t.decision,
        records: read,
        notes: Vec::new(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn numbers_and_dates_as_written() {
        assert_eq!(number("  12.50"), V::Num("12.50".into()));
        assert_eq!(number(".5"), V::Num("0.5".into()));
        assert_eq!(number("-.5"), V::Num("-0.5".into()));
        assert_eq!(number("****"), V::Null);
        assert_eq!(number(""), V::Null);
        assert_eq!(date("20240501"), V::Str("2024-05-01".into()));
        assert_eq!(date("        "), V::Null);
        assert_eq!(date("00000000"), V::Null);
    }

    #[test]
    fn code_pages_by_name_and_number() {
        assert_eq!(cpg_encoding(b"UTF-8"), Some(oa_charset::encoding_rs::UTF_8));
        assert_eq!(
            cpg_encoding(b"CP949\r\n"),
            Some(oa_charset::encoding_rs::EUC_KR)
        );
        assert_eq!(cpg_encoding(b"65001"), Some(oa_charset::encoding_rs::UTF_8));
        assert_eq!(
            cpg_encoding(b"1251"),
            Some(oa_charset::encoding_rs::WINDOWS_1251)
        );
        assert_eq!(ldid_label(0x79), Some("euc-kr"));
        assert_eq!(ldid_label(0x57), None);
    }
}
