//! Pure-Rust, read-only SQLite 3 database reader: parses `sqlite_schema`, traverses
//! table B-trees (interior, leaf and overflow pages), decodes all SQLite record serial
//! types, and turns tables, rows and declared foreign keys into a grounded [`Graph`]
//! with zero C dependencies and zero model calls.

use std::collections::{BTreeMap, HashMap, HashSet};

use serde_json::Value;
use tracing::info;

use crate::graph::{clip_chars, Graph};
use crate::Locator;

pub const SQLITE_MAGIC: &[u8; 16] = b"SQLite format 3\0";
pub const SQLITE_MIME: &str = "application/vnd.sqlite3";

pub(crate) const MAX_ROWS_PER_TABLE: usize = 10_000;
pub(crate) const MAX_TOTAL_ROWS: usize = 50_000;
const MAX_PAYLOAD_BYTES: usize = 4 << 20;
const MAX_BTREE_DEPTH: usize = 64;

/// True when `data` opens with the 16-byte SQLite 3 database header magic.
pub fn is_sqlite(data: &[u8]) -> bool {
    data.len() >= 100 && &data[..16] == SQLITE_MAGIC
}

#[derive(Debug, Clone, Copy)]
struct Header {
    page_size: usize,
    usable_size: usize,
    encoding: u32,
}

impl Header {
    fn parse(data: &[u8]) -> crate::Result<Self> {
        if !is_sqlite(data) {
            return Err(crate::malformed("sqlite", "missing SQLite 3 header"));
        }
        let raw_ps = u16::from_be_bytes([data[16], data[17]]);
        let page_size = if raw_ps == 1 { 65536 } else { raw_ps as usize };
        if !(512..=65536).contains(&page_size) || !page_size.is_power_of_two() {
            return Err(crate::malformed(
                "sqlite",
                format!("invalid page size {page_size}"),
            ));
        }
        let reserved = data[20] as usize;
        if reserved >= page_size || page_size - reserved < 480 {
            return Err(crate::malformed("sqlite", "invalid usable page size"));
        }
        let encoding = u32::from_be_bytes([data[56], data[57], data[58], data[59]]);
        Ok(Header {
            page_size,
            usable_size: page_size - reserved,
            encoding: if encoding == 0 { 1 } else { encoding },
        })
    }

    fn page<'a>(&self, data: &'a [u8], page_no: u32) -> Option<&'a [u8]> {
        if page_no == 0 {
            return None;
        }
        let start = (page_no as usize - 1).checked_mul(self.page_size)?;
        let end = start.checked_add(self.page_size)?;
        data.get(start..end)
    }
}

/// Decodes a SQLite 1..9 byte big-endian varint, returning `(value, bytes_read)`.
fn read_varint(buf: &[u8]) -> Option<(u64, usize)> {
    let mut val = 0u64;
    for (i, &b) in buf.iter().take(9).enumerate() {
        if i == 8 {
            val = (val << 8) | (b as u64);
            return Some((val, 9));
        }
        val = (val << 7) | ((b & 0x7F) as u64);
        if b & 0x80 == 0 {
            return Some((val, i + 1));
        }
    }
    None
}

#[derive(Debug, Clone)]
pub(crate) enum SqlVal {
    Null,
    Int(i64),
    Float(f64),
    Bool(bool),
    Text(String),
    Blob(usize),
    Binary(Vec<u8>),
}

impl SqlVal {
    pub(crate) fn as_str_lossy(&self) -> Option<String> {
        match self {
            SqlVal::Null | SqlVal::Blob(_) | SqlVal::Binary(_) => None,
            SqlVal::Int(i) => Some(i.to_string()),
            SqlVal::Bool(b) => Some(b.to_string()),
            SqlVal::Float(f) => Some(f.to_string()),
            SqlVal::Text(s) => Some(s.clone()),
        }
    }

    pub(crate) fn to_json(&self) -> Option<Value> {
        match self {
            SqlVal::Null => None,
            SqlVal::Int(i) => Some(Value::from(*i)),
            SqlVal::Bool(b) => Some(Value::from(*b)),
            SqlVal::Float(f) => serde_json::Number::from_f64(*f).map(Value::Number),
            SqlVal::Text(s) => Some(Value::from(clip_chars(s, 500))),
            SqlVal::Binary(b) => Some(Value::from(format!("<blob {} bytes>", b.len()))),
            SqlVal::Blob(n) => Some(Value::from(format!("<blob {n} bytes>"))),
        }
    }
}

fn decode_text(bytes: &[u8], encoding: u32) -> String {
    match encoding {
        2 => {
            let units: Vec<u16> = bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| u16::from_le_bytes(*c))
                .collect();
            String::from_utf16_lossy(&units)
        }
        3 => {
            let units: Vec<u16> = bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| u16::from_be_bytes(*c))
                .collect();
            String::from_utf16_lossy(&units)
        }
        _ => String::from_utf8_lossy(bytes).into_owned(),
    }
}

fn read_signed_be(bytes: &[u8]) -> i64 {
    let mut val: i64 = if bytes[0] & 0x80 != 0 { -1 } else { 0 };
    for &b in bytes {
        val = (val << 8) | (b as i64);
    }
    val
}

fn decode_record(payload: &[u8], encoding: u32) -> Option<Vec<SqlVal>> {
    let (hdr_len_u64, mut hpos) = read_varint(payload)?;
    let hdr_len = usize::try_from(hdr_len_u64).ok()?;
    if hdr_len > payload.len() || hpos > hdr_len {
        return None;
    }
    let mut serials = Vec::new();
    while hpos < hdr_len {
        let (st, n) = read_varint(&payload[hpos..hdr_len])?;
        hpos += n;
        serials.push(st);
    }
    let mut dpos = hdr_len;
    let mut out = Vec::with_capacity(serials.len());
    for st in serials {
        let v = match st {
            0 => SqlVal::Null,
            1 => {
                let b = payload.get(dpos..dpos + 1)?;
                dpos += 1;
                SqlVal::Int(b[0] as i8 as i64)
            }
            2 => {
                let b = payload.get(dpos..dpos + 2)?;
                dpos += 2;
                SqlVal::Int(i16::from_be_bytes([b[0], b[1]]) as i64)
            }
            3 => {
                let b = payload.get(dpos..dpos + 3)?;
                dpos += 3;
                SqlVal::Int(read_signed_be(b))
            }
            4 => {
                let b = payload.get(dpos..dpos + 4)?;
                dpos += 4;
                SqlVal::Int(i32::from_be_bytes([b[0], b[1], b[2], b[3]]) as i64)
            }
            5 => {
                let b = payload.get(dpos..dpos + 6)?;
                dpos += 6;
                SqlVal::Int(read_signed_be(b))
            }
            6 => {
                let b = payload.get(dpos..dpos + 8)?;
                dpos += 8;
                SqlVal::Int(i64::from_be_bytes([
                    b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
                ]))
            }
            7 => {
                let b = payload.get(dpos..dpos + 8)?;
                dpos += 8;
                SqlVal::Float(f64::from_be_bytes([
                    b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
                ]))
            }
            8 => SqlVal::Int(0),
            9 => SqlVal::Int(1),
            10 | 11 => SqlVal::Null,
            n if n >= 12 && n % 2 == 0 => {
                let len = usize::try_from((n - 12) / 2).ok()?;
                let bytes = payload.get(dpos..dpos.checked_add(len)?)?;
                dpos += len;
                SqlVal::Binary(bytes.to_vec())
            }
            n => {
                let len = usize::try_from((n - 13) / 2).ok()?;
                let b = payload.get(dpos..dpos.checked_add(len)?)?;
                dpos += len;
                SqlVal::Text(decode_text(b, encoding))
            }
        };
        out.push(v);
    }
    Some(out)
}

fn read_cell_payload(
    data: &[u8],
    hdr: &Header,
    page: &[u8],
    payload_off: usize,
    payload_size: usize,
    index: bool,
) -> Option<Vec<u8>> {
    if payload_size > MAX_PAYLOAD_BYTES {
        return None;
    }
    let u = hdr.usable_size;
    let x = if index {
        ((u - 12) * 64 / 255) - 23
    } else {
        u - 35
    };
    let m = ((u - 12) * 32 / 255) - 23;
    let local = if payload_size <= x {
        payload_size
    } else {
        let k = m + ((payload_size - m) % (u - 4));
        if k <= x {
            k
        } else {
            m
        }
    };
    let head = page.get(payload_off..payload_off.checked_add(local)?)?;
    if local == payload_size {
        return Some(head.to_vec());
    }
    let ov_bytes = page.get(payload_off + local..payload_off + local + 4)?;
    let mut next = u32::from_be_bytes([ov_bytes[0], ov_bytes[1], ov_bytes[2], ov_bytes[3]]);
    let mut out = Vec::with_capacity(payload_size);
    out.extend_from_slice(head);
    let mut seen: HashSet<u32> = HashSet::new();
    while out.len() < payload_size && next != 0 {
        if !seen.insert(next) {
            break;
        }
        let ov_page = hdr.page(data, next)?;
        next = u32::from_be_bytes([ov_page[0], ov_page[1], ov_page[2], ov_page[3]]);
        let need = payload_size - out.len();
        let take = need.min(u - 4);
        out.extend_from_slice(ov_page.get(4..4 + take)?);
    }
    (out.len() == payload_size).then_some(out)
}

#[allow(clippy::too_many_arguments)]
fn walk_table_btree(
    data: &[u8],
    hdr: &Header,
    page_no: u32,
    index: bool,
    depth: usize,
    visited: &mut HashSet<u32>,
    limit: usize,
    out: &mut Vec<(i64, Vec<SqlVal>)>,
    incomplete: &mut bool,
) {
    if depth >= MAX_BTREE_DEPTH || !visited.insert(page_no) || out.len() >= limit {
        *incomplete = true;
        return;
    }
    let Some(page) = hdr.page(data, page_no) else {
        *incomplete = true;
        return;
    };
    let page = &page[..hdr.usable_size];
    let h = if page_no == 1 { 100 } else { 0 };
    let interior = match (index, page[h]) {
        (true, 2) | (false, 5) => true,
        (true, 10) | (false, 13) => false,
        _ => {
            *incomplete = true;
            return;
        }
    };
    let count = u16::from_be_bytes([page[h + 3], page[h + 4]]) as usize;
    let pointers = h + if interior { 12 } else { 8 };
    for i in 0..count {
        if out.len() >= limit {
            *incomplete = true;
            return;
        }
        let mut read = || -> Option<()> {
            let pos = pointers + i * 2;
            let mut off = u16::from_be_bytes(page.get(pos..pos + 2)?.try_into().ok()?) as usize;
            if off < pointers + 2 * count {
                return None;
            }
            if interior {
                let child = u32::from_be_bytes(page.get(off..off + 4)?.try_into().ok()?);
                walk_table_btree(
                    data,
                    hdr,
                    child,
                    index,
                    depth + 1,
                    visited,
                    limit,
                    out,
                    incomplete,
                );
                if !index {
                    return Some(());
                }
                off += 4;
            }
            if out.len() >= limit {
                return None;
            }
            let (size, n) = read_varint(page.get(off..)?)?;
            off += n;
            let rowid = if index {
                0
            } else {
                let (id, n) = read_varint(page.get(off..)?)?;
                off += n;
                id as i64
            };
            let payload = read_cell_payload(data, hdr, page, off, size.try_into().ok()?, index)?;
            out.push((rowid, decode_record(&payload, hdr.encoding)?));
            Some(())
        };
        if read().is_none() {
            *incomplete = true;
        }
    }
    if interior {
        let child = u32::from_be_bytes(page[h + 8..h + 12].try_into().unwrap());
        walk_table_btree(
            data,
            hdr,
            child,
            index,
            depth + 1,
            visited,
            limit,
            out,
            incomplete,
        );
    }
}

// ---------------------------------------------------------------------------------------
// CREATE TABLE DDL parser
// ---------------------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub(crate) struct ForeignKey {
    pub cols: Vec<String>,
    pub ref_table: String,
    pub ref_cols: Option<Vec<String>>,
}

#[derive(Debug, Clone)]
pub(crate) struct TableDef {
    pub name: String,
    pub cols: Vec<String>,
    pub pk_cols: Vec<String>,
    pub without_rowid: bool,
    pub collated: Vec<String>,
    pub rowid_alias: Option<usize>,
    pub fks: Vec<ForeignKey>,
}

pub(crate) fn unquote_ident(s: &str) -> String {
    let t = s.trim();
    if t.len() >= 2
        && ((t.starts_with('"') && t.ends_with('"'))
            || (t.starts_with('`') && t.ends_with('`'))
            || (t.starts_with('[') && t.ends_with(']')))
    {
        t[1..t.len() - 1].to_string()
    } else {
        t.to_string()
    }
}

/// Splits top-level comma-separated clauses inside `(...)`, respecting nested parens and quotes.
pub(crate) fn split_top_level_commas(s: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut depth = 0usize;
    let mut quote: Option<char> = None;
    let mut chars = s.chars().peekable();
    while let Some(c) = chars.next() {
        if let Some(q) = quote {
            cur.push(c);
            if c == q {
                if chars.peek() == Some(&q) {
                    cur.push(chars.next().unwrap());
                } else {
                    quote = None;
                }
            }
            continue;
        }
        match c {
            '\'' | '"' | '`' => {
                quote = Some(c);
                cur.push(c);
            }
            '[' => {
                quote = Some(']');
                cur.push(c);
            }
            '(' => {
                depth += 1;
                cur.push(c);
            }
            ')' => {
                depth = depth.saturating_sub(1);
                cur.push(c);
            }
            ',' if depth == 0 => {
                out.push(std::mem::take(&mut cur));
            }
            '-' if chars.peek() == Some(&'-') => {
                // Skip `--` line comments.
                for ch in chars.by_ref() {
                    if ch == '\n' {
                        cur.push(' ');
                        break;
                    }
                }
            }
            _ => cur.push(c),
        }
    }
    if !cur.trim().is_empty() {
        out.push(cur);
    }
    out
}

/// Parses `REFERENCES target [(col)]` inside a clause.
fn parse_references(clause: &str) -> Option<(String, Option<Vec<String>>)> {
    let upper = clause.to_ascii_uppercase();
    let idx = upper.find("REFERENCES")?;
    let after = clause[idx + "REFERENCES".len()..].trim_start();
    let (mut table_tok, mut rest) = take_ident(after)?;
    // `schema.table`: the last part names the table.
    while let Some(next) = rest.strip_prefix('.') {
        let Some((t, r)) = take_ident(next) else {
            break;
        };
        (table_tok, rest) = (t, r);
    }
    let rest = rest.trim_start();
    let ref_col = if rest.starts_with('(') {
        Some(paren_idents(rest))
    } else {
        None
    };
    Some((unquote_ident(table_tok), ref_col))
}

pub(crate) fn take_ident(s: &str) -> Option<(&str, &str)> {
    let s = s.trim_start();
    if s.is_empty() {
        return None;
    }
    let first = s.as_bytes()[0];
    if matches!(first, b'"' | b'`' | b'[') {
        let close = if first == b'[' { b']' } else { first };
        let end = s[1..].find(close as char)? + 2;
        return Some((&s[..end], &s[end..]));
    }
    let end = s
        .find(|c: char| !c.is_alphanumeric() && c != '_' && c != '$')
        .unwrap_or(s.len());
    (end > 0).then_some((&s[..end], &s[end..]))
}

/// A table-level constraint, as written in `CREATE TABLE` or `ALTER TABLE ... ADD`.
pub(crate) enum Constraint {
    ForeignKey(ForeignKey),
    PrimaryKey(Vec<String>),
    /// `UNIQUE`, `CHECK`, `EXCLUDE`, a MySQL `KEY`/`INDEX`: nothing rows link by.
    Other,
}

/// `rest` after the case-insensitive word `word` and the blanks after it.
pub(crate) fn strip_word<'a>(s: &'a str, word: &str) -> Option<&'a str> {
    let head = s.get(..word.len())?;
    let rest = &s[word.len()..];
    (head.eq_ignore_ascii_case(word)
        && rest
            .chars()
            .next()
            .is_none_or(|c| c.is_whitespace() || c == '(' || c == '`' || c == '"'))
    .then(|| rest.trim_start())
}

/// The identifiers inside the first `( ... )` of `s`.
fn paren_idents(s: &str) -> Vec<String> {
    let Some(p1) = s.find('(') else {
        return Vec::new();
    };
    let Some(p2) = closing_paren(s, p1) else {
        return Vec::new();
    };
    split_top_level_commas(&s[p1 + 1..p2])
        .iter()
        .filter_map(|c| take_ident(c).map(|(id, _)| unquote_ident(id)))
        .collect()
}

/// Reads one table-level constraint; `None` when `item` is a column definition.
pub(crate) fn parse_table_constraint(item: &str) -> Option<Constraint> {
    let named = strip_word(item, "CONSTRAINT");
    let body = named
        .map(|after| {
            take_ident(after)
                .map(|(_, r)| r.trim_start())
                .unwrap_or(after)
        })
        .unwrap_or(item);
    if let Some(rest) = strip_word(body, "FOREIGN").and_then(|r| strip_word(r, "KEY")) {
        let cols = paren_idents(rest);
        let fk = (!cols.is_empty()).then_some(cols).and_then(|cols| {
            let close = closing_paren(rest, rest.find('(')?)?;
            let (ref_table, ref_col) = parse_references(&rest[close + 1..])?;
            Some(ForeignKey {
                cols,
                ref_table,
                ref_cols: ref_col,
            })
        });
        return Some(fk.map_or(Constraint::Other, Constraint::ForeignKey));
    }
    if let Some(rest) = strip_word(body, "PRIMARY").and_then(|r| strip_word(r, "KEY")) {
        return Some(Constraint::PrimaryKey(paren_idents(rest)));
    }
    if ["UNIQUE", "CHECK", "EXCLUDE"]
        .iter()
        .any(|w| strip_word(body, w).is_some())
    {
        return Some(Constraint::Other);
    }
    // MySQL indexes: `KEY idx (a)`, `INDEX (a)`, `FULLTEXT KEY ft (b)`; a column named
    // `key` has a type after it (`key varchar(10)`), never a blank and then `(`.
    for w in ["KEY", "INDEX", "FULLTEXT", "SPATIAL"] {
        if let Some(rest) = strip_word(body, w) {
            let rest = strip_word(rest, "KEY")
                .or_else(|| strip_word(rest, "INDEX"))
                .unwrap_or(rest);
            let index = rest.starts_with(['(', '`', '"'])
                || take_ident(rest).is_some_and(|(_, r)| {
                    r.starts_with(char::is_whitespace) && r.trim_start().starts_with('(')
                });
            if index {
                return Some(Constraint::Other);
            }
        }
    }
    named.map(|_| Constraint::Other)
}

/// The byte index of the `)` that closes the `(` at `open`, skipping quoted text.
pub(crate) fn closing_paren(s: &str, open: usize) -> Option<usize> {
    let mut depth = 0usize;
    let mut quote: Option<u8> = None;
    for (i, &c) in s.as_bytes().iter().enumerate().skip(open) {
        if let Some(q) = quote {
            if c == q {
                quote = None;
            }
            continue;
        }
        match c {
            b'[' => quote = Some(b']'),
            b'\'' | b'"' | b'`' => quote = Some(c),
            b'(' => depth += 1,
            b')' => {
                depth = depth.checked_sub(1)?;
                if depth == 0 {
                    return Some(i);
                }
            }
            _ => {}
        }
    }
    None
}

pub(crate) fn parse_create_table(name: &str, sql: &str) -> TableDef {
    let mut integer_alias_candidates = Vec::new();
    let mut def = TableDef {
        name: name.to_string(),
        cols: Vec::new(),
        pk_cols: Vec::new(),
        without_rowid: false,
        collated: Vec::new(),
        rowid_alias: None,
        fks: Vec::new(),
    };
    let Some(open) = sql.find('(') else {
        return def;
    };
    // The body ends at its own `)`: a `PARTITION BY RANGE (...)` or MySQL partition list
    // after it holds no columns.
    let Some(close) = closing_paren(sql, open) else {
        return def;
    };
    let tail_upper = sql[close + 1..].to_ascii_uppercase();
    let without_rowid = tail_upper
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .contains("WITHOUT ROWID");
    def.without_rowid = without_rowid;
    let body = &sql[open + 1..close];
    for raw_item in split_top_level_commas(body) {
        let item = raw_item.trim();
        if item.is_empty() {
            continue;
        }
        match parse_table_constraint(item) {
            Some(Constraint::ForeignKey(fk)) => {
                def.fks.push(fk);
                continue;
            }
            Some(Constraint::PrimaryKey(cols)) => {
                if item.to_ascii_uppercase().contains("COLLATE") {
                    def.collated.extend(cols.iter().cloned());
                }
                def.pk_cols.extend(cols);
                continue;
            }
            Some(Constraint::Other) => continue,
            None => {}
        }
        // Column definition.
        let Some((col_tok, rest)) = take_ident(item) else {
            continue;
        };
        let col_name = unquote_ident(col_tok);
        let col_idx = def.cols.len();
        def.cols.push(col_name.clone());
        let rest_upper = rest.to_ascii_uppercase();
        if rest_upper.contains("COLLATE") {
            def.collated.push(col_name.clone());
        }
        if rest_upper.split_whitespace().next() == Some("INTEGER")
            && !rest_upper.contains("PRIMARY KEY DESC")
        {
            integer_alias_candidates.push(col_idx);
        }
        if rest_upper.contains("PRIMARY KEY") {
            def.pk_cols.push(col_name.clone());
        }
        if let Some((ref_table, ref_col)) = parse_references(rest) {
            def.fks.push(ForeignKey {
                cols: vec![col_name],
                ref_table,
                ref_cols: ref_col,
            });
        }
    }
    if !without_rowid && def.pk_cols.len() == 1 {
        def.rowid_alias = integer_alias_candidates
            .into_iter()
            .find(|&i| def.cols[i].eq_ignore_ascii_case(&def.pk_cols[0]));
    }
    def
}

// ---------------------------------------------------------------------------------------
// Naming & graph building
// ---------------------------------------------------------------------------------------

pub use oa_names::{fk_relation_name, singularize, table_entity_type, ROW_NAME_COLUMNS};

/// Name columns in other languages, tried after [`ROW_NAME_COLUMNS`] when naming a row.
const LOCAL_NAME_COLUMNS: &[&str] = &["이름", "성명", "名前", "氏名", "姓名", "名称", "nombre"];

pub(crate) fn pick_row_name(
    cols: &[String],
    vals: &[SqlVal],
    pk_cols: &[String],
    ty: &str,
    rowid: i64,
) -> String {
    for wanted in ROW_NAME_COLUMNS.iter().chain(LOCAL_NAME_COLUMNS) {
        if let Some(i) = cols.iter().position(|c| c.eq_ignore_ascii_case(wanted)) {
            if let Some(s) = vals.get(i).and_then(SqlVal::as_str_lossy) {
                let s = s.trim();
                if !s.is_empty() {
                    return clip_chars(s, 120);
                }
            }
        }
    }
    // Try primary key value if non-empty.
    if let Some(pk) = pk_cols.first() {
        if let Some(i) = cols.iter().position(|c| c.eq_ignore_ascii_case(pk)) {
            if let Some(s) = vals.get(i).and_then(SqlVal::as_str_lossy) {
                let s = s.trim();
                if !s.is_empty() {
                    return format!("{ty} {s}");
                }
            }
        }
    }
    format!("{ty} #{rowid}")
}

fn key_value(v: &SqlVal) -> Option<Value> {
    match v {
        SqlVal::Binary(bytes) => {
            use base64::Engine;
            Some(
                serde_json::json!({"base64":base64::engine::general_purpose::STANDARD.encode(bytes)}),
            )
        }
        SqlVal::Text(s) => Some(Value::String(s.clone())),
        SqlVal::Int(n) => Some((*n).into()),
        SqlVal::Float(f) => serde_json::Number::from_f64(*f).map(Value::Number),
        _ => None,
    }
}
fn key_tuple(vals: &[SqlVal], indices: &[usize]) -> Option<Vec<Value>> {
    indices.iter().map(|&i| key_value(vals.get(i)?)).collect()
}

/// Reads a SQLite 3 database into a deterministic [`Graph`] of row entities and
/// foreign-key relations (plus schema nodes for empty tables and views).
pub fn extract(data: &[u8], file: Option<&str>) -> crate::Result<Graph> {
    let started = std::time::Instant::now();
    let hdr = Header::parse(data)?;
    let mut schema_rows = Vec::new();
    let mut schema_trunc = false;
    walk_table_btree(
        data,
        &hdr,
        1,
        false,
        0,
        &mut HashSet::new(),
        MAX_ROWS_PER_TABLE,
        &mut schema_rows,
        &mut schema_trunc,
    );
    let mut tables: Vec<(TableDef, u32)> = Vec::new();
    let mut views: Vec<(String, String)> = Vec::new();
    for (_, vals) in schema_rows {
        let kind = vals
            .first()
            .and_then(SqlVal::as_str_lossy)
            .unwrap_or_default();
        let name = vals
            .get(1)
            .and_then(SqlVal::as_str_lossy)
            .unwrap_or_default();
        let rootpage = match vals.get(3) {
            Some(SqlVal::Int(r)) if *r > 0 => *r as u32,
            _ => 0,
        };
        let sql = vals
            .get(4)
            .and_then(SqlVal::as_str_lossy)
            .unwrap_or_default();
        if name.is_empty() || name.starts_with("sqlite_") {
            continue;
        }
        match kind.as_str() {
            "table" if rootpage > 0 => {
                tables.push((parse_create_table(&name, &sql), rootpage));
            }
            "view" => views.push((name, sql)),
            _ => {}
        }
    }

    let mut g = Graph::default();
    let mut total_rows = 0usize;
    if schema_trunc {
        g.warnings.push("sqlite_schema incomplete".into());
    }
    let mut records = HashMap::new();
    // Also track tables that had zero rows so schema-only DBs still emit Table entities.
    let mut table_nodes: HashMap<String, String> = HashMap::new();
    let mut empty_tables: Vec<TableDef> = Vec::new();

    for (tdef, rootpage) in &tables {
        let remaining = MAX_TOTAL_ROWS.saturating_sub(total_rows);
        if remaining == 0 {
            g.warnings.push(format!(
                "sqlite row limit ({MAX_TOTAL_ROWS}) reached; table `{}` skipped",
                tdef.name
            ));
            continue;
        }
        let mut rows = Vec::new();
        let mut trunc = false;
        walk_table_btree(
            data,
            &hdr,
            *rootpage,
            tdef.without_rowid,
            0,
            &mut HashSet::new(),
            remaining.min(MAX_ROWS_PER_TABLE),
            &mut rows,
            &mut trunc,
        );
        if trunc {
            g.warnings.push(format!(
                "sqlite table `{}` incomplete after {} readable rows (limit or unreadable page/record)",
                tdef.name,
                rows.len()
            ));
        }
        total_rows += rows.len();

        if rows.is_empty() {
            let loc = Locator {
                sheet: Some(tdef.name.clone()),
                ..Locator::default()
            };
            let tk = g.node(
                format!("table:{}", tdef.name.to_ascii_lowercase()),
                "Table",
                &tdef.name,
                &loc,
                &format!("CREATE TABLE {}", tdef.name),
            );
            if !tdef.cols.is_empty() {
                g.prop(&tk, "columns", tdef.cols.join(", "));
            }
            table_nodes.insert(tdef.name.to_ascii_lowercase(), tk);
            empty_tables.push(tdef.clone());
            continue;
        }

        let ty = table_entity_type(&tdef.name);
        let t_low = tdef.name.to_ascii_lowercase();
        let storage_order = if tdef.without_rowid {
            let primary: Option<Vec<_>> = tdef
                .pk_cols
                .iter()
                .map(|p| tdef.cols.iter().position(|c| c.eq_ignore_ascii_case(p)))
                .collect();
            let Some(mut order) = primary.filter(|p| !p.is_empty()) else {
                g.warnings
                    .push(format!("unreadable primary key in {}", tdef.name));
                continue;
            };
            let remaining: Vec<_> = (0..tdef.cols.len())
                .filter(|i| !order.contains(i))
                .collect();
            order.extend(remaining);
            Some(order)
        } else {
            None
        };
        for (rowid, mut vals) in rows {
            if let Some(idx) = tdef.rowid_alias {
                if idx < vals.len() && matches!(vals[idx], SqlVal::Null) {
                    vals[idx] = SqlVal::Int(rowid);
                }
            }
            let mut pointer = None;
            if let Some(order) = &storage_order {
                if vals.len() < tdef.pk_cols.len() || vals.len() > order.len() {
                    g.warnings
                        .push(format!("unreadable record in {}", tdef.name));
                    continue;
                }
                let key: Option<Vec<_>> = tdef
                    .pk_cols
                    .iter()
                    .zip(&vals)
                    .map(|(col, v)| Some((col, key_value(v)?)))
                    .collect();
                let Some(key) = key else {
                    g.warnings
                        .push(format!("unsupported primary key in {}", tdef.name));
                    continue;
                };
                pointer = Some(serde_json::to_string(&key).unwrap());
                let mut logical = vec![SqlVal::Null; tdef.cols.len()];
                for (&i, v) in order.iter().zip(vals) {
                    logical[i] = v;
                }
                vals = logical;
            }
            let loc = Locator {
                sheet: Some(tdef.name.clone()),
                pointer: pointer.clone(),
                line: u32::try_from(rowid).ok().filter(|&r| r > 0),
                ..Locator::default()
            };
            let name = pick_row_name(&tdef.cols, &vals, &tdef.pk_cols, &ty, rowid);
            let quote: String = tdef
                .cols
                .iter()
                .zip(vals.iter())
                .filter_map(|(c, v)| v.as_str_lossy().map(|s| format!("{c}={s}")))
                .collect::<Vec<_>>()
                .join(", ");
            let quote = clip_chars(&quote, 240);
            let key = format!(
                "row:{t_low}:{}",
                pointer.unwrap_or_else(|| rowid.to_string())
            );
            let nk = g.node(key, &ty, &name, &loc, &quote);
            g.prop(&nk, "table", tdef.name.as_str());
            for (c, v) in tdef.cols.iter().zip(vals.iter()) {
                if let Some(jv) = v.to_json() {
                    if c.eq_ignore_ascii_case("name") {
                        continue;
                    }
                    g.prop(&nk, c, jv);
                }
            }
            records
                .entry(t_low.clone())
                .or_insert_with(Vec::new)
                .push((nk, vals, loc, quote));
        }
    }

    for (child, _) in &tables {
        let Some(rows) = records.get(&child.name.to_ascii_lowercase()) else {
            continue;
        };
        for fk in &child.fks {
            let parent = tables
                .iter()
                .map(|(t, _)| t)
                .find(|t| t.name.eq_ignore_ascii_case(&fk.ref_table));
            let targets = fk
                .ref_cols
                .as_deref()
                .or_else(|| parent.map(|t| t.pk_cols.as_slice()))
                .unwrap_or_default();
            let positions = |t: &TableDef, names: &[String]| -> Option<Vec<usize>> {
                names
                    .iter()
                    .map(|n| t.cols.iter().position(|c| c.eq_ignore_ascii_case(n)))
                    .collect()
            };
            let mut index = HashMap::new();
            let mut comparable = false;
            if let Some(p) = parent {
                if let Some(indices) = positions(p, targets) {
                    comparable = targets.len() == fk.cols.len()
                        && !targets
                            .iter()
                            .any(|n| p.collated.iter().any(|c| c.eq_ignore_ascii_case(n)));
                    for (nk, vals, _, _) in records
                        .get(&p.name.to_ascii_lowercase())
                        .into_iter()
                        .flatten()
                    {
                        if let Some(tuple) = key_tuple(vals, &indices) {
                            index
                                .entry(tuple)
                                .and_modify(|id| *id = None)
                                .or_insert(Some(nk));
                        }
                    }
                }
            }
            let source = positions(child, &fk.cols);
            let mut misses = BTreeMap::new();
            for (nk, vals, loc, quote) in rows {
                if source.as_ref().is_some_and(|idx| {
                    idx.iter()
                        .any(|&i| matches!(vals.get(i), None | Some(SqlVal::Null)))
                }) {
                    continue;
                }
                let tuple = source.as_ref().and_then(|idx| key_tuple(vals, idx));
                let reason = match tuple.and_then(|k| index.get(&k)) {
                    _ if !comparable => "missing target or unsupported key comparison",
                    Some(Some(to)) => {
                        g.edge(
                            &fk_relation_name(&fk.cols.join("_"), &fk.ref_table),
                            nk,
                            to,
                            loc,
                            quote,
                        );
                        continue;
                    }
                    Some(None) => "ambiguous target",
                    None => "no matching target or unsupported key value",
                };
                *misses.entry(reason).or_insert(0usize) += 1;
            }
            for (reason, count) in misses {
                g.warnings.push(format!(
                    "sqlite {}({}) -> {}({}): {reason} ({count} affected)",
                    child.name,
                    fk.cols.join(", "),
                    fk.ref_table,
                    targets.join(", ")
                ));
            }
        }
    }

    // Schema-level FK edges for empty tables.
    for tdef in &empty_tables {
        let Some(from_k) = table_nodes.get(&tdef.name.to_ascii_lowercase()).cloned() else {
            continue;
        };
        let loc = Locator {
            sheet: Some(tdef.name.clone()),
            ..Locator::default()
        };
        for fk in &tdef.fks {
            let rt_low = fk.ref_table.to_ascii_lowercase();
            if !tables
                .iter()
                .any(|(t, _)| t.name.eq_ignore_ascii_case(&fk.ref_table))
            {
                g.warnings.push(format!(
                    "sqlite {}({}) references missing table {}",
                    tdef.name,
                    fk.cols.join(", "),
                    fk.ref_table
                ));
                continue;
            }
            let to_k = table_nodes.get(&rt_low).cloned().unwrap_or_else(|| {
                g.node(
                    format!("table:{rt_low}"),
                    "Table",
                    &fk.ref_table,
                    &loc,
                    &format!("REFERENCES {}", fk.ref_table),
                )
            });
            g.edge(
                "REFERENCES",
                &from_k,
                &to_k,
                &loc,
                &format!(
                    "FOREIGN KEY ({}) REFERENCES {}",
                    fk.cols.join(", "),
                    fk.ref_table
                ),
            );
        }
    }

    // Views.
    for (vname, vsql) in views {
        let loc = Locator {
            sheet: Some(vname.clone()),
            ..Locator::default()
        };
        let vk = g.node(
            format!("view:{}", vname.to_ascii_lowercase()),
            "View",
            &vname,
            &loc,
            &clip_chars(&vsql, 240),
        );
        g.prop(&vk, "sql", clip_chars(&vsql, 500));
    }

    if let Some(f) = file.filter(|f| !f.is_empty()) {
        g.set_file(f);
    }
    if g.is_empty() {
        return Err(crate::Error::Empty("sqlite"));
    }
    info!(
        tables = tables.len(),
        rows = total_rows,
        nodes = g.nodes.len(),
        edges = g.edges.len(),
        elapsed_ms = started.elapsed().as_millis() as u64,
        "sqlite database read"
    );
    Ok(g)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_create_table_columns_pk_and_fks() {
        let sql = r#"CREATE TABLE "order_items" (
            id INTEGER PRIMARY KEY,
            order_id INTEGER NOT NULL REFERENCES orders(id),
            product_id INTEGER,
            qty INTEGER,
            FOREIGN KEY (product_id) REFERENCES products(sku)
        )"#;
        let def = parse_create_table("order_items", sql);
        assert_eq!(def.cols, vec!["id", "order_id", "product_id", "qty"]);
        assert_eq!(def.pk_cols, vec!["id"]);
        assert_eq!(def.rowid_alias, Some(0));
        assert_eq!(def.fks.len(), 2);
        assert_eq!(def.fks[0].cols[0], "order_id");
        assert_eq!(def.fks[0].ref_table, "orders");
        assert_eq!(
            def.fks[0].ref_cols.as_ref().map(|cols| cols[0].as_str()),
            Some("id")
        );
        assert_eq!(def.fks[1].cols[0], "product_id");
        assert_eq!(def.fks[1].ref_table, "products");
        assert_eq!(
            def.fks[1].ref_cols.as_ref().map(|cols| cols[0].as_str()),
            Some("sku")
        );
        assert_eq!(table_entity_type("order_items"), "OrderItem");
        assert_eq!(table_entity_type("categories"), "Category");
        assert_eq!(table_entity_type("people"), "Person");
    }
}
