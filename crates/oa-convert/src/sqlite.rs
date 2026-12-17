//! Pure-Rust, read-only SQLite 3 database reader: parses `sqlite_schema`, traverses
//! table B-trees (interior, leaf and overflow pages), decodes all SQLite record serial
//! types, and turns tables, rows and declared foreign keys into a grounded [`Graph`]
//! with zero C dependencies and zero model calls.

use std::collections::{HashMap, HashSet};

use serde_json::Value;
use tracing::{debug, info};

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
}

impl SqlVal {
    pub(crate) fn as_str_lossy(&self) -> Option<String> {
        match self {
            SqlVal::Null | SqlVal::Blob(_) => None,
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
                payload.get(dpos..dpos.checked_add(len)?)?;
                dpos += len;
                SqlVal::Blob(len)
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
) -> Option<Vec<u8>> {
    if payload_size > MAX_PAYLOAD_BYTES {
        return None;
    }
    let u = hdr.usable_size;
    let x = u - 35;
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
    depth: usize,
    visited: &mut HashSet<u32>,
    limit: usize,
    out: &mut Vec<(i64, Vec<SqlVal>)>,
    truncated: &mut bool,
) {
    if depth >= MAX_BTREE_DEPTH || !visited.insert(page_no) || out.len() >= limit {
        if out.len() >= limit {
            *truncated = true;
        }
        return;
    }
    let Some(page) = hdr.page(data, page_no) else {
        return;
    };
    let h_off = if page_no == 1 { 100 } else { 0 };
    if h_off + 8 > page.len() {
        return;
    }
    let ptype = page[h_off];
    let cell_count = u16::from_be_bytes([page[h_off + 3], page[h_off + 4]]) as usize;
    match ptype {
        0x0d => {
            // Leaf table B-tree page.
            let ptrs_start = h_off + 8;
            for i in 0..cell_count {
                if out.len() >= limit {
                    *truncated = true;
                    return;
                }
                let p = ptrs_start + i * 2;
                if p + 2 > page.len() {
                    break;
                }
                let cell_off = u16::from_be_bytes([page[p], page[p + 1]]) as usize;
                let Some(slice) = page.get(cell_off..) else {
                    continue;
                };
                let Some((psize_u64, n1)) = read_varint(slice) else {
                    continue;
                };
                let Some((rowid_u64, n2)) = read_varint(&slice[n1..]) else {
                    continue;
                };
                let Ok(psize) = usize::try_from(psize_u64) else {
                    continue;
                };
                if let Some(payload) = read_cell_payload(data, hdr, page, cell_off + n1 + n2, psize)
                {
                    if let Some(vals) = decode_record(&payload, hdr.encoding) {
                        out.push((rowid_u64 as i64, vals));
                    }
                }
            }
        }
        0x05 => {
            // Interior table B-tree page.
            if h_off + 12 > page.len() {
                return;
            }
            let right_most = u32::from_be_bytes([
                page[h_off + 8],
                page[h_off + 9],
                page[h_off + 10],
                page[h_off + 11],
            ]);
            let ptrs_start = h_off + 12;
            for i in 0..cell_count {
                if out.len() >= limit {
                    *truncated = true;
                    return;
                }
                let p = ptrs_start + i * 2;
                if p + 2 > page.len() {
                    break;
                }
                let cell_off = u16::from_be_bytes([page[p], page[p + 1]]) as usize;
                if cell_off + 4 > page.len() {
                    continue;
                }
                let child = u32::from_be_bytes([
                    page[cell_off],
                    page[cell_off + 1],
                    page[cell_off + 2],
                    page[cell_off + 3],
                ]);
                walk_table_btree(data, hdr, child, depth + 1, visited, limit, out, truncated);
            }
            if out.len() < limit {
                walk_table_btree(
                    data,
                    hdr,
                    right_most,
                    depth + 1,
                    visited,
                    limit,
                    out,
                    truncated,
                );
            }
        }
        _ => debug!(page_no, ptype, "non-table sqlite page skipped"),
    }
}

// ---------------------------------------------------------------------------------------
// CREATE TABLE DDL parser
// ---------------------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub(crate) struct ForeignKey {
    pub col: String,
    pub ref_table: String,
    pub ref_col: Option<String>,
}

#[derive(Debug, Clone)]
pub(crate) struct TableDef {
    pub name: String,
    pub cols: Vec<String>,
    pub pk_cols: Vec<String>,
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
fn parse_references(clause: &str) -> Option<(String, Option<String>)> {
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
    let ref_col = if let Some(r) = rest.strip_prefix('(') {
        let close = r.find(')')?;
        let first = r[..close].split(',').next()?.trim();
        Some(unquote_ident(first))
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
    let Some(p2) = s[p1 + 1..].find(')') else {
        return Vec::new();
    };
    s[p1 + 1..p1 + 1 + p2]
        .split(',')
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
        let fk = paren_idents(rest).into_iter().next().and_then(|col| {
            let close = rest.find(')')?;
            let (ref_table, ref_col) = parse_references(&rest[close + 1..])?;
            Some(ForeignKey {
                col,
                ref_table,
                ref_col,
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
    let mut def = TableDef {
        name: name.to_string(),
        cols: Vec::new(),
        pk_cols: Vec::new(),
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
    let without_rowid = tail_upper.contains("WITHOUT ROWID");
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
        if rest_upper.contains("PRIMARY KEY") {
            def.pk_cols.push(col_name.clone());
            // In SQLite, `INTEGER PRIMARY KEY` (exact type INTEGER, not INT) aliases rowid.
            let first_type = rest_upper.split_whitespace().next().unwrap_or("");
            if first_type == "INTEGER" && !without_rowid && !rest_upper.contains("DESC") {
                def.rowid_alias = Some(col_idx);
            }
        }
        if let Some((ref_table, ref_col)) = parse_references(rest) {
            def.fks.push(ForeignKey {
                col: col_name,
                ref_table,
                ref_col,
            });
        }
    }
    def
}

// ---------------------------------------------------------------------------------------
// Naming & graph building
// ---------------------------------------------------------------------------------------

/// Singular, lower-case form of an English plural (`categories` -> `category`).
pub fn singularize(word: &str) -> String {
    let w = word.to_ascii_lowercase();
    match w.as_str() {
        "people" => return "person".to_string(),
        "children" => return "child".to_string(),
        "men" => return "man".to_string(),
        "women" => return "woman".to_string(),
        "status" | "news" | "series" | "species" | "analysis" => return w,
        _ => {}
    }
    if w.len() > 4 && w.ends_with("ies") {
        format!("{}y", &w[..w.len() - 3])
    } else if w.len() > 4
        && (w.ends_with("ches")
            || w.ends_with("shes")
            || w.ends_with("xes")
            || w.ends_with("zes")
            || w.ends_with("sses"))
    {
        w[..w.len() - 2].to_string()
    } else if w.len() > 2 && w.ends_with('s') && !w.ends_with("ss") && !w.ends_with("us") {
        w[..w.len() - 1].to_string()
    } else {
        w
    }
}

/// `order_items` -> `OrderItem`, `customers` -> `Customer`.
pub fn table_entity_type(table: &str) -> String {
    let parts: Vec<&str> = table
        .split(|c: char| !c.is_alphanumeric())
        .filter(|p| !p.is_empty())
        .collect();
    if parts.is_empty() {
        return "Record".to_string();
    }
    let last = parts.len() - 1;
    let mut out = String::new();
    for (i, p) in parts.iter().enumerate() {
        let word = if i == last {
            singularize(p)
        } else {
            p.to_ascii_lowercase()
        };
        let mut chars = word.chars();
        if let Some(first) = chars.next() {
            out.extend(first.to_uppercase());
            out.push_str(chars.as_str());
        }
    }
    out
}

/// `customer_id` -> `HAS_CUSTOMER`, `author_id` -> `HAS_AUTHOR`, `org` -> `ORG`.
pub fn fk_relation_name(fk_col: &str, target_table: &str) -> String {
    let lower = fk_col.to_ascii_lowercase();
    let stem = lower
        .strip_suffix("_id")
        .or_else(|| lower.strip_suffix("id").filter(|s| s.len() >= 3))
        .unwrap_or(&lower);
    let base = if stem.is_empty() || stem == "id" {
        singularize(target_table)
    } else {
        stem.to_string()
    };
    let clean: String = base
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() {
                c.to_ascii_uppercase()
            } else {
                '_'
            }
        })
        .collect();
    let clean = clean.trim_matches('_');
    if clean.is_empty() {
        "REFERENCES".to_string()
    } else {
        format!("HAS_{clean}")
    }
}

/// Column names that hold a row's display name, best first.
pub const ROW_NAME_COLUMNS: &[&str] = &[
    "name",
    "full_name",
    "fullname",
    "title",
    "label",
    "display_name",
    "username",
    "email",
    "slug",
    "code",
    "sku",
];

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
    // (table_lower, col_lower, value_str) -> node_key
    let mut pk_index: HashMap<(String, String, String), String> = HashMap::new();
    type PendingFk = (
        String,
        String,
        String,
        String,
        Option<String>,
        Locator,
        String,
    );
    // Deferred FK links: (from_key, fk_col, fk_val, target_table, target_col, at, quote)
    let mut pending_fks: Vec<PendingFk> = Vec::new();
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
            0,
            &mut HashSet::new(),
            remaining.min(MAX_ROWS_PER_TABLE),
            &mut rows,
            &mut trunc,
        );
        if trunc {
            g.warnings.push(format!(
                "sqlite table `{}` truncated at {} rows",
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
        for (rowid, mut vals) in rows {
            if let Some(idx) = tdef.rowid_alias {
                if idx < vals.len() && matches!(vals[idx], SqlVal::Null) {
                    vals[idx] = SqlVal::Int(rowid);
                }
            }
            let loc = Locator {
                sheet: Some(tdef.name.clone()),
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
            let key = format!("row:{t_low}:{rowid}");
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
            // Index rowid + primary key + all unique-looking id columns for FK lookup.
            pk_index.insert(
                (t_low.clone(), "rowid".to_string(), rowid.to_string()),
                nk.clone(),
            );
            for (i, c) in tdef.cols.iter().enumerate() {
                let c_low = c.to_ascii_lowercase();
                let is_pk = tdef.pk_cols.iter().any(|p| p.eq_ignore_ascii_case(c)) || c_low == "id";
                if is_pk {
                    if let Some(vs) = vals.get(i).and_then(SqlVal::as_str_lossy) {
                        pk_index.insert((t_low.clone(), c_low, vs), nk.clone());
                    }
                }
            }
            // Record FK links for second pass (after all tables are indexed).
            for fk in &tdef.fks {
                if let Some(i) = tdef
                    .cols
                    .iter()
                    .position(|c| c.eq_ignore_ascii_case(&fk.col))
                {
                    if let Some(vs) = vals.get(i).and_then(SqlVal::as_str_lossy) {
                        pending_fks.push((
                            nk.clone(),
                            fk.col.clone(),
                            vs,
                            fk.ref_table.clone(),
                            fk.ref_col.clone(),
                            loc.clone(),
                            quote.clone(),
                        ));
                    }
                }
            }
        }
    }

    // Resolve row-level foreign-key edges.
    let pk_by_table: HashMap<String, String> = tables
        .iter()
        .filter_map(|(t, _)| {
            t.pk_cols
                .first()
                .map(|pk| (t.name.to_ascii_lowercase(), pk.to_ascii_lowercase()))
        })
        .collect();
    for (from_key, fk_col, fk_val, ref_table, ref_col, loc, quote) in pending_fks {
        let rt_low = ref_table.to_ascii_lowercase();
        let target_col = ref_col
            .as_deref()
            .map(str::to_ascii_lowercase)
            .or_else(|| pk_by_table.get(&rt_low).cloned())
            .unwrap_or_else(|| "id".to_string());
        let target = pk_index
            .get(&(rt_low.clone(), target_col, fk_val.clone()))
            .or_else(|| pk_index.get(&(rt_low.clone(), "rowid".to_string(), fk_val.clone())));
        if let Some(to_key) = target {
            let rel = fk_relation_name(&fk_col, &ref_table);
            g.edge(&rel, &from_key, to_key, &loc, &quote);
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
                &format!("FOREIGN KEY ({}) REFERENCES {}", fk.col, fk.ref_table),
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
        assert_eq!(def.fks[0].col, "order_id");
        assert_eq!(def.fks[0].ref_table, "orders");
        assert_eq!(def.fks[0].ref_col.as_deref(), Some("id"));
        assert_eq!(def.fks[1].col, "product_id");
        assert_eq!(def.fks[1].ref_table, "products");
        assert_eq!(def.fks[1].ref_col.as_deref(), Some("sku"));
        assert_eq!(table_entity_type("order_items"), "OrderItem");
        assert_eq!(table_entity_type("categories"), "Category");
        assert_eq!(table_entity_type("people"), "Person");
    }
}
