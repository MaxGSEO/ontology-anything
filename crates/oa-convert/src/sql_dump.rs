//! SQL scripts and database dumps (pg_dump, mysqldump, `sqlite3 .dump`, migrations) read
//! without a model: `CREATE TABLE`/`VIEW`/`FUNCTION` become `Table`, `View` and
//! `Function` nodes with `REFERENCES` and `READS_FROM` edges, and the data in `INSERT`,
//! `REPLACE` and pg_dump `COPY ... FROM stdin` blocks becomes row entities shaped like the
//! SQLite reader's, linked by their foreign keys (inline, table-level or added later by
//! `ALTER TABLE`). Every fact cites its 1-based line and table.
//!
//! A partition (`CREATE TABLE c PARTITION OF p`, `ALTER TABLE p ATTACH PARTITION c`, nested
//! ones resolved to the top table) is folded into its partitioned table, as
//! auto-ontology-mcp AOM-243 catalogues it: no `Table` node of its own, and its rows are
//! rows of the top table, with its columns and foreign keys. The top table's `Table` node
//! states `partition_key`: the columns of `PARTITION BY RANGE|LIST|HASH|KEY (...)` by name,
//! anything else (`YEAR(created)`) as its SQL text.
//!
//! The script is walked one statement at a time over slices of the input, so a dump is
//! never copied whole; what cannot be read is counted and named in the graph's warnings.

use std::collections::HashMap;

use serde_json::Value;
use tracing::{debug, info};

use crate::graph::{clip_chars, Graph, Node};
use crate::sqlite::{
    closing_paren, fk_relation_name, parse_create_table, parse_table_constraint, pick_row_name,
    split_top_level_commas, strip_word, table_entity_type, take_ident, unquote_ident, Constraint,
    ForeignKey, SqlVal, TableDef, MAX_ROWS_PER_TABLE, MAX_TOTAL_ROWS,
};
use crate::structured::Extracted;
use crate::Locator;

/// Longest row quote kept, in characters.
const MAX_ROW_QUOTE: usize = 240;

/// A byte that continues a bare word or identifier.
fn word_byte(c: u8) -> bool {
    c.is_ascii_alphanumeric() || c == b'_' || c >= 0x80
}

fn newlines(b: &[u8]) -> u32 {
    b.iter().filter(|&&c| c == b'\n').count() as u32
}

/// End (exclusive) of the quoted run that opens at `i`; `''` (and `\x` when `backslash`)
/// stay inside. An unclosed run ends with the text.
fn quoted_end(b: &[u8], i: usize, backslash: bool) -> usize {
    let q = b[i];
    let mut j = i + 1;
    while j < b.len() {
        let c = b[j];
        if c == b'\\' && backslash {
            j += 2;
            continue;
        }
        if c == q {
            if b.get(j + 1) == Some(&q) {
                j += 2;
                continue;
            }
            return j + 1;
        }
        j += 1;
    }
    b.len()
}

/// Length of a PostgreSQL dollar-quote tag (`$$`, `$body$`) opening at `i`.
fn dollar_tag(b: &[u8], i: usize) -> Option<usize> {
    if i > 0 && word_byte(b[i - 1]) {
        return None;
    }
    let mut j = i + 1;
    let first = *b.get(j)?;
    if first == b'$' {
        return Some(2);
    }
    if !(first.is_ascii_alphabetic() || first == b'_' || first >= 0x80) {
        return None;
    }
    while j < b.len() && word_byte(b[j]) {
        j += 1;
    }
    (b.get(j) == Some(&b'$')).then_some(j + 1 - i)
}

/// When a string, quoted identifier, dollar-quoted body or comment opens at `i`: where
/// it ends and whether it is a comment.
fn run_at(s: &str, i: usize, backslash: bool) -> Option<(usize, bool)> {
    let b = s.as_bytes();
    match *b.get(i)? {
        b'\'' => {
            // `E'...'` always takes backslash escapes.
            let e_string = i > 0 && (b[i - 1] | 0x20) == b'e' && (i < 2 || !word_byte(b[i - 2]));
            Some((quoted_end(b, i, backslash || e_string), false))
        }
        b'"' => Some((quoted_end(b, i, backslash), false)),
        b'`' => Some((quoted_end(b, i, false), false)),
        b'$' => {
            let n = dollar_tag(b, i)?;
            let tag = &s[i..i + n];
            let end = s[i + n..].find(tag).map_or(s.len(), |k| i + n + k + n);
            Some((end, false))
        }
        b'-' if b.get(i + 1) == Some(&b'-') => {
            let end = s[i..].find('\n').map_or(s.len(), |k| i + k);
            Some((end, true))
        }
        b'/' if b.get(i + 1) == Some(&b'*') => {
            let end = s[i + 2..].find("*/").map_or(s.len(), |k| i + 2 + k + 2);
            Some((end, true))
        }
        _ => None,
    }
}

/// `s` with its comments blanked out (strings and dollar bodies kept as written).
fn strip_comments(s: &str, backslash: bool) -> String {
    let b = s.as_bytes();
    let mut out = String::with_capacity(s.len());
    let (mut i, mut seg) = (0, 0);
    while i < b.len() {
        match run_at(s, i, backslash) {
            Some((end, true)) => {
                out.push_str(&s[seg..i]);
                out.push(' ');
                i = end;
                seg = end;
            }
            Some((end, false)) => i = end,
            None => i += 1,
        }
    }
    out.push_str(&s[seg..]);
    out
}

fn is_copy_from_stdin(stmt: &str) -> bool {
    if strip_word(stmt, "COPY").is_none() {
        return false;
    }
    let mut after_from = false;
    for w in stmt.split(|c: char| c.is_whitespace() || c == ';') {
        if w.is_empty() {
            continue;
        }
        if after_from && w.eq_ignore_ascii_case("STDIN") {
            return true;
        }
        after_from = w.eq_ignore_ascii_case("FROM");
    }
    false
}

// ---------------------------------------------------------------------------------------
// Statement splitter
// ---------------------------------------------------------------------------------------

enum Piece<'a> {
    /// One statement without its delimiter, from its first non-comment character.
    Stmt { line: u32, text: &'a str },
    /// The rows of a `COPY ... FROM stdin;` block, without the closing `\.` line.
    CopyData { line: u32, text: &'a str },
}

struct Splitter<'a> {
    s: &'a str,
    pos: usize,
    line: u32,
    line_pos: usize,
    delim: &'a str,
    /// Backslash escapes inside `'...'` (MySQL); off after pg_dump's
    /// `SET standard_conforming_strings = on` and in SQLite dumps.
    backslash: bool,
    copy_pending: bool,
}

impl<'a> Splitter<'a> {
    fn new(s: &'a str) -> Self {
        Splitter {
            s,
            pos: 0,
            line: 1,
            line_pos: 0,
            delim: ";",
            backslash: true,
            copy_pending: false,
        }
    }

    /// 1-based line of byte `off`; offsets only grow.
    fn line_at(&mut self, off: usize) -> u32 {
        if off > self.line_pos {
            self.line += newlines(&self.s.as_bytes()[self.line_pos..off]);
            self.line_pos = off;
        }
        self.line
    }

    fn next_piece(&mut self) -> Option<Piece<'a>> {
        let s = self.s;
        let b = s.as_bytes();
        if std::mem::take(&mut self.copy_pending) {
            let start = s[self.pos..]
                .find('\n')
                .map_or(s.len(), |k| self.pos + k + 1);
            let mut p = start;
            let (end, after) = loop {
                if p >= b.len() {
                    break (b.len(), b.len());
                }
                let le = s[p..].find('\n').map_or(s.len(), |k| p + k);
                if s[p..le].trim_end() == "\\." {
                    break (p, (le + 1).min(b.len()));
                }
                p = le + 1;
            };
            self.pos = after;
            let line = self.line_at(start);
            return Some(Piece::CopyData {
                line,
                text: &s[start..end],
            });
        }
        let start = loop {
            while self.pos < b.len() && b[self.pos].is_ascii_whitespace() {
                self.pos += 1;
            }
            if self.pos >= b.len() {
                return None;
            }
            if let Some((end, true)) = run_at(s, self.pos, self.backslash) {
                self.pos = end;
                continue;
            }
            // The mysql client's `DELIMITER ;;` line (around routines in mysqldump).
            if let Some(rest) = strip_word(&s[self.pos..], "DELIMITER") {
                let tok = rest.split_whitespace().next().unwrap_or("");
                if !tok.is_empty() {
                    self.delim = tok;
                }
                let at = s.len() - rest.len();
                self.pos = s[at..].find('\n').map_or(s.len(), |k| at + k);
                continue;
            }
            if s[self.pos..].starts_with(self.delim) {
                self.pos += self.delim.len();
                continue;
            }
            break self.pos;
        };
        let delim = self.delim.as_bytes();
        let mut i = start;
        let end = loop {
            if i >= b.len() {
                self.pos = b.len();
                break b.len();
            }
            if let Some((e, _)) = run_at(s, i, self.backslash) {
                i = e;
                continue;
            }
            if b[i..].starts_with(delim) {
                self.pos = i + delim.len();
                break i;
            }
            i += 1;
        };
        let text = &s[start..end];
        if is_copy_from_stdin(text) {
            self.copy_pending = true;
        } else if let Some(rest) = strip_word(text, "SET") {
            let u = rest.to_ascii_lowercase();
            if u.contains("standard_conforming_strings") {
                self.backslash = u.contains("off");
            }
        } else if strip_word(text, "PRAGMA").is_some() {
            self.backslash = false;
        }
        let line = self.line_at(start);
        Some(Piece::Stmt { line, text })
    }
}

// ---------------------------------------------------------------------------------------
// Token cursor over one statement
// ---------------------------------------------------------------------------------------

struct Cur<'a> {
    s: &'a str,
    i: usize,
    backslash: bool,
}

impl<'a> Cur<'a> {
    fn new(s: &'a str, backslash: bool) -> Self {
        Cur { s, i: 0, backslash }
    }

    fn peek(&self) -> Option<u8> {
        self.s.as_bytes().get(self.i).copied()
    }

    fn rest(&self) -> &'a str {
        self.s.get(self.i..).unwrap_or("")
    }

    /// Skips blanks and comments.
    fn ws(&mut self) {
        loop {
            while self.peek().is_some_and(|c| c.is_ascii_whitespace()) {
                self.i += 1;
            }
            match run_at(self.s, self.i, self.backslash) {
                Some((end, true)) => self.i = end,
                _ => break,
            }
        }
    }

    fn eat(&mut self, c: u8) -> bool {
        self.ws();
        let hit = self.peek() == Some(c);
        if hit {
            self.i += 1;
        }
        hit
    }

    /// The case-insensitive keyword `w` as a whole word.
    fn kw(&mut self, w: &str) -> bool {
        self.ws();
        let b = self.s.as_bytes();
        let end = self.i + w.len();
        let hit = end <= b.len()
            && b[self.i..end].eq_ignore_ascii_case(w.as_bytes())
            && !b.get(end).is_some_and(|&c| word_byte(c));
        if hit {
            self.i = end;
        }
        hit
    }

    fn ident(&mut self) -> Option<String> {
        self.ws();
        let (tok, rest) = take_ident(self.rest())?;
        self.i = self.s.len() - rest.len();
        Some(unquote_ident(tok))
    }

    /// `schema.table` or `table`: the last part.
    fn path(&mut self) -> Option<String> {
        let mut last = self.ident()?;
        while self.peek() == Some(b'.') {
            self.i += 1;
            last = self.ident()?;
        }
        (!last.is_empty()).then_some(last)
    }

    /// `a, b, c)` after an opening `(`.
    fn ident_list(&mut self) -> Option<Vec<String>> {
        let mut v = Vec::new();
        loop {
            v.push(self.ident()?);
            if self.eat(b',') {
                continue;
            }
            return self.eat(b')').then_some(v);
        }
    }

    /// Where the expression from `from` ends: the top-level `,` or `)` after it.
    fn expr_end(&self, from: usize) -> Option<usize> {
        let b = self.s.as_bytes();
        let mut depth = 0usize;
        let mut i = from;
        while i < b.len() {
            if let Some((e, _)) = run_at(self.s, i, self.backslash) {
                i = e;
                continue;
            }
            match b[i] {
                b'(' | b'[' => depth += 1,
                b',' | b')' if depth == 0 => return Some(i),
                b')' | b']' => depth = depth.saturating_sub(1),
                _ => {}
            }
            i += 1;
        }
        None
    }

    /// A `'...'` string at the cursor, its escapes undone.
    fn string(&mut self, backslash: bool) -> Option<String> {
        let s = self.s;
        let b = s.as_bytes();
        if b.get(self.i) != Some(&b'\'') {
            return None;
        }
        let mut out = String::new();
        let mut j = self.i + 1;
        let mut seg = j;
        loop {
            let c = *b.get(j)?;
            if c == b'\'' {
                out.push_str(&s[seg..j]);
                if b.get(j + 1) == Some(&b'\'') {
                    out.push('\'');
                    j += 2;
                    seg = j;
                    continue;
                }
                self.i = j + 1;
                return Some(out);
            }
            if c == b'\\' && backslash {
                out.push_str(&s[seg..j]);
                let ch = s.get(j + 1..)?.chars().next()?;
                match ch {
                    '0' => out.push('\0'),
                    'n' => out.push('\n'),
                    'r' => out.push('\r'),
                    't' => out.push('\t'),
                    'b' => out.push('\u{8}'),
                    'Z' => out.push('\u{1a}'),
                    // MySQL keeps the backslash before LIKE wildcards.
                    '%' | '_' => {
                        out.push('\\');
                        out.push(ch);
                    }
                    other => out.push(other),
                }
                j += 1 + ch.len_utf8();
                seg = j;
                continue;
            }
            j += 1;
        }
    }

    fn number(&mut self) -> Option<SqlVal> {
        let b = self.s.as_bytes();
        let st = self.i;
        let mut e = st;
        if b.get(e) == Some(&b'0') && matches!(b.get(e + 1), Some(b'x' | b'X')) {
            e += 2;
            while b.get(e).is_some_and(u8::is_ascii_hexdigit) {
                e += 1;
            }
            if e == st + 2 || b.get(e).is_some_and(|&c| word_byte(c)) {
                return None;
            }
            self.i = e;
            return Some(SqlVal::Blob((e - st - 2).div_ceil(2)));
        }
        if matches!(b.get(e), Some(b'-' | b'+')) {
            e += 1;
        }
        let digits = e;
        while b.get(e).is_some_and(u8::is_ascii_digit) {
            e += 1;
        }
        let mut float = false;
        if b.get(e) == Some(&b'.') {
            float = true;
            e += 1;
            while b.get(e).is_some_and(u8::is_ascii_digit) {
                e += 1;
            }
        }
        if e == digits || (float && e == digits + 1) {
            return None;
        }
        if matches!(b.get(e), Some(b'e' | b'E')) {
            let mut k = e + 1;
            if matches!(b.get(k), Some(b'-' | b'+')) {
                k += 1;
            }
            let ks = k;
            while b.get(k).is_some_and(u8::is_ascii_digit) {
                k += 1;
            }
            if k > ks {
                e = k;
                float = true;
            }
        }
        if b.get(e).is_some_and(|&c| word_byte(c)) {
            return None;
        }
        let t = &self.s[st..e];
        self.i = e;
        if !float {
            return Some(
                t.parse::<i64>()
                    .map_or_else(|_| SqlVal::Text(t.to_string()), SqlVal::Int),
            );
        }
        Some(
            t.parse::<f64>()
                .ok()
                .filter(|f| f.is_finite())
                .map_or_else(|| SqlVal::Text(t.to_string()), SqlVal::Float),
        )
    }

    /// `NULL`, `TRUE`, `X'0A'`, `_utf8mb4'..'`, `DATE '2024-01-01'` and the like.
    fn word_value(&mut self) -> Option<SqlVal> {
        let b = self.s.as_bytes();
        let st = self.i;
        let mut e = st;
        while e < b.len() && word_byte(b[e]) {
            e += 1;
        }
        let w = self.s[st..e].to_ascii_lowercase();
        let back = self.i;
        self.i = e;
        if b.get(e) == Some(&b'\'') {
            let v = match w.as_str() {
                "x" => self.string(false).map(|h| SqlVal::Blob(h.len() / 2)),
                "e" => self.string(true).map(SqlVal::Text),
                "_binary" => self.string(self.backslash).map(|s| SqlVal::Blob(s.len())),
                "n" | "b" => self.string(self.backslash).map(SqlVal::Text),
                _ if w.starts_with('_') => self.string(self.backslash).map(SqlVal::Text),
                _ => None,
            };
            if v.is_none() {
                self.i = back;
            }
            return v;
        }
        let typed =
            w.starts_with('_') || matches!(w.as_str(), "date" | "time" | "timestamp" | "interval");
        if typed {
            self.ws();
            if self.peek() == Some(b'\'') {
                let v = if w == "_binary" {
                    self.string(self.backslash).map(|s| SqlVal::Blob(s.len()))
                } else {
                    self.string(self.backslash).map(SqlVal::Text)
                };
                if v.is_some() {
                    return v;
                }
            }
            self.i = back;
            return None;
        }
        let v = match w.as_str() {
            "null" | "default" => SqlVal::Null,
            "true" => SqlVal::Bool(true),
            "false" => SqlVal::Bool(false),
            _ => {
                self.i = back;
                return None;
            }
        };
        Some(v)
    }

    /// One value of a `VALUES` tuple. A literal followed by a cast (`'x'::date`) or
    /// `COLLATE` keeps the literal; any other expression (`now()`) is kept as written.
    fn value(&mut self) -> Option<SqlVal> {
        self.ws();
        let start = self.i;
        let prim = match self.peek()? {
            b'\'' => self.string(self.backslash).map(SqlVal::Text),
            b'0'..=b'9' | b'-' | b'+' | b'.' => self.number(),
            c if c.is_ascii_alphabetic() || c == b'_' => self.word_value(),
            _ => None,
        };
        if let Some(v) = prim {
            self.ws();
            if matches!(self.peek(), Some(b',' | b')')) {
                return Some(v);
            }
            let tail = self.i;
            let end = self.expr_end(tail)?;
            let t = &self.s[tail..end];
            self.i = end;
            if t.starts_with("::") || strip_word(t, "COLLATE").is_some() {
                return Some(v);
            }
            return Some(SqlVal::Text(self.s[start..end].trim().to_string()));
        }
        self.i = start;
        let end = self.expr_end(start)?;
        let raw = self.s[start..end].trim();
        if raw.is_empty() {
            return None;
        }
        self.i = end;
        Some(SqlVal::Text(raw.to_string()))
    }

    /// The next `( ... )` of a `VALUES` list: its byte span and values. `Ok(None)` once
    /// the list ends; `Err` when it cannot be read.
    fn tuple(&mut self, first: bool) -> Result<Option<(usize, usize, Vec<SqlVal>)>, ()> {
        if !first && !self.eat(b',') {
            return Ok(None);
        }
        self.ws();
        let st = self.i;
        if !self.eat(b'(') {
            return Err(());
        }
        let mut vals = Vec::new();
        if !self.eat(b')') {
            loop {
                vals.push(self.value().ok_or(())?);
                if self.eat(b',') {
                    continue;
                }
                if self.eat(b')') {
                    break;
                }
                return Err(());
            }
        }
        Ok(Some((st, self.i, vals)))
    }
}

/// One `COPY` text field: `\N` is null, backslash escapes undone, canonical integers typed.
fn copy_field(f: &str) -> SqlVal {
    if f == "\\N" {
        return SqlVal::Null;
    }
    if !f.contains('\\') {
        return typed_text(f);
    }
    let mut out = String::with_capacity(f.len());
    let mut it = f.chars().peekable();
    while let Some(c) = it.next() {
        if c != '\\' {
            out.push(c);
            continue;
        }
        match it.next() {
            Some('b') => out.push('\u{8}'),
            Some('f') => out.push('\u{c}'),
            Some('n') => out.push('\n'),
            Some('r') => out.push('\r'),
            Some('t') => out.push('\t'),
            Some('v') => out.push('\u{b}'),
            Some(d @ '0'..='7') => {
                let mut n = d as u32 - '0' as u32;
                for _ in 0..2 {
                    match it.peek() {
                        Some(&o @ '0'..='7') => {
                            n = n * 8 + (o as u32 - '0' as u32);
                            it.next();
                        }
                        _ => break,
                    }
                }
                out.push(char::from_u32(n).unwrap_or('\u{fffd}'));
            }
            Some('x') => {
                let mut n = 0u32;
                let mut k = 0;
                while k < 2 {
                    match it.peek().and_then(|c| c.to_digit(16)) {
                        Some(h) => {
                            n = n * 16 + h;
                            it.next();
                            k += 1;
                        }
                        None => break,
                    }
                }
                if k == 0 {
                    out.push('x');
                } else {
                    out.push(char::from_u32(n).unwrap_or('\u{fffd}'));
                }
            }
            Some(other) => out.push(other),
            None => out.push('\\'),
        }
    }
    SqlVal::Text(out)
}

/// An integer written canonically (`42`, `-7`, not `007`) as a number, else text.
fn typed_text(f: &str) -> SqlVal {
    let digits = f.strip_prefix('-').unwrap_or(f);
    let canonical = !digits.is_empty()
        && digits.bytes().all(|c| c.is_ascii_digit())
        && (digits == "0" || !digits.starts_with('0'));
    match f.parse::<i64>() {
        Ok(n) if canonical => SqlVal::Int(n),
        _ => SqlVal::Text(f.to_string()),
    }
}

/// The value of column `col` kept on a row node, as text.
fn row_value(n: &Node, col: &str) -> Option<String> {
    let v = n
        .props
        .get(col)
        .or_else(|| {
            n.props
                .iter()
                .find(|(k, _)| k.eq_ignore_ascii_case(col))
                .map(|(_, v)| v)
        })
        .and_then(|v| match v {
            Value::String(s) => Some(s.clone()),
            Value::Number(x) => Some(x.to_string()),
            Value::Bool(b) => Some(b.to_string()),
            _ => None,
        });
    v.or_else(|| col.eq_ignore_ascii_case("name").then(|| n.name.clone()))
}

// ---------------------------------------------------------------------------------------
// Reader
// ---------------------------------------------------------------------------------------

/// How many of one kind of thing were skipped, and the first line it happened on.
#[derive(Default)]
struct Tally {
    count: usize,
    first: u32,
}

impl Tally {
    fn add(&mut self, line: u32) {
        if self.count == 0 {
            self.first = line;
        }
        self.count += 1;
    }
}

struct Table {
    /// As written, without its schema.
    name: String,
    low: String,
    ty: String,
    def: TableDef,
    /// Key of its `Table` node.
    node: String,
    /// Indices of its row nodes in `Graph::nodes`.
    rows: Vec<usize>,
    /// Rows past the row limit.
    cut: usize,
    /// The table it is a partition of (lower case), as `PARTITION OF` or `ATTACH
    /// PARTITION` states it.
    parent: Option<String>,
    /// `PARTITION BY ... (key parts)`; `None` when the table states none.
    partition_key: Option<Vec<String>>,
}

#[derive(Default)]
struct Reader {
    g: Graph,
    tables: Vec<Table>,
    by_name: HashMap<String, usize>,
    schema_fks: Vec<(usize, ForeignKey, Locator)>,
    views: Vec<(String, String, Locator)>,
    rows: usize,
    /// The target of the `COPY ... FROM stdin` whose data comes next.
    copy: Option<Option<(usize, Option<Vec<String>>)>>,
    unreadable: Tally,
    no_columns: Tally,
    bad_rows: Tally,
    not_applied: Tally,
    blobs: Tally,
}

impl Reader {
    /// The table named `name`, made (with its `Table` node) on first sight. `cite` adds
    /// `quote` to a table already seen: a definition does, rows do not.
    fn ensure_table(&mut self, name: &str, loc: &Locator, quote: &str, cite: bool) -> usize {
        let low = name.to_ascii_lowercase();
        if let Some(&t) = self.by_name.get(&low) {
            if cite {
                self.g
                    .node(self.tables[t].node.clone(), "Table", name, loc, quote);
            }
            return t;
        }
        let node = self
            .g
            .node(format!("table:{low}"), "Table", name, loc, quote);
        self.by_name.insert(low.clone(), self.tables.len());
        self.tables.push(Table {
            name: name.to_string(),
            low,
            ty: table_entity_type(name),
            def: TableDef {
                name: name.to_string(),
                cols: Vec::new(),
                pk_cols: Vec::new(),
                without_rowid: false,
                collated: Vec::new(),
                rowid_alias: None,
                fks: Vec::new(),
            },
            node,
            rows: Vec::new(),
            cut: 0,
            parent: None,
            partition_key: None,
        });
        self.tables.len() - 1
    }

    /// The partitioned table at the top of `t`'s `PARTITION OF` chain, or `t` itself.
    fn top(&self, t: usize) -> usize {
        let mut cur = t;
        for _ in 0..self.tables.len() {
            match self.tables[cur]
                .parent
                .as_ref()
                .and_then(|p| self.by_name.get(p))
            {
                Some(&p) if p != t => cur = p,
                _ => break,
            }
        }
        cur
    }

    fn statement(&mut self, stmt: &str, line: u32, backslash: bool) {
        let b = stmt.as_bytes();
        let end = b
            .iter()
            .position(|c| !c.is_ascii_alphabetic())
            .unwrap_or(b.len());
        let word = stmt[..end].to_ascii_uppercase();
        let loc = Locator {
            line: Some(line),
            ..Locator::default()
        };
        match word.as_str() {
            "CREATE" => self.create(
                &strip_comments(&unwrap_partition_comment(stmt), backslash),
                &loc,
            ),
            "ALTER" => self.alter(stmt, &loc, backslash),
            "INSERT" | "REPLACE" => self.insert(stmt, line, backslash),
            "COPY" if is_copy_from_stdin(stmt) => {
                let target = self.copy_head(stmt, &loc, backslash);
                self.copy = Some(target);
            }
            "UPDATE" | "DELETE" | "MERGE" => self.not_applied.add(line),
            _ => {}
        }
    }

    fn create(&mut self, stmt: &str, loc: &Locator) {
        let trimmed = stmt.trim();
        let tokens: Vec<&str> = trimmed.split_whitespace().collect();
        let mut idx = 1usize;
        // Skip OR REPLACE, TEMP, TEMPORARY, MATERIALIZED, UNIQUE.
        while idx < tokens.len()
            && matches!(
                tokens[idx].to_ascii_uppercase().as_str(),
                "OR" | "REPLACE" | "TEMP" | "TEMPORARY" | "MATERIALIZED" | "UNIQUE"
            )
        {
            idx += 1;
        }
        let Some(obj_kind) = tokens.get(idx).map(|s| s.to_ascii_uppercase()) else {
            return;
        };
        idx += 1;
        let word = |i: usize, w: &str| tokens.get(i).is_some_and(|s| s.eq_ignore_ascii_case(w));
        if word(idx, "IF") && word(idx + 1, "NOT") && word(idx + 2, "EXISTS") {
            idx += 3;
        }
        let Some(raw_name) = tokens.get(idx) else {
            return;
        };
        let raw_name = raw_name.split('(').next().unwrap_or(raw_name);
        let name = unquote_ident(raw_name.rsplit('.').next().unwrap_or(raw_name));
        if name.is_empty() {
            return;
        }
        let quote = clip_chars(trimmed.lines().next().unwrap_or(trimmed).trim(), 200);
        match obj_kind.as_str() {
            "TABLE" if word(idx + 1, "PARTITION") && word(idx + 2, "OF") => {
                // `CREATE TABLE c PARTITION OF p FOR VALUES ...`: p's columns and keys.
                let Some(parent) = tokens.get(idx + 3) else {
                    return;
                };
                let parent = parent.split('(').next().unwrap_or(parent);
                let parent = unquote_ident(parent.rsplit('.').next().unwrap_or(parent));
                let t = self.ensure_table(&name, loc, &quote, true);
                self.tables[t].parent = Some(parent.to_ascii_lowercase());
            }
            "TABLE" => {
                let def = parse_create_table(&name, trimmed);
                let key = partition_by(trimmed);
                let t = self.ensure_table(&name, loc, &quote, true);
                let tk = self.tables[t].node.clone();
                if !def.cols.is_empty() {
                    self.g.prop(&tk, "columns", def.cols.join(", "));
                }
                if !def.pk_cols.is_empty() {
                    self.g.prop(&tk, "primary_key", def.pk_cols.join(", "));
                }
                for fk in &def.fks {
                    self.schema_fks.push((t, fk.clone(), loc.clone()));
                }
                let table = &mut self.tables[t];
                // Keys an earlier `ALTER TABLE` added stay.
                let mut def = def;
                def.fks.append(&mut table.def.fks);
                if def.pk_cols.is_empty() {
                    def.pk_cols = std::mem::take(&mut table.def.pk_cols);
                }
                table.def = def;
                if key.is_some() {
                    table.partition_key = key;
                }
            }
            "VIEW" => {
                let vk = self.g.node(
                    format!("view:{}", name.to_ascii_lowercase()),
                    "View",
                    &name,
                    loc,
                    &quote,
                );
                self.views.push((vk, trimmed.to_string(), loc.clone()));
            }
            "FUNCTION" | "PROCEDURE" => {
                self.g.node(
                    format!("func:{}", name.to_ascii_lowercase()),
                    "Function",
                    &name,
                    loc,
                    &quote,
                );
            }
            _ => {}
        }
    }

    /// `ALTER TABLE [ONLY] t ADD [CONSTRAINT c] FOREIGN KEY ... | PRIMARY KEY (...)`.
    fn alter(&mut self, stmt: &str, loc: &Locator, backslash: bool) {
        let mut cur = Cur::new(stmt, backslash);
        if !(cur.kw("ALTER") && cur.kw("TABLE")) {
            return;
        }
        while cur.kw("ONLY") || cur.kw("IF") || cur.kw("EXISTS") {}
        let Some(name) = cur.path() else {
            return;
        };
        // pg_dump: `ALTER TABLE ONLY p ATTACH PARTITION c FOR VALUES ...`.
        if cur.kw("ATTACH") && cur.kw("PARTITION") {
            if let Some(child) = cur.path() {
                let quote = clip_chars(stmt.lines().next().unwrap_or(stmt).trim(), 200);
                self.ensure_table(&name, loc, &quote, false);
                let c = self.ensure_table(&child, loc, &quote, false);
                self.tables[c].parent = Some(name.to_ascii_lowercase());
            }
            return;
        }
        let found: Vec<Constraint> = split_top_level_commas(cur.rest())
            .iter()
            .filter_map(|clause| parse_table_constraint(strip_word(clause.trim(), "ADD")?))
            .collect();
        if found.is_empty() {
            return;
        }
        let quote = strip_comments(stmt, backslash)
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ");
        let t = self.ensure_table(&name, loc, &clip_chars(&quote, 200), false);
        for con in found {
            match con {
                Constraint::ForeignKey(fk) => {
                    self.tables[t].def.fks.push(fk.clone());
                    self.schema_fks.push((t, fk, loc.clone()));
                }
                Constraint::PrimaryKey(cols) if !cols.is_empty() => {
                    let table = &mut self.tables[t];
                    if table.def.pk_cols.is_empty() {
                        self.g.prop(&table.node, "primary_key", cols.join(", "));
                        table.def.pk_cols = cols;
                    }
                }
                _ => {}
            }
        }
    }

    fn insert(&mut self, stmt: &str, line: u32, backslash: bool) {
        let mut cur = Cur::new(stmt, backslash);
        let Some((table, cols)) = insert_head(&mut cur) else {
            self.unreadable.add(line);
            return;
        };
        let loc = Locator {
            line: Some(line),
            ..Locator::default()
        };
        let t = self.ensure_table(&table, &loc, &format!("INSERT INTO {table}"), false);
        let (mut at, mut at_line) = (0usize, line);
        let mut line_of = |off: usize| {
            at_line += newlines(&stmt.as_bytes()[at..off]);
            at = off;
            at_line
        };
        let mut first = true;
        loop {
            match cur.tuple(first) {
                Ok(Some((st, en, vals))) => {
                    let l = line_of(st);
                    self.row(t, cols.as_deref(), vals, l, &stmt[st..en]);
                }
                Ok(None) => break,
                Err(()) => {
                    let l = line_of(cur.i.min(stmt.len()));
                    self.unreadable.add(l);
                    break;
                }
            }
            first = false;
        }
    }

    fn copy_head(
        &mut self,
        stmt: &str,
        loc: &Locator,
        backslash: bool,
    ) -> Option<(usize, Option<Vec<String>>)> {
        let mut cur = Cur::new(stmt, backslash);
        if !cur.kw("COPY") {
            return None;
        }
        let name = cur.path()?;
        let cols = if cur.eat(b'(') {
            Some(cur.ident_list()?)
        } else {
            None
        };
        if !(cur.kw("FROM") && cur.kw("STDIN")) {
            return None;
        }
        // Only the default text format: tab-separated, `\N` for null.
        let rest = cur.rest().to_ascii_uppercase();
        if ["CSV", "BINARY", "DELIMITER"]
            .iter()
            .any(|w| rest.contains(w))
        {
            return None;
        }
        let quote = clip_chars(stmt.lines().next().unwrap_or(stmt).trim(), 200);
        Some((self.ensure_table(&name, loc, &quote, false), cols))
    }

    fn copy_data(&mut self, data: &str, line: u32) {
        let Some(Some((t, cols))) = self.copy.take() else {
            if !data.trim().is_empty() {
                self.unreadable.add(line);
            }
            return;
        };
        let data = data.strip_suffix('\n').unwrap_or(data);
        if data.is_empty() {
            return;
        }
        for (k, raw) in data.split('\n').enumerate() {
            let l = raw.strip_suffix('\r').unwrap_or(raw);
            let vals: Vec<SqlVal> = l.split('\t').map(copy_field).collect();
            self.row(t, cols.as_deref(), vals, line + k as u32, l);
        }
    }

    /// One row of table `t` as an entity shaped like the SQLite reader's.
    fn row(
        &mut self,
        t: usize,
        explicit: Option<&[String]>,
        vals: Vec<SqlVal>,
        line: u32,
        quote: &str,
    ) {
        // A row of a partition is a row of its partitioned table, written where it was.
        let top = self.top(t);
        let Reader {
            g,
            tables,
            rows,
            no_columns,
            bad_rows,
            blobs,
            ..
        } = self;
        let written = tables[t].name.clone();
        let (own_cols, own_pk) = (&tables[t].def.cols, &tables[t].def.pk_cols);
        let cols: Vec<String> = match explicit {
            Some(c) => c.to_vec(),
            None if own_cols.is_empty() => tables[top].def.cols.clone(),
            None => own_cols.clone(),
        };
        let pk = if own_pk.is_empty() {
            tables[top].def.pk_cols.clone()
        } else {
            own_pk.clone()
        };
        let table = &mut tables[top];
        let cols = cols.as_slice();
        if cols.is_empty() {
            no_columns.add(line);
            return;
        }
        if cols.len() != vals.len() {
            bad_rows.add(line);
            return;
        }
        if table.rows.len() >= MAX_ROWS_PER_TABLE || *rows >= MAX_TOTAL_ROWS {
            table.cut += 1;
            return;
        }
        let seq = table.rows.len() + 1;
        let name = pick_row_name(cols, &vals, &pk, &table.ty, seq as i64);
        let loc = Locator {
            sheet: Some(written.clone()),
            line: Some(line),
            ..Locator::default()
        };
        let key = format!("row:{}:{seq}", table.low);
        let nk = g.node(
            key,
            &table.ty,
            &name,
            &loc,
            &clip_chars(quote, MAX_ROW_QUOTE),
        );
        g.prop(&nk, "table", table.name.as_str());
        if top != t {
            g.prop(&nk, "partition", written);
        }
        for (c, v) in cols.iter().zip(&vals) {
            if matches!(v, SqlVal::Blob(_)) {
                blobs.add(line);
                continue;
            }
            if c.eq_ignore_ascii_case("name") {
                continue;
            }
            if let Some(jv) = v.to_json() {
                g.prop(&nk, c, jv);
            }
        }
        table.rows.push(g.nodes.len() - 1);
        *rows += 1;
    }

    /// Folds every partition into its partitioned table: its rows, foreign keys and
    /// schema links go to the top table, and its name resolves to it. Writes the top
    /// tables' `partition_key`. Returns the keys of the partitions' `Table` nodes, to drop
    /// once the rows are linked.
    fn fold_partitions(&mut self) -> Vec<String> {
        let tops: Vec<usize> = (0..self.tables.len()).map(|t| self.top(t)).collect();
        let mut gone = Vec::new();
        let mut parents: Vec<usize> = Vec::new();
        for (p, &top) in tops.iter().enumerate().filter(|(p, top)| *p != **top) {
            let (low, rows, fks) = {
                let part = &mut self.tables[p];
                (
                    part.low.clone(),
                    std::mem::take(&mut part.rows),
                    part.def.fks.clone(),
                )
            };
            // Rows read before an `ATTACH PARTITION` that came after them.
            for &ni in &rows {
                let n = &mut self.g.nodes[ni];
                n.kind = self.tables[top].ty.clone();
                let written = n
                    .props
                    .insert("table".into(), Value::from(self.tables[top].name.as_str()));
                if let Some(w) = written {
                    n.props.insert("partition".into(), w);
                }
            }
            let top_t = &mut self.tables[top];
            top_t.rows.extend(rows);
            for fk in fks {
                let same = |f: &ForeignKey| {
                    f.cols.len() == fk.cols.len()
                        && f.cols
                            .iter()
                            .zip(&fk.cols)
                            .all(|(a, b)| a.eq_ignore_ascii_case(b))
                        && f.ref_table.eq_ignore_ascii_case(&fk.ref_table)
                };
                if !top_t.def.fks.iter().any(same) {
                    top_t.def.fks.push(fk);
                }
            }
            for (t, _, _) in self.schema_fks.iter_mut().filter(|(t, _, _)| *t == p) {
                *t = top;
            }
            self.by_name.insert(low, top);
            gone.push(self.tables[p].node.clone());
            if !parents.contains(&top) {
                parents.push(top);
            }
        }
        for t in &self.tables {
            let Some(key) = &t.partition_key else {
                continue;
            };
            // MySQL `PARTITION BY KEY ()` partitions by the primary key.
            let parts = if key.is_empty() { &t.def.pk_cols } else { key };
            if !parts.is_empty() && !gone.contains(&t.node) {
                self.g
                    .prop(&t.node, "partition_key", Value::from(parts.clone()));
            }
        }
        if !gone.is_empty() {
            info!(
                partitions = gone.len(),
                tables = parents.len(),
                "folded {} partition(s) into {} partitioned table(s)",
                gone.len(),
                parents.len()
            );
        }
        gone
    }

    fn finish(
        mut self,
        file: Option<&str>,
        started: std::time::Instant,
    ) -> crate::Result<Extracted> {
        let folded = self.fold_partitions();
        let g = &mut self.g;
        // Schema-level foreign keys between `Table` nodes.
        for (t, fk, loc) in &self.schema_fks {
            let from_k = &self.tables[*t].node;
            let rt_low = fk.ref_table.to_ascii_lowercase();
            let to_k = match self.by_name.get(&rt_low) {
                Some(&rt) => self.tables[rt].node.clone(),
                None => g.node(
                    format!("table:{rt_low}"),
                    "Table",
                    &fk.ref_table,
                    loc,
                    &format!("REFERENCES {}", fk.ref_table),
                ),
            };
            g.edge(
                "REFERENCES",
                from_k,
                &to_k,
                loc,
                &format!(
                    "FOREIGN KEY ({}) REFERENCES {}",
                    fk.cols.join(", "),
                    fk.ref_table
                ),
            );
        }

        // Views read from tables.
        for (vk, body, loc) in &self.views {
            let words: Vec<&str> = body
                .split(|c: char| c.is_whitespace() || matches!(c, '(' | ')' | ',' | ';'))
                .filter(|w| !w.is_empty())
                .collect();
            for w in words.windows(2) {
                if w[0].eq_ignore_ascii_case("FROM") || w[0].eq_ignore_ascii_case("JOIN") {
                    let target = unquote_ident(w[1].rsplit('.').next().unwrap_or(w[1]));
                    if let Some(&t) = self.by_name.get(&target.to_ascii_lowercase()) {
                        let tk = self.tables[t].node.clone();
                        g.edge("READS_FROM", vk, &tk, loc, &format!("{} {}", w[0], w[1]));
                    }
                }
            }
        }

        // A primary key added after the rows (pg_dump's `ALTER TABLE ... ADD CONSTRAINT`)
        // names the rows that had no name column.
        for t in &self.tables {
            let Some(pk) = t.def.pk_cols.first() else {
                continue;
            };
            for (i, &ni) in t.rows.iter().enumerate() {
                if g.nodes[ni].name == format!("{} #{}", t.ty, i + 1) {
                    if let Some(v) = row_value(&g.nodes[ni], pk).filter(|v| !v.trim().is_empty()) {
                        g.nodes[ni].name = format!("{} {}", t.ty, v.trim());
                    }
                }
            }
        }

        // Row-level foreign keys.
        let mut targets: HashMap<(usize, String), HashMap<String, usize>> = HashMap::new();
        let mut links: Vec<(String, usize, usize)> = Vec::new();
        let mut warnings = Vec::new();
        for t in &self.tables {
            for fk in &t.def.fks {
                let rt = self
                    .by_name
                    .get(&fk.ref_table.to_ascii_lowercase())
                    .copied();
                let target_col = fk
                    .ref_cols
                    .as_ref()
                    .and_then(|c| c.first().cloned())
                    .or_else(|| rt.and_then(|rt| self.tables[rt].def.pk_cols.first().cloned()))
                    .unwrap_or_else(|| "id".to_string());
                let empty = HashMap::new();
                let map = match rt {
                    Some(rt) => &*targets
                        .entry((rt, target_col.to_ascii_lowercase()))
                        .or_insert_with(|| {
                            self.tables[rt]
                                .rows
                                .iter()
                                .filter_map(|&ni| {
                                    row_value(&g.nodes[ni], &target_col).map(|v| (v, ni))
                                })
                                .collect()
                        }),
                    None => &empty,
                };
                let rel = fk_relation_name(&fk.cols[0], &fk.ref_table);
                let mut miss = Tally::default();
                let mut example = None;
                for &ni in &t.rows {
                    let Some(v) = row_value(&g.nodes[ni], &fk.cols[0]) else {
                        continue;
                    };
                    match map.get(&v) {
                        Some(&to) => links.push((rel.clone(), ni, to)),
                        None => {
                            miss.add(g.nodes[ni].cites[0].at.line.unwrap_or(0));
                            example.get_or_insert(v);
                        }
                    }
                }
                if miss.count > 0 {
                    warnings.push(format!(
                        "{} `{}`.`{}` value(s) match no `{}` row, so no {rel} relation (first at line {}: {})",
                        miss.count,
                        t.name,
                        fk.cols[0],
                        fk.ref_table,
                        miss.first,
                        example.unwrap_or_default()
                    ));
                }
            }
        }
        let row_links = links.len();
        for (rel, from, to) in links {
            let (fk, tk) = (g.nodes[from].key.clone(), g.nodes[to].key.clone());
            let cite = g.nodes[from].cites[0].clone();
            g.edge(&rel, &fk, &tk, &cite.at, &cite.quote);
        }

        let tally = |t: &Tally, what: &str| {
            (t.count > 0).then(|| format!("{} {what} (first at line {})", t.count, t.first))
        };
        warnings.extend(
            [
                tally(
                    &self.unreadable,
                    "SQL data statement(s) could not be read and were skipped",
                ),
                tally(
                    &self.no_columns,
                    "row(s) skipped: inserted into a table with no known column list",
                ),
                tally(
                    &self.bad_rows,
                    "row(s) skipped: value count differs from the column list",
                ),
                tally(
                    &self.not_applied,
                    "UPDATE/DELETE/MERGE statement(s) not applied to the rows",
                ),
                tally(&self.blobs, "binary value(s) left out of row properties"),
            ]
            .into_iter()
            .flatten(),
        );
        for t in self.tables.iter().filter(|t| t.cut > 0) {
            warnings.push(format!(
                "table `{}`: {} row(s) past the row limit ({MAX_ROWS_PER_TABLE} per table, {MAX_TOTAL_ROWS} in all) were not read",
                t.name, t.cut
            ));
        }
        for w in warnings {
            g.warn(w);
        }

        if !folded.is_empty() {
            g.remove_nodes(|k| folded.iter().any(|f| f == k));
        }
        if let Some(f) = file.filter(|f| !f.is_empty()) {
            g.set_file(f);
        }
        let skipped = self.unreadable.count + self.no_columns.count + self.bad_rows.count;
        info!(
            tables = self.tables.len(),
            rows = self.rows,
            row_links,
            skipped,
            nodes = g.nodes.len(),
            edges = g.edges.len(),
            elapsed_ms = started.elapsed().as_millis() as u64,
            "sql script read"
        );
        for t in self.tables.iter().filter(|t| !t.rows.is_empty()) {
            debug!(table = %t.name, rows = t.rows.len(), "sql table rows read");
        }
        if g.is_empty() {
            return Err(crate::Error::Empty("sql"));
        }
        Ok(Extracted {
            graph: std::mem::take(g),
            prose: Vec::new(),
            title: None,
        })
    }
}

/// mysqldump wraps a partition clause in a versioned comment (`/*!50100 PARTITION BY
/// RANGE (year(created)) (...) */`): `stmt` with that comment opened, other comments kept.
fn unwrap_partition_comment(stmt: &str) -> std::borrow::Cow<'_, str> {
    let Some(at) = stmt.find("/*!") else {
        return stmt.into();
    };
    let body = stmt[at + 3..].trim_start_matches(|c: char| c.is_ascii_digit());
    if strip_word(body.trim_start(), "PARTITION").is_none() {
        return stmt.into();
    }
    let start = stmt.len() - body.len();
    let end = stmt[start..].rfind("*/").map_or(stmt.len(), |k| start + k);
    format!(
        "{} {} {}",
        &stmt[..at],
        &stmt[start..end],
        stmt.get(end + 2..).unwrap_or("")
    )
    .into()
}

/// The key parts of the `PARTITION BY [LINEAR] RANGE|LIST|HASH|KEY [COLUMNS] (...)` after
/// a `CREATE TABLE` body: a plain column by name, anything else as its SQL text. An empty
/// list (MySQL `KEY ()`, the primary key) is `Some([])`; `None` when there is no clause.
fn partition_by(stmt: &str) -> Option<Vec<String>> {
    let open = stmt.find('(')?;
    let tail = &stmt[closing_paren(stmt, open)? + 1..];
    let mut cur = Cur::new(tail, false);
    loop {
        cur.ws();
        if cur.rest().is_empty() {
            return None;
        }
        if cur.kw("PARTITION") && cur.kw("BY") {
            break;
        }
        // Past one word, quoted run or mark of `ENGINE=InnoDB ...` / `WITH (...)`.
        match run_at(tail, cur.i, false) {
            Some((end, _)) => cur.i = end,
            // A run of word bytes ends on a character boundary; any other byte is ASCII.
            None => {
                cur.i += cur
                    .rest()
                    .bytes()
                    .take_while(|&c| word_byte(c))
                    .count()
                    .max(1)
            }
        }
    }
    cur.kw("LINEAR");
    if !["RANGE", "LIST", "HASH", "KEY"].iter().any(|k| cur.kw(k)) {
        return None;
    }
    cur.kw("COLUMNS");
    cur.ws();
    let start = cur.i;
    let close = closing_paren(tail, start).filter(|_| cur.peek() == Some(b'('))?;
    Some(
        split_top_level_commas(&tail[start + 1..close])
            .iter()
            .map(|p| p.split_whitespace().collect::<Vec<_>>().join(" "))
            .filter(|p| !p.is_empty())
            .map(|p| match take_ident(&p) {
                Some((tok, rest)) if rest.trim().is_empty() => unquote_ident(tok),
                _ => p,
            })
            .collect(),
    )
}

/// `INSERT [IGNORE] [INTO] t [(cols)] [OVERRIDING ... VALUE] VALUES`, `REPLACE INTO`,
/// SQLite `INSERT OR REPLACE`: the table and the column list, if written.
fn insert_head(cur: &mut Cur) -> Option<(String, Option<Vec<String>>)> {
    if !(cur.kw("INSERT") || cur.kw("REPLACE")) {
        return None;
    }
    loop {
        if cur.kw("LOW_PRIORITY")
            || cur.kw("DELAYED")
            || cur.kw("HIGH_PRIORITY")
            || cur.kw("IGNORE")
        {
            continue;
        }
        if cur.kw("OR") {
            cur.ident()?;
            continue;
        }
        break;
    }
    cur.kw("INTO");
    let table = cur.path()?;
    if cur.kw("AS") {
        cur.ident()?;
    }
    let cols = if cur.eat(b'(') {
        Some(cur.ident_list()?)
    } else {
        None
    };
    if cur.kw("OVERRIDING") {
        cur.ident()?;
        cur.ident()?;
    }
    (cur.kw("VALUES") || cur.kw("VALUE")).then_some((table, cols))
}

/// Reads a `.sql` script or dump into a [`Graph`]; see the module docs.
pub(crate) fn extract(text: &str, file: Option<&str>) -> crate::Result<Extracted> {
    let started = std::time::Instant::now();
    let mut r = Reader::default();
    let mut split = Splitter::new(text);
    while let Some(piece) = split.next_piece() {
        match piece {
            Piece::Stmt { line, text } => r.statement(text, line, split.backslash),
            Piece::CopyData { line, text } => r.copy_data(text, line),
        }
    }
    r.finish(file, started)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pieces(s: &str) -> Vec<(u32, String, bool)> {
        let mut sp = Splitter::new(s);
        let mut out = Vec::new();
        while let Some(p) = sp.next_piece() {
            out.push(match p {
                Piece::Stmt { line, text } => (line, text.to_string(), false),
                Piece::CopyData { line, text } => (line, text.to_string(), true),
            });
        }
        out
    }

    #[test]
    fn splits_around_quotes_dollar_bodies_and_copy_blocks() {
        let s = "INSERT INTO t VALUES ('a;b', 'O\\'Brien');\n\
                 CREATE FUNCTION f() RETURNS int AS $$ SELECT 1; $$ LANGUAGE sql;\n\
                 COPY t (a) FROM stdin;\nx;y\n\\.\n\
                 -- done;\nSELECT 1";
        let p = pieces(s);
        assert_eq!(p.len(), 5, "{p:?}");
        assert_eq!(p[0].1, "INSERT INTO t VALUES ('a;b', 'O\\'Brien')");
        assert!(p[1].1.ends_with("LANGUAGE sql"));
        assert_eq!((p[1].0, p[2].0), (2, 3));
        assert_eq!((p[3].0, p[3].1.as_str(), p[3].2), (4, "x;y\n", true));
        assert_eq!((p[4].0, p[4].1.as_str()), (7, "SELECT 1"));
    }

    #[test]
    fn standard_conforming_strings_turns_backslash_escapes_off() {
        let p = pieces(
            "SET standard_conforming_strings = on;\nINSERT INTO t VALUES ('C:\\');\nSELECT 2;",
        );
        assert_eq!(p.len(), 3, "{p:?}");
        assert_eq!(p[1].1, "INSERT INTO t VALUES ('C:\\')");
    }

    #[test]
    fn reads_values_of_every_literal_kind() {
        let mut c = Cur::new(
            "(NULL, -4, 2.5e1, 'it''s', _utf8mb4'x', X'0aff', TRUE, now(), '2024-01-01'::date, DEFAULT)",
            true,
        );
        let (_, _, v) = c.tuple(true).unwrap().unwrap();
        let shown: Vec<String> = v.iter().map(|v| format!("{v:?}")).collect();
        assert_eq!(
            shown,
            [
                "Null",
                "Int(-4)",
                "Float(25.0)",
                "Text(\"it's\")",
                "Text(\"x\")",
                "Blob(2)",
                "Bool(true)",
                "Text(\"now()\")",
                "Text(\"2024-01-01\")",
                "Null"
            ]
        );
    }

    #[test]
    fn copy_fields_undo_escapes() {
        assert!(matches!(copy_field("\\N"), SqlVal::Null));
        assert!(matches!(copy_field("42"), SqlVal::Int(42)));
        assert!(matches!(copy_field("007"), SqlVal::Text(ref s) if s == "007"));
        assert!(matches!(copy_field("a\\tb\\\\c\\n"), SqlVal::Text(ref s) if s == "a\tb\\c\n"));
    }
}
