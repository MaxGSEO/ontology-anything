//! Deterministic extractor for CSV, JSON and Markdown tables.
//!
//! Rows are read by Rust, so every value is a verbatim source cell and cannot be
//! hallucinated. A model is asked at most once per document, and only to map headers
//! the schema cannot map by itself.

use serde_json::Value;
use std::collections::BTreeMap;

use crate::schema::OntologySchema;

use super::csv::{self, parse_undeclared};
use super::verify::normalize;

#[derive(Debug, Clone, PartialEq)]
pub struct Cell {
    pub value: String,
    /// Char offsets of the value in the document text.
    pub char_start: usize,
    pub char_end: usize,
}

#[derive(Debug, Clone, Default)]
pub struct Table {
    pub headers: Vec<String>,
    pub rows: Vec<Vec<Option<Cell>>>,
    /// Sub-header rows merged into `headers` (a header written over two or three rows).
    pub header_rows: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StructuredKind {
    Csv,
    Json,
    Jsonl,
    Yaml,
    Markdown,
}

#[derive(Debug, Clone)]
pub struct ParsedStructured {
    pub kind: StructuredKind,
    pub tables: Vec<Table>,
    /// Char ranges of free text outside tables (Markdown prose), for the text route.
    pub prose: Vec<(usize, usize)>,
    /// Values of JSON and YAML rows whose text was not found in the source (a number
    /// written `1e3`, a string written with an escape such as `\u002d`): no cell holds
    /// them, so [`table_warning`] counts them.
    pub unlocated: usize,
}

/// Detects tabular content by MIME first, then by shape.
pub fn detect_and_parse(text: &str, mime: &str) -> Option<ParsedStructured> {
    let mime = mime.to_lowercase();
    let trimmed = text.trim_start();
    if mime.contains("ndjson") || mime.contains("jsonl") {
        if let Some(p) = parse_jsonl(text) {
            return Some(p);
        }
    }
    if mime.contains("json") || trimmed.starts_with('[') || trimmed.starts_with('{') {
        if let Some(p) = parse_json(text) {
            return Some(p);
        }
        if trimmed.starts_with('{') {
            if let Some(p) = parse_jsonl(text) {
                return Some(p);
            }
        }
    }
    // Lines most of which are JSON objects, some broken or cut off, are JSON Lines: never
    // cut on commas as a CSV guess would.
    if (mime.contains("ndjson") || mime.contains("jsonl") || trimmed.starts_with('{'))
        && jsonl_lines(text).is_some_and(|l| l.skipped > 0)
    {
        tracing::debug!("JSON Lines with broken lines not read as a table; no CSV guess");
        return None;
    }
    if mime.contains("yaml")
        || mime.contains("yml")
        || trimmed.starts_with("---\n")
        || trimmed.starts_with("---\r\n")
    {
        if let Some(p) = parse_yaml(text) {
            return Some(p);
        }
    }
    if csv::is_declared(&mime) {
        if let Some(t) = csv::parse_declared(text) {
            return Some(ParsedStructured {
                kind: StructuredKind::Csv,
                tables: vec![t],
                prose: vec![],
                unlocated: 0,
            });
        }
    }
    if let Some(p) = parse_markdown(text) {
        return Some(p);
    }
    if !mime.contains("markdown") {
        if let Some(t) = parse_csv(text).filter(|t| !looks_like_prose(text, t)) {
            return Some(ParsedStructured {
                kind: StructuredKind::Csv,
                tables: vec![t],
                prose: vec![],
                unlocated: 0,
            });
        }
    }
    None
}

// ---------------------------------------------------------------------------
// CSV
// ---------------------------------------------------------------------------

/// A header cell a person would write: at most four words, no sentence punctuation at the
/// end, and not starting with a lowercase word (`the CEO of Acme` is a phrase, not a header).
fn is_header_like(cell: &str) -> bool {
    let t = cell.trim();
    if t.is_empty() {
        return true;
    }
    let words = t.split_whitespace().count();
    let ends_sentence = t.ends_with(['.', '!', '?', '。']);
    let starts_lower = t.chars().next().is_some_and(char::is_lowercase) && words > 1;
    words <= 4 && !ends_sentence && !starts_lower
}

/// True when a text that splits evenly on commas is really sentences: its first row does
/// not read as a header and its lines end like sentences or its cells are long phrases.
/// Only used for input not declared as CSV/TSV; a declared CSV is always a table.
pub fn looks_like_prose(text: &str, table: &Table) -> bool {
    if table.headers.iter().all(|h| is_header_like(h)) {
        return false;
    }
    let lines: Vec<&str> = text
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .collect();
    let sentence_lines = lines
        .iter()
        .filter(|l| l.ends_with(['.', '!', '?', '。']))
        .count();
    let cells: Vec<&str> = table
        .headers
        .iter()
        .map(String::as_str)
        .chain(
            table
                .rows
                .iter()
                .flatten()
                .flatten()
                .map(|c| c.value.as_str()),
        )
        .collect();
    let words: usize = cells.iter().map(|c| c.split_whitespace().count()).sum();
    let avg_words = words as f64 / cells.len().max(1) as f64;
    let prose = sentence_lines * 2 >= lines.len() || avg_words >= 3.0;
    if prose {
        tracing::info!(
            lines = lines.len(),
            sentence_lines,
            avg_words,
            "comma-separated text reads as sentences; not parsed as CSV"
        );
    }
    prose
}

/// Strict CSV for text not declared as one: see [`super::csv::parse_undeclared`].
pub fn parse_csv(text: &str) -> Option<Table> {
    parse_undeclared(text).map(|(t, _)| t)
}

/// The warning for what reading a table of `text` repaired or left out, as counts
/// without any cell value: CSV/TSV repairs, and values nested in JSON, JSONL or YAML rows
/// that a table cell cannot hold. `None` when `text` is no such table or was read as
/// written.
pub fn table_warning(text: &str, mime: &str) -> Option<String> {
    let parts: Vec<String> = [
        jsonl_warning(text, mime),
        csv_warning(text, mime),
        nested_warning(text, mime),
        unlocated_warning(text, mime),
    ]
    .into_iter()
    .flatten()
    .collect();
    (!parts.is_empty()).then(|| parts.join("; "))
}

/// JSON Lines read as a table with broken or cut-off lines skipped: how many and which
/// (the first [`MAX_SKIPPED_NAMED`] line numbers), never their text.
fn jsonl_warning(text: &str, mime: &str) -> Option<String> {
    if detect_and_parse(text, mime)?.kind != StructuredKind::Jsonl {
        return None;
    }
    let l = jsonl_lines(text)?;
    if l.skipped == 0 {
        return None;
    }
    let s = if l.skipped == 1 { "" } else { "s" };
    let named: Vec<String> = l.skipped_lines.iter().map(usize::to_string).collect();
    let more = if l.skipped > named.len() { ", ..." } else { "" };
    Some(format!(
        "jsonl: {} broken or cut-off line{s} skipped (line{s} {}{more}); the other lines were read",
        l.skipped,
        named.join(", ")
    ))
}

/// The CSV/TSV part of [`table_warning`]: rows and headers repaired, as counts.
pub fn csv_warning(text: &str, mime: &str) -> Option<String> {
    if csv::is_declared(mime) {
        return csv::declared_notes(text)?.warning();
    }
    if mime.to_ascii_lowercase().contains("markdown")
        || text.trim_start().starts_with(['{', '[', '<', '|'])
    {
        return None;
    }
    let (table, notes) = parse_undeclared(text)?;
    let warning = notes.warning()?;
    let is_csv = !looks_like_prose(text, &table)
        && detect_and_parse(text, mime).is_some_and(|p| p.kind == StructuredKind::Csv);
    is_csv.then_some(warning)
}

/// JSON and YAML values that no cell holds because their text was not found as read.
fn unlocated_warning(text: &str, mime: &str) -> Option<String> {
    let n = detect_and_parse(text, mime)?.unlocated;
    (n > 0).then(|| {
        format!(
            "table: {n} value{} not read: written with an escape or in another number form, so no source position was found",
            if n == 1 { "" } else { "s" }
        )
    })
}

/// Counts, per dotted path, the arrays inside table rows and the nested values beside the
/// tables of a root object: [`flatten`] makes cells of scalars and nested objects only.
fn nested_warning(text: &str, mime: &str) -> Option<String> {
    let kind = detect_and_parse(text, mime)?.kind;
    let mut lost: BTreeMap<String, usize> = BTreeMap::new();
    fn rows_in(prefix: &str, v: &Value, lost: &mut BTreeMap<String, usize>) {
        match v {
            Value::Object(m) => {
                for (k, child) in m {
                    let key = if prefix.is_empty() {
                        k.clone()
                    } else {
                        format!("{prefix}.{k}")
                    };
                    rows_in(&key, child, lost);
                }
            }
            Value::Array(_) => *lost.entry(prefix.to_string()).or_default() += 1,
            _ => {}
        }
    }
    let root = |root: Value, lost: &mut BTreeMap<String, usize>| match root {
        Value::Array(items) => items.iter().for_each(|it| rows_in("", it, lost)),
        Value::Object(map) => {
            let tables = map.values().any(
                |v| matches!(v, Value::Array(a) if !a.is_empty() && a.iter().all(Value::is_object)),
            );
            for (k, v) in &map {
                match v {
                    Value::Array(a) if !a.is_empty() && a.iter().all(Value::is_object) => {
                        for it in a {
                            rows_in(k, it, lost);
                        }
                    }
                    Value::Array(a) if a.is_empty() => {}
                    Value::Array(_) => *lost.entry(k.clone()).or_default() += 1,
                    Value::Object(_) if tables => *lost.entry(k.clone()).or_default() += 1,
                    Value::Object(_) => rows_in(k, v, lost),
                    _ => {}
                }
            }
        }
        _ => {}
    };
    match kind {
        StructuredKind::Json => root(serde_json::from_str(text).ok()?, &mut lost),
        StructuredKind::Yaml => root(serde_yaml::from_str(text).ok()?, &mut lost),
        StructuredKind::Jsonl => {
            for (v, _) in jsonl_lines(text)?.items {
                rows_in("", &v, &mut lost);
            }
        }
        _ => return None,
    }
    let total: usize = lost.values().sum();
    if total == 0 {
        return None;
    }
    let list: Vec<String> = lost.iter().map(|(k, n)| format!("`{k}` {n}")).collect();
    Some(format!(
        "table: {total} nested value{} not read as cells ({})",
        if total == 1 { "" } else { "s" },
        list.join(", ")
    ))
}

// ---------------------------------------------------------------------------
// JSON
// ---------------------------------------------------------------------------

fn scalar_text(v: &Value) -> Option<String> {
    match v {
        Value::String(s) => Some(s.clone()),
        Value::Number(n) => Some(n.to_string()),
        Value::Bool(b) => Some(b.to_string()),
        _ => None,
    }
}

fn flatten(prefix: &str, v: &Value, out: &mut Vec<(String, String)>) {
    match v {
        Value::Object(m) => {
            for (k, child) in m {
                let key = if prefix.is_empty() {
                    k.clone()
                } else {
                    format!("{prefix}.{k}")
                };
                flatten(&key, child, out);
            }
        }
        other => {
            if let Some(s) = scalar_text(other) {
                out.push((prefix.to_string(), s));
            }
        }
    }
}

/// Locates `needle` (a JSON scalar) in `chars` from `from`, returning char offsets of
/// the value itself (inside quotes for strings).
fn locate(chars: &[char], needle: &str, is_string: bool, from: usize) -> Option<(usize, usize)> {
    let encoded: Vec<char> = if is_string {
        serde_json::to_string(needle).ok()?.chars().collect()
    } else {
        needle.chars().collect()
    };
    if encoded.is_empty() || from >= chars.len() {
        return None;
    }
    let mut i = from;
    while i + encoded.len() <= chars.len() {
        if chars[i..i + encoded.len()] == encoded[..] {
            return Some(if is_string {
                (i + 1, i + encoded.len() - 1)
            } else {
                (i, i + encoded.len())
            });
        }
        i += 1;
    }
    None
}

pub fn parse_json(text: &str) -> Option<ParsedStructured> {
    let root: Value = serde_json::from_str(text).ok()?;
    let chars: Vec<char> = text.chars().collect();
    let mut tables = Vec::new();
    let unlocated = std::cell::Cell::new(0usize);

    let build =
        |context: &[(String, Value)], items: &[Value], cursor: &mut usize| -> Option<Table> {
            if items.is_empty() || !items.iter().all(|v| v.is_object()) {
                return None;
            }
            let mut headers: Vec<String> = context.iter().map(|(k, _)| k.clone()).collect();
            let mut flat_rows = Vec::with_capacity(items.len());
            for it in items {
                let mut f = Vec::new();
                flatten("", it, &mut f);
                for (k, _) in &f {
                    if !headers.contains(k) {
                        headers.push(k.clone());
                    }
                }
                flat_rows.push(f);
            }
            // serde_json sorts object keys; restore the author's column order from where each
            // key first appears in the source (flattened keys use their last segment).
            let first_at = |k: &str| -> usize {
                let leaf = k.rsplit('.').next().unwrap_or(k);
                text.find(&format!("\"{leaf}\"")).unwrap_or(usize::MAX)
            };
            let ctx_n = context.len();
            headers[ctx_n..].sort_by_key(|k| first_at(k));
            // Context cells: located once, shared by every row.
            let ctx_cells: Vec<Option<Cell>> = context
                .iter()
                .map(|(_, v)| {
                    let s = scalar_text(v)?;
                    let (a, b) = locate(&chars, &s, v.is_string(), 0)?;
                    Some(Cell {
                        value: s,
                        char_start: a,
                        char_end: b,
                    })
                })
                .collect();
            let mut rows = Vec::with_capacity(items.len());
            for it in items.iter() {
                let mut row: Vec<Option<Cell>> = vec![None; headers.len()];
                for (i, c) in ctx_cells.iter().enumerate() {
                    row[i] = c.clone();
                }
                let mut row_end = *cursor;
                let mut leaves = Vec::new();
                flatten_values("", it, &mut leaves);
                for (k, s, is_str) in leaves {
                    let Some(col) = headers.iter().position(|h| *h == k) else {
                        continue;
                    };
                    if let Some((a, b)) = locate(&chars, &s, is_str, *cursor) {
                        row_end = row_end.max(b);
                        row[col] = (!s.trim().is_empty()).then_some(Cell {
                            value: s,
                            char_start: a,
                            char_end: b,
                        });
                    } else if !s.trim().is_empty() {
                        unlocated.set(unlocated.get() + 1);
                    }
                }
                *cursor = row_end;
                rows.push(row);
            }
            Some(Table {
                headers,
                rows,
                header_rows: 0,
            })
        };

    let mut cursor = 0usize;
    match &root {
        Value::Array(items) => {
            if let Some(t) = build(&[], items, &mut cursor) {
                tables.push(t);
            }
        }
        Value::Object(map) => {
            let context: Vec<(String, Value)> = map
                .iter()
                .filter(|(_, v)| scalar_text(v).is_some())
                .map(|(k, v)| (k.clone(), v.clone()))
                .collect();
            // serde_json walks keys sorted, not in the order they are written: each
            // array is read from where its own key is written, so a sibling array written
            // later (`customers` after `orders`) does not leave the cursor past the rows
            // of one written earlier.
            let keys = top_key_offsets(&chars, KeyStyle::Json);
            for (k, v) in map.iter() {
                if let Value::Array(items) = v {
                    cursor = keys.get(k.as_str()).copied().unwrap_or(0);
                    if let Some(t) = build(&context, items, &mut cursor) {
                        tables.push(t);
                    }
                }
            }
            if tables.is_empty() && !context.is_empty() {
                if let Some(t) = build(&[], std::slice::from_ref(&root), &mut cursor) {
                    tables.push(t);
                }
            }
        }
        _ => {}
    }
    (!tables.is_empty()).then_some(ParsedStructured {
        kind: StructuredKind::Json,
        tables,
        prose: vec![],
        unlocated: unlocated.get(),
    })
}

/// Line numbers of skipped JSON Lines named in a warning.
const MAX_SKIPPED_NAMED: usize = 10;

/// The objects of a JSON Lines text, each with the char offset of its line.
struct JsonlLines {
    items: Vec<(Value, usize)>,
    /// Non-empty lines that are not a JSON object (broken, or cut off while written).
    skipped: usize,
    skipped_lines: Vec<usize>,
}

/// Reads JSON Lines, skipping lines that are not a JSON object. `None` unless most
/// non-empty lines are objects.
fn jsonl_lines(text: &str) -> Option<JsonlLines> {
    let mut items = Vec::new();
    let mut skipped = 0usize;
    let mut skipped_lines = Vec::new();
    let mut chars_at = 0usize;
    for (n, line) in text.split_inclusive('\n').enumerate() {
        let start = chars_at;
        chars_at += line.chars().count();
        let t = line.trim();
        if t.is_empty() {
            continue;
        }
        match serde_json::from_str::<Value>(t) {
            Ok(v) if v.is_object() => items.push((v, start)),
            _ => {
                skipped += 1;
                if skipped_lines.len() < MAX_SKIPPED_NAMED {
                    skipped_lines.push(n + 1);
                }
            }
        }
    }
    if items.is_empty() || items.len() <= skipped {
        return None;
    }
    if skipped > 0 {
        tracing::debug!(
            lines_read = items.len(),
            skipped,
            "JSON Lines table: broken or cut-off lines skipped"
        );
    }
    Some(JsonlLines {
        items,
        skipped,
        skipped_lines,
    })
}

/// Parses newline-delimited JSON (JSONL / NDJSON): one JSON object per non-empty line.
/// Broken or cut-off lines are skipped when most lines read ([`table_warning`] says so).
pub fn parse_jsonl(text: &str) -> Option<ParsedStructured> {
    let lines = jsonl_lines(text)?;
    let repaired = lines.skipped > 0;
    let (items, line_starts): (Vec<Value>, Vec<usize>) = lines.items.into_iter().unzip();
    if items.len() < 2 {
        return None;
    }
    let chars: Vec<char> = text.chars().collect();
    let mut headers: Vec<String> = Vec::new();
    for it in &items {
        let mut f = Vec::new();
        flatten("", it, &mut f);
        for (k, _) in &f {
            if !headers.contains(k) {
                headers.push(k.clone());
            }
        }
    }
    let first_at = |k: &str| -> usize {
        let leaf = k.rsplit('.').next().unwrap_or(k);
        text.find(&format!("\"{leaf}\"")).unwrap_or(usize::MAX)
    };
    headers.sort_by_key(|k| first_at(k));
    if headers.len() < 2 {
        return None;
    }
    let mut cursor = 0usize;
    let mut rows = Vec::with_capacity(items.len());
    for (it, &line_start) in items.iter().zip(&line_starts) {
        // A skipped line's text is never quoted for the next row's values.
        if repaired {
            cursor = cursor.max(line_start);
        }
        let mut row: Vec<Option<Cell>> = vec![None; headers.len()];
        let mut row_end = cursor;
        let mut leaves = Vec::new();
        flatten_values("", it, &mut leaves);
        for (k, s, is_str) in leaves {
            let Some(col) = headers.iter().position(|h| *h == k) else {
                continue;
            };
            if let Some((a, b)) = locate(&chars, &s, is_str, cursor) {
                row_end = row_end.max(b);
                row[col] = (!s.trim().is_empty()).then_some(Cell {
                    value: s,
                    char_start: a,
                    char_end: b,
                });
            }
        }
        cursor = row_end;
        rows.push(row);
    }
    Some(ParsedStructured {
        kind: StructuredKind::Jsonl,
        unlocated: 0,
        tables: vec![Table {
            headers,
            rows,
            header_rows: 0,
        }],
        prose: vec![],
    })
}

#[derive(Clone, Copy)]
enum KeyStyle {
    Json,
    Yaml,
}

/// Char offset just after each key of the top-level mapping (where it is first written).
/// JSON keys are found by a scan that skips strings and nested values; YAML keys are the
/// unindented `key:` lines.
fn top_key_offsets(chars: &[char], style: KeyStyle) -> std::collections::HashMap<String, usize> {
    let mut out = std::collections::HashMap::new();
    match style {
        KeyStyle::Json => {
            let (mut depth, mut i) = (0usize, 0usize);
            while i < chars.len() {
                match chars[i] {
                    '{' | '[' => depth += 1,
                    '}' | ']' => depth = depth.saturating_sub(1),
                    '"' => {
                        let start = i;
                        i += 1;
                        while i < chars.len() && chars[i] != '"' {
                            if chars[i] == '\\' {
                                i += 1;
                            }
                            i += 1;
                        }
                        if depth == 1 {
                            let quoted: String =
                                chars[start..(i + 1).min(chars.len())].iter().collect();
                            let mut j = i + 1;
                            while j < chars.len() && chars[j].is_whitespace() {
                                j += 1;
                            }
                            if chars.get(j) == Some(&':') {
                                if let Ok(k) = serde_json::from_str::<String>(&quoted) {
                                    out.entry(k).or_insert(j + 1);
                                }
                            }
                        }
                    }
                    _ => {}
                }
                i += 1;
            }
        }
        KeyStyle::Yaml => {
            let mut at = 0usize;
            let text: String = chars.iter().collect();
            for line in text.split('\n') {
                let n = line.chars().count();
                let first = line.chars().next();
                if !matches!(first, None | Some(' ' | '\t' | '-' | '#' | '%')) {
                    if let Some((k, _)) = line.split_once(':') {
                        let after = at + k.chars().count() + 1;
                        let k = k.trim().trim_matches(|c| c == '"' || c == '\'');
                        out.entry(k.to_string()).or_insert(after);
                    }
                }
                at += n + 1;
            }
        }
    }
    out
}

fn locate_raw(chars: &[char], needle: &str, from: usize) -> Option<(usize, usize)> {
    let target: Vec<char> = needle.chars().collect();
    if target.is_empty() || from >= chars.len() {
        return None;
    }
    let mut i = from;
    while i + target.len() <= chars.len() {
        if chars[i..i + target.len()] == target[..] {
            return Some((i, i + target.len()));
        }
        i += 1;
    }
    None
}

/// Parses structured YAML (sequence of mappings, or mapping with context scalars + sequence of mappings).
pub fn parse_yaml(text: &str) -> Option<ParsedStructured> {
    let root: Value = serde_yaml::from_str(text).ok()?;
    let chars: Vec<char> = text.chars().collect();
    let mut tables = Vec::new();
    let unlocated = std::cell::Cell::new(0usize);

    let build =
        |context: &[(String, Value)], items: &[Value], cursor: &mut usize| -> Option<Table> {
            if items.is_empty() || !items.iter().all(|v| v.is_object()) {
                return None;
            }
            let mut headers: Vec<String> = context.iter().map(|(k, _)| k.clone()).collect();
            for it in items {
                let mut f = Vec::new();
                flatten("", it, &mut f);
                for (k, _) in &f {
                    if !headers.contains(k) {
                        headers.push(k.clone());
                    }
                }
            }
            let first_at = |k: &str| -> usize {
                let leaf = k.rsplit('.').next().unwrap_or(k);
                text.find(&format!("{leaf}:")).unwrap_or(usize::MAX)
            };
            let ctx_n = context.len();
            headers[ctx_n..].sort_by_key(|k| first_at(k));
            let ctx_cells: Vec<Option<Cell>> = context
                .iter()
                .map(|(_, v)| {
                    let s = scalar_text(v)?;
                    let (a, b) = locate_raw(&chars, &s, 0)?;
                    Some(Cell {
                        value: s,
                        char_start: a,
                        char_end: b,
                    })
                })
                .collect();
            let mut rows = Vec::with_capacity(items.len());
            for it in items {
                let mut row: Vec<Option<Cell>> = vec![None; headers.len()];
                for (i, c) in ctx_cells.iter().enumerate() {
                    row[i] = c.clone();
                }
                let mut row_end = *cursor;
                let mut leaves = Vec::new();
                flatten_values("", it, &mut leaves);
                for (k, s, _) in leaves {
                    let Some(col) = headers.iter().position(|h| *h == k) else {
                        continue;
                    };
                    if let Some((a, b)) = locate_raw(&chars, &s, *cursor) {
                        row_end = row_end.max(b);
                        row[col] = (!s.trim().is_empty()).then_some(Cell {
                            value: s,
                            char_start: a,
                            char_end: b,
                        });
                    } else if !s.trim().is_empty() {
                        unlocated.set(unlocated.get() + 1);
                    }
                }
                *cursor = row_end;
                rows.push(row);
            }
            Some(Table {
                headers,
                rows,
                header_rows: 0,
            })
        };

    let mut cursor = 0usize;
    match &root {
        Value::Array(items) => {
            if let Some(t) = build(&[], items, &mut cursor).filter(|t| t.headers.len() >= 2) {
                tables.push(t);
            }
        }
        Value::Object(map) => {
            let context: Vec<(String, Value)> = map
                .iter()
                .filter(|(_, v)| scalar_text(v).is_some())
                .map(|(k, v)| (k.clone(), v.clone()))
                .collect();
            // As in JSON: each array is read from where its own key is written.
            let keys = top_key_offsets(&chars, KeyStyle::Yaml);
            for (k, v) in map.iter() {
                if let Value::Array(items) = v {
                    cursor = keys.get(k.as_str()).copied().unwrap_or(0);
                    if let Some(t) = build(&context, items, &mut cursor) {
                        tables.push(t);
                    }
                }
            }
            // A one-column array is a table only beside a wider one (`customers: [{email: ..}]`
            // next to `orders`), so its rows are not lost.
            if tables.iter().all(|t: &Table| t.headers.len() < 2) {
                tables.clear();
            }
            // A single record (`name: ...\nrole: ...`) is a one-row table, as in JSON.
            if tables.is_empty() && context.len() >= 2 {
                if let Some(t) = build(&[], std::slice::from_ref(&root), &mut cursor) {
                    tables.push(t);
                }
            }
        }
        _ => {}
    }
    (!tables.is_empty()).then_some(ParsedStructured {
        kind: StructuredKind::Yaml,
        tables,
        prose: vec![],
        unlocated: unlocated.get(),
    })
}

fn flatten_values(prefix: &str, v: &Value, out: &mut Vec<(String, String, bool)>) {
    match v {
        Value::Object(m) => {
            for (k, child) in m {
                let key = if prefix.is_empty() {
                    k.clone()
                } else {
                    format!("{prefix}.{k}")
                };
                flatten_values(&key, child, out);
            }
        }
        other => {
            if let Some(s) = scalar_text(other) {
                out.push((prefix.to_string(), s, other.is_string()));
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Markdown
// ---------------------------------------------------------------------------

fn is_separator_row(line: &str) -> bool {
    text_tables::is_markdown_separator(line)
}

fn split_md_row(line: &str, line_start: usize) -> Vec<Cell> {
    let chars: Vec<char> = line.chars().collect();
    let mut cells = Vec::new();
    let mut seg_start: Option<usize> = None;
    for (i, &c) in chars.iter().enumerate() {
        if c == '|' && (i == 0 || chars[i - 1] != '\\') {
            if let Some(s) = seg_start {
                let seg: String = chars[s..i].iter().collect();
                let lead = seg.chars().take_while(|c| c.is_whitespace()).count();
                let val = seg.trim().to_string();
                let a = line_start + s + lead;
                cells.push(Cell {
                    char_end: a + val.chars().count(),
                    char_start: a,
                    value: val,
                });
            }
            seg_start = Some(i + 1);
        }
    }
    cells
}

/// An ATX heading line: `#` to `######` then a space or the line end.
fn is_heading_line(l: &str) -> bool {
    let t = l.trim();
    let hashes = t.bytes().take_while(|b| *b == b'#').count();
    (1..=6).contains(&hashes) && t[hashes..].chars().next().is_none_or(char::is_whitespace)
}

/// True when some line of `text` is a pipe table's separator row (`| --- | --- |`): a
/// cheap test, with no parsing, that the text may hold a Markdown table.
pub fn has_separator_row(text: &str) -> bool {
    text.contains('|') && text.lines().any(is_separator_row)
}

/// A cheap test that `text` may hold a table [`markdown_table_blocks`] reads: a Markdown
/// separator row, or a text table's rule, border or aligned columns
/// ([`text_tables::may_hold`]).
pub fn may_hold_table(text: &str) -> bool {
    has_separator_row(text) || text_tables::may_hold(text)
}

/// The text of a heading line without its `#` marks: `## Staff ##` -> `Staff`.
fn heading_text(l: &str) -> &str {
    l.trim()
        .trim_start_matches('#')
        .trim_end_matches('#')
        .trim()
}

/// One table of a text, as [`parse_markdown`] reads it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TableBlock {
    /// Char range from the table's first line start (a top border included) to the last
    /// line's end.
    pub start: usize,
    pub end: usize,
    /// 0-based line of the table's first line.
    pub line: usize,
    /// The heading right above the table (blank lines aside), e.g. an HTML `<caption>`.
    pub title: Option<String>,
    /// The last heading anywhere above the table: the section it sits in.
    pub section: Option<String>,
}

/// The tables of a text with the prose around them: what [`parse_markdown`] and
/// [`markdown_table_blocks`] share.
struct Scanned {
    tables: Vec<(text_tables::TextTable, TableBlock)>,
    prose: Vec<(usize, usize)>,
}

/// Reads the tables of `text` ([`text_tables::find`]: Markdown pipe tables and text tables
/// of every shape) and the prose ranges outside them. A run of lines that are only `#`
/// headings (a table's title) holds no facts, so it is not prose; neither are the
/// prompts and footers a database shell prints around its tables. An offline run of a
/// titled table, or of a pasted `mysql>` session, then needs no model.
///
/// With `in_prose` false, text tables count only when no prose lies beside them (a pasted
/// `mysql>` session, a `.rst` table file): a model that reads a document's prose then
/// reads it as it always has, text tables included. The offline carving of a document's
/// tables ([`markdown_table_blocks`]) passes true.
fn scan(text: &str, in_prose: bool) -> Scanned {
    let lines = text_tables::split_lines(text);
    let found = text_tables::find(&lines);
    let s = scan_lines(text, &lines, found.clone());
    if in_prose
        || s.prose.is_empty()
        || found
            .iter()
            .all(|t| t.kind == text_tables::TextTableKind::Markdown)
    {
        return s;
    }
    tracing::debug!(
        tables = found.len(),
        "text tables beside prose left to the prose reader; Markdown pipe tables only"
    );
    let markdown = found
        .into_iter()
        .filter(|t| t.kind == text_tables::TextTableKind::Markdown)
        .collect();
    scan_lines(text, &lines, markdown)
}

fn scan_lines(
    text: &str,
    lines: &[text_tables::Line<'_>],
    found: Vec<text_tables::TextTable>,
) -> Scanned {
    let chrome = text_tables::chrome_lines(lines, &found);
    let total = text.chars().count();
    let mut tables = Vec::with_capacity(found.len());
    let mut prose = Vec::new();
    let mut prose_start: Option<usize> = None;
    let mut prose_has_text = false;
    let mut above: Option<&str> = None;
    let mut section: Option<&str> = None;
    let mut next = found.into_iter().peekable();
    let mut i = 0usize;
    while i < lines.len() {
        let l = lines[i];
        if let Some(t) = next.next_if(|t| t.first == i) {
            if let Some(ps) = prose_start.take().filter(|_| prose_has_text) {
                prose.push((ps, l.off));
            }
            prose_has_text = false;
            let last = lines[t.last];
            let block = TableBlock {
                start: l.off,
                end: last.off + last.text.trim_end().chars().count(),
                line: i,
                title: above.map(str::to_string),
                section: section.map(str::to_string),
            };
            above = None;
            i = t.last + 1;
            if t.usable() {
                tables.push((t, block));
            }
            continue;
        }
        if !l.text.trim().is_empty() && chrome.binary_search(&i).is_err() {
            prose_start.get_or_insert(l.off);
            if is_heading_line(l.text) {
                let h = heading_text(l.text);
                if !h.is_empty() {
                    above = Some(h);
                    section = Some(h);
                }
            } else {
                prose_has_text = true;
                above = None;
            }
        }
        i += 1;
    }
    if let Some(ps) = prose_start.filter(|_| prose_has_text) {
        prose.push((ps, total));
    }
    if !chrome.is_empty() {
        tracing::debug!(
            lines = chrome.len(),
            "database shell prompts and footers around text tables skipped"
        );
    }
    Scanned { tables, prose }
}

/// The tables of a text in which prose and tables mix (a document converted to text:
/// HTML, DOCX, PDF, PPTX, HWP, ODT, RTF; an e-mail body; a terminal session), and how
/// many chars of prose lie outside them, counted as [`parse_markdown`] counts its `prose`
/// ranges. A table is what [`parse_markdown`] reads as one: a Markdown pipe table or a
/// text table ([`text_tables`]).
pub fn markdown_table_blocks(text: &str) -> (Vec<TableBlock>, usize) {
    let s = scan(text, true);
    let prose = s.prose.iter().map(|(a, b)| b - a).sum();
    (s.tables.into_iter().map(|(_, b)| b).collect(), prose)
}

/// The tables of a text, Markdown pipe tables and text tables alike, with the prose
/// ranges outside them; `None` when it holds no table. Text tables beside prose are left
/// in the prose (see [`scan`]); [`markdown_table_blocks`] carves them out offline.
pub fn parse_markdown(text: &str) -> Option<ParsedStructured> {
    let s = scan(text, false);
    let tables: Vec<Table> = s
        .tables
        .into_iter()
        .map(|(t, _)| {
            let (mut headers, mut rows) = (t.headers, t.rows);
            let header_rows = csv::merge_header_rows(&mut headers, &mut rows);
            Table {
                headers,
                rows,
                header_rows,
            }
        })
        .collect();
    (!tables.is_empty()).then_some(ParsedStructured {
        kind: StructuredKind::Markdown,
        tables,
        prose: s.prose,
        unlocated: 0,
    })
}

// ---------------------------------------------------------------------------
// Header -> schema mapping
// ---------------------------------------------------------------------------

pub mod header_match;
pub mod text_tables;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ColumnRole {
    /// The column holds the name of an entity of this type.
    EntityName(String),
    /// The column holds a property of the entity of this type in the same row.
    Property(String, String),
    Ignore,
}

#[derive(Debug, Clone, Default)]
pub struct HeaderMapping {
    pub columns: Vec<Option<ColumnRole>>,
    /// Explicit relation choices for column pairs: (relation, source col, target col).
    pub links: Vec<(String, usize, usize)>,
    /// Entity-name columns that hold the type's key, with that key property: the cell is
    /// both the entity's name and its key.
    pub keys: Vec<(usize, String)>,
}

fn type_aliases(schema: &OntologySchema) -> Vec<(String, Vec<String>)> {
    schema
        .entity_types
        .iter()
        .map(|et| {
            let mut names = vec![normalize(&et.name)];
            names.extend(et.synonyms.iter().map(|s| normalize(s)));
            (et.name.clone(), names)
        })
        .collect()
}

/// Maps the headers the schema can map without a model. `None` = unresolved.
pub fn deterministic_mapping(headers: &[String], schema: &OntologySchema) -> HeaderMapping {
    deterministic_mapping_rows(headers, &[], schema)
}

/// [`deterministic_mapping`] of a whole table: its first rows' cells break ties between
/// properties a header fits equally (a `Date` column of dates).
pub fn deterministic_mapping_table(t: &Table, schema: &OntologySchema) -> HeaderMapping {
    deterministic_mapping_rows(&t.headers, &t.rows, schema)
}

/// The exact rules below first, then [`header_match::plan`] (the rules the record-table
/// reader uses) for every column they leave open.
fn deterministic_mapping_rows(
    headers: &[String],
    rows: &[Vec<Option<Cell>>],
    schema: &OntologySchema,
) -> HeaderMapping {
    let mut m = exact_mapping(headers, schema);
    let keyed = headers
        .iter()
        .any(|h| header_match::junction::key_type(schema, h).is_some());
    if !keyed && m.columns.iter().all(Option::is_some) {
        return m;
    }
    let plan = header_match::plan(schema, headers, rows);
    map_key_columns(&mut m, &plan, headers, schema);
    // Types the plan gives a name column, so their properties have an entity to sit on.
    let plan_names: Vec<String> = plan
        .columns
        .iter()
        .filter_map(|c| match c {
            Some(header_match::HeaderRole::Name(t))
            | Some(header_match::HeaderRole::Entity { ty: t, .. }) => Some(t.clone()),
            _ => None,
        })
        .collect();
    for (i, role) in plan.columns.into_iter().enumerate() {
        if m.columns[i].is_some() {
            continue;
        }
        let role = match role {
            Some(header_match::HeaderRole::Name(ty))
            | Some(header_match::HeaderRole::Entity { ty, .. }) => ColumnRole::EntityName(ty),
            Some(header_match::HeaderRole::Prop(ty, p)) => ColumnRole::Property(ty, p),
            None => continue,
        };
        let named = |ty: &str| {
            m.columns
                .iter()
                .any(|c| matches!(c, Some(ColumnRole::EntityName(t)) if t == ty))
        };
        match &role {
            // One name column per type: a second would make a second entity of each row.
            ColumnRole::EntityName(ty) if named(ty) => continue,
            // A property with no column naming its entity could attach to nothing; the
            // column stays open for the model.
            ColumnRole::Property(ty, _) if !plan_names.contains(ty) && !named(ty) => continue,
            _ => {}
        }
        tracing::debug!(header = %headers[i], role = ?role, "header matched by the shared header rules");
        m.columns[i] = Some(role);
    }
    for (c, found) in self_links_by_values(&m, rows, schema) {
        if let Ok((rel, e, ty)) = found {
            tracing::info!(header = %headers[c], relation = %rel, "column matched to a relation from its row by its values");
            m.columns[c] = Some(ColumnRole::EntityName(ty));
            m.links.push((rel, e, c));
        }
    }
    m
}

/// Key columns name the entity they identify, so a type with no name column is made from
/// them: every end of a junction table, with the relations its rows state, and else the key
/// column of each type nothing names (`sku`, or the row's own `line_id`).
fn map_key_columns(
    m: &mut HeaderMapping,
    plan: &header_match::TablePlan,
    headers: &[String],
    schema: &OntologySchema,
) {
    use header_match::junction::{key_type, single_key};
    if let Some(j) = &plan.junction {
        for (c, ty) in &j.ends {
            m.columns[*c] = Some(ColumnRole::EntityName(ty.clone()));
        }
        for (c, role) in &j.described {
            if let header_match::HeaderRole::Prop(ty, p) = role {
                m.columns[*c] = Some(ColumnRole::Property(ty.clone(), p.clone()));
            }
        }
        m.links.extend(j.links.iter().cloned());
    } else {
        for (c, h) in headers.iter().enumerate() {
            let Some(et) = key_type(schema, h) else {
                continue;
            };
            let named = m
                .columns
                .iter()
                .any(|r| matches!(r, Some(ColumnRole::EntityName(t)) if *t == et.name));
            let planned = plan.row_type.as_deref() == Some(et.name.as_str())
                || matches!(&plan.columns[c], Some(header_match::HeaderRole::Entity { ty, .. }) if *ty == et.name);
            if !named && planned {
                m.columns[c] = Some(ColumnRole::EntityName(et.name.clone()));
            }
        }
    }
    for (c, h) in headers.iter().enumerate() {
        let Some(ColumnRole::EntityName(ty)) = &m.columns[c] else {
            continue;
        };
        let key = key_type(schema, h)
            .filter(|et| et.name == *ty)
            .and_then(|et| single_key(schema, et));
        if let Some(k) = key {
            tracing::debug!(header = %h, entity_type = %ty, "key column names its type's entities");
            m.keys.push((c, k.to_string()));
        }
    }
}

/// Open columns whose filled cells mostly repeat the names of an entity column of type T
/// (`manager` holding names of the `employee` column): with exactly one relation from T
/// to T, that relation from the entity column to this one (`Ok((relation, entity
/// column, T))`); with several, their names (`Err`), so the column stays open and the
/// warning names them.
type SelfLink = (
    usize,
    std::result::Result<(String, usize, String), Vec<String>>,
);

fn self_links_by_values(
    m: &HeaderMapping,
    rows: &[Vec<Option<Cell>>],
    schema: &OntologySchema,
) -> Vec<SelfLink> {
    if rows.is_empty() {
        return Vec::new();
    }
    let named: Vec<(usize, &str, std::collections::HashSet<String>)> = m
        .columns
        .iter()
        .enumerate()
        .filter_map(|(i, r)| match r {
            Some(ColumnRole::EntityName(t)) => Some((
                i,
                t.as_str(),
                header_match::column_values(rows, i).into_iter().collect(),
            )),
            _ => None,
        })
        .collect();
    let mut out: Vec<SelfLink> = Vec::new();
    for c in (0..m.columns.len()).filter(|&c| m.columns[c].is_none()) {
        let values = header_match::column_values(rows, c);
        let Some((e, ty, _)) = named
            .iter()
            .find(|(_, _, set)| header_match::mostly_in(&values, set))
        else {
            continue;
        };
        let mut rels: Vec<String> = schema
            .relation_types
            .iter()
            .filter(|r| !r.is_nary() && r.source == *ty && r.target == *ty)
            .map(|r| r.name.clone())
            .collect();
        rels.sort();
        match rels.len() {
            0 => {}
            1 => out.push((c, Ok((rels.remove(0), *e, ty.to_string())))),
            _ => out.push((c, Err(rels))),
        }
    }
    out
}

/// Headers that name a type, `<type> <prop>`, or a property one type owns, exactly.
fn exact_mapping(headers: &[String], schema: &OntologySchema) -> HeaderMapping {
    let aliases = type_aliases(schema);
    let mut columns: Vec<Option<ColumnRole>> = Vec::with_capacity(headers.len());
    for h in headers {
        let n = normalize(h);
        let mut role = None;
        for (ty, names) in &aliases {
            if names.iter().any(|a| *a == n || format!("{a} name") == n) {
                role = Some(ColumnRole::EntityName(ty.clone()));
                break;
            }
        }
        if role.is_none() {
            // `<type> <prop>` such as `company city` is left for the model: it may be a link.
            for (ty, names) in &aliases {
                let et = schema.entity_types.iter().find(|e| &e.name == ty).unwrap();
                for prop in et.properties.keys().filter(|p| p.as_str() != "name") {
                    let pn = normalize(prop);
                    if names.iter().any(|a| format!("{a} {pn}") == n) {
                        role = Some(ColumnRole::Property(ty.clone(), prop.clone()));
                    }
                }
            }
        }
        if role.is_none() {
            let owners: Vec<&str> = schema
                .entity_types
                .iter()
                .filter(|e| {
                    e.properties
                        .keys()
                        .any(|p| p != "name" && normalize(p) == n)
                })
                .map(|e| e.name.as_str())
                .collect();
            if owners.len() == 1 {
                role = Some(ColumnRole::Property(
                    owners[0].to_string(),
                    header_prop(schema, owners[0], &n),
                ));
            }
        }
        if role.is_none() && n == "name" && schema.entity_types.len() == 1 {
            role = Some(ColumnRole::EntityName(schema.entity_types[0].name.clone()));
        }
        columns.push(role);
    }
    HeaderMapping {
        columns,
        ..Default::default()
    }
}

/// v12 extension of [`deterministic_mapping`]: resolves `<qualifier> <entity_alias>` headers
/// (e.g. `office city`, `hq city`, `headquarters location`, `branch city`) deterministically
/// to the matching entity type when no exact or property rule claimed the column.
pub fn deterministic_mapping_v12(headers: &[String], schema: &OntologySchema) -> HeaderMapping {
    with_qualified_types(deterministic_mapping(headers, schema), headers, schema)
}

/// [`deterministic_mapping_v12`] of a whole table, with its cells breaking ties as in
/// [`deterministic_mapping_table`].
pub fn deterministic_mapping_v12_table(t: &Table, schema: &OntologySchema) -> HeaderMapping {
    with_qualified_types(deterministic_mapping_table(t, schema), &t.headers, schema)
}

fn with_qualified_types(
    mut mapping: HeaderMapping,
    headers: &[String],
    schema: &OntologySchema,
) -> HeaderMapping {
    const QUALIFIERS: &[&str] = &[
        "office",
        "hq",
        "headquarters",
        "branch",
        "home",
        "work",
        "base",
        "main",
        "primary",
        "site",
        "hub",
        "regional",
        "local",
    ];
    let aliases = type_aliases(schema);
    for (i, h) in headers.iter().enumerate() {
        if mapping.columns[i].is_some() {
            continue;
        }
        let n = normalize(h);
        if let Some((prefix, suffix)) = n.split_once(' ') {
            if QUALIFIERS.contains(&prefix) {
                for (ty, names) in &aliases {
                    if names.iter().any(|a| a == suffix) {
                        mapping.columns[i] = Some(ColumnRole::EntityName(ty.clone()));
                        break;
                    }
                }
            }
        }
    }
    mapping
}

fn header_prop(schema: &OntologySchema, ty: &str, norm: &str) -> String {
    schema
        .entity_types
        .iter()
        .find(|e| e.name == ty)
        .and_then(|e| e.properties.keys().find(|p| normalize(p) == norm).cloned())
        .unwrap_or_else(|| norm.to_string())
}

/// What a mapping leaves out of a table, for `meta.warnings`: each column that still
/// matches nothing (by its header only, never a cell), and each type whose property
/// columns made no entity because no column names that type.
pub fn mapping_warnings(
    name: &str,
    t: &Table,
    m: &HeaderMapping,
    schema: &OntologySchema,
) -> Vec<String> {
    let unmatched: Vec<usize> = (0..t.headers.len())
        .filter(|&c| m.columns.get(c).is_none_or(Option::is_none))
        .collect();
    let plan = if unmatched.is_empty() && m.keys.is_empty() {
        header_match::TablePlan::default()
    } else {
        header_match::plan(schema, &t.headers, &t.rows)
    };
    let mut plan = plan;
    for (c, found) in self_links_by_values(m, &t.rows, schema) {
        if let Err(rels) = found {
            if !plan.ambiguous.iter().any(|(i, _)| *i == c) {
                plan.ambiguous.push((c, rels));
            }
        }
    }
    let mut out = plan.warnings(&t.headers, &unmatched);
    let mut orphans: Vec<(&str, Vec<&str>)> = Vec::new();
    for (c, role) in m.columns.iter().enumerate() {
        let Some(ColumnRole::Property(ty, _)) = role else {
            continue;
        };
        let named = m
            .columns
            .iter()
            .any(|r| matches!(r, Some(ColumnRole::EntityName(t)) if t == ty));
        if named {
            continue;
        }
        let h = t.headers.get(c).map(String::as_str).unwrap_or("");
        match orphans.iter_mut().find(|(t, _)| t == ty) {
            Some((_, cols)) => cols.push(h),
            None => orphans.push((ty.as_str(), vec![h])),
        }
    }
    for (ty, cols) in orphans {
        out.push(format!(
            "no column names a {ty}, so no {ty} was made and its columns {} were left out",
            cols.iter()
                .map(|c| format!("\"{}\"", c.trim()))
                .collect::<Vec<_>>()
                .join(", ")
        ));
    }
    // Ends of a junction table that nothing, a model's answer included, gave a relation.
    for u in plan.junction.iter().flat_map(|j| &j.undecided) {
        let (Some(a), b) = u.columns else { continue };
        if m.links
            .iter()
            .any(|(_, s, t)| (*s, *t) == (a, b) || (*s, *t) == (b, a))
        {
            continue;
        }
        let filled = |r: &Vec<Option<Cell>>, c: usize| r.get(c).is_some_and(Option::is_some);
        let rows = t
            .rows
            .iter()
            .filter(|r| filled(r, a) && filled(r, b))
            .count();
        if rows > 0 {
            out.push(u.warning(name, &t.headers, rows));
        }
    }
    for w in &out {
        tracing::warn!(rows = t.rows.len(), "{w}");
    }
    out
}

/// Relation types that connect two entity types, with direction (true = a is source).
pub fn relations_between(schema: &OntologySchema, a: &str, b: &str) -> Vec<(String, bool)> {
    let mut out = Vec::new();
    // An n-ary relation links a row's role columns all at once (`pipeline::nary`), never
    // two of them as a pair.
    for rt in schema.relation_types.iter().filter(|r| !r.is_nary()) {
        if rt.source == a && rt.target == b {
            out.push((rt.name.clone(), true));
        } else if rt.source == b && rt.target == a && a != b {
            out.push((rt.name.clone(), false));
        }
    }
    out
}

/// Column pairs whose relation the schema cannot decide alone (0 or >1 candidates are
/// ambiguous only when >1).
pub fn ambiguous_pairs(mapping: &HeaderMapping, schema: &OntologySchema) -> Vec<(usize, usize)> {
    let ents: Vec<(usize, &str)> = mapping
        .columns
        .iter()
        .enumerate()
        .filter_map(|(i, r)| match r {
            Some(ColumnRole::EntityName(t)) => Some((i, t.as_str())),
            _ => None,
        })
        .collect();
    let mut out = Vec::new();
    for x in 0..ents.len() {
        for y in (x + 1)..ents.len() {
            if relations_between(schema, ents[x].1, ents[y].1).len() > 1 {
                out.push((ents[x].0, ents[y].0));
            }
        }
    }
    out
}

/// Applies `M|col|Type[.prop]` / `M|col|-` / `L|REL|a|b` lines proposed by a model,
/// accepting only schema-valid values for still-unresolved columns.
pub fn apply_model_mapping(mapping: &mut HeaderMapping, schema: &OntologySchema, response: &str) {
    for line in response.lines() {
        let parts: Vec<&str> = line.trim().split('|').map(str::trim).collect();
        match parts.as_slice() {
            ["M", col, target] => {
                let Ok(col) = col.parse::<usize>() else {
                    continue;
                };
                if col >= mapping.columns.len() || mapping.columns[col].is_some() {
                    continue;
                }
                if *target == "-" {
                    mapping.columns[col] = Some(ColumnRole::Ignore);
                    continue;
                }
                let (ty, prop) = match target.split_once('.') {
                    Some((t, p)) => (t, Some(p)),
                    None => (*target, None),
                };
                let Some(et) = schema.entity_types.iter().find(|e| e.name == ty) else {
                    continue;
                };
                match prop {
                    None | Some("name") => {
                        mapping.columns[col] = Some(ColumnRole::EntityName(et.name.clone()))
                    }
                    Some(p) if et.properties.contains_key(p) => {
                        mapping.columns[col] =
                            Some(ColumnRole::Property(et.name.clone(), p.to_string()))
                    }
                    _ => {}
                }
            }
            ["L", rel, a, b] => {
                let (Ok(a), Ok(b)) = (a.parse::<usize>(), b.parse::<usize>()) else {
                    continue;
                };
                if schema.relation_types.iter().any(|r| r.name == *rel) {
                    mapping.links.push((rel.to_string(), a, b));
                }
            }
            _ => {}
        }
    }
}

/// A deterministic fact produced from a table row.
#[derive(Debug, Clone)]
pub struct RowEntity {
    pub entity_type: String,
    pub name: Cell,
    pub properties: BTreeMap<String, Cell>,
    pub row: usize,
}

#[derive(Debug, Clone)]
pub struct RowRelation {
    pub relation_type: String,
    /// Indices into the entity list returned alongside.
    pub source: usize,
    pub target: usize,
    pub row: usize,
}

/// Which entity-column pairs a row relates: every column links to the row's subject
/// (its hub entity column) when the schema has exactly one relation for that pair;
/// otherwise to the nearest other column it has exactly one relation with. A row that
/// lists `project, lead, organization, tool` therefore yields LEADS, PART_OF and USES,
/// never WORKS_FOR(lead, organization). Model-proposed links override a pair.
pub fn row_links(mapping: &HeaderMapping, schema: &OntologySchema) -> Vec<(String, usize, usize)> {
    let ents: Vec<(usize, &str)> = mapping
        .columns
        .iter()
        .enumerate()
        .filter_map(|(i, r)| match r {
            Some(ColumnRole::EntityName(t)) => Some((i, t.as_str())),
            _ => None,
        })
        .collect();
    let mut links: Vec<(String, usize, usize)> = Vec::new();
    let unique = |a: &str, b: &str| -> Option<(String, bool)> {
        let opts = relations_between(schema, a, b);
        (opts.len() == 1).then(|| opts[0].clone())
    };
    // The row's subject is the hub column: the one with a unique schema relation to the
    // most other columns (ties go to the leftmost), so column order does not matter.
    let hub = ents
        .iter()
        .enumerate()
        .max_by_key(|(k, (c, t))| {
            let n = ents
                .iter()
                .filter(|(c2, t2)| c2 != c && unique(t, t2).is_some())
                .count();
            (n, std::cmp::Reverse(*k))
        })
        .map(|(_, e)| *e);
    if let Some((subject, subject_ty)) = hub {
        for &(col, ty) in ents.iter().filter(|(c, _)| *c != subject) {
            let target = if let Some(r) = unique(subject_ty, ty) {
                Some((subject, r))
            } else {
                ents.iter()
                    .filter(|(c, _)| *c != col && *c != subject)
                    .min_by_key(|(c, _)| c.abs_diff(col))
                    .and_then(|&(c, t)| unique(t, ty).map(|r| (c, r)))
            };
            if let Some((other, (rel, other_is_source))) = target {
                let (s, t) = if other_is_source {
                    (other, col)
                } else {
                    (col, other)
                };
                links.push((rel, s, t));
            }
        }
    }
    for (rel, a, b) in &mapping.links {
        links.retain(|(_, x, y)| !((x == a && y == b) || (x == b && y == a)));
        links.push((rel.clone(), *a, *b));
    }
    links
}

/// Turns mapped rows into entities and relations. Columns still unresolved are ignored.
pub fn extract_rows(
    table: &Table,
    mapping: &HeaderMapping,
    schema: &OntologySchema,
) -> (Vec<RowEntity>, Vec<RowRelation>) {
    let mut ents = Vec::new();
    let mut rels = Vec::new();
    for_each_row(table, mapping, schema, |re, rr| {
        let base = ents.len();
        ents.extend_from_slice(re);
        rels.extend(rr.iter().map(|r| RowRelation {
            source: base + r.source,
            target: base + r.target,
            ..r.clone()
        }));
    });
    (ents, rels)
}

/// Streams [`extract_rows`] one row at a time: `f` gets the row's entities and its
/// relations (indices into that row's entities). The buffers are reused across rows,
/// so memory does not grow with the table.
/// Builds the single header-mapping question for every table whose columns are not
/// fully resolved (or whose entity pairs are ambiguous). Empty when nothing needs a model.
pub fn mapping_question(
    tables: &[Table],
    mappings: &[HeaderMapping],
    schema: &OntologySchema,
) -> String {
    let mut ask = String::new();
    for (ti, (t, m)) in tables.iter().zip(mappings).enumerate() {
        let unresolved = (0..t.headers.len()).any(|c| m.columns[c].is_none());
        let ambiguous = ambiguous_pairs(m, schema);
        if !unresolved && ambiguous.is_empty() {
            continue;
        }
        ask.push_str(&format!("TABLE {}\nCOLUMNS\n", ti + 1));
        for (c, h) in t.headers.iter().enumerate() {
            let state = match &m.columns[c] {
                None => "unresolved".to_string(),
                Some(ColumnRole::EntityName(ty)) => format!("= {ty}"),
                Some(ColumnRole::Property(ty, p)) => format!("= {ty}.{p}"),
                Some(ColumnRole::Ignore) => "= -".to_string(),
            };
            ask.push_str(&format!("{c}|{h}|{state}\n"));
        }
        for (a, b) in &ambiguous {
            ask.push_str(&format!("AMBIGUOUS {a}|{b}\n"));
        }
        ask.push_str("SAMPLE ROWS\n");
        for row in t.rows.iter().take(3) {
            let cells: Vec<String> = row
                .iter()
                .map(|c| c.as_ref().map(|c| c.value.clone()).unwrap_or_default())
                .collect();
            ask.push_str(&cells.join(" | "));
            ask.push('\n');
        }
    }
    ask
}

/// Splits a multi-table header-mapping answer by its `TABLE n` markers and applies
/// each part to the matching table's mapping.
pub fn apply_mapping_answer(mappings: &mut [HeaderMapping], schema: &OntologySchema, answer: &str) {
    let n = mappings.len();
    let mut current = 0usize;
    let mut per_table: Vec<String> = vec![String::new(); n];
    for line in answer.lines() {
        let t = line.trim();
        if let Some(k) = t
            .strip_prefix("TABLE ")
            .and_then(|k| k.trim().parse::<usize>().ok())
        {
            current = k.saturating_sub(1).min(n.saturating_sub(1));
            continue;
        }
        if !per_table.is_empty() {
            per_table[current].push_str(t);
            per_table[current].push('\n');
        }
    }
    for (m, a) in mappings.iter_mut().zip(per_table) {
        apply_model_mapping(m, schema, &a);
    }
}

pub fn for_each_row(
    table: &Table,
    mapping: &HeaderMapping,
    schema: &OntologySchema,
    mut f: impl FnMut(&[RowEntity], &[RowRelation]),
) {
    let links = row_links(mapping, schema);
    let mut ents: Vec<RowEntity> = Vec::new();
    let mut rels: Vec<RowRelation> = Vec::new();
    let mut col_ent: BTreeMap<usize, usize> = BTreeMap::new(); // column -> entity index
    for (ri, row) in table.rows.iter().enumerate() {
        ents.clear();
        rels.clear();
        col_ent.clear();
        for (ci, role) in mapping.columns.iter().enumerate() {
            if let (Some(ColumnRole::EntityName(ty)), Some(Some(cell))) = (role, row.get(ci)) {
                col_ent.insert(ci, ents.len());
                let properties = mapping
                    .keys
                    .iter()
                    .filter(|(c, _)| *c == ci)
                    .map(|(_, k)| (k.clone(), cell.clone()))
                    .collect();
                ents.push(RowEntity {
                    entity_type: ty.clone(),
                    name: cell.clone(),
                    properties,
                    row: ri,
                });
            }
        }
        for (ci, role) in mapping.columns.iter().enumerate() {
            if let (Some(ColumnRole::Property(ty, prop)), Some(Some(cell))) = (role, row.get(ci)) {
                if let Some(&ei) = col_ent.values().find(|ei| ents[**ei].entity_type == *ty) {
                    // `student_name` beside `student_id`: the id stays in the key.
                    if prop == "name" && !mapping.keys.is_empty() {
                        ents[ei].name = cell.clone();
                    }
                    ents[ei].properties.insert(prop.clone(), cell.clone());
                }
            }
        }
        for (rel, a, b) in &links {
            if let (Some(&s), Some(&t)) = (col_ent.get(a), col_ent.get(b)) {
                if schema_allows(schema, rel, &ents[s].entity_type, &ents[t].entity_type) {
                    rels.push(RowRelation {
                        relation_type: rel.clone(),
                        source: s,
                        target: t,
                        row: ri,
                    });
                }
            }
        }
        f(&ents, &rels);
    }
}

fn schema_allows(schema: &OntologySchema, rel: &str, src: &str, dst: &str) -> bool {
    schema.relation_types.iter().any(|r| {
        r.name == rel
            && (r.source == "*" || r.source == src)
            && (r.target == "*" || r.target == dst)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn slice(text: &str, c: &Cell) -> String {
        text.chars()
            .skip(c.char_start)
            .take(c.char_end - c.char_start)
            .collect()
    }

    #[test]
    fn csv_offsets_point_at_cells() {
        let text = "name,company\n\"Park, Mina\",Lumen Labs\nJo Kim,  Acme \n";
        let t = parse_csv(text).unwrap();
        assert_eq!(t.headers, vec!["name", "company"]);
        let c = t.rows[0][0].as_ref().unwrap();
        assert_eq!(c.value, "Park, Mina");
        assert_eq!(slice(text, c), "Park, Mina");
        let c = t.rows[1][1].as_ref().unwrap();
        assert_eq!(slice(text, c), "Acme");
    }

    #[test]
    fn json_rows_with_context_and_offsets() {
        let text = r#"{"company": "Lumen Labs", "employees": [{"name": "Mina Park", "role": "CTO"}, {"name": "Jo Kim", "role": "PM"}]}"#;
        let p = parse_json(text).unwrap();
        let t = &p.tables[0];
        assert_eq!(t.rows.len(), 2);
        let name_col = t.headers.iter().position(|h| h == "name").unwrap();
        let c = t.rows[1][name_col].as_ref().unwrap();
        assert_eq!(slice(text, c), "Jo Kim");
        let comp_col = t.headers.iter().position(|h| h == "company").unwrap();
        assert_eq!(t.rows[1][comp_col].as_ref().unwrap().value, "Lumen Labs");
    }

    #[test]
    fn markdown_table_and_prose_split() {
        let text = "# Team\nMina leads it.\n\n| Person | Company |\n|---|---|\n| Mina Park | Lumen Labs |\n\nAfter.";
        let p = parse_markdown(text).unwrap();
        assert_eq!(p.tables.len(), 1);
        let c = p.tables[0].rows[0][1].as_ref().unwrap();
        assert_eq!(slice(text, c), "Lumen Labs");
        assert_eq!(p.prose.len(), 2);
        // A heading-only title is not prose.
        let p = parse_markdown(
            "## Team\n\n| Person | Company |\n|---|---|\n| Mina Park | Lumen Labs |\n\n### Notes\n",
        )
        .unwrap();
        assert!(p.prose.is_empty(), "{:?}", p.prose);
    }

    #[test]
    fn table_blocks_carry_their_title_place_and_the_prose_count() {
        let text = "# Team\nMina leads it.\n\n### Staff\n\n| Person | Company |\n| --- | --- |\n| Mina Park | Lumen Labs |\n\nAfter.\n\n| Org | City |\n|---|---|\n| Lumen Labs | Seoul |";
        let (blocks, prose) = markdown_table_blocks(text);
        assert_eq!(blocks.len(), 2);
        let first: String = text
            .chars()
            .skip(blocks[0].start)
            .take(blocks[0].end - blocks[0].start)
            .collect();
        assert!(first.starts_with("| Person") && first.ends_with("Lumen Labs |"));
        assert_eq!(blocks[0].line, 5);
        assert_eq!(blocks[0].title.as_deref(), Some("Staff"));
        // Prose between the heading and the table: no title, the section still holds.
        assert_eq!(blocks[1].title, None);
        assert_eq!(blocks[1].section.as_deref(), Some("Staff"));
        // The same prose count `parse_markdown` gives.
        let p = parse_markdown(text).unwrap();
        assert_eq!(prose, p.prose.iter().map(|(a, b)| b - a).sum::<usize>());
        assert!(has_separator_row(text) && !has_separator_row("a,b\n1,2"));
    }

    #[test]
    fn json_keeps_column_order_and_links_rows_through_the_hub() {
        let schema: OntologySchema =
            serde_json::from_str(include_str!("../../../datasets/gold/schema.json")).unwrap();
        let text = r#"[{"project": "Project Nova", "lead": "Elif Demir", "organization": "Kepler Robotics", "tool": "ArmSuite"}]"#;
        let t = &parse_json(text).unwrap().tables[0];
        assert_eq!(t.headers, vec!["project", "lead", "organization", "tool"]);
        let m = deterministic_mapping(&t.headers, &schema);
        let (ents, rels) = extract_rows(t, &m, &schema);
        let mut got: Vec<String> = rels
            .iter()
            .map(|r| {
                format!(
                    "{}:{}>{}",
                    r.relation_type, ents[r.source].name.value, ents[r.target].name.value
                )
            })
            .collect();
        got.sort();
        assert_eq!(
            got,
            vec![
                "LEADS:Elif Demir>Project Nova",
                "PART_OF:Project Nova>Kepler Robotics",
                "USES:Project Nova>ArmSuite"
            ]
        );
    }

    #[test]
    fn jsonl_and_yaml_parse_with_exact_offsets() {
        let jsonl = "{\"employee\": \"Mina Park\", \"company\": \"Lumen Labs\", \"city\": \"Busan\"}\n{\"employee\": \"Jo Kim\", \"company\": \"Lumen Labs\", \"city\": \"Busan\"}\n";
        let pj = detect_and_parse(jsonl, "application/x-ndjson").unwrap();
        assert_eq!(pj.kind, StructuredKind::Jsonl);
        assert_eq!(pj.tables[0].rows.len(), 2);
        let c = pj.tables[0].rows[1][0].as_ref().unwrap();
        assert_eq!(slice(jsonl, c), "Jo Kim");

        let yaml = "---\ncompany: Lumen Labs\ncity: Busan\nemployees:\n  - name: Mina Park\n    role: CTO\n  - name: Jo Kim\n    role: PM\n";
        let py = detect_and_parse(yaml, "application/yaml").unwrap();
        assert_eq!(py.kind, StructuredKind::Yaml);
        assert_eq!(py.tables[0].rows.len(), 2);
        let name_col = py.tables[0]
            .headers
            .iter()
            .position(|h| h == "name")
            .unwrap();
        let yc = py.tables[0].rows[1][name_col].as_ref().unwrap();
        assert_eq!(slice(yaml, yc), "Jo Kim");
    }
}
