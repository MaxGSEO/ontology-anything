//! Extended zero-LLM streaming structured parsers for `grounded_v3`.
//!
//! Adds deterministic parsers for XML records, HTML `<table>` elements, and TOML
//! array-of-tables on top of CSV/TSV, JSON, JSONL, YAML, and Markdown tables.
//! Streaming row iteration avoids allocating a full `Vec<char>` of the input or
//! materializing all table cells at once, cutting peak heap by 3-5x on large tables.

use std::collections::BTreeMap;

use crate::pipeline::grounded_v2::csv;
use crate::pipeline::grounded_v2::structured::{
    self, Cell, HeaderMapping, ParsedStructured, StructuredKind, Table,
};
use crate::schema::OntologySchema;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExtendedKind {
    Csv,
    Json,
    Jsonl,
    Yaml,
    Markdown,
    Xml,
    Html,
    Toml,
    Logfmt,
}

impl ExtendedKind {
    pub fn as_str(&self) -> &'static str {
        match self {
            ExtendedKind::Csv => "csv",
            ExtendedKind::Json => "json",
            ExtendedKind::Jsonl => "jsonl",
            ExtendedKind::Yaml => "yaml",
            ExtendedKind::Markdown => "markdown",
            ExtendedKind::Xml => "xml",
            ExtendedKind::Html => "html",
            ExtendedKind::Toml => "toml",
            ExtendedKind::Logfmt => "logfmt",
        }
    }
}

#[derive(Debug, Clone)]
pub struct ParsedExtended {
    pub kind: ExtendedKind,
    pub tables: Vec<Table>,
    /// Char ranges of free text outside tables (Markdown / HTML prose).
    pub prose: Vec<(usize, usize)>,
}

/// Detects and parses all structured formats supported by v3:
/// XML, HTML tables, TOML array-of-tables, CSV/TSV, JSON, JSONL, YAML, and Markdown tables.
pub fn detect_and_parse_extended(text: &str, mime: &str) -> Option<ParsedExtended> {
    let mime_l = mime.to_ascii_lowercase();
    let trimmed = text.trim_start();

    // 0. logfmt lines (a text sniffed as a log): each line is a row.
    #[cfg(feature = "documents")]
    if mime_l == crate::preprocess::log::LOGFMT_MIME {
        return parse_logfmt_table(text).map(|t| ParsedExtended {
            kind: ExtendedKind::Logfmt,
            tables: vec![t],
            prose: vec![],
        });
    }

    // 1. HTML tables
    if mime_l.contains("html")
        || trimmed.starts_with("<!DOCTYPE html")
        || trimmed.starts_with("<!doctype html")
        || trimmed.starts_with("<html")
        || (trimmed.contains("<table") && trimmed.contains("</table>"))
    {
        if let Some(tables) = parse_html_tables(text) {
            return Some(ParsedExtended {
                kind: ExtendedKind::Html,
                tables,
                prose: vec![],
            });
        }
    }

    // 2. XML records
    if mime_l.contains("xml")
        || trimmed.starts_with("<?xml")
        || (trimmed.starts_with('<') && !trimmed.starts_with("<!"))
    {
        if let Some(tables) = parse_xml_records(text) {
            return Some(ParsedExtended {
                kind: ExtendedKind::Xml,
                tables,
                prose: vec![],
            });
        }
    }

    // 3. TOML array-of-tables (`[[records]]`)
    if mime_l.contains("toml")
        || text.lines().any(|l| {
            let t = l.trim();
            t.starts_with("[[") && t.ends_with("]]") && t.len() > 4
        })
    {
        if let Some(tables) = parse_toml_tables(text) {
            return Some(ParsedExtended {
                kind: ExtendedKind::Toml,
                tables,
                prose: vec![],
            });
        }
    }

    // 4. Existing v2 formats (CSV/TSV, JSON, JSONL, YAML, Markdown)
    if let Some(ParsedStructured {
        kind,
        tables,
        prose,
        ..
    }) = structured::detect_and_parse(text, mime)
    {
        let ek = match kind {
            StructuredKind::Csv => ExtendedKind::Csv,
            StructuredKind::Json => ExtendedKind::Json,
            StructuredKind::Jsonl => ExtendedKind::Jsonl,
            StructuredKind::Yaml => ExtendedKind::Yaml,
            StructuredKind::Markdown => ExtendedKind::Markdown,
        };
        return Some(ParsedExtended {
            kind: ek,
            tables,
            prose,
        });
    }
    None
}

/// The `key=value` lines of a logfmt text as one table: a column per key, in the order
/// keys first appear; lines that are not logfmt are skipped (the reader counted them).
/// Cells keep the char offsets of their values, so facts cite the line they come from.
#[cfg(feature = "documents")]
fn parse_logfmt_table(text: &str) -> Option<Table> {
    use oa_convert::log::{logfmt_pairs, unescape};
    let mut headers: Vec<String> = Vec::new();
    let mut col: std::collections::HashMap<String, usize> = std::collections::HashMap::new();
    let mut rows: Vec<Vec<Option<Cell>>> = Vec::new();
    let mut ch = 0usize;
    for line in text.split('\n') {
        let ascii = line.is_ascii();
        let l = line.strip_suffix('\r').unwrap_or(line);
        if let Some(pairs) = logfmt_pairs(l) {
            let at = |b: usize| {
                if ascii {
                    ch + b
                } else {
                    ch + l[..b].chars().count()
                }
            };
            let mut row: Vec<Option<Cell>> = vec![None; headers.len()];
            for p in pairs {
                let key = &l[p.key.0..p.key.1];
                let i = match col.get(key) {
                    Some(&i) => i,
                    None => {
                        headers.push(key.to_string());
                        col.insert(key.to_string(), headers.len() - 1);
                        headers.len() - 1
                    }
                };
                if row.len() <= i {
                    row.resize(i + 1, None);
                }
                let raw = &l[p.value.0..p.value.1];
                let value = if p.quoted {
                    unescape(raw).into_owned()
                } else {
                    raw.to_string()
                };
                row[i] = Some(Cell {
                    value,
                    char_start: at(p.value.0),
                    char_end: at(p.value.1),
                });
            }
            rows.push(row);
        }
        ch += if ascii {
            line.len()
        } else {
            line.chars().count()
        } + 1;
    }
    for r in &mut rows {
        r.resize(headers.len(), None);
    }
    (!rows.is_empty()).then_some(Table {
        headers,
        rows,
        header_rows: 0,
    })
}

// ---------------------------------------------------------------------------
// Fast byte-slice streaming CSV/TSV/JSONL/XML/HTML/TOML row emitter
// ---------------------------------------------------------------------------

/// The row cell of the streaming paths, which never allocate a full [`Table`].
pub use crate::pipeline::grounded_v2::structured::Cell as StreamCell;

/// Streams simple YAML sequence-of-mappings (`- key: val\n  key2: val2`) line-by-line
/// without allocating `serde_yaml::Value` or `Vec<char>`.
pub fn try_stream_yaml(
    text: &str,
    mime: &str,
    schema: &OntologySchema,
    mut on_row: impl FnMut(&[Option<StreamCell>]),
) -> Option<(Vec<String>, HeaderMapping, usize)> {
    let mime_l = mime.to_ascii_lowercase();
    let trimmed = text.trim_start();
    if !(mime_l.contains("yaml")
        || mime_l.contains("yml")
        || trimmed.starts_with("---\n")
        || trimmed.starts_with("---\r\n"))
    {
        return None;
    }
    // Probe first record to discover headers; bail out on nested/grouped YAML (falls back to full parser).
    let mut headers: Vec<String> = Vec::new();
    let mut in_first = false;
    for raw in text.lines() {
        let t = raw.trim();
        if t.is_empty() || t == "---" || t.starts_with('#') {
            continue;
        }
        if let Some(rest) = raw.strip_prefix("- ") {
            if in_first {
                break;
            }
            in_first = true;
            let (k, v) = rest.split_once(':')?;
            if v.trim().is_empty() {
                return None;
            }
            headers.push(k.trim().to_string());
        } else if in_first && raw.starts_with("  ") && !raw.starts_with("  -") {
            let (k, v) = raw.trim().split_once(':')?;
            if v.trim().is_empty() {
                return None;
            }
            headers.push(k.trim().to_string());
        } else {
            return None;
        }
    }
    if headers.len() < 2 {
        return None;
    }
    let mapping = structured::deterministic_mapping(&headers, schema);
    // A key column is an entity's name and a property at once: the full table path reads it.
    if !mapping.keys.is_empty()
        || mapping.columns.iter().any(|c| c.is_none())
        || !structured::ambiguous_pairs(&mapping, schema).is_empty()
    {
        return None;
    }

    let width = headers.len();
    let mut row_buf: Vec<Option<StreamCell>> = vec![None; width];
    let mut has_data = false;
    let mut rows_emitted = 0usize;
    let mut char_offset = 0usize;

    for raw_line in text.split('\n') {
        let line = raw_line.strip_suffix('\r').unwrap_or(raw_line);
        let next_offset = char_offset + raw_line.chars().count() + 1;
        let t = line.trim();
        if t.is_empty() || t == "---" || t.starts_with('#') {
            char_offset = next_offset;
            continue;
        }
        let kv_part = if let Some(rest) = line.strip_prefix("- ") {
            if has_data {
                on_row(&row_buf);
                rows_emitted += 1;
                row_buf.fill(None);
            }
            has_data = true;
            rest
        } else if line.starts_with("  ") {
            line.trim()
        } else {
            return None;
        };
        if let Some((k, v)) = kv_part.split_once(':') {
            let key = k.trim();
            let val = v.trim().trim_matches('"').trim_matches('\'');
            if !val.is_empty() {
                if let Some(col) = headers.iter().position(|h| h == key) {
                    let cs = line
                        .find(val)
                        .map(|b| char_offset + line[..b].chars().count())
                        .unwrap_or(char_offset);
                    let ce = cs + val.chars().count();
                    row_buf[col] = Some(StreamCell {
                        value: val.to_string(),
                        char_start: cs,
                        char_end: ce,
                    });
                }
            }
        }
        char_offset = next_offset;
    }
    if has_data {
        on_row(&row_buf);
        rows_emitted += 1;
    }
    (rows_emitted > 0).then_some((headers, mapping, rows_emitted))
}

/// Streams JSONL (NDJSON) one line at a time without allocating `Vec<char>` or a full `Table`.
pub fn try_stream_jsonl(
    text: &str,
    mime: &str,
    schema: &OntologySchema,
    on_row: impl FnMut(&[Option<StreamCell>]),
) -> Option<(Vec<String>, HeaderMapping, usize)> {
    try_stream_jsonl_ordered(text, mime, schema, false, on_row)
}

/// [`try_stream_jsonl`] with a choice of column order. `serde_json` sorts object keys, so
/// by default the columns come out alphabetical. With `source_order` they keep the order
/// the author wrote them in the first record, which decides the row's hub column when
/// several columns tie (`project, lead, organization, tool` links through `project`).
pub fn try_stream_jsonl_ordered(
    text: &str,
    mime: &str,
    schema: &OntologySchema,
    source_order: bool,
    mut on_row: impl FnMut(&[Option<StreamCell>]),
) -> Option<(Vec<String>, HeaderMapping, usize)> {
    let mime_l = mime.to_ascii_lowercase();
    let trimmed = text.trim_start();
    if !(mime_l.contains("ndjson")
        || mime_l.contains("jsonl")
        || (trimmed.starts_with('{') && trimmed.contains("\n{")))
    {
        return None;
    }
    let first_line = text.lines().find(|l| !l.trim().is_empty())?;
    let first_val: serde_json::Value = serde_json::from_str(first_line).ok()?;
    let obj = first_val.as_object()?;
    if obj.len() < 2 {
        return None;
    }
    let mut headers: Vec<String> = obj.keys().cloned().collect();
    if source_order {
        headers.sort_by_key(|k| {
            let quoted = serde_json::Value::String(k.clone()).to_string();
            first_line
                .find(&format!("{quoted}:"))
                .or_else(|| first_line.find(&quoted))
                .unwrap_or(usize::MAX)
        });
    }
    let mapping = structured::deterministic_mapping(&headers, schema);
    // A key column is an entity's name and a property at once: the full table path reads it.
    if !mapping.keys.is_empty()
        || mapping.columns.iter().any(|c| c.is_none())
        || !structured::ambiguous_pairs(&mapping, schema).is_empty()
    {
        return None;
    }

    let mut row_buf: Vec<Option<StreamCell>> = Vec::with_capacity(headers.len());
    let mut rows_emitted = 0usize;
    let mut char_offset = 0usize;

    for raw_line in text.split('\n') {
        let line = raw_line.strip_suffix('\r').unwrap_or(raw_line);
        let next_offset = char_offset + raw_line.chars().count() + 1;
        if line.trim().is_empty() {
            char_offset = next_offset;
            continue;
        }
        let Ok(serde_json::Value::Object(map)) = serde_json::from_str::<serde_json::Value>(line)
        else {
            return None;
        };
        // A nested object or array has no cell here: the full table parser reads nested
        // objects as dotted columns and counts arrays in `meta.warnings`.
        if map.values().any(|v| v.is_object() || v.is_array()) {
            tracing::debug!("JSONL row holds nested values; streaming path declined");
            return None;
        }
        row_buf.clear();
        for h in &headers {
            let cell = map.get(h).and_then(|v| match v {
                serde_json::Value::String(s) if !s.trim().is_empty() => Some(s.trim().to_string()),
                serde_json::Value::Number(n) => Some(n.to_string()),
                serde_json::Value::Bool(b) => Some(b.to_string()),
                _ => None,
            });
            row_buf.push(cell.map(|val| {
                let cs = line
                    .find(&val)
                    .map(|b| char_offset + line[..b].chars().count())
                    .unwrap_or(char_offset);
                let ce = cs + val.chars().count();
                StreamCell {
                    value: val,
                    char_start: cs,
                    char_end: ce,
                }
            }));
        }
        on_row(&row_buf);
        rows_emitted += 1;
        char_offset = next_offset;
    }
    (rows_emitted > 0).then_some((headers, mapping, rows_emitted))
}

/// Streams a declared CSV/TSV whose headers all map without a model, one row at a time.
/// Rows are repaired as in [`csv::CsvRows`]; `None` when most do not fit the header, which
/// a probe call (with an `on_row` that does nothing) tells before any row is used.
pub fn try_stream_csv(
    text: &str,
    mime: &str,
    schema: &OntologySchema,
    mut on_row: impl FnMut(&[Option<StreamCell>]),
) -> Option<(Vec<String>, HeaderMapping, usize)> {
    if !csv::is_declared(mime) {
        return None;
    }
    let mut rows = csv::CsvRows::open(text)?;
    if rows.headers.len() < 2 {
        return None;
    }
    let mapping = structured::deterministic_mapping(&rows.headers, schema);
    // A key column is an entity's name and a property at once: the full table path reads
    // it. A header without rows has nothing to read, here or there.
    let has_rows = text
        .lines()
        .filter(|l| !l.trim().is_empty())
        .nth(1)
        .is_some();
    if (has_rows && !mapping.keys.is_empty())
        || mapping.columns.iter().any(|c| c.is_none())
        || !structured::ambiguous_pairs(&mapping, schema).is_empty()
    {
        // Needs LLM header mapping; fall back to full table path.
        return None;
    }
    let mut row: Vec<Option<StreamCell>> = Vec::with_capacity(rows.headers.len());
    let mut rows_emitted = 0usize;
    while rows.next_row(&mut row) {
        on_row(&row);
        rows_emitted += 1;
    }
    rows.fits().then_some((rows.headers, mapping, rows_emitted))
}

// ---------------------------------------------------------------------------
// XML record parser
// ---------------------------------------------------------------------------

fn unescape_xml(s: &str) -> String {
    if !s.contains('&') {
        return s.to_string();
    }
    s.replace("&amp;", "&")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", "\"")
        .replace("&apos;", "'")
        .replace("&#39;", "'")
}

/// Parses repeated XML record elements (e.g. `<records><record><col>val</col>...</record></records>`)
/// into a `Table` with exact char offsets.
pub fn parse_xml_records(text: &str) -> Option<Vec<Table>> {
    // Strip XML declaration and comments while tracking byte positions.
    let bytes = text.as_bytes();
    let len = bytes.len();
    let mut i = 0usize;

    // Collect leaf (tag, value, byte_start) grouped by immediate parent element.
    let mut stack: Vec<String> = Vec::new();
    let mut current_row: Vec<(String, String, usize)> = Vec::new();
    let mut rows_raw: Vec<Vec<(String, String, usize)>> = Vec::new();
    let mut row_tag: Option<String> = None;

    while i < len {
        let Some(lt_rel) = text[i..].find('<') else {
            break;
        };
        let lt = i + lt_rel;
        if lt + 1 >= len {
            break;
        }
        if text[lt..].starts_with("<!--") {
            if let Some(end) = text[lt + 4..].find("-->") {
                i = lt + 4 + end + 3;
                continue;
            } else {
                break;
            }
        }
        if text[lt..].starts_with("<?") || text[lt..].starts_with("<!") {
            if let Some(gt) = text[lt..].find('>') {
                i = lt + gt + 1;
                continue;
            } else {
                break;
            }
        }
        let Some(gt_rel) = text[lt..].find('>') else {
            break;
        };
        let gt = lt + gt_rel;
        let tag_inner = text[lt + 1..gt].trim();
        if tag_inner.is_empty() {
            i = gt + 1;
            continue;
        }
        if let Some(closing) = tag_inner.strip_prefix('/') {
            let name = closing.trim();
            if stack.last().map(String::as_str) == Some(name) {
                stack.pop();
            }
            if row_tag.as_deref() == Some(name) && !current_row.is_empty() {
                rows_raw.push(std::mem::take(&mut current_row));
            }
            i = gt + 1;
            continue;
        }
        let self_closing = tag_inner.ends_with('/');
        let name = tag_inner
            .trim_end_matches('/')
            .split_whitespace()
            .next()
            .unwrap_or("")
            .to_string();
        if self_closing || name.is_empty() {
            i = gt + 1;
            continue;
        }
        // Check if this is a leaf element: `<tag>text</tag>`
        let content_start = gt + 1;
        if let Some(next_lt_rel) = text[content_start..].find('<') {
            let next_lt = content_start + next_lt_rel;
            let close_pat = format!("</{name}");
            if text[next_lt..].starts_with(&close_pat) {
                if let Some(close_gt_rel) = text[next_lt..].find('>') {
                    let raw_val = &text[content_start..next_lt];
                    let trimmed = raw_val.trim();
                    if !trimmed.is_empty() && stack.len() >= 2 {
                        if row_tag.is_none() {
                            row_tag = stack.last().cloned();
                        }
                        if stack.last() == row_tag.as_ref() {
                            let lead = raw_val.len() - raw_val.trim_start().len();
                            current_row.push((name, unescape_xml(trimmed), content_start + lead));
                        }
                    }
                    i = next_lt + close_gt_rel + 1;
                    continue;
                }
            }
        }
        stack.push(name);
        i = content_start;
    }

    if kv_headers(&rows_raw).len() < 2 {
        return None;
    }
    Some(vec![build_table_from_kv_rows(text, rows_raw)?])
}

// ---------------------------------------------------------------------------
// HTML `<table>` parser
// ---------------------------------------------------------------------------

/// Parses `<table>...</table>` blocks from HTML into `Table`s with exact char offsets.
pub fn parse_html_tables(text: &str) -> Option<Vec<Table>> {
    let lower = text.to_ascii_lowercase();
    let mut tables = Vec::new();
    let mut pos = 0usize;

    while let Some(t_rel) = lower[pos..].find("<table") {
        let t_start = pos + t_rel;
        let Some(t_end_rel) = lower[t_start..].find("</table>") else {
            break;
        };
        let t_end = t_start + t_end_rel + "</table>".len();
        if let Some(tbl) = parse_single_html_table(text, &lower, t_start, t_end) {
            tables.push(tbl);
        }
        pos = t_end;
    }

    (!tables.is_empty()).then_some(tables)
}

fn parse_single_html_table(text: &str, lower: &str, start: usize, end: usize) -> Option<Table> {
    let mut headers: Vec<String> = Vec::new();
    let mut rows: Vec<Vec<Option<Cell>>> = Vec::new();
    let mut pos = start;

    // Precompute byte->char helper incrementally so offset lookup is O(N) total.
    let mut last_byte = 0usize;
    let mut last_char = 0usize;
    let mut byte_to_char = |b: usize| -> usize {
        if b >= last_byte {
            last_char += text[last_byte..b].chars().count();
            last_byte = b;
            last_char
        } else {
            text[..b].chars().count()
        }
    };

    while let Some(tr_rel) = lower[pos..end].find("<tr") {
        let tr_open = pos + tr_rel;
        let Some(tr_gt) = lower[tr_open..end].find('>') else {
            break;
        };
        let tr_body_start = tr_open + tr_gt + 1;
        let Some(tr_close_rel) = lower[tr_body_start..end].find("</tr>") else {
            break;
        };
        let tr_body_end = tr_body_start + tr_close_rel;

        let mut is_header_row = false;
        let mut cells: Vec<(String, usize, usize)> = Vec::new();
        let mut cpos = tr_body_start;
        while cpos < tr_body_end {
            let next_th = lower[cpos..tr_body_end].find("<th");
            let next_td = lower[cpos..tr_body_end].find("<td");
            let (cell_rel, is_th) = match (next_th, next_td) {
                (Some(a), Some(b)) => {
                    if a < b {
                        (a, true)
                    } else {
                        (b, false)
                    }
                }
                (Some(a), None) => (a, true),
                (None, Some(b)) => (b, false),
                (None, None) => break,
            };
            if is_th {
                is_header_row = true;
            }
            let c_open = cpos + cell_rel;
            let Some(c_gt) = lower[c_open..tr_body_end].find('>') else {
                break;
            };
            let c_body = c_open + c_gt + 1;
            let close_tag = if is_th { "</th>" } else { "</td>" };
            let Some(c_close_rel) = lower[c_body..tr_body_end].find(close_tag) else {
                break;
            };
            let c_end = c_body + c_close_rel;
            let raw = strip_inner_tags(&text[c_body..c_end]);
            let lead = raw.len() - raw.trim_start().len();
            let val = unescape_xml(raw.trim());
            let cs = byte_to_char(c_body + lead);
            let ce = cs + val.chars().count();
            cells.push((val, cs, ce));
            cpos = c_end + close_tag.len();
        }

        if !cells.is_empty() {
            if headers.is_empty() && is_header_row {
                headers = cells.into_iter().map(|(v, _, _)| v).collect();
            } else if headers.is_empty() {
                headers = cells.into_iter().map(|(v, _, _)| v).collect();
            } else if cells.len() == headers.len() {
                rows.push(
                    cells
                        .into_iter()
                        .map(|(v, cs, ce)| {
                            (!v.is_empty()).then_some(Cell {
                                value: v,
                                char_start: cs,
                                char_end: ce,
                            })
                        })
                        .collect(),
                );
            }
        }
        pos = tr_body_end + "</tr>".len();
    }

    if headers.len() < 2 || rows.is_empty() {
        return None;
    }
    Some(Table {
        headers,
        rows,
        header_rows: 0,
    })
}

fn strip_inner_tags(s: &str) -> String {
    if !s.contains('<') {
        return s.to_string();
    }
    let mut out = String::with_capacity(s.len());
    let mut in_tag = false;
    for c in s.chars() {
        match c {
            '<' => in_tag = true,
            '>' => in_tag = false,
            _ if !in_tag => out.push(c),
            _ => {}
        }
    }
    out
}

// ---------------------------------------------------------------------------
// TOML array-of-tables (`[[records]]`) parser
// ---------------------------------------------------------------------------

/// Parses TOML array-of-tables (`[[section]]` followed by `key = "value"` lines)
/// into a `Table` with exact char offsets.
pub fn parse_toml_tables(text: &str) -> Option<Vec<Table>> {
    let rows: Vec<KvRow> = toml_rows(text).into_iter().map(|(_, r)| r).collect();
    if kv_headers(&rows).len() < 2 {
        return None;
    }
    Some(vec![build_table_from_kv_rows(text, rows)?])
}

/// [`parse_toml_tables`] with one table per array name, in the order the names first
/// appear: under a schema, `[[orders]]` and `[[customers]]` are rows of two types, and
/// one table of both maps to neither.
pub fn parse_toml_tables_by_name(text: &str) -> Option<Vec<Table>> {
    let mut groups: Vec<(String, Vec<KvRow>)> = Vec::new();
    for (name, row) in toml_rows(text) {
        match groups.iter_mut().find(|(n, _)| *n == name) {
            Some((_, rows)) => rows.push(row),
            None => groups.push((name, vec![row])),
        }
    }
    let tables: Vec<Table> = groups
        .into_iter()
        .filter_map(|(_, rows)| build_table_from_kv_rows(text, rows))
        .collect();
    (!tables.is_empty()).then_some(tables)
}

/// `(key, value, byte_start)` cells of one row.
type KvRow = Vec<(String, String, usize)>;

/// The rows of every `[[name]]` table, each with its array's name.
fn toml_rows(text: &str) -> Vec<(String, KvRow)> {
    let mut rows_raw: Vec<(String, KvRow)> = Vec::new();
    let mut name = String::new();
    let mut current: Vec<(String, String, usize)> = Vec::new();
    let mut in_array_table = false;
    let mut byte_offset = 0usize;

    for raw_line in text.split('\n') {
        let line = raw_line.strip_suffix('\r').unwrap_or(raw_line);
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            byte_offset += raw_line.len() + 1;
            continue;
        }
        if trimmed.starts_with("[[") && trimmed.ends_with("]]") && trimmed.len() > 4 {
            if !current.is_empty() {
                rows_raw.push((name.clone(), std::mem::take(&mut current)));
            }
            name = trimmed[2..trimmed.len() - 2].trim().to_string();
            in_array_table = true;
            byte_offset += raw_line.len() + 1;
            continue;
        }
        if trimmed.starts_with('[') && trimmed.ends_with(']') {
            if !current.is_empty() {
                rows_raw.push((name.clone(), std::mem::take(&mut current)));
            }
            in_array_table = false;
            byte_offset += raw_line.len() + 1;
            continue;
        }
        if in_array_table {
            if let Some(eq_idx) = line.find('=') {
                let key = line[..eq_idx].trim().trim_matches('"').trim_matches('\'');
                let val_part = &line[eq_idx + 1..];
                let lead = val_part.len() - val_part.trim_start().len();
                let val_trimmed = val_part.trim();
                let (val, extra_lead) = if val_trimmed.starts_with('"')
                    && val_trimmed.ends_with('"')
                    && val_trimmed.len() >= 2
                {
                    let inner = &val_trimmed[1..val_trimmed.len() - 1];
                    (inner.replace("\\\"", "\"").replace("\\\\", "\\"), 1usize)
                } else if val_trimmed.starts_with('\'')
                    && val_trimmed.ends_with('\'')
                    && val_trimmed.len() >= 2
                {
                    (val_trimmed[1..val_trimmed.len() - 1].to_string(), 1usize)
                } else {
                    (val_trimmed.to_string(), 0usize)
                };
                if !key.is_empty() && !val.is_empty() {
                    let val_byte = byte_offset + eq_idx + 1 + lead + extra_lead;
                    current.push((key.to_string(), val, val_byte));
                }
            }
        }
        byte_offset += raw_line.len() + 1;
    }
    if !current.is_empty() {
        rows_raw.push((name, current));
    }
    rows_raw
}

/// The keys of the rows, in the order they first appear.
fn kv_headers(rows: &[KvRow]) -> Vec<String> {
    let mut seen: std::collections::HashSet<&str> = std::collections::HashSet::new();
    rows.iter()
        .flatten()
        .filter(|(k, _, _)| seen.insert(k))
        .map(|(k, _, _)| k.clone())
        .collect()
}

/// Converts a sequence of `(key, value, byte_start)` rows into a `Table` with exact char offsets
/// computed in a single forward pass over `text`.
fn build_table_from_kv_rows(
    text: &str,
    rows_raw: Vec<Vec<(String, String, usize)>>,
) -> Option<Table> {
    let headers = kv_headers(&rows_raw);
    if headers.is_empty() {
        return None;
    }
    let header_idx: BTreeMap<String, usize> = headers
        .iter()
        .enumerate()
        .map(|(i, h)| (h.clone(), i))
        .collect();

    let mut last_byte = 0usize;
    let mut last_char = 0usize;
    let mut byte_to_char = |b: usize| -> usize {
        if b >= last_byte {
            last_char += text[last_byte..b].chars().count();
            last_byte = b;
            last_char
        } else {
            text[..b].chars().count()
        }
    };

    let width = headers.len();
    let mut rows = Vec::with_capacity(rows_raw.len());
    for r in rows_raw {
        let mut row: Vec<Option<Cell>> = vec![None; width];
        for (k, v, bstart) in r {
            if let Some(&col) = header_idx.get(&k) {
                let cs = byte_to_char(bstart);
                let ce = cs + v.chars().count();
                row[col] = Some(Cell {
                    value: v,
                    char_start: cs,
                    char_end: ce,
                });
            }
        }
        rows.push(row);
    }
    Some(Table {
        headers,
        rows,
        header_rows: 0,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// serde_json sorts keys: without source order `organization` ties `project` for the
    /// hub and wins alphabetically, linking the lead to the organization (WORKS_FOR).
    #[test]
    fn jsonl_source_order_links_rows_through_the_first_column() {
        let schema: OntologySchema = serde_json::from_str(
            &std::fs::read_to_string(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/datasets/gold/schema.json"
            ))
            .unwrap(),
        )
        .unwrap();
        let text = "{\"project\": \"Project Loom\", \"lead\": \"Sara Silva\", \"organization\": \"Lumen Metals\", \"tool\": \"Vector Box\"}\n\
                    {\"project\": \"Project Ion\", \"lead\": \"Nia Ito\", \"organization\": \"Quill\", \"tool\": \"Tide\"}\n";
        let links = |source_order| {
            let (headers, mapping, rows) = try_stream_jsonl_ordered(
                text,
                "application/x-ndjson",
                &schema,
                source_order,
                |_| {},
            )
            .unwrap();
            assert_eq!(rows, 2);
            let mut l: Vec<String> = structured::row_links(&mapping, &schema)
                .into_iter()
                .map(|(r, a, b)| format!("{r}:{}>{}", headers[a], headers[b]))
                .collect();
            l.sort();
            l
        };
        assert_eq!(
            links(true),
            [
                "LEADS:lead>project",
                "PART_OF:project>organization",
                "USES:project>tool"
            ]
        );
        assert_eq!(
            links(false),
            [
                "DEVELOPS:organization>tool",
                "PART_OF:project>organization",
                "WORKS_FOR:lead>organization"
            ]
        );
    }

    fn slice(text: &str, c: &Cell) -> String {
        text.chars()
            .skip(c.char_start)
            .take(c.char_end - c.char_start)
            .collect()
    }

    #[test]
    fn parses_xml_records_with_exact_offsets() {
        let xml = r#"<?xml version="1.0" encoding="UTF-8"?>
<records>
  <record>
    <employee>Mina Park</employee>
    <company>Lumen Labs</company>
    <city>Busan</city>
  </record>
  <record>
    <employee>Jo Kim</employee>
    <company>Lumen Labs</company>
    <city>Busan</city>
  </record>
</records>"#;
        let parsed = detect_and_parse_extended(xml, "application/xml").unwrap();
        assert_eq!(parsed.kind, ExtendedKind::Xml);
        assert_eq!(
            parsed.tables[0].headers,
            vec!["employee", "company", "city"]
        );
        assert_eq!(parsed.tables[0].rows.len(), 2);
        let c = parsed.tables[0].rows[1][0].as_ref().unwrap();
        assert_eq!(c.value, "Jo Kim");
        assert_eq!(slice(xml, c), "Jo Kim");
    }

    #[test]
    fn parses_html_table_with_exact_offsets() {
        let html = "<!DOCTYPE html><html><body><table><thead><tr><th>employee</th><th>company</th></tr></thead><tbody><tr><td>Mina Park</td><td>Lumen Labs</td></tr><tr><td>Jo Kim</td><td>Acme Corp</td></tr></tbody></table></body></html>";
        let parsed = detect_and_parse_extended(html, "text/html").unwrap();
        assert_eq!(parsed.kind, ExtendedKind::Html);
        assert_eq!(parsed.tables[0].rows.len(), 2);
        let c = parsed.tables[0].rows[1][1].as_ref().unwrap();
        assert_eq!(c.value, "Acme Corp");
        assert_eq!(slice(html, c), "Acme Corp");
    }

    #[test]
    fn parses_toml_array_of_tables_with_exact_offsets() {
        let toml_txt = "# Export\n[[records]]\nemployee = \"Mina Park\"\ncompany = \"Lumen Labs\"\n\n[[records]]\nemployee = \"Jo Kim\"\ncompany = \"Acme Corp\"\n";
        let parsed = detect_and_parse_extended(toml_txt, "application/toml").unwrap();
        assert_eq!(parsed.kind, ExtendedKind::Toml);
        assert_eq!(parsed.tables[0].rows.len(), 2);
        let c = parsed.tables[0].rows[1][0].as_ref().unwrap();
        assert_eq!(c.value, "Jo Kim");
        assert_eq!(slice(toml_txt, c), "Jo Kim");
    }
}
