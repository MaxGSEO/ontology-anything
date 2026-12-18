//! Tables inside documents, read offline without a schema.
//!
//! A document converted to text (HTML, DOCX, PDF, PPTX, HWP, HWPX, ODT, RTF, DOC, EPUB,
//! Markdown) holds its tables as pipe tables beside headings and paragraphs. Offline
//! without a schema no model reads the paragraphs, but the tables need none: each table
//! block is carved out into a table part of its own. The part keeps the document's char
//! offsets, lines and locator spans (page, paragraph, slide, chapter), so its rows become
//! facts the way a CSV's rows do ([`super::table_induce`]) and cite the document itself.
//! The prose left over is skipped with a warning that says how many chars were not read,
//! as the offline path with a schema says it.

use tracing::{debug, info};

use crate::ir::{Modality, Provenance};
use crate::pipeline::grounded_v2::structured::{markdown_table_blocks, may_hold_table, TableBlock};
use crate::preprocess::{
    CarvedTable, LocatedInput, LocatorMap, MultimodalChunk, PreprocessedInput,
};

/// Longest heading, in chars and words, that names a table; a longer one is a sentence.
const MAX_TITLE_CHARS: usize = 80;
const MAX_TITLE_WORDS: usize = 10;

/// The MIME type of a carved table's text: a Markdown pipe table.
const CARVED_MIME: &str = "text/markdown";

/// A heading short enough to name a table.
fn usable(title: Option<&str>) -> Option<String> {
    let t = title?.trim();
    (!t.is_empty()
        && t.chars().count() <= MAX_TITLE_CHARS
        && t.split_whitespace().count() <= MAX_TITLE_WORDS)
        .then(|| t.to_string())
}

/// The table's name: the heading or caption right above it, else the section heading its
/// locator names (a DOCX heading paragraph), else the last heading above it.
fn table_name(block: &TableBlock, locator: Option<&LocatorMap>) -> Option<String> {
    usable(block.title.as_deref())
        .or_else(|| usable(locator?.at_char(block.start)?.section.as_deref()))
        .or_else(|| usable(block.section.as_deref()))
}

/// True when the part is prose a model would read but holds pipe tables that need none.
fn carvable(p: &LocatedInput) -> bool {
    p.prebuilt.is_none()
        && p.input.modality == Modality::Text
        && !p.restates_prebuilt
        // Cheap first: no rule, border or aligned columns, no table (a CSV is never parsed here).
        && p
            .input
            .chunks
            .iter()
            .any(|c| c.text.as_deref().is_some_and(may_hold_table))
        && !super::table_induce::reads_offline(p)
}

/// Byte offsets of the given ascending char offsets of `text`.
fn byte_offsets(text: &str, chars: &[usize]) -> Vec<usize> {
    let mut out = Vec::with_capacity(chars.len());
    let mut it = text
        .char_indices()
        .map(|(b, _)| b)
        .chain(std::iter::once(text.len()));
    // `cur` is the byte offset of char `n`.
    let (mut n, mut cur) = (0usize, it.next());
    for &c in chars {
        while n < c {
            cur = it.next();
            n += 1;
        }
        out.push(cur.unwrap_or(text.len()));
    }
    out
}

/// The table parts carved out of `p`, which then gives them its title, warnings and
/// attachments; `None` when it holds no table.
fn carve(p: &mut LocatedInput, upload: &str) -> Option<Vec<LocatedInput>> {
    if !carvable(p) {
        return None;
    }
    let text = crate::pipeline::grounded_v5::borrow_full_text(&p.input);
    let (blocks, prose_chars) = markdown_table_blocks(&text);
    if blocks.is_empty() {
        return None;
    }
    let marks: Vec<usize> = blocks.iter().flat_map(|b| [b.start, b.end]).collect();
    let bytes = byte_offsets(&text, &marks);
    let mut tables: Vec<LocatedInput> = Vec::with_capacity(blocks.len());
    for (k, block) in blocks.iter().enumerate() {
        let body = text[bytes[2 * k]..bytes[2 * k + 1]].to_string();
        let last_line = block.line + body.matches('\n').count();
        let n = block.end - block.start;
        let mut prov = Provenance::empty(Modality::Text);
        prov.chunk_id = Some(0);
        prov.char_start = Some(0);
        prov.char_end = Some(n);
        let chunk = MultimodalChunk {
            chunk_id: 0,
            modality: Modality::Text,
            text: Some(body),
            images: Vec::new(),
            audio: None,
            provenance: prov,
        };
        // The document's spans the table covers, at the document's own offsets.
        let locator = p.locator.as_ref().map(|m| LocatorMap {
            spans: m
                .spans
                .iter()
                .filter(|(s, e, _)| *e > block.start && *s < block.end)
                .cloned()
                .collect(),
            frames: Vec::new(),
            chunk_starts: Vec::new(),
            line_starts: Vec::new(),
            records: Vec::new(),
        });
        let mut part = LocatedInput::new(
            PreprocessedInput {
                columns: None,
                table_name: None,
                modality: Modality::Text,
                detected_mime: CARVED_MIME.to_string(),
                duration_ms: None,
                chunks: vec![chunk],
            },
            locator,
        );
        part.file = p.file.clone();
        // Merged cells keep the document's lines, as the table's own facts do.
        part.copies = p
            .copies
            .iter()
            .filter(|c| (block.line..=last_line).contains(&c.line))
            .copied()
            .collect();
        part.carved = Some(CarvedTable {
            name: table_name(block, p.locator.as_ref()),
            char_base: block.start,
            line_base: block.line,
        });
        if super::table_induce::is_table_part(&part) {
            tables.push(part);
        } else {
            debug!(
                at = block.start,
                "pipe table block not read as a table; left as prose"
            );
        }
    }
    drop(text);
    if tables.is_empty() {
        return None;
    }
    let file = p.file.clone().unwrap_or_else(|| upload.to_string());
    info!(
        file = %file,
        tables = tables.len(),
        prose_chars,
        "offline: {} tables carved out of document; prose skipped",
        tables.len()
    );
    let first = &mut tables[0];
    first.title = p.title.take();
    first.attachments = std::mem::take(&mut p.attachments);
    first.warnings = std::mem::take(&mut p.warnings);
    first.notes = std::mem::take(&mut p.notes);
    if prose_chars > 0 {
        let at = p
            .file
            .as_deref()
            .map_or(String::new(), |f| format!("{f}: "));
        first.warnings.push(format!(
            "{at}offline: {prose_chars} chars of text next to the tables were not read (they need a model)"
        ));
    }
    Some(tables)
}

/// Offline without a schema: splits every prose part that holds pipe tables (a document's
/// tables beside its headings and paragraphs) into one table part per table, each keeping
/// the document's positions and locator spans, and drops the prose with a warning that
/// counts its chars. Parts without tables stay as they are. Returns the tables carved.
pub fn carve_tables(parts: &mut Vec<LocatedInput>, upload: &str) -> usize {
    if !parts.iter().any(carvable) {
        return 0;
    }
    let mut carved = 0usize;
    let mut out = Vec::with_capacity(parts.len());
    for mut p in parts.drain(..) {
        match carve(&mut p, upload) {
            Some(tables) => {
                carved += tables.len();
                out.extend(tables);
            }
            None => out.push(p),
        }
    }
    *parts = out;
    carved
}

/// True when the parts are read without a model once the tables of their documents are
/// carved out ([`carve_tables`], then [`super::table_induce::table_only`]): the one test
/// the CLI's `--offline` check and the HTTP and gRPC engine share.
pub fn reads_offline_without_schema(parts: &mut Vec<LocatedInput>, upload: &str) -> bool {
    carve_tables(parts, upload);
    super::table_induce::table_only(parts)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn byte_offsets_follow_multibyte_chars() {
        let t = "가나|a";
        assert_eq!(byte_offsets(t, &[0, 2, 3, 4]), vec![0, 6, 7, 8]);
    }

    #[test]
    fn titles_are_short_headings() {
        assert_eq!(usable(Some(" Staff ")), Some("Staff".to_string()));
        assert_eq!(usable(Some("")), None);
        assert_eq!(
            usable(Some(
                "this heading is a whole sentence about many things at once here"
            )),
            None
        );
    }
}
