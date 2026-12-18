//! Documents (PDF, DOCX, PPTX, XLSX, HWP, HWPX, EPUB, EML) through `oa-convert`: located segments
//! become text and image chunks, and a [`LocatorMap`] remembers where each came from.

use tracing::{info, warn};

use crate::config::PreprocessingConfig;
use crate::error::{EngineError, Result};
use crate::ir::{DocLocator, Modality};
use crate::preprocess::{
    image, merged_note, text, CellCopy, LocatedInput, LocatorMap, PreprocessedInput,
};

pub(crate) fn to_doc(l: &oa_convert::Locator) -> DocLocator {
    DocLocator {
        page: l.page,
        slide: l.slide,
        sheet: l.sheet.clone(),
        cell_range: l.cell_range.clone(),
        paragraph: l.paragraph,
        chapter: l.chapter,
        section: l.section.clone(),
        file: l.file.clone(),
        line: l.line,
        cell: l.cell,
        timestamp: l.timestamp.clone(),
        thread: l.thread.clone(),
        pointer: l.pointer.clone(),
        image: l.image,
        image_bbox: l.image_bbox,
        span_ms: l.start_ms.map(|s| [s, l.end_ms.unwrap_or(s)]),
    }
}

/// Text segments of one part, joined with known offsets.
pub(crate) struct TextPart {
    mime: String,
    sep: &'static str,
    text: String,
    chars: usize,
    /// Line breaks in `text`, so a pushed segment knows its first line.
    lines: usize,
    spans: Vec<(usize, usize, DocLocator)>,
    copies: Vec<CellCopy>,
}

impl TextPart {
    pub(crate) fn new(mime: &str, sep: &'static str) -> Self {
        TextPart {
            mime: mime.to_string(),
            sep,
            text: String::new(),
            chars: 0,
            lines: 0,
            spans: Vec::new(),
            copies: Vec::new(),
        }
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.text.is_empty()
    }

    pub(crate) fn push(&mut self, body: &str, loc: DocLocator) {
        self.push_with_sep(body, loc, self.sep);
    }

    pub(crate) fn push_with_sep(&mut self, body: &str, loc: DocLocator, sep: &str) {
        self.push_marked(body, loc, sep, &[]);
    }

    /// Pushes a segment and the cells of it filled from a merged cell (`line` counted
    /// from the segment's first line).
    pub(crate) fn push_marked(
        &mut self,
        body: &str,
        loc: DocLocator,
        sep: &str,
        fills: &[oa_convert::Fill],
    ) {
        let lead = body.len() - body.trim_start().len();
        let skipped = body[..lead].matches('\n').count();
        let body = body.trim();
        if body.is_empty() {
            return;
        }
        if !self.text.is_empty() {
            self.text.push_str(sep);
            self.chars += sep.chars().count();
            self.lines += sep.matches('\n').count();
        }
        let start = self.chars;
        let first_line = self.lines;
        self.copies.extend(fills.iter().filter_map(|f| {
            Some(CellCopy {
                line: first_line + (f.line as usize).checked_sub(skipped)?,
                col: f.col as usize,
                above: f.from == oa_convert::FillFrom::Above,
            })
        }));
        self.text.push_str(body);
        self.chars += body.chars().count();
        self.lines += body.matches('\n').count();
        self.spans.push((start, self.chars, loc));
    }

    pub(crate) fn finish(self, cfg: &PreprocessingConfig) -> Result<LocatedInput> {
        let mut input = text::preprocess_text(self.text.as_bytes(), self.mime, cfg)?;
        let map = LocatorMap {
            chunk_starts: input
                .chunks
                .iter()
                .map(|c| c.provenance.char_start.unwrap_or(0))
                .collect(),
            spans: self.spans,
            frames: Vec::new(),
            line_starts: Vec::new(),
            records: Vec::new(),
        };
        for c in &mut input.chunks {
            if let Some(l) = c.provenance.char_start.and_then(|s| map.at_char(s)) {
                c.provenance.set_doc(l.clone());
            }
        }
        let mut part = LocatedInput::new(input, Some(map));
        if !self.copies.is_empty() {
            info!(cells = self.copies.len(), "merged table cells expanded");
            part.notes.push(merged_note(self.copies.len()));
            part.copies = self.copies;
        }
        Ok(part)
    }
}

/// One table row segment waiting for the rest of its table: text, place, merged cells.
type PendingRow = (String, DocLocator, Vec<oa_convert::Fill>);

/// Formats a run of pipe-delimited single-row table segments (`a | b`, as emitted by
/// DOCX, HWP and HWPX) into a Markdown table while keeping each row's own `DocLocator`
/// and the cells it repeats from a merged cell.
fn push_table_run(part: &mut TextPart, run: &mut Vec<PendingRow>) {
    if run.is_empty() {
        return;
    }
    if run.len() == 1 {
        let (text, loc, _) = run.remove(0);
        part.push(&text, loc);
        return;
    }
    let parsed: Vec<(Vec<String>, DocLocator, Vec<oa_convert::Fill>)> = run
        .drain(..)
        .map(|(text, loc, fills)| {
            let cells = text
                .split(" | ")
                .map(|c| c.trim().replace('|', "/").replace('\n', " "))
                .collect();
            (cells, loc, fills)
        })
        .collect();
    let width = parsed
        .iter()
        .map(|(cells, _, _)| cells.len())
        .max()
        .unwrap_or(1)
        .max(1);
    let fmt_row = |cells: &[String]| {
        let mut s = String::from("|");
        for i in 0..width {
            let c = cells.get(i).map(String::as_str).unwrap_or("");
            s.push(' ');
            s.push_str(c);
            s.push_str(" |");
        }
        s
    };
    let sep_line = format!("|{}", " --- |".repeat(width));
    let sep = part.sep;
    for (idx, (cells, loc, fills)) in parsed.into_iter().enumerate() {
        let line = fmt_row(&cells);
        if idx == 0 {
            part.push_marked(&line, loc.clone(), sep, &fills);
            part.push_with_sep(&sep_line, loc, "\n");
        } else {
            part.push_marked(&line, loc, "\n", &fills);
        }
    }
}

/// A document converted into parts. `file` names it in the warning of a file cut short.
pub fn preprocess_document(
    data: &[u8],
    format: oa_convert::Format,
    file: Option<&str>,
    cfg: &PreprocessingConfig,
) -> Result<Vec<LocatedInput>> {
    let ext = format.extension();
    let doc = oa_convert::convert_as(data, format).map_err(|e| {
        // A package cut short with nothing complete: the cut is the cause.
        match oa_convert::archive::cut_short(data) {
            Some(d) => {
                let name = file.unwrap_or(ext);
                warn!(format = ext, file = name, error = %e, "document cut short; nothing complete to read");
                EngineError::InvalidMedia(if cfg.reject_damaged {
                    d.refused(name)
                } else {
                    d.nothing_left(name)
                })
            }
            None => EngineError::InvalidMedia(format!("cannot read {ext}: {e}")),
        }
    })?;
    for w in &doc.warnings {
        warn!(format = ext, "{w}");
    }
    // A package cut short (no central directory): refused when asked, else read up to the
    // cut and said so.
    let damage_note = match &doc.damage {
        Some(d) => {
            let name = file.unwrap_or(ext);
            if cfg.reject_damaged {
                warn!(format = ext, file = name, cause = %d.cause(), at = d.at, "damaged document refused (reject_damaged)");
                return Err(EngineError::InvalidMedia(d.refused(name)));
            }
            let w = d.warning(name);
            warn!(format = ext, file = name, "{w}");
            Some(w)
        }
        None => None,
    };

    // XLSX / XLS / ODS: one CSV part per sheet, so table parsing sees a real CSV. Others: one text part.
    let mut texts: Vec<(Option<String>, TextPart)> = Vec::new();
    let mut images: Vec<(DocLocator, String, Vec<u8>)> = Vec::new();
    let mut pending_table: Vec<PendingRow> = Vec::new();
    let mut pending_table_idx: Option<usize> = None;

    let flush_pending = |texts: &mut [(Option<String>, TextPart)],
                         pending: &mut Vec<PendingRow>,
                         idx: &mut Option<usize>| {
        if let Some(i) = idx.take() {
            push_table_run(&mut texts[i].1, pending);
        }
        pending.clear();
    };

    let is_sheet_format = matches!(
        format,
        oa_convert::Format::Xlsx | oa_convert::Format::Xls | oa_convert::Format::Ods
    );
    for seg in doc.segments {
        let loc = to_doc(&seg.locator);
        match seg.content {
            oa_convert::Content::Text { text } => {
                let key = if is_sheet_format {
                    seg.locator.sheet.clone()
                } else {
                    None
                };
                let idx = match texts.iter().position(|(k, _)| *k == key) {
                    Some(i) => i,
                    None => {
                        let (mime, sep) = if key.is_some() {
                            ("text/csv", "\n")
                        } else {
                            (format.mime(), "\n\n")
                        };
                        texts.push((key, TextPart::new(mime, sep)));
                        texts.len() - 1
                    }
                };
                let is_single_pipe_row = !is_sheet_format
                    && seg.role == oa_convert::Role::Table
                    && !text.contains('\n')
                    && !text.trim_start().starts_with('|')
                    && text.contains(" | ");
                if is_single_pipe_row {
                    // A row that starts a table ends the one above it.
                    if seg.table_start || pending_table_idx.is_some_and(|pi| pi != idx) {
                        flush_pending(&mut texts, &mut pending_table, &mut pending_table_idx);
                    }
                    pending_table_idx = Some(idx);
                    pending_table.push((text, loc, seg.fills));
                } else {
                    flush_pending(&mut texts, &mut pending_table, &mut pending_table_idx);
                    let sep = texts[idx].1.sep;
                    texts[idx].1.push_marked(&text, loc, sep, &seg.fills);
                }
            }
            oa_convert::Content::Image { mime, data } => {
                flush_pending(&mut texts, &mut pending_table, &mut pending_table_idx);
                images.push((loc, mime, data));
            }
        }
    }
    flush_pending(&mut texts, &mut pending_table, &mut pending_table_idx);

    let mut parts = Vec::with_capacity(texts.len() + 1);
    for (_, t) in texts {
        if !t.text.is_empty() {
            parts.push(t.finish(cfg)?);
        }
    }

    if !images.is_empty() {
        let mut chunks = Vec::with_capacity(images.len());
        let mut frames = Vec::with_capacity(images.len());
        for (loc, mime, bytes) in images {
            match image::preprocess_image(&bytes, mime.clone(), cfg) {
                Ok(mut one) if !one.chunks.is_empty() => {
                    let i = chunks.len();
                    let mut c = one.chunks.swap_remove(0);
                    c.chunk_id = i;
                    c.provenance.chunk_id = Some(i);
                    c.provenance.frame_index = Some(i);
                    for img in &mut c.images {
                        img.frame_index = i;
                    }
                    c.provenance.doc = loc.clone();
                    frames.push(loc);
                    chunks.push(c);
                }
                Ok(_) => {}
                Err(e) => {
                    warn!(format = ext, locator = %loc.describe(), error = %e, "embedded page image skipped")
                }
            }
        }
        if !chunks.is_empty() {
            info!(
                format = ext,
                images = chunks.len(),
                "scanned pages routed to the image path"
            );
            parts.push(LocatedInput::new(
                PreprocessedInput {
                    columns: None,
                    table_name: None,
                    modality: Modality::Image,
                    detected_mime: format.mime().to_string(),
                    duration_ms: None,
                    chunks,
                },
                Some(LocatorMap {
                    spans: Vec::new(),
                    frames,
                    chunk_starts: Vec::new(),
                    line_starts: Vec::new(),
                    records: Vec::new(),
                }),
            ));
        }
    }

    if parts.is_empty() {
        return Err(EngineError::InvalidMedia(format!(
            "{ext} has no readable text or page images"
        )));
    }
    if let Some(first) = parts.first_mut() {
        first.title = doc.title.clone();
        // A note, not a warning: what was read is whole and grounded, so the result is
        // not partial; the line says what the cut lost.
        first.notes.extend(damage_note);
    }
    info!(
        format = ext,
        parts = parts.len(),
        chunks = parts.iter().map(|p| p.input.chunks.len()).sum::<usize>(),
        "document preprocessed"
    );
    Ok(parts)
}
