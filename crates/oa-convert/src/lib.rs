//! `oa-convert` turns documents into **located segments**: text (or a page image) plus
//! where it came from, such as a PDF page number, a DOCX or DOC paragraph, a PPTX or
//! PPT slide, an XLSX or XLS sheet and cell range, an HWP or HWPX paragraph, an EPUB
//! chapter or an e-mail (EML or Outlook MSG) header block.
//!
//! It is pure Rust with no system libraries, and it never flattens a document into one
//! Markdown blob, so every fact extracted downstream can point back at its source.
//!
//! ```no_run
//! let bytes = std::fs::read("report.pdf").unwrap();
//! let doc = oa_convert::convert(&bytes, None).unwrap();
//! for seg in &doc.segments {
//!     println!("{} => {:?}", seg.locator.describe(), seg.as_text());
//! }
//! ```

pub mod archive;
mod bibtex;
mod cfb;
mod chat;
mod cid_tables;
mod code;
pub mod compressed;
pub mod damage;
mod doc;
mod eml;
mod epub;
mod feed;
mod geo;
pub mod graph;
pub mod graph_file;
mod grid;
mod html;
mod hwp;
pub mod log;
pub mod mail;
mod mbox;
pub mod media_meta;
mod msg;
mod notebook;
mod odt;
mod ole;
mod ooxml;
mod pdf;
mod pdf_cjk;
mod pdf_layout;
mod pdf_vertical;
mod pim;
mod ppt;
mod rtf;
mod sql_dump;
pub mod sqlite;
pub mod structured;
pub mod subtitle;
mod xls;
mod xml;
mod zipx;

use serde::Serialize;
use tracing::info;

pub use graph::{Cite, Edge, Graph, Node};
pub use grid::{Fill, FillFrom};
pub use html::{html_to_blocks, html_to_markdown, html_to_markdown_located, LocatedMarkdown};
#[doc(hidden)]
pub use pdf::baseline_pages as pdf_baseline_pages;
pub use structured::{Kind, Lang};

#[cfg(test)]
#[path = "../tests/fixtures/mod.rs"]
mod test_fixtures;

/// Document formats this crate reads.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Format {
    Pdf,
    Docx,
    Pptx,
    Xlsx,
    Epub,
    Eml,
    /// Hancom HWP 5.0, the binary word-processor format.
    Hwp,
    /// Hancom HWPX (OWPML), the XML word-processor format.
    Hwpx,
    /// OpenDocument text (LibreOffice Writer).
    Odt,
    /// OpenDocument spreadsheet (LibreOffice Calc).
    Ods,
    /// OpenDocument presentation (LibreOffice Impress).
    Odp,
    /// Rich Text Format.
    Rtf,
    /// Word 97-2003 binary document.
    Doc,
    /// Excel 97-2003 (BIFF8) or Excel 5/95 (BIFF5) binary workbook.
    Xls,
    /// PowerPoint 97-2003 binary presentation.
    Ppt,
    /// Outlook message.
    Msg,
}

impl Format {
    pub const ALL: [Format; 16] = [
        Format::Pdf,
        Format::Docx,
        Format::Pptx,
        Format::Xlsx,
        Format::Epub,
        Format::Eml,
        Format::Hwp,
        Format::Hwpx,
        Format::Odt,
        Format::Ods,
        Format::Odp,
        Format::Rtf,
        Format::Doc,
        Format::Xls,
        Format::Ppt,
        Format::Msg,
    ];

    pub fn mime(&self) -> &'static str {
        match self {
            Format::Pdf => "application/pdf",
            Format::Docx => {
                "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
            }
            Format::Pptx => {
                "application/vnd.openxmlformats-officedocument.presentationml.presentation"
            }
            Format::Xlsx => "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            Format::Epub => "application/epub+zip",
            Format::Eml => "message/rfc822",
            Format::Hwp => "application/x-hwp",
            Format::Hwpx => hwp::HWPX_MIMETYPE,
            Format::Odt => odt::ODT_MIMETYPE,
            Format::Ods => odt::ODS_MIMETYPE,
            Format::Odp => odt::ODP_MIMETYPE,
            Format::Rtf => "application/rtf",
            Format::Doc => "application/msword",
            Format::Xls => "application/vnd.ms-excel",
            Format::Ppt => "application/vnd.ms-powerpoint",
            Format::Msg => "application/vnd.ms-outlook",
        }
    }

    pub fn extension(&self) -> &'static str {
        match self {
            Format::Pdf => "pdf",
            Format::Docx => "docx",
            Format::Pptx => "pptx",
            Format::Xlsx => "xlsx",
            Format::Epub => "epub",
            Format::Eml => "eml",
            Format::Hwp => "hwp",
            Format::Hwpx => "hwpx",
            Format::Odt => "odt",
            Format::Ods => "ods",
            Format::Odp => "odp",
            Format::Rtf => "rtf",
            Format::Doc => "doc",
            Format::Xls => "xls",
            Format::Ppt => "ppt",
            Format::Msg => "msg",
        }
    }

    pub fn from_mime(mime: &str) -> Option<Format> {
        let base = mime
            .split(';')
            .next()
            .unwrap_or("")
            .trim()
            .to_ascii_lowercase();
        match base.as_str() {
            "application/haansofthwp" | "application/vnd.hancom.hwp" | "application/hwp" => {
                Some(Format::Hwp)
            }
            "application/haansofthwpx" | "application/vnd.hancom.hwpx" => Some(Format::Hwpx),
            "text/rtf" | "application/x-rtf" => Some(Format::Rtf),
            "application/x-msword" | "application/doc" => Some(Format::Doc),
            "application/x-msexcel" | "application/x-excel" | "application/excel" => {
                Some(Format::Xls)
            }
            "application/mspowerpoint" | "application/x-mspowerpoint" => Some(Format::Ppt),
            "application/x-outlook-msg" => Some(Format::Msg),
            _ => Format::ALL.into_iter().find(|f| f.mime() == base),
        }
    }

    pub fn from_extension(ext: &str) -> Option<Format> {
        let ext = ext.trim_start_matches('.').to_ascii_lowercase();
        Format::ALL.into_iter().find(|f| f.extension() == ext)
    }
}

/// Where a segment sits in its source document. Only the fields that apply are set.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize)]
pub struct Locator {
    /// 1-based PDF page.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub page: Option<u32>,
    /// 1-based PPTX, PPT or ODP slide, in presentation order.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub slide: Option<u32>,
    /// XLSX, XLS or ODS sheet name.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sheet: Option<String>,
    /// XLSX cell range such as `A1:D20`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cell_range: Option<String>,
    /// 1-based DOCX, DOC, HWP or HWPX block (paragraph or table row) among the non-empty
    /// ones.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub paragraph: Option<u32>,
    /// 1-based EPUB chapter (spine item).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub chapter: Option<u32>,
    /// Free-form part name: the heading a DOCX paragraph sits under, an EPUB chapter
    /// file, `notes` for slide notes, or `headers` / `body` / `attachments` for e-mail.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub section: Option<String>,
    /// Path of the file inside an archive, or the source file name of code and chats.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub file: Option<String>,
    /// 1-based line in a source file, calendar, contact card, chat export or GPX file.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub line: Option<u32>,
    /// 1-based notebook cell.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cell: Option<u32>,
    /// When a chat message was posted, as written in the export (ISO 8601 when known).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub timestamp: Option<String>,
    /// Chat thread (the parent message's timestamp or id).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub thread: Option<String>,
    /// JSON pointer to the record in a JSON export, such as `/features/3`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pointer: Option<String>,
    /// 1-based picture on a PDF page (chart, diagram, photo) sent to the vision path.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub image: Option<u32>,
    /// The picture's place on the page, `[x, y, w, h]` in PDF points from the
    /// bottom-left corner, when the page's drawing commands tell.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub image_bbox: Option<[u32; 4]>,
    /// Start of a subtitle or transcript cue, in milliseconds from the recording start.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub start_ms: Option<u64>,
    /// End of that cue, in milliseconds.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub end_ms: Option<u64>,
}

impl Locator {
    pub fn is_empty(&self) -> bool {
        *self == Locator::default()
    }

    /// Short human form, e.g. `page 3`, `slide 2, notes`, `Sales!A1:D20`.
    pub fn describe(&self) -> String {
        let mut parts: Vec<String> = Vec::new();
        if let Some(p) = self.page {
            parts.push(format!("page {p}"));
        }
        if let Some(i) = self.image {
            parts.push(format!("image {i}"));
        }
        if let Some(s) = self.slide {
            parts.push(format!("slide {s}"));
        }
        match (&self.sheet, &self.cell_range) {
            (Some(s), Some(r)) => parts.push(format!("{s}!{r}")),
            (Some(s), None) => parts.push(format!("sheet {s}")),
            (None, Some(r)) => parts.push(r.clone()),
            (None, None) => {}
        }
        if let Some(c) = self.chapter {
            parts.push(format!("chapter {c}"));
        }
        if let Some(p) = self.paragraph {
            parts.push(format!("paragraph {p}"));
        }
        if let Some(s) = &self.section {
            parts.push(s.clone());
        }
        describe_place(
            &mut parts,
            self.file.as_deref(),
            self.cell,
            self.line,
            match self.start_ms {
                // A cue: its time span stands for the timestamp.
                Some(s) => Some(media_span(s, self.end_ms)),
                None => self.timestamp.clone(),
            }
            .as_deref(),
            self.thread.as_deref(),
            self.pointer.as_deref(),
        );
        parts.join(", ")
    }
}

/// A media time span such as `00:00:05-00:00:08` (whole seconds), or the start alone
/// when the end is missing or not after it.
pub fn media_span(start_ms: u64, end_ms: Option<u64>) -> String {
    let hms = |ms: u64| {
        let s = ms / 1000;
        format!("{:02}:{:02}:{:02}", s / 3600, (s % 3600) / 60, s % 60)
    };
    match end_ms.filter(|e| *e > start_ms) {
        Some(e) => format!("{}-{}", hms(start_ms), hms(e)),
        None => hms(start_ms),
    }
}

/// Appends the file, cell, line, message time, thread and JSON pointer parts of a
/// locator description: `src/app.py, line 12`, `cell 3, line 2`, `2024-05-01T09:00:00`.
pub fn describe_place(
    parts: &mut Vec<String>,
    file: Option<&str>,
    cell: Option<u32>,
    line: Option<u32>,
    timestamp: Option<&str>,
    thread: Option<&str>,
    pointer: Option<&str>,
) {
    if let Some(f) = file {
        parts.insert(0, f.to_string());
    }
    if let Some(c) = cell {
        parts.push(format!("cell {c}"));
    }
    if let Some(l) = line {
        parts.push(format!("line {l}"));
    }
    if let Some(t) = timestamp {
        parts.push(t.to_string());
    }
    if let Some(t) = thread {
        parts.push(format!("thread {t}"));
    }
    if let Some(p) = pointer {
        parts.push(p.to_string());
    }
}

/// What a text segment is, so callers can render or weight it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Role {
    Body,
    /// A heading; the level (1 = top) is in [`Segment::level`].
    Heading,
    /// Slide speaker notes.
    Notes,
    /// Rows of a table rendered as CSV.
    Table,
    /// E-mail header block.
    Headers,
    /// List of e-mail attachment names.
    Attachments,
    /// A page image (scanned PDF page or embedded picture).
    Image,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum Content {
    Text {
        text: String,
    },
    Image {
        mime: String,
        #[serde(serialize_with = "ser_b64")]
        data: Vec<u8>,
    },
}

fn ser_b64<S: serde::Serializer>(data: &[u8], s: S) -> std::result::Result<S::Ok, S::Error> {
    use base64::Engine;
    s.serialize_str(&base64::engine::general_purpose::STANDARD.encode(data))
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Segment {
    pub role: Role,
    /// Heading level (1 = top), only for [`Role::Heading`].
    #[serde(skip_serializing_if = "Option::is_none")]
    pub level: Option<u8>,
    pub locator: Locator,
    #[serde(flatten)]
    pub content: Content,
    /// Cells of a table segment's text that repeat a merged range's value, so a reader
    /// can cite the range's first cell instead of the copy.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub fills: Vec<Fill>,
    /// Set on the first row of a table: the row above it, when also a table row,
    /// belongs to another table.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub table_start: bool,
}

impl Segment {
    pub fn text(role: Role, locator: Locator, text: impl Into<String>) -> Self {
        Segment {
            role,
            level: None,
            locator,
            content: Content::Text { text: text.into() },
            fills: Vec::new(),
            table_start: false,
        }
    }

    pub fn image(locator: Locator, mime: impl Into<String>, data: Vec<u8>) -> Self {
        Segment {
            role: Role::Image,
            level: None,
            locator,
            content: Content::Image {
                mime: mime.into(),
                data,
            },
            fills: Vec::new(),
            table_start: false,
        }
    }

    /// The text, or `None` for an image segment.
    pub fn as_text(&self) -> Option<&str> {
        match &self.content {
            Content::Text { text } => Some(text),
            Content::Image { .. } => None,
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct Document {
    pub format: Format,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub title: Option<String>,
    pub segments: Vec<Segment>,
    /// Things the converter could not read (a blank PDF page, an unreadable sheet).
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub warnings: Vec<String>,
    /// Set when the file was cut short and only its complete part before the cut was
    /// read (a ZIP package without its central directory).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub damage: Option<damage::Damage>,
}

/// One data row of a logical table, keeping the original page provenance.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct TableRow {
    pub cells: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub page: Option<u32>,
}

/// A logical table stitched across one or more consecutive pages (with repeated
/// headers deduplicated and headerless continuations aligned by column count).
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct LogicalTable {
    pub headers: Vec<String>,
    pub rows: Vec<TableRow>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub start_page: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub end_page: Option<u32>,
}

fn fold_header_cell(s: &str) -> String {
    s.chars()
        .filter(|c| c.is_alphanumeric())
        .flat_map(char::to_lowercase)
        .collect()
}

fn same_headers(a: &[String], b: &[String]) -> bool {
    a.len() == b.len()
        && a.iter()
            .zip(b)
            .all(|(x, y)| fold_header_cell(x) == fold_header_cell(y))
}

fn split_pipe_line(line: &str) -> Option<Vec<String>> {
    let trimmed = line.trim();
    if trimmed.is_empty() {
        return None;
    }
    // Markdown pipe row (`| a | b |`) or PDF layout pipe row (`a | b`).
    let cells: Vec<String> =
        if trimmed.starts_with('|') && trimmed.ends_with('|') && trimmed.len() >= 2 {
            trimmed[1..trimmed.len() - 1]
                .split('|')
                .map(|c| c.trim().to_string())
                .collect()
        } else if trimmed.contains(" | ") {
            trimmed.split(" | ").map(|c| c.trim().to_string()).collect()
        } else {
            return None;
        };
    (cells.len() >= 2 && cells.iter().any(|c| !c.is_empty())).then_some(cells)
}

fn is_md_separator(cells: &[String]) -> bool {
    !cells.is_empty()
        && cells.iter().all(|c| {
            let t = c.trim();
            !t.is_empty() && t.contains('-') && t.chars().all(|ch| matches!(ch, '-' | ':' | ' '))
        })
}

/// Heuristic: true when a pipe row looks like a new table header rather than a data row.
fn looks_like_data_row(cells: &[String]) -> bool {
    cells.iter().any(|c| {
        let t = c.trim();
        !t.is_empty()
            && (t.chars().any(|ch| ch.is_ascii_digit()) || t.starts_with('$') || t.ends_with('%'))
    })
}

impl Document {
    pub(crate) fn new(format: Format) -> Self {
        Document {
            format,
            title: None,
            segments: Vec::new(),
            warnings: Vec::new(),
            damage: None,
        }
    }

    pub(crate) fn warn(&mut self, msg: String) {
        tracing::warn!(format = ?self.format, "{msg}");
        self.warnings.push(msg);
    }

    /// Reconstructs logical tables across consecutive segments (such as multi-page PDF
    /// tables with repeated headers or matching column counts), keeping each row's
    /// original `page` provenance.
    pub fn tables(&self) -> Vec<LogicalTable> {
        let mut out: Vec<LogicalTable> = Vec::new();
        for seg in &self.segments {
            let Some(text) = seg.as_text() else {
                continue;
            };
            let page = seg.locator.page;
            let mut block: Vec<Vec<String>> = Vec::new();
            let flush = |block: &mut Vec<Vec<String>>, out: &mut Vec<LogicalTable>| {
                if block.is_empty() {
                    return;
                }
                let rows = std::mem::take(block);
                let width = rows[0].len();
                let mut rows: Vec<Vec<String>> =
                    rows.into_iter().filter(|r| !is_md_separator(r)).collect();
                if rows.is_empty() {
                    return;
                }
                let can_continue = !seg.table_start
                    && out.last().is_some_and(|prev| {
                        prev.headers.len() == width
                            && match (prev.end_page, page) {
                                (Some(p), Some(cur)) => cur == p + 1,
                                _ => false,
                            }
                    });
                if can_continue {
                    let prev = out.last_mut().unwrap();
                    if same_headers(&prev.headers, &rows[0]) {
                        // Repeated header on the next page: skip row 0 and append data rows.
                        for cells in rows.into_iter().skip(1) {
                            prev.rows.push(TableRow { cells, page });
                        }
                        prev.end_page = page;
                        return;
                    }
                    if looks_like_data_row(&rows[0]) {
                        // Headerless continuation aligned with the previous page's columns.
                        for cells in rows {
                            prev.rows.push(TableRow { cells, page });
                        }
                        prev.end_page = page;
                        return;
                    }
                }
                if rows.len() >= 2 {
                    let headers = rows.remove(0);
                    let data_rows = rows
                        .into_iter()
                        .map(|cells| TableRow { cells, page })
                        .collect();
                    out.push(LogicalTable {
                        headers,
                        rows: data_rows,
                        start_page: page,
                        end_page: page,
                    });
                }
            };
            for line in text.lines() {
                if let Some(cells) = split_pipe_line(line) {
                    if !block.is_empty() && block[0].len() != cells.len() {
                        flush(&mut block, &mut out);
                    }
                    block.push(cells);
                } else {
                    flush(&mut block, &mut out);
                }
            }
            flush(&mut block, &mut out);
        }
        out
    }
}

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error(
        "not a PDF, DOCX, DOC, PPTX, PPT, XLSX, XLS, HWP, HWPX, EPUB, EML, MSG, ODT, ODS, ODP or RTF file"
    )]
    Unsupported,
    #[error("cannot read this {format} file: {reason}")]
    Protected {
        format: &'static str,
        reason: &'static str,
    },
    #[error("malformed {format}: {detail}")]
    Malformed {
        format: &'static str,
        detail: String,
    },
    #[error("{0} has no readable content")]
    Empty(&'static str),
}

pub type Result<T> = std::result::Result<T, Error>;

pub(crate) fn malformed(format: &'static str, detail: impl std::fmt::Display) -> Error {
    Error::Malformed {
        format,
        detail: detail.to_string(),
    }
}

/// Detects a document format from its bytes: `%PDF-`, a ZIP holding OOXML parts, an
/// HWPX or EPUB `mimetype`, a compound file with an HWP 5.0 header or the streams of
/// a Word, Excel, PowerPoint or Outlook file, or an RFC 822 header block.
pub fn sniff(data: &[u8]) -> Option<Format> {
    if data.len() >= 5 && &data[..5] == b"%PDF-" {
        return Some(Format::Pdf);
    }
    if data.starts_with(b"PK\x03\x04") {
        return zipx::sniff(data);
    }
    if data.starts_with(&cfb::MAGIC) {
        if hwp::is_hwp5(data) {
            return Some(Format::Hwp);
        }
        return cfb::Cfb::open_as(data, "ole")
            .ok()
            .and_then(|c| ole::sniff(&c));
    }
    if data.starts_with(b"{\\rtf") {
        return Some(Format::Rtf);
    }
    if eml::looks_like_email(data) {
        return Some(Format::Eml);
    }
    None
}

/// Converts a document. `hint` (a MIME type or file extension) is used only when the
/// bytes alone do not say what the format is.
pub fn convert(data: &[u8], hint: Option<&str>) -> Result<Document> {
    let format = sniff(data)
        .or_else(|| hint.and_then(|h| Format::from_mime(h).or_else(|| Format::from_extension(h))));
    let Some(format) = format else {
        // A compound file that does not even open is damaged, not of an unknown kind.
        if data.starts_with(&cfb::MAGIC) {
            cfb::Cfb::open_as(data, "ole")?;
        }
        return Err(Error::Unsupported);
    };
    convert_as(data, format)
}

/// Converts a document of a known format.
pub fn convert_as(data: &[u8], format: Format) -> Result<Document> {
    let started = std::time::Instant::now();
    let doc = convert_known(data, format).map_err(|e| match archive::cut_short(data) {
        // A package cut before a part it needs: the cut is the cause, not the part.
        Some(d) if !matches!(e, Error::Malformed { ref detail, .. } if detail.contains("nothing complete")) => {
            malformed(format.extension(), format!("{}; {e}", d.nothing_left(format.extension())))
        }
        _ => e,
    })?;
    if doc.segments.is_empty() {
        if let Some(d) = &doc.damage {
            return Err(malformed(
                format.extension(),
                d.nothing_left(format.extension()),
            ));
        }
        return Err(Error::Empty(format.extension()));
    }
    if let Some(d) = &doc.damage {
        tracing::warn!(
            format = format.extension(),
            "{}",
            d.warning(format.extension())
        );
    }
    info!(
        format = format.extension(),
        bytes = data.len(),
        segments = doc.segments.len(),
        images = doc
            .segments
            .iter()
            .filter(|s| s.role == Role::Image)
            .count(),
        warnings = doc.warnings.len(),
        elapsed_ms = started.elapsed().as_millis() as u64,
        "document converted"
    );
    Ok(doc)
}

fn convert_known(data: &[u8], format: Format) -> Result<Document> {
    Ok(match format {
        Format::Pdf => pdf::convert(data)?,
        Format::Docx => ooxml::docx(data)?,
        Format::Pptx => ooxml::pptx(data)?,
        Format::Xlsx => ooxml::xlsx(data)?,
        Format::Epub => epub::convert(data)?,
        Format::Eml => eml::convert(data)?,
        Format::Hwp => hwp::hwp5(data)?,
        Format::Hwpx => hwp::hwpx(data)?,
        Format::Odt => odt::convert(data)?,
        Format::Ods => odt::ods(data)?,
        Format::Odp => odt::odp(data)?,
        Format::Rtf => rtf::convert(data)?,
        Format::Doc => doc::convert(data)?,
        Format::Xls => xls::convert(data)?,
        Format::Ppt => ppt::convert(data)?,
        Format::Msg => msg::convert(data)?,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn multipage_table_stitches_repeated_headers_and_headerless_continuations() {
        let mut doc = Document::new(Format::Pdf);
        doc.segments.push(Segment::text(
            Role::Body,
            Locator {
                page: Some(1),
                ..Locator::default()
            },
            "Supplier contracts 2024\n\nContract ID | Supplier | Value (USD) | Signed on\nC-3001 | Borealis Metals | 480,000 | 2024-07-02\nC-3002 | Cobalt Freight | 125,000 | 2024-08-15",
        ));
        // Page 2 repeats the header row.
        doc.segments.push(Segment::text(
            Role::Body,
            Locator {
                page: Some(2),
                ..Locator::default()
            },
            "Contract ID | Supplier | Value (USD) | Signed on\nC-3003 | Delta Polymers | 92,500 | 2024-09-01",
        ));
        // Page 3 continues without repeating the header.
        doc.segments.push(Segment::text(
            Role::Body,
            Locator {
                page: Some(3),
                ..Locator::default()
            },
            "C-3004 | Ember Logistics | 310,000 | 2024-10-20\n\nClosing remarks.",
        ));

        let tables = doc.tables();
        assert_eq!(
            tables.len(),
            1,
            "three pages should stitch into one logical table"
        );
        let t = &tables[0];
        assert_eq!(
            t.headers,
            vec!["Contract ID", "Supplier", "Value (USD)", "Signed on"]
        );
        assert_eq!(t.start_page, Some(1));
        assert_eq!(t.end_page, Some(3));
        assert_eq!(t.rows.len(), 4);
        assert_eq!(t.rows[0].cells[0], "C-3001");
        assert_eq!(t.rows[0].page, Some(1));
        assert_eq!(t.rows[1].cells[0], "C-3002");
        assert_eq!(t.rows[1].page, Some(1));
        assert_eq!(t.rows[2].cells[0], "C-3003");
        assert_eq!(t.rows[2].page, Some(2));
        assert_eq!(t.rows[3].cells[0], "C-3004");
        assert_eq!(t.rows[3].page, Some(3));
    }
}
