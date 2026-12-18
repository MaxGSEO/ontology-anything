pub mod audio;
pub mod avro;
pub mod columnar;
pub mod datafile;
#[cfg(feature = "documents")]
pub mod document;
pub mod ffmpeg;
#[cfg(feature = "documents")]
pub mod graph;
pub mod image;
pub mod locator;
#[cfg(feature = "documents")]
pub mod log;
#[cfg(feature = "documents")]
pub mod mail;
#[cfg(feature = "documents")]
pub mod media;
#[cfg(feature = "documents")]
pub mod obsidian;
pub mod parquet;
pub mod rdf;
#[cfg(feature = "documents")]
pub mod structured;
pub mod text;
pub mod video;

use crate::config::PreprocessingConfig;
use crate::error::{EngineError, Result};
use crate::ir::{Modality, Provenance};

pub use locator::LocatorMap;

#[derive(Debug, Clone)]
pub struct ImagePayload {
    pub mime_type: String,
    /// Shared buffer: requests and work items clone the payload without copying it.
    pub bytes: bytes::Bytes,
    pub width: u32,
    pub height: u32,
    pub frame_index: usize,
}

#[derive(Debug, Clone)]
pub struct AudioPayload {
    pub mime_type: String,
    /// Shared buffer: requests and work items clone the payload without copying it.
    pub bytes: bytes::Bytes,
    pub duration_ms: u64,
}

#[derive(Debug, Clone)]
pub struct MultimodalChunk {
    pub chunk_id: usize,
    pub modality: Modality,
    pub text: Option<String>,
    pub images: Vec<ImagePayload>,
    pub audio: Option<AudioPayload>,
    pub provenance: Provenance,
}

#[derive(Debug, Clone)]
pub struct PreprocessedInput {
    pub modality: Modality,
    pub detected_mime: String,
    pub duration_ms: Option<u64>,
    pub chunks: Vec<MultimodalChunk>,
    /// What a statistics file says of its columns (variable labels, value labels), for
    /// a table written as CSV from a dBase, SPSS or Stata file; `None` otherwise.
    pub columns: Option<std::sync::Arc<datafile::Columns>>,
    /// What the source calls the one table this input is, beyond the file's name: its
    /// sheet, or the title above it in a document. `None` when nothing names it.
    pub table_name: Option<String>,
}

/// Detects the true modality and MIME type from magic bytes, rejecting spoofed or corrupted media.
pub fn detect_modality(
    data: &[u8],
    claimed_content_type: Option<&str>,
) -> Result<(Modality, String)> {
    if data.is_empty() {
        return Err(EngineError::InvalidMedia("empty input payload".to_string()));
    }

    let detected = detect_magic_bytes(data)
        .or_else(|| {
            columnar::sniff(data).map(|k| k.map(|k| (Modality::Text, k.mime().to_string())))
        })
        .or_else(|| datafile::sniff(data).map(|k| Ok((Modality::Text, k.mime().to_string()))))
        .or_else(|| detect_document(data, claimed_content_type))
        .transpose()?;
    // Declared Parquet, Avro or Arrow without its magic bytes: cut off or not that format,
    // never text for a model.
    if detected.is_none() {
        let base = claimed_content_type.map(|c| {
            c.split(';')
                .next()
                .unwrap_or("")
                .trim()
                .to_ascii_lowercase()
        });
        if let Some(kind) = base.as_deref().and_then(columnar::Kind::from_mime) {
            tracing::warn!(
                format = kind.name(),
                bytes = data.len(),
                "declared columnar file without its magic bytes"
            );
            return Err(EngineError::InvalidMedia(format!(
                "{} file is cut off or damaged at byte 0: it does not start with the {} magic bytes ({} bytes read)",
                kind.name(),
                kind.magic(),
                data.len()
            )));
        }
        // Declared dBase, Shapefile, SPSS or Stata whose header does not check out.
        if let Some(kind) = base.as_deref().and_then(datafile::Kind::from_mime) {
            let why = match kind {
                datafile::Kind::Dbf => datafile::dbf::header(data).err(),
                _ => None,
            }
            .unwrap_or_else(|| "its header is not there".to_string());
            tracing::warn!(
                format = kind.name(),
                bytes = data.len(),
                why,
                "declared data file without a readable header"
            );
            return Err(EngineError::InvalidMedia(format!(
                "{} file is cut off or damaged: {why} ({} bytes read)",
                kind.name(),
                data.len()
            )));
        }
    }
    let claimed_modality = claimed_content_type.and_then(modality_from_mime);

    match (detected, claimed_modality) {
        (Some((mod_det, mime)), Some(mod_claimed)) if mod_det != mod_claimed => {
            Err(EngineError::InvalidMedia(format!(
                "MIME spoofing or mismatch: claimed '{}' ({}) but magic bytes indicate '{}' ({})",
                claimed_content_type.unwrap_or_default(),
                mod_claimed.as_str(),
                mime,
                mod_det.as_str()
            )))
        }
        (Some((mod_det, mime)), _) => Ok((mod_det, mime)),
        (None, Some(Modality::Image | Modality::Audio | Modality::Video)) => {
            Err(EngineError::InvalidMedia(format!(
                "corrupted or unsupported media header for claimed type '{}'",
                claimed_content_type.unwrap_or_default()
            )))
        }
        (None, _) => {
            // Text in UTF-8, UTF-16 (with BOM) or a legacy encoding, without NUL bytes
            // or excessive binary control chars.
            let s = text::decode_text(data, claimed_content_type).ok_or_else(|| {
                EngineError::InvalidMedia(if data.contains(&0) {
                    "unsupported binary format (unknown magic bytes)".to_string()
                } else {
                    "input is neither a supported media format nor readable text".to_string()
                })
            })?;
            if s.contains('\0') {
                return Err(EngineError::InvalidMedia(
                    "unsupported binary format (unknown magic bytes)".to_string(),
                ));
            }
            let control_count = s
                .chars()
                .filter(|c| c.is_control() && !matches!(c, '\n' | '\r' | '\t'))
                .count();
            if control_count > 0 && control_count * 20 > s.chars().count().max(1) {
                return Err(EngineError::InvalidMedia(
                    "input contains too many binary control characters for text".to_string(),
                ));
            }
            let mime = claimed_content_type
                .filter(|ct| {
                    let ct = ct.to_ascii_lowercase();
                    ct.starts_with("text/")
                        || ct.contains("json")
                        || ct.contains("csv")
                        || ct.contains("yaml")
                        || ct.contains("xhtml")
                        || ct.contains("xml")
                        || ct.contains("toml")
                        || ct.contains("sql")
                        || ct.contains("mbox")
                        || ct.contains("bibtex")
                        || {
                            #[cfg(feature = "documents")]
                            {
                                oa_convert::Kind::from_mime(&ct).is_some()
                            }
                            #[cfg(not(feature = "documents"))]
                            {
                                false
                            }
                        }
                })
                .map(|ct| {
                    ct.split(';')
                        .next()
                        .unwrap_or("")
                        .trim()
                        .to_ascii_lowercase()
                })
                .unwrap_or_else(|| "text/plain".to_string());
            // Code, notebooks, chat exports, calendars, contacts and maps have their own
            // readers; a Slack export claimed as plain JSON is still a Slack export.
            #[cfg(feature = "documents")]
            let mime = match oa_convert::structured::sniff_text(&s, Some(&mime)) {
                Some(kind) => kind.mime().to_string(),
                None => mime,
            };
            Ok((Modality::Text, mime))
        }
    }
}

fn modality_from_mime(mime: &str) -> Option<Modality> {
    let base = mime.split(';').next().unwrap_or("").trim().to_lowercase();
    if base.starts_with("image/") {
        Some(Modality::Image)
    } else if base.starts_with("audio/") {
        Some(Modality::Audio)
    } else if base.starts_with("video/") {
        Some(Modality::Video)
    } else if base.starts_with("text/")
        || base == "application/json"
        || base == "application/yaml"
        || base == "application/x-yaml"
    {
        Some(Modality::Text)
    } else {
        None
    }
}

/// PDF, OOXML (DOCX/PPTX/XLSX), legacy Office (DOC/XLS/PPT/MSG), HWP/HWPX, EPUB and e-mail. A document is text-modality input
/// with its own MIME type; [`preprocess_parts`] converts it. An e-mail is only sniffed
/// when the caller did not claim a text type, so plain notes that open with
/// `Subject:` stay text.
#[cfg(feature = "documents")]
fn detect_document(data: &[u8], claimed: Option<&str>) -> Option<Result<(Modality, String)>> {
    if oa_convert::sqlite::is_sqlite(data) {
        return Some(Ok((Modality::Text, structured::SQLITE_MIME.to_string())));
    }
    let Some(format) = oa_convert::sniff(data) else {
        // Plain archives (ZIP, TAR.GZ, TAR): each contained file is read on its own.
        if oa_convert::archive::is_zip(data) {
            return Some(Ok((Modality::Text, structured::ZIP_MIME.to_string())));
        }
        if oa_convert::archive::is_tar_gz(data) {
            return Some(Ok((Modality::Text, structured::TAR_GZ_MIME.to_string())));
        }
        if oa_convert::archive::is_tar(data) {
            return Some(Ok((Modality::Text, structured::TAR_MIME.to_string())));
        }
        // One compressed file (`t.csv.gz`, `a.jsonl.zst`, `d.json.bz2`, `s.xml.xz`): read
        // once decompressed, as the file inside it.
        if let Some(codec) = oa_convert::compressed::sniff(data) {
            return Some(Ok((Modality::Text, codec.mime().to_string())));
        }
        return None;
    };
    if format == oa_convert::Format::Eml {
        let claimed_base = claimed.map(|c| {
            c.split(';')
                .next()
                .unwrap_or("")
                .trim()
                .to_ascii_lowercase()
        });
        if matches!(claimed_base.as_deref(), Some(c) if c.starts_with("text/") || c.contains("json") || c.contains("yaml"))
        {
            return None;
        }
    }
    Some(Ok((Modality::Text, format.mime().to_string())))
}

/// Without the `documents` feature, PDF and ZIP input fails with a pointer to it.
#[cfg(not(feature = "documents"))]
fn detect_document(data: &[u8], _claimed: Option<&str>) -> Option<Result<(Modality, String)>> {
    (data.starts_with(b"%PDF-")
        || data.starts_with(b"PK\x03\x04")
        || data.starts_with(&[0xD0, 0xCF, 0x11, 0xE0]))
    .then(|| {
        Err(EngineError::InvalidMedia(
            "PDF and Office documents need the `documents` cargo feature (on by default)"
                .to_string(),
        ))
    })
}

fn detect_magic_bytes(data: &[u8]) -> Option<Result<(Modality, String)>> {
    detect_media(data).map(Ok)
}

fn detect_media(data: &[u8]) -> Option<(Modality, String)> {
    // PNG: 89 50 4E 47 0D 0A 1A 0A
    if data.len() >= 8 && data.starts_with(&[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]) {
        return Some((Modality::Image, "image/png".to_string()));
    }
    // JPEG: FF D8 FF
    if data.len() >= 3 && data.starts_with(&[0xFF, 0xD8, 0xFF]) {
        return Some((Modality::Image, "image/jpeg".to_string()));
    }
    // GIF87a / GIF89a
    if data.len() >= 6 && (&data[..6] == b"GIF87a" || &data[..6] == b"GIF89a") {
        return Some((Modality::Image, "image/gif".to_string()));
    }
    // TIFF, little or big endian
    if data.len() >= 8 && (data.starts_with(b"II*\0") || data.starts_with(b"MM\0*")) {
        return Some((Modality::Image, "image/tiff".to_string()));
    }
    // BMP: "BM" alone is too weak (text can start with it), so check the DIB header size.
    if data.len() >= 26 && data.starts_with(b"BM") {
        let dib = u32::from_le_bytes([data[14], data[15], data[16], data[17]]);
        if matches!(dib, 12 | 40 | 52 | 56 | 64 | 108 | 124) {
            return Some((Modality::Image, "image/bmp".to_string()));
        }
    }
    // RIFF container: WebP (image) or WAV (audio)
    if data.len() >= 12 && &data[0..4] == b"RIFF" {
        if &data[8..12] == b"WEBP" {
            return Some((Modality::Image, "image/webp".to_string()));
        }
        if &data[8..12] == b"WAVE" {
            return Some((Modality::Audio, "audio/wav".to_string()));
        }
    }
    // FLAC: fLaC
    if data.len() >= 4 && &data[0..4] == b"fLaC" {
        return Some((Modality::Audio, "audio/flac".to_string()));
    }
    // MP3: ID3 tag or MPEG frame sync
    if data.len() >= 3 && &data[0..3] == b"ID3" {
        return Some((Modality::Audio, "audio/mpeg".to_string()));
    }
    if data.len() >= 2 && data[0] == 0xFF && matches!(data[1], 0xFB | 0xF3 | 0xF2 | 0xFA) {
        return Some((Modality::Audio, "audio/mpeg".to_string()));
    }
    // ISO Base Media File Format (MP4 / MOV / M4A): ....ftyp<brand>
    if data.len() >= 12 && &data[4..8] == b"ftyp" {
        let brand = &data[8..12];
        if brand == b"M4A " || brand == b"M4B " || brand == b"mp4a" {
            return Some((Modality::Audio, "audio/mp4".to_string()));
        }
        if brand == b"qt  " {
            return Some((Modality::Video, "video/quicktime".to_string()));
        }
        return Some((Modality::Video, "video/mp4".to_string()));
    }
    // WebM / Matroska: 1A 45 DF A3, told apart by the DocType in the EBML header.
    if data.len() >= 4 && data.starts_with(&[0x1A, 0x45, 0xDF, 0xA3]) {
        let head = &data[..data.len().min(64)];
        let mime = if head.windows(8).any(|w| w == b"matroska") {
            "video/x-matroska"
        } else {
            "video/webm"
        };
        return Some((Modality::Video, mime.to_string()));
    }
    // Ogg: the first page's codec header says Theora or VP8 (video) or else audio
    // (Vorbis, Opus, FLAC, Speex).
    if data.len() >= 4 && &data[0..4] == b"OggS" {
        let head = &data[..data.len().min(128)];
        let video =
            head.windows(7).any(|w| w == b"\x80theora") || head.windows(5).any(|w| w == b"OVP80");
        return Some(if video {
            (Modality::Video, "video/ogg".to_string())
        } else {
            (Modality::Audio, "audio/ogg".to_string())
        });
    }

    None
}

/// One unit of work for an extraction strategy. Plain input is a single part; a
/// document may split into a text part per sheet plus one image part for scanned
/// pages. `locator` maps the part's offsets and frames back to pages, slides or cells.
#[derive(Debug, Clone)]
pub struct LocatedInput {
    pub input: PreprocessedInput,
    pub locator: Option<LocatorMap>,
    /// Document title (PDF metadata, e-mail subject, EPUB title), when known.
    pub title: Option<String>,
    /// Facts read without a model (source code, chat exports, calendars, contacts,
    /// GeoJSON, GPX). The engine uses them as the part's result and runs no strategy.
    pub prebuilt: Option<Prebuilt>,
    /// The file this part comes from inside a ZIP archive; set on every fact's locator.
    pub file: Option<String>,
    /// Problems met while reading the input (a skipped archive entry), for the result.
    pub warnings: Vec<String>,
    /// Notes for `meta.warnings` that lose nothing, so the result is not partial (secret
    /// values of a log replaced).
    pub notes: Vec<String>,
    /// Prose whose words a prebuilt part of the same file already keeps (a transcript's
    /// cue text, also in each `Utterance.text`). Offline without a schema there is
    /// nothing to read it with and nothing is lost, so it is skipped without a warning.
    pub restates_prebuilt: bool,
    /// E-mail attachments of this part's message: `(path, id)` of each attachment's file
    /// (`deal.eml/orders.csv`) and its `Document` entity. Every fact read from that file
    /// is linked to the entity with `CONTAINS` once all parts are merged.
    pub attachments: Vec<(String, String)>,
    /// Set on a table carved out of a document's text: the text is the table alone, and
    /// this says where it sits in the document and what its title names it.
    pub carved: Option<CarvedTable>,
    /// Table cells the converter filled from a merged cell, in line order.
    pub copies: Vec<CellCopy>,
    /// The encoding the part's text was read with, when it was not UTF-8; becomes
    /// `meta.source_encoding` (and an `ambiguous_encoding` warning when it was a close call).
    pub encoding: Option<oa_charset::Decision>,
}

/// A table cell filled from a merged cell (an HTML `rowspan`, an XLSX merged range): the
/// copy on 0-based `line` of the part's text, in column `col`, repeats the cell above it
/// (`above`) or to its left, back to the merged cell itself, which facts cite instead.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CellCopy {
    pub line: usize,
    pub col: usize,
    pub above: bool,
}

/// The `meta.warnings` note that says how many merged cells were expanded.
#[cfg(feature = "documents")]
pub(crate) fn merged_note(copies: usize) -> String {
    format!(
        "tables: {copies} merged cell{} expanded (each copy cites the merged cell)",
        if copies == 1 { "" } else { "s" }
    )
}

/// Where a table carved out of a document's text sits in that text, so its facts cite
/// the document's own char offsets, lines, pages and paragraphs.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct CarvedTable {
    /// The table's name: the heading or caption above it, or the section it is in.
    pub name: Option<String>,
    /// Char offset of the table's first char in the document's text.
    pub char_base: usize,
    /// 0-based line of the table's header row in the document's text.
    pub line_base: usize,
}

impl LocatedInput {
    pub fn new(input: PreprocessedInput, locator: Option<LocatorMap>) -> Self {
        LocatedInput {
            input,
            locator,
            title: None,
            prebuilt: None,
            file: None,
            warnings: Vec::new(),
            notes: Vec::new(),
            restates_prebuilt: false,
            attachments: Vec::new(),
            carved: None,
            copies: Vec::new(),
            encoding: None,
        }
    }

    /// True when the part is plain input with nothing to map or merge.
    pub fn is_plain(&self) -> bool {
        self.locator.is_none()
            && self.prebuilt.is_none()
            && self.file.is_none()
            && self.warnings.is_empty()
            && self.notes.is_empty()
            && self.attachments.is_empty()
    }
}

/// Entities and relations read deterministically, each with its provenance.
#[derive(Debug, Clone, Default)]
pub struct Prebuilt {
    pub entities: Vec<crate::ir::Entity>,
    pub relations: Vec<crate::ir::Relation>,
    /// The schema the facts were read with, when it was induced from the input itself
    /// (tables read without a model); the result carries it in place of an empty one.
    pub schema: Option<crate::schema::OntologySchema>,
    /// Notes for `meta.warnings` that do not make the result partial.
    pub notes: Vec<String>,
    /// Passages read without a model (the sections of a Markdown note).
    pub passages: Vec<crate::ir::Passage>,
    /// `source.kind` of the result, when the reader knows it (`note`).
    pub source_kind: Option<String>,
    /// `source.original`: the input's path in the user's Obsidian vault.
    pub original: Option<String>,
    /// Facts the reader withheld (a second, different value of a graph node declared
    /// twice), kept in the result's `held`.
    pub held: Vec<crate::ir::HeldFact>,
    /// The facts are the objects of a nested JSON, YAML, TOML or XML document: the edge
    /// names and some entity names come from the document's shape, not from a statement in
    /// it, so a user schema may rename them.
    pub nested: bool,
}

thread_local! {
    /// The upload being preprocessed on this thread, so a reader that keeps the input
    /// (Parquet) shares its buffer instead of copying the file.
    static UPLOAD: std::cell::RefCell<Option<bytes::Bytes>> = const { std::cell::RefCell::new(None) };
}

/// Runs `f` with `upload` as the buffer [`shared_bytes`] shares from.
pub fn with_upload<T>(upload: &bytes::Bytes, f: impl FnOnce() -> T) -> T {
    struct Reset(Option<bytes::Bytes>);
    impl Drop for Reset {
        fn drop(&mut self) {
            let prev = self.0.take();
            UPLOAD.with(|u| *u.borrow_mut() = prev);
        }
    }
    let _reset = Reset(UPLOAD.with(|u| u.borrow_mut().replace(upload.clone())));
    f()
}

/// `data` as shared bytes: a view of the upload buffer when `data` lies inside it (no
/// copy), else a copy (a file decompressed or taken out of an archive).
pub(crate) fn shared_bytes(data: &[u8]) -> bytes::Bytes {
    UPLOAD.with(|u| match &*u.borrow() {
        Some(b)
            if !data.is_empty()
                && b.as_ptr() as usize <= data.as_ptr() as usize
                && data.as_ptr() as usize + data.len() <= b.as_ptr() as usize + b.len() =>
        {
            b.slice_ref(data)
        }
        _ => {
            tracing::debug!(
                bytes = data.len(),
                "input copied for a reader that keeps it"
            );
            bytes::Bytes::copy_from_slice(data)
        }
    })
}

/// Detects the input and preprocesses it into one or more parts.
pub fn preprocess_parts(
    data: &[u8],
    claimed_content_type: Option<&str>,
    cfg: &PreprocessingConfig,
) -> Result<Vec<LocatedInput>> {
    preprocess_parts_named(data, claimed_content_type, None, cfg)
}

/// [`preprocess_parts`] for a named file: the name becomes the module of source code and
/// the `file` of facts read from code, notebooks, chats, calendars, contacts and maps.
pub fn preprocess_parts_named(
    data: &[u8],
    claimed_content_type: Option<&str>,
    file: Option<&str>,
    cfg: &PreprocessingConfig,
) -> Result<Vec<LocatedInput>> {
    #[cfg(feature = "documents")]
    {
        let mut walk = structured::Walk::new();
        parts_at(data, claimed_content_type, file, cfg, &mut walk)
    }
    #[cfg(not(feature = "documents"))]
    {
        let _ = file;
        parts_at(data, claimed_content_type, cfg)
    }
}

/// True for a text MIME type whose reader takes the whole input as text: not a binary
/// container (Parquet, SQLite, ZIP, TAR, a compressed stream), a document, or e-mail,
/// whose parts name their own charsets.
fn reads_whole_text(mime: &str) -> bool {
    !columnar::is_columnar_mime(mime)
        && !datafile::is_datafile_mime(mime)
        && !is_document_container(mime)
}

/// A binary container, document or mailbox only the `documents` readers open.
#[cfg(feature = "documents")]
fn is_document_container(mime: &str) -> bool {
    [
        structured::SQLITE_MIME,
        structured::ZIP_MIME,
        structured::TAR_MIME,
        structured::TAR_GZ_MIME,
    ]
    .contains(&mime)
        || structured::compressed_codec(mime).is_some()
        || oa_convert::Format::from_mime(mime).is_some()
        || oa_convert::Kind::from_mime(mime) == Some(oa_convert::Kind::Mbox)
}

#[cfg(not(feature = "documents"))]
fn is_document_container(_mime: &str) -> bool {
    false
}

/// Text input decoded once, as UTF-8, before any reader sees it: every reader after
/// this reads the same characters, and the encoding chosen is kept on each part.
fn decoded_parts(
    data: &[u8],
    claimed_content_type: Option<&str>,
    cfg: &PreprocessingConfig,
    read: impl FnOnce(&[u8], Modality, String) -> Result<Vec<LocatedInput>>,
) -> Result<Vec<LocatedInput>> {
    let (modality, detected_mime) = detect_modality(data, claimed_content_type)?;
    if modality != Modality::Text || !reads_whole_text(&detected_mime) {
        return read(data, modality, detected_mime);
    }
    let (text, decision) = text::utf8_input(data, claimed_content_type, cfg);
    let mut parts = read(&text, modality, detected_mime)?;
    if let Some(d) = decision {
        for p in &mut parts {
            p.encoding.get_or_insert(d);
        }
    }
    Ok(parts)
}

#[cfg(feature = "documents")]
pub(crate) fn parts_at(
    data: &[u8],
    claimed_content_type: Option<&str>,
    file: Option<&str>,
    cfg: &PreprocessingConfig,
    walk: &mut structured::Walk,
) -> Result<Vec<LocatedInput>> {
    decoded_parts(
        data,
        claimed_content_type,
        cfg,
        |data, modality, detected_mime| {
            detected_parts(
                data,
                modality,
                detected_mime,
                claimed_content_type,
                file,
                cfg,
                walk,
            )
        },
    )
}

#[cfg(feature = "documents")]
fn detected_parts(
    data: &[u8],
    modality: Modality,
    detected_mime: String,
    claimed_content_type: Option<&str>,
    file: Option<&str>,
    cfg: &PreprocessingConfig,
    walk: &mut structured::Walk,
) -> Result<Vec<LocatedInput>> {
    if let Some(kind) = columnar::Kind::from_mime(&detected_mime) {
        return columnar::preprocess(data, kind, cfg);
    }
    if let Some(kind) = datafile::Kind::from_mime(&detected_mime) {
        return datafile::preprocess(data, kind, file, cfg);
    }
    // RDF data (Turtle, N-Triples, N-Quads, TriG, JSON-LD, RDF/XML) before the JSON and
    // XML tree readers: its triples are the facts.
    if modality == Modality::Text {
        if let Some(parts) = rdf::preprocess_rdf(data, claimed_content_type, &detected_mime, file) {
            return parts;
        }
        // Graph files (GraphML, GEXF, GML, DOT, Mermaid, Neo4j CSV, node-link and
        // Cytoscape JSON) before the JSON and XML tree readers and the table reader: their
        // nodes and edges are the facts.
        if let Some(parts) =
            graph::preprocess_graph(data, claimed_content_type, &detected_mime, file)
        {
            return parts;
        }
    }
    if detected_mime == structured::SQLITE_MIME {
        return structured::preprocess_sqlite(data, file);
    }
    if detected_mime == structured::ZIP_MIME {
        return structured::preprocess_archive(data, structured::ArchiveKind::Zip, file, cfg, walk);
    }
    if detected_mime == structured::TAR_MIME {
        return structured::preprocess_archive(data, structured::ArchiveKind::Tar, file, cfg, walk);
    }
    if detected_mime == structured::TAR_GZ_MIME {
        return structured::preprocess_archive(
            data,
            structured::ArchiveKind::TarGz,
            file,
            cfg,
            walk,
        );
    }
    if let Some(codec) = structured::compressed_codec(&detected_mime) {
        return structured::preprocess_compressed(
            data,
            codec,
            claimed_content_type,
            file,
            cfg,
            walk,
        );
    }
    // An Obsidian note (frontmatter or wikilinks, or any Markdown file inside a vault):
    // notes, links and sections read without a model.
    if modality == Modality::Text && obsidian::is_markdown(&detected_mime, file) {
        if let Some(decoded) = text::decode_text(data, claimed_content_type) {
            if let Some(parts) = obsidian::preprocess_note(&decoded, file, cfg) {
                return Ok(parts);
            }
        }
    }
    if let Some(format) = oa_convert::Format::from_mime(&detected_mime) {
        let mail = match format {
            oa_convert::Format::Eml => Some(mail::MailKind::Eml),
            oa_convert::Format::Msg => Some(mail::MailKind::Msg),
            _ => None,
        };
        return match mail {
            Some(kind) => mail::preprocess_mail(data, kind, file, cfg, walk),
            None => document::preprocess_document(data, format, file, cfg),
        };
    }
    if oa_convert::Kind::from_mime(&detected_mime) == Some(oa_convert::Kind::Mbox) {
        return mail::preprocess_mail(data, mail::MailKind::Mbox, file, cfg, walk);
    }
    // A log (access, syslog, logfmt): its lines are read without a model; one whose
    // lines follow no log grammar after all is plain text.
    if oa_convert::Kind::from_mime(&detected_mime) == Some(oa_convert::Kind::Log) {
        let decoded = text::decode_text(data, claimed_content_type)
            .ok_or_else(|| EngineError::InvalidMedia("input is not readable text".to_string()))?;
        match log::preprocess_log(&decoded, file, cfg) {
            Ok(Some(parts)) => return Ok(parts),
            Ok(None) => {
                tracing::info!(
                    file = file.unwrap_or(""),
                    "log without entries read as plain text"
                )
            }
            Err(e) => {
                tracing::info!(file = file.unwrap_or(""), error = %e, "log not read; read as plain text")
            }
        }
        return plain_parts(
            data,
            claimed_content_type,
            modality,
            "text/plain".to_string(),
            cfg,
        );
    }
    if let Some(kind) = oa_convert::Kind::from_mime(&detected_mime) {
        let decoded = text::decode_text(data, claimed_content_type)
            .ok_or_else(|| EngineError::InvalidMedia("input is not readable text".to_string()))?;
        return match structured::preprocess_structured(&decoded, kind, file, cfg) {
            // A `.vtt` or `.srt` with no readable cue is still text.
            Err(e) if kind == oa_convert::Kind::Subtitle => {
                tracing::info!(file = file.unwrap_or(""), error = %e, "subtitle without cues read as plain text");
                plain_parts(
                    data,
                    claimed_content_type,
                    modality,
                    "text/plain".to_string(),
                    cfg,
                )
            }
            r => r,
        };
    }
    if modality != Modality::Text {
        return media_parts(data, modality, detected_mime, file, cfg);
    }
    plain_parts(data, claimed_content_type, modality, detected_mime, cfg)
}

/// A picture, recording or video: the media for a model to read, first so its reading
/// leads, and a part with the facts its embedded metadata states (EXIF, ID3, Vorbis
/// comments, MP4 and MOV tags), read without a model. With `media_metadata_only`
/// (offline) the media is not decoded at all. A file whose media cannot be decoded
/// keeps its metadata facts, with a warning.
#[cfg(feature = "documents")]
fn media_parts(
    data: &[u8],
    modality: Modality,
    detected_mime: String,
    file: Option<&str>,
    cfg: &PreprocessingConfig,
) -> Result<Vec<LocatedInput>> {
    if cfg.media_metadata_only {
        return Ok(vec![media::metadata_only(
            data,
            modality,
            &detected_mime,
            file,
            cfg.no_location,
        )]);
    }
    let facts = media::metadata_part(data, modality, &detected_mime, file, cfg.no_location);
    match preprocess_media(data, modality, detected_mime, cfg) {
        Ok(input) => {
            let mut parts = vec![LocatedInput::new(input, None)];
            parts.extend(facts);
            Ok(parts)
        }
        Err(e) => match facts {
            Some(mut facts) => {
                tracing::warn!(file = file.unwrap_or(""), error = %e, "media not decoded; embedded metadata kept");
                facts.warnings.push(format!(
                    "{}: not decoded for a model ({e}); only its embedded metadata was read",
                    file.unwrap_or("media")
                ));
                Ok(vec![facts])
            }
            None => Err(e),
        },
    }
}

#[cfg(not(feature = "documents"))]
fn parts_at(
    data: &[u8],
    claimed_content_type: Option<&str>,
    cfg: &PreprocessingConfig,
) -> Result<Vec<LocatedInput>> {
    decoded_parts(
        data,
        claimed_content_type,
        cfg,
        |data, modality, detected_mime| {
            if let Some(kind) = columnar::Kind::from_mime(&detected_mime) {
                return columnar::preprocess(data, kind, cfg);
            }
            if let Some(kind) = datafile::Kind::from_mime(&detected_mime) {
                return datafile::preprocess(data, kind, None, cfg);
            }
            if modality == Modality::Text {
                if let Some(parts) =
                    rdf::preprocess_rdf(data, claimed_content_type, &detected_mime, None)
                {
                    return parts;
                }
            }
            plain_parts(data, claimed_content_type, modality, detected_mime, cfg)
        },
    )
}

fn plain_parts(
    data: &[u8],
    claimed_content_type: Option<&str>,
    modality: Modality,
    detected_mime: String,
    cfg: &PreprocessingConfig,
) -> Result<Vec<LocatedInput>> {
    if modality == Modality::Text {
        let decoded = text::decode_text(data, claimed_content_type)
            .ok_or_else(|| EngineError::InvalidMedia("input is not readable text".to_string()))?;
        #[cfg(feature = "documents")]
        if text::is_html(&detected_mime) {
            let md = oa_convert::html_to_markdown_located(&decoded);
            tracing::info!(
                html_bytes = decoded.len(),
                text_bytes = md.text.len(),
                merged_cells = md.fills.len(),
                "html converted to text"
            );
            let input = text::preprocess_text(md.text.as_bytes(), detected_mime, cfg)?;
            let mut part = LocatedInput::new(input, None);
            if !md.fills.is_empty() {
                part.notes.push(merged_note(md.fills.len()));
                part.copies = md
                    .fills
                    .iter()
                    .map(|f| CellCopy {
                        line: f.line as usize,
                        col: f.col as usize,
                        above: f.from == oa_convert::FillFrom::Above,
                    })
                    .collect();
            }
            return Ok(vec![part]);
        }
        let input = text::preprocess_text(decoded.as_bytes(), detected_mime, cfg)?;
        return Ok(vec![LocatedInput::new(input, None)]);
    }
    let input = preprocess_media(data, modality, detected_mime, cfg)?;
    Ok(vec![LocatedInput::new(input, None)])
}

/// Preprocesses one input. For a document this is its first part only (its text, or
/// its page images when it has no text); use [`preprocess_parts`] to get them all.
pub fn preprocess_input(
    data: &[u8],
    claimed_content_type: Option<&str>,
    cfg: &PreprocessingConfig,
) -> Result<PreprocessedInput> {
    let mut parts = preprocess_parts(data, claimed_content_type, cfg)?;
    if parts.is_empty() {
        return Err(EngineError::InvalidMedia(
            "input has no readable content".to_string(),
        ));
    }
    Ok(parts.swap_remove(0).input)
}

fn preprocess_media(
    data: &[u8],
    modality: Modality,
    detected_mime: String,
    cfg: &PreprocessingConfig,
) -> Result<PreprocessedInput> {
    match modality {
        Modality::Text => text::preprocess_text(data, detected_mime, cfg),
        Modality::Image => image::preprocess_image(data, detected_mime, cfg),
        Modality::Audio => audio::preprocess_audio(data, detected_mime, cfg),
        Modality::Video => video::preprocess_video(data, detected_mime, cfg),
    }
}
