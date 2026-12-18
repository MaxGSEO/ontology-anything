use std::borrow::Cow;

use tracing::info;

use crate::config::PreprocessingConfig;
use crate::error::{EngineError, Result};
use crate::ir::{Modality, Provenance};
use crate::preprocess::{MultimodalChunk, PreprocessedInput};

/// Text bytes as a string: a BOM, a declared charset (the `charset` of `claimed`, an
/// HTML `<meta>` or an XML declaration), BOM-less UTF-16 told by its NUL bytes, UTF-8,
/// or else the most plausible legacy encoding ([`oa_charset`] scores CP949, EUC-JP,
/// Shift_JIS, GBK, Big5, KOI8 and Windows-874 and -1250 to -1258). `None` when nothing fits.
pub fn decode_text<'a>(data: &'a [u8], claimed: Option<&str>) -> Option<Cow<'a, str>> {
    decode_text_as(data, claimed, None).map(|d| d.text)
}

/// [`decode_text`] with the encoding the caller forces (`--encoding`,
/// `options.encoding`), and the decision for `meta.source_encoding`.
pub fn decode_text_as<'a>(
    data: &'a [u8],
    claimed: Option<&str>,
    forced: Option<&'static oa_charset::Encoding>,
) -> Option<oa_charset::Decoded<'a>> {
    let declared = claimed
        .and_then(oa_charset::charset_param)
        .and_then(oa_charset::label);
    oa_charset::decode(data, forced, declared)
}

/// Input text as UTF-8 bytes, decoded once for every reader after it: UTF-8 input is
/// borrowed as it is, anything else is transcoded with the encoding [`decode_text_as`]
/// chose (forced by `cfg.encoding`), which comes back for `meta.source_encoding`.
/// Bytes that read as no text are returned unchanged for the readers to refuse.
pub fn utf8_input<'a>(
    data: &'a [u8],
    claimed: Option<&str>,
    cfg: &PreprocessingConfig,
) -> (Cow<'a, [u8]>, Option<oa_charset::Decision>) {
    match decode_text_as(data, claimed, cfg.encoding) {
        Some(oa_charset::Decoded {
            text: Cow::Owned(text),
            decision,
        }) => {
            info!(
                encoding = decision.map(|d| d.name()).unwrap_or("UTF-8"),
                method = decision.map(|d| d.method.as_str()).unwrap_or(""),
                bytes = data.len(),
                utf8_bytes = text.len(),
                "input transcoded to UTF-8"
            );
            (Cow::Owned(text.into_bytes()), decision)
        }
        Some(oa_charset::Decoded {
            text: Cow::Borrowed(t),
            ..
        }) => (Cow::Borrowed(t.as_bytes()), None),
        None => (Cow::Borrowed(data), None),
    }
}

/// True for an HTML MIME type (`text/html`, `application/xhtml+xml`).
pub fn is_html(mime: &str) -> bool {
    let base = mime
        .split(';')
        .next()
        .unwrap_or("")
        .trim()
        .to_ascii_lowercase();
    base == "text/html" || base == "application/xhtml+xml"
}

pub fn preprocess_text(
    data: &[u8],
    detected_mime: String,
    cfg: &PreprocessingConfig,
) -> Result<PreprocessedInput> {
    let text = std::str::from_utf8(data)
        .map_err(|e| EngineError::InvalidMedia(format!("invalid UTF-8 text: {e}")))?;

    if text.trim().is_empty() {
        return Err(EngineError::InvalidMedia(
            "text input is empty or whitespace only".to_string(),
        ));
    }

    let (max_chars, overlap_chars) = chunk_sizes(cfg);
    // Only one chunk's worth of `(byte, char)` pairs is held at a time: a pair per
    // character of the whole text is 16 bytes a character, several times the input.
    let mut window: Vec<(usize, char)> = Vec::with_capacity(max_chars + 1);
    let mut chunks = Vec::new();
    let mut start_char = 0usize;
    let mut byte_start = 0usize;
    loop {
        let c = cut(&text[byte_start..], max_chars, overlap_chars, &mut window);
        chunks.push(text_chunk(
            chunks.len(),
            &text[byte_start..byte_start + c.end_byte],
            start_char,
            start_char + c.end_chars,
        ));
        if !c.more {
            break;
        }
        byte_start += c.next_byte;
        start_char += c.next_chars;
    }

    Ok(PreprocessedInput {
        columns: None,
        table_name: None,
        modality: Modality::Text,
        detected_mime,
        duration_ms: None,
        chunks,
    })
}

fn chunk_sizes(cfg: &PreprocessingConfig) -> (usize, usize) {
    let max_chars = cfg.text_chunk_chars.max(200);
    let overlap_ratio = cfg.text_overlap_ratio.clamp(0.0, 0.4);
    (max_chars, ((max_chars as f32) * overlap_ratio) as usize)
}

/// Where the chunk at the start of `text` ends and the next one starts.
struct Cut {
    /// Bytes and chars of the chunk.
    end_byte: usize,
    end_chars: usize,
    /// More text follows the chunk.
    more: bool,
    /// Bytes and chars from the chunk's start to the next chunk's start (overlap kept).
    next_byte: usize,
    next_chars: usize,
}

/// Cuts one chunk of at most `max_chars` from the start of `text`, breaking at a line or
/// sentence end in its last third when one is there. Reads `max_chars + 1` chars at most.
fn cut(text: &str, max_chars: usize, overlap_chars: usize, window: &mut Vec<(usize, char)>) -> Cut {
    window.clear();
    window.extend(text.char_indices().take(max_chars + 1));
    // More than `max_chars` characters left: this chunk does not reach the end.
    let more = window.len() > max_chars;
    let mut end_rel = window.len().min(max_chars);
    // Prefer breaking at paragraph or sentence boundary if not at end of text
    if more {
        let search_floor = max_chars * 2 / 3;
        if let Some(b) = (search_floor..end_rel)
            .rev()
            .find(|&idx| matches!(window[idx].1, '\n' | '.' | '!' | '?' | '。'))
        {
            end_rel = b + 1;
        }
    }
    let end_byte = if more { window[end_rel].0 } else { text.len() };
    let next = end_rel.saturating_sub(overlap_chars);
    let next = if next == 0 { end_rel } else { next };
    Cut {
        end_byte,
        end_chars: end_rel,
        more,
        next_byte: if more { window[next].0 } else { text.len() },
        next_chars: next,
    }
}

fn text_chunk(chunk_id: usize, slice: &str, start_char: usize, end_char: usize) -> MultimodalChunk {
    MultimodalChunk {
        chunk_id,
        modality: Modality::Text,
        text: Some(slice.to_string()),
        images: Vec::new(),
        audio: None,
        provenance: Provenance {
            modality: Modality::Text,
            chunk_id: Some(chunk_id),
            char_start: Some(start_char),
            char_end: Some(end_char),
            frame_index: None,
            start_ms: None,
            end_ms: None,
            evidence: None,
            bbox: None,
            verified: None,
            doc: Default::default(),
        },
    }
}

/// [`preprocess_text`] for text written piece by piece: chunks are cut as soon as the
/// text ahead of them is long enough, so the whole text is never held beside its
/// chunks. The chunks are the ones [`preprocess_text`] gives for the same text.
pub struct Chunker {
    max_chars: usize,
    overlap_chars: usize,
    /// Text from the current chunk's start on, and its length in chars.
    pending: String,
    pending_chars: usize,
    start_char: usize,
    chunks: Vec<MultimodalChunk>,
    window: Vec<(usize, char)>,
    bytes: usize,
    blank: bool,
}

impl Chunker {
    pub fn new(cfg: &PreprocessingConfig) -> Self {
        let (max_chars, overlap_chars) = chunk_sizes(cfg);
        Chunker {
            max_chars,
            overlap_chars,
            pending: String::new(),
            pending_chars: 0,
            start_char: 0,
            chunks: Vec::new(),
            window: Vec::with_capacity(max_chars + 1),
            bytes: 0,
            blank: true,
        }
    }

    /// Bytes written so far.
    pub fn len(&self) -> usize {
        self.bytes
    }

    pub fn is_empty(&self) -> bool {
        self.bytes == 0
    }

    pub fn push_str(&mut self, s: &str) {
        self.bytes += s.len();
        self.blank &= s.trim().is_empty();
        self.pending.push_str(s);
        self.pending_chars += s.chars().count();
        // A chunk is cut only once more than a chunk's worth follows its start, exactly
        // where the whole-text cut would fall.
        while self.pending_chars > self.max_chars {
            let c = cut(
                &self.pending,
                self.max_chars,
                self.overlap_chars,
                &mut self.window,
            );
            self.emit(&c);
            self.pending.drain(..c.next_byte);
            self.pending_chars -= c.next_chars;
            self.start_char += c.next_chars;
        }
    }

    fn emit(&mut self, c: &Cut) {
        let id = self.chunks.len();
        self.chunks.push(text_chunk(
            id,
            &self.pending[..c.end_byte],
            self.start_char,
            self.start_char + c.end_chars,
        ));
    }

    pub fn finish(mut self, detected_mime: String) -> Result<PreprocessedInput> {
        if self.blank {
            return Err(EngineError::InvalidMedia(
                "text input is empty or whitespace only".to_string(),
            ));
        }
        loop {
            let c = cut(
                &self.pending,
                self.max_chars,
                self.overlap_chars,
                &mut self.window,
            );
            self.emit(&c);
            if !c.more {
                break;
            }
            self.pending.drain(..c.next_byte);
            self.start_char += c.next_chars;
        }
        Ok(PreprocessedInput {
            columns: None,
            table_name: None,
            modality: Modality::Text,
            detected_mime,
            duration_ms: None,
            chunks: self.chunks,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Chunk spans as the chunker computed them before it kept only one window: a
    /// `(byte, char)` pair for every character of the text.
    fn reference(
        text: &str,
        max_chars: usize,
        overlap_chars: usize,
    ) -> Vec<(usize, usize, String)> {
        let ci: Vec<(usize, char)> = text.char_indices().collect();
        let total = ci.len();
        let (mut out, mut start) = (Vec::new(), 0usize);
        while start < total {
            let mut end = (start + max_chars).min(total);
            if end < total {
                let floor = start + (max_chars * 2 / 3);
                if let Some(idx) = (floor..end)
                    .rev()
                    .find(|&i| matches!(ci[i].1, '\n' | '.' | '!' | '?' | '。'))
                {
                    end = idx + 1;
                }
            }
            let b0 = ci[start].0;
            let b1 = if end < total { ci[end].0 } else { text.len() };
            out.push((start, end, text[b0..b1].to_string()));
            if end >= total {
                break;
            }
            let next = end.saturating_sub(overlap_chars);
            start = if next <= start { end } else { next };
        }
        out
    }

    #[test]
    fn streamed_chunks_match_the_whole_text() {
        let mut text = String::new();
        for i in 0..900 {
            text.push_str(&format!("{i},Person é{i:05},p{i}@x.io,도시{}\n", i % 7));
            if i % 50 == 0 {
                text.push_str("Done. ");
            }
        }
        for (max, ratio) in [(200usize, 0.12f32), (200, 0.0), (250, 0.4), (3000, 0.12)] {
            let cfg = PreprocessingConfig {
                text_chunk_chars: max,
                text_overlap_ratio: ratio,
                ..PreprocessingConfig::default()
            };
            let spans =
                |p: PreprocessedInput| -> Vec<(Option<usize>, Option<usize>, Option<String>)> {
                    p.chunks
                        .into_iter()
                        .map(|c| (c.provenance.char_start, c.provenance.char_end, c.text))
                        .collect()
                };
            let whole = spans(preprocess_text(text.as_bytes(), "text/csv".into(), &cfg).unwrap());
            // Pieces of every size, split on char boundaries.
            for step in [1usize, 7, 64, 1000, text.len()] {
                let mut c = Chunker::new(&cfg);
                let mut rest = text.as_str();
                while !rest.is_empty() {
                    let mut at = step.min(rest.len());
                    while !rest.is_char_boundary(at) {
                        at += 1;
                    }
                    c.push_str(&rest[..at]);
                    rest = &rest[at..];
                }
                let streamed = spans(c.finish("text/csv".into()).unwrap());
                assert_eq!(streamed, whole, "max {max}, ratio {ratio}, step {step}");
            }
        }
        assert!(Chunker::new(&PreprocessingConfig::default())
            .finish("text/csv".into())
            .is_err());
    }

    #[test]
    fn windowed_chunks_match_the_whole_text_reference() {
        let mut texts = vec![
            "a".to_string(),
            "short text.".to_string(),
            "x".repeat(200),
            "x".repeat(201),
            "x".repeat(1000),
        ];
        let mut mixed = String::new();
        for i in 0..400 {
            mixed.push_str(&format!("행 {i}, 도시 é{}。 ", i % 7));
            if i % 9 == 0 {
                mixed.push('\n');
            }
            if i % 13 == 0 {
                mixed.push_str("Done! Next? ");
            }
        }
        texts.push(mixed);
        texts.push("order_id,city\n".to_string() + &"ORD-1,Seoul\n".repeat(300));
        for text in &texts {
            for (max, ratio) in [(200usize, 0.12f32), (200, 0.0), (250, 0.4), (3000, 0.12)] {
                let cfg = PreprocessingConfig {
                    text_chunk_chars: max,
                    text_overlap_ratio: ratio,
                    ..PreprocessingConfig::default()
                };
                let got = preprocess_text(text.as_bytes(), "text/plain".into(), &cfg).unwrap();
                let got: Vec<(usize, usize, String)> = got
                    .chunks
                    .into_iter()
                    .map(|c| {
                        (
                            c.provenance.char_start.unwrap(),
                            c.provenance.char_end.unwrap(),
                            c.text.unwrap(),
                        )
                    })
                    .collect();
                let overlap = ((max as f32) * ratio) as usize;
                assert_eq!(
                    got,
                    reference(text, max, overlap),
                    "max {max} ratio {ratio}"
                );
            }
        }
    }
}
