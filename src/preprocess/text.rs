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

    let max_chars = cfg.text_chunk_chars.max(200);
    let overlap_ratio = cfg.text_overlap_ratio.clamp(0.0, 0.4);
    let overlap_chars = ((max_chars as f32) * overlap_ratio) as usize;

    // Only one chunk's worth of `(byte, char)` pairs is held at a time: a pair per
    // character of the whole text is 16 bytes a character, several times the input.
    let mut window: Vec<(usize, char)> = Vec::with_capacity(max_chars + 1);
    let mut chunks = Vec::new();
    let mut start_char = 0usize;
    let mut byte_start = 0usize;
    let mut chunk_id = 0usize;

    loop {
        window.clear();
        window.extend(
            text[byte_start..]
                .char_indices()
                .take(max_chars + 1)
                .map(|(i, c)| (byte_start + i, c)),
        );
        // More than `max_chars` characters left: this chunk does not reach the end.
        let more = window.len() > max_chars;
        let mut end_rel = window.len().min(max_chars);

        // Prefer breaking at paragraph or sentence boundary if not at end of text
        if more {
            let search_floor = max_chars * 2 / 3;
            let mut best_break = None;
            for idx in (search_floor..end_rel).rev() {
                let c = window[idx].1;
                if c == '\n' || c == '.' || c == '!' || c == '?' || c == '。' {
                    best_break = Some(idx + 1);
                    break;
                }
            }
            if let Some(b) = best_break {
                end_rel = b;
            }
        }

        let end_char = start_char + end_rel;
        let byte_end = if more { window[end_rel].0 } else { text.len() };

        let slice = &text[byte_start..byte_end];
        chunks.push(MultimodalChunk {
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
        });

        chunk_id += 1;
        if !more {
            break;
        }
        let next_start = end_char.saturating_sub(overlap_chars);
        let next_start = if next_start <= start_char {
            end_char
        } else {
            next_start
        };
        byte_start = window[next_start - start_char].0;
        start_char = next_start;
    }

    Ok(PreprocessedInput {
        modality: Modality::Text,
        detected_mime,
        duration_ms: None,
        chunks,
    })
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
