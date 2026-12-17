//! The text encoding of a file, chosen once for every reader of the engine.
//!
//! A forced encoding (`--encoding`, `options.encoding`) wins, then a byte order mark,
//! then UTF-16 told by its NUL bytes, then valid UTF-8, then a declared charset (the
//! content type's `charset=`, an HTML `<meta charset>` or `http-equiv` in the first
//! 1024 bytes, an XML declaration's `encoding`). Anything else is decoded with every
//! candidate in [`CANDIDATES`] and each reading is scored for plausibility (see
//! [`score`]): the most plausible one wins. Taking the first encoding that decodes
//! without an error, as the engine did before, reads Cyrillic, Greek or Latin-2 text as
//! Korean, because CP949 accepts almost any pair of high bytes.
//!
//! [`Decision`] says what was chosen and how, and when the runner-up scored close
//! ([`AMBIGUOUS_MARGIN`]) it carries the `ambiguous_encoding` warning a result shows.

mod lists;
mod score;

use std::borrow::Cow;

pub use encoding_rs::{self, Encoding};
use tracing::{debug, info, warn};

/// The winner of a detection must beat the runner-up, a candidate that reads the same
/// bytes as different text, by this much or the result carries an `ambiguous_encoding`
/// warning. One plausible letter is worth about 0.5.
pub const AMBIGUOUS_MARGIN: f32 = 1.0;

/// Bytes of a large input scored to pick its encoding: lines with a non-ASCII byte, up to
/// this many. The chosen encoding then decodes the whole input.
const SAMPLE_BYTES: usize = 64 * 1024;

/// Legacy encodings tried on text that is not UTF-8, in order of preference when two
/// read it equally well. ISO-8859-1, -9, -7, -8 and TIS-620 are read by their Windows
/// supersets (1252, 1254, 1253, 1255, 874), as browsers do.
pub const CANDIDATES: [&Encoding; 18] = [
    encoding_rs::WINDOWS_1252,
    encoding_rs::EUC_KR,
    encoding_rs::SHIFT_JIS,
    encoding_rs::GBK,
    encoding_rs::BIG5,
    encoding_rs::EUC_JP,
    encoding_rs::WINDOWS_1251,
    encoding_rs::KOI8_R,
    encoding_rs::KOI8_U,
    encoding_rs::WINDOWS_1250,
    encoding_rs::WINDOWS_1253,
    encoding_rs::WINDOWS_1254,
    encoding_rs::WINDOWS_1255,
    encoding_rs::WINDOWS_1256,
    encoding_rs::WINDOWS_874,
    encoding_rs::WINDOWS_1257,
    encoding_rs::WINDOWS_1258,
    encoding_rs::ISO_8859_2,
];

/// How the encoding of an input was chosen.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Method {
    /// A byte order mark.
    Bom,
    /// The content type's `charset`, an HTML `<meta>` or an XML declaration.
    Declared,
    /// The caller named it (`--encoding`, `options.encoding`).
    Override,
    /// Scored against the other candidates (or UTF-16 told by its NUL bytes).
    Detected,
}

impl Method {
    pub fn as_str(self) -> &'static str {
        match self {
            Method::Bom => "bom",
            Method::Declared => "declared",
            Method::Override => "override",
            Method::Detected => "detected",
        }
    }
}

/// The encoding a non-UTF-8 input was read with.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Decision {
    pub encoding: &'static Encoding,
    pub method: Method,
    /// Detected only: the best other candidate that reads the bytes as different text.
    pub runner_up: Option<&'static Encoding>,
    /// Detected only: the winner's score minus the runner-up's (infinite without one).
    pub margin: f32,
}

impl Decision {
    fn new(encoding: &'static Encoding, method: Method) -> Self {
        Decision {
            encoding,
            method,
            runner_up: None,
            margin: f32::INFINITY,
        }
    }

    /// The WHATWG name of the encoding (`windows-1251`, `Shift_JIS`).
    pub fn name(&self) -> &'static str {
        self.encoding.name()
    }

    /// True when a detection's runner-up scored within [`AMBIGUOUS_MARGIN`].
    pub fn is_ambiguous(&self) -> bool {
        self.method == Method::Detected
            && self.runner_up.is_some()
            && self.margin < AMBIGUOUS_MARGIN
    }

    /// The `ambiguous_encoding` warning of an ambiguous detection, naming both encodings
    /// and how to force the other one.
    pub fn warning(&self, file: Option<&str>) -> Option<String> {
        let other = self.runner_up.filter(|_| self.is_ambiguous())?;
        let what = file.map_or_else(|| "the input".to_string(), |f| f.to_string());
        Some(format!(
            "ambiguous_encoding: {what} was read as {} but {} reads it almost as well; if names look garbled, run again with --encoding {} (HTTP options.encoding)",
            self.encoding.name(),
            other.name(),
            other.name()
        ))
    }
}

/// Text and, for input that was not UTF-8, the encoding it was read with.
#[derive(Debug, Clone)]
pub struct Decoded<'a> {
    pub text: Cow<'a, str>,
    pub decision: Option<Decision>,
}

/// An encoding by its label: every WHATWG label (`windows-1251`, `latin1`, `sjis`,
/// `tis-620`) plus the code page names exports use (`cp949`, `cp932`, `cp950`,
/// `cp874`, `uhc`). `None` for an unknown label and for `replacement`-only ones.
pub fn label(raw: &str) -> Option<&'static Encoding> {
    let l = raw
        .trim()
        .trim_matches(|c| c == '"' || c == '\'')
        .to_ascii_lowercase();
    let l = match l.as_str() {
        "cp949" | "ms949" | "uhc" | "cp-949" => "euc-kr",
        "cp932" | "windows-932" | "cp-932" => "shift_jis",
        "cp950" | "ms950" | "windows-950" => "big5",
        "cp874" | "tis620" | "iso-8859-11" | "iso8859-11" => "windows-874",
        "eucjp" | "euc_jp" => "euc-jp",
        "euckr" | "euc_kr" => "euc-kr",
        "latin-1" | "iso8859_1" => "latin1",
        other => other,
    };
    Encoding::for_label(l.as_bytes()).filter(|e| *e != encoding_rs::REPLACEMENT)
}

/// The `charset` parameter of a content type (`text/csv; charset=windows-1251`).
pub fn charset_param(content_type: &str) -> Option<&str> {
    content_type.split(';').skip(1).find_map(|p| {
        let (k, v) = p.split_once('=')?;
        k.trim()
            .eq_ignore_ascii_case("charset")
            .then(|| v.trim().trim_matches('"'))
    })
}

/// The encoding a markup file declares in its first 1024 bytes: an XML declaration's
/// `encoding="..."`, or an HTML `<meta charset=...>` / `<meta http-equiv="Content-Type"
/// content="...; charset=...">`. A declared UTF-16 is ignored, as browsers do, since
/// the bytes that declare it are ASCII.
pub fn declared_in_markup(data: &[u8]) -> Option<&'static Encoding> {
    let head = data[..data.len().min(1024)].to_ascii_lowercase();
    let start = head.iter().position(|b| !b.is_ascii_whitespace())?;
    let found = if head[start..].starts_with(b"<?xml") {
        let decl = &head[start..];
        let end = find(decl, b"?>").unwrap_or(decl.len());
        attr_value(&decl[..end], b"encoding")
    } else {
        let mut at = 0;
        let mut value = None;
        while let Some(i) = find(&head[at..], b"<meta") {
            let tag = &head[at + i..];
            let end = tag.iter().position(|&b| b == b'>').unwrap_or(tag.len());
            if let Some(v) = attr_value(&tag[..end], b"charset") {
                value = Some(v);
                break;
            }
            at += i + 5;
        }
        value
    }?;
    let enc = label(std::str::from_utf8(found).ok()?)?;
    (enc != encoding_rs::UTF_16LE && enc != encoding_rs::UTF_16BE).then_some(enc)
}

fn find(hay: &[u8], needle: &[u8]) -> Option<usize> {
    hay.windows(needle.len()).position(|w| w == needle)
}

/// The value after `name` `=` in a tag, quoted or not; for `charset` also inside a
/// `content="text/html; charset=x"` value.
fn attr_value<'a>(tag: &'a [u8], name: &[u8]) -> Option<&'a [u8]> {
    let i = find(tag, name)?;
    let rest = &tag[i + name.len()..];
    let rest = &rest[rest.iter().position(|b| !b.is_ascii_whitespace())?..];
    let rest = rest.strip_prefix(b"=")?;
    let rest = &rest[rest.iter().position(|b| !b.is_ascii_whitespace())?..];
    let (rest, quote) = match rest.first() {
        Some(&q @ (b'"' | b'\'')) => (&rest[1..], Some(q)),
        _ => (rest, None),
    };
    let end = rest
        .iter()
        .position(|&b| {
            Some(b) == quote
                || b.is_ascii_whitespace()
                || matches!(b, b';' | b'>' | b'"' | b'\'' | b'/' | b'?')
        })
        .unwrap_or(rest.len());
    (end > 0).then(|| &rest[..end])
}

/// Text bytes as a string with the encoding they were read in (see the crate docs for
/// the order). `forced` decodes with that encoding whatever the bytes say, replacing
/// what it cannot read. `None` when the input is NUL-laden but not UTF-16.
pub fn decode<'a>(
    data: &'a [u8],
    forced: Option<&'static Encoding>,
    declared: Option<&'static Encoding>,
) -> Option<Decoded<'a>> {
    if let Some(enc) = forced {
        let (text, had_errors) = enc.decode_with_bom_removal(data);
        if had_errors {
            warn!(
                encoding = enc.name(),
                bytes = data.len(),
                "forced encoding met bytes it cannot read; they became U+FFFD"
            );
        }
        info!(
            encoding = enc.name(),
            method = "override",
            bytes = data.len(),
            "text encoding chosen"
        );
        let decision = (enc != encoding_rs::UTF_8).then(|| Decision::new(enc, Method::Override));
        return Some(Decoded { text, decision });
    }
    if let Some((enc, bom)) = Encoding::for_bom(data) {
        let body = &data[bom..];
        if enc == encoding_rs::UTF_8 {
            return std::str::from_utf8(body).ok().map(|s| Decoded {
                text: Cow::Borrowed(s),
                decision: None,
            });
        }
        let text = enc.decode_without_bom_handling_and_without_replacement(body)?;
        info!(
            encoding = enc.name(),
            method = "bom",
            bytes = data.len(),
            "text encoding chosen"
        );
        return Some(Decoded {
            text: Cow::Owned(text.into_owned()),
            decision: Some(Decision::new(enc, Method::Bom)),
        });
    }
    if data.contains(&0) {
        // NUL bytes only occur in text as UTF-16 without a BOM: decode it with the
        // declared charset, or with the byte order its NUL pattern points to.
        let named = declared.filter(|e| *e == encoding_rs::UTF_16LE || *e == encoding_rs::UTF_16BE);
        let enc = named.or_else(|| utf16_by_nuls(data))?;
        let text = enc.decode_without_bom_handling_and_without_replacement(data)?;
        let method = if named.is_some() {
            Method::Declared
        } else {
            Method::Detected
        };
        info!(
            encoding = enc.name(),
            method = method.as_str(),
            bytes = data.len(),
            "text encoding chosen (BOM-less UTF-16)"
        );
        return Some(Decoded {
            text: Cow::Owned(text.into_owned()),
            decision: Some(Decision::new(enc, method)),
        });
    }
    if let Ok(s) = std::str::from_utf8(data) {
        return Some(Decoded {
            text: Cow::Borrowed(s),
            decision: None,
        });
    }
    let declared = declared
        .filter(|e| *e != encoding_rs::UTF_16LE && *e != encoding_rs::UTF_16BE)
        .or_else(|| declared_in_markup(data));
    if let Some(enc) = declared {
        match enc.decode_without_bom_handling_and_without_replacement(data) {
            Some(text) if enc != encoding_rs::UTF_8 => {
                info!(
                    encoding = enc.name(),
                    method = "declared",
                    bytes = data.len(),
                    "text encoding chosen"
                );
                return Some(Decoded {
                    text: Cow::Owned(text.into_owned()),
                    decision: Some(Decision::new(enc, Method::Declared)),
                });
            }
            _ => warn!(
                encoding = enc.name(),
                bytes = data.len(),
                "declared charset does not read the bytes; detecting the encoding"
            ),
        }
    }
    let (text, decision) = detect_and_decode(data)?;
    Some(Decoded {
        text: Cow::Owned(text),
        decision: Some(decision),
    })
}

/// The best candidate of [`CANDIDATES`] for non-UTF-8 bytes, and its reading of them.
/// Large inputs are scored on a sample of their non-ASCII lines; when the winner then
/// fails on the whole input, the whole input is scored.
pub fn detect_and_decode(data: &[u8]) -> Option<(String, Decision)> {
    let sample = sample(data);
    let ranked = rank(&sample);
    let full = |d: Decision| {
        d.encoding
            .decode_without_bom_handling_and_without_replacement(data)
            .map(|t| (t.into_owned(), d))
    };
    let out = match ranked {
        Some(d) if sample.len() == data.len() => full(d),
        Some(d) => full(d).or_else(|| rank(data).and_then(full)),
        None => None,
    }?;
    let d = out.1;
    info!(
        encoding = d.name(),
        method = "detected",
        runner_up = d.runner_up.map(|e| e.name()).unwrap_or(""),
        margin = if d.margin.is_finite() { d.margin } else { -1.0 },
        ambiguous = d.is_ambiguous(),
        bytes = data.len(),
        sample_bytes = sample.len(),
        "text encoding chosen"
    );
    Some(out)
}

/// Text in an encoding nobody declared (ID3 Latin-1 frames, RIFF INFO, PNG tEXt): UTF-8
/// when it is valid UTF-8, else the most plausible legacy encoding, else Windows-1252.
pub fn decode_legacy(b: &[u8]) -> String {
    if let Ok(s) = std::str::from_utf8(b) {
        return s.to_string();
    }
    match detect_and_decode(b) {
        Some((s, _)) => s,
        None => encoding_rs::WINDOWS_1252
            .decode_without_bom_handling(b)
            .0
            .into_owned(),
    }
}

/// The lines of `data` that hold a non-ASCII byte, up to [`SAMPLE_BYTES`]; all of
/// `data` when it is small.
fn sample(data: &[u8]) -> Cow<'_, [u8]> {
    if data.len() <= SAMPLE_BYTES {
        return Cow::Borrowed(data);
    }
    let mut out = Vec::with_capacity(SAMPLE_BYTES + 256);
    for line in data.split(|&b| b == b'\n') {
        if line.iter().any(|b| !b.is_ascii()) {
            out.extend_from_slice(line);
            out.push(b'\n');
            if out.len() >= SAMPLE_BYTES {
                break;
            }
        }
    }
    Cow::Owned(out)
}

/// Every candidate that decodes `bytes` without an error, scored; readings identical to
/// an earlier candidate's are skipped, so the runner-up always reads other text.
fn rank(bytes: &[u8]) -> Option<Decision> {
    let mut seen: Vec<(u64, f32, &'static Encoding)> = Vec::with_capacity(CANDIDATES.len());
    for enc in CANDIDATES {
        let Some(text) = enc.decode_without_bom_handling_and_without_replacement(bytes) else {
            continue;
        };
        let h = hash(&text);
        if seen.iter().any(|(x, _, _)| *x == h) {
            continue;
        }
        let s = score::score(&text, score::Lang::of(enc), score::prior(enc));
        debug!(
            encoding = enc.name(),
            score = s,
            "encoding candidate scored"
        );
        seen.push((h, s, enc));
    }
    // Stable: on equal scores the earlier candidate wins.
    let mut best: Option<usize> = None;
    for (i, c) in seen.iter().enumerate() {
        if best.is_none_or(|b| c.1 > seen[b].1) {
            best = Some(i);
        }
    }
    let b = best?;
    let runner = seen
        .iter()
        .enumerate()
        .filter(|(i, _)| *i != b)
        .max_by(|x, y| x.1 .1.total_cmp(&y.1 .1).then(y.0.cmp(&x.0)))
        .map(|(_, c)| *c);
    Some(Decision {
        encoding: seen[b].2,
        method: Method::Detected,
        runner_up: runner.map(|r| r.2),
        margin: runner.map_or(f32::INFINITY, |r| seen[b].1 - r.1),
    })
}

fn hash(s: &str) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    s.hash(&mut h);
    h.finish()
}

/// UTF-16 byte order of BOM-less input, chosen by decoding both orders. Each order must
/// read as text ([`score::is_texty`] for at least 97% of its characters), and the one
/// whose characters are more often ASCII, Hangul or kana wins: the wrong order turns
/// ASCII punctuation and line breaks into `U+xx00` and Hangul into scattered code
/// points. NUL parity alone cannot decide, since Korean text full of `대` (U+B300) or
/// `가` (U+AC00) puts as many NULs in the high byte as its commas put in the low byte.
fn utf16_by_nuls(data: &[u8]) -> Option<&'static Encoding> {
    if data.len() < 4 || !data.len().is_multiple_of(2) {
        return None;
    }
    let (mut even, mut odd) = (0usize, 0usize);
    for (i, b) in data.iter().enumerate() {
        if *b == 0 {
            if i % 2 == 0 {
                even += 1
            } else {
                odd += 1
            }
        }
    }
    let mut best: Option<(usize, bool, &'static Encoding)> = None;
    for (enc, parity) in [
        (encoding_rs::UTF_16LE, odd >= even),
        (encoding_rs::UTF_16BE, even > odd),
    ] {
        let Some(text) = enc.decode_without_bom_handling_and_without_replacement(data) else {
            continue;
        };
        let (mut total, mut plausible, mut common) = (0usize, 0usize, 0usize);
        for c in text.chars() {
            total += 1;
            plausible += usize::from(score::is_texty(c));
            common += usize::from(
                c.is_ascii()
                    || matches!(c as u32, 0xac00..=0xd7a3 | 0x1100..=0x11ff | 0x3040..=0x30ff),
            );
        }
        if plausible * 100 < total.max(1) * 97 {
            debug!(
                encoding = enc.name(),
                plausible, total, even, odd, "NUL pattern looked like UTF-16 but text did not"
            );
            continue;
        }
        if best.is_none_or(|(c, p, _)| (common, parity) > (c, p)) {
            best = Some((common, parity, enc));
        }
    }
    best.map(|(_, _, enc)| enc)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn enc(e: &'static Encoding, s: &str) -> Vec<u8> {
        let (b, _, bad) = e.encode(s);
        assert!(!bad, "{} cannot encode {s}", e.name());
        b.into_owned()
    }

    fn detected(e: &'static Encoding, s: &str) -> (String, Decision) {
        let bytes = enc(e, s);
        let d = decode(&bytes, None, None).unwrap();
        (d.text.into_owned(), d.decision.unwrap())
    }

    #[test]
    fn labels_include_code_page_names() {
        assert_eq!(label("CP949"), Some(encoding_rs::EUC_KR));
        assert_eq!(label("cp1251"), Some(encoding_rs::WINDOWS_1251));
        assert_eq!(label(" 'tis-620' "), Some(encoding_rs::WINDOWS_874));
        assert_eq!(label("iso-8859-1"), Some(encoding_rs::WINDOWS_1252));
        assert_eq!(label("klingon"), None);
        assert_eq!(label("iso-2022-kr"), None);
    }

    #[test]
    fn markup_declarations_are_read() {
        let html = b"<!doctype html><html><head><meta charset=\"windows-1251\"><title>";
        assert_eq!(declared_in_markup(html), Some(encoding_rs::WINDOWS_1251));
        let html =
            b"<html><head><META HTTP-EQUIV='Content-Type' CONTENT='text/html; charset=koi8-r'>";
        assert_eq!(declared_in_markup(html), Some(encoding_rs::KOI8_R));
        let xml = b"<?xml version=\"1.0\" encoding='GB2312'?><a/>";
        assert_eq!(declared_in_markup(xml), Some(encoding_rs::GBK));
        assert_eq!(declared_in_markup(b"id,name\n1,<meta>\n"), None);
        assert_eq!(
            declared_in_markup(b"<?xml version=\"1.0\" encoding=\"UTF-16\"?>"),
            None
        );
    }

    #[test]
    fn russian_reads_as_cyrillic_not_korean() {
        let (t, d) = detected(encoding_rs::WINDOWS_1251, "Иван Петров,Москва\n");
        assert_eq!(t, "Иван Петров,Москва\n");
        assert_eq!(d.name(), "windows-1251");
        let (t, _) = detected(encoding_rs::KOI8_R, "Иван Петров,Москва\n");
        assert_eq!(t, "Иван Петров,Москва\n");
    }

    #[test]
    fn short_media_tags_read_in_their_own_script() {
        for (e, tag) in [
            (encoding_rs::EUC_KR, "아이유"),
            (encoding_rs::EUC_KR, "좋은 날"),
            (encoding_rs::SHIFT_JIS, "宇多田ヒカル"),
            (encoding_rs::BIG5, "周杰倫"),
            (encoding_rs::GBK, "王菲"),
            (encoding_rs::GBK, "刘德华"),
            (encoding_rs::WINDOWS_874, "เบิร์ด ธงไชย"),
            (encoding_rs::WINDOWS_1251, "Земфира"),
        ] {
            assert_eq!(decode_legacy(&enc(e, tag)), tag, "{}", e.name());
        }
    }

    #[test]
    fn media_tags_stay_western() {
        assert_eq!(decode_legacy(b"Beyonc\xe9 Knowles"), "Beyoncé Knowles");
        assert_eq!(decode_legacy("plain".as_bytes()), "plain");
    }
}
