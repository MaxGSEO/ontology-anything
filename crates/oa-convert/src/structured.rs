//! Structured text inputs whose facts are read without a model: source code, Jupyter
//! notebooks, chat exports (Slack, Discord, KakaoTalk, WhatsApp), iCalendar, vCard,
//! GeoJSON, GPX, subtitles (SRT, WebVTT, SBV) and logs (access, syslog, logfmt). [`sniff_text`] tells them apart by content (code by its MIME type
//! or extension), and [`extract`] reads one into a [`Graph`].

use tracing::{debug, info};

use crate::graph::Graph;
use crate::{Locator, Segment};

/// Programming languages the code reader understands.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Lang {
    Python,
    JavaScript,
    TypeScript,
    Rust,
    Go,
    Java,
    C,
    Cpp,
    CSharp,
    Kotlin,
    Swift,
}

impl Lang {
    pub fn name(self) -> &'static str {
        match self {
            Lang::Python => "python",
            Lang::JavaScript => "javascript",
            Lang::TypeScript => "typescript",
            Lang::Rust => "rust",
            Lang::Go => "go",
            Lang::Java => "java",
            Lang::C => "c",
            Lang::Cpp => "cpp",
            Lang::CSharp => "csharp",
            Lang::Kotlin => "kotlin",
            Lang::Swift => "swift",
        }
    }

    /// From a notebook kernel or language name (`python3`, `typescript`, `rust`).
    pub fn from_name(s: &str) -> Option<Lang> {
        let s = s.to_ascii_lowercase();
        Some(match s.as_str() {
            _ if s.starts_with("python") => Lang::Python,
            "javascript" | "js" | "node" | "nodejs" => Lang::JavaScript,
            "typescript" | "ts" | "deno" => Lang::TypeScript,
            "rust" => Lang::Rust,
            "go" | "golang" => Lang::Go,
            "java" => Lang::Java,
            "c" => Lang::C,
            "c++" | "cpp" | "cxx" => Lang::Cpp,
            "c#" | "csharp" | "cs" => Lang::CSharp,
            "kotlin" | "kt" => Lang::Kotlin,
            "swift" => Lang::Swift,
            _ => return None,
        })
    }
}

/// A structured input kind.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Kind {
    Code(Lang),
    Sql,
    Ipynb,
    Ics,
    Vcard,
    GeoJson,
    Gpx,
    Kml,
    Slack,
    Discord,
    Telegram,
    KakaoTalk,
    WhatsApp,
    Mbox,
    Feed,
    BibTex,
    /// SubRip, WebVTT or YouTube SBV subtitles and meeting transcripts.
    Subtitle,
    /// Apache/nginx access logs, syslog (RFC 3164, RFC 5424) and logfmt, known by content.
    Log,
}

/// The MIME type of a text found to be a log file. `.log` itself is plain text: only a
/// file whose lines follow a log grammar is read as a log.
pub const LOG_MIME: &str = "text/x-log";

/// File extensions of each kind, with the MIME type the engine uses for it.
pub const EXTENSIONS: &[(&str, &str)] = &[
    ("py", "text/x-python"),
    ("pyi", "text/x-python"),
    ("js", "text/javascript"),
    ("mjs", "text/javascript"),
    ("cjs", "text/javascript"),
    ("jsx", "text/javascript"),
    ("ts", "text/x-typescript"),
    ("tsx", "text/x-typescript"),
    ("mts", "text/x-typescript"),
    ("cts", "text/x-typescript"),
    ("rs", "text/x-rust"),
    ("go", "text/x-go"),
    ("java", "text/x-java"),
    ("c", "text/x-c"),
    ("h", "text/x-c"),
    ("cpp", "text/x-c++"),
    ("cc", "text/x-c++"),
    ("cxx", "text/x-c++"),
    ("hpp", "text/x-c++"),
    ("hh", "text/x-c++"),
    ("cs", "text/x-csharp"),
    ("kt", "text/x-kotlin"),
    ("kts", "text/x-kotlin"),
    ("swift", "text/x-swift"),
    ("sql", "application/sql"),
    ("ipynb", "application/x-ipynb+json"),
    ("ics", "text/calendar"),
    ("ical", "text/calendar"),
    ("vcf", "text/vcard"),
    ("vcard", "text/vcard"),
    ("geojson", "application/geo+json"),
    ("gpx", "application/gpx+xml"),
    ("kml", "application/vnd.google-earth.kml+xml"),
    ("mbox", "application/mbox"),
    ("rss", "application/rss+xml"),
    ("atom", "application/atom+xml"),
    ("bib", "application/x-bibtex"),
    ("vtt", "text/vtt"),
    ("srt", "application/x-subrip"),
    ("sbv", "text/x-sbv"),
];

impl Kind {
    pub fn mime(self) -> &'static str {
        match self {
            Kind::Code(Lang::Python) => "text/x-python",
            Kind::Code(Lang::JavaScript) => "text/javascript",
            Kind::Code(Lang::TypeScript) => "text/x-typescript",
            Kind::Code(Lang::Rust) => "text/x-rust",
            Kind::Code(Lang::Go) => "text/x-go",
            Kind::Code(Lang::Java) => "text/x-java",
            Kind::Code(Lang::C) => "text/x-c",
            Kind::Code(Lang::Cpp) => "text/x-c++",
            Kind::Code(Lang::CSharp) => "text/x-csharp",
            Kind::Code(Lang::Kotlin) => "text/x-kotlin",
            Kind::Code(Lang::Swift) => "text/x-swift",
            Kind::Sql => "application/sql",
            Kind::Ipynb => "application/x-ipynb+json",
            Kind::Ics => "text/calendar",
            Kind::Vcard => "text/vcard",
            Kind::GeoJson => "application/geo+json",
            Kind::Gpx => "application/gpx+xml",
            Kind::Kml => "application/vnd.google-earth.kml+xml",
            Kind::Slack => "application/x-slack-export+json",
            Kind::Discord => "application/x-discord-export+json",
            Kind::Telegram => "application/x-telegram-export+json",
            Kind::KakaoTalk => "text/x-kakaotalk",
            Kind::WhatsApp => "text/x-whatsapp",
            Kind::Mbox => "application/mbox",
            Kind::Feed => "application/rss+xml",
            Kind::BibTex => "application/x-bibtex",
            Kind::Subtitle => "text/vtt",
            Kind::Log => LOG_MIME,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Kind::Code(l) => l.name(),
            Kind::Sql => "sql",
            Kind::Ipynb => "ipynb",
            Kind::Ics => "ics",
            Kind::Vcard => "vcard",
            Kind::GeoJson => "geojson",
            Kind::Gpx => "gpx",
            Kind::Kml => "kml",
            Kind::Slack => "slack",
            Kind::Discord => "discord",
            Kind::Telegram => "telegram",
            Kind::KakaoTalk => "kakaotalk",
            Kind::WhatsApp => "whatsapp",
            Kind::Mbox => "mbox",
            Kind::Feed => "feed",
            Kind::BibTex => "bibtex",
            Kind::Subtitle => "subtitle",
            Kind::Log => "log",
        }
    }

    pub fn from_mime(mime: &str) -> Option<Kind> {
        let base = mime
            .split(';')
            .next()
            .unwrap_or("")
            .trim()
            .to_ascii_lowercase();
        Some(match base.as_str() {
            "text/x-python" | "text/x-script.python" | "application/x-python" => {
                Kind::Code(Lang::Python)
            }
            "text/javascript" | "application/javascript" | "application/x-javascript" => {
                Kind::Code(Lang::JavaScript)
            }
            "text/x-typescript" | "application/typescript" | "application/x-typescript" => {
                Kind::Code(Lang::TypeScript)
            }
            "text/x-rust" | "text/rust" => Kind::Code(Lang::Rust),
            "text/x-go" => Kind::Code(Lang::Go),
            "text/x-java" | "text/x-java-source" => Kind::Code(Lang::Java),
            "text/x-c" | "text/x-csrc" | "text/x-chdr" => Kind::Code(Lang::C),
            "text/x-c++" | "text/x-c++src" | "text/x-c++hdr" => Kind::Code(Lang::Cpp),
            "text/x-csharp" | "text/x-c#" => Kind::Code(Lang::CSharp),
            "text/x-kotlin" => Kind::Code(Lang::Kotlin),
            "text/x-swift" => Kind::Code(Lang::Swift),
            "application/sql" | "text/x-sql" => Kind::Sql,
            "application/x-ipynb+json" => Kind::Ipynb,
            "text/calendar" => Kind::Ics,
            "text/vcard" | "text/x-vcard" | "text/directory" => Kind::Vcard,
            "application/geo+json" | "application/vnd.geo+json" => Kind::GeoJson,
            "application/gpx+xml" => Kind::Gpx,
            "application/vnd.google-earth.kml+xml" => Kind::Kml,
            "application/x-slack-export+json" => Kind::Slack,
            "application/x-discord-export+json" => Kind::Discord,
            "application/x-telegram-export+json" => Kind::Telegram,
            "text/x-kakaotalk" => Kind::KakaoTalk,
            "text/x-whatsapp" => Kind::WhatsApp,
            "application/mbox" => Kind::Mbox,
            "application/rss+xml" | "application/atom+xml" => Kind::Feed,
            "application/x-bibtex" | "text/x-bibtex" => Kind::BibTex,
            "text/vtt"
            | "application/x-subrip"
            | "text/x-subrip"
            | "application/x-srt"
            | "text/srt"
            | "text/x-sbv" => Kind::Subtitle,
            LOG_MIME => Kind::Log,
            _ => return None,
        })
    }

    pub fn from_extension(ext: &str) -> Option<Kind> {
        let ext = ext.trim_start_matches('.');
        EXTENSIONS
            .iter()
            .find(|(e, _)| e.eq_ignore_ascii_case(ext))
            .and_then(|(_, m)| Kind::from_mime(m))
    }
}

/// The kind of a decoded text input, from its claimed MIME type and its content. Code is
/// known only by its MIME type; the others are sniffed (a Slack export claimed as plain
/// JSON is still a Slack export). `None` keeps the input on the normal text path.
pub fn sniff_text(text: &str, claimed: Option<&str>) -> Option<Kind> {
    let claimed_base = claimed.map(|c| {
        c.split(';')
            .next()
            .unwrap_or("")
            .trim()
            .to_ascii_lowercase()
    });
    if let Some(k) = claimed_base.as_deref().and_then(Kind::from_mime) {
        return Some(k);
    }
    let c = claimed_base.as_deref().unwrap_or("");
    let head = text.trim_start_matches('\u{feff}').trim_start();
    // KakaoTalk macOS exports arrive as `.csv` (`Date,User,Message`); sniff them before
    // skipping CSV so they go to the chat reader automatically.
    if c.contains("csv") && crate::chat::is_kakao_csv(head) {
        return Some(Kind::KakaoTalk);
    }
    // Tables and markup keep their own readers.
    if c.contains("csv")
        || c.contains("tab-separated")
        || c.contains("yaml")
        || c.contains("html")
        || c.contains("markdown")
        || c.contains("ndjson")
    {
        return None;
    }
    let plain = c.is_empty() || c == "text/plain";
    let kind = if (plain || starts_with_ci(head, "WEBVTT")) && crate::subtitle::sniff(head) {
        Some(Kind::Subtitle)
    } else if head.starts_with('{') || head.starts_with('[') {
        crate::chat::sniff_json(head)
            .or_else(|| crate::geo::sniff_geojson(head).then_some(Kind::GeoJson))
            .or_else(|| crate::notebook::sniff(head).then_some(Kind::Ipynb))
            // An iOS WhatsApp export starts with `[date, time]`.
            .or_else(|| plain.then(|| crate::chat::sniff_text(head)).flatten())
    } else if starts_with_ci(head, "BEGIN:VCALENDAR") {
        Some(Kind::Ics)
    } else if starts_with_ci(head, "BEGIN:VCARD") {
        Some(Kind::Vcard)
    } else if head.starts_with('<') {
        if crate::geo::sniff_gpx(head) {
            Some(Kind::Gpx)
        } else if crate::geo::sniff_kml(head) {
            Some(Kind::Kml)
        } else if crate::feed::sniff_feed(head) {
            Some(Kind::Feed)
        } else if plain && crate::log::sniff(head) {
            // `<34>1 2003-10-11T22:14:15Z host app ...` (RFC 5424) or `<13>Oct 10 ...`.
            Some(Kind::Log)
        } else {
            None
        }
    } else if plain {
        if crate::mbox::sniff_mbox(head) {
            Some(Kind::Mbox)
        } else if crate::bibtex::sniff_bibtex(head) {
            Some(Kind::BibTex)
        } else {
            crate::chat::sniff_text(head).or_else(|| crate::log::sniff(head).then_some(Kind::Log))
        }
    } else {
        None
    };
    if let Some(k) = kind {
        debug!(kind = k.name(), claimed = c, "structured input sniffed");
    }
    kind
}

/// The first `max` bytes of `head` at most, cut back to a character boundary: a sniffer
/// that slices at a fixed byte count panics when a multi-byte character sits across it.
pub(crate) fn head_probe(head: &str, max: usize) -> &str {
    let mut end = head.len().min(max);
    while !head.is_char_boundary(end) {
        end -= 1;
    }
    &head[..end]
}

fn starts_with_ci(s: &str, prefix: &str) -> bool {
    s.get(..prefix.len())
        .is_some_and(|h| h.eq_ignore_ascii_case(prefix))
}

/// A structured input read: its facts, plus prose for a model (notebook Markdown cells).
#[derive(Debug, Clone, Default)]
pub struct Extracted {
    pub graph: Graph,
    pub prose: Vec<Segment>,
    pub title: Option<String>,
}

/// Reads a structured input. `file` names it in every locator (the archive path or the
/// uploaded file name) and names its module, when known.
pub fn extract(text: &str, kind: Kind, file: Option<&str>) -> crate::Result<Extracted> {
    let started = std::time::Instant::now();
    let text = text.trim_start_matches('\u{feff}');
    let mut out = match kind {
        Kind::Code(lang) => {
            let mut g = Graph::default();
            crate::code::parse_into(&mut g, text, lang, file, &|l| Locator {
                line: Some(l),
                ..Locator::default()
            });
            Extracted {
                graph: g,
                ..Extracted::default()
            }
        }
        Kind::Sql => crate::sql_dump::extract(text, file)?,
        Kind::Ipynb => crate::notebook::convert(text, file)?,
        Kind::Ics => crate::pim::ics(text)?,
        Kind::Vcard => crate::pim::vcard(text)?,
        Kind::GeoJson => crate::geo::geojson(text, file)?,
        Kind::Gpx => crate::geo::gpx(text, file)?,
        Kind::Kml => crate::geo::kml(text, file)?,
        Kind::Slack => crate::chat::slack(text, file)?,
        Kind::Discord => crate::chat::discord(text, file)?,
        Kind::Telegram => crate::chat::telegram(text, file)?,
        Kind::KakaoTalk => crate::chat::kakaotalk(text, file)?,
        Kind::WhatsApp => crate::chat::whatsapp(text, file)?,
        Kind::Mbox => crate::mbox::convert(text)?,
        Kind::Feed => crate::feed::convert(text, file)?,
        Kind::BibTex => crate::bibtex::convert(text)?,
        Kind::Subtitle => crate::subtitle::convert(text, file)?,
        Kind::Log => crate::log::convert(text, file)?,
    };
    if let Some(f) = file.filter(|f| !f.is_empty()) {
        out.graph.set_file(f);
        for s in &mut out.prose {
            if s.locator.file.is_none() {
                s.locator.file = Some(f.to_string());
            }
        }
    }
    if out.graph.is_empty() && out.prose.is_empty() {
        return Err(crate::Error::Empty(kind.name()));
    }
    info!(
        kind = kind.name(),
        nodes = out.graph.nodes.len(),
        edges = out.graph.edges.len(),
        prose = out.prose.len(),
        warnings = out.graph.warnings.len(),
        elapsed_ms = started.elapsed().as_millis() as u64,
        "structured input read"
    );
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A French note that opens like JSON or markup, with a two-byte letter across each
    /// byte count a sniffer probes (1024, 2048, 4096, 8192).
    #[test]
    fn a_multibyte_letter_across_a_probe_limit_is_not_a_panic() {
        for open in ["[", "{", "<"] {
            // `open` is one byte, so every `é` starts on an odd byte and each even limit
            // falls inside one.
            let text = format!("{open}{}", "é".repeat(5000));
            assert_eq!(sniff_text(&text, None), None, "opened with {open}");
            assert_eq!(sniff_text(&text, Some("text/plain")), None);
            assert_eq!(sniff_text(&text, Some("application/json")), None);
        }
    }

    #[test]
    fn head_probe_cuts_back_to_a_character_boundary() {
        assert_eq!(head_probe("aé", 2), "a");
        assert_eq!(head_probe("aé", 3), "aé");
        assert_eq!(head_probe("aé", 10), "aé");
        assert_eq!(head_probe("", 4), "");
    }
}
