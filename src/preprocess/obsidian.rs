//! Obsidian notes read without a model, by the rules auto-ontology-mcp's `index_vault`
//! (AOM-239, `vaultindex.py`) reads a vault with, so both sides name the same notes,
//! links, sections and lines:
//!
//! - a note is a `Note` entity named after its file without the extension, with its
//!   frontmatter `aliases` as aliases and its frontmatter `tags` plus body `#tags` as the
//!   `tags` property;
//! - `[[Note]]`, `[[Note|alias]]`, `[[Note#Heading]]`, `![[Embed]]` and `[text](Note.md)`
//!   become `LINKS_TO` relations, each citing the line it is on (its text is the
//!   evidence, the section it is under the locator's section); a link's `#Heading` is the
//!   relation's `heading` property. Links and tags inside code fences and inline code
//!   are not links;
//! - every heading section is a passage (`heading`, `locator` = `line N` or `lines A-B`),
//!   split at paragraph boundaries above [`MAX_PASSAGE_CHARS`] characters, so a store's
//!   `[[Note#Heading]]` link opens the same section.
//!
//! Inside a vault (a folder, a ZIP archive, or `--vault-root`) links resolve the way
//! Obsidian resolves them: by the name without its extension, the shortest path winning
//! when names repeat, and a `[text](path.md)` link relative to the note's folder first.
//! A link to a note the vault does not have makes no entity; `meta.warnings` counts it.
//! Frontmatter that is not valid YAML is a warning: the body is still read.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::OnceLock;

use regex::Regex;
use serde_json::Value;
use tracing::{debug, info, warn};

use crate::config::PreprocessingConfig;
use crate::ir::{
    stable_entity_id, stable_relation_id, DocLocator, Entity, Modality, Passage, Provenance,
    Relation,
};
use crate::preprocess::media::{entity, relation};
use crate::preprocess::{LocatedInput, Prebuilt, PreprocessedInput};
use crate::schema::OntologySchema;

/// The entity type of a note.
pub const NOTE_TYPE: &str = "Note";
/// The relation type of a link between notes (auto-ontology-mcp's `links_to`).
pub const LINKS_TO: &str = "LINKS_TO";
/// Longest passage, in characters (auto-ontology-mcp `textindex.MAX_PASSAGE_CHARS`).
pub const MAX_PASSAGE_CHARS: usize = 5000;
/// Longest evidence line, in characters (auto-ontology-mcp `MAX_EVIDENCE_CHARS`).
const MAX_EVIDENCE_CHARS: usize = 300;
/// At most this many lines of one note cite the same link.
const MAX_CITES_PER_LINK: usize = 20;
/// The MIME type of a note's body handed to a model (online only).
const NOTE_MIME: &str = "text/markdown";

/// Extensions of files linked like attachments, not notes (`![[photo.png]]`).
const ATTACHMENTS: &[&str] = &[
    "png",
    "jpg",
    "jpeg",
    "gif",
    "bmp",
    "svg",
    "webp",
    "avif",
    "heic",
    "tif",
    "tiff",
    "ico",
    "pdf",
    "mp3",
    "wav",
    "m4a",
    "ogg",
    "flac",
    "webm",
    "3gp",
    "mp4",
    "mov",
    "mkv",
    "ogv",
    "avi",
    "canvas",
    "excalidraw",
    "docx",
    "doc",
    "xlsx",
    "xls",
    "pptx",
    "ppt",
    "csv",
    "tsv",
    "txt",
    "json",
    "zip",
    "epub",
    "html",
    "htm",
];

struct Patterns {
    fence: Regex,
    heading: Regex,
    closing_hashes: Regex,
    inline_code: Regex,
    wikilink: Regex,
    md_link: Regex,
    tag: Regex,
    scheme: Regex,
}

fn patterns() -> &'static Patterns {
    static P: OnceLock<Patterns> = OnceLock::new();
    P.get_or_init(|| Patterns {
        fence: Regex::new(r"^ {0,3}(`{3,}|~{3,})").unwrap(),
        heading: Regex::new(r"^ {0,3}(#{1,6})(?:[ \t]+(.*?))?[ \t]*$").unwrap(),
        closing_hashes: Regex::new(r"(?:^|[ \t]+)#+$").unwrap(),
        inline_code: Regex::new(r"`[^`]*`").unwrap(),
        wikilink: Regex::new(r"(!?)\[\[([^\[\]\n]+?)\]\]").unwrap(),
        md_link: Regex::new(r#"(!?)\[[^\]\n]*\]\((?:<([^>\n]+)>|([^)\s]+))(?:\s+"[^"\n]*")?\)"#)
            .unwrap(),
        tag: Regex::new(r"^#(\w[\w/-]*)").unwrap(),
        scheme: Regex::new(r"^[a-zA-Z][a-zA-Z0-9+.-]*:").unwrap(),
    })
}

/// True for a file name a vault keeps notes under (`.md`, `.markdown`, any case).
pub fn is_note_name(name: &str) -> bool {
    let low = name.to_ascii_lowercase();
    low.ends_with(".md") || low.ends_with(".markdown")
}

/// True when `mime` or the file name says Markdown.
pub fn is_markdown(mime: &str, file: Option<&str>) -> bool {
    mime.eq_ignore_ascii_case("text/markdown")
        || mime.eq_ignore_ascii_case("text/x-markdown")
        || file.is_some_and(is_note_name)
}

/// True when a Markdown text is an Obsidian note: it opens with closed YAML frontmatter,
/// or a line outside code holds a `[[wikilink]]`.
pub fn looks_like_note(text: &str) -> bool {
    let text = text.trim_start_matches('\u{feff}');
    let mut lines = text.split('\n').map(|l| l.trim_end_matches('\r'));
    if lines.next().is_some_and(|l| l.trim_end() == "---")
        && lines.any(|l| matches!(l.trim_end(), "---" | "..."))
    {
        return true;
    }
    let p = patterns();
    scan_lines(&normalize(text), 1).any(|(_, line, _, fenced)| {
        !fenced && p.wikilink.is_match(&p.inline_code.replace_all(line, ""))
    })
}

/// `\r\n` and `\r` as `\n`, without a leading byte-order mark.
fn normalize(text: &str) -> String {
    text.trim_start_matches('\u{feff}')
        .replace("\r\n", "\n")
        .replace('\r', "\n")
}

/// One link as written in a note.
#[derive(Debug, Clone)]
struct Link {
    /// The target as written (no alias, no heading), for the unresolved-link warning.
    target: String,
    line: u32,
    evidence: String,
    /// The heading of the section the link is in.
    section: Option<String>,
    /// The `#Heading` the link points at.
    anchor: Option<String>,
    /// `[text](path.md)`: resolved relative to the note's folder first.
    markdown: bool,
}

/// A note as read: its path, frontmatter, links and body.
#[derive(Debug)]
struct Note {
    path: String,
    stem: String,
    title: String,
    aliases: Vec<String>,
    tags: Vec<String>,
    links: Vec<Link>,
    body: String,
    /// Line number of the body's first line in the file.
    body_line: u32,
}

/// The items of a frontmatter value that is a list or a comma-separated string.
fn as_list(value: Option<&serde_yaml::Value>) -> Vec<String> {
    let scalar = |v: &serde_yaml::Value| match v {
        serde_yaml::Value::String(s) => Some(s.trim().to_string()),
        serde_yaml::Value::Number(n) => Some(n.to_string()),
        serde_yaml::Value::Bool(b) => Some(b.to_string()),
        _ => None,
    };
    match value {
        Some(serde_yaml::Value::String(s)) => s
            .split(',')
            .map(str::trim)
            .filter(|p| !p.is_empty())
            .map(str::to_string)
            .collect(),
        Some(serde_yaml::Value::Sequence(items)) => items
            .iter()
            .filter_map(scalar)
            .filter(|s| !s.is_empty())
            .collect(),
        _ => Vec::new(),
    }
}

/// `(frontmatter, body, line number where the body starts)`. Frontmatter that is not
/// YAML, or not a mapping, is reported in `warnings` and left out; the body is kept.
fn split_frontmatter(
    text: &str,
    path: &str,
    warnings: &mut Vec<String>,
) -> (serde_yaml::Mapping, String, u32) {
    let lines: Vec<&str> = text.split('\n').collect();
    if lines.first().is_none_or(|l| l.trim_end() != "---") {
        return (serde_yaml::Mapping::new(), text.to_string(), 1);
    }
    for i in 1..lines.len() {
        if matches!(lines[i].trim_end(), "---" | "...") {
            let raw = lines[1..i].join("\n");
            let body = lines[i + 1..].join("\n");
            let body_line = u32::try_from(i + 2).unwrap_or(u32::MAX);
            let meta = if raw.trim().is_empty() {
                serde_yaml::Mapping::new()
            } else {
                match serde_yaml::from_str::<serde_yaml::Value>(&raw) {
                    Ok(serde_yaml::Value::Mapping(m)) => m,
                    Ok(serde_yaml::Value::Null) => serde_yaml::Mapping::new(),
                    Ok(_) => {
                        warn!(file = path, "obsidian: frontmatter is not a mapping");
                        warnings.push(format!(
                            "{path}: frontmatter is not a mapping; read without it"
                        ));
                        serde_yaml::Mapping::new()
                    }
                    Err(e) => {
                        // serde_yaml counts lines from 1 inside the frontmatter, which
                        // starts on the file's line 2.
                        let at = e
                            .location()
                            .map(|l| format!(" (line {})", l.line() + 1))
                            .unwrap_or_default();
                        warn!(file = path, error = %e, "obsidian: invalid frontmatter");
                        warnings.push(format!(
                            "{path}: frontmatter is not valid YAML{at}; read without it"
                        ));
                        serde_yaml::Mapping::new()
                    }
                }
            };
            return (meta, body, body_line);
        }
    }
    // No closing line: Obsidian shows it as text, so it is text.
    (serde_yaml::Mapping::new(), text.to_string(), 1)
}

fn clean_heading(raw: Option<&str>) -> Option<String> {
    let t = raw.unwrap_or("").trim();
    let t = patterns().closing_hashes.replace(t, "");
    let t = t.trim();
    (!t.is_empty()).then(|| t.to_string())
}

/// `(line number, line, heading, inside a code fence)` of each body line. `heading` is
/// `Some("")` for a heading line with no text.
fn scan_lines(
    body: &str,
    first_line: u32,
) -> impl Iterator<Item = (u32, &str, Option<String>, bool)> {
    let p = patterns();
    let mut fence: Option<(char, usize)> = None;
    body.split('\n').enumerate().map(move |(offset, line)| {
        let n = first_line.saturating_add(u32::try_from(offset).unwrap_or(u32::MAX));
        let m = p.fence.captures(line).map(|c| c.get(1).unwrap().as_str());
        match fence {
            None => {
                if let Some(f) = m {
                    fence = Some((f.chars().next().unwrap_or('`'), f.len()));
                    return (n, line, None, true);
                }
            }
            Some((ch, len)) => {
                if let Some(f) = m {
                    if f.starts_with(ch)
                        && f.len() >= len
                        && line.trim().trim_matches(ch).is_empty()
                    {
                        fence = None;
                    }
                }
                return (n, line, None, true);
            }
        }
        let head = p
            .heading
            .captures(line)
            .map(|c| clean_heading(c.get(2).map(|g| g.as_str())).unwrap_or_default());
        (n, line, head, false)
    })
}

/// `%20` and the like decoded; a broken escape stays as written.
fn percent_decode(s: &str) -> String {
    let b = s.as_bytes();
    let mut out = Vec::with_capacity(b.len());
    let mut i = 0;
    while i < b.len() {
        if b[i] == b'%' && i + 2 < b.len() {
            let hex = |c: u8| (c as char).to_digit(16);
            if let (Some(h), Some(l)) = (hex(b[i + 1]), hex(b[i + 2])) {
                out.push((h * 16 + l) as u8);
                i += 3;
                continue;
            }
        }
        out.push(b[i]);
        i += 1;
    }
    String::from_utf8(out).unwrap_or_else(|_| s.to_string())
}

/// The first `n` characters of `s`.
fn take_chars(s: &str, n: usize) -> &str {
    match s.char_indices().nth(n) {
        Some((i, _)) => &s[..i],
        None => s,
    }
}

/// Tags of one line (outside code, not a heading), in the order they appear.
fn line_tags<'a>(plain: &'a str, out: &mut Vec<&'a str>) {
    let p = patterns();
    let mut prev: Option<char> = None;
    for (i, c) in plain.char_indices() {
        if c == '#' && prev.is_none_or(|pc| pc.is_whitespace() || pc == '(') {
            if let Some(m) = p.tag.captures(&plain[i..]).and_then(|c| c.get(1)) {
                let tag = m.as_str().trim_end_matches(['/', '-']);
                if !tag.is_empty() && !tag.chars().all(|c| c == '/' || c.is_ascii_digit()) {
                    out.push(tag);
                }
            }
        }
        prev = Some(c);
    }
}

fn stem_of(path: &str) -> String {
    let base = path.rsplit('/').next().unwrap_or(path);
    strip_ext(base).to_string()
}

fn strip_ext(path: &str) -> &str {
    let low = path.to_ascii_lowercase();
    for ext in [".md", ".markdown"] {
        if low.ends_with(ext) {
            return &path[..path.len() - ext.len()];
        }
    }
    path
}

fn parse_note(path: &str, text: &str, warnings: &mut Vec<String>) -> Note {
    let text = normalize(text);
    let (meta, body, body_line) = split_frontmatter(&text, path, warnings);
    let get = |k: &str| meta.get(serde_yaml::Value::String(k.to_string()));
    let stem = stem_of(path);
    let title = match get("title") {
        Some(serde_yaml::Value::String(t)) if !t.trim().is_empty() => t.clone(),
        _ => stem.clone(),
    };
    let title = title.split_whitespace().collect::<Vec<_>>().join(" ");
    let aliases = as_list(get("aliases").or_else(|| get("alias")));
    let mut seen: HashSet<String> = HashSet::new();
    let mut tags: Vec<String> = Vec::new();
    let mut add_tag = |t: &str| {
        let t = t.trim_start_matches('#');
        if !t.is_empty() && seen.insert(t.to_lowercase()) {
            tags.push(t.to_string());
        }
    };
    for t in as_list(get("tags").or_else(|| get("tag"))) {
        add_tag(&t);
    }
    let p = patterns();
    let mut links = Vec::new();
    let mut section: Option<String> = None;
    for (n, line, head, fenced) in scan_lines(&body, body_line) {
        if fenced {
            continue;
        }
        if let Some(h) = &head {
            if !h.is_empty() {
                section = Some(h.clone());
            }
        }
        let plain = p.inline_code.replace_all(line, "");
        if head.is_none() {
            let mut found = Vec::new();
            line_tags(&plain, &mut found);
            for t in found {
                add_tag(t);
            }
        }
        let evidence = take_chars(line.trim(), MAX_EVIDENCE_CHARS).to_string();
        for c in p.wikilink.captures_iter(&plain) {
            let inner = c.get(2).map_or("", |m| m.as_str());
            let before_alias = inner.split('|').next().unwrap_or("");
            let (target, anchor) = match before_alias.split_once('#') {
                Some((t, a)) => (t.trim(), clean_anchor(a)),
                None => (before_alias.trim(), None),
            };
            if !target.is_empty() {
                links.push(Link {
                    target: target.to_string(),
                    line: n,
                    evidence: evidence.clone(),
                    section: section.clone(),
                    anchor,
                    markdown: false,
                });
            }
        }
        for c in p.md_link.captures_iter(&plain) {
            let href = c.get(2).or_else(|| c.get(3)).map_or("", |m| m.as_str());
            let (raw, anchor) = match href.split_once('#') {
                Some((t, a)) => (t, clean_anchor(&percent_decode(a))),
                None => (href, None),
            };
            let raw = percent_decode(raw);
            let raw = raw.trim();
            if !raw.is_empty() && !p.scheme.is_match(raw) && is_note_name(raw) {
                links.push(Link {
                    target: raw.to_string(),
                    line: n,
                    evidence: evidence.clone(),
                    section: section.clone(),
                    anchor,
                    markdown: true,
                });
            }
        }
    }
    Note {
        path: path.to_string(),
        stem,
        title,
        aliases,
        tags,
        links,
        body,
        body_line,
    }
}

fn clean_anchor(a: &str) -> Option<String> {
    let a = a.trim();
    (!a.is_empty()).then(|| a.to_string())
}

/// One passage of a note: `(heading, text, first line, last line)`.
type Section = (Option<String>, String, u32, u32);

fn paragraphs<'a>(lines: &[(u32, &'a str)]) -> Vec<Vec<(u32, &'a str)>> {
    let mut out: Vec<Vec<(u32, &'a str)>> = vec![Vec::new()];
    for &(n, l) in lines {
        if !l.trim().is_empty() {
            out.last_mut().unwrap().push((n, l));
        } else if !out.last().unwrap().is_empty() {
            out.push(Vec::new());
        }
    }
    out.retain(|p| !p.is_empty());
    out
}

fn joined_len(lines: &[(u32, &str)]) -> usize {
    lines.iter().map(|(_, l)| l.chars().count()).sum::<usize>() + lines.len().saturating_sub(1)
}

/// A paragraph longer than `limit`, cut at line ends (a single long line into slices).
fn pieces<'a>(para: &[(u32, &'a str)], limit: usize) -> Vec<Vec<(u32, &'a str)>> {
    let mut out: Vec<Vec<(u32, &'a str)>> = vec![Vec::new()];
    let mut size = 0usize;
    for &(n, line) in para {
        let mut line = line;
        while line.chars().count() > limit {
            if !out.last().unwrap().is_empty() {
                out.push(Vec::new());
            }
            let head = take_chars(line, limit);
            out.last_mut().unwrap().push((n, head));
            out.push(Vec::new());
            line = &line[head.len()..];
            size = 0;
        }
        let len = line.chars().count();
        if !out.last().unwrap().is_empty() && size + 1 + len > limit {
            out.push(Vec::new());
            size = 0;
        }
        size += usize::from(!out.last().unwrap().is_empty()) + len;
        out.last_mut().unwrap().push((n, line));
    }
    out.retain(|p| !p.is_empty());
    out
}

/// A note's passages: one per heading section, split at paragraph boundaries above
/// `limit` characters (auto-ontology-mcp `vaultindex.sections`).
/// The lines under one heading (`None` before the first), each with its line number.
type HeadingLines<'a> = (Option<String>, Vec<(u32, &'a str)>);

fn sections(note: &Note, limit: usize) -> Vec<Section> {
    let mut groups: Vec<HeadingLines> = vec![(None, Vec::new())];
    for (n, line, head, _) in scan_lines(&note.body, note.body_line) {
        match head {
            Some(h) => groups.push(((!h.is_empty()).then_some(h), Vec::new())),
            None => groups.last_mut().unwrap().1.push((n, line)),
        }
    }
    let mut out = Vec::new();
    for (heading, lines) in groups {
        let mut chunks: Vec<Vec<(u32, &str)>> = Vec::new();
        let mut size = 0usize;
        for para in paragraphs(&lines) {
            let parts = if joined_len(&para) > limit {
                pieces(&para, limit)
            } else {
                vec![para]
            };
            let single = parts.len() == 1;
            for part in parts {
                let part_len = joined_len(&part);
                match chunks.last_mut() {
                    Some(last) if single && size + 2 + part_len <= limit => {
                        last.push((part[0].0, ""));
                        last.extend(part);
                        size += 2 + part_len;
                    }
                    _ => {
                        chunks.push(part);
                        size = part_len;
                    }
                }
            }
        }
        for chunk in chunks {
            let text = chunk.iter().map(|(_, l)| *l).collect::<Vec<_>>().join("\n");
            let text = text.trim();
            if text.is_empty() {
                continue;
            }
            let (first, last) = (chunk[0].0, chunk[chunk.len() - 1].0);
            out.push((
                heading.clone(),
                take_chars(text, limit).to_string(),
                first,
                last,
            ));
        }
    }
    out
}

/// Obsidian's link resolution over a vault's notes: a path when one is given, else the
/// note name, the shortest path winning.
struct Resolver {
    by_path: HashMap<String, String>,
    by_name: HashMap<String, Vec<String>>,
}

enum Resolved {
    Note(String),
    Attachment,
    Missing,
}

impl Resolver {
    fn new<'a>(paths: impl IntoIterator<Item = &'a str>) -> Self {
        let mut by_path = HashMap::new();
        let mut by_name: HashMap<String, Vec<String>> = HashMap::new();
        for p in paths {
            let key = strip_ext(p).to_lowercase();
            let name = key.rsplit('/').next().unwrap_or(&key).to_string();
            by_path.insert(key, p.to_string());
            by_name.entry(name).or_default().push(p.to_string());
        }
        Resolver { by_path, by_name }
    }

    fn best<'a>(hits: impl Iterator<Item = &'a String>) -> Option<String> {
        hits.min_by(|a, b| {
            (a.matches('/').count(), a.len(), a.as_str()).cmp(&(
                b.matches('/').count(),
                b.len(),
                b.as_str(),
            ))
        })
        .cloned()
    }

    fn resolve(&self, link: &Link, from: &str) -> Resolved {
        let target = link.target.replace('\\', "/");
        let target = target.trim();
        if is_attachment(target) {
            return Resolved::Attachment;
        }
        let key = strip_ext(target).to_lowercase();
        if link.markdown && !key.starts_with('/') {
            let dir = from.to_lowercase();
            let dir = dir.rsplit_once('/').map_or("", |(d, _)| d);
            let local = normpath(&if dir.is_empty() {
                key.clone()
            } else {
                format!("{dir}/{key}")
            });
            if let Some(p) = self.by_path.get(&local) {
                return Resolved::Note(p.clone());
            }
        }
        let key = key.trim_start_matches('/');
        let hit = if key.contains('/') {
            self.by_path.get(key).cloned().or_else(|| {
                let tail = format!("/{key}");
                Self::best(
                    self.by_path
                        .iter()
                        .filter(|(k, _)| k.ends_with(&tail))
                        .map(|(_, p)| p),
                )
            })
        } else {
            self.by_name.get(key).and_then(|v| Self::best(v.iter()))
        };
        hit.map_or(Resolved::Missing, Resolved::Note)
    }
}

fn is_attachment(target: &str) -> bool {
    let base = target.rsplit('/').next().unwrap_or(target);
    base.rsplit_once('.')
        .is_some_and(|(_, ext)| ATTACHMENTS.iter().any(|a| a.eq_ignore_ascii_case(ext)))
}

/// `a/./b/../c` as `a/c` (posixpath.normpath without a leading slash).
fn normpath(p: &str) -> String {
    let mut out: Vec<&str> = Vec::new();
    for seg in p.split('/') {
        match seg {
            "" | "." => {}
            ".." if out.last().is_some_and(|s| *s != "..") => {
                out.pop();
            }
            s => out.push(s),
        }
    }
    out.join("/")
}

/// How the notes of one input name their files and cite their lines.
pub struct NoteSet<'a> {
    /// `(path, text)` of every note read: the path names the note and cites its facts.
    pub notes: Vec<(String, &'a str)>,
    /// Every note path links resolve against; `None` when the input is one note outside
    /// any vault, so each link names its target note itself.
    pub vault: Option<Vec<String>>,
    /// Passages say which note they quote (`Projects/Alpha.md, lines 3-5`).
    pub prefix_locators: bool,
    /// The note's path in the user's Obsidian vault (`source.original`).
    pub original: Option<String>,
    /// The note's path in the vault when it is not the file name facts cite (`path`).
    pub vault_path: Option<String>,
    /// `auto_ontology_mcp` only: a stem shared by several notes keeps the short name on
    /// the note `[[Name]]` opens, and the others take the vault path without the extension.
    pub aom_names: bool,
}

/// Reads one Markdown text as a note when it is one (frontmatter or a wikilink), or when
/// it sits in a vault ([`VaultContext`]). `None` leaves it to the plain text path.
pub fn preprocess_note(
    text: &str,
    file: Option<&str>,
    cfg: &PreprocessingConfig,
) -> Option<Vec<LocatedInput>> {
    let ctx = cfg.vault.as_deref();
    if ctx.is_none() && !looks_like_note(text) {
        return None;
    }
    let name = file.filter(|f| !f.is_empty()).unwrap_or("note.md");
    let set = NoteSet {
        notes: vec![(name.to_string(), text)],
        vault: ctx.and_then(|c| c.notes.clone()),
        prefix_locators: false,
        original: ctx.filter(|c| c.original).and_then(|c| c.path.clone()),
        vault_path: ctx.and_then(|c| c.path.clone()),
        aom_names: cfg.aom_note_names,
    };
    let mut parts = vec![notes_part(set)];
    if !cfg.media_metadata_only {
        // Online, a model also reads the note's words; offline the passages keep them.
        if let Ok(input) = super::text::preprocess_text(text.as_bytes(), NOTE_MIME.into(), cfg) {
            let mut prose = LocatedInput::new(input, None);
            prose.restates_prebuilt = true;
            parts.push(prose);
        }
    }
    Some(parts)
}

/// The notes of a set as one part read without a model: `Note` entities, `LINKS_TO`
/// relations and section passages, with the schema they use.
pub fn notes_part(set: NoteSet<'_>) -> LocatedInput {
    let mut warnings: Vec<String> = Vec::new();
    let parsed: Vec<Note> = set
        .notes
        .iter()
        .map(|(path, text)| parse_note(path, text, &mut warnings))
        .collect();
    // The note's own path in the vault, for link resolution and its `path` property.
    let vault_path_of = |n: &Note| -> String {
        set.vault_path
            .clone()
            .filter(|_| parsed.len() == 1)
            .unwrap_or_else(|| n.path.clone())
    };
    let own: Vec<String> = parsed.iter().map(&vault_path_of).collect();
    let aom_names: HashMap<String, String> = if set.aom_names {
        let mut paths = set.vault.clone().unwrap_or_default();
        for p in &own {
            if !paths.iter().any(|q| q == p) {
                paths.push(p.clone());
            }
        }
        unique_note_names(&paths)
    } else {
        HashMap::new()
    };
    let display = |path: &str| -> String {
        aom_names
            .get(path)
            .cloned()
            .unwrap_or_else(|| stem_of(path))
    };
    let resolver = set.vault.as_ref().map(|paths| {
        Resolver::new(
            paths
                .iter()
                .map(String::as_str)
                .chain(own.iter().map(String::as_str)),
        )
    });
    let mut entities: Vec<Entity> = Vec::new();
    let mut ids: HashMap<String, String> = HashMap::new();
    let mut passages: Vec<Passage> = Vec::new();
    for n in &parsed {
        let vp = vault_path_of(n);
        let id = stable_entity_id(NOTE_TYPE, &vp);
        ids.insert(vp.to_lowercase(), id.clone());
        let mut props = BTreeMap::new();
        props.insert("name".into(), Value::from(display(&vp)));
        props.insert("path".into(), Value::from(vp.clone()));
        if n.title != n.stem {
            props.insert("title".into(), Value::from(n.title.clone()));
        }
        if !n.tags.is_empty() {
            props.insert("tags".into(), Value::from(n.tags.join(", ")));
        }
        // The note is cited by its first line with words on it.
        let (line, quote) = n
            .body
            .split('\n')
            .enumerate()
            .find(|(_, l)| !l.trim().is_empty())
            .map(|(i, l)| {
                (
                    n.body_line + u32::try_from(i).unwrap_or(0),
                    take_chars(l.trim(), MAX_EVIDENCE_CHARS).to_string(),
                )
            })
            .unwrap_or((1, n.title.clone()));
        let mut aliases: Vec<String> = Vec::new();
        for a in &n.aliases {
            if !a.eq_ignore_ascii_case(&n.stem) && !aliases.contains(a) {
                aliases.push(a.clone());
            }
        }
        if n.title != n.stem && !aliases.contains(&n.title) {
            aliases.push(n.title.clone());
        }
        entities.push(Entity {
            typed_by_source: false,
            id,
            entity_type: NOTE_TYPE.into(),
            properties: props,
            aliases,
            provenance: vec![cite(&n.path, line, None, quote)],
            confidence: Some(1.0),
            lineage: None,
            status: None,
            retracted_reason: None,
        });
        for (heading, text, first, last) in sections(n, MAX_PASSAGE_CHARS) {
            let at = if first == last {
                format!("line {first}")
            } else {
                format!("lines {first}-{last}")
            };
            passages.push(Passage {
                text,
                kind: "quote".into(),
                heading,
                locator: if set.prefix_locators {
                    format!("{}, {at}", n.path)
                } else {
                    at
                },
                terms: vec![display(&vp)],
            });
        }
    }
    // One relation per linked pair (the first link names its heading); every line that
    // states it is cited.
    let mut relations: Vec<Relation> = Vec::new();
    let mut by_pair: HashMap<(String, String), usize> = HashMap::new();
    let (mut unresolved, mut first_unresolved) = (0usize, None::<String>);
    let mut attachments = 0usize;
    for n in &parsed {
        let from_path = vault_path_of(n);
        let from = ids[&from_path.to_lowercase()].clone();
        for link in &n.links {
            let target_id = match &resolver {
                Some(r) => match r.resolve(link, &from_path) {
                    Resolved::Attachment => {
                        attachments += 1;
                        continue;
                    }
                    Resolved::Missing => {
                        unresolved += 1;
                        first_unresolved.get_or_insert_with(|| {
                            format!("{} line {} -> {}", n.path, link.line, link.target)
                        });
                        debug!(note = %n.path, line = link.line, target = %link.target, "obsidian: link to a note not in the vault");
                        continue;
                    }
                    Resolved::Note(p) => match ids.get(&p.to_lowercase()) {
                        Some(id) => id.clone(),
                        None => {
                            let id = stable_entity_id(NOTE_TYPE, &p);
                            ids.insert(p.to_lowercase(), id.clone());
                            entities.push(stub(&id, &display(&p), Some(&p), &n.path, link));
                            id
                        }
                    },
                },
                None => {
                    if is_attachment(&link.target) {
                        attachments += 1;
                        continue;
                    }
                    let name = stem_of(&link.target.replace('\\', "/"));
                    if name.eq_ignore_ascii_case(&n.stem) {
                        continue;
                    }
                    let key = format!("name:{}", name.to_lowercase());
                    match ids.get(&key) {
                        Some(id) => id.clone(),
                        None => {
                            let id = stable_entity_id(NOTE_TYPE, &key);
                            ids.insert(key, id.clone());
                            entities.push(stub(&id, &name, None, &n.path, link));
                            id
                        }
                    }
                }
            };
            if target_id == from {
                continue;
            }
            let prov = cite(
                &n.path,
                link.line,
                link.section.clone(),
                link.evidence.clone(),
            );
            match by_pair.get(&(from.clone(), target_id.clone())) {
                Some(&i) => {
                    let r: &mut Relation = &mut relations[i];
                    if r.provenance.len() < MAX_CITES_PER_LINK {
                        r.provenance.push(prov);
                    }
                    if let Some(a) = &link.anchor {
                        r.properties
                            .entry("heading".into())
                            .or_insert_with(|| Value::from(a.clone()));
                    }
                }
                None => {
                    let mut properties = BTreeMap::new();
                    if let Some(a) = &link.anchor {
                        properties.insert("heading".into(), Value::from(a.clone()));
                    }
                    by_pair.insert((from.clone(), target_id.clone()), relations.len());
                    relations.push(Relation {
                        roles: Default::default(),
                        id: stable_relation_id(LINKS_TO, &from, &target_id),
                        relation_type: LINKS_TO.into(),
                        source_id: from.clone(),
                        target_id,
                        properties,
                        provenance: vec![prov],
                        confidence: Some(1.0),
                        lineage: None,
                        status: None,
                        retracted_reason: None,
                    });
                }
            }
        }
    }
    let mut notes = warnings;
    if unresolved > 0 {
        notes.push(format!(
            "obsidian: {unresolved} link{} to notes that are not in the vault left out, no entity made (first: {})",
            if unresolved == 1 { "" } else { "s" },
            first_unresolved.unwrap_or_default()
        ));
    }
    info!(
        notes = parsed.len(),
        entities = entities.len(),
        links = relations.len(),
        unresolved,
        attachments,
        passages = passages.len(),
        original = set.original.as_deref().unwrap_or(""),
        "obsidian notes read without a model"
    );
    let title = (parsed.len() == 1).then(|| parsed[0].title.clone());
    let prebuilt = Prebuilt {
        schema: Some(note_schema(!relations.is_empty())),
        entities,
        relations,
        passages,
        source_kind: Some("note".into()),
        original: set.original,
        ..Prebuilt::default()
    };
    let mut part = LocatedInput::new(
        PreprocessedInput {
            columns: None,
            table_name: None,
            modality: Modality::Text,
            detected_mime: NOTE_MIME.into(),
            duration_ms: None,
            chunks: Vec::new(),
        },
        None,
    );
    part.prebuilt = Some(prebuilt);
    part.notes = notes;
    part.title = title;
    part
}

/// A note only a link names (outside a vault, or not read in this input).
fn stub(id: &str, name: &str, path: Option<&str>, from: &str, link: &Link) -> Entity {
    let mut props = BTreeMap::new();
    props.insert("name".into(), Value::from(name.to_string()));
    if let Some(p) = path {
        props.insert("path".into(), Value::from(p.to_string()));
    }
    Entity {
        typed_by_source: false,
        id: id.to_string(),
        entity_type: NOTE_TYPE.into(),
        properties: props,
        aliases: Vec::new(),
        provenance: vec![cite(
            from,
            link.line,
            link.section.clone(),
            link.evidence.clone(),
        )],
        confidence: Some(1.0),
        lineage: None,
        status: None,
        retracted_reason: None,
    }
}

fn cite(file: &str, line: u32, section: Option<String>, quote: String) -> Provenance {
    let mut p = Provenance::empty(Modality::Text);
    p.evidence = (!quote.is_empty()).then_some(quote);
    p.verified = Some(true);
    p.set_doc(DocLocator {
        file: Some(file.to_string()),
        line: Some(line),
        section,
        ..DocLocator::default()
    });
    p
}

fn note_schema(links: bool) -> OntologySchema {
    let note = entity(
        NOTE_TYPE,
        "A Markdown note of an Obsidian vault, named after its file",
        &[
            ("name", "string"),
            ("path", "string"),
            ("title", "string"),
            ("tags", "string"),
        ],
        &[],
    );
    // A link's `#Heading` is a property of the relation, not of its type: a store that
    // keeps no relation properties loses nothing it was told to keep.
    let rel = relation(
        LINKS_TO,
        NOTE_TYPE,
        NOTE_TYPE,
        "A note links to another note ([[wikilink]], embed or Markdown link)",
    );
    OntologySchema {
        entity_types: vec![note],
        relation_types: if links { vec![rel] } else { Vec::new() },
        ..OntologySchema::default()
    }
}

/// Takes the notes of an archive or a folder out of `entries` when any Markdown file in
/// it is an Obsidian note, and reads them together, so links resolve across notes.
/// `prefix` is the archive's own path inside an outer archive. `None` when there is no
/// note: the entries are read as usual.
pub fn take_vault<B: AsRef<[u8]>>(
    entries: &mut Vec<(String, B)>,
    prefix: Option<&str>,
    aom_names: bool,
) -> Option<LocatedInput> {
    let md: Vec<usize> = entries
        .iter()
        .enumerate()
        .filter(|(_, (p, d))| is_note_name(p) && std::str::from_utf8(d.as_ref()).is_ok())
        .map(|(i, _)| i)
        .collect();
    if !md
        .iter()
        .any(|&i| std::str::from_utf8(entries[i].1.as_ref()).is_ok_and(looks_like_note))
    {
        return None;
    }
    let taken: HashSet<usize> = md.iter().copied().collect();
    let mut rest = Vec::with_capacity(entries.len() - md.len());
    let mut notes_raw = Vec::with_capacity(md.len());
    for (i, e) in std::mem::take(entries).into_iter().enumerate() {
        if taken.contains(&i) {
            notes_raw.push(e);
        } else {
            rest.push(e);
        }
    }
    *entries = rest;
    let paths: Vec<String> = notes_raw
        .iter()
        .map(|(p, _)| match prefix {
            Some(o) => format!("{o}/{p}"),
            None => p.clone(),
        })
        .collect();
    let notes: Vec<(String, &str)> = notes_raw
        .iter()
        .zip(&paths)
        .filter_map(|((_, d), p)| Some((p.clone(), std::str::from_utf8(d.as_ref()).ok()?)))
        .collect();
    info!(
        notes = notes.len(),
        other_files = entries.len(),
        "obsidian vault found; notes read together"
    );
    Some(notes_part(NoteSet {
        notes,
        vault: Some(paths.clone()),
        prefix_locators: true,
        original: None,
        vault_path: None,
        aom_names,
    }))
}

/// The source title a note gets when `--title` is not set: frontmatter `title`, else the stem.
pub fn note_title(path: &str, text: &str) -> String {
    parse_note(path, text, &mut Vec::new()).title
}

/// Names for notes that share a file stem. The note [`Resolver::best`] picks (the one
/// `[[Name]]` opens) keeps the stem. Each other note is its vault path without the extension.
pub fn unique_note_names(paths: &[String]) -> HashMap<String, String> {
    let mut by_stem: HashMap<String, Vec<&str>> = HashMap::new();
    for p in paths {
        by_stem
            .entry(stem_of(p).to_lowercase())
            .or_default()
            .push(p.as_str());
    }
    let mut out = HashMap::new();
    for group in by_stem.values() {
        if group.len() == 1 {
            out.insert(group[0].to_string(), stem_of(group[0]));
            continue;
        }
        let owned: Vec<String> = group.iter().copied().map(str::to_string).collect();
        let best = Resolver::best(owned.iter());
        for p in group {
            let name = if best.as_deref() == Some(*p) {
                stem_of(p)
            } else {
                strip_ext(p).to_string()
            };
            out.insert((*p).to_string(), name);
        }
    }
    out
}

/// The path a prefixed passage locator cites (`Archive/Meeting.md, line 1`).
fn passage_note_path(locator: &str) -> Option<&str> {
    let (path, rest) = locator.split_once(", ")?;
    (rest.starts_with("line ") || rest.starts_with("lines ")).then_some(path)
}

/// Rewrites `Note` names in one IR when several notes share a stem. A single note keeps
/// the name it already has, so a vault-wide name (`Archive/Meeting`) is not shortened
/// back to `Meeting` when that note is extracted alone. Passage `terms` follow the
/// locator's path. Entity ids and `path` stay as they are. Other output formats do not
/// call this.
pub fn disambiguate_aom_note_names(ir: &mut crate::ir::OntologyIR) {
    let mut groups: HashMap<String, Vec<usize>> = HashMap::new();
    for (i, ent) in ir.entities.iter().enumerate() {
        if ent.entity_type != NOTE_TYPE {
            continue;
        }
        let Some(path) = ent.properties.get("path").and_then(Value::as_str) else {
            continue;
        };
        groups
            .entry(stem_of(path).to_lowercase())
            .or_default()
            .push(i);
    }
    let mut renamed: HashMap<String, (String, String)> = HashMap::new();
    for idxs in groups.values() {
        if idxs.len() < 2 {
            continue;
        }
        let paths: Vec<String> = idxs
            .iter()
            .filter_map(|&i| {
                ir.entities[i]
                    .properties
                    .get("path")
                    .and_then(Value::as_str)
                    .map(str::to_string)
            })
            .collect();
        let names = unique_note_names(&paths);
        for &i in idxs {
            let ent = &mut ir.entities[i];
            let Some(path) = ent
                .properties
                .get("path")
                .and_then(Value::as_str)
                .map(str::to_string)
            else {
                continue;
            };
            let Some(new_name) = names.get(&path).cloned() else {
                continue;
            };
            let old = ent
                .properties
                .get("name")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string();
            if old != new_name {
                ent.properties
                    .insert("name".into(), Value::from(new_name.clone()));
            }
            renamed.insert(path, (old, new_name));
        }
    }
    if renamed.is_empty() {
        return;
    }
    for passage in &mut ir.passages {
        let Some(path) = passage_note_path(&passage.locator) else {
            continue;
        };
        let Some((old, new_name)) = renamed.get(path) else {
            continue;
        };
        let stem = stem_of(path);
        for term in &mut passage.terms {
            if term == old || term == &stem {
                *term = new_name.clone();
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn note(text: &str) -> Note {
        parse_note("A.md", text, &mut Vec::new())
    }

    #[test]
    fn obsidian_fenced_headings_and_links_are_not_read() {
        let n = note("# One\n```\n# not a heading [[Fake]]\n```\ntext [[Real]] `[[Code]]` #tag\n");
        let targets: Vec<&str> = n.links.iter().map(|l| l.target.as_str()).collect();
        assert_eq!(targets, ["Real"]);
        assert_eq!(n.tags, ["tag"]);
        let s = sections(&n, MAX_PASSAGE_CHARS);
        assert_eq!(s.len(), 1);
        assert_eq!(s[0].0.as_deref(), Some("One"));
        assert_eq!((s[0].2, s[0].3), (2, 5));
    }

    #[test]
    fn obsidian_long_sections_split_at_paragraphs() {
        let para = "x".repeat(3000);
        let n = note(&format!("# H\n{para}\n\n{para}\n"));
        let s = sections(&n, MAX_PASSAGE_CHARS);
        assert_eq!(s.len(), 2);
        assert_eq!((s[0].2, s[0].3, s[1].2, s[1].3), (2, 2, 4, 4));
    }

    #[test]
    fn obsidian_resolver_prefers_the_shortest_path_and_local_markdown_links() {
        let r = Resolver::new(["Meeting.md", "Archive/Meeting.md", "Projects/Alpha.md"]);
        let link = |t: &str, md: bool| Link {
            target: t.into(),
            line: 1,
            evidence: String::new(),
            section: None,
            anchor: None,
            markdown: md,
        };
        let path = |r: Resolved| match r {
            Resolved::Note(p) => p,
            Resolved::Attachment => "attachment".into(),
            Resolved::Missing => "missing".into(),
        };
        assert_eq!(
            path(r.resolve(&link("meeting", false), "x.md")),
            "Meeting.md"
        );
        assert_eq!(
            path(r.resolve(&link("Meeting.md", true), "Archive/x.md")),
            "Archive/Meeting.md"
        );
        assert_eq!(
            path(r.resolve(&link("Alpha", false), "x.md")),
            "Projects/Alpha.md"
        );
        assert_eq!(
            path(r.resolve(&link("pic.png", false), "x.md")),
            "attachment"
        );
        assert_eq!(path(r.resolve(&link("Nope", false), "x.md")), "missing");
    }

    #[test]
    fn obsidian_percent_decoding_keeps_broken_escapes() {
        assert_eq!(percent_decode("My%20Note.md"), "My Note.md");
        assert_eq!(percent_decode("100%"), "100%");
        assert_eq!(percent_decode("a%zz"), "a%zz");
    }
}
