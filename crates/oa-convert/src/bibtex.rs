//! BibTeX (`.bib`) bibliographies: turns `@article`, `@inproceedings`, `@book`, `@misc`
//! and friends into a grounded [`Graph`] of `Publication`, `Person` (authors/editors),
//! `Venue` (journal/booktitle) and `Organization` (publisher/institution) with `AUTHORED`,
//! `EDITED`, `PUBLISHED_IN` and `PUBLISHED_BY` relations and exact line provenance.

use std::collections::HashMap;
use tracing::info;

use crate::graph::{clip_chars, Graph};
use crate::structured::Extracted;
use crate::Locator;

pub(crate) fn sniff_bibtex(head: &str) -> bool {
    for line in head.lines().take(40) {
        let t = line.trim();
        if t.is_empty() || t.starts_with('%') {
            continue;
        }
        if let Some(rest) = t.strip_prefix('@') {
            let kind: String = rest
                .chars()
                .take_while(|c| c.is_ascii_alphabetic())
                .collect();
            let after = rest[kind.len()..].trim_start();
            if matches!(
                kind.to_ascii_lowercase().as_str(),
                "article"
                    | "inproceedings"
                    | "proceedings"
                    | "book"
                    | "incollection"
                    | "inbook"
                    | "phdthesis"
                    | "mastersthesis"
                    | "techreport"
                    | "misc"
                    | "unpublished"
                    | "manual"
                    | "string"
                    | "preamble"
            ) && (after.starts_with('{') || after.starts_with('('))
            {
                return true;
            }
        }
    }
    false
}

struct BibEntry {
    entry_type: String,
    cite_key: String,
    line: u32,
    fields: Vec<(String, String)>,
}

/// Normalizes `"Park, Alice"` -> `"Alice Park"` and strips outer BibTeX braces.
fn normalize_person(raw: &str) -> String {
    let cleaned = clean_bib_value(raw);
    let trimmed = cleaned.trim();
    if let Some((last, first)) = trimmed.split_once(',') {
        let first = first.trim();
        let last = last.trim();
        if !first.is_empty() && !last.is_empty() {
            return format!("{first} {last}");
        }
    }
    trimmed.to_string()
}

/// Splits BibTeX author lists on top-level ` and ` (case-insensitive), respecting `{...}`.
fn split_authors(raw: &str) -> Vec<String> {
    let mut parts = Vec::new();
    let mut depth = 0usize;
    let bytes = raw.as_bytes();
    let mut start = 0usize;
    let mut i = 0usize;
    while i < bytes.len() {
        match bytes[i] {
            b'{' => depth += 1,
            b'}' => depth = depth.saturating_sub(1),
            // ` and ` is five ASCII bytes, compared as bytes: `i` and `i + 5` then sit next
            // to ASCII whitespace, so slicing there never splits a multibyte character.
            _ if depth == 0 && i + 5 <= bytes.len() => {
                let w = &bytes[i..i + 5];
                if w[0].is_ascii_whitespace()
                    && w[4].is_ascii_whitespace()
                    && w[1..4].eq_ignore_ascii_case(b"and")
                {
                    let seg = raw[start..i].trim();
                    if !seg.is_empty() {
                        parts.push(normalize_person(seg));
                    }
                    i += 5;
                    start = i;
                    continue;
                }
            }
            _ => {}
        }
        i += 1;
    }
    let tail = raw[start..].trim();
    if !tail.is_empty() {
        parts.push(normalize_person(tail));
    }
    parts
}

/// Strips BibTeX grouping braces and collapses internal whitespace.
fn clean_bib_value(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut prev_ws = false;
    let mut chars = s.chars().peekable();
    while let Some(c) = chars.next() {
        match c {
            '{' | '}' => {}
            '~' => {
                if !prev_ws {
                    out.push(' ');
                    prev_ws = true;
                }
            }
            '\\' => {
                // Handle common LaTeX escapes like `\&`, `\%`, `\_`, `\'e`, `\"o`.
                if let Some(&next) = chars.peek() {
                    if matches!(next, '&' | '%' | '_' | '$' | '#') {
                        out.push(chars.next().unwrap());
                        prev_ws = false;
                        continue;
                    }
                }
                out.push(c);
                prev_ws = false;
            }
            c if c.is_whitespace() => {
                if !prev_ws {
                    out.push(' ');
                    prev_ws = true;
                }
            }
            _ => {
                out.push(c);
                prev_ws = false;
            }
        }
    }
    out.trim().to_string()
}

fn parse_entries(text: &str) -> Vec<BibEntry> {
    let bytes = text.as_bytes();
    let n = bytes.len();
    let mut i = 0usize;
    let mut line = 1u32;
    let mut strings: HashMap<String, String> = HashMap::new();
    let mut entries = Vec::new();

    let advance_ws = |i: &mut usize, line: &mut u32| {
        while *i < n {
            let b = bytes[*i];
            if b == b'\n' {
                *line += 1;
                *i += 1;
            } else if b.is_ascii_whitespace() {
                *i += 1;
            } else if b == b'%' {
                while *i < n && bytes[*i] != b'\n' {
                    *i += 1;
                }
            } else {
                break;
            }
        }
    };

    while i < n {
        if bytes[i] != b'@' {
            if bytes[i] == b'\n' {
                line += 1;
            }
            i += 1;
            continue;
        }
        let entry_line = line;
        i += 1;
        let type_start = i;
        while i < n && bytes[i].is_ascii_alphabetic() {
            i += 1;
        }
        let entry_type = text[type_start..i].to_ascii_lowercase();
        advance_ws(&mut i, &mut line);
        if i >= n || !matches!(bytes[i], b'{' | b'(') {
            continue;
        }
        let close_ch = if bytes[i] == b'{' { b'}' } else { b')' };
        i += 1;
        advance_ws(&mut i, &mut line);

        if entry_type == "comment" || entry_type == "preamble" {
            let mut depth = 1usize;
            while i < n && depth > 0 {
                if bytes[i] == b'\n' {
                    line += 1;
                } else if bytes[i] == b'{' {
                    depth += 1;
                } else if bytes[i] == b'}' {
                    depth -= 1;
                }
                i += 1;
            }
            continue;
        }

        // @string{abbr = "Full Name"}
        if entry_type == "string" {
            let ks = i;
            while i < n && bytes[i] != b'=' && bytes[i] != close_ch {
                if bytes[i] == b'\n' {
                    line += 1;
                }
                i += 1;
            }
            let k = text[ks..i].trim().to_ascii_lowercase();
            if i < n && bytes[i] == b'=' {
                i += 1;
                let v = read_value(text, &mut i, &mut line, &strings);
                if !k.is_empty() {
                    strings.insert(k, v);
                }
            }
            while i < n && bytes[i] != close_ch {
                if bytes[i] == b'\n' {
                    line += 1;
                }
                i += 1;
            }
            if i < n {
                i += 1;
            }
            continue;
        }

        // Cite key up to comma.
        let key_start = i;
        while i < n && bytes[i] != b',' && bytes[i] != close_ch {
            if bytes[i] == b'\n' {
                line += 1;
            }
            i += 1;
        }
        let cite_key = text[key_start..i].trim().to_string();
        if i < n && bytes[i] == b',' {
            i += 1;
        }

        let mut fields = Vec::new();
        loop {
            advance_ws(&mut i, &mut line);
            if i >= n || bytes[i] == close_ch {
                if i < n {
                    i += 1;
                }
                break;
            }
            let fs = i;
            while i < n && bytes[i] != b'=' && bytes[i] != close_ch && bytes[i] != b',' {
                if bytes[i] == b'\n' {
                    line += 1;
                }
                i += 1;
            }
            let fname = text[fs..i].trim().to_ascii_lowercase();
            if i >= n || bytes[i] != b'=' {
                if i < n && bytes[i] == b',' {
                    i += 1;
                }
                continue;
            }
            i += 1; // skip '='
            let val = read_value(text, &mut i, &mut line, &strings);
            if !fname.is_empty() && !val.is_empty() {
                fields.push((fname, val));
            }
            advance_ws(&mut i, &mut line);
            if i < n && bytes[i] == b',' {
                i += 1;
            }
        }
        if !cite_key.is_empty() || !fields.is_empty() {
            entries.push(BibEntry {
                entry_type,
                cite_key,
                line: entry_line,
                fields,
            });
        }
    }
    entries
}

fn read_value(
    text: &str,
    i: &mut usize,
    line: &mut u32,
    strings: &HashMap<String, String>,
) -> String {
    let bytes = text.as_bytes();
    let n = bytes.len();
    let mut parts = Vec::new();
    loop {
        while *i < n && bytes[*i].is_ascii_whitespace() {
            if bytes[*i] == b'\n' {
                *line += 1;
            }
            *i += 1;
        }
        if *i >= n {
            break;
        }
        let piece = if bytes[*i] == b'{' {
            *i += 1;
            let start = *i;
            let mut depth = 1usize;
            while *i < n && depth > 0 {
                match bytes[*i] {
                    b'\n' => *line += 1,
                    b'{' => depth += 1,
                    b'}' => depth -= 1,
                    _ => {}
                }
                *i += 1;
            }
            // Unclosed at the end of the input: take the rest (`n` is a char boundary;
            // `n - 1` may sit inside a multibyte character).
            let end = if depth == 0 { *i - 1 } else { *i };
            text[start..end].to_string()
        } else if bytes[*i] == b'"' {
            *i += 1;
            let start = *i;
            let mut depth = 0usize;
            while *i < n {
                match bytes[*i] {
                    b'\n' => *line += 1,
                    b'{' => depth += 1,
                    b'}' => depth = depth.saturating_sub(1),
                    b'"' if depth == 0 => break,
                    _ => {}
                }
                *i += 1;
            }
            // `#` concatenation after the closing quote is read by the loop below, not by
            // recursion, so a long `"a" # "b" # ...` chain cannot overflow the stack.
            let piece = text[start..*i].to_string();
            if *i < n {
                *i += 1;
            }
            piece
        } else {
            let start = *i;
            while *i < n
                && !matches!(bytes[*i], b',' | b'}' | b')' | b'#' | b'\n' | b'\r')
                && !bytes[*i].is_ascii_whitespace()
            {
                *i += 1;
            }
            let raw = text[start..*i].trim();
            strings
                .get(&raw.to_ascii_lowercase())
                .cloned()
                .unwrap_or_else(|| raw.to_string())
        };
        parts.push(piece);
        while *i < n && bytes[*i].is_ascii_whitespace() {
            if bytes[*i] == b'\n' {
                *line += 1;
            }
            *i += 1;
        }
        if *i < n && bytes[*i] == b'#' {
            *i += 1;
        } else {
            break;
        }
    }
    parts.concat()
}

pub(crate) fn convert(text: &str) -> crate::Result<Extracted> {
    let entries = parse_entries(text);
    if entries.is_empty() {
        return Err(crate::Error::Empty("bibtex"));
    }
    let mut g = Graph::default();
    for e in &entries {
        let field = |k: &str| {
            e.fields
                .iter()
                .find(|(fk, _)| fk == k)
                .map(|(_, v)| v.as_str())
        };
        let at = Locator {
            line: Some(e.line),
            ..Locator::default()
        };
        let title = field("title")
            .map(clean_bib_value)
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| e.cite_key.clone());
        let quote = format!(
            "@{} {{{}}}: {}",
            e.entry_type,
            e.cite_key,
            clip_chars(&title, 180)
        );
        let pk = g.node(
            format!("pub:{}", e.cite_key.to_ascii_lowercase()),
            "Publication",
            &title,
            &at,
            &quote,
        );
        g.prop(&pk, "cite_key", e.cite_key.as_str());
        g.prop(&pk, "entry_type", e.entry_type.as_str());
        for (f, prop) in [
            ("year", "year"),
            ("doi", "doi"),
            ("url", "url"),
            ("isbn", "isbn"),
            ("pages", "pages"),
            ("volume", "volume"),
            ("number", "number"),
            ("abstract", "abstract"),
        ] {
            if let Some(v) = field(f).map(clean_bib_value).filter(|s| !s.is_empty()) {
                g.prop(&pk, prop, clip_chars(&v, 500));
            }
        }
        for (role_field, rel) in [("author", "AUTHORED"), ("editor", "EDITED")] {
            if let Some(raw_people) = field(role_field) {
                for person in split_authors(raw_people) {
                    if person.is_empty() {
                        continue;
                    }
                    let person_k = g.node(
                        format!("person:{}", person.to_ascii_lowercase()),
                        "Person",
                        &person,
                        &at,
                        &format!("{role_field} = {{{raw_people}}}"),
                    );
                    g.edge(rel, &person_k, &pk, &at, &quote);
                }
            }
        }
        if let Some(venue) = field("journal")
            .or_else(|| field("booktitle"))
            .map(clean_bib_value)
            .filter(|s| !s.is_empty())
        {
            let vk = g.node(
                format!("venue:{}", venue.to_ascii_lowercase()),
                "Venue",
                &venue,
                &at,
                &venue,
            );
            g.edge("PUBLISHED_IN", &pk, &vk, &at, &quote);
        }
        if let Some(org) = field("publisher")
            .or_else(|| field("institution"))
            .or_else(|| field("school"))
            .or_else(|| field("organization"))
            .map(clean_bib_value)
            .filter(|s| !s.is_empty())
        {
            let ok = g.node(
                format!("org:{}", org.to_ascii_lowercase()),
                "Organization",
                &org,
                &at,
                &org,
            );
            g.edge("PUBLISHED_BY", &pk, &ok, &at, &quote);
        }
    }
    info!(
        entries = entries.len(),
        nodes = g.nodes.len(),
        edges = g.edges.len(),
        "bibtex read"
    );
    Ok(Extracted {
        graph: g,
        prose: Vec::new(),
        title: None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_bibtex_authors_venues_and_strings() {
        let bib = r#"
@string{acl = "Association for Computational Linguistics"}
@inproceedings{park2026ontology,
  title = {{Grounded} Ontology Extraction},
  author = {Park, Alice and Sol, Naru},
  booktitle = {Proceedings of ACL},
  publisher = acl,
  year = {2026},
  doi = {10.1234/oa.2026}
}
"#;
        assert!(sniff_bibtex(bib));
        let ex = convert(bib).unwrap();
        assert!(ex
            .graph
            .nodes
            .iter()
            .any(|n| n.kind == "Publication" && n.name == "Grounded Ontology Extraction"));
        assert!(ex
            .graph
            .nodes
            .iter()
            .any(|n| n.kind == "Person" && n.name == "Alice Park"));
        assert!(ex
            .graph
            .nodes
            .iter()
            .any(|n| n.kind == "Person" && n.name == "Naru Sol"));
        assert!(ex
            .graph
            .nodes
            .iter()
            .any(|n| n.kind == "Venue" && n.name == "Proceedings of ACL"));
        assert!(ex
            .graph
            .nodes
            .iter()
            .any(|n| n.kind == "Organization"
                && n.name == "Association for Computational Linguistics"));
        assert_eq!(
            ex.graph
                .edges
                .iter()
                .filter(|e| e.kind == "AUTHORED")
                .count(),
            2
        );
        assert!(ex.graph.edges.iter().any(|e| e.kind == "PUBLISHED_IN"));
        assert!(ex.graph.edges.iter().any(|e| e.kind == "PUBLISHED_BY"));
    }
}
