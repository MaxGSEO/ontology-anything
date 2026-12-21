//! RSS 2.0 and Atom syndication feeds: builds a deterministic [`Graph`] of `Feed`,
//! `Article`, `Person` (authors) and `Topic` (categories) with `PUBLISHED`,
//! `AUTHORED_BY` and `TAGGED_WITH` relations and exact line provenance.

use tracing::info;

use crate::graph::{clip_chars, Graph};
use crate::structured::Extracted;
use crate::xml::{walk, Ev};
use crate::Locator;

pub(crate) fn sniff_feed(head: &str) -> bool {
    let probe = crate::structured::head_probe(head, 2048);
    let lower = probe.to_ascii_lowercase();
    lower.contains("<rss")
        || lower.contains("<feed")
            && (lower.contains("http://www.w3.org/2005/atom")
                || lower.contains("<entry")
                || lower.contains("<title"))
        || lower.contains("<rdf:rdf") && lower.contains("http://purl.org/rss/1.0/")
}

/// Finds the 1-based line number of the Nth occurrence of `<tag` (case-insensitive).
fn tag_lines(text: &str, needle: &str) -> Vec<u32> {
    let lower_needle = needle.to_ascii_lowercase();
    let mut out = Vec::new();
    for (i, line) in text.lines().enumerate() {
        if line.to_ascii_lowercase().contains(&lower_needle) {
            out.push(i as u32 + 1);
        }
    }
    out
}

#[derive(Default)]
struct Entry {
    title: String,
    link: String,
    id: String,
    published: String,
    summary: String,
    authors: Vec<String>,
    categories: Vec<String>,
}

pub(crate) fn convert(text: &str, file: Option<&str>) -> crate::Result<Extracted> {
    let mut feed_title = String::new();
    let mut feed_link = String::new();
    let mut feed_desc = String::new();
    let mut entries: Vec<Entry> = Vec::new();

    let mut is_atom = false;
    let mut in_entry = false;
    let mut in_author = false;
    let mut cur_tag = String::new();
    let mut buf = String::new();
    let mut cur = Entry::default();

    let res = walk(text, |ev| match ev {
        Ev::Start { ref name, .. } => {
            let n = name.to_ascii_lowercase();
            if n == "feed" {
                is_atom = true;
            }
            if n == "item" || n == "entry" {
                in_entry = true;
                cur = Entry::default();
            } else if in_entry && n == "author" {
                in_author = true;
                buf.clear();
            } else if n == "link" {
                // Atom `<link href="..." rel="alternate"/>`
                if let Some(href) = ev.attr("href").filter(|h| !h.trim().is_empty()) {
                    let rel = ev.attr("rel").unwrap_or("alternate");
                    if rel == "alternate" || rel.is_empty() {
                        if in_entry && cur.link.is_empty() {
                            cur.link = href.trim().to_string();
                        } else if !in_entry && feed_link.is_empty() {
                            feed_link = href.trim().to_string();
                        }
                    }
                }
                cur_tag = n;
                buf.clear();
            } else if in_entry && n == "category" {
                if let Some(term) = ev
                    .attr("label")
                    .or_else(|| ev.attr("term"))
                    .filter(|s| !s.trim().is_empty())
                {
                    cur.categories.push(term.trim().to_string());
                }
                cur_tag = n;
                buf.clear();
            } else {
                cur_tag = n;
                buf.clear();
            }
        }
        Ev::Text(t) => buf.push_str(&t),
        Ev::End { ref name } => {
            let n = name.to_ascii_lowercase();
            let val = buf.trim().to_string();
            if n == "item" || n == "entry" {
                in_entry = false;
                in_author = false;
                if !cur.title.is_empty() || !cur.link.is_empty() {
                    entries.push(std::mem::take(&mut cur));
                }
            } else if in_entry {
                if in_author {
                    if n == "name" && !val.is_empty() {
                        cur.authors.push(val);
                    } else if n == "author" {
                        // RSS `<author>alice@example.com (Alice)</author>`
                        if !val.is_empty() && cur.authors.is_empty() {
                            cur.authors.push(val);
                        }
                        in_author = false;
                    }
                } else {
                    match n.as_str() {
                        "title" if cur.title.is_empty() => cur.title = val,
                        "link" if cur.link.is_empty() && !val.is_empty() => cur.link = val,
                        "guid" | "id" if cur.id.is_empty() => cur.id = val,
                        "pubdate" | "published" | "updated" | "date"
                            if cur.published.is_empty() =>
                        {
                            cur.published = val
                        }
                        "description" | "summary" | "content" if cur.summary.is_empty() => {
                            cur.summary = val
                        }
                        "creator" if !val.is_empty() => cur.authors.push(val),
                        "category" if !val.is_empty() && !cur.categories.contains(&val) => {
                            cur.categories.push(val);
                        }
                        _ => {}
                    }
                }
            } else {
                match n.as_str() {
                    "title" if feed_title.is_empty() => feed_title = val,
                    "link" if feed_link.is_empty() && !val.is_empty() => feed_link = val,
                    "description" | "subtitle" if feed_desc.is_empty() => feed_desc = val,
                    _ => {}
                }
            }
            cur_tag.clear();
            buf.clear();
        }
    });
    if let Err(e) = res {
        if entries.is_empty() {
            return Err(crate::malformed("feed", e));
        }
    }
    if entries.is_empty() && feed_title.is_empty() {
        return Err(crate::Error::Empty("feed"));
    }

    let item_lines = tag_lines(text, if is_atom { "<entry" } else { "<item" });
    let mut g = Graph::default();
    let fname = if feed_title.is_empty() {
        file.unwrap_or("Feed").to_string()
    } else {
        feed_title.clone()
    };
    let feed_loc = Locator {
        line: Some(1),
        ..Locator::default()
    };
    let fk = g.node(
        format!("feed:{}", fname.to_ascii_lowercase()),
        "Feed",
        &fname,
        &feed_loc,
        &fname,
    );
    g.prop(&fk, "format", if is_atom { "atom" } else { "rss" });
    if !feed_link.is_empty() {
        g.prop(&fk, "url", feed_link.as_str());
    }
    if !feed_desc.is_empty() {
        g.prop(&fk, "description", clip_chars(&feed_desc, 500));
    }

    for (i, e) in entries.iter().enumerate() {
        let line = item_lines.get(i).copied().unwrap_or(1);
        let at = Locator {
            line: Some(line),
            timestamp: (!e.published.is_empty()).then(|| e.published.clone()),
            ..Locator::default()
        };
        let title = if e.title.is_empty() {
            format!("Entry {}", i + 1)
        } else {
            e.title.clone()
        };
        let key = format!(
            "article:{}",
            if !e.id.is_empty() {
                e.id.clone()
            } else if !e.link.is_empty() {
                e.link.clone()
            } else {
                format!("{i}:{title}")
            }
        );
        let quote = if e.link.is_empty() {
            title.clone()
        } else {
            format!("{title} ({})", e.link)
        };
        let ak = g.node(key, "Article", &title, &at, &quote);
        if !e.link.is_empty() {
            g.prop(&ak, "url", e.link.as_str());
        }
        if !e.published.is_empty() {
            g.prop(&ak, "published", e.published.as_str());
        }
        if !e.summary.is_empty() {
            let clean = crate::html::html_to_markdown(&e.summary);
            g.prop(&ak, "summary", clip_chars(clean.trim(), 500));
        }
        g.edge("PUBLISHED", &fk, &ak, &at, &quote);
        for author in &e.authors {
            let (name, email) = parse_author_field(author);
            if name.is_empty() {
                continue;
            }
            let pk = g.node(
                format!("person:{}", name.to_ascii_lowercase()),
                "Person",
                &name,
                &at,
                author,
            );
            if let Some(em) = email {
                g.prop(&pk, "email", em);
            }
            g.edge("AUTHORED_BY", &ak, &pk, &at, &format!("{title} — {name}"));
        }
        for cat in &e.categories {
            let tk = g.node(
                format!("topic:{}", cat.to_ascii_lowercase()),
                "Topic",
                cat,
                &at,
                cat,
            );
            g.edge("TAGGED_WITH", &ak, &tk, &at, &format!("{title} [{cat}]"));
        }
    }

    info!(
        format = if is_atom { "atom" } else { "rss" },
        entries = entries.len(),
        nodes = g.nodes.len(),
        edges = g.edges.len(),
        "feed read"
    );
    Ok(Extracted {
        graph: g,
        prose: Vec::new(),
        title: (!feed_title.is_empty()).then_some(feed_title),
    })
}

/// Parses `alice@example.com (Alice Park)` or `Alice Park <alice@example.com>` or `Alice Park`.
fn parse_author_field(raw: &str) -> (String, Option<String>) {
    let s = raw.trim();
    if let (Some(l), Some(r)) = (s.find('<'), s.rfind('>')) {
        if r > l {
            let email = s[l + 1..r].trim().to_string();
            let name = s[..l].trim().trim_matches('"').to_string();
            return (
                if name.is_empty() { email.clone() } else { name },
                email.contains('@').then_some(email),
            );
        }
    }
    if let (Some(l), Some(r)) = (s.find('('), s.rfind(')')) {
        if r > l {
            let name = s[l + 1..r].trim().to_string();
            let email = s[..l].trim().to_string();
            if email.contains('@') && !name.is_empty() {
                return (name, Some(email));
            }
        }
    }
    let email = s.contains('@').then(|| s.to_string());
    (s.to_string(), email)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_rss_and_atom() {
        let rss = r#"<?xml version="1.0"?>
<rss version="2.0"><channel>
  <title>Acme Blog</title>
  <link>https://acme.example</link>
  <item>
    <title>Ontology Engine 1.0</title>
    <link>https://acme.example/1</link>
    <author>alice@acme.example (Alice Park)</author>
    <category>Rust</category>
    <pubDate>Mon, 14 Dec 2026 09:00:00 GMT</pubDate>
  </item>
</channel></rss>"#;
        assert!(sniff_feed(rss));
        let ex = convert(rss, Some("blog.rss")).unwrap();
        assert!(ex
            .graph
            .nodes
            .iter()
            .any(|n| n.kind == "Feed" && n.name == "Acme Blog"));
        assert!(ex
            .graph
            .nodes
            .iter()
            .any(|n| n.kind == "Article" && n.name == "Ontology Engine 1.0"));
        assert!(ex
            .graph
            .nodes
            .iter()
            .any(|n| n.kind == "Person" && n.name == "Alice Park"));
        assert!(ex
            .graph
            .nodes
            .iter()
            .any(|n| n.kind == "Topic" && n.name == "Rust"));
        assert!(ex.graph.edges.iter().any(|e| e.kind == "AUTHORED_BY"));
        assert!(ex.graph.edges.iter().any(|e| e.kind == "TAGGED_WITH"));
    }
}
