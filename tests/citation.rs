//! The README's Citation BibTeX, `CITATION.cff` (GitHub's "Cite this repository") and
//! `Cargo.toml` name the same work: author, title, year, version, URL and license.
//! `scripts/release.sh` moves the version and year in both citation files.

use std::collections::BTreeMap;
use std::path::Path;

fn read(path: &str) -> String {
    std::fs::read_to_string(Path::new(env!("CARGO_MANIFEST_DIR")).join(path))
        .unwrap_or_else(|e| panic!("read {path}: {e}"))
}

/// The `## Citation` section of the README, up to the next `## ` heading.
fn citation_section(readme: &str) -> &str {
    let start = readme
        .find("\n## Citation\n")
        .expect("README.md has a '## Citation' section");
    let body = &readme[start + "\n## Citation\n".len()..];
    &body[..body.find("\n## ").unwrap_or(body.len())]
}

/// The entry type, key and `name = {value}` fields of the section's one BibTeX block.
fn bibtex(section: &str) -> (String, String, BTreeMap<String, String>) {
    let start = section
        .find("```bibtex\n")
        .expect("Citation section has a bibtex block");
    let block = &section[start + "```bibtex\n".len()..];
    let block = &block[..block.find("```").expect("bibtex block is closed")];
    let mut lines = block.lines();
    let head = lines.next().expect("bibtex block has an entry");
    let (kind, key) = head
        .strip_prefix('@')
        .and_then(|h| h.strip_suffix(','))
        .and_then(|h| h.split_once('{'))
        .unwrap_or_else(|| panic!("entry head like '@software{{key,': {head}"));
    let mut fields = BTreeMap::new();
    for line in lines {
        let Some((name, value)) = line.split_once('=') else {
            continue;
        };
        let value = value.trim().trim_end_matches(',');
        let value = value
            .strip_prefix('{')
            .and_then(|v| v.strip_suffix('}'))
            .unwrap_or_else(|| panic!("braced value: {line}"));
        fields.insert(name.trim().to_string(), value.to_string());
    }
    (kind.to_string(), key.to_string(), fields)
}

#[test]
fn readme_bibtex_matches_citation_cff_and_cargo_toml() {
    let readme = read("README.md");
    let section = citation_section(&readme);
    let (kind, key, bib) = bibtex(section);
    let cff: serde_yaml::Value = serde_yaml::from_str(&read("CITATION.cff")).unwrap();
    let cargo: toml::Value = toml::from_str(&read("Cargo.toml")).unwrap();
    let package = &cargo["package"];
    let cff_str = |k: &str| {
        cff[k]
            .as_str()
            .unwrap_or_else(|| panic!("CITATION.cff {k}"))
            .to_string()
    };

    assert_eq!(cff_str("cff-version"), "1.2.0");
    assert_eq!(cff_str("type"), "software");
    assert_eq!(kind, "software");

    // Title: "<Project name>: <tagline>", the form the whole Ontology Trilogy uses.
    assert_eq!(bib["title"], cff_str("title"));
    assert!(
        bib["title"].starts_with("Ontology Anything: "),
        "{}",
        bib["title"]
    );

    // Version and license come from Cargo.toml.
    let version = package["version"].as_str().unwrap();
    assert_eq!(bib["version"], version);
    assert_eq!(cff_str("version"), version);
    let license = package["license"].as_str().unwrap();
    assert_eq!(bib["license"], license);
    assert_eq!(cff_str("license"), license);

    // URL: the repository Cargo.toml names.
    let repository = package["repository"].as_str().unwrap();
    assert_eq!(bib["url"], repository);
    assert_eq!(cff_str("url"), repository);
    assert_eq!(cff_str("repository-code"), repository);

    // Year: the release date's year, also the end of the key.
    let released = cff_str("date-released");
    assert_eq!(bib["year"], released[..4]);

    // Key: the project name without separators, then the year (metaontologylean2026,
    // autoontologymcp2026 for the other two chapters).
    let name = package["name"].as_str().unwrap().replace('-', "");
    assert_eq!(key, format!("{name}{}", bib["year"]));

    // Author: "family, given", as BibTeX and cffconvert write it.
    let authors = cff["authors"].as_sequence().expect("CITATION.cff authors");
    let names: Vec<String> = authors
        .iter()
        .map(|a| {
            format!(
                "{}, {}",
                a["family-names"].as_str().unwrap(),
                a["given-names"].as_str().unwrap()
            )
        })
        .collect();
    assert_eq!(bib["author"], names.join(" and "));
}

#[test]
fn citation_section_names_the_trilogy_chapter() {
    let readme = read("README.md");
    let section = citation_section(&readme);
    let line = section
        .lines()
        .find(|l| l.contains("chapter I of the [Ontology Trilogy]"))
        .expect("one line says Ontology Anything is chapter I of the Ontology Trilogy");
    assert!(line.contains("Meta Ontology Lean") && line.contains("Auto Ontology MCP"));
    assert!(section.contains("**Cite this repository**"));
    assert!(section.contains("[`CITATION.cff`](CITATION.cff)"));
}

/// Every citation names the author by the English name "Minhyeong Yu" and nothing else:
/// no Hangul name, user ID, alias or affiliation in CITATION.cff, the README BibTeX or the
/// Claude plugin manifest.
#[test]
fn citations_name_the_author_in_english_only() {
    let readme = read("README.md");
    let (_, _, bib) = bibtex(citation_section(&readme));
    assert_eq!(bib["author"], "Yu, Minhyeong");

    let cff: serde_yaml::Value = serde_yaml::from_str(&read("CITATION.cff")).unwrap();
    let authors = cff["authors"].as_sequence().expect("CITATION.cff authors");
    assert_eq!(authors.len(), 1, "one author: {authors:?}");
    let author = authors[0].as_mapping().expect("author is a mapping");
    let keys: Vec<&str> = author.keys().filter_map(|k| k.as_str()).collect();
    assert_eq!(
        keys,
        ["family-names", "given-names"],
        "no alias or affiliation"
    );
    assert_eq!(authors[0]["family-names"].as_str(), Some("Yu"));
    assert_eq!(authors[0]["given-names"].as_str(), Some("Minhyeong"));

    let plugin: serde_json::Value =
        serde_json::from_str(&read(".claude-plugin/plugin.json")).unwrap();
    assert_eq!(
        plugin["author"],
        serde_json::json!({"name": "Minhyeong Yu"})
    );
}
