//! Same-named notes and folder sources stay distinct in `auto_ontology_mcp` (OA-273).
//! No network and no model: every run is `extract --offline`. Expected names, URIs,
//! titles and passages are hand-written literals.
#![cfg(feature = "documents")]

use std::collections::{BTreeMap, BTreeSet};
use std::io::{Cursor, Write};
use std::path::{Path, PathBuf};
use std::process::Command;

use serde_json::Value;

fn run(args: &[&str]) -> std::process::Output {
    Command::new(env!("CARGO_BIN_EXE_ontology-anything"))
        .current_dir(env!("CARGO_MANIFEST_DIR"))
        .env_remove("OPENROUTER_API_KEY")
        .env_remove("ONTOLOGY_CONFIG")
        .env_remove("RUST_LOG")
        .env_remove("AUTO_ONTOLOGY_VAULT")
        .arg("extract")
        .args(args)
        .output()
        .expect("binary runs")
}

fn json_ok(args: &[&str]) -> Value {
    let out = run(args);
    assert!(
        out.status.success(),
        "{args:?}: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    serde_json::from_slice(&out.stdout)
        .unwrap_or_else(|e| panic!("{args:?}: {e}\n{}", String::from_utf8_lossy(&out.stderr)))
}

fn lines_ok(args: &[&str]) -> Vec<Value> {
    let out = run(args);
    assert!(
        out.status.success(),
        "{args:?}: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8(out.stdout)
        .unwrap()
        .lines()
        .map(|line| {
            let row: Value = serde_json::from_str(line).unwrap_or_else(|e| panic!("{e}: {line}"));
            assert!(
                row.get("error").is_none() || row["error"].is_null(),
                "{row}"
            );
            row
        })
        .collect()
}

fn write_note(dir: &Path, rel: &str, body: &str) {
    let path = dir.join(rel);
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    std::fs::write(path, body).unwrap();
}

/// The three-note vault from OA-273: two notes named Meeting, and Alpha linking to both.
fn colliding_vault(dir: &Path) {
    write_note(
        dir,
        "Meeting.md",
        "---\ntags: [weekly]\n---\nSee [[Alpha]] this week.\n",
    );
    write_note(dir, "Archive/Meeting.md", "Old notes point at [[Alpha]].\n");
    write_note(
        dir,
        "Projects/Alpha.md",
        "See [[Archive/Meeting]] and [[Meeting]].\n",
    );
}

fn aom_args(input: &str, extra: &[&str]) -> Vec<String> {
    let mut args = vec![
        input.to_string(),
        "--offline".into(),
        "-f".into(),
        "auto_ontology_mcp".into(),
    ];
    args.extend(extra.iter().map(|s| (*s).to_string()));
    args
}

fn note_records(doc: &Value) -> Vec<(String, String)> {
    let mut out = Vec::new();
    for batch in doc["records"].as_array().unwrap() {
        if batch["entity"] != "Note" {
            continue;
        }
        for row in batch["records"].as_array().unwrap() {
            out.push((
                row["name"].as_str().unwrap().to_string(),
                row["path"].as_str().unwrap().to_string(),
            ));
        }
    }
    out.sort();
    out
}

fn concept_links(doc: &Value) -> BTreeMap<String, BTreeSet<String>> {
    let mut out = BTreeMap::new();
    for c in doc["concepts"].as_array().unwrap() {
        let name = c["name"].as_str().unwrap();
        if name == "Note" {
            continue;
        }
        let targets: BTreeSet<String> = c["relations"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|r| r["relation"] == "links_to")
            .map(|r| r["target"].as_str().unwrap().to_string())
            .collect();
        if !targets.is_empty() || matches!(name, "Meeting" | "Archive/Meeting" | "Alpha") {
            out.insert(name.to_string(), targets);
        }
    }
    out
}

fn passage_terms(doc: &Value) -> BTreeMap<String, Vec<String>> {
    let mut out: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for p in doc["passages"].as_array().unwrap() {
        let loc = p["locator"].as_str().unwrap().to_string();
        let terms: Vec<String> = p["terms"]
            .as_array()
            .unwrap()
            .iter()
            .map(|t| t.as_str().unwrap().to_string())
            .collect();
        out.entry(loc).or_default().extend(terms);
    }
    out
}

const MEETING: &[(&str, &str)] = &[
    ("Alpha", "Projects/Alpha.md"),
    ("Archive/Meeting", "Archive/Meeting.md"),
    ("Meeting", "Meeting.md"),
];

fn assert_note_pairs(got: &[(String, String)], ctx: &str) {
    let want: Vec<(String, String)> = MEETING
        .iter()
        .map(|(n, p)| ((*n).to_string(), (*p).to_string()))
        .collect();
    assert_eq!(got, &want, "{ctx}");
}

/// Key-merge note rows the way `add_records` does (the `name` column). One name must
/// not cover two paths.
fn assert_keyed_three(rows: &[(String, String)], ctx: &str) {
    let mut by_name: BTreeMap<&str, BTreeSet<&str>> = BTreeMap::new();
    for (name, path) in rows {
        by_name.entry(name).or_default().insert(path);
    }
    assert_eq!(by_name.len(), 3, "{ctx}: {by_name:?}");
    for (name, paths) in &by_name {
        assert_eq!(paths.len(), 1, "{ctx}: {name} covers {paths:?}");
    }
    assert_note_pairs(
        &by_name
            .iter()
            .map(|(n, ps)| ((*n).to_string(), (*ps.iter().next().unwrap()).to_string()))
            .collect::<Vec<_>>(),
        ctx,
    );
}

#[test]
fn same_name_notes_stay_apart() {
    let tmp = tempfile::tempdir().unwrap();
    let vault = tmp.path().join("vault");
    colliding_vault(&vault);
    let root = vault.to_str().unwrap();

    let mut solo_rows = Vec::new();
    for rel in ["Meeting.md", "Archive/Meeting.md", "Projects/Alpha.md"] {
        let path = vault.join(rel);
        let args = aom_args(path.to_str().unwrap(), &["--vault-root", root]);
        let arg_refs: Vec<&str> = args.iter().map(String::as_str).collect();
        let doc = json_ok(&arg_refs);
        assert_eq!(doc["meta"]["ai_calls"], 0, "{rel}");
        let rows = note_records(&doc);
        solo_rows.extend(rows.iter().cloned());
        let terms = passage_terms(&doc);
        match rel {
            "Meeting.md" => {
                assert!(
                    rows.contains(&("Meeting".into(), "Meeting.md".into())),
                    "{rows:?}"
                );
                assert_eq!(
                    terms.get("line 4").map(Vec::as_slice),
                    Some(["Meeting".to_string()].as_slice()),
                    "{terms:?}"
                );
                assert_eq!(
                    concept_links(&doc)
                        .get("Meeting")
                        .cloned()
                        .unwrap_or_default(),
                    BTreeSet::from(["Alpha".to_string()])
                );
            }
            "Archive/Meeting.md" => {
                assert!(
                    rows.contains(&("Archive/Meeting".into(), "Archive/Meeting.md".into())),
                    "{rows:?}"
                );
                assert_eq!(
                    terms.get("line 1").map(Vec::as_slice),
                    Some(["Archive/Meeting".to_string()].as_slice()),
                    "{terms:?}"
                );
                assert_eq!(
                    concept_links(&doc)
                        .get("Archive/Meeting")
                        .cloned()
                        .unwrap_or_default(),
                    BTreeSet::from(["Alpha".to_string()])
                );
            }
            "Projects/Alpha.md" => {
                assert!(
                    rows.contains(&("Alpha".into(), "Projects/Alpha.md".into())),
                    "{rows:?}"
                );
                assert_eq!(
                    terms.get("line 1").map(Vec::as_slice),
                    Some(["Alpha".to_string()].as_slice()),
                    "{terms:?}"
                );
                assert_eq!(
                    concept_links(&doc)
                        .get("Alpha")
                        .cloned()
                        .unwrap_or_default(),
                    BTreeSet::from(["Archive/Meeting".to_string(), "Meeting".to_string()])
                );
            }
            _ => unreachable!(),
        }
    }
    assert_keyed_three(&solo_rows, "three solo extracts");

    let folder_args = aom_args(root, &["--vault-root", root]);
    let folder_refs: Vec<&str> = folder_args.iter().map(String::as_str).collect();
    let mut folder_rows = Vec::new();
    for row in lines_ok(&folder_refs) {
        folder_rows.extend(note_records(&row["ontology"]));
    }
    assert_keyed_three(&folder_rows, "folder");

    let zip_path = tmp.path().join("vault.zip");
    std::fs::write(&zip_path, zip_of(&vault)).unwrap();
    let zip_args = aom_args(zip_path.to_str().unwrap(), &[]);
    let zip_refs: Vec<&str> = zip_args.iter().map(String::as_str).collect();
    let zip = json_ok(&zip_refs);
    assert_note_pairs(&note_records(&zip), "zip");
    let zip_terms = passage_terms(&zip);
    assert_eq!(
        zip_terms.get("Meeting.md, line 4").map(Vec::as_slice),
        Some(["Meeting".to_string()].as_slice()),
        "{zip_terms:?}"
    );
    assert_eq!(
        zip_terms
            .get("Archive/Meeting.md, line 1")
            .map(Vec::as_slice),
        Some(["Archive/Meeting".to_string()].as_slice()),
        "{zip_terms:?}"
    );
    assert_eq!(
        zip_terms
            .get("Projects/Alpha.md, line 1")
            .map(Vec::as_slice),
        Some(["Alpha".to_string()].as_slice()),
        "{zip_terms:?}"
    );
    assert_eq!(
        concept_links(&zip)
            .get("Alpha")
            .cloned()
            .unwrap_or_default(),
        BTreeSet::from(["Archive/Meeting".to_string(), "Meeting".to_string()])
    );

    // Other formats keep the file stem. Only auto_ontology_mcp qualifies the name.
    let pg = lines_ok(&[root, "--offline"]);
    let mut stems = BTreeSet::new();
    for row in &pg {
        for ent in row["ontology"]["entities"].as_array().unwrap() {
            if ent["type"] == "Note" && ent["properties"]["path"] == "Archive/Meeting.md" {
                stems.insert(ent["properties"]["name"].as_str().unwrap().to_string());
            }
        }
    }
    assert_eq!(stems, BTreeSet::from(["Meeting".to_string()]));
}

fn source_identity(doc: &Value) -> String {
    let source = &doc["source"];
    if let Some(uri) = source.get("uri").and_then(|v| v.as_str()) {
        if !uri.is_empty() {
            return format!("uri:{uri}");
        }
    }
    if let Some(original) = source.get("original").and_then(|v| v.as_str()) {
        if !original.is_empty() {
            return format!("original:{original}");
        }
    }
    let title = source["title"].as_str().unwrap_or("").to_lowercase();
    let kind = source["kind"].as_str().unwrap_or("");
    format!("title:{title}|{kind}")
}

fn assert_distinct(rows: &[Value], ctx: &str) {
    let mut seen = BTreeSet::new();
    for row in rows {
        let id = source_identity(&row["ontology"]);
        assert!(seen.insert(id.clone()), "{ctx}: duplicate source {id}");
    }
    assert!(seen.len() > 1, "{ctx}");
}

#[test]
fn folder_sources_do_not_collide() {
    let tmp = tempfile::tempdir().unwrap();
    let notes = tmp.path().join("notes");
    colliding_vault(&notes);
    write_note(&notes, "docs/분기 #1.md", "A note called [[Alpha]].\n");
    let notes_s = notes.to_str().unwrap();

    let uri_args = aom_args(notes_s, &["--source-uri", "https://wiki.example.com/team"]);
    let uri_refs: Vec<&str> = uri_args.iter().map(String::as_str).collect();
    let uri_rows = lines_ok(&uri_refs);
    assert_distinct(&uri_rows, "source-uri");
    let uris: BTreeMap<String, String> = uri_rows
        .iter()
        .map(|row| {
            (
                row["file"].as_str().unwrap().to_string(),
                row["ontology"]["source"]["uri"]
                    .as_str()
                    .unwrap()
                    .to_string(),
            )
        })
        .collect();
    assert_eq!(
        uris,
        BTreeMap::from([
            (
                "Archive/Meeting.md".into(),
                "https://wiki.example.com/team/Archive/Meeting.md".into()
            ),
            (
                "Meeting.md".into(),
                "https://wiki.example.com/team/Meeting.md".into()
            ),
            (
                "Projects/Alpha.md".into(),
                "https://wiki.example.com/team/Projects/Alpha.md".into()
            ),
            (
                "docs/분기 #1.md".into(),
                "https://wiki.example.com/team/docs/%EB%B6%84%EA%B8%B0%20%231.md".into()
            ),
        ])
    );
    // A new URI still matches an existing source by title, so the titles have to differ too.
    let uri_titles: BTreeMap<String, String> = uri_rows
        .iter()
        .map(|row| {
            (
                row["file"].as_str().unwrap().to_string(),
                row["ontology"]["source"]["title"]
                    .as_str()
                    .unwrap()
                    .to_string(),
            )
        })
        .collect();
    assert_eq!(
        uri_titles,
        BTreeMap::from([
            ("Archive/Meeting.md".into(), "Archive/Meeting.md".into()),
            ("Meeting.md".into(), "Meeting".into()),
            ("Projects/Alpha.md".into(), "Alpha".into()),
            ("docs/분기 #1.md".into(), "분기 #1".into()),
        ])
    );

    let slash_args = aom_args(notes_s, &["--source-uri", "https://wiki.example.com/team/"]);
    let slash_refs: Vec<&str> = slash_args.iter().map(String::as_str).collect();
    let slash_rows = lines_ok(&slash_refs);
    assert_distinct(&slash_rows, "trailing slash");
    for row in &slash_rows {
        let uri = row["ontology"]["source"]["uri"].as_str().unwrap();
        assert!(!uri.contains("team//"), "doubled slash: {uri}");
        assert_eq!(
            uri,
            uris[row["file"].as_str().unwrap()],
            "trailing slash changed {}",
            row["file"]
        );
    }

    let qf_args = aom_args(
        notes_s,
        &["--source-uri", "https://wiki.example.com/team?x=1#section"],
    );
    let qf_refs: Vec<&str> = qf_args.iter().map(String::as_str).collect();
    let qf = lines_ok(&qf_refs);
    assert_distinct(&qf, "query and fragment");
    let meeting_uri = qf.iter().find(|row| row["file"] == "Meeting.md").unwrap()["ontology"]
        ["source"]["uri"]
        .as_str()
        .unwrap();
    assert_eq!(
        meeting_uri,
        "https://wiki.example.com/team/Meeting.md?x=1#section"
    );
    let special_uri = qf
        .iter()
        .find(|row| row["file"] == "docs/분기 #1.md")
        .unwrap()["ontology"]["source"]["uri"]
        .as_str()
        .unwrap();
    assert_eq!(
        special_uri,
        "https://wiki.example.com/team/docs/%EB%B6%84%EA%B8%B0%20%231.md?x=1#section"
    );

    let title_args = aom_args(notes_s, &["--title", "Reports"]);
    let title_refs: Vec<&str> = title_args.iter().map(String::as_str).collect();
    let title_rows = lines_ok(&title_refs);
    assert_distinct(&title_rows, "title");
    let titles: BTreeMap<String, String> = title_rows
        .iter()
        .map(|row| {
            (
                row["file"].as_str().unwrap().to_string(),
                row["ontology"]["source"]["title"]
                    .as_str()
                    .unwrap()
                    .to_string(),
            )
        })
        .collect();
    assert_eq!(
        titles,
        BTreeMap::from([
            (
                "Archive/Meeting.md".into(),
                "Reports: Archive/Meeting.md".into()
            ),
            ("Meeting.md".into(), "Reports: Meeting.md".into()),
            (
                "Projects/Alpha.md".into(),
                "Reports: Projects/Alpha.md".into()
            ),
            ("docs/분기 #1.md".into(), "Reports: docs/분기 #1.md".into()),
        ])
    );

    let calls = tmp.path().join("ab");
    write_note(
        &calls,
        "a/call.srt",
        "1\n00:00:01,000 --> 00:00:02,000\nHello from a.\n",
    );
    write_note(
        &calls,
        "b/call.srt",
        "1\n00:00:01,000 --> 00:00:02,000\nHello from b.\n",
    );
    let call_args = aom_args(calls.to_str().unwrap(), &[]);
    let call_refs: Vec<&str> = call_args.iter().map(String::as_str).collect();
    let call_rows = lines_ok(&call_refs);
    assert_distinct(&call_rows, "call.srt");
    let call_titles: BTreeMap<String, String> = call_rows
        .iter()
        .map(|row| {
            (
                row["file"].as_str().unwrap().to_string(),
                row["ontology"]["source"]["title"]
                    .as_str()
                    .unwrap()
                    .to_string(),
            )
        })
        .collect();
    assert_eq!(
        call_titles,
        BTreeMap::from([
            ("a/call.srt".into(), "a/call.srt".into()),
            ("b/call.srt".into(), "b/call.srt".into()),
        ])
    );

    let loose = tmp.path().join("loose");
    write_note(&loose, "Meeting.md", "Root meeting.\n");
    write_note(&loose, "Archive/Meeting.md", "Archived [[Meeting]].\n");
    let loose_args = aom_args(loose.to_str().unwrap(), &[]);
    let loose_refs: Vec<&str> = loose_args.iter().map(String::as_str).collect();
    let loose_rows = lines_ok(&loose_refs);
    assert_distinct(&loose_rows, "two Meeting notes");
    let loose_titles: BTreeMap<String, String> = loose_rows
        .iter()
        .map(|row| {
            (
                row["file"].as_str().unwrap().to_string(),
                row["ontology"]["source"]["title"]
                    .as_str()
                    .unwrap()
                    .to_string(),
            )
        })
        .collect();
    assert_eq!(
        loose_titles,
        BTreeMap::from([
            ("Archive/Meeting.md".into(), "Archive/Meeting.md".into()),
            ("Meeting.md".into(), "Meeting".into()),
        ])
    );
    for row in &loose_rows {
        assert!(
            row["ontology"]["source"].get("original").is_none()
                || row["ontology"]["source"]["original"].is_null(),
            "no vault root: {}",
            row["file"]
        );
    }
}

fn passage_facts(doc: &Value) -> BTreeSet<(String, String, String, String)> {
    doc["passages"]
        .as_array()
        .unwrap()
        .iter()
        .map(|p| {
            let terms = p["terms"]
                .as_array()
                .unwrap()
                .iter()
                .map(|t| t.as_str().unwrap())
                .collect::<Vec<_>>()
                .join(",");
            (
                p["heading"].as_str().unwrap_or("").to_string(),
                p["locator"].as_str().unwrap().to_string(),
                terms,
                p["text"].as_str().unwrap().to_string(),
            )
        })
        .collect()
}

#[test]
fn merged_notes_keep_their_passages() {
    let vault = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/obsidian");
    let tmp = tempfile::tempdir().unwrap();
    let zip_path = tmp.path().join("vault.zip");
    std::fs::write(&zip_path, zip_of(&vault)).unwrap();
    let zip_args = aom_args(zip_path.to_str().unwrap(), &[]);
    let zip_refs: Vec<&str> = zip_args.iter().map(String::as_str).collect();
    let zip = json_ok(&zip_refs);

    let merge_args = aom_args(vault.to_str().unwrap(), &["--merge"]);
    let merge_refs: Vec<&str> = merge_args.iter().map(String::as_str).collect();
    let merged = json_ok(&merge_refs);

    let want: BTreeSet<(String, String, String, String)> = [
        (
            "Alpha",
            "Alpha.md, line 7",
            "Alpha",
            "Alpha links to [[Beta]] and [[Gamma|the gamma note]]. #active",
        ),
        (
            "Plan",
            "Alpha.md, lines 11-21",
            "Alpha",
            "See [[Beta#Goals]] for the goals.\n![[Gamma]]\nRead [the spec](Projects/Spec.md) too.\n`[[Inline Code]]` is not a link and `#nottag` is not a tag.\n\n```python\n# not a heading\nlink = \"[[Fenced Link]]\"\n```\n\nAlso see [[Missing Note]].",
        ),
        ("Beta", "Beta.md, line 3", "Beta", "Beta answers [[Alpha]]."),
        (
            "Goals",
            "Beta.md, line 7",
            "Beta",
            "Ship by Friday with [[Meeting]].",
        ),
        ("", "Gamma.md, line 5", "Gamma", "Gamma depends on [[Alpha]]."),
        (
            "Weekly meeting",
            "Meeting.md, line 2",
            "Meeting",
            "Root meeting notes.",
        ),
        (
            "",
            "Archive/Meeting.md, line 1",
            "Archive/Meeting",
            "Old meeting notes. #archive",
        ),
        (
            "",
            "Projects/Spec.md, line 4",
            "Spec",
            "Back to [alpha](../Alpha.md).",
        ),
    ]
    .into_iter()
    .map(|(h, l, t, text)| (h.to_string(), l.to_string(), t.to_string(), text.to_string()))
    .collect();

    assert_eq!(passage_facts(&zip), want, "zip");
    assert_eq!(passage_facts(&merged), want, "merge");
    let dropped = merged["meta"]["warnings"]
        .as_array()
        .unwrap()
        .iter()
        .any(|w| w.as_str().unwrap_or("").contains("passage"));
    assert!(!dropped, "warnings: {}", merged["meta"]["warnings"]);
}

#[test]
fn unique_names_are_unchanged() {
    let vault = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/obsidian");
    let spec = vault.join("Projects/Spec.md");
    let args = aom_args(
        spec.to_str().unwrap(),
        &["--vault-root", vault.to_str().unwrap()],
    );
    let refs: Vec<&str> = args.iter().map(String::as_str).collect();
    let doc = json_ok(&refs);
    assert_eq!(doc["source"]["title"], "Spec Document");
    assert_eq!(doc["source"]["kind"], "note");
    assert_eq!(doc["source"]["original"], "Projects/Spec.md");
    assert!(doc["source"].get("uri").is_none() || doc["source"]["uri"].is_null());
    assert_eq!(
        note_records(&doc),
        vec![
            ("Alpha".into(), "Alpha.md".into()),
            ("Spec".into(), "Projects/Spec.md".into()),
        ]
    );
    assert_eq!(
        passage_facts(&doc),
        BTreeSet::from([(
            String::new(),
            "line 4".into(),
            "Spec".into(),
            "Back to [alpha](../Alpha.md).".into(),
        )])
    );
    assert_eq!(
        concept_links(&doc).get("Spec").cloned().unwrap_or_default(),
        BTreeSet::from(["Alpha".to_string()])
    );

    let tmp = tempfile::tempdir().unwrap();
    let srt = "1\n00:00:01,000 --> 00:00:02,000\nOnly one cue.\n";
    write_note(tmp.path(), "intro.srt", srt);
    let file_args = aom_args(tmp.path().to_str().unwrap(), &[]);
    let file_refs: Vec<&str> = file_args.iter().map(String::as_str).collect();
    let rows = lines_ok(&file_refs);
    assert_eq!(rows.len(), 1);
    let source = &rows[0]["ontology"]["source"];
    assert_eq!(source["title"], "intro.srt");
    assert!(source.get("uri").is_none() || source["uri"].is_null());
    assert!(source.get("original").is_none() || source["original"].is_null());
    assert!(rows[0]["ontology"]["passages"]
        .as_array()
        .unwrap()
        .is_empty());
}

fn zip_of(dir: &Path) -> Vec<u8> {
    fn add(w: &mut zip::ZipWriter<Cursor<Vec<u8>>>, dir: &Path, root: &Path) {
        let mut names: Vec<PathBuf> = std::fs::read_dir(dir)
            .unwrap()
            .map(|e| e.unwrap().path())
            .filter(|p| {
                p.file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| !n.starts_with('.'))
            })
            .collect();
        names.sort();
        for p in names {
            if p.is_dir() {
                add(w, &p, root);
            } else {
                let rel = p
                    .strip_prefix(root)
                    .unwrap()
                    .to_string_lossy()
                    .replace('\\', "/");
                w.start_file(rel, zip::write::SimpleFileOptions::default())
                    .unwrap();
                w.write_all(&std::fs::read(&p).unwrap()).unwrap();
            }
        }
    }
    let mut w = zip::ZipWriter::new(Cursor::new(Vec::new()));
    add(&mut w, dir, dir);
    w.finish().unwrap().into_inner()
}

#[test]
fn folder_merge_uses_the_requested_source() {
    let tmp = tempfile::tempdir().unwrap();
    let notes = tmp.path().join("notes");
    write_note(&notes, "Meeting.md", "[[Alpha]]\n");
    let tables = tmp.path().join("tables");
    write_note(&tables, "a.csv", "name,value\nA,1\n");
    write_note(&tables, "b.csv", "name,value\nB,2\n");
    let uri = "https://wiki.example.com/team";
    for (path, flags, title) in [
        (
            notes.clone(),
            vec!["--merge", "--title", "Reports"],
            "Reports",
        ),
        (notes.clone(), vec!["--merge"], "notes"),
        (
            notes.join("Meeting.md"),
            vec!["--title", "Reports"],
            "Reports",
        ),
        (tables, vec!["--merge", "--title", "Reports"], "Reports"),
    ] {
        let mut args = aom_args(path.to_str().unwrap(), &["--source-uri", uri]);
        args.extend(flags.into_iter().map(String::from));
        let doc = json_ok(&args.iter().map(String::as_str).collect::<Vec<_>>());
        assert_eq!(doc["source"]["uri"], uri, "{path:?}");
        assert_eq!(doc["source"]["title"], title, "{path:?}");
    }
}
