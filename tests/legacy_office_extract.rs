//! Office 97-2003 files given to `extract --offline` inside a folder and inside a ZIP:
//! a real Word 97 `.doc` with a table (made by macOS `textutil`) and an Excel 97 `.xls`
//! built record by record. Neither may be skipped, and both must give located facts
//! with zero model calls.
#![cfg(feature = "documents")]

#[path = "../crates/oa-convert/tests/fixtures/mod.rs"]
mod fixtures;

use serde_json::Value;
use std::path::Path;
use std::process::Command;

const TEAM_DOC: &[u8] = include_bytes!("../crates/oa-convert/tests/fixtures/legacy/team-ko.doc");

/// `examples/team.csv` as an `.xls` workbook.
fn team_xls() -> Vec<u8> {
    let csv = std::fs::read_to_string("examples/team.csv").unwrap();
    let rows: Vec<Vec<&str>> = csv.lines().map(|l| l.split(',').collect()).collect();
    let rows: Vec<&[&str]> = rows.iter().map(Vec::as_slice).collect();
    fixtures::xls(&[("Team", &rows)])
}

fn extract(input: &Path) -> Vec<Value> {
    let out = Command::new(env!("CARGO_BIN_EXE_ontology-anything"))
        .args(["extract"])
        .arg(input)
        .args([
            "--offline",
            "--schema",
            "examples/team.schema.yaml",
            "-m",
            "strict",
        ])
        .env("NO_COLOR", "1")
        .env_remove("OPENROUTER_API_KEY")
        .output()
        .unwrap();
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "{input:?} failed:\n{stderr}");
    assert!(
        !stderr.contains("unsupported file type"),
        "{input:?}: a file was skipped:\n{stderr}"
    );
    let stdout = String::from_utf8_lossy(&out.stdout);
    // A folder prints JSON Lines (`{"file", "ontology"}`); a single file one document.
    stdout
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| serde_json::from_str::<Value>(l).unwrap_or_else(|e| panic!("{e}: {l}")))
        .map(|v| v.get("ontology").cloned().unwrap_or(v))
        .collect()
}

fn check(doc: &Value, label: &str, locator: &str) -> Vec<String> {
    assert_eq!(doc["meta"]["ai_calls"], 0, "{label}");
    let warnings = doc["meta"]["warnings"]
        .as_array()
        .cloned()
        .unwrap_or_default();
    assert!(
        !warnings
            .iter()
            .any(|w| w.as_str().unwrap_or("").contains("skipped")),
        "{label}: {warnings:?}"
    );
    let entities = doc["entities"].as_array().expect("entities");
    assert!(!entities.is_empty(), "{label} extracted no entities");
    for e in entities {
        let p = &e["provenance"][0];
        assert!(
            !p[locator].is_null(),
            "{label}: {} has no {locator} in {p}",
            e["properties"]["name"]
        );
    }
    let names: Vec<String> = entities
        .iter()
        .filter_map(|e| e["properties"]["name"].as_str().map(str::to_string))
        .collect();
    let name_of = |id: &str| {
        entities
            .iter()
            .find(|e| e["id"] == id)
            .and_then(|e| e["properties"]["name"].as_str())
            .unwrap_or_default()
            .to_string()
    };
    let rels: Vec<(String, String, String)> = doc["relations"]
        .as_array()
        .unwrap()
        .iter()
        .map(|r| {
            (
                name_of(r["source_id"].as_str().unwrap()),
                r["type"].as_str().unwrap().to_string(),
                name_of(r["target_id"].as_str().unwrap()),
            )
        })
        .collect();
    assert!(
        rels.contains(&("Alex Chen".into(), "LEADS".into(), "Ontology Engine".into())),
        "{label}: {rels:?}"
    );
    names
}

#[test]
fn doc_and_xls_in_a_folder_and_a_zip_extract_offline_without_skips() {
    let dir = tempfile::tempdir().unwrap();
    let folder = dir.path().join("inbox");
    std::fs::create_dir(&folder).unwrap();
    std::fs::write(folder.join("team-ko.doc"), TEAM_DOC).unwrap();
    std::fs::write(folder.join("team.xls"), team_xls()).unwrap();

    // Folder: one JSON line per file, in name order.
    let docs = extract(&folder);
    assert_eq!(docs.len(), 2, "both files are read: {docs:?}");
    let doc_names = check(&docs[0], "folder team-ko.doc", "paragraph");
    assert!(doc_names.iter().any(|n| n == "솔나루"), "{doc_names:?}");
    // The empty language cell of Priya's row does not shift her organization.
    assert!(doc_names.iter().any(|n| n == "Priya Natarajan"));
    let xls_names = check(&docs[1], "folder team.xls", "sheet");
    assert!(xls_names.iter().any(|n| n == "Naru Sol"), "{xls_names:?}");
    let cell = &docs[1]["entities"][0]["provenance"][0];
    assert_eq!(cell["sheet"], "Team");
    assert!(cell["cell_range"].as_str().is_some(), "{cell}");

    // ZIP: both entries read, each fact naming its entry.
    let zip = fixtures::zip_bytes(&[
        ("reports/team-ko.doc", TEAM_DOC),
        ("sheets/team.xls", &team_xls()),
    ]);
    let zip_path = dir.path().join("bundle.zip");
    std::fs::write(&zip_path, zip).unwrap();
    let docs = extract(&zip_path);
    assert_eq!(docs.len(), 1);
    let doc = &docs[0];
    check(doc, "zip", "file");
    let mut by_file: Vec<(String, bool, bool)> = doc["entities"]
        .as_array()
        .unwrap()
        .iter()
        .map(|e| {
            let p = &e["provenance"][0];
            (
                p["file"].as_str().unwrap_or_default().to_string(),
                p["paragraph"].is_u64(),
                p["sheet"].is_string(),
            )
        })
        .collect();
    by_file.sort();
    by_file.dedup();
    assert!(
        by_file.contains(&("reports/team-ko.doc".into(), true, false)),
        "{by_file:?}"
    );
    assert!(
        by_file.contains(&("sheets/team.xls".into(), false, true)),
        "{by_file:?}"
    );
}
