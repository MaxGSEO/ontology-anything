//! Counterexamples to OA-37 found after it merged: BOM-less UTF-16 text, HTML tables
//! whose cells hold block tags, and a `<` inside a script. Each must run offline with
//! zero model calls and find the whole team.
#![cfg(feature = "documents")]

use serde_json::Value;
use std::path::Path;
use std::process::Command;

use ontology_engine::config::PreprocessingConfig;
use ontology_engine::preprocess::preprocess_parts;

const TEAM: &str = "examples/team.csv";
const WANT: [&str; 3] = ["Alex Chen", "Naru Sol", "Developer Experience"];

fn offline_team(file: &Path, extra: &[&str]) {
    let mut args = vec![
        "extract",
        file.to_str().unwrap(),
        "--offline",
        "-s",
        "examples/team.schema.yaml",
        "-m",
        "strict",
    ];
    args.extend_from_slice(extra);
    let out = Command::new(env!("CARGO_BIN_EXE_ontology-anything"))
        .args(&args)
        .env("NO_COLOR", "1")
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "{args:?} failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let doc: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(doc["meta"]["ai_calls"], 0, "{}", file.display());
    let got: Vec<&str> = doc["entities"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|e| e["properties"]["name"].as_str())
        .collect();
    for w in WANT {
        assert!(
            got.contains(&w),
            "{}: {w} missing from {got:?}",
            file.display()
        );
    }
}

fn utf16(s: &str, le: bool) -> Vec<u8> {
    s.encode_utf16()
        .flat_map(|u| if le { u.to_le_bytes() } else { u.to_be_bytes() })
        .collect()
}

/// The team table as HTML, each cell's value wrapped by `cell`.
fn team_html(head: &str, cell: impl Fn(&str) -> String) -> String {
    let team = std::fs::read_to_string(TEAM).unwrap();
    let mut html = format!("<html><head><title>Team</title>{head}</head><body><table>");
    for (i, line) in team.lines().enumerate() {
        let tag = if i == 0 { "th" } else { "td" };
        html.push_str("<tr>");
        for c in line.split(',') {
            html.push_str(&format!("<{tag}>{}</{tag}>", cell(c)));
        }
        html.push_str("</tr>\n");
    }
    html + "</table></body></html>"
}

#[test]
fn utf16le_without_bom_with_declared_charset_extracts_offline() {
    let dir = tempfile::tempdir().unwrap();
    let team = std::fs::read_to_string(TEAM).unwrap();
    for (name, le, ct) in [
        ("nobom_utf16le.csv", true, "text/csv; charset=utf-16le"),
        ("nobom_utf16be.csv", false, "text/csv; charset=UTF-16BE"),
    ] {
        let path = dir.path().join(name);
        std::fs::write(&path, utf16(&team, le)).unwrap();
        offline_team(&path, &["--content-type", ct]);
    }
}

#[test]
fn utf16_without_bom_or_charset_is_detected_offline() {
    let dir = tempfile::tempdir().unwrap();
    let team = std::fs::read_to_string(TEAM).unwrap();
    for (name, le) in [("guess_le.csv", true), ("guess_be.csv", false)] {
        let path = dir.path().join(name);
        std::fs::write(&path, utf16(&team, le)).unwrap();
        offline_team(&path, &[]);
    }
}

#[test]
fn random_binary_with_nuls_is_still_rejected() {
    let cfg = PreprocessingConfig::default();
    let data: Vec<u8> = (0..512u32)
        .flat_map(|i| [(i * 37 % 251) as u8, 0, 0, (i % 7) as u8])
        .collect();
    assert!(preprocess_parts(&data, None, &cfg).is_err());
}

#[test]
fn html_table_with_paragraphs_in_cells_extracts_offline() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("team_p.html");
    std::fs::write(&path, team_html("", |c| format!("<p>{c}</p>"))).unwrap();
    offline_team(&path, &[]);
    let path = dir.path().join("team_div.html");
    std::fs::write(
        &path,
        team_html("", |c| format!("<div><span>{c}</span><br></div>")),
    )
    .unwrap();
    offline_team(&path, &[]);
}

#[test]
fn html_script_with_less_than_does_not_drop_body() {
    let cfg = PreprocessingConfig::default();
    let page =
        b"<html><head><script>if (a<b && c <d) { x('</p>') }</script><style>p>b{}</style></head>\
        <body><p>Alice Park leads Project Atlas.</p><p>3 < 5 and 7 > 2.</p></body></html>";
    let parts = preprocess_parts(page, Some("text/html"), &cfg).unwrap();
    let text = parts[0].input.chunks[0].text.as_deref().unwrap();
    assert_eq!(text, "Alice Park leads Project Atlas.\n\n3 < 5 and 7 > 2.");

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("team_script.html");
    std::fs::write(
        &path,
        team_html("<SCRIPT>for (i=0;i<n;i++) {}</SCRIPT>", str::to_string),
    )
    .unwrap();
    offline_team(&path, &[]);
}
