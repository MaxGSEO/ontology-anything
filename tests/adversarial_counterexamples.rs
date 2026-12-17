//! Counterexamples to OA-42 found after it merged: Korean UTF-16 without a BOM (few
//! NUL bytes), an unspaced `<` in body text or a `noscript`, and headings inside table
//! cells. Each must read the whole body, and the team files must extract offline.
#![cfg(feature = "documents")]

use serde_json::Value;
use std::path::Path;
use std::process::Command;

use ontology_engine::config::PreprocessingConfig;
use ontology_engine::preprocess::preprocess_parts;

const TEAM: &str = "examples/team.csv";
const WANT: [&str; 3] = ["Alex Chen", "Naru Sol", "Developer Experience"];

fn offline_team(file: &Path) {
    let args = [
        "extract",
        file.to_str().unwrap(),
        "--offline",
        "-s",
        "examples/team.schema.yaml",
        "-m",
        "strict",
    ];
    let out = Command::new(env!("CARGO_BIN_EXE_ontology-anything"))
        .args(args)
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

fn html_text(page: &str) -> String {
    let parts = preprocess_parts(
        page.as_bytes(),
        Some("text/html"),
        &PreprocessingConfig::default(),
    )
    .unwrap();
    parts[0]
        .input
        .chunks
        .iter()
        .filter_map(|c| c.text.as_deref())
        .collect::<Vec<_>>()
        .join("\n")
}

const KOREAN: &str = "이름,역할,프로젝트,조직\n솔나루,디자이너,리뷰콘솔,개발자경험팀\n박지민,엔지니어,온톨로지엔진,코어플랫폼팀\n";

#[test]
fn utf16le_korean_without_bom_or_charset_is_detected() {
    let cfg = PreprocessingConfig::default();
    for le in [true, false] {
        let parts = preprocess_parts(&utf16(KOREAN, le), None, &cfg)
            .expect("BOM-less UTF-16 Korean CSV should decode");
        let text: String = parts[0]
            .input
            .chunks
            .iter()
            .filter_map(|c| c.text.clone())
            .collect();
        assert!(
            text.contains("솔나루") && text.contains("코어플랫폼팀"),
            "le={le}: {text:?}"
        );
    }
}

#[test]
fn utf16_random_binary_is_still_rejected() {
    let cfg = PreprocessingConfig::default();
    // NULs only at odd offsets, like UTF-16LE, but the other bytes are noise.
    let data: Vec<u8> = (0..1024u32)
        .flat_map(|i| [(i * 37 % 31) as u8, 0])
        .collect();
    assert!(preprocess_parts(&data, None, &cfg).is_err());
    let data: Vec<u8> = (0..1024u32)
        .flat_map(|i| [(i * 131 % 256) as u8, if i % 3 == 0 { 0 } else { 0xd9 }])
        .collect();
    assert!(preprocess_parts(&data, None, &cfg).is_err());
}

#[test]
fn html_body_unspaced_less_than_script_does_not_drop_body() {
    let page = "<html><head><script>if(a<b){}</script></head><body><p>Compare a<b.</p><p>Then x<y and y>z.</p>\
        <p>Alice Park leads Project Atlas.</p></body></html>";
    let text = html_text(page);
    assert!(
        text.contains("Alice Park leads Project Atlas."),
        "body was dropped: {text:?}"
    );
    assert!(text.contains("Compare a<b."), "{text:?}");
    assert!(text.contains("Then x<y"), "{text:?}");
}

#[test]
fn html_noscript_with_less_than_does_not_drop_body() {
    let page = "<html><body><noscript>Needs JS if a<b</noscript><p>Alice Park leads Project Atlas.</p></body></html>";
    let text = html_text(page);
    assert_eq!(text, "Alice Park leads Project Atlas.");
}

#[test]
fn html_table_with_heading_in_cell_extracts_offline() {
    let team = std::fs::read_to_string(TEAM).unwrap();
    let dir = tempfile::tempdir().unwrap();
    for h in ["h1", "h4"] {
        let mut html = String::from("<html><body><h2>Team</h2><table>");
        for (i, line) in team.lines().enumerate() {
            let tag = if i == 0 { "th" } else { "td" };
            html.push_str("<tr>");
            for c in line.split(',') {
                html.push_str(&format!("<{tag}><{h}>{c}</{h}></{tag}>"));
            }
            html.push_str("</tr>\n");
        }
        html.push_str("</table></body></html>");
        let path = dir.path().join(format!("team_{h}.html"));
        std::fs::write(&path, html).unwrap();
        offline_team(&path);
    }
}
