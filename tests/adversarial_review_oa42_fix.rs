//! Counterexamples to OA-48 found after it merged: BOM-less UTF-16LE Korean CSVs that
//! NUL parity alone misreads (NFD Hangul from macOS, text full of `대`/`가`), and HTML
//! tables whose cells carry headings with quoted attributes holding `<` or `>`, or a
//! `<caption>`. Each team file must extract offline with no model call.
#![cfg(feature = "documents")]

use serde_json::Value;
use std::path::Path;
use std::process::Command;

use ontology_engine::config::PreprocessingConfig;
use ontology_engine::preprocess::preprocess_parts;

const TEAM: &str = "examples/team.csv";
const WANT: [&str; 3] = ["Alex Chen", "Naru Sol", "Developer Experience"];

fn offline_team(file: &Path) -> Vec<String> {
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
    let got: Vec<String> = doc["entities"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|e| e["properties"]["name"].as_str().map(String::from))
        .collect();
    for w in WANT {
        assert!(
            got.iter().any(|g| g == w),
            "{}: {w} missing from {got:?}",
            file.display()
        );
    }
    got
}

fn utf16(s: &str, le: bool) -> Vec<u8> {
    s.encode_utf16()
        .flat_map(|u| if le { u.to_le_bytes() } else { u.to_be_bytes() })
        .collect()
}

/// `s` with each Hangul syllable split into conjoining jamo (Unicode NFD), as macOS writes it.
fn nfd_hangul(s: &str) -> String {
    let mut out = String::new();
    for c in s.chars() {
        let u = c as u32;
        if (0xac00..=0xd7a3).contains(&u) {
            let i = u - 0xac00;
            out.push(char::from_u32(0x1100 + i / 588).unwrap());
            out.push(char::from_u32(0x1161 + i % 588 / 28).unwrap());
            if !i.is_multiple_of(28) {
                out.push(char::from_u32(0x11a7 + i % 28).unwrap());
            }
        } else {
            out.push(c);
        }
    }
    out
}

fn decoded(data: &[u8]) -> String {
    let parts = preprocess_parts(data, None, &PreprocessingConfig::default())
        .expect("BOM-less UTF-16 should decode");
    parts[0]
        .input
        .chunks
        .iter()
        .filter_map(|c| c.text.clone())
        .collect()
}

const KOREAN_ROWS: &str = "솔나루,디자이너,리뷰 콘솔,TypeScript,개발자 경험팀\n";
/// Korean only, with `대`, `가`, `저` (U+B300, U+AC00, U+C800) as often as commas.
const DENSE: &str = "대가저,대표,가대저,대가,저가대\n가저대,저대,대저가,가대,대가저\n";

#[test]
fn team_kr_utf16le_nfd_extracts_offline() {
    let dir = tempfile::tempdir().unwrap();
    let team = std::fs::read_to_string(TEAM).unwrap();
    let path = dir.path().join("team_kr_utf16le.csv");
    std::fs::write(
        &path,
        utf16(&nfd_hangul(&format!("{team}{KOREAN_ROWS}")), true),
    )
    .unwrap();
    offline_team(&path);
}

#[test]
fn utf16_nfd_korean_decodes_in_both_byte_orders() {
    let text = nfd_hangul(KOREAN_ROWS);
    for le in [true, false] {
        let got = decoded(&utf16(&text, le));
        assert!(got.contains(&nfd_hangul("솔나루")), "le={le}: {got:?}");
    }
}

#[test]
fn utf16_korean_dense_with_high_byte_nuls_decodes() {
    for le in [true, false] {
        let got = decoded(&utf16(DENSE, le));
        assert!(got.contains("대가저,대표"), "le={le}: {got:?}");
    }
}

#[test]
fn utf16_random_binary_is_still_rejected() {
    let cfg = PreprocessingConfig::default();
    let data: Vec<u8> = (0..1024u32)
        .flat_map(|i| [(i * 37 % 31) as u8, 0])
        .collect();
    assert!(preprocess_parts(&data, None, &cfg).is_err());
    let data: Vec<u8> = (0..1024u32)
        .flat_map(|i| [0, (i * 37 % 31) as u8])
        .collect();
    assert!(preprocess_parts(&data, None, &cfg).is_err());
    let data: Vec<u8> = (0..1024u32)
        .flat_map(|i| [(i * 131 % 256) as u8, if i % 3 == 0 { 0 } else { 0xd9 }])
        .collect();
    assert!(preprocess_parts(&data, None, &cfg).is_err());
}

fn team_html(
    name: &str,
    table_open: &str,
    cell: impl Fn(&str, &str) -> String,
) -> std::path::PathBuf {
    let team = std::fs::read_to_string(TEAM).unwrap();
    let mut html = format!("<html><body><h2 class=\"title\">Team</h2>{table_open}");
    for (i, line) in team.lines().enumerate() {
        let tag = if i == 0 { "th" } else { "td" };
        html.push_str("<tr class=\"row\">");
        for c in line.split(',') {
            html.push_str(&cell(tag, c));
        }
        html.push_str("</tr>\n");
    }
    html.push_str("</table></body></html>");
    let path = std::env::temp_dir().join(format!("oa49_{}_{name}", std::process::id()));
    std::fs::write(&path, html).unwrap();
    path
}

/// Builds one table cell from a tag name and its content.
type CellFn = Box<dyn Fn(&str, &str) -> String>;

#[test]
fn html_table_with_heading_and_attr_in_cell_extracts_offline() {
    let cases: [(&str, &str, CellFn); 4] = [
        (
            "team_attr.html",
            "<table>",
            Box::new(|t, c| format!("<{t} title='a<b'><h4 class=\"n\">{c}</h4></{t}>")),
        ),
        (
            "team_gt.html",
            "<table>",
            Box::new(|t, c| format!("<{t} data-x=\"a>b\"><h4>{c}</h4></{t}>")),
        ),
        (
            "team_lt.html",
            "<table>",
            Box::new(|t, c| format!("<{t}><h3 style=\"color:red\" title=\"x<y\">{c}</h3></{t}>")),
        ),
        (
            "team_caption.html",
            "<table border=1><caption>Team list</caption>",
            Box::new(|t, c| format!("<{t} align=left><h4 class=name>{c}</h4></{t}>")),
        ),
    ];
    for (name, open, cell) in cases {
        let path = team_html(name, open, cell);
        let got = offline_team(&path);
        let _ = std::fs::remove_file(&path);
        assert!(
            !got.iter().any(|g| g.contains('<') || g.contains('>')),
            "{name}: {got:?}"
        );
    }
}
