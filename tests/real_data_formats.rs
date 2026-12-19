//! Real-data verification suite for OA-149:
//! 1. New formats: ODS, ODP, TAR/TAR.GZ, SQLite 3 (via real `sqlite3`), MBOX, RSS/Atom,
//!    BibTeX, KML, Telegram JSON, SQL DDL/views, and C/C++/C#/Kotlin/Swift source code.
//! 2. Existing format fixes verified on real data: DOCX/PPTX/HWP/HWPX tables offline,
//!    EUC-KR/Shift_JIS EML decoding, XLSX Excel serial dates, Quoted-Printable vCard,
//!    iCalendar VTODO, WhatsApp ISO dates, KakaoTalk macOS CSV, XML/TOML folder discovery,
//!    and real repository files (Rust, Python, CSV, PDF gold tables).
//! 3. Folder `--merge` unified ontologizing with cross-file identity linking across all 7
//!    output formats.
#![cfg(feature = "documents")]

#[path = "../crates/oa-convert/tests/fixtures/mod.rs"]
mod fixtures;

use serde_json::Value;
use std::io::Write;
use std::path::Path;
use std::process::Command;
use std::sync::Arc;

use oa_convert::archive::ZipLimits;
use ontology_engine::api::OntologyEngine;
use ontology_engine::cli::{content_type_for, walk_inputs};
use ontology_engine::config::{EngineConfig, PreprocessingConfig};
use ontology_engine::preprocess::structured::{preprocess_archive, ArchiveKind, Walk};
use ontology_engine::provider::offline::OfflineProvider;
use ontology_engine::schema::{ExtractionOptions, OntologySchema, SchemaMode};

fn offline_engine() -> Arc<OntologyEngine> {
    std::env::remove_var("OPENROUTER_API_KEY");
    let engine = Arc::new(OntologyEngine::new(EngineConfig::default()).unwrap());
    engine.register_provider(Arc::new(OfflineProvider), true);
    engine
}

fn team_schema() -> OntologySchema {
    ontology_engine::cli::load_schema(Path::new("examples/team.schema.yaml")).unwrap()
}

fn cli_out(args: &[&str]) -> std::process::Output {
    Command::new(env!("CARGO_BIN_EXE_ontology-anything"))
        .args(args)
        .env("NO_COLOR", "1")
        .env_remove("OPENROUTER_API_KEY")
        .output()
        .unwrap()
}

fn cli_json(args: &[&str]) -> Value {
    let out = cli_out(args);
    assert!(
        out.status.success(),
        "{args:?} failed (status {:?}):\nstderr: {}",
        out.status.code(),
        String::from_utf8_lossy(&out.stderr)
    );
    serde_json::from_slice(&out.stdout).unwrap_or_else(|e| {
        panic!(
            "invalid JSON from {args:?}: {e}\nstdout: {}",
            String::from_utf8_lossy(&out.stdout)
        )
    })
}

fn entities(doc: &Value) -> &[Value] {
    doc["entities"].as_array().unwrap()
}

fn relations(doc: &Value) -> &[Value] {
    doc["relations"].as_array().unwrap()
}

fn entity<'a>(doc: &'a Value, ty: &str, name: &str) -> &'a Value {
    entities(doc)
        .iter()
        .find(|e| e["type"] == ty && e["properties"]["name"] == name)
        .unwrap_or_else(|| {
            let got: Vec<String> = entities(doc)
                .iter()
                .map(|e| format!("{}:{}", e["type"], e["properties"]["name"]))
                .collect();
            panic!("missing {ty}:{name:?} in {got:?}")
        })
}

fn has_rel(doc: &Value, ty: &str, src_name: &str, dst_name: &str) -> bool {
    let name_of = |id: &Value| {
        entities(doc)
            .iter()
            .find(|e| e["id"] == *id)
            .and_then(|e| e["properties"]["name"].as_str())
            .unwrap_or("")
    };
    relations(doc).iter().any(|r| {
        r["type"] == ty
            && name_of(&r["source_id"]) == src_name
            && name_of(&r["target_id"]) == dst_name
    })
}

fn assert_all_provenance_located(doc: &Value) {
    const KEYS: [&str; 12] = [
        "file",
        "line",
        "cell",
        "timestamp",
        "pointer",
        "paragraph",
        "page",
        "slide",
        "sheet",
        "cell_range",
        "char_start",
        "chunk_id",
    ];
    let mut n = 0usize;
    for fact in entities(doc).iter().chain(relations(doc).iter()) {
        let provs = fact["provenance"].as_array().unwrap();
        assert!(!provs.is_empty(), "fact lacks provenance: {fact}");
        for p in provs {
            assert!(
                KEYS.iter().any(|k| !p[k].is_null()),
                "provenance lacks locator: {p}"
            );
        }
        n += 1;
    }
    assert!(n > 0, "expected at least one fact");
}

// =======================================================================================
// 1. NEW FORMATS
// =======================================================================================

#[tokio::test]
async fn new_formats_ods_and_odp_extract_offline_with_locators() {
    let engine = offline_engine();

    // Multi-sheet ODS with repeated columns & date cell.
    let ods = fixtures::ods(
        "Q4 Staffing",
        &[
            (
                "Engineers",
                &[
                    &["person", "role", "project", "language", "organization"],
                    &[
                        "Alex Chen",
                        "CTO",
                        "Ontology Engine",
                        "Rust",
                        "Core Platform",
                    ],
                    &[
                        "Naru Sol",
                        "Designer",
                        "Review Console",
                        "TypeScript",
                        "DX Team",
                    ],
                ],
            ),
            (
                "Infra",
                &[
                    &["person", "role", "project", "language", "organization"],
                    &["Minho Seo", "SRE", "Spooler", "Rust", "Storage Team"],
                ],
            ),
        ],
    );
    let opts = ExtractionOptions {
        schema_mode: SchemaMode::Strict,
        ontology_schema: Some(team_schema()),
        ..Default::default()
    };
    let doc = engine
        .extract_sync(&ods, "staff.ods".into(), None, opts.clone())
        .await
        .unwrap();
    assert_eq!(doc["meta"]["ai_calls"], 0);
    let alex = entity(&doc, "Person", "Alex Chen");
    assert_eq!(alex["provenance"][0]["sheet"], "Engineers");
    assert!(alex["provenance"][0]["cell_range"].is_string());
    let minho = entity(&doc, "Person", "Minho Seo");
    assert_eq!(minho["provenance"][0]["sheet"], "Infra");

    // ODP with slide table + speaker notes.
    let odp = fixtures::odp(
        "Kickoff Deck",
        &[(
            &["Team Roster"],
            &[
                &["person", "role", "project", "language", "organization"],
                &[
                    "Alex Chen",
                    "CTO",
                    "Ontology Engine",
                    "Rust",
                    "Core Platform",
                ],
            ],
            Some("Speaker note about launch."),
        )],
    );
    // Converter keeps slide body, table, and notes segments with exact locators.
    let conv = oa_convert::convert(&odp, None).unwrap();
    assert_eq!(conv.format, oa_convert::Format::Odp);
    assert!(conv
        .segments
        .iter()
        .any(|s| s.role == oa_convert::Role::Notes
            && s.locator.slide == Some(1)
            && s.locator.section.as_deref() == Some("notes")));
    assert!(conv
        .segments
        .iter()
        .any(|s| s.role == oa_convert::Role::Table && s.locator.slide == Some(1)));

    // Engine extracts the slide table offline with zero model calls!
    let doc_odp = engine
        .extract_sync(&odp, "deck.odp".into(), None, opts)
        .await
        .unwrap();
    assert_eq!(doc_odp["meta"]["ai_calls"], 0);
    let alex_odp = entity(&doc_odp, "Person", "Alex Chen");
    assert_eq!(alex_odp["provenance"][0]["slide"], 1);
}

#[tokio::test]
async fn new_formats_tar_and_tar_gz_real_archives_and_security_limits() {
    let dir = tempfile::tempdir().unwrap();
    let tar_path = dir.path().join("mixed.tar");
    let tgz_path = dir.path().join("mixed.tar.gz");

    // Create real TAR and TAR.GZ archives using the system `tar` binary (includes PAX headers on macOS!).
    let st1 = Command::new("tar")
        .args([
            "-cf",
            tar_path.to_str().unwrap(),
            "-C",
            "examples/mixed",
            ".",
        ])
        .status()
        .expect("tar installed");
    assert!(st1.success());
    let st2 = Command::new("tar")
        .args([
            "-czf",
            tgz_path.to_str().unwrap(),
            "-C",
            "examples/mixed",
            ".",
        ])
        .status()
        .expect("tar installed");
    assert!(st2.success());

    for path in [&tar_path, &tgz_path] {
        let doc = cli_json(&["extract", path.to_str().unwrap(), "--offline"]);
        assert_eq!(doc["meta"]["ai_calls"], 0);
        assert_all_provenance_located(&doc);
        let priya = entity(&doc, "Person", "Priya Natarajan");
        let files: Vec<&str> = priya["provenance"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(|p| p["file"].as_str())
            .collect();
        assert!(
            files.contains(&"launch.ics")
                && files.contains(&"team.vcf")
                && files.contains(&"standup.txt"),
            "{}: expected cross-file provenance, got {files:?}",
            path.display()
        );
        assert!(has_rel(&doc, "WORKS_AT", "Priya Natarajan", "Acme Labs"));
        assert!(has_rel(
            &doc,
            "CALLS",
            "verifier.verify",
            "engine.quotes.locate"
        ));
    }

    // Nested archive: TAR.GZ inside ZIP.
    let inner_tgz = std::fs::read(&tgz_path).unwrap();
    let outer_zip = fixtures::zip_bytes(&[("bundle/mixed.tar.gz", &inner_tgz)]);
    let engine = offline_engine();
    let nested = engine
        .extract_sync(
            &outer_zip,
            "outer.zip".into(),
            None,
            ExtractionOptions::default(),
        )
        .await
        .unwrap();
    assert_eq!(nested["meta"]["ai_calls"], 0);
    let priya = entity(&nested, "Person", "Priya Natarajan");
    assert!(priya["provenance"]
        .as_array()
        .unwrap()
        .iter()
        .any(|p| p["file"]
            .as_str()
            .is_some_and(|f| f.starts_with("bundle/mixed.tar.gz/"))));

    // Security guards: path traversal (`../`) skipped and gzip bomb rejected.
    let evil_tar = fixtures::tar_bytes(&[
        ("../etc/passwd", b"root:x:0:0"),
        (
            "safe.vcf",
            b"BEGIN:VCARD\nVERSION:3.0\nFN:Safe User\nEND:VCARD\n",
        ),
    ]);
    let cfg = PreprocessingConfig::default();
    let mut walk = Walk::new();
    let parts = preprocess_archive(&evil_tar, ArchiveKind::Tar, None, &cfg, &mut walk).unwrap();
    assert_eq!(parts.len(), 1);
    assert!(
        parts[0].warnings.iter().any(|w| w.contains("unsafe path")),
        "{:?}",
        parts[0].warnings
    );

    // Gzip bomb: 2 MB of zeros compresses to ~2 KB (ratio > 500:1 > limit 250:1).
    let zeros = vec![0u8; 2 << 20];
    let bomb_tar = fixtures::tar_bytes(&[("zeros.txt", &zeros)]);
    let mut gz = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::best());
    gz.write_all(&bomb_tar).unwrap();
    let bomb_gz = gz.finish().unwrap();
    let mut bomb_walk = Walk::with_limits(ZipLimits {
        max_ratio: 50,
        ..ZipLimits::default()
    });
    let err = preprocess_archive(&bomb_gz, ArchiveKind::TarGz, None, &cfg, &mut bomb_walk)
        .unwrap_err()
        .to_string();
    assert!(
        err.contains("gzip bomb") || err.contains("compression ratio"),
        "{err}"
    );
}

#[test]
fn new_formats_sqlite3_real_db_btree_overflow_and_foreign_keys() {
    let dir = tempfile::tempdir().unwrap();
    let db_path = dir.path().join("company.sqlite");

    // Build a real SQLite 3 database with `sqlite3`:
    // - Multiple tables with INTEGER PRIMARY KEY and FOREIGN KEY ... REFERENCES
    // - > 220 rows to force interior + leaf B-tree pages (0x05 + 0x0d)
    // - 6,000+ byte UTF-8 + Korean description to force overflow page chains
    // - A SQL VIEW and an empty table with a schema-level FK
    let mut sql = String::from(
        "PRAGMA page_size = 1024;\n\
         CREATE TABLE organizations (id INTEGER PRIMARY KEY, name TEXT NOT NULL, city TEXT);\n\
         CREATE TABLE employees (id INTEGER PRIMARY KEY, name TEXT NOT NULL, email TEXT, org_id INTEGER REFERENCES organizations(id), bio TEXT);\n\
         CREATE TABLE projects (id INTEGER PRIMARY KEY, title TEXT NOT NULL, lead_id INTEGER, FOREIGN KEY (lead_id) REFERENCES employees(id));\n\
         CREATE TABLE audits (id INTEGER PRIMARY KEY, project_id INTEGER REFERENCES projects(id));\n\
         CREATE VIEW active_projects AS SELECT p.title, e.name FROM projects p JOIN employees e ON p.lead_id = e.id;\n\
         INSERT INTO organizations (id, name, city) VALUES (1, 'Acme Labs', 'Seoul'), (2, 'Borealis', 'Berlin');\n",
    );
    let long_korean_bio = format!("온톨로지 엔진 아키텍트 - {}", "실제데이터검증 ".repeat(350));
    sql.push_str(&format!(
        "INSERT INTO employees (id, name, email, org_id, bio) VALUES (1, 'Alice Park', 'alice@acme.example', 1, '{}');\n",
        long_korean_bio.replace('\'', "''")
    ));
    for i in 2..=220 {
        let org = if i % 2 == 0 { 1 } else { 2 };
        sql.push_str(&format!(
            "INSERT INTO employees (id, name, email, org_id, bio) VALUES ({i}, 'Engineer {i}', 'eng{i}@acme.example', {org}, 'Member {i}');\n"
        ));
    }
    sql.push_str(
        "INSERT INTO projects (id, title, lead_id) VALUES (10, 'Ontology Engine', 1), (11, 'Spooler', 2);\n",
    );

    let st = Command::new("sqlite3")
        .arg(&db_path)
        .arg(&sql)
        .status()
        .expect("sqlite3 installed");
    assert!(st.success(), "sqlite3 creation failed");

    let doc = cli_json(&["extract", db_path.to_str().unwrap(), "--offline"]);
    assert_eq!(doc["meta"]["ai_calls"], 0);
    assert_eq!(doc["meta"]["route"], "deterministic");
    assert_all_provenance_located(&doc);

    let alice = entity(&doc, "Employee", "Alice Park");
    assert_eq!(alice["properties"]["email"], "alice@acme.example");
    assert!(
        alice["properties"]["bio"]
            .as_str()
            .unwrap_or("")
            .starts_with("온톨로지 엔진 아키텍트"),
        "overflow Korean text should decode cleanly: {:?}",
        alice["properties"]["bio"]
    );
    assert_eq!(alice["provenance"][0]["sheet"], "employees");
    assert_eq!(alice["provenance"][0]["line"], 1);

    // Interior B-tree rows past page 1 must all be present.
    let _ = entity(&doc, "Employee", "Engineer 220");
    let _ = entity(&doc, "Organization", "Acme Labs");
    let _ = entity(&doc, "Project", "Ontology Engine");
    let _ = entity(&doc, "View", "active_projects");
    let _ = entity(&doc, "Table", "audits");

    // Foreign-key relations between real row entities.
    assert!(has_rel(&doc, "HAS_ORG", "Alice Park", "Acme Labs"));
    assert!(has_rel(&doc, "HAS_LEAD", "Ontology Engine", "Alice Park"));
    assert!(has_rel(&doc, "HAS_LEAD", "Spooler", "Engineer 2"));
    assert!(has_rel(&doc, "REFERENCES", "audits", "projects"));
}

#[tokio::test]
async fn new_formats_mbox_feeds_bibtex_kml_and_telegram() {
    let engine = offline_engine();

    // 1. MBOX email thread with RFC 2047 subject, Cc, In-Reply-To, and MIME attachment.
    let mbox = "\
From alice@acme.example Mon Dec 14 09:00:00 2026\n\
From: Alice Park <alice@acme.example>\n\
To: Priya Natarajan <priya@acme.example>\n\
Cc: Mateo Alvarez <mateo@acme.example>\n\
Subject: =?UTF-8?B?7Jio7Yao66Gc7KeAIOy2nOyLnA==?=\n\
Date: Mon, 14 Dec 2026 09:00:00 +0000\n\
Message-ID: <m1@acme.example>\n\
MIME-Version: 1.0\n\
Content-Type: multipart/mixed; boundary=\"bnd\"\n\
\n\
--bnd\n\
Content-Type: text/plain; charset=utf-8\n\
\n\
Launching today.\n\
--bnd\n\
Content-Type: application/pdf; name=\"roadmap.pdf\"\n\
Content-Disposition: attachment; filename=\"roadmap.pdf\"\n\
\n\
%PDF-1.4\n\
--bnd--\n\
\n\
From priya@acme.example Mon Dec 14 09:20:00 2026\n\
From: Priya Natarajan <priya@acme.example>\n\
To: Alice Park <alice@acme.example>\n\
Subject: Re: Launch\n\
Date: Mon, 14 Dec 2026 09:20:00 +0000\n\
Message-ID: <m2@acme.example>\n\
In-Reply-To: <m1@acme.example>\n\
\n\
Approved.\n";
    let doc = engine
        .extract_sync(
            mbox.as_bytes(),
            "inbox.mbox".into(),
            None,
            ExtractionOptions::default(),
        )
        .await
        .unwrap();
    assert_eq!(doc["meta"]["ai_calls"], 0);
    assert_all_provenance_located(&doc);
    let _ = entity(&doc, "Email", "온톨로지 출시");
    let _ = entity(&doc, "Document", "roadmap.pdf");
    assert!(has_rel(&doc, "SENT", "Alice Park", "온톨로지 출시"));
    assert!(has_rel(&doc, "SENT_TO", "온톨로지 출시", "Priya Natarajan"));
    assert!(has_rel(&doc, "CC", "온톨로지 출시", "Mateo Alvarez"));
    assert!(has_rel(
        &doc,
        "HAS_ATTACHMENT",
        "온톨로지 출시",
        "roadmap.pdf"
    ));
    assert!(has_rel(&doc, "REPLIES_TO", "Re: Launch", "온톨로지 출시"));

    // 2. RSS 2.0 and Atom feeds (including content-sniffed generic `.xml`).
    let atom = r#"<?xml version="1.0" encoding="utf-8"?>
<feed xmlns="http://www.w3.org/2005/Atom">
  <title>Ontology Weekly</title>
  <link href="https://ontology.example" rel="alternate"/>
  <entry>
    <id>tag:ontology.example,2026:1</id>
    <title>Pure Rust SQLite Reader</title>
    <link href="https://ontology.example/sqlite" rel="alternate"/>
    <published>2026-12-13T09:00:00Z</published>
    <author><name>Alice Park</name></author>
    <category term="Rust"/>
  </entry>
</feed>"#;
    let doc = engine
        .extract_sync(
            atom.as_bytes(),
            "feed.xml".into(),
            Some("application/xml".into()),
            ExtractionOptions::default(),
        )
        .await
        .unwrap();
    assert_eq!(doc["meta"]["ai_calls"], 0);
    assert_all_provenance_located(&doc);
    assert!(has_rel(
        &doc,
        "PUBLISHED",
        "Ontology Weekly",
        "Pure Rust SQLite Reader"
    ));
    assert!(has_rel(
        &doc,
        "AUTHORED_BY",
        "Pure Rust SQLite Reader",
        "Alice Park"
    ));
    assert!(has_rel(
        &doc,
        "TAGGED_WITH",
        "Pure Rust SQLite Reader",
        "Rust"
    ));

    // 3. BibTeX bibliography.
    let bib = r#"
@string{neurips = "Advances in Neural Information Processing Systems"}
@inproceedings{chen2026kg,
  title = {{Verified} Knowledge Graphs from Any File},
  author = {Chen, Alex and Natarajan, Priya},
  booktitle = neurips,
  publisher = {Curran Associates},
  year = {2026},
  doi = {10.5555/oa.2026.01}
}
"#;
    let doc = engine
        .extract_sync(
            bib.as_bytes(),
            "refs.bib".into(),
            None,
            ExtractionOptions::default(),
        )
        .await
        .unwrap();
    assert_eq!(doc["meta"]["ai_calls"], 0);
    assert_all_provenance_located(&doc);
    let pub_ent = entity(
        &doc,
        "Publication",
        "Verified Knowledge Graphs from Any File",
    );
    assert_eq!(pub_ent["properties"]["doi"], "10.5555/oa.2026.01");
    assert!(has_rel(
        &doc,
        "AUTHORED",
        "Alex Chen",
        "Verified Knowledge Graphs from Any File"
    ));
    assert!(has_rel(
        &doc,
        "AUTHORED",
        "Priya Natarajan",
        "Verified Knowledge Graphs from Any File"
    ));
    assert!(has_rel(
        &doc,
        "PUBLISHED_IN",
        "Verified Knowledge Graphs from Any File",
        "Advances in Neural Information Processing Systems"
    ));
    assert!(has_rel(
        &doc,
        "PUBLISHED_BY",
        "Verified Knowledge Graphs from Any File",
        "Curran Associates"
    ));

    // 4. KML geographic data with point-in-polygon `LOCATED_IN`.
    let kml = r#"<?xml version="1.0" encoding="UTF-8"?>
<kml xmlns="http://www.opengis.net/kml/2.2">
  <Document>
    <name>Seoul Campus</name>
    <Placemark>
      <name>Campus Zone</name>
      <Polygon><outerBoundaryIs><LinearRing><coordinates>
        126.9,37.4,0 127.1,37.4,0 127.1,37.6,0 126.9,37.6,0 126.9,37.4,0
      </coordinates></LinearRing></outerBoundaryIs></Polygon>
    </Placemark>
    <Placemark>
      <name>Main Lab</name>
      <Point><coordinates>127.0,37.5,42</coordinates></Point>
    </Placemark>
    <Placemark>
      <name>Shuttle Route</name>
      <LineString><coordinates>126.95,37.5,0 127.05,37.5,0</coordinates></LineString>
    </Placemark>
  </Document>
</kml>"#;
    let doc = engine
        .extract_sync(
            kml.as_bytes(),
            "campus.kml".into(),
            None,
            ExtractionOptions::default(),
        )
        .await
        .unwrap();
    assert_eq!(doc["meta"]["ai_calls"], 0);
    assert_all_provenance_located(&doc);
    assert!(has_rel(&doc, "CONTAINS", "Seoul Campus", "Main Lab"));
    assert!(has_rel(&doc, "LOCATED_IN", "Main Lab", "Campus Zone"));
    let route = entity(&doc, "Place", "Shuttle Route");
    assert!(route["properties"]["length_km"].as_f64().unwrap() > 5.0);

    // 5. Telegram Desktop JSON export (auto-sniffed from plain `.json`).
    let tg = r#"{
      "name": "Core Engineering",
      "type": "private_group",
      "id": 99901,
      "messages": [
        {"id": 1, "type": "service", "date": "2026-12-14T08:59:00", "actor": "Alex Chen", "text": ""},
        {"id": 2, "type": "message", "date": "2026-12-14T09:00:00", "from": "Alex Chen", "text": "Build is green."},
        {"id": 3, "type": "message", "date": "2026-12-14T09:02:00", "from": "Naru Sol", "reply_to_message_id": 2,
         "text": ["Thanks ", {"type": "mention", "text": "@Alex Chen"}, "!"]}
      ]
    }"#;
    let doc = engine
        .extract_sync(
            tg.as_bytes(),
            "result.json".into(),
            Some("application/json".into()),
            ExtractionOptions::default(),
        )
        .await
        .unwrap();
    assert_eq!(doc["meta"]["ai_calls"], 0);
    assert_all_provenance_located(&doc);
    assert!(has_rel(&doc, "REPLIED_TO", "Naru Sol", "Alex Chen"));
    assert!(has_rel(
        &doc,
        "PARTICIPATES_IN",
        "Naru Sol",
        "Core Engineering"
    ));
    assert!(relations(&doc).iter().any(|r| r["type"] == "MENTIONS"));
}

#[tokio::test]
async fn new_formats_sql_and_five_new_code_languages() {
    let engine = offline_engine();

    // SQL DDL + View
    let sql = "\
CREATE TABLE customers (\n\
  id INT PRIMARY KEY,\n\
  name TEXT NOT NULL\n\
);\n\
CREATE TABLE orders (\n\
  id INT PRIMARY KEY,\n\
  customer_id INT REFERENCES customers(id)\n\
);\n\
CREATE VIEW customer_orders AS\n\
  SELECT o.id, c.name FROM orders o JOIN customers c ON o.customer_id = c.id;\n";
    let doc = engine
        .extract_sync(
            sql.as_bytes(),
            "schema.sql".into(),
            None,
            ExtractionOptions::default(),
        )
        .await
        .unwrap();
    assert_eq!(doc["meta"]["ai_calls"], 0);
    assert_all_provenance_located(&doc);
    assert!(has_rel(&doc, "REFERENCES", "orders", "customers"));
    assert!(has_rel(&doc, "READS_FROM", "customer_orders", "orders"));
    assert!(has_rel(&doc, "READS_FROM", "customer_orders", "customers"));

    // 5 new source code languages: C, C++, C#, Kotlin, Swift
    type CodeCase<'a> = (&'a str, &'a str, (&'a str, &'a str), (&'a str, &'a str));
    let cases: &[CodeCase<'_>] = &[
        (
            "engine/hash.c",
            "#include <stdint.h>\n#include \"util.h\"\nint mix(int x) { return x + 1; }\nint digest(int x) { return mix(x); }\n",
            ("engine/hash.digest", "engine/hash.mix"),
            ("engine/hash", "util.h"),
        ),
        (
            "engine/graph.cpp",
            "#include <vector>\nclass Graph : public BaseGraph {\npublic:\n  void add() { normalize(); }\n  void normalize() {}\n};\n",
            ("engine/graph.Graph.add", "engine/graph.Graph.normalize"),
            ("engine/graph", "vector"),
        ),
        (
            "Engine/Ledger.cs",
            "using System.Collections;\nnamespace Acme.Engine {\n  public class Ledger : BaseBook {\n    public void Post() { Verify(); }\n    private void Verify() {}\n  }\n}\n",
            ("Acme.Engine.Ledger.Post", "Acme.Engine.Ledger.Verify"),
            ("Acme.Engine", "System.Collections"),
        ),
        (
            "Ledger.kt",
            "package acme.ledger\nimport acme.crypto.Signer\nclass Ledger : Book {\n  fun post() { verify() }\n  fun verify() {}\n}\n",
            ("acme.ledger.Ledger.post", "acme.ledger.Ledger.verify"),
            ("acme.ledger", "acme.crypto"),
        ),
        (
            "Sources/Ledger.swift",
            "import Foundation\nclass Ledger: Book {\n  func post() { verify() }\n  func verify() {}\n}\n",
            ("Sources/Ledger.Ledger.post", "Sources/Ledger.Ledger.verify"),
            ("Sources/Ledger", "Foundation"),
        ),
    ];
    for (file, src, (caller, callee), (module, imp)) in cases {
        let ct = content_type_for(Path::new(file)).map(str::to_string);
        let doc = engine
            .extract_sync(
                src.as_bytes(),
                (*file).into(),
                ct,
                ExtractionOptions::default(),
            )
            .await
            .unwrap_or_else(|e| panic!("{file}: {e}"));
        assert_eq!(doc["meta"]["ai_calls"], 0, "{file}");
        assert_all_provenance_located(&doc);
        assert!(
            has_rel(&doc, "CALLS", caller, callee),
            "{file}: missing CALLS {caller} -> {callee}"
        );
        assert!(
            has_rel(&doc, "IMPORTS", module, imp),
            "{file}: missing IMPORTS {module} -> {imp}"
        );
    }
}

// =======================================================================================
// 2. EXISTING FORMAT VERIFICATION & REAL-DATA BUG FIXES
// =======================================================================================

#[tokio::test]
async fn existing_formats_docx_pptx_hwp_hwpx_tables_parse_offline() {
    let engine = offline_engine();
    let opts = ExtractionOptions {
        schema_mode: SchemaMode::Strict,
        ontology_schema: Some(team_schema()),
        ..Default::default()
    };
    let table: &[&[&str]] = &[
        &["person", "role", "project", "language", "organization"],
        &[
            "Alex Chen",
            "CTO",
            "Ontology Engine",
            "Rust",
            "Core Platform",
        ],
        &[
            "Naru Sol",
            "Designer",
            "Review Console",
            "TypeScript",
            "DX Team",
        ],
    ];

    // DOCX multi-row table
    let docx = fixtures::docx(&[("Heading1", "Roster")], table);
    let doc = engine
        .extract_sync(&docx, "roster.docx".into(), None, opts.clone())
        .await
        .unwrap();
    assert_eq!(doc["meta"]["ai_calls"], 0);
    let alex = entity(&doc, "Person", "Alex Chen");
    assert_eq!(alex["provenance"][0]["paragraph"], 3);
    assert_eq!(alex["provenance"][0]["section"], "Roster");
    let naru = entity(&doc, "Person", "Naru Sol");
    assert_eq!(naru["provenance"][0]["paragraph"], 4);

    // HWP 5.0 and HWPX multi-row tables
    let hwp = fixtures::hwp5(
        &[("Outline1", "팀 구성")],
        table,
        fixtures::HwpOpts {
            compressed: true,
            ..Default::default()
        },
    );
    let hwpx = fixtures::hwpx("팀", &[("Outline1", "팀 구성")], table);
    for (name, bytes) in [("roster.hwp", hwp), ("roster.hwpx", hwpx)] {
        let d = engine
            .extract_sync(&bytes, name.into(), None, opts.clone())
            .await
            .unwrap_or_else(|e| panic!("{name}: {e}"));
        assert_eq!(d["meta"]["ai_calls"], 0, "{name}");
        let a = entity(&d, "Person", "Alex Chen");
        assert_eq!(a["provenance"][0]["paragraph"], 3, "{name}");
    }

    // PPTX slide with DrawingML `<a:tbl>` table
    let pptx = fixtures::zip_bytes(&[
        (
            "[Content_Types].xml",
            br#"<?xml version="1.0"?><Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"><Override PartName="/ppt/presentation.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.presentation.main+xml"/></Types>"#,
        ),
        (
            "ppt/presentation.xml",
            br#"<?xml version="1.0"?><p:presentation xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"><p:sldIdLst><p:sldId id="256" r:id="rId1"/></p:sldIdLst></p:presentation>"#,
        ),
        (
            "ppt/_rels/presentation.xml.rels",
            br#"<?xml version="1.0"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slide" Target="slides/slide1.xml"/></Relationships>"#,
        ),
        (
            "ppt/slides/slide1.xml",
            br#"<?xml version="1.0"?><p:sld xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"><p:cSld><p:spTree><p:graphicFrame><a:graphic><a:graphicData><a:tbl>
              <a:tr><a:tc><a:txBody><a:p><a:r><a:t>person</a:t></a:r></a:p></a:txBody></a:tc><a:tc><a:txBody><a:p><a:r><a:t>role</a:t></a:r></a:p></a:txBody></a:tc><a:tc><a:txBody><a:p><a:r><a:t>project</a:t></a:r></a:p></a:txBody></a:tc><a:tc><a:txBody><a:p><a:r><a:t>language</a:t></a:r></a:p></a:txBody></a:tc><a:tc><a:txBody><a:p><a:r><a:t>organization</a:t></a:r></a:p></a:txBody></a:tc></a:tr>
              <a:tr><a:tc><a:txBody><a:p><a:r><a:t>Alex Chen</a:t></a:r></a:p></a:txBody></a:tc><a:tc><a:txBody><a:p><a:r><a:t>CTO</a:t></a:r></a:p></a:txBody></a:tc><a:tc><a:txBody><a:p><a:r><a:t>Ontology Engine</a:t></a:r></a:p></a:txBody></a:tc><a:tc><a:txBody><a:p><a:r><a:t>Rust</a:t></a:r></a:p></a:txBody></a:tc><a:tc><a:txBody><a:p><a:r><a:t>Core Platform</a:t></a:r></a:p></a:txBody></a:tc></a:tr>
            </a:tbl></a:graphicData></a:graphic></p:graphicFrame></p:spTree></p:cSld></p:sld>"#,
        ),
    ]);
    let doc_pptx = engine
        .extract_sync(&pptx, "slides.pptx".into(), None, opts)
        .await
        .unwrap();
    assert_eq!(doc_pptx["meta"]["ai_calls"], 0);
    let alex_s = entity(&doc_pptx, "Person", "Alex Chen");
    assert_eq!(alex_s["provenance"][0]["slide"], 1);
}

#[test]
fn existing_formats_eml_cjk_charsets_and_xlsx_serial_dates() {
    use base64::Engine;

    // 1. EUC-KR & Shift_JIS EML decoding (headers + body, zero replacement characters).
    let (kr_subj, _, _) = encoding_rs::EUC_KR.encode("프로젝트 일정 공유");
    let (kr_body, _, _) = encoding_rs::EUC_KR.encode("김철수 CTO가 온톨로지 엔진을 설계합니다.");
    let kr_subj_b64 = base64::engine::general_purpose::STANDARD.encode(&*kr_subj);
    let mut eml_kr = format!(
        "From: alice@acme.example\r\nTo: bob@acme.example\r\nSubject: =?EUC-KR?B?{kr_subj_b64}?=\r\nContent-Type: text/plain; charset=ks_c_5601-1987\r\n\r\n"
    )
    .into_bytes();
    eml_kr.extend_from_slice(&kr_body);
    let doc_kr = oa_convert::convert(&eml_kr, None).unwrap();
    assert_eq!(doc_kr.title.as_deref(), Some("프로젝트 일정 공유"));
    let body_kr = doc_kr.segments[1].as_text().unwrap();
    assert!(
        body_kr.contains("김철수 CTO가 온톨로지 엔진을 설계합니다."),
        "{body_kr}"
    );
    assert!(!body_kr.contains('\u{FFFD}'));

    let (jp_body, _, _) = encoding_rs::SHIFT_JIS.encode("田中太郎がシステムを開発します。");
    let mut eml_jp = b"From: jp@acme.example\r\nSubject: Report\r\nContent-Type: text/plain; charset=shift_jis\r\n\r\n".to_vec();
    eml_jp.extend_from_slice(&jp_body);
    let doc_jp = oa_convert::convert(&eml_jp, None).unwrap();
    assert!(doc_jp.segments[1].as_text().unwrap().contains("田中太郎"));

    // 2. XLSX with Excel serial date numbers (45365 = 2024-03-14, 45640.375 = 2024-12-14T09:00:00).
    let xlsx = fixtures::zip_bytes(&[
        (
            "[Content_Types].xml",
            br#"<?xml version="1.0"?><Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"><Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/></Types>"#,
        ),
        (
            "xl/workbook.xml",
            br#"<?xml version="1.0"?><workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"><sheets><sheet name="Contracts" sheetId="1" r:id="rId1"/></sheets></workbook>"#,
        ),
        (
            "xl/_rels/workbook.xml.rels",
            br#"<?xml version="1.0"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet1.xml"/></Relationships>"#,
        ),
        (
            "xl/styles.xml",
            br#"<?xml version="1.0"?><styleSheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">
              <numFmts count="1"><numFmt numFmtId="164" formatCode="yyyy-mm-dd hh:mm:ss"/></numFmts>
              <cellXfs count="3">
                <xf numFmtId="0"/>
                <xf numFmtId="14"/>
                <xf numFmtId="164"/>
              </cellXfs>
            </styleSheet>"#,
        ),
        (
            "xl/worksheets/sheet1.xml",
            br#"<?xml version="1.0"?><worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><sheetData>
              <row r="1"><c r="A1" t="inlineStr"><is><t>contract</t></is></c><c r="B1" t="inlineStr"><is><t>signed_on</t></is></c><c r="C1" t="inlineStr"><is><t>reviewed_at</t></is></c></row>
              <row r="2"><c r="A2" t="inlineStr"><is><t>C-100</t></is></c><c r="B2" s="1"><v>45365</v></c><c r="C2" s="2"><v>45640.375</v></c></row>
            </sheetData></worksheet>"#,
        ),
    ]);
    let conv = oa_convert::convert(&xlsx, None).unwrap();
    let csv = conv.segments[0].as_text().unwrap();
    assert!(
        csv.contains("C-100,2024-03-14,2024-12-14T09:00:00"),
        "got:\n{csv}"
    );
}

#[tokio::test]
async fn existing_formats_vcard_qp_ics_vtodo_whatsapp_iso_and_kakao_csv() {
    let engine = offline_engine();

    // 1. vCard with QUOTED-PRINTABLE Korean name & soft line break.
    let vcf = "BEGIN:VCARD\r\nVERSION:2.1\r\nFN;CHARSET=UTF-8;ENCODING=QUOTED-PRINTABLE:=EC=86=94=\r\n=EB=82=98=EB=A3=A8\r\nORG;CHARSET=UTF-8;ENCODING=QUOTED-PRINTABLE:=EC=95=84=ED=8B=80=EB=9D=BC=EC=8A=A4\r\nEMAIL:naru@atlas.example\r\nEND:VCARD\r\n";
    let doc = engine
        .extract_sync(
            vcf.as_bytes(),
            "kr.vcf".into(),
            None,
            ExtractionOptions::default(),
        )
        .await
        .unwrap();
    assert_eq!(doc["meta"]["ai_calls"], 0);
    let _ = entity(&doc, "Person", "솔나루");
    assert!(has_rel(&doc, "WORKS_AT", "솔나루", "아틀라스"));

    // 2. iCalendar VTODO task extraction.
    let ics = "BEGIN:VCALENDAR\nX-WR-CALNAME:Sprint 12\nBEGIN:VTODO\nUID:todo-1\nSUMMARY:Ship SQLite reader\nDUE:20261220T180000Z\nSTATUS:IN-PROCESS\nORGANIZER;CN=Alex Chen:mailto:alex@acme.example\nATTENDEE;CN=Naru Sol:mailto:naru@acme.example\nEND:VTODO\nEND:VCALENDAR\n";
    let doc = engine
        .extract_sync(
            ics.as_bytes(),
            "tasks.ics".into(),
            None,
            ExtractionOptions::default(),
        )
        .await
        .unwrap();
    let task = entity(&doc, "Task", "Ship SQLite reader");
    assert_eq!(task["properties"]["due"], "2026-12-20T18:00:00Z");
    assert_eq!(task["properties"]["status"], "IN-PROCESS");
    assert!(has_rel(
        &doc,
        "ORGANIZES",
        "Alex Chen",
        "Ship SQLite reader"
    ));
    assert!(has_rel(
        &doc,
        "ASSIGNED_TO",
        "Ship SQLite reader",
        "Naru Sol"
    ));

    // 3. WhatsApp ISO YYYY-MM-DD timestamps (previously corrupted to year 2014!).
    let wa = "[2026-12-14, 09:00:12] Alex Chen: First message\n[2026-12-14, 09:05:30] Naru Sol: Second message\n[2026-12-14, 09:07:00] Alex Chen: Third message\n";
    let doc = engine
        .extract_sync(
            wa.as_bytes(),
            "wa_iso.txt".into(),
            Some("text/plain".into()),
            ExtractionOptions::default(),
        )
        .await
        .unwrap();
    let msg = entities(&doc)
        .iter()
        .find(|e| e["type"] == "Message" && e["properties"]["author"] == "Alex Chen")
        .unwrap();
    assert_eq!(msg["properties"]["timestamp"], "2026-12-14T09:00:12");

    // 4. KakaoTalk macOS CSV export (`.csv` sniffed as KakaoTalk automatically).
    let kakao_csv = "Date,User,Message\n2026-12-14 09:00:00,\"솔나루\",\"안녕하세요 @박민수 님\n회의 시작할게요\"\n2026-12-14 09:01:00,\"박민수\",\"네 들어왔습니다!\"\n";
    let doc = engine
        .extract_sync(
            kakao_csv.as_bytes(),
            "Talk_20261214.csv".into(),
            Some("text/csv".into()),
            ExtractionOptions::default(),
        )
        .await
        .unwrap();
    assert_eq!(doc["meta"]["ai_calls"], 0);
    let _ = entity(&doc, "Person", "솔나루");
    let _ = entity(&doc, "Person", "박민수");
    assert!(relations(&doc).iter().any(|r| r["type"] == "MENTIONS"));
}

#[test]
fn existing_formats_xml_toml_folder_walk_and_real_repo_files() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(
        dir.path().join("team.xml"),
        "<team><member><person>Alex Chen</person><role>CTO</role><project>Atlas</project><language>Rust</language><organization>Core</organization></member></team>",
    )
    .unwrap();
    std::fs::write(
        dir.path().join("team.toml"),
        "[[members]]\nperson = \"Naru Sol\"\nrole = \"Designer\"\nproject = \"Console\"\nlanguage = \"TypeScript\"\norganization = \"DX\"\n",
    )
    .unwrap();

    let walked = walk_inputs(dir.path()).unwrap();
    assert!(walked
        .iter()
        .any(|(p, ct)| p.ends_with("team.xml") && *ct == Some("application/xml")));
    assert!(walked
        .iter()
        .any(|(p, ct)| p.ends_with("team.toml") && *ct == Some("application/toml")));

    // Extract both XML and TOML offline with schema!
    for f in ["team.xml", "team.toml"] {
        let p = dir.path().join(f);
        let doc = cli_json(&[
            "extract",
            p.to_str().unwrap(),
            "--schema",
            "examples/team.schema.yaml",
            "-m",
            "strict",
            "--offline",
        ]);
        assert_eq!(doc["meta"]["ai_calls"], 0, "{f}");
        assert!(!entities(&doc).is_empty(), "{f} extracted no entities");
    }

    // Real repository files: Rust (`src/cli.rs`), Python (`scripts/check_readme_order.py`),
    // CSV (`examples/team.csv`), and real PDF gold tables (`chrome-table-en-borderless.pdf`).
    let rs_doc = cli_json(&["extract", "src/cli.rs", "--offline"]);
    assert_eq!(rs_doc["meta"]["ai_calls"], 0);
    assert!(entities(&rs_doc).len() >= 15);
    assert!(relations(&rs_doc).iter().any(|r| r["type"] == "IMPORTS"));

    let py_doc = cli_json(&["extract", "scripts/check_readme_order.py", "--offline"]);
    assert_eq!(py_doc["meta"]["ai_calls"], 0);
    assert!(entities(&py_doc).len() >= 10);

    let pdf_bytes =
        std::fs::read("crates/oa-convert/tests/pdf-gold/chrome-table-en-borderless.pdf").unwrap();
    let pdf_doc = oa_convert::convert(&pdf_bytes, None).unwrap();
    assert!(
        !pdf_doc.tables().is_empty(),
        "real PDF gold table should reconstruct"
    );
}

// =======================================================================================
// 3. FOLDER `--merge` & CROSS-FILE IDENTITY LINKING
// =======================================================================================

#[test]
fn folder_merge_unifies_mixed_formats_and_links_by_email_and_keys() {
    let dir = tempfile::tempdir().unwrap();

    // 1. ICS names Priya ONLY by bare email (no CN=), so initially her display name is `priya@acme.example`.
    std::fs::write(
        dir.path().join("01_calendar.ics"),
        "BEGIN:VCALENDAR\nVERSION:2.0\nBEGIN:VEVENT\nUID:evt-launch\nDTSTART:20261215T090000Z\nSUMMARY:Launch Review\nORGANIZER;CN=Alex Chen:mailto:alex@acme.example\nATTENDEE:mailto:priya@acme.example\nEND:VEVENT\nEND:VCALENDAR\n",
    )
    .unwrap();

    // 2. vCard gives Priya's full human name, title, email, and organization.
    std::fs::write(
        dir.path().join("02_contacts.vcf"),
        "BEGIN:VCARD\nVERSION:3.0\nFN:Priya Natarajan\nORG:Acme Labs\nTITLE:Staff Engineer\nEMAIL:priya@acme.example\nEND:VCARD\n",
    )
    .unwrap();

    // 3. MBOX email thread connects Alex Chen and Priya Natarajan.
    std::fs::write(
        dir.path().join("03_mail.mbox"),
        "From alex@acme.example Mon Dec 14 10:00:00 2026\nFrom: Alex Chen <alex@acme.example>\nTo: priya@acme.example\nSubject: Release Signoff\nDate: Mon, 14 Dec 2026 10:00:00 +0000\nMessage-ID: <signoff@acme.example>\n\nAll checks green.\n",
    )
    .unwrap();

    // 4. WhatsApp chat names Priya Natarajan (no email).
    std::fs::write(
        dir.path().join("04_chat.txt"),
        "[2026-12-14, 10:05:00] Alex Chen: Ready to ship?\n[2026-12-14, 10:06:00] Priya Natarajan: Yes, shipping now.\n[2026-12-14, 10:07:00] Alex Chen: Awesome.\n",
    )
    .unwrap();

    // 5. Real SQLite DB in a subfolder.
    std::fs::create_dir_all(dir.path().join("db")).unwrap();
    let db_path = dir.path().join("db/services.sqlite");
    let st = Command::new("sqlite3")
        .arg(&db_path)
        .arg("CREATE TABLE services (id INTEGER PRIMARY KEY, name TEXT); INSERT INTO services VALUES (1, 'Ontology Engine');")
        .status()
        .unwrap();
    assert!(st.success());

    let doc = cli_json(&[
        "extract",
        dir.path().to_str().unwrap(),
        "--offline",
        "--merge",
    ]);
    assert_eq!(doc["meta"]["ai_calls"], 0);
    assert_all_provenance_located(&doc);

    // Priya must be ONE single merged Person node with her full name promoted over the email stub!
    let priyas: Vec<&Value> = entities(&doc)
        .iter()
        .filter(|e| {
            e["type"] == "Person"
                && (e["properties"]["name"] == "Priya Natarajan"
                    || e["properties"]["name"] == "priya@acme.example"
                    || e["properties"]["email"] == "priya@acme.example")
        })
        .collect();
    assert_eq!(
        priyas.len(),
        1,
        "Priya should merge across ICS, vCard, MBOX and chat into one node: {priyas:#?}"
    );
    let priya = priyas[0];
    assert_eq!(priya["properties"]["name"], "Priya Natarajan");
    assert_eq!(priya["properties"]["email"], "priya@acme.example");
    assert_eq!(priya["properties"]["title"], "Staff Engineer");

    let prov_files: Vec<&str> = priya["provenance"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|p| p["file"].as_str())
        .collect();
    for expected in [
        "01_calendar.ics",
        "02_contacts.vcf",
        "03_mail.mbox",
        "04_chat.txt",
    ] {
        assert!(
            prov_files.contains(&expected),
            "merged Priya provenance missing {expected}: {prov_files:?}"
        );
    }

    // Relations from all 4 files now attach to the single unified `Priya Natarajan` node!
    assert!(has_rel(&doc, "ATTENDS", "Priya Natarajan", "Launch Review"));
    assert!(has_rel(&doc, "WORKS_AT", "Priya Natarajan", "Acme Labs"));
    assert!(has_rel(
        &doc,
        "SENT_TO",
        "Release Signoff",
        "Priya Natarajan"
    ));
    assert!(has_rel(
        &doc,
        "PARTICIPATES_IN",
        "Priya Natarajan",
        "04_chat"
    ));

    // SQLite subfolder provenance keeps relative path `db/services.sqlite`.
    let svc = entity(&doc, "Service", "Ontology Engine");
    assert_eq!(svc["provenance"][0]["file"], "db/services.sqlite");
    assert_eq!(svc["provenance"][0]["sheet"], "services");
}

#[test]
fn folder_merge_supports_all_output_formats() {
    let dir = tempfile::tempdir().unwrap();

    // JSON formats: property_graph, json_ld, auto_ontology_mcp
    for fmt in ["property_graph", "json_ld", "auto_ontology_mcp"] {
        let doc = cli_json(&[
            "extract",
            "examples/mixed",
            "--offline",
            "--merge",
            "-f",
            fmt,
        ]);
        let s = doc.to_string();
        assert!(s.contains("Priya Natarajan"), "{fmt} missing merged person");
        assert!(s.contains("Acme Labs"), "{fmt} missing organization");
    }

    // Raw text formats: turtle, graphml, mermaid
    for (fmt, marker) in [
        ("turtle", "@prefix"),
        ("graphml", "<graphml"),
        ("mermaid", "graph LR"),
    ] {
        let out = cli_out(&[
            "extract",
            "examples/mixed",
            "--offline",
            "--merge",
            "-f",
            fmt,
        ]);
        assert!(
            out.status.success(),
            "{fmt} failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        let text = String::from_utf8(out.stdout).unwrap();
        assert!(
            text.contains(marker),
            "{fmt} missing {marker}: {}",
            &text[..text.len().min(200)]
        );
        assert!(
            text.contains("Priya Natarajan"),
            "{fmt} missing Priya Natarajan"
        );
    }

    // Multi-file format: neo4j_csv into `-o` directory
    let neo_dir = dir.path().join("neo4j_out");
    let out = cli_out(&[
        "extract",
        "examples/mixed",
        "--offline",
        "--merge",
        "-f",
        "neo4j_csv",
        "-o",
        neo_dir.to_str().unwrap(),
    ]);
    assert!(
        out.status.success(),
        "neo4j_csv failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let nodes_csv = std::fs::read_to_string(neo_dir.join("nodes.csv")).unwrap();
    let rels_csv = std::fs::read_to_string(neo_dir.join("relationships.csv")).unwrap();
    assert!(nodes_csv.contains("Priya Natarajan"));
    assert!(rels_csv.contains("WORKS_AT"));
    assert!(rels_csv.contains("ORGANIZES"));
}

#[test]
fn sqlite_composite_keys_match_join() {
    for storage in ["", "WITHOUT ROWID"] {
        let dir = tempfile::tempdir().unwrap();
        let db = dir.path().join("inventory.db");
        let target = if storage.is_empty() {
            "products(region,sku)"
        } else {
            "products"
        };
        let sql = format!("PRAGMA page_size=512;
            CREATE TABLE products(name TEXT,sku INTEGER,region TEXT,detail TEXT,PRIMARY KEY(region,sku)) {storage};
            CREATE TABLE stocks(name TEXT PRIMARY KEY,r TEXT,s INTEGER, FOREIGN KEY(r,s) REFERENCES {target}) {storage};
            WITH RECURSIVE n(i) AS (VALUES(1) UNION ALL SELECT i+1 FROM n WHERE i<10)
            INSERT INTO products SELECT 'Product '||i,i,'west',printf('%02600d',i) FROM n;
            INSERT INTO stocks SELECT 'Stock '||sku,region,sku FROM products;
            INSERT INTO stocks VALUES ('Unknown','west',999),('Null','west',NULL);
            SELECT stocks.name, products.name FROM stocks JOIN products ON r=region AND s=sku;");
        let oracle = Command::new("sqlite3").arg(&db).arg(sql).output().unwrap();
        assert!(oracle.status.success(), "{:?}", oracle.stderr);
        let extract_partial = || -> Value {
            let out = cli_out(&["extract", db.to_str().unwrap(), "--offline"]);
            assert_eq!(
                out.status.code(),
                Some(3),
                "{}",
                String::from_utf8_lossy(&out.stderr)
            );
            serde_json::from_slice(&out.stdout).unwrap()
        };
        let doc = extract_partial();
        assert_eq!(doc["meta"]["ai_calls"], 0);
        let pairs = String::from_utf8(oracle.stdout).unwrap();
        assert_eq!(pairs.lines().count(), 10);
        assert_eq!(relations(&doc).len(), 10);
        for pair in pairs.lines() {
            let (src, dst) = pair.split_once('|').unwrap();
            let stock = entity(&doc, "Stock", src);
            let product = entity(&doc, "Product", dst);
            assert_eq!(product["properties"]["detail"].as_str().unwrap().len(), 500);
            let edge = relations(&doc)
                .iter()
                .find(|r| r["source_id"] == stock["id"] && r["target_id"] == product["id"])
                .unwrap();
            for (obj, table) in [(stock, "stocks"), (product, "products"), (edge, "stocks")] {
                let cite = &obj["provenance"][0];
                assert_eq!(cite["sheet"], table);
                assert_eq!(cite["file"], "inventory.db");
                if storage.is_empty() {
                    assert!(cite["line"].is_number());
                } else {
                    assert!(cite["pointer"]
                        .as_str()
                        .unwrap()
                        .contains(if table == "stocks" { src } else { "west" }));
                }
            }
        }
        let warnings = doc["meta"]["warnings"].to_string();
        assert!(
            warnings.contains("stocks(r, s) -> products(region, sku)")
                && warnings.contains("(1 affected)"),
            "{warnings}"
        );
        // Remove the last page. Other pages and their provenance remain readable.
        let size = std::fs::metadata(&db).unwrap().len();
        std::fs::OpenOptions::new()
            .write(true)
            .open(&db)
            .unwrap()
            .set_len(size - 512)
            .unwrap();
        let partial = extract_partial();
        assert!(partial["meta"]["warnings"]
            .to_string()
            .contains("incomplete"));
        assert!(!entities(&partial).is_empty());
    }
}

#[test]
fn sqlite_warns_for_unresolved_declared_keys() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("unresolved.sqlite");
    let status = Command::new("sqlite3")
        .arg(&db)
        .arg(
            "
        CREATE TABLE parents(code TEXT, label TEXT COLLATE NOCASE);
        INSERT INTO parents VALUES ('same','one'),('same','two');
        CREATE TABLE children(name TEXT, code TEXT REFERENCES parents(code),
            label TEXT REFERENCES parents(label), missing INTEGER REFERENCES absent(id));
        INSERT INTO children VALUES ('First','same','ONE',1),('Second','same','two',2);",
        )
        .status()
        .unwrap();
    assert!(status.success());
    let out = cli_out(&["extract", db.to_str().unwrap(), "--offline"]);
    assert_eq!(out.status.code(), Some(3));
    let doc: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert!(relations(&doc).is_empty());
    let warnings = doc["meta"]["warnings"].as_array().unwrap();
    for constraint in [
        "children(code) -> parents(code): ambiguous target",
        "children(label) -> parents(label)",
        "children(missing) -> absent(id)",
    ] {
        assert!(
            warnings.iter().any(|w| w
                .as_str()
                .is_some_and(|s| s.contains(constraint) && s.contains("(2 affected)"))),
            "{warnings:?}"
        );
    }
}
