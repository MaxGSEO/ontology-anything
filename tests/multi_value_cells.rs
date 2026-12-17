//! A table cell that lists several values (`Alice Kim, Bob Lee`, `a; b`, `rust|cli`, a line
//! break inside a spreadsheet cell) becomes one entity and one relation per value, as a
//! JSON array does, each cited at that value's place in the cell. Cells that only look
//! like lists (`Kim, Alice`, `1,200`, `Seoul, Korea`, sentences, a lone `;`) stay one
//! value, and a name inside a list name is never taken as its alias. Offline: no API key,
//! no network.
#![cfg(feature = "documents")]

#[path = "../crates/oa-convert/tests/fixtures/mod.rs"]
mod fixtures;

use std::path::Path;
use std::process::Command;
use std::sync::Arc;

use axum::body::Body;
use axum::http::{Request, StatusCode};
use http_body_util::BodyExt;
use serde_json::{json, Value};
use tower::ServiceExt;

use ontology_engine::api::{http, OntologyEngine};
use ontology_engine::config::EngineConfig;
use ontology_engine::provider::offline::OfflineProvider;
use ontology_engine::schema::{ExtractionOptions, OutputFormat, SchemaMode};

const FIXTURES: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/multi_value");

/// Runs the binary; a partial result (exit 3) is a run that did not fail.
fn cli(args: &[&str]) -> String {
    let out = Command::new(env!("CARGO_BIN_EXE_ontology-anything"))
        .env_remove("OPENROUTER_API_KEY")
        .env_remove("ONTOLOGY_CONFIG")
        .env_remove("ONTOLOGY_DEFAULT_STRATEGY")
        .env_remove("RUST_LOG")
        .args(args)
        .output()
        .expect("binary runs");
    assert!(
        matches!(out.status.code(), Some(0 | 3)),
        "{args:?} failed ({:?}): {}",
        out.status,
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8(out.stdout).unwrap()
}

fn fixture(name: &str) -> String {
    format!("{FIXTURES}/{name}")
}

fn offline(file: &str, extra: &[&str]) -> Value {
    let path = fixture(file);
    let mut args = vec!["extract", path.as_str(), "--offline"];
    args.extend_from_slice(extra);
    serde_json::from_str(&cli(&args)).expect("result is JSON")
}

fn of_type<'a>(doc: &'a Value, ty: &str) -> Vec<&'a Value> {
    doc["entities"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|e| e["type"] == ty)
        .collect()
}

fn names(doc: &Value, ty: &str) -> Vec<String> {
    let mut n: Vec<String> = of_type(doc, ty)
        .iter()
        .map(|e| e["properties"]["name"].as_str().unwrap().to_string())
        .collect();
    n.sort();
    n
}

fn rels<'a>(doc: &'a Value, ty: &str) -> Vec<&'a Value> {
    doc["relations"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|r| r["type"] == ty)
        .collect()
}

fn name_of<'a>(doc: &'a Value, id: &str) -> &'a str {
    doc["entities"]
        .as_array()
        .unwrap()
        .iter()
        .find(|e| e["id"] == id)
        .and_then(|e| e["properties"]["name"].as_str())
        .unwrap_or_else(|| panic!("no entity {id}"))
}

/// `(source name, target name)` of every relation of a type, sorted.
fn pairs(doc: &Value, ty: &str) -> Vec<(String, String)> {
    let mut p: Vec<(String, String)> = rels(doc, ty)
        .iter()
        .map(|r| {
            (
                name_of(doc, r["source_id"].as_str().unwrap()).to_string(),
                name_of(doc, r["target_id"].as_str().unwrap()).to_string(),
            )
        })
        .collect();
    p.sort();
    p
}

/// The source text between a provenance's char offsets.
fn cut(text: &str, p: &Value) -> String {
    let (s, e) = (
        p["char_start"].as_u64().unwrap() as usize,
        p["char_end"].as_u64().unwrap() as usize,
    );
    text.chars().skip(s).take(e - s).collect()
}

fn names_owned(v: &[&str]) -> Vec<String> {
    v.iter().map(|s| s.to_string()).collect()
}

#[test]
fn list_cells_become_one_author_per_value_for_comma_semicolon_and_pipe() {
    for file in [
        "papers_comma.csv",
        "papers_semicolon.csv",
        "papers_pipe.csv",
    ] {
        let doc = offline(file, &["--verifier", "exact"]);
        let text = std::fs::read_to_string(fixture(file)).unwrap();
        assert_eq!(
            names(&doc, "Author"),
            names_owned(&["Alice Kim", "Bob Lee", "Carol Diaz"]),
            "{file}: {doc}"
        );
        let has = rels(&doc, "HAS_AUTHOR");
        assert_eq!(has.len(), 5, "{file}: {doc}");
        let alice: Vec<String> = pairs(&doc, "HAS_AUTHOR")
            .into_iter()
            .filter(|(_, a)| a == "Alice Kim")
            .map(|(p, _)| p)
            .collect();
        assert_eq!(alice.len(), 2, "{file}: {alice:?}");
        assert!(pairs(&doc, "HAS_AUTHOR").contains(&("Rust Notes".into(), "Bob Lee".into())));
        // Every author and every link is cited at the name itself, never the whole cell.
        for a in of_type(&doc, "Author") {
            let name = a["properties"]["name"].as_str().unwrap();
            for p in a["provenance"].as_array().unwrap() {
                assert_eq!(cut(&text, p), name, "{file}: {a}");
            }
        }
        for r in &has {
            let target = name_of(&doc, r["target_id"].as_str().unwrap());
            for p in r["provenance"].as_array().unwrap() {
                assert_eq!(cut(&text, p), target, "{file}: {r}");
                assert_eq!(p["verified"], true);
            }
        }
        // Nothing is lost: the row keeps the cell as written.
        let graph = of_type(&doc, "Paper")
            .into_iter()
            .chain(of_type(&doc, "PapersSemicolon"))
            .chain(of_type(&doc, "PapersPipe"))
            .chain(of_type(&doc, "PapersComma"))
            .find(|e| e["properties"]["name"] == "Graph Paper")
            .unwrap_or_else(|| panic!("{file}: no Graph Paper row: {doc}"));
        assert!(
            graph["properties"]["authors"]
                .as_str()
                .is_some_and(|a| a.contains("Alice Kim") && a.contains("Bob Lee")),
            "{graph}"
        );
        // The genre column is read as before.
        assert_eq!(rels(&doc, "HAS_GENRE").len(), 3, "{file}");
        assert!(
            doc["held"].as_array().is_none_or(|h| h.is_empty()),
            "{file}: {doc}"
        );
    }
}

#[test]
fn schema_relation_column_splits_and_never_merges_a_name_into_the_list() {
    let schema = fixture("papers.schema.yaml");
    let doc = offline(
        "papers_schema.csv",
        &["--schema", &schema, "-m", "strict", "--verifier", "exact"],
    );
    assert_eq!(
        names(&doc, "Author"),
        names_owned(&["Alice Kim", "Bob Lee", "Carol Diaz"]),
        "{doc}"
    );
    let text = std::fs::read_to_string(fixture("papers_schema.csv")).unwrap();
    let authors: Vec<&str> = ["Alice Kim", "Bob Lee", "Carol Diaz"].to_vec();
    for a in of_type(&doc, "Author") {
        let name = a["properties"]["name"].as_str().unwrap();
        assert!(!name.contains(';'), "{a}");
        let aliases = a["aliases"].as_array().cloned().unwrap_or_default();
        assert!(
            aliases
                .iter()
                .all(|x| !authors.contains(&x.as_str().unwrap_or(""))),
            "{a}"
        );
        for p in a["provenance"].as_array().unwrap() {
            assert_eq!(cut(&text, p), name, "{a}");
        }
    }
    let written = pairs(&doc, "WRITTEN_BY");
    assert_eq!(written.len(), 5, "{doc}");
    assert!(written.contains(&("Rust Notes".into(), "Bob Lee".into())));
    assert!(written.contains(&("Graph Paper".into(), "Alice Kim".into())));
    assert!(written.contains(&("Deep Seas".into(), "Carol Diaz".into())));
}

#[test]
fn schema_separator_key_forces_a_split_and_cardinality_holds_extra_targets() {
    let dir = tempfile::tempdir().unwrap();
    // One list cell only: the values alone would not prove a list, the schema does.
    let csv = dir.path().join("p.csv");
    std::fs::write(
        &csv,
        "title,genre,author\nGraph Paper,Science,Alice Kim; Bob Lee\nRust Notes,Science,Carol Diaz\n",
    )
    .unwrap();
    let schema = dir.path().join("s.yaml");
    std::fs::write(
        &schema,
        "entity_types:\n  - name: Paper\n    properties: {title: {type: string, required: true}, genre: string}\n    keys: [title]\n  - name: Author\n    properties: {name: {type: string, required: true}}\nrelation_types:\n  - {name: WRITTEN_BY, source: Paper, target: Author, separator: \";\"}\n",
    )
    .unwrap();
    let run = |schema: &Path| -> Value {
        serde_json::from_str(&cli(&[
            "extract",
            csv.to_str().unwrap(),
            "--offline",
            "--schema",
            schema.to_str().unwrap(),
            "-m",
            "strict",
        ]))
        .unwrap()
    };
    let doc = run(&schema);
    assert_eq!(
        names(&doc, "Author"),
        names_owned(&["Alice Kim", "Bob Lee", "Carol Diaz"]),
        "{doc}"
    );
    assert_eq!(rels(&doc, "WRITTEN_BY").len(), 3, "{doc}");

    // A relation that allows one author per paper: the listed authors are held as a
    // conflict, never merged into one made-up author.
    let one = dir.path().join("one.yaml");
    std::fs::write(
        &one,
        std::fs::read_to_string(&schema).unwrap().replace(
            "separator: \";\"",
            "separator: \";\", cardinality: many_to_one",
        ),
    )
    .unwrap();
    let doc = run(&one);
    assert!(
        names(&doc, "Author").iter().all(|n| !n.contains(';')),
        "{doc}"
    );
    assert_eq!(
        pairs(&doc, "WRITTEN_BY"),
        [("Rust Notes".into(), "Carol Diaz".into())]
    );
    let held: Vec<&Value> = doc["held"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|h| h["type"] == "WRITTEN_BY")
        .collect();
    assert_eq!(held.len(), 2, "{doc}");
    assert!(held.iter().all(|h| h["reason"] == "conflict"), "{held:?}");

    // A misspelled key is named, not ignored.
    let typo = dir.path().join("typo.yaml");
    std::fs::write(
        &typo,
        std::fs::read_to_string(&schema)
            .unwrap()
            .replace("separator:", "seperator:"),
    )
    .unwrap();
    let out = Command::new(env!("CARGO_BIN_EXE_ontology-anything"))
        .args(["extract", csv.to_str().unwrap(), "--offline", "--schema"])
        .arg(&typo)
        .output()
        .unwrap();
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(
        !out.status.success() && err.contains("did you mean 'separator'"),
        "{err}"
    );
}

#[test]
fn one_value_cells_are_not_split() {
    let doc = offline("one_value_cells.csv", &[]);
    let rows: Vec<&Value> = doc["entities"].as_array().unwrap().iter().collect();
    // Only the rows are entities: no Person, Amount, Address or Description.
    assert_eq!(rows.len(), 4, "{doc}");
    assert!(rows.iter().all(|e| e["type"] == rows[0]["type"]), "{doc}");
    assert!(doc["relations"].as_array().unwrap().is_empty(), "{doc}");
    let graph = rows
        .iter()
        .find(|e| e["properties"]["name"] == "Graph Paper")
        .unwrap();
    let p = &graph["properties"];
    assert_eq!(p["person"], "Kim, Alice");
    assert_eq!(p["amount"], 1200);
    assert_eq!(p["price"], 1234.56);
    assert_eq!(p["address"], "Seoul, Korea");
    assert_eq!(p["description"], "A small tool, written in Rust.");
}

#[test]
fn a_column_with_one_list_cell_in_a_hundred_is_not_split() {
    let dir = tempfile::tempdir().unwrap();
    let mut csv = String::from("title,authors\n");
    for i in 0..100 {
        let a = if i == 50 {
            "\"Author 1; Author 2\"".to_string()
        } else {
            format!("Author {i}")
        };
        csv.push_str(&format!("Paper {i},{a}\n"));
    }
    let path = dir.path().join("papers.csv");
    std::fs::write(&path, csv).unwrap();
    let doc: Value =
        serde_json::from_str(&cli(&["extract", path.to_str().unwrap(), "--offline"])).unwrap();
    assert!(of_type(&doc, "Author").is_empty(), "{doc}");
    let row = of_type(&doc, "Paper")
        .into_iter()
        .find(|e| e["properties"]["name"] == "Paper 50")
        .unwrap();
    assert_eq!(row["properties"]["authors"], "Author 1; Author 2");
}

fn engine() -> Arc<OntologyEngine> {
    let engine = Arc::new(OntologyEngine::new(EngineConfig::default()).unwrap());
    engine.register_provider(Arc::new(OfflineProvider), true);
    engine
}

fn options(format: OutputFormat) -> ExtractionOptions {
    ExtractionOptions {
        schema_mode: SchemaMode::Auto,
        output_format: format,
        ..Default::default()
    }
}

async fn extract(data: &[u8], name: &str, format: OutputFormat) -> Value {
    let ct = ontology_engine::cli::content_type_for(Path::new(name));
    engine()
        .extract_sync(
            data,
            name.to_string(),
            ct.map(str::to_string),
            options(format),
        )
        .await
        .unwrap_or_else(|e| panic!("{name}: {e}"))
}

#[tokio::test]
async fn spreadsheet_cells_with_line_breaks_split_and_keep_their_cell() {
    let xlsx = fixtures::xlsx(&[(
        "Papers",
        &[
            &["title", "authors", "genre"],
            &["Graph Paper", "Alice Kim\nBob Lee", "Science"],
            &["Rust Notes", "Bob Lee", "Science"],
            &["Deep Seas", "Carol Diaz\nAlice Kim", "Nature"],
        ],
    )]);
    let doc = extract(&xlsx, "papers.xlsx", OutputFormat::PropertyGraph).await;
    assert_eq!(
        names(&doc, "Author"),
        names_owned(&["Alice Kim", "Bob Lee", "Carol Diaz"]),
        "{doc}"
    );
    assert_eq!(rels(&doc, "HAS_AUTHOR").len(), 5, "{doc}");
    // Each value cites the sheet and the cell it is written in.
    let cells = |name: &str| -> Vec<String> {
        let mut c: Vec<String> = rels(&doc, "HAS_AUTHOR")
            .iter()
            .filter(|r| name_of(&doc, r["target_id"].as_str().unwrap()) == name)
            .map(|r| {
                let p = &r["provenance"][0];
                assert_eq!(p["sheet"], "Papers", "{r}");
                assert_eq!(p["evidence"], name, "{r}");
                p["cell_range"]
                    .as_str()
                    .unwrap_or_else(|| panic!("no cell: {r}"))
                    .to_string()
            })
            .collect();
        c.sort();
        c
    };
    assert_eq!(cells("Alice Kim"), ["B2", "B4"]);
    assert_eq!(cells("Bob Lee"), ["B2", "B3"]);
    assert_eq!(cells("Carol Diaz"), ["B4"]);
}

/// The serialized output as one text: a text format's content or files, else the JSON.
fn text(v: &Value) -> String {
    if let Some(c) = v.get("content").and_then(Value::as_str) {
        return c.to_string();
    }
    if let Some(files) = v.get("files").and_then(Value::as_object) {
        return files
            .values()
            .filter_map(Value::as_str)
            .collect::<Vec<_>>()
            .join("\n");
    }
    v.to_string()
}

#[tokio::test]
async fn turtle_and_auto_ontology_mcp_carry_each_value_and_its_place() {
    let csv = std::fs::read(fixture("papers_semicolon.csv")).unwrap();
    let ttl = text(&extract(&csv, "papers.csv", OutputFormat::Turtle).await);
    // Each author is a node of its own, quoted and located where its name is written.
    for (name, line) in [("Alice Kim", 2), ("Bob Lee", 2), ("Carol Diaz", 4)] {
        let node = format!(
            "a oa:Author ;\n    rdfs:label \"{name}\" ;\n    oa:name \"{name}\" ;\n    oa:confidence \"1\"^^xsd:decimal ;\n    oa:evidence \"{name}\" ;\n    oa:locator \"line {line}\""
        );
        assert!(ttl.contains(&node), "{name} missing:\n{ttl}");
    }
    assert!(ttl.contains("oa:has_author ent:author_"), "{ttl}");
    assert!(!ttl.contains("a oa:Author ;\n    rdfs:label \"Alice Kim; Bob Lee\""));

    let aom = extract(&csv, "papers.csv", OutputFormat::AutoOntologyMcp).await;
    let authors = aom["records"]
        .as_array()
        .unwrap()
        .iter()
        .find(|r| r["entity"] == "Author")
        .unwrap_or_else(|| panic!("no Author records: {aom}"));
    let got: Vec<(&str, &str, &str)> = authors["records"]
        .as_array()
        .unwrap()
        .iter()
        .map(|r| {
            (
                r["name"].as_str().unwrap(),
                r["_evidence"].as_str().unwrap(),
                r["_locator"].as_str().unwrap(),
            )
        })
        .collect();
    assert_eq!(
        got,
        [
            ("Alice Kim", "Alice Kim", "line 2"),
            ("Bob Lee", "Bob Lee", "line 2"),
            ("Carol Diaz", "Carol Diaz", "line 4")
        ],
        "{authors}"
    );
    assert!(aom["entities"]
        .as_array()
        .unwrap()
        .iter()
        .any(|e| e["name"] == "Author"));
}

#[tokio::test]
async fn server_and_archive_read_list_cells_like_the_engine() {
    let csv = std::fs::read(fixture("papers_comma.csv")).unwrap();
    let direct = extract(&csv, "papers.csv", OutputFormat::PropertyGraph).await;

    let app = http::router(engine());
    let b = "OA246BOUNDARY";
    let mut body = Vec::new();
    body.extend_from_slice(
        format!(
            "--{b}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"papers.csv\"\r\n\
             Content-Type: text/csv\r\n\r\n"
        )
        .as_bytes(),
    );
    body.extend_from_slice(&csv);
    body.extend_from_slice(
        format!(
            "\r\n--{b}\r\nContent-Disposition: form-data; name=\"options\"\r\n\
             Content-Type: application/json\r\n\r\n{}\r\n--{b}--\r\n",
            json!({"provider": {"name": "offline"}, "schema_mode": "auto"})
        )
        .as_bytes(),
    );
    let req = Request::builder()
        .method("POST")
        .uri("/v1/ontology/extract")
        .header("content-type", format!("multipart/form-data; boundary={b}"))
        .body(Body::from(body))
        .unwrap();
    let resp = app.oneshot(req).await.unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    let served: Value = serde_json::from_slice(&bytes).unwrap();

    let mut zip_bytes = Vec::new();
    {
        use std::io::Write as _;
        let mut zip = zip::ZipWriter::new(std::io::Cursor::new(&mut zip_bytes));
        zip.start_file("papers.csv", zip::write::SimpleFileOptions::default())
            .unwrap();
        zip.write_all(&csv).unwrap();
        zip.finish().unwrap();
    }
    let zipped = extract(&zip_bytes, "papers.zip", OutputFormat::PropertyGraph).await;

    for (route, doc) in [("http", &served), ("zip", &zipped)] {
        assert_eq!(
            names(doc, "Author"),
            names(&direct, "Author"),
            "{route}: {doc}"
        );
        assert_eq!(
            pairs(doc, "HAS_AUTHOR"),
            pairs(&direct, "HAS_AUTHOR"),
            "{route}"
        );
    }
    assert_eq!(pairs(&direct, "HAS_AUTHOR").len(), 5);
}
