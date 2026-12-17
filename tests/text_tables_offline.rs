//! Text tables pasted as plain text read with `--offline`: MySQL and ASCII box output,
//! psql output, fixed-width columns, reST simple and grid tables, Org tables and GFM
//! tables without outer pipes. Each gives the entities a Markdown pipe table of the same
//! data gives, every fact citing the line and the char offsets of its cell in the file as
//! written; prompts and `N rows in set` / `(N rows)` footers are no entities. Aligned
//! paragraphs, indented code, access logs and CSV are not text tables. Fixtures are built
//! here; expected values are written by hand. Offline: no API key, no network.

use std::collections::BTreeSet;
use std::path::Path;
use std::process::{Command, Output};
use std::sync::Arc;

use axum::body::Body;
use axum::http::{Request, StatusCode};
use http_body_util::BodyExt;
use serde_json::Value;
use tower::ServiceExt;

use ontology_engine::api::{http, OntologyEngine};
use ontology_engine::config::EngineConfig;
use ontology_engine::provider::offline::OfflineProvider;

const MYSQL: &str = "mysql> SELECT id, name, department FROM staff;\n\
+----+-------------+-------------+\n\
| id | name        | department  |\n\
+----+-------------+-------------+\n\
|  1 | Kim Minsu   | Sales       |\n\
|  2 | Lee Jiyoung | Engineering |\n\
+----+-------------+-------------+\n\
2 rows in set (0.00 sec)\n";

const PSQL: &str = " id |    name     | department\n\
----+-------------+-------------\n  1 | Kim Minsu   | Sales\n  2 | Lee Jiyoung | Engineering\n\
(2 rows)\n\n";

/// tabulate / prettytable `grid` output.
const BOX: &str = "+----+-------------+-------------+\n\
| id | name        | department  |\n\
+----+-------------+-------------+\n\
| 1  | Kim Minsu   | Sales       |\n\
| 2  | Lee Jiyoung | Engineering |\n\
+----+-------------+-------------+\n";

const RST_GRID: &str = "+----+-------------+-------------+\n\
| id | name        | department  |\n\
+====+=============+=============+\n\
| 1  | Kim Minsu   | Sales       |\n\
+----+-------------+-------------+\n\
| 2  | Lee Jiyoung | Engineering |\n\
+----+-------------+-------------+\n";

const FIXED: &str = "ID   NAME          DEPARTMENT\n\
1    Kim Minsu     Sales\n\
2    Lee Jiyoung   Engineering\n";

const RST_SIMPLE: &str = "=====  ===========  ===========\n\
id     name         department\n\
=====  ===========  ===========\n\
1      Kim Minsu    Sales\n\
2      Lee Jiyoung  Engineering\n\
=====  ===========  ===========\n";

const ORG: &str = "| id | name        | department  |\n\
|----+-------------+-------------|\n\
|  1 | Kim Minsu   | Sales       |\n\
|  2 | Lee Jiyoung | Engineering |\n";

const GFM: &str =
    "id | name | department\n---|---|---\n1 | Kim Minsu | Sales\n2 | Lee Jiyoung | Engineering\n";

/// The same data as a Markdown pipe table, read before text tables were.
const PIPE: &str = "| id | name | department |\n|----|------|------------|\n| 1 | Kim Minsu | Sales |\n| 2 | Lee Jiyoung | Engineering |\n";

const SCHEMA: &str = "entity_types:\n  - name: Employee\n    properties:\n      name: { type: string, required: true }\n      department: { type: string }\n    keys: [name]\n";

/// File name, text, and where `Kim Minsu` sits: 1-based line, char start and end.
const CASES: [(&str, &str, u64, u64, u64); 9] = [
    ("staff.txt", MYSQL, 5, 159, 168),
    ("staff.txt", PSQL, 3, 70, 79),
    ("staff.txt", BOX, 4, 112, 121),
    ("staff.md", BOX, 4, 112, 121),
    ("staff.rst", RST_GRID, 4, 112, 121),
    ("staff.txt", FIXED, 2, 35, 44),
    ("staff.rst", RST_SIMPLE, 4, 102, 111),
    ("staff.org", ORG, 3, 77, 86),
    ("staff.md", GFM, 3, 39, 48),
];

fn run(dir: &Path, args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_ontology-anything"))
        .current_dir(dir)
        .env_remove("OPENROUTER_API_KEY")
        .env_remove("ONTOLOGY_CONFIG")
        .env_remove("ONTOLOGY_DEFAULT_STRATEGY")
        .env_remove("RUST_LOG")
        .args(args)
        .output()
        .expect("binary runs")
}

/// Writes `name` (and the schema) to a new folder and runs `extract name --offline`.
fn try_extract(name: &str, text: &str, extra: &[&str]) -> Output {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join(name), text).unwrap();
    std::fs::write(dir.path().join("emp.yaml"), SCHEMA).unwrap();
    let mut args = vec!["extract", name, "--offline"];
    args.extend_from_slice(extra);
    run(dir.path(), &args)
}

fn extract(name: &str, text: &str, extra: &[&str]) -> Value {
    let out = try_extract(name, text, extra);
    assert!(
        out.status.success(),
        "{name} {extra:?} failed ({:?}): {}",
        out.status,
        String::from_utf8_lossy(&out.stderr)
    );
    serde_json::from_slice(&out.stdout).expect("result is JSON")
}

fn entities(doc: &Value) -> &[Value] {
    doc["entities"].as_array().map_or(&[], Vec::as_slice)
}

fn warnings(doc: &Value) -> String {
    doc["meta"]["warnings"]
        .as_array()
        .map(|w| {
            w.iter()
                .filter_map(Value::as_str)
                .collect::<Vec<_>>()
                .join("\n")
        })
        .unwrap_or_default()
}

/// Each entity as its type and properties.
fn records(doc: &Value) -> BTreeSet<String> {
    entities(doc)
        .iter()
        .map(|e| format!("{} {}", e["type"], e["properties"]))
        .collect()
}

/// `(name, department)` of every entity of `ty`.
fn people(doc: &Value, ty: &str) -> BTreeSet<(String, String)> {
    entities(doc)
        .iter()
        .filter(|e| e["type"] == ty)
        .map(|e| {
            let p = &e["properties"];
            (
                p["name"].as_str().unwrap().to_string(),
                p["department"].as_str().unwrap().to_string(),
            )
        })
        .collect()
}

fn expected() -> BTreeSet<(String, String)> {
    [("Kim Minsu", "Sales"), ("Lee Jiyoung", "Engineering")]
        .into_iter()
        .map(|(a, b)| (a.to_string(), b.to_string()))
        .collect()
}

/// The source's chars `start..end`.
fn slice(text: &str, start: u64, end: u64) -> String {
    text.chars()
        .skip(start as usize)
        .take((end - start) as usize)
        .collect()
}

#[test]
fn every_text_table_shape_reads_offline_without_a_schema() {
    for (name, text, line, start, end) in CASES {
        let doc = extract(name, text, &[]);
        let ents = entities(&doc);
        assert_eq!(ents.len(), 2, "{name}: {text}\n{doc}");
        assert_eq!(people(&doc, "Staff"), expected(), "{name}: {text}");
        let first = ents
            .iter()
            .find(|e| e["properties"]["name"] == "Kim Minsu")
            .unwrap();
        assert_eq!(first["properties"]["id"], 1, "{name}");
        let p = &first["provenance"][0];
        assert_eq!(p["line"], line, "{name}: {text}");
        assert_eq!(
            (p["char_start"].as_u64(), p["char_end"].as_u64()),
            (Some(start), Some(end)),
            "{name}: {text}"
        );
        assert_eq!(p["evidence"], "Kim Minsu", "{name}");
        assert_eq!(slice(text, start, end), "Kim Minsu", "{name}");
        // Every fact quotes the source at its own offsets.
        for e in ents {
            for p in e["provenance"].as_array().unwrap() {
                let (s, t) = (
                    p["char_start"].as_u64().unwrap(),
                    p["char_end"].as_u64().unwrap(),
                );
                assert_eq!(slice(text, s, t), p["evidence"].as_str().unwrap(), "{name}");
            }
        }
        assert!(
            warnings(&doc).contains("text tables: read 1 table ("),
            "{name}: {}",
            warnings(&doc)
        );
    }
}

#[test]
fn mysql_and_psql_read_with_a_schema_and_footers_are_no_records() {
    for (text, footer) in [(MYSQL, "rows in set"), (PSQL, "(2 rows)")] {
        let doc = extract("staff.txt", text, &["--schema", "emp.yaml"]);
        assert_eq!(people(&doc, "Employee"), expected(), "{text}\n{doc}");
        assert_eq!(entities(&doc).len(), 2, "{doc}");
        let all = serde_json::to_string(&doc["entities"]).unwrap();
        assert!(!all.contains(footer), "{footer} became a record: {all}");
        assert!(!all.contains("mysql>"), "{all}");
        let w = warnings(&doc);
        assert!(w.contains("prompt or footer line"), "{w}");
    }
    // The footer lines counted: MySQL has a prompt and a footer, psql a footer.
    let w = warnings(&extract("staff.txt", MYSQL, &[]));
    assert!(
        w.contains(
            "read 1 table (1 ASCII box/MySQL); skipped 3 border lines and 2 prompt or footer lines"
        ),
        "{w}"
    );
    let w = warnings(&extract("staff.txt", PSQL, &[]));
    assert!(
        w.contains("read 1 table (1 psql); skipped 1 border line and 1 prompt or footer line"),
        "{w}"
    );
}

#[test]
fn the_shape_of_the_table_does_not_change_the_entities() {
    let pipe = records(&extract("staff.md", PIPE, &[]));
    assert_eq!(pipe.len(), 2, "{pipe:?}");
    for (name, text, ..) in CASES {
        assert_eq!(records(&extract(name, text, &[])), pipe, "{name}: {text}");
    }
}

#[test]
fn prose_code_logs_and_csv_are_not_text_tables() {
    // An aligned paragraph and indented code are still prose.
    let paragraph = "The team met on Monday  to plan the launch of the new product.\n\
Everyone agreed that  the schedule was tight but doable here.\n\
We will meet again on  Friday to review the progress made so far.\n";
    let code = "Example:\n\n    let a  = 1;\n    let bb = 2;\n    let c  = 3;\n";
    for (name, text) in [("notes.txt", paragraph), ("code.txt", code)] {
        let out = try_extract(name, text, &[]);
        assert!(!out.status.success(), "{name} read offline");
        let err = String::from_utf8_lossy(&out.stderr);
        assert!(err.contains("--offline needs --schema for prose"), "{err}");
        assert!(err.contains("text tables (MySQL, psql"), "{err}");
    }
    // An access log reads as a log, as before.
    let log = "127.0.0.1 - - [10/Oct/2000:13:55:36 -0700] \"GET /a.gif HTTP/1.0\" 200 2326\n\
127.0.0.1 - - [10/Oct/2000:13:55:37 -0700] \"GET /b.gif HTTP/1.0\" 200 2326\n\
127.0.0.1 - - [10/Oct/2000:13:55:38 -0700] \"GET /c.gif HTTP/1.0\" 404 0\n";
    let doc = extract("access.log", log, &[]);
    let requests: Vec<&Value> = entities(&doc)
        .iter()
        .filter(|e| e["type"] == "Request")
        .collect();
    assert_eq!(requests.len(), 3, "{doc}");
    assert_eq!(requests[2]["properties"]["status"], 404);
    assert!(
        !warnings(&doc).contains("text tables"),
        "{}",
        warnings(&doc)
    );
    // A CSV reads as a CSV, as before.
    let csv = "name,department\nKim Minsu,Sales\nLee Jiyoung,Engineering\n";
    let doc = extract("emp.csv", csv, &[]);
    assert_eq!(people(&doc, "Emp"), expected(), "{doc}");
    assert_eq!(entities(&doc).len(), 2);
    assert!(!warnings(&doc).contains("text tables"));
}

#[test]
fn text_tables_inside_prose_are_carved_out() {
    let mail = format!(
        "Hi team,\n\nHere is the result of the query you asked for.\n\n{MYSQL}\nThanks,\nPark\n"
    );
    // The prose is skipped, so the result is partial (exit status 3).
    let out = try_extract("reply.txt", &mail, &[]);
    assert_eq!(
        out.status.code(),
        Some(3),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let doc: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(doc["meta"]["partial"], true);
    assert_eq!(people(&doc, "Reply"), expected(), "{doc}");
    let w = warnings(&doc);
    assert!(
        w.contains("chars of text next to the tables were not read"),
        "{w}"
    );
    assert!(
        w.contains("text tables: read 1 table (1 ASCII box/MySQL)"),
        "{w}"
    );
    let kim = entities(&doc)
        .iter()
        .find(|e| e["properties"]["name"] == "Kim Minsu")
        .unwrap();
    let p = &kim["provenance"][0];
    // Four lines of the greeting move the cell four lines and 58 chars down.
    assert_eq!(p["line"], 9);
    assert_eq!(
        (p["char_start"].as_u64(), p["char_end"].as_u64()),
        (Some(217), Some(226))
    );
    assert_eq!(slice(&mail, 217, 226), "Kim Minsu");
}

#[tokio::test]
async fn http_handler_reads_mysql_output_as_the_cli_does() {
    let cli = extract("staff.txt", MYSQL, &[]);
    let engine = Arc::new(OntologyEngine::new(EngineConfig::default()).unwrap());
    engine.register_provider(Arc::new(OfflineProvider), true);
    let app = http::router(engine);
    let boundary = "TEXTTABLES";
    let mut body = Vec::new();
    body.extend_from_slice(
        format!(
            "--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"staff.txt\"\r\nContent-Type: text/plain\r\n\r\n"
        )
        .as_bytes(),
    );
    body.extend_from_slice(MYSQL.as_bytes());
    body.extend_from_slice(
        format!(
            "\r\n--{boundary}\r\nContent-Disposition: form-data; name=\"options\"\r\nContent-Type: application/json\r\n\r\n{{\"schema_mode\":\"auto\"}}\r\n--{boundary}--\r\n"
        )
        .as_bytes(),
    );
    let req = Request::builder()
        .method("POST")
        .uri("/v1/ontology/extract")
        .header(
            "content-type",
            format!("multipart/form-data; boundary={boundary}"),
        )
        .body(Body::from(body))
        .unwrap();
    let resp = app.oneshot(req).await.unwrap();
    let status = resp.status();
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    assert_eq!(
        status,
        StatusCode::OK,
        "{}",
        String::from_utf8_lossy(&bytes)
    );
    let api: Value = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(records(&api), records(&cli));
    let places = |doc: &Value| -> BTreeSet<String> {
        entities(doc)
            .iter()
            .map(|e| e["provenance"][0].to_string())
            .collect()
    };
    assert_eq!(places(&api), places(&cli));
    assert!(warnings(&api).contains("text tables: read 1 table (1 ASCII box/MySQL)"));
}
