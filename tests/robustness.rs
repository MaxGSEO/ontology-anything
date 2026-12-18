//! Regressions found by running the binary and the server on real inputs (OA-127).
//! No network, no API key.

use axum::body::Body;
use axum::http::{Request, StatusCode};
use http_body_util::BodyExt;
use serde_json::{json, Value};
use std::process::{Command, Output};
use std::sync::Arc;
use tower::ServiceExt;

use ontology_engine::api::http;
use ontology_engine::api::OntologyEngine;
use ontology_engine::config::EngineConfig;
use ontology_engine::pipeline::grounded_v2::structured;
use ontology_engine::schema::{ExtractionOptions, OntologySchema, SchemaMode};

fn extract(file: &std::path::Path, extra: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_ontology-anything"))
        .current_dir(env!("CARGO_MANIFEST_DIR"))
        .env_remove("OPENROUTER_API_KEY")
        .env_remove("ONTOLOGY_CONFIG")
        .env_remove("RUST_LOG")
        .arg("extract")
        .arg(file)
        .args(extra)
        .output()
        .expect("binary runs")
}

fn offline_names(name: &str, body: &str) -> Vec<String> {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join(name);
    std::fs::write(&path, body).unwrap();
    let out = extract(
        &path,
        &["--schema", "examples/team.schema.yaml", "--offline"],
    );
    assert!(
        out.status.success(),
        "{name}: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let doc: Value = serde_json::from_slice(&out.stdout).unwrap();
    doc["entities"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|e| e["properties"]["name"].as_str().map(str::to_string))
        .collect()
}

#[test]
fn offline_yaml_with_one_record_is_a_table_like_json() {
    // Wrapped in a key, as most YAML exports are.
    let names = offline_names(
        "team.yaml",
        "members:\n  - person: Alex Chen\n    role: CTO\n    project: Ontology Engine\n",
    );
    assert_eq!(names, ["Alex Chen", "Ontology Engine"]);
    // A bare mapping is one record.
    let names = offline_names(
        "one.yaml",
        "person: Alex Chen\nrole: CTO\nproject: Ontology Engine\n",
    );
    assert_eq!(names, ["Alex Chen", "Ontology Engine"]);
}

#[test]
fn offline_single_column_csv_lists_entities() {
    let names = offline_names("people.csv", "person\nAlex Chen\nNaru Sol\n");
    assert_eq!(names, ["Alex Chen", "Naru Sol"]);
    // Prose without a CSV type is still not mistaken for a one-column table.
    assert!(structured::parse_csv("Alex leads the team.\nHana designs it.\n").is_none());
}

#[test]
fn offline_prose_without_a_schema_fails_fast_and_says_what_to_add() {
    // Tables get a schema induced from their columns; prose has no model to read it.
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("notes.txt");
    std::fs::write(&path, "Alex Chen leads the Core Platform Team.\n").unwrap();
    let out = extract(&path, &["--offline"]);
    assert!(!out.status.success());
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(err.contains("--offline needs --schema"), "{err}");
    // The error is printed once, not twice (log line + message).
    assert_eq!(err.matches("--offline needs --schema").count(), 1, "{err}");
}

#[test]
fn induced_schemas_in_common_model_shapes_parse() {
    // Properties as a list, a bare type string, a wrapper key, code fences, `entities`.
    let reply = r#"```json
    {"schema": {"entities": [
        {"name": "Product", "properties": [{"name": "name", "type": "string", "required": true},
                                           {"name": "price", "type": "number"}, "sku"]},
        {"name": "Organization", "properties": {"name": "string"}}],
      "relation_types": [{"name": "MAKES", "source": "Organization", "target": "Product",
                          "properties": []}]}}
    ```"#;
    let s = OntologySchema::from_model_text(reply).expect("parses");
    s.validate().expect("valid");
    let product = &s.entity_types[0];
    assert_eq!(product.properties["price"].prop_type, "number");
    assert!(product.properties["name"].required);
    assert_eq!(product.properties["sku"].prop_type, "string");
    assert_eq!(s.entity_types[1].properties["name"].prop_type, "string");
    assert_eq!(s.relation_types[0].name, "MAKES");
}

#[test]
fn extraction_json_schema_asks_every_entity_for_its_name() {
    // Without `name` in the structured-output schema, models drop it and auto-mode
    // entities come back with empty properties.
    for mode in [SchemaMode::Auto, SchemaMode::Hybrid, SchemaMode::Strict] {
        let js = OntologySchema::default().compile_json_schema(mode);
        let item = &js["properties"]["entities"]["items"];
        assert_eq!(item["properties"]["name"]["type"], "string");
        assert!(item["required"]
            .as_array()
            .unwrap()
            .contains(&json!("name")));
    }
}

#[test]
fn misspelled_options_are_rejected_not_ignored() {
    let err = ExtractionOptions::parse(r#"{"schema": {"entity_types": []}}"#).unwrap_err();
    assert!(err.contains("unknown field `schema`"), "{err}");
    assert!(err.contains("ontology_schema"), "{err}");
    assert!(ExtractionOptions::parse("").is_ok());
    assert!(ExtractionOptions::parse("schema_mode: auto").is_ok());
}

#[tokio::test]
async fn http_answers_400_bad_request_for_a_misspelled_option() {
    let engine = Arc::new(OntologyEngine::new(EngineConfig::default()).unwrap());
    let app = http::router(engine);
    let b = "B0UNDARY";
    let body = format!(
        "--{b}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"t.csv\"\r\n\
         Content-Type: text/csv\r\n\r\nperson,role\nA B,CTO\r\n\
         --{b}\r\nContent-Disposition: form-data; name=\"options\"\r\n\r\n\
         {{\"schema\": {{\"entity_types\": [{{\"name\": \"Person\"}}]}}}}\r\n--{b}--\r\n"
    );
    for uri in ["/v1/ontology/extract", "/v1/ontology/jobs"] {
        let req = Request::builder()
            .method("POST")
            .uri(uri)
            .header("content-type", format!("multipart/form-data; boundary={b}"))
            .body(Body::from(body.clone()))
            .unwrap();
        let resp = app.clone().oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST, "{uri}");
        let v: Value =
            serde_json::from_slice(&resp.into_body().collect().await.unwrap().to_bytes()).unwrap();
        assert_eq!(v["error"]["code"], "BAD_REQUEST", "{uri}");
        assert!(v["error"]["message"].as_str().unwrap().contains("`schema`"));
    }
}

#[test]
fn offline_bibtex_with_multilingual_authors_reads_every_person() {
    // `extract refs.bib --offline` printed `internal error: preprocess task panicked`
    // on these and lost the whole file (OA-203).
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("refs.bib");
    std::fs::write(
        &path,
        "@article{k, author={김, 민수 and 이, 영희}, title={한국어 제목 🎉}}\n\
         @article{j, author={田中, 太郎}, title={日本語のタイトル}}\n\
         @article{d, author={Müller, Jürgen and Ñúñez, José}, title={Über Zürich}}\n",
    )
    .unwrap();
    let out = extract(&path, &["--offline"]);
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let doc: Value = serde_json::from_slice(&out.stdout).unwrap();
    let people: Vec<&str> = doc["entities"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|e| e["type"] == "Person")
        .filter_map(|e| e["properties"]["name"].as_str())
        .collect();
    for name in [
        "민수 김",
        "영희 이",
        "太郎 田中",
        "Jürgen Müller",
        "José Ñúñez",
    ] {
        assert!(people.contains(&name), "missing {name}: {people:?}");
    }
    let titles: Vec<&str> = doc["entities"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|e| e["type"] == "Publication")
        .filter_map(|e| e["properties"]["name"].as_str())
        .collect();
    assert_eq!(titles.len(), 3, "{titles:?}");
    assert!(titles.contains(&"한국어 제목 🎉"), "{titles:?}");
}
