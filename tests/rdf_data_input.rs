//! RDF data files (Turtle, N-Triples, N-Quads, JSON-LD, RDF/XML) are read as an ontology
//! without a model: the same graph from every syntax, each fact citing its line, JSON
//! Pointer or XML element path. This engine's own Turtle and JSON-LD output reads back
//! to the same graph, a broken statement is skipped and named, a schema still holds what
//! does not fit, and HTTP gives what the CLI gives. Offline, no API key, no network.
#![cfg(feature = "documents")]

use std::path::Path;
use std::process::Command;
use std::sync::Arc;

use axum::body::Body;
use axum::http::{Request, StatusCode};
use http_body_util::BodyExt;
use serde_json::Value;
use tower::ServiceExt;

use ontology_engine::api::{http, OntologyEngine};
use ontology_engine::cli::content_type_for;
use ontology_engine::config::EngineConfig;
use ontology_engine::provider::offline::OfflineProvider;
use ontology_engine::schema::{ExtractionOptions, OntologySchema, OutputFormat, SchemaMode};

const BIN: &str = env!("CARGO_BIN_EXE_ontology-anything");

const TURTLE: &str = r#"@prefix ex: <http://example.org/> .
@prefix foaf: <http://xmlns.com/foaf/0.1/> .
@prefix schema: <https://schema.org/> .

ex:alice a foaf:Person ;
    foaf:name "Alice Kim" ;
    foaf:age 31 ;
    foaf:knows ex:bob ;
    schema:worksFor ex:acme .
ex:bob a foaf:Person ;
    foaf:name "Bob Lee" .
ex:acme a schema:Organization ;
    schema:name "Acme" .
"#;

const NTRIPLES: &str = r#"<http://example.org/alice> <http://www.w3.org/1999/02/22-rdf-syntax-ns#type> <http://xmlns.com/foaf/0.1/Person> .
<http://example.org/alice> <http://xmlns.com/foaf/0.1/name> "Alice Kim" .
<http://example.org/alice> <http://xmlns.com/foaf/0.1/age> "31"^^<http://www.w3.org/2001/XMLSchema#integer> .
<http://example.org/alice> <http://xmlns.com/foaf/0.1/knows> <http://example.org/bob> .
<http://example.org/alice> <https://schema.org/worksFor> <http://example.org/acme> .
<http://example.org/bob> <http://www.w3.org/1999/02/22-rdf-syntax-ns#type> <http://xmlns.com/foaf/0.1/Person> .
<http://example.org/bob> <http://xmlns.com/foaf/0.1/name> "Bob Lee" .
<http://example.org/acme> <http://www.w3.org/1999/02/22-rdf-syntax-ns#type> <https://schema.org/Organization> .
<http://example.org/acme> <https://schema.org/name> "Acme" .
"#;

const JSONLD: &str = r#"{
  "@context": {
    "ex": "http://example.org/",
    "foaf": "http://xmlns.com/foaf/0.1/",
    "schema": "https://schema.org/",
    "xsd": "http://www.w3.org/2001/XMLSchema#"
  },
  "@graph": [
    {
      "@id": "ex:alice",
      "@type": "foaf:Person",
      "foaf:name": "Alice Kim",
      "foaf:age": {"@value": "31", "@type": "xsd:integer"},
      "foaf:knows": {"@id": "ex:bob"},
      "schema:worksFor": {"@id": "ex:acme"}
    },
    {"@id": "ex:bob", "@type": "foaf:Person", "foaf:name": "Bob Lee"},
    {"@id": "ex:acme", "@type": "schema:Organization", "schema:name": "Acme"}
  ]
}
"#;

const RDFXML: &str = r#"<?xml version="1.0"?>
<rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"
         xmlns:foaf="http://xmlns.com/foaf/0.1/"
         xmlns:schema="https://schema.org/">
  <foaf:Person rdf:about="http://example.org/alice">
    <foaf:name>Alice Kim</foaf:name>
    <foaf:age rdf:datatype="http://www.w3.org/2001/XMLSchema#integer">31</foaf:age>
    <foaf:knows rdf:resource="http://example.org/bob"/>
    <schema:worksFor rdf:resource="http://example.org/acme"/>
  </foaf:Person>
  <foaf:Person rdf:about="http://example.org/bob">
    <foaf:name>Bob Lee</foaf:name>
  </foaf:Person>
  <schema:Organization rdf:about="http://example.org/acme">
    <schema:name>Acme</schema:name>
  </schema:Organization>
</rdf:RDF>
"#;

/// The N-Triples lines, each in the named graph `<http://example.org/people>`.
fn nquads() -> String {
    NTRIPLES
        .lines()
        .map(|l| {
            format!(
                "{} <http://example.org/people> .\n",
                l.trim_end_matches(" .")
            )
        })
        .collect()
}

fn engine() -> Arc<OntologyEngine> {
    let engine = Arc::new(OntologyEngine::new(EngineConfig::default()).unwrap());
    engine.register_provider(Arc::new(OfflineProvider), true);
    engine
}

async fn try_extract(
    data: &[u8],
    name: &str,
    schema: Option<OntologySchema>,
) -> ontology_engine::error::Result<Value> {
    let ct = content_type_for(Path::new(name));
    let options = ExtractionOptions {
        schema_mode: if schema.is_some() {
            SchemaMode::Strict
        } else {
            SchemaMode::Auto
        },
        output_format: OutputFormat::PropertyGraph,
        ontology_schema: schema,
        ..Default::default()
    };
    engine()
        .extract_sync(data, name.to_string(), ct.map(str::to_string), options)
        .await
}

async fn offline(data: &str, name: &str) -> Value {
    try_extract(data.as_bytes(), name, None)
        .await
        .unwrap_or_else(|e| panic!("{name}: {e}"))
}

fn entities(doc: &Value) -> &Vec<Value> {
    doc["entities"].as_array().unwrap()
}

fn relations(doc: &Value) -> &Vec<Value> {
    doc["relations"].as_array().unwrap()
}

fn count(items: &[Value], ty: &str) -> usize {
    items.iter().filter(|x| x["type"] == ty).count()
}

fn warnings(doc: &Value) -> Vec<String> {
    doc["meta"]["warnings"]
        .as_array()
        .map(|w| {
            w.iter()
                .filter_map(|x| x.as_str().map(str::to_string))
                .collect()
        })
        .unwrap_or_default()
}

/// True when every provenance of the fact names a line or a pointer.
fn located(fact: &Value) -> bool {
    let p = fact["provenance"].as_array().unwrap();
    !p.is_empty()
        && p.iter()
            .all(|p| p["line"].is_u64() || p["pointer"].is_string())
}

fn cli(args: &[&str]) -> std::process::Output {
    Command::new(BIN)
        .args(args)
        .env("RUST_LOG", "warn")
        .output()
        .expect("the CLI runs")
}

#[tokio::test]
async fn five_syntaxes_read_as_the_same_located_graph() {
    let nq = nquads();
    for (name, text) in [
        ("people.ttl", TURTLE),
        ("people.nt", NTRIPLES),
        ("people.nq", nq.as_str()),
        ("people.jsonld", JSONLD),
        ("people.rdf", RDFXML),
    ] {
        let doc = offline(text, name).await;
        let (es, rs) = (entities(&doc), relations(&doc));
        assert_eq!(count(es, "Person"), 2, "{name}: {es:#?}");
        assert_eq!(count(es, "Organization"), 1, "{name}: {es:#?}");
        assert_eq!(es.len(), 3, "{name}: {es:#?}");
        assert_eq!(count(rs, "KNOWS"), 1, "{name}: {rs:#?}");
        assert_eq!(count(rs, "WORKS_FOR"), 1, "{name}: {rs:#?}");
        assert_eq!(rs.len(), 2, "{name}: {rs:#?}");
        for f in es.iter().chain(rs.iter()) {
            assert!(located(f), "{name}: fact without a line or pointer: {f:#}");
        }
        let alice = es
            .iter()
            .find(|e| e["properties"]["name"] == "Alice Kim")
            .unwrap_or_else(|| panic!("{name}: no Alice Kim"));
        assert_eq!(
            alice["properties"]["iri"], "http://example.org/alice",
            "{name}"
        );
        assert_eq!(
            alice["properties"]["age"], 31,
            "{name}: xsd:integer is a number"
        );
        // The KNOWS relation links the two people by their ids.
        let knows = rs.iter().find(|r| r["type"] == "KNOWS").unwrap();
        assert_eq!(knows["source_id"], alice["id"], "{name}");
        assert_eq!(doc["meta"]["ai_calls"], 0, "{name}: read without a model");
        assert!(warnings(&doc).is_empty(), "{name}: {:?}", warnings(&doc));
    }
}

#[tokio::test]
async fn each_syntax_cites_its_own_kind_of_location() {
    let doc = offline(TURTLE, "people.ttl").await;
    let bob = entities(&doc)
        .iter()
        .find(|e| e["properties"]["name"] == "Bob Lee")
        .unwrap();
    assert_eq!(bob["provenance"][0]["line"], 10, "{bob:#}");

    let doc = offline(&nquads(), "people.nq").await;
    let knows = relations(&doc)
        .iter()
        .find(|r| r["type"] == "KNOWS")
        .unwrap();
    assert_eq!(knows["provenance"][0]["line"], 4, "{knows:#}");
    assert_eq!(
        knows["provenance"][0]["section"],
        "http://example.org/people"
    );

    let doc = offline(JSONLD, "people.jsonld").await;
    let bob = entities(&doc)
        .iter()
        .find(|e| e["properties"]["name"] == "Bob Lee")
        .unwrap();
    assert_eq!(bob["provenance"][0]["pointer"], "/@graph/1", "{bob:#}");

    let doc = offline(RDFXML, "people.rdf").await;
    let works = relations(&doc)
        .iter()
        .find(|r| r["type"] == "WORKS_FOR")
        .unwrap();
    assert_eq!(
        works["provenance"][0]["pointer"], "/RDF/Person[1]/worksFor[1]",
        "{works:#}"
    );
}

#[tokio::test]
async fn json_ld_keywords_never_become_types() {
    let doc = offline(JSONLD, "p.jsonld").await;
    for bogus in ["Context", "Graph", "Know", "Id", "Type"] {
        assert_eq!(
            count(entities(&doc), bogus),
            0,
            "{bogus}: {:#?}",
            entities(&doc)
        );
    }
    // A `.json` upload with `@context` is JSON-LD too, not a nested JSON tree.
    let doc = offline(JSONLD, "p.json").await;
    assert_eq!(count(entities(&doc), "Context"), 0);
    assert_eq!(count(relations(&doc), "KNOWS"), 1);
}

#[test]
fn own_turtle_and_json_ld_output_reads_back_to_the_same_graph() {
    let dir = tempfile::tempdir().unwrap();
    let csv = dir.path().join("team.csv");
    std::fs::write(
        &csv,
        "name,role,company\nAlice Kim,Engineer,Acme\nBob Lee,Designer,Acme\nCara Choi,Lead,Initech\n",
    )
    .unwrap();
    let graph = cli(&["extract", csv.to_str().unwrap(), "--offline"]);
    assert!(
        graph.status.success(),
        "{}",
        String::from_utf8_lossy(&graph.stderr)
    );
    let graph: Value = serde_json::from_slice(&graph.stdout).unwrap();
    let ids = |doc: &Value| -> Vec<String> {
        let mut v: Vec<String> = entities(doc)
            .iter()
            .map(|e| e["id"].as_str().unwrap().to_string())
            .collect();
        v.sort();
        v
    };
    assert!(!relations(&graph).is_empty());
    for (format, ext) in [("turtle", "ttl"), ("json_ld", "jsonld")] {
        let out = cli(&["extract", csv.to_str().unwrap(), "--offline", "-f", format]);
        assert!(
            out.status.success(),
            "{format}: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        let file = dir.path().join(format!("team.{ext}"));
        std::fs::write(&file, &out.stdout).unwrap();
        let back = cli(&["extract", file.to_str().unwrap(), "--offline"]);
        assert!(
            back.status.success(),
            "{format}: {}",
            String::from_utf8_lossy(&back.stderr)
        );
        let back: Value = serde_json::from_slice(&back.stdout).unwrap();
        assert_eq!(
            entities(&back).len(),
            entities(&graph).len(),
            "{format}: {back:#}"
        );
        assert_eq!(
            relations(&back).len(),
            relations(&graph).len(),
            "{format}: {back:#}"
        );
        assert_eq!(
            ids(&back),
            ids(&graph),
            "{format}: entity ids survive the round trip"
        );
    }
}

#[tokio::test]
async fn a_broken_line_is_skipped_and_named() {
    let lines: Vec<&str> = NTRIPLES.lines().take(5).collect();
    let broken = format!(
        "{}\n{}\n<http://example.org/alice> <http://xmlns.com/foaf/0.1/age \"31\" .\n{}\n{}\n",
        lines[0], lines[1], lines[3], lines[4]
    );
    let doc = offline(&broken, "broken.nt").await;
    assert_eq!(entities(&doc).len(), 3, "{doc:#}");
    assert_eq!(count(relations(&doc), "KNOWS"), 1);
    assert_eq!(count(relations(&doc), "WORKS_FOR"), 1);
    let w = warnings(&doc);
    assert!(w.iter().any(|w| w.contains("line 3")), "{w:?}");
    assert_eq!(doc["meta"]["partial"], true);

    // Turtle skips only the broken statement too.
    let ttl = TURTLE.replace("foaf:name \"Bob Lee\" .", "foaf:name \"Bob Lee .");
    let doc = offline(&ttl, "broken.ttl").await;
    assert_eq!(count(entities(&doc), "Organization"), 1, "{doc:#}");
    assert!(
        warnings(&doc).iter().any(|w| w.contains("line 11")),
        "{:?}",
        warnings(&doc)
    );
}

#[tokio::test]
async fn empty_and_binary_files_fail_without_a_panic() {
    for (name, data) in [
        ("empty.ttl", Vec::new()),
        (
            "junk.nt",
            vec![0u8, 159, 146, 150, 0, 1, 2, 3, 255, 254, 0, 0, 7],
        ),
        (
            "junk.jsonld",
            b"{\"@context\": {\"ex\": \"http://e/\"}, \"@graph\": [".to_vec(),
        ),
        (
            "junk.ttl",
            b"@prefix ex: <http://e/> .\nex:a ex:p \"open\n".to_vec(),
        ),
    ] {
        let err = try_extract(&data, name, None)
            .await
            .expect_err(&format!("{name} must fail"));
        assert!(!err.to_string().contains("panic"), "{name}: {err}");
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join(name);
        std::fs::write(&path, &data).unwrap();
        let out = cli(&["extract", path.to_str().unwrap(), "--offline"]);
        assert!(!out.status.success(), "{name}");
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(!stderr.contains("panicked"), "{name}: {stderr}");
        assert!(!stderr.trim().is_empty(), "{name}: an error message");
    }
}

#[tokio::test]
async fn strict_schema_holds_what_does_not_fit_with_a_reason() {
    let schema: OntologySchema = serde_yaml::from_str(
        "entity_types:\n  - name: Person\n    properties:\n      name: { type: string }\nrelation_types:\n  - name: KNOWS\n    source: Person\n    target: Person\n",
    )
    .unwrap();
    let doc = try_extract(TURTLE.as_bytes(), "people.ttl", Some(schema))
        .await
        .unwrap();
    assert_eq!(count(entities(&doc), "Person"), 2, "{doc:#}");
    assert_eq!(count(entities(&doc), "Organization"), 0);
    assert_eq!(count(relations(&doc), "KNOWS"), 1);
    let held = doc["held"].as_array().expect("held facts");
    let org = held
        .iter()
        .find(|h| h["type"] == "Organization" || h["fact_type"] == "Organization")
        .unwrap_or_else(|| panic!("Organization held: {held:#?}"));
    assert!(org["reason"].is_string(), "{org:#}");
    assert!(
        held.iter()
            .any(|h| h["type"] == "WORKS_FOR" || h["fact_type"] == "WORKS_FOR"),
        "WORKS_FOR held: {held:#?}"
    );
}

#[test]
fn cli_reads_turtle_offline_without_a_schema() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("p.ttl");
    std::fs::write(&path, TURTLE).unwrap();
    let out = cli(&["extract", path.to_str().unwrap(), "--offline"]);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "{stderr}");
    assert!(!stderr.contains("needs --schema"), "{stderr}");
    let doc: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(count(relations(&doc), "KNOWS"), 1);
}

fn multipart(boundary: &str, filename: &str, content_type: &str, data: &[u8]) -> Vec<u8> {
    let mut body = Vec::new();
    body.extend_from_slice(
        format!(
            "--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"{filename}\"\r\nContent-Type: {content_type}\r\n\r\n"
        )
        .as_bytes(),
    );
    body.extend_from_slice(data);
    body.extend_from_slice(format!("\r\n--{boundary}--\r\n").as_bytes());
    body
}

async fn post(app: &axum::Router, filename: &str, ct: &str, data: &[u8]) -> (StatusCode, Value) {
    let boundary = "RDFBOUNDARY42";
    let req = Request::builder()
        .method("POST")
        .uri("/v1/ontology/extract")
        .header(
            "content-type",
            format!("multipart/form-data; boundary={boundary}"),
        )
        .body(Body::from(multipart(boundary, filename, ct, data)))
        .unwrap();
    let resp = app.clone().oneshot(req).await.unwrap();
    let status = resp.status();
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    (
        status,
        serde_json::from_slice(&bytes).unwrap_or(Value::Null),
    )
}

#[tokio::test]
async fn http_upload_gives_what_the_cli_gives() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("people.ttl");
    std::fs::write(&path, TURTLE).unwrap();
    let out = cli(&["extract", path.to_str().unwrap(), "--offline"]);
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let from_cli: Value = serde_json::from_slice(&out.stdout).unwrap();

    let app = http::router(engine());
    let (status, from_http) = post(&app, "people.ttl", "text/turtle", TURTLE.as_bytes()).await;
    assert_eq!(status, StatusCode::OK, "{from_http:#}");
    assert_eq!(entities(&from_http).len(), entities(&from_cli).len());
    assert_eq!(relations(&from_http).len(), relations(&from_cli).len());
    assert_eq!(count(relations(&from_http), "KNOWS"), 1);

    // An upload with no type of its own is still known by its content.
    let (status, doc) = post(
        &app,
        "upload",
        "application/octet-stream",
        NTRIPLES.as_bytes(),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{doc:#}");
    assert_eq!(entities(&doc).len(), 3, "{doc:#}");

    let (status, doc) = post(
        &app,
        "junk.nt",
        "application/n-triples",
        b"\x00\x9f\x92\x96\x00\x01",
    )
    .await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY, "{doc:#}");
}

#[tokio::test]
async fn classes_in_the_file_are_the_schema_not_facts() {
    let ttl = r#"@prefix ex: <http://example.org/> .
@prefix owl: <http://www.w3.org/2002/07/owl#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
ex:Person a owl:Class ; rdfs:label "Person" .
ex:knows a owl:ObjectProperty ; rdfs:domain ex:Person ; rdfs:range ex:Person .
ex:alice a owl:NamedIndividual , ex:Person ; rdfs:label "Alice Kim"@en , "앨리스"@ko ; ex:knows ex:carol .
"#;
    let doc = offline(ttl, "onto.ttl").await;
    let es = entities(&doc);
    assert_eq!(count(es, "Person"), 1, "{es:#?}");
    assert_eq!(
        count(es, "Resource"),
        1,
        "an untyped target keeps its relation: {es:#?}"
    );
    assert_eq!(es.len(), 2, "classes and properties are not facts: {es:#?}");
    let alice = es.iter().find(|e| e["type"] == "Person").unwrap();
    assert_eq!(alice["properties"]["name"], "Alice Kim");
    assert_eq!(alice["aliases"][0], "앨리스");
    assert_eq!(count(relations(&doc), "KNOWS"), 1);
    assert!(
        warnings(&doc).iter().any(|w| w.contains("Resource")),
        "{:?}",
        warnings(&doc)
    );
    assert!(doc["schema"]["entity_types"]
        .as_array()
        .unwrap()
        .iter()
        .any(|t| t["name"] == "Person"));
}

#[tokio::test]
async fn a_large_n_triples_dump_reads_line_by_line() {
    let mut nt = String::with_capacity(100_000 * 90);
    for i in 0..50_000 {
        nt.push_str(&format!(
            "<http://e.org/p{i}> <http://www.w3.org/1999/02/22-rdf-syntax-ns#type> <http://xmlns.com/foaf/0.1/Person> .\n<http://e.org/p{i}> <http://xmlns.com/foaf/0.1/knows> <http://e.org/p{}> .\n",
            (i + 1) % 50_000
        ));
    }
    let started = std::time::Instant::now();
    let doc = offline(&nt, "dump.nt").await;
    assert_eq!(entities(&doc).len(), 50_000);
    assert_eq!(relations(&doc).len(), 50_000);
    assert!(
        started.elapsed() < std::time::Duration::from_secs(60),
        "100,000 lines took {:?}",
        started.elapsed()
    );
}
