//! Tables without a schema become an ontology without a model: the schema is induced from
//! the columns (row type, typed properties, repeated values as entities, foreign keys
//! between tables), offline or when the model cannot be reached.
#![cfg(feature = "documents")]

#[path = "../crates/oa-convert/tests/fixtures/mod.rs"]
mod fixtures;

use axum::body::Body;
use axum::http::{Request, StatusCode};
use http_body_util::BodyExt;
use serde_json::Value;
use std::sync::Arc;
use std::time::Instant;
use tower::ServiceExt;

use ontology_engine::api::{http, OntologyEngine};
use ontology_engine::config::EngineConfig;
use ontology_engine::error::EngineError;
use ontology_engine::provider::mock::MockModelProvider;
use ontology_engine::provider::offline::OfflineProvider;
use ontology_engine::schema::{ExtractionOptions, OutputFormat, SchemaMode};

const TEAM: &str = include_str!("../examples/team.csv");

fn offline_engine() -> Arc<OntologyEngine> {
    let engine = Arc::new(OntologyEngine::new(EngineConfig::default()).unwrap());
    engine.register_provider(Arc::new(OfflineProvider), true);
    engine
}

/// An engine whose model always fails the way a missing key or network does.
fn unreachable_engine() -> Arc<OntologyEngine> {
    let engine = Arc::new(OntologyEngine::new(EngineConfig::default()).unwrap());
    let mock = MockModelProvider::new("down")
        .with_handler(|_, _| Err(EngineError::Provider("connection refused".to_string())));
    engine.register_provider(Arc::new(mock), true);
    engine
}

fn auto(format: OutputFormat) -> ExtractionOptions {
    ExtractionOptions {
        schema_mode: SchemaMode::Auto,
        output_format: format,
        ..Default::default()
    }
}

/// Extracts as the CLI does: the content type comes from the file extension.
async fn run(engine: &Arc<OntologyEngine>, data: &[u8], name: &str) -> Value {
    run_with(engine, data, name, auto(OutputFormat::PropertyGraph)).await
}

/// Like [`run`], but the table goes to the model (`read_tables_with_model`).
async fn run_with_model(engine: &Arc<OntologyEngine>, data: &[u8], name: &str) -> Value {
    let options = ExtractionOptions {
        read_tables_with_model: true,
        ..auto(OutputFormat::PropertyGraph)
    };
    run_with(engine, data, name, options).await
}

async fn run_with(
    engine: &Arc<OntologyEngine>,
    data: &[u8],
    name: &str,
    options: ExtractionOptions,
) -> Value {
    let ct = ontology_engine::cli::content_type_for(std::path::Path::new(name));
    engine
        .extract_sync(data, name.to_string(), ct.map(str::to_string), options)
        .await
        .unwrap_or_else(|e| panic!("{name}: {e}"))
}

async fn offline(data: &[u8], name: &str) -> Value {
    run(&offline_engine(), data, name).await
}

fn entities(doc: &Value) -> &Vec<Value> {
    doc["entities"].as_array().unwrap()
}

fn relations(doc: &Value) -> &Vec<Value> {
    doc["relations"].as_array().unwrap()
}

fn of_type<'a>(doc: &'a Value, ty: &str) -> Vec<&'a Value> {
    entities(doc).iter().filter(|e| e["type"] == ty).collect()
}

fn named<'a>(doc: &'a Value, name: &str) -> &'a Value {
    entities(doc)
        .iter()
        .find(|e| e["properties"]["name"] == name)
        .unwrap_or_else(|| panic!("no entity {name} in {doc:#}"))
}

/// No model, every fact grounded in the text it quotes, schema carried in the result.
fn assert_deterministic(doc: &Value) {
    assert_eq!(doc["meta"]["ai_calls"], 0, "{doc:#}");
    assert_eq!(doc["meta"]["model_used"], "deterministic");
    for x in entities(doc).iter().chain(relations(doc)) {
        assert_eq!(
            x["lineage"]["models"],
            serde_json::json!(["deterministic"]),
            "{x}"
        );
        let provs = x["provenance"].as_array().unwrap();
        assert!(!provs.is_empty(), "{x}");
        for p in provs {
            assert_eq!(p["verified"], true, "{x}");
            assert!(!p["evidence"].as_str().unwrap_or("").is_empty(), "{x}");
            assert!(p["char_start"].is_u64() && p["char_end"].is_u64(), "{x}");
        }
    }
    let types: std::collections::HashSet<&str> = entities(doc)
        .iter()
        .map(|e| e["type"].as_str().unwrap())
        .collect();
    for t in types {
        assert!(
            doc["schema"]["entity_types"]
                .as_array()
                .unwrap()
                .iter()
                .any(|d| d["name"] == t),
            "type {t} missing from the induced schema"
        );
    }
}

fn counts(doc: &Value) -> (usize, usize, Vec<String>) {
    let mut types: Vec<String> = entities(doc)
        .iter()
        .map(|e| e["type"].as_str().unwrap().to_string())
        .collect();
    types.sort();
    (entities(doc).len(), relations(doc).len(), types)
}

#[tokio::test]
async fn team_csv_offline_without_a_schema() {
    let doc = offline(TEAM.as_bytes(), "team.csv").await;
    assert_deterministic(&doc);
    assert_eq!(of_type(&doc, "Person").len(), 4);
    let orgs = of_type(&doc, "Organization");
    assert_eq!(orgs.len(), 3, "{doc:#}");
    let core: Vec<_> = entities(&doc)
        .iter()
        .filter(|e| e["properties"]["name"] == "Core Platform Team")
        .collect();
    assert_eq!(core.len(), 1);
    let core_id = core[0]["id"].as_str().unwrap();
    let members = relations(&doc)
        .iter()
        .filter(|r| r["type"] == "HAS_ORGANIZATION" && r["target_id"] == core_id)
        .count();
    assert_eq!(members, 2);
    // Typed properties and keys come from the columns.
    let person = doc["schema"]["entity_types"]
        .as_array()
        .unwrap()
        .iter()
        .find(|t| t["name"] == "Person")
        .unwrap();
    assert_eq!(person["keys"], serde_json::json!(["name"]));
    assert_eq!(person["properties"]["role"]["type"], "string");
    // Every fact points at its line.
    assert_eq!(named(&doc, "Hana Kim")["provenance"][0]["line"], 5);
}

#[tokio::test]
async fn encodings_give_the_same_graph_as_utf8() {
    let base = counts(&offline(TEAM.as_bytes(), "team.csv").await);
    let mut utf16 = vec![0xFF, 0xFE];
    for u in TEAM.encode_utf16() {
        utf16.extend_from_slice(&u.to_le_bytes());
    }
    let doc = offline(&utf16, "team.csv").await;
    assert_deterministic(&doc);
    assert_eq!(counts(&doc), base, "UTF-16 BOM");

    let korean = "이름,부서,직급\n김민지,개발팀,선임\n이준호,개발팀,책임\n박서연,디자인팀,선임\n";
    let base = counts(&offline(korean.as_bytes(), "staff.csv").await);
    assert!(base.1 >= 2, "{base:?}");
    let (cp949, _, bad) = encoding_rs::EUC_KR.encode(korean);
    assert!(!bad);
    let doc = offline(&cp949, "staff.csv").await;
    assert_deterministic(&doc);
    assert_eq!(counts(&doc), base, "CP949");
    assert_eq!(of_type(&doc, "부서").len(), 2, "{doc:#}");

    let japanese = "名前,部署\n田中太郎,営業部\n鈴木花子,営業部\n佐藤健,開発部\n";
    let base = counts(&offline(japanese.as_bytes(), "staff.csv").await);
    let (sjis, _, bad) = encoding_rs::SHIFT_JIS.encode(japanese);
    assert!(!bad);
    let doc = offline(&sjis, "staff.csv").await;
    assert_deterministic(&doc);
    assert_eq!(counts(&doc), base, "Shift_JIS");
}

#[tokio::test]
async fn xlsx_sheets_link_by_foreign_key_with_sheet_and_cells() {
    let xlsx = fixtures::xlsx(&[
        (
            "Customers",
            &[
                &["customer_id", "name", "city"],
                &["C1", "Acme Corp", "Seoul"],
                &["C2", "Globex", "Busan"],
                &["C3", "Initech", "Seoul"],
            ],
        ),
        (
            "Orders",
            &[
                &["order_id", "customer_id", "product", "amount"],
                &["O1", "C1", "Widget", "120.5"],
                &["O2", "C1", "Gadget", "80"],
                &["O3", "C2", "Widget", "42"],
                &["O4", "C3", "Gizmo", "7"],
            ],
        ),
    ]);
    let doc = offline(&xlsx, "shop.xlsx").await;
    assert_deterministic(&doc);
    let fk: Vec<&Value> = relations(&doc)
        .iter()
        .filter(|r| r["type"] == "HAS_CUSTOMER")
        .collect();
    assert_eq!(fk.len(), 4, "{doc:#}");
    let acme = named(&doc, "Acme Corp");
    assert_eq!(acme["type"], "Customer");
    assert_eq!(
        fk.iter().filter(|r| r["target_id"] == acme["id"]).count(),
        2
    );
    let p = &acme["provenance"][0];
    assert_eq!(p["sheet"], "Customers");
    assert_eq!(p["cell_range"], "B2", "{p}");
    let link = &fk[0]["provenance"][0];
    assert_eq!(link["sheet"], "Orders");
    assert!(link["cell_range"].is_string(), "{link}");
    // The foreign key is in the schema with its cardinality.
    let rel = doc["schema"]["relation_types"]
        .as_array()
        .unwrap()
        .iter()
        .find(|r| r["name"] == "HAS_CUSTOMER")
        .expect("foreign key relation type");
    assert_eq!(rel["target"], "Customer");
    // Repeated short values (city) become entities; Seoul is one.
    assert_eq!(
        entities(&doc)
            .iter()
            .filter(|e| e["properties"]["name"] == "Seoul")
            .count(),
        1
    );
}

#[tokio::test]
async fn folder_of_csv_files_links_by_foreign_key() {
    let zip = fixtures::zip_of(&[
        (
            "shop/customers.csv",
            "customer_id,name,city\nC1,Acme Corp,Seoul\nC2,Globex,Busan\n".to_string(),
        ),
        (
            "shop/orders.csv",
            "order_id,customer_id,product\nO1,C1,Widget\nO2,C2,Gadget\nO3,C1,Gizmo\n".to_string(),
        ),
    ]);
    let doc = offline(&zip, "shop.zip").await;
    assert_deterministic(&doc);
    let fk: Vec<&Value> = relations(&doc)
        .iter()
        .filter(|r| r["type"] == "HAS_CUSTOMER")
        .collect();
    assert_eq!(fk.len(), 3, "{doc:#}");
    assert_eq!(fk[0]["provenance"][0]["file"], "shop/orders.csv");
    assert_eq!(
        named(&doc, "Acme Corp")["provenance"][0]["file"],
        "shop/customers.csv"
    );
}

#[tokio::test]
async fn json_array_and_jsonl_records() {
    let json = r#"[
  {"name": "Alex Chen", "team": "Platform", "age": 34},
  {"name": "Hana Kim", "team": "Design", "age": 29},
  {"name": "Mina Cho", "team": "Platform", "age": 41}
]"#;
    let doc = offline(json.as_bytes(), "people.json").await;
    assert_deterministic(&doc);
    assert_eq!(of_type(&doc, "Team").len(), 2, "{doc:#}");
    assert_eq!(named(&doc, "Alex Chen")["properties"]["age"], 34);

    let jsonl = "{\"name\":\"Alex Chen\",\"team\":\"Platform\"}\n{\"name\":\"Hana Kim\",\"team\":\"Design\"}\n{\"name\":\"Mina Cho\",\"team\":\"Platform\"}\n";
    let doc = offline(jsonl.as_bytes(), "people.jsonl").await;
    assert_deterministic(&doc);
    assert_eq!(of_type(&doc, "Team").len(), 2, "{doc:#}");
    assert_eq!(relations(&doc).len(), 3);
}

#[tokio::test]
async fn awkward_tables_do_not_panic() {
    // A header and nothing else: an empty graph and a warning that says so.
    let doc = offline(b"name,team\n", "empty.csv").await;
    assert!(entities(&doc).is_empty());
    let w = doc["meta"]["warnings"].to_string();
    assert!(w.contains("no data rows"), "{doc:#}");

    // Duplicate and empty headers keep every column under its own key.
    let doc = offline(
        b"name,team,team,,note\nAlex,Core,Ops,x1,\nHana,Core,Ops,x2,\nMina,Edge,Ops,x3,\n",
        "dup.csv",
    )
    .await;
    assert_deterministic(&doc);
    let alex = &named(&doc, "Alex")["properties"];
    assert!(
        alex.get("team").is_some() && alex.get("team_2").is_some(),
        "{alex}"
    );
    assert_eq!(alex["column_4"], "x1", "{alex}");
    assert!(
        alex.get("note").is_none(),
        "all-empty column has no values: {alex}"
    );

    // Rows shorter and longer than the header.
    let doc = offline(
        b"name,team,city\nAlex,Core\nHana,Core,Seoul,extra\nMina,Edge,Seoul\n",
        "ragged.csv",
    )
    .await;
    assert_deterministic(&doc);
    assert_eq!(
        entities(&doc)
            .iter()
            .filter(|e| e["properties"]["name"] == "Alex")
            .count(),
        1
    );

    // One column.
    let doc = offline(b"person\nAlex Chen\nHana Kim\n", "people.csv").await;
    assert_deterministic(&doc);
    assert_eq!(of_type(&doc, "Person").len(), 2, "{doc:#}");
}

#[tokio::test]
async fn same_input_same_bytes() {
    let strip = |mut v: Value| {
        v["meta"].as_object_mut().unwrap().remove("elapsed_ms");
        v
    };
    let a = strip(offline(TEAM.as_bytes(), "team.csv").await);
    let b = strip(offline(TEAM.as_bytes(), "team.csv").await);
    assert_eq!(
        serde_json::to_string(&a).unwrap(),
        serde_json::to_string(&b).unwrap()
    );
}

#[tokio::test]
async fn unreachable_model_falls_back_with_a_warning() {
    let engine = unreachable_engine();
    let doc = run_with_model(&engine, TEAM.as_bytes(), "team.csv").await;
    assert_deterministic(&doc);
    assert_eq!(of_type(&doc, "Organization").len(), 3);
    let w = doc["meta"]["warnings"].to_string();
    assert!(w.contains("induced without a model"), "{w}");
    // Prose has nothing to fall back on: the model error stands.
    let err = engine
        .extract_sync(
            b"Alex Chen leads the Core Platform Team.",
            "notes.txt".into(),
            None,
            auto(OutputFormat::PropertyGraph),
        )
        .await
        .unwrap_err();
    assert!(matches!(err, EngineError::Provider(_)), "{err}");
}

#[tokio::test]
async fn reachable_model_keeps_the_model_path() {
    let engine = Arc::new(OntologyEngine::new(EngineConfig::default()).unwrap());
    let mock = MockModelProvider::new("up").with_handler(|_, _| {
        Ok(r#"{"entity_types":[{"name":"Person","properties":{"name":{"type":"string","required":true}},"keys":["name"]}],"relation_types":[]}"#.to_string())
    });
    engine.register_provider(Arc::new(mock), true);
    // Without the opt-in, the same table never reaches the reachable model.
    let first = run(&engine, TEAM.as_bytes(), "team.csv").await;
    assert_deterministic(&first);
    let doc = run_with_model(&engine, TEAM.as_bytes(), "team.csv").await;
    assert!(
        doc["meta"]["ai_calls"].as_u64().unwrap_or(0) >= 1,
        "{:#}",
        doc["meta"]
    );
    assert!(!doc["meta"]["warnings"]
        .to_string()
        .contains("induced without a model"));
}

#[tokio::test]
async fn http_upload_without_schema_reads_without_a_model() {
    let engine = unreachable_engine();
    let boundary = "TABLEBOUNDARY";
    let mut body = Vec::new();
    body.extend_from_slice(format!("--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"team.csv\"\r\nContent-Type: text/csv\r\n\r\n").as_bytes());
    body.extend_from_slice(TEAM.as_bytes());
    body.extend_from_slice(format!("\r\n--{boundary}--\r\n").as_bytes());
    let req = Request::builder()
        .method("POST")
        .uri("/v1/ontology/extract")
        .header(
            "content-type",
            format!("multipart/form-data; boundary={boundary}"),
        )
        .body(Body::from(body))
        .unwrap();
    let resp = http::router(engine).oneshot(req).await.unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let doc: Value =
        serde_json::from_slice(&resp.into_body().collect().await.unwrap().to_bytes()).unwrap();
    assert_deterministic(&doc);
    assert_eq!(of_type(&doc, "Organization").len(), 3);
}

#[tokio::test]
async fn every_output_format_serializes() {
    let engine = offline_engine();
    for format in OutputFormat::ALL {
        let bytes = engine
            .extract_sync_json(TEAM.as_bytes(), "team.csv".into(), None, auto(format))
            .await
            .unwrap_or_else(|e| panic!("{}: {e}", format.as_str()));
        let text = String::from_utf8_lossy(&bytes);
        assert!(
            text.contains("Core Platform Team"),
            "{}: {text}",
            format.as_str()
        );
    }
}

#[tokio::test]
async fn twenty_thousand_rows_in_ten_seconds() {
    let mut csv = String::from("order_id,customer,region,status,amount,placed_on\n");
    let regions = ["North", "South", "East", "West"];
    let statuses = ["open", "shipped", "returned"];
    for i in 0..20_000 {
        csv.push_str(&format!(
            "O{i},Customer {},{},{},{}.{:02},2026-{:02}-{:02}\n",
            i % 500,
            regions[i % 4],
            statuses[i % 3],
            i % 1000,
            i % 100,
            i % 12 + 1,
            i % 28 + 1
        ));
    }
    let (wall, cpu) = (Instant::now(), cpu_seconds());
    let doc = offline(csv.as_bytes(), "orders.csv").await;
    let secs = cpu_seconds() - cpu;
    // CPU time bounds the engine's own work; wall time also counts whatever else the
    // machine runs (on a Mac at load 45 this run took 11 s of wall time for 4.8 s of CPU).
    assert!(
        secs < 10.0,
        "took {secs:.1}s of CPU ({:.1}s wall)",
        wall.elapsed().as_secs_f64()
    );
    assert_eq!(doc["meta"]["ai_calls"], 0);
    assert_eq!(of_type(&doc, "Region").len(), 4, "{:#}", doc["schema"]);
    assert!(entities(&doc).len() >= 20_000);
}

/// CPU seconds (user and system) this process has used so far; wall seconds where the
/// platform has no `getrusage`.
fn cpu_seconds() -> f64 {
    #[cfg(unix)]
    {
        // SAFETY: getrusage writes into a zeroed, correctly sized struct.
        let ru = unsafe {
            let mut ru: libc::rusage = std::mem::zeroed();
            libc::getrusage(libc::RUSAGE_SELF, &mut ru);
            ru
        };
        let secs = |t: libc::timeval| t.tv_sec as f64 + t.tv_usec as f64 / 1e6;
        secs(ru.ru_utime) + secs(ru.ru_stime)
    }
    #[cfg(not(unix))]
    {
        static START: std::sync::OnceLock<Instant> = std::sync::OnceLock::new();
        START.get_or_init(Instant::now).elapsed().as_secs_f64()
    }
}
