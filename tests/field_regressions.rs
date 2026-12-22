//! Regressions for defects found by running the default strategy on live documents
//! (2026-12-12). Everything here runs offline: a mock provider plays the model, or a fake
//! OpenRouter server on localhost when the CLI itself is under test.
//!
//! Test names start with the item they cover: `dense_chunk`, `prose_is_not_csv`,
//! `record_table`, `provenance`, `cross_chunk`, `conflict`, `json_ld`, `schema_`, `holdout`.

use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use ontology_engine::api::OntologyEngine;
use ontology_engine::config::EngineConfig;
use ontology_engine::ir::stable_entity_id;
use ontology_engine::provider::mock::MockModelProvider;
use ontology_engine::provider::offline::OfflineProvider;
use ontology_engine::provider::CompletionRequest;
use ontology_engine::schema::{ExtractionOptions, OntologySchema, OutputFormat, SchemaMode};

fn fixture(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/field")
        .join(name)
}

fn read(name: &str) -> Vec<u8> {
    std::fs::read(fixture(name)).unwrap()
}

fn schema(name: &str) -> OntologySchema {
    ontology_engine::cli::load_schema(&fixture(name)).unwrap()
}

fn opts(schema: OntologySchema, mode: SchemaMode) -> ExtractionOptions {
    ExtractionOptions {
        schema_mode: mode,
        output_format: OutputFormat::PropertyGraph,
        ontology_schema: Some(schema),
        ..Default::default()
    }
}

/// The document text of a schema-driven extraction request.
fn body(req: &CompletionRequest) -> String {
    let p = &req.user_prompt;
    let a = p.find("<UNTRUSTED_DATA>\n").map_or(0, |i| i + 17);
    let b = p.rfind("\n</UNTRUSTED_DATA>").unwrap_or(p.len());
    p[a..b.max(a)].to_string()
}

fn is_extraction(req: &CompletionRequest) -> bool {
    req.system_prompt.starts_with("SCHEMA_EXTRACTION")
}

type Seen = Arc<Mutex<Vec<CompletionRequest>>>;

/// An engine whose model answers schema-driven extraction with `reader(body)` (a JSON
/// object with `entities` and `relations`) and everything else with an empty object.
fn engine_with<F>(reader: F, limit: Option<usize>) -> (Arc<OntologyEngine>, Seen)
where
    F: Fn(&str) -> String + Send + Sync + 'static,
{
    let seen: Seen = Arc::new(Mutex::new(Vec::new()));
    let log = seen.clone();
    let mut mock = MockModelProvider::new("field").with_handler(move |req, _| {
        log.lock().unwrap().push(req.clone());
        Ok(if is_extraction(req) {
            reader(&body(req))
        } else {
            "{}".to_string()
        })
    });
    if let Some(n) = limit {
        mock = mock.with_output_limit(n);
    }
    let engine = Arc::new(OntologyEngine::new(EngineConfig::default()).unwrap());
    engine.register_provider(Arc::new(mock), true);
    (engine, seen)
}

fn offline_engine() -> Arc<OntologyEngine> {
    let engine = Arc::new(OntologyEngine::new(EngineConfig::default()).unwrap());
    engine.register_provider(Arc::new(OfflineProvider), true);
    engine
}

async fn run(engine: &Arc<OntologyEngine>, file: &str, data: &[u8], o: ExtractionOptions) -> Value {
    engine
        .extract_sync(data, file.to_string(), None, o)
        .await
        .unwrap()
}

fn ent(id: &str, ty: &str, name: &str, props: Value, evidence: &str) -> Value {
    let mut p = props.as_object().cloned().unwrap_or_default();
    p.insert("name".into(), json!(name));
    json!({"id": id, "type": ty, "name": name, "properties": p, "evidence": evidence})
}

fn rel(ty: &str, s: &str, t: &str, evidence: &str, props: Value) -> Value {
    json!({"type": ty, "source_id": s, "target_id": t, "evidence": evidence, "properties": props})
}

fn facts(entities: Vec<Value>, relations: Vec<Value>) -> String {
    json!({"entities": entities, "relations": relations}).to_string()
}

fn entities(out: &Value) -> Vec<Value> {
    out["entities"].as_array().cloned().unwrap_or_default()
}

fn relations(out: &Value) -> Vec<Value> {
    out["relations"].as_array().cloned().unwrap_or_default()
}

fn held(out: &Value, reason: &str) -> Vec<Value> {
    out["held"]
        .as_array()
        .into_iter()
        .flatten()
        .filter(|h| h["reason"] == reason)
        .cloned()
        .collect()
}

fn names_of(out: &Value, ty: &str) -> Vec<String> {
    let mut v: Vec<String> = entities(out)
        .iter()
        .filter(|e| e["type"] == ty)
        .filter_map(|e| e["properties"]["name"].as_str().map(str::to_string))
        .collect();
    v.sort();
    v
}

fn find_entity<'a>(out: &'a Value, name: &str) -> Option<&'a Value> {
    out["entities"]
        .as_array()?
        .iter()
        .find(|e| e["properties"]["name"] == name)
}

fn name_by_id(out: &Value, id: &Value) -> String {
    entities(out)
        .iter()
        .find(|e| e["id"] == *id)
        .and_then(|e| e["properties"]["name"].as_str().map(str::to_string))
        .unwrap_or_default()
}

/// `(source name, relation, target name)` of every relation.
fn edges(out: &Value) -> Vec<(String, String, String)> {
    let mut v: Vec<_> = relations(out)
        .iter()
        .map(|r| {
            (
                name_by_id(out, &r["source_id"]),
                r["type"].as_str().unwrap_or_default().to_string(),
                name_by_id(out, &r["target_id"]),
            )
        })
        .collect();
    v.sort();
    v
}

// ---------------------------------------------------------------------------------------
// The staff directory reader: one Employee and Department per sentence.
// ---------------------------------------------------------------------------------------

/// Reads `<First Last> ... the <Dept> department` sentences.
fn staff_reader(body: &str) -> String {
    let (mut es, mut rs) = (Vec::new(), Vec::new());
    for (i, s) in body.split_inclusive(". ").enumerate() {
        let s = s.trim();
        let words: Vec<&str> = s.split_whitespace().collect();
        let Some(d) = s.find(" department") else {
            continue;
        };
        let Some(the) = s[..d].rfind("the ") else {
            continue;
        };
        if words.len() < 3 || !words[0].chars().next().is_some_and(char::is_uppercase) {
            continue;
        }
        let person = format!("{} {}", words[0], words[1]);
        let dept = &s[the + 4..d];
        let (p, q) = (format!("p{i}"), format!("d{i}"));
        es.push(ent(&p, "Employee", &person, json!({}), s));
        es.push(ent(&q, "Department", dept, json!({}), s));
        rs.push(rel("WORKS_IN", &p, &q, s, json!({})));
    }
    facts(es, rs)
}

fn staff_in(text: &str) -> Vec<String> {
    let mut v: Vec<String> = text
        .split_inclusive(". ")
        .filter(|s| s.contains(" department"))
        .filter_map(|s| {
            let w: Vec<&str> = s.split_whitespace().collect();
            (w.len() > 2 && w[0].chars().next().is_some_and(char::is_uppercase))
                .then(|| format!("{} {}", w[0], w[1]))
        })
        .collect();
    v.sort();
    v.dedup();
    v
}

// ---------------------------------------------------------------------------------------
// 1. dense_chunk
// ---------------------------------------------------------------------------------------

#[tokio::test]
async fn dense_chunk_cut_off_reply_is_split_and_extracted_again() {
    let text = String::from_utf8(read("dense.txt")).unwrap();
    // Replies longer than 2,500 characters are cut, as at a low output token limit.
    let (engine, seen) = engine_with(staff_reader, Some(2_500));
    let out = run(
        &engine,
        "dense.txt",
        text.as_bytes(),
        opts(schema("hr.schema.yaml"), SchemaMode::Strict),
    )
    .await;
    let want = staff_in(&text);
    assert!(want.len() >= 20, "fixture has {} people", want.len());
    let got = names_of(&out, "Employee");
    let missing: Vec<&String> = want.iter().filter(|n| !got.contains(n)).collect();
    assert!(missing.is_empty(), "lost to the cut-off reply: {missing:?}");
    assert!(held(&out, "chunk_failed").is_empty());
    assert!(out["meta"].get("partial").is_none(), "{}", out["meta"]);
    let calls = seen
        .lock()
        .unwrap()
        .iter()
        .filter(|r| is_extraction(r))
        .count();
    assert!(calls > 1, "the cut-off chunk was not split ({calls} calls)");
}

#[tokio::test]
async fn dense_chunk_requests_a_raised_output_limit() {
    let (engine, seen) = engine_with(staff_reader, None);
    run(
        &engine,
        "dense.txt",
        &read("dense.txt"),
        opts(schema("hr.schema.yaml"), SchemaMode::Strict),
    )
    .await;
    let limits: Vec<Option<u32>> = seen
        .lock()
        .unwrap()
        .iter()
        .filter(|r| is_extraction(r))
        .map(|r| r.max_tokens)
        .collect();
    assert!(!limits.is_empty());
    for l in limits {
        assert_eq!(
            l,
            Some(ontology_engine::provider::DEFAULT_MAX_OUTPUT_TOKENS)
        );
    }
    const {
        assert!(
            ontology_engine::provider::DEFAULT_MAX_OUTPUT_TOKENS
                > ontology_engine::provider::LEGACY_MAX_TOKENS
        )
    };
}

#[tokio::test]
async fn dense_chunk_failed_part_is_held_with_its_char_range() {
    let text = String::from_utf8(read("dense.txt")).unwrap();
    // The model never answers for the part that names Hiro Dubois.
    let (engine, _) = engine_with(
        |b| {
            if b.contains("Hiro Dubois") {
                "I cannot help with that.".to_string()
            } else {
                staff_reader(b)
            }
        },
        None,
    );
    let out = run(
        &engine,
        "dense.txt",
        text.as_bytes(),
        opts(schema("hr.schema.yaml"), SchemaMode::Strict),
    )
    .await;
    let failed = held(&out, "chunk_failed");
    assert_eq!(failed.len(), 1, "{failed:?}");
    let f = &failed[0];
    let (a, b) = (
        f["provenance"]["char_start"].as_u64().unwrap() as usize,
        f["provenance"]["char_end"].as_u64().unwrap() as usize,
    );
    let chars: Vec<char> = text.chars().collect();
    let part: String = chars[a..b].iter().collect();
    assert!(
        part.contains("Hiro Dubois"),
        "range {a}-{b} is not the failed part"
    );
    assert!(b - a < 400, "the failure was not narrowed down: {a}-{b}");
    assert!(f["detail"]["error"].as_str().is_some_and(|e| !e.is_empty()));
    assert_eq!(out["meta"]["partial"], true);
    assert!(out["meta"]["warnings"][0]
        .as_str()
        .unwrap()
        .contains(&format!("{a}-{b}")));
    // Everyone else is still there.
    let got = names_of(&out, "Employee");
    assert!(got.len() + 3 >= staff_in(&text).len(), "{got:?}");
    assert!(!got.contains(&"Hiro Dubois".to_string()));
}

#[tokio::test]
async fn dense_chunk_cut_off_reply_marks_tuned_strategies_partial() {
    use ontology_engine::pipeline::grounded_v2::{GroundedV2Config, GroundedV2Strategy};
    let mock = MockModelProvider::new("cut")
        .with_handler(|req, _| {
            let mut out = String::new();
            for line in req.user_prompt.lines() {
                if let Some((n, _)) = line.strip_prefix("[s").and_then(|r| r.split_once("] ")) {
                    out.push_str(&format!("E|e{n}|Person|Mina Park|s{n}\n"));
                }
            }
            Ok(out)
        })
        .with_output_limit(30);
    let engine = Arc::new(OntologyEngine::new(EngineConfig::default()).unwrap());
    engine.register_provider(Arc::new(mock), true);
    engine.register_strategy(Arc::new(GroundedV2Strategy::new(
        GroundedV2Config::default(),
    )));
    let text = "Mina Park joined Lumen Labs. Mina Park leads Aurora. Mina Park lives in Busan.";
    let person: OntologySchema = serde_yaml::from_str(
        "entity_types:\n  - name: Person\n    properties:\n      name: { type: string, required: true }\n    keys: [name]\n",
    )
    .unwrap();
    let mut o = opts(person, SchemaMode::Strict);
    o.extraction_strategy = "grounded_v2".into();
    let out = run(&engine, "t.txt", text.as_bytes(), o).await;
    assert_eq!(out["meta"]["partial"], true, "{}", out["meta"]);
    assert!(out["meta"]["warnings"][0]
        .as_str()
        .unwrap()
        .contains("output token limit"));
}

/// A fake OpenRouter: answers chat completions with `reply(system, user)` and reports
/// `finish_reason: length` when the reply starts with `CUT:`.
async fn fake_openrouter<F>(reply: F) -> String
where
    F: Fn(&str, &str) -> String + Send + Sync + 'static,
{
    use axum::routing::post;
    let reply = Arc::new(reply);
    let app = axum::Router::new().route(
        "/chat/completions",
        post(move |axum::Json(req): axum::Json<Value>| {
            let reply = reply.clone();
            async move {
                let msgs = req["messages"].as_array().cloned().unwrap_or_default();
                let text = |role: &str| -> String {
                    msgs.iter()
                        .filter(|m| m["role"] == role)
                        .map(|m| match &m["content"] {
                            Value::String(s) => s.clone(),
                            Value::Array(parts) => parts
                                .iter()
                                .filter_map(|p| p["text"].as_str())
                                .collect::<Vec<_>>()
                                .join("\n"),
                            _ => String::new(),
                        })
                        .collect::<Vec<_>>()
                        .join("\n")
                };
                let r = reply(&text("system"), &text("user"));
                let (content, finish) = match r.strip_prefix("CUT:") {
                    Some(c) => (c.to_string(), "length"),
                    None => (r, "stop"),
                };
                axum::Json(json!({
                    "model": "fake/model",
                    "choices": [{"message": {"role": "assistant", "content": content}, "finish_reason": finish}],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 10}
                }))
            }
        }),
    );
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });
    format!("http://{addr}")
}

fn cli(base_url: &str, args: &[&str]) -> std::process::Output {
    let home = tempfile::tempdir().unwrap();
    std::process::Command::new(env!("CARGO_BIN_EXE_ontology-anything"))
        .args(args)
        .env("OPENROUTER_BASE_URL", base_url)
        .env("OPENROUTER_API_KEY", "test-key")
        .env("HOME", home.path())
        .env_remove("ONTOLOGY_CONFIG")
        .env_remove("OPENROUTER_DECISION_MODEL")
        .output()
        .unwrap()
}

#[tokio::test(flavor = "multi_thread")]
async fn dense_chunk_cli_exits_3_on_a_partial_result() {
    let url = fake_openrouter(|system, user| {
        if !system.starts_with("SCHEMA_EXTRACTION") {
            return "{}".into();
        }
        let a = user.find("<UNTRUSTED_DATA>\n").map_or(0, |i| i + 17);
        let b = user.rfind("\n</UNTRUSTED_DATA>").unwrap_or(user.len());
        let body = &user[a..b.max(a)];
        if body.contains("Hiro Dubois") {
            "CUT:{\"entities\":[{\"id\":\"e1\"".into()
        } else {
            staff_reader(body)
        }
    })
    .await;
    let dir = tempfile::tempdir().unwrap();
    let out_path = dir.path().join("out.json");
    let o = tokio::task::spawn_blocking({
        let out_path = out_path.clone();
        move || {
            cli(
                &url,
                &[
                    "extract",
                    fixture("dense.txt").to_str().unwrap(),
                    "--schema",
                    fixture("hr.schema.yaml").to_str().unwrap(),
                    "--mode",
                    "strict",
                    "-o",
                    out_path.to_str().unwrap(),
                ],
            )
        }
    })
    .await
    .unwrap();
    let stderr = String::from_utf8_lossy(&o.stderr);
    assert_eq!(o.status.code(), Some(3), "stderr: {stderr}");
    assert!(stderr.contains("partial"), "{stderr}");
    let out: Value = serde_json::from_slice(&std::fs::read(&out_path).unwrap()).unwrap();
    assert_eq!(out["meta"]["partial"], true);
    assert_eq!(held(&out, "chunk_failed").len(), 1);
}

// ---------------------------------------------------------------------------------------
// 2. prose_is_not_csv
// ---------------------------------------------------------------------------------------

#[test]
fn prose_is_not_csv_sentences_with_commas_are_not_a_table() {
    use ontology_engine::pipeline::grounded_v2::structured::detect_and_parse;
    for f in ["prose_commas.txt", "conflict_sym.txt"] {
        let t = String::from_utf8(read(f)).unwrap();
        assert!(
            detect_and_parse(&t, "text/plain").is_none(),
            "{f} read as a table"
        );
    }
    // Real CSV still is one, with or without a CSV media type.
    let csv = String::from_utf8(read("contracts.csv")).unwrap();
    assert!(detect_and_parse(&csv, "text/plain").is_some());
    assert!(detect_and_parse(&csv, "text/csv").is_some());
}

#[tokio::test]
async fn prose_is_not_csv_comma_prose_goes_to_the_model() {
    for f in ["prose_commas.txt", "conflict_sym.txt", "prose_uneven.txt"] {
        let (engine, seen) = engine_with(|_| facts(vec![], vec![]), None);
        let out = run(
            &engine,
            f,
            &read(f),
            opts(schema("biz.schema.yaml"), SchemaMode::Strict),
        )
        .await;
        let bodies: Vec<String> = seen
            .lock()
            .unwrap()
            .iter()
            .filter(|r| is_extraction(r))
            .map(body)
            .collect();
        assert_eq!(bodies.len(), 1, "{f}: {bodies:?}");
        let text = String::from_utf8(read(f)).unwrap();
        assert!(
            bodies[0].contains(text.lines().next().unwrap().trim()),
            "{f}"
        );
        assert!(out["meta"].get("partial").is_none());
    }
}

// ---------------------------------------------------------------------------------------
// 3. record_table
// ---------------------------------------------------------------------------------------

#[tokio::test]
async fn record_table_contracts_map_headers_without_a_model() {
    let (engine, seen) = engine_with(|_| facts(vec![], vec![]), None);
    let out = run(
        &engine,
        "contracts.csv",
        &read("contracts.csv"),
        opts(schema("biz.schema.yaml"), SchemaMode::Strict),
    )
    .await;
    assert!(
        seen.lock().unwrap().is_empty(),
        "a model was called for a record table"
    );
    let c: Vec<&Value> = out["entities"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|e| e["type"] == "Contract")
        .collect();
    assert_eq!(c.len(), 2, "{}", out["entities"]);
    let first = c
        .iter()
        .find(|e| e["properties"]["contract_id"] == "C-2001")
        .expect("C-2001");
    assert!(first["properties"]["value_usd"].is_number(), "{}", first);
    assert!(first["properties"]["signed_on"].as_str().unwrap().len() == 10);
    assert_eq!(names_of(&out, "Company").len(), 2);
    let e = edges(&out);
    assert_eq!(
        e.iter().filter(|(_, r, _)| r == "WITH_SUPPLIER").count(),
        2,
        "{e:?}"
    );
    assert_eq!(out["meta"]["ai_calls"].as_u64().unwrap_or(0), 0);
}

#[tokio::test]
async fn record_table_units_enums_and_total_rows() {
    let out = run(
        &offline_engine(),
        "products_total.csv",
        &read("products_total.csv"),
        opts(schema("products.schema.yaml"), SchemaMode::Strict),
    )
    .await;
    let p: Vec<&Value> = out["entities"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|e| e["type"] == "Product")
        .collect();
    assert_eq!(
        p.len(),
        2,
        "the Total row was read as a product: {}",
        out["entities"]
    );
    for e in &p {
        assert!(e["properties"]["price"].is_number(), "{e}");
        let s = e["properties"]["stock_status"].as_str().unwrap();
        assert!(
            ["in_stock", "back_order", "out_of_stock"].contains(&s),
            "{s}"
        );
    }
    assert!(!names_of(&out, "Product")
        .iter()
        .any(|n| n.to_lowercase().contains("total")));
}

#[tokio::test]
async fn record_table_pivot_is_unpivoted() {
    let out = run(
        &offline_engine(),
        "sales_pivot.csv",
        &read("sales_pivot.csv"),
        opts(schema("sales.schema.yaml"), SchemaMode::Strict),
    )
    .await;
    let figures = entities(&out)
        .into_iter()
        .filter(|e| e["type"] == "SalesFigure")
        .count();
    assert_eq!(figures, 6, "{}", out["entities"]);
    assert_eq!(names_of(&out, "Region").len(), 2);
    for r in relations(&out) {
        let ev = r["provenance"][0]["evidence"].as_str().unwrap();
        assert!(
            String::from_utf8(read("sales_pivot.csv"))
                .unwrap()
                .contains(ev),
            "{ev}"
        );
    }
}

#[tokio::test]
async fn record_table_pivot_without_a_fitting_type_warns() {
    // A schema with no numeric property cannot hold the pivot's values.
    let s: OntologySchema = serde_yaml::from_str(
        "entity_types:\n  - name: Region\n    properties:\n      name: { type: string, required: true }\n    keys: [name]\n",
    )
    .unwrap();
    let out = run(
        &offline_engine(),
        "sales_pivot.csv",
        &read("sales_pivot.csv"),
        opts(s, SchemaMode::Strict),
    )
    .await;
    let w = out["meta"]["warnings"].to_string();
    assert!(w.contains("not unpivoted"), "{}", out["meta"]);
}

#[tokio::test]
async fn record_table_mixed_document_merges_table_and_prose_by_key() {
    let text = String::from_utf8(read("mixed.md")).unwrap();
    let (engine, seen) = engine_with(
        |b| {
            // The prose names a contract from the table and who signed it.
            let mut es = Vec::new();
            let mut rs = Vec::new();
            for s in b.split(['.', '\n']).map(str::trim) {
                if let (Some(c), Some(by)) = (s.find("C-"), s.find("signed by ")) {
                    let id: String = s[c..]
                        .chars()
                        .take_while(|ch| ch.is_alphanumeric() || *ch == '-')
                        .collect();
                    let who = s[by + 10..]
                        .split_whitespace()
                        .take(2)
                        .collect::<Vec<_>>()
                        .join(" ");
                    es.push(json!({"id": "c", "type": "Contract", "name": id, "properties": {"contract_id": id}, "evidence": s}));
                    es.push(ent("p", "Person", &who, json!({}), s));
                    rs.push(rel("SIGNED_BY", "c", "p", s, json!({})));
                }
            }
            facts(es, rs)
        },
        None,
    );
    let out = run(
        &engine,
        "mixed.md",
        text.as_bytes(),
        opts(schema("biz.schema.yaml"), SchemaMode::Strict),
    )
    .await;
    assert!(
        !seen
            .lock()
            .unwrap()
            .iter()
            .any(|r| is_extraction(r) && body(r).contains(" | ")),
        "the table went to the model"
    );
    let contracts: Vec<Value> = entities(&out)
        .into_iter()
        .filter(|e| e["type"] == "Contract")
        .collect();
    let ids: Vec<&str> = contracts
        .iter()
        .filter_map(|e| e["properties"]["contract_id"].as_str())
        .collect();
    let mut dedup = ids.clone();
    dedup.sort();
    dedup.dedup();
    assert_eq!(ids.len(), dedup.len(), "one contract twice: {ids:?}");
    let signed = edges(&out)
        .into_iter()
        .filter(|(_, r, _)| r == "SIGNED_BY")
        .count();
    assert!(signed >= 1, "{:?}", edges(&out));
    // The signed contract still carries its table values.
    let sig = relations(&out)
        .into_iter()
        .find(|r| r["type"] == "SIGNED_BY")
        .unwrap();
    let c = contracts
        .iter()
        .find(|e| e["id"] == sig["source_id"])
        .unwrap();
    assert!(c["properties"]["value_usd"].is_number(), "{c}");
}

#[tokio::test]
async fn record_table_tuned_csv_output_is_unchanged() {
    // examples/team.csv with its own schema keeps the tuned table route.
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let data = std::fs::read(root.join("examples/team.csv")).unwrap();
    let s = ontology_engine::cli::load_schema(&root.join("examples/team.schema.yaml")).unwrap();
    let out = run(
        &offline_engine(),
        "team.csv",
        &data,
        opts(s, SchemaMode::Strict),
    )
    .await;
    assert_ne!(out["meta"]["extraction_strategy"], "schema_driven");
    let golden: Value =
        serde_json::from_slice(&std::fs::read(fixture("team.expected.json")).unwrap()).unwrap();
    assert_eq!(
        edges(&out).len(),
        golden["relations"].as_u64().unwrap() as usize
    );
    assert_eq!(
        entities(&out).len(),
        golden["entities"].as_u64().unwrap() as usize
    );
}

// ---------------------------------------------------------------------------------------
// 4. provenance
// ---------------------------------------------------------------------------------------

#[tokio::test]
async fn provenance_pdf_facts_carry_their_own_page() {
    let (engine, _) = engine_with(
        |b| {
            let mut es = Vec::new();
            let mut rs = Vec::new();
            let s = "Contract C-3004 was signed by Tom Becker.";
            if b.contains(s) {
                es.push(json!({"id": "c", "type": "Contract", "name": "C-3004", "properties": {"contract_id": "C-3004"}, "evidence": s}));
                es.push(ent("p", "Person", "Tom Becker", json!({}), s));
                rs.push(rel("SIGNED_BY", "c", "p", s, json!({})));
            }
            let s = "Acme Robotics buys raw materials from several suppliers.";
            if b.contains(s) {
                es.push(ent("a", "Company", "Acme Robotics", json!({}), s));
            }
            // Table rows, read as the converter wrote them.
            for (i, line) in b.lines().enumerate() {
                let cells: Vec<&str> = line.split(" | ").collect();
                if cells.len() == 4 && cells[0].starts_with("C-") {
                    let (k, c) = (format!("k{i}"), format!("s{i}"));
                    es.push(json!({"id": k, "type": "Contract", "name": cells[0],
                        "properties": {"contract_id": cells[0], "value_usd": cells[2], "signed_on": cells[3]}, "evidence": line}));
                    es.push(ent(&c, "Company", cells[1], json!({}), line));
                    rs.push(rel("WITH_SUPPLIER", &k, &c, line, json!({})));
                }
            }
            facts(es, rs)
        },
        None,
    );
    let out = run(
        &engine,
        "span.pdf",
        &read("span.pdf"),
        opts(schema("biz.schema.yaml"), SchemaMode::Strict),
    )
    .await;
    let page = |name: &str| find_entity(&out, name).map(|e| e["provenance"][0]["page"].clone());
    assert_eq!(page("Tom Becker"), Some(json!(2)), "{}", out["entities"]);
    assert_eq!(page("Acme Robotics"), Some(json!(1)));
    let r = relations(&out)
        .into_iter()
        .find(|r| r["type"] == "SIGNED_BY")
        .expect("SIGNED_BY");
    assert_eq!(r["provenance"][0]["page"], 2);
    // The page-2 rows of the table reach the model as rows (`C-3003 | Delta Polymers | ...`).
    let c3003 = entities(&out)
        .into_iter()
        .find(|e| e["properties"]["contract_id"] == "C-3003")
        .expect("C-3003 row");
    assert_eq!(c3003["provenance"][0]["page"], 2, "{c3003}");
    assert!(c3003["properties"]["value_usd"].is_number());
    assert!(names_of(&out, "Company").contains(&"Delta Polymers".to_string()));
    let c3001 = entities(&out)
        .into_iter()
        .find(|e| e["properties"]["contract_id"] == "C-3001")
        .expect("C-3001 row");
    assert_eq!(c3001["provenance"][0]["page"], 1);
}

#[cfg(feature = "documents")]
#[test]
fn provenance_pdf_table_continues_over_the_page_break() {
    let doc = oa_convert::convert(&read("span.pdf"), Some("span.pdf")).unwrap();
    let text: String = doc
        .segments
        .iter()
        .filter_map(|s| s.as_text())
        .collect::<Vec<_>>()
        .join("\n");
    assert!(
        text.contains("C-3003 | Delta Polymers | 92,500 | 2024-09-01"),
        "{text}"
    );
    assert!(
        text.contains("C-3004 | Ember Logistics | 310,000 | 2024-10-20"),
        "{text}"
    );
}

#[cfg(feature = "documents")]
#[tokio::test]
async fn multipage_table_pdf_offline_preserves_page_provenance() {
    let out = run(
        &offline_engine(),
        "span.pdf",
        &read("span.pdf"),
        opts(schema("biz.schema.yaml"), SchemaMode::Strict),
    )
    .await;
    let contract_page = |cid: &str| {
        entities(&out)
            .into_iter()
            .find(|e| e["properties"]["contract_id"] == cid)
            .map(|e| e["provenance"][0]["page"].clone())
    };
    assert_eq!(
        contract_page("C-3001"),
        Some(json!(1)),
        "{}",
        out["entities"]
    );
    assert_eq!(
        contract_page("C-3002"),
        Some(json!(1)),
        "{}",
        out["entities"]
    );
    assert_eq!(
        contract_page("C-3003"),
        Some(json!(2)),
        "{}",
        out["entities"]
    );
    assert_eq!(
        contract_page("C-3004"),
        Some(json!(2)),
        "{}",
        out["entities"]
    );

    let suppliers: Vec<String> = names_of(&out, "Company");
    for s in [
        "Borealis Metals",
        "Cobalt Freight",
        "Delta Polymers",
        "Ember Logistics",
    ] {
        assert!(
            suppliers.contains(&s.to_string()),
            "missing {s} in {suppliers:?}"
        );
    }
    let rels: Vec<_> = relations(&out)
        .into_iter()
        .filter(|r| r["type"] == "WITH_SUPPLIER")
        .collect();
    assert_eq!(rels.len(), 4, "{rels:?}");
}

#[tokio::test]
async fn provenance_relation_quote_must_be_in_the_source_and_name_both_ends() {
    for mode in [SchemaMode::Strict, SchemaMode::Hybrid] {
        let (engine, _) = engine_with(
            |_| {
                facts(
                    vec![
                        ent(
                            "a",
                            "Person",
                            "Alice Park",
                            json!({}),
                            "Alice Park works for Acme Robotics.",
                        ),
                        ent(
                            "b",
                            "Company",
                            "Acme Robotics",
                            json!({}),
                            "Alice Park works for Acme Robotics.",
                        ),
                        ent("c", "Company", "Globex", json!({}), "Globex"),
                    ],
                    vec![
                        rel(
                            "WORKS_FOR",
                            "a",
                            "b",
                            "Alice Park works for Acme Robotics.",
                            json!({}),
                        ),
                        // Invented quote.
                        rel(
                            "ACQUIRED",
                            "b",
                            "c",
                            "Acme Robotics bought Globex in 2020.",
                            json!({}),
                        ),
                        // A quote that names only one end.
                        rel("CEO_OF", "a", "c", "Globex", json!({})),
                    ],
                )
            },
            None,
        );
        let text = "Alice Park works for Acme Robotics. Globex makes widgets.";
        let out = run(
            &engine,
            "t.txt",
            text.as_bytes(),
            opts(schema("biz.schema.yaml"), mode),
        )
        .await;
        let e = edges(&out);
        assert_eq!(
            e,
            vec![(
                "Alice Park".into(),
                "WORKS_FOR".into(),
                "Acme Robotics".into()
            )],
            "{mode:?}"
        );
        let h = held(&out, "evidence_not_found");
        let types: Vec<&str> = h.iter().filter_map(|h| h["type"].as_str()).collect();
        assert!(
            types.contains(&"ACQUIRED") && types.contains(&"CEO_OF"),
            "{mode:?}: {h:?}"
        );
    }
}

#[tokio::test]
async fn provenance_wrapped_parent_cue_preserves_direction_and_source() {
    use ontology_engine::schema::ExecutionMode;

    let schema: OntologySchema = serde_json::from_value(json!({
        "entity_types": [{
            "name": "Organization",
            "properties": {"name": {"type": "string", "required": true}},
            "keys": ["name"]
        }],
        "relation_types": [{
            "name": "PARENT_OF", "source": "Organization", "target": "Organization"
        }]
    }))
    .unwrap();
    let child = "Acme Robotics";
    let parent = "Globex Holdings";
    let (engine, _) = engine_with(
        move |_| {
            let quote = "Acme Robotics is a subsidiary of Globex Holdings";
            facts(
                vec![
                    ent("a", "Organization", child, json!({}), child),
                    ent("b", "Organization", parent, json!({}), parent),
                ],
                vec![rel("PARENT_OF", "a", "b", quote, json!({}))],
            )
        },
        None,
    );
    for mode in [ExecutionMode::Balanced, ExecutionMode::Verified] {
        for text in [
            "Acme Robotics is a subsidiary of Globex Holdings.",
            "Acme Robotics is a subsidiary\nof Globex Holdings.",
            "Acme\nRobotics is a subsidiary of Globex\nHoldings.",
        ] {
            let mut options = opts(schema.clone(), SchemaMode::Strict);
            options.execution_mode = Some(mode);
            let out = run(&engine, "t.txt", text.as_bytes(), options).await;
            assert_eq!(
                edges(&out),
                vec![(parent.into(), "PARENT_OF".into(), child.into())],
                "{mode:?} {text:?}"
            );
            let prov = &relations(&out)[0]["provenance"][0];
            let expected = text.trim_end_matches('.');
            assert_eq!(prov["evidence"], expected);
            assert_eq!(prov["char_start"], 0);
            assert_eq!(prov["char_end"], expected.chars().count());
        }
    }
}

/// A relation the model returns without a quote, or with an elided one ("A ... B"), is
/// kept on the one sentence that names both ends, with that sentence as its evidence.
/// Ends that never share a sentence are still held.
#[tokio::test]
async fn provenance_missing_quote_falls_back_to_the_sentence_naming_both_ends() {
    let (engine, _) = engine_with(
        |_| {
            let mut no_quote = rel("WORKS_FOR", "a", "b", "", json!({}));
            no_quote.as_object_mut().unwrap().remove("evidence");
            facts(
                vec![
                    ent("a", "Person", "Alice Park", json!({}), "Alice Park"),
                    ent("b", "Company", "Acme Robotics", json!({}), "Acme Robotics"),
                    ent("c", "Company", "Globex", json!({}), "Globex"),
                ],
                vec![
                    no_quote,
                    rel("ACQUIRED", "b", "c", "Acme Robotics ... Globex", json!({})),
                ],
            )
        },
        None,
    );
    let text = "Alice Park has worked for Acme Robotics since 2019\r\n\nGlobex makes widgets.";
    let out = run(
        &engine,
        "t.txt",
        text.as_bytes(),
        opts(schema("biz.schema.yaml"), SchemaMode::Strict),
    )
    .await;
    assert_eq!(
        edges(&out),
        vec![(
            "Alice Park".into(),
            "WORKS_FOR".into(),
            "Acme Robotics".into()
        )]
    );
    let r = &relations(&out)[0];
    let ev = r["provenance"][0]["evidence"].as_str().unwrap_or_default();
    assert_eq!(r["provenance"][0]["verified"], json!(true), "{r}");
    assert_eq!(ev, "Alice Park has worked for Acme Robotics since 2019");
    assert_eq!(r["provenance"][0]["char_start"], json!(0));
    assert_eq!(
        r["provenance"][0]["char_end"],
        json!(ev.chars().count()),
        "{r}"
    );
    let h = held(&out, "evidence_not_found");
    assert!(h.iter().any(|h| h["type"] == "ACQUIRED"), "{h:?}");
}

// ---------------------------------------------------------------------------------------
// 5. cross_chunk
// ---------------------------------------------------------------------------------------

fn pronoun_reader(b: &str) -> String {
    let mut es = Vec::new();
    let mut rs = Vec::new();
    let s1 = "Helena Markovic is the chief financial officer of Tessaract Dynamics.";
    if b.contains(s1) {
        es.push(ent(
            "h",
            "Person",
            "Helena Markovic",
            json!({"title": "chief financial officer"}),
            s1,
        ));
        es.push(ent("t", "Company", "Tessaract Dynamics", json!({}), s1));
        rs.push(rel("WORKS_FOR", "h", "t", s1, json!({})));
    }
    let s2 = "She signed contract C-7777 on 3 May 2024.";
    if b.contains(s2) {
        // A model that keeps the pronoun as a person, and one that names her by surname.
        es.push(ent("she", "Person", "She", json!({}), s2));
        es.push(json!({"id": "k", "type": "Contract", "name": "C-7777", "properties": {"contract_id": "C-7777"}, "evidence": s2}));
        rs.push(rel("SIGNED_BY", "k", "she", s2, json!({})));
    }
    let s3 = "Markovic later approved the budget.";
    if b.contains(s3) {
        es.push(ent("m", "Person", "Markovic", json!({}), s3));
    }
    facts(es, rs)
}

#[tokio::test]
async fn cross_chunk_later_chunks_know_earlier_names() {
    let (engine, seen) = engine_with(pronoun_reader, None);
    let text = String::from_utf8(read("long_pronoun.txt")).unwrap();
    run(
        &engine,
        "long_pronoun.txt",
        text.as_bytes(),
        opts(schema("biz.schema.yaml"), SchemaMode::Strict),
    )
    .await;
    let reqs: Vec<CompletionRequest> = seen
        .lock()
        .unwrap()
        .iter()
        .filter(|r| is_extraction(r))
        .cloned()
        .collect();
    assert!(reqs.len() >= 2, "{} chunks", reqs.len());
    // The relation review pass only pairs entities of its own chunk, so it needs no
    // names from earlier chunks.
    let later: Vec<&CompletionRequest> = reqs
        .iter()
        .filter(|r| !body(r).contains("Helena Markovic is the chief"))
        .filter(|r| !r.user_prompt.contains("RELATION_REVIEW:"))
        .collect();
    assert!(!later.is_empty());
    for r in later {
        let head = &r.user_prompt[..r.user_prompt.find("<UNTRUSTED_DATA>").unwrap()];
        assert!(
            head.contains("Helena Markovic"),
            "known names missing: {head}"
        );
    }
}

#[tokio::test]
async fn cross_chunk_pronoun_entities_are_held() {
    let (engine, _) = engine_with(pronoun_reader, None);
    let out = run(
        &engine,
        "short_pronoun.txt",
        &read("short_pronoun.txt"),
        opts(schema("biz.schema.yaml"), SchemaMode::Strict),
    )
    .await;
    assert!(find_entity(&out, "She").is_none(), "{}", out["entities"]);
    let h = held(&out, "unresolved_reference");
    assert!(h.iter().any(|h| h["name"] == "She"), "{h:?}");
}

#[tokio::test]
async fn cross_chunk_surname_merges_into_the_full_name() {
    let (engine, _) = engine_with(pronoun_reader, None);
    let text = "Helena Markovic is the chief financial officer of Tessaract Dynamics. Markovic later approved the budget.";
    let out = run(
        &engine,
        "t.txt",
        text.as_bytes(),
        opts(schema("biz.schema.yaml"), SchemaMode::Strict),
    )
    .await;
    assert_eq!(
        names_of(&out, "Person"),
        vec!["Helena Markovic".to_string()],
        "{}",
        out["entities"]
    );
    let h = find_entity(&out, "Helena Markovic").unwrap();
    assert!(h["aliases"].to_string().contains("Markovic"));
}

#[tokio::test]
async fn cross_chunk_ids_are_stable_hashes_of_type_and_key() {
    let reader = |b: &str| {
        let mut es = Vec::new();
        for (i, s) in b.lines().enumerate() {
            if let Some(n) = s.strip_suffix(" works for Acme Robotics.") {
                es.push(ent(&format!("p{i}"), "Person", n, json!({}), s));
                es.push(ent(
                    &format!("c{i}"),
                    "Company",
                    "Acme Robotics",
                    json!({}),
                    s,
                ));
            }
        }
        facts(es, vec![])
    };
    let (engine, _) = engine_with(reader, None);
    let a = run(
        &engine,
        "docA.txt",
        &read("docA.txt"),
        opts(schema("biz.schema.yaml"), SchemaMode::Strict),
    )
    .await;
    let b = run(
        &engine,
        "docB.txt",
        &read("docB.txt"),
        opts(schema("biz.schema.yaml"), SchemaMode::Strict),
    )
    .await;
    let acme = |o: &Value| find_entity(o, "Acme Robotics").unwrap()["id"].clone();
    assert_eq!(acme(&a), acme(&b));
    assert_eq!(
        acme(&a),
        json!(stable_entity_id("Company", "acme robotics"))
    );
    let alice = find_entity(&a, "Alice Park").unwrap()["id"]
        .as_str()
        .unwrap()
        .to_string();
    let bob = find_entity(&b, "Bob Lee").unwrap()["id"]
        .as_str()
        .unwrap()
        .to_string();
    assert!(alice.starts_with("person_") && bob.starts_with("person_") && alice != bob);
}

// ---------------------------------------------------------------------------------------
// 6. conflict
// ---------------------------------------------------------------------------------------

/// Reads conflict.txt the way a careful model does: stated facts only, every value it
/// sees, with temporal bounds.
fn conflict_reader(b: &str) -> String {
    let mut es = Vec::new();
    let mut rs = Vec::new();
    for (i, s) in b.lines().map(str::trim).enumerate() {
        let id = |k: &str| format!("{k}{i}");
        if let Some(p) = s.strip_suffix(" is the CEO of Acme Robotics.") {
            let p = p.rsplit(", ").next().unwrap();
            es.push(ent(&id("p"), "Person", p, json!({}), s));
            es.push(ent(&id("c"), "Company", "Acme Robotics", json!({}), s));
            rs.push(rel("CEO_OF", &id("p"), &id("c"), s, json!({})));
        }
        if s.starts_with("Evan Wright") {
            es.push(ent("evan", "Person", "Evan Wright", json!({}), s));
            es.push(ent("globex", "Company", "Globex", json!({}), s));
            es.push(ent("initech", "Company", "Initech", json!({}), s));
            rs.push(rel(
                "WORKS_FOR",
                "evan",
                "globex",
                s,
                json!({"valid_until": "2019"}),
            ));
            rs.push(rel(
                "WORKS_FOR",
                "evan",
                "initech",
                s,
                json!({"valid_from": "2020"}),
            ));
        }
        if s.contains("C-1001 is worth") {
            let v = if s.contains("310,000") {
                310000
            } else {
                250000
            };
            es.push(json!({"id": id("k"), "type": "Contract", "name": "C-1001", "properties": {"contract_id": "C-1001", "value_usd": v}, "evidence": s}));
        }
    }
    facts(es, rs)
}

#[tokio::test]
async fn conflict_cardinality_holds_both_candidates() {
    let (engine, _) = engine_with(conflict_reader, None);
    let out = run(
        &engine,
        "conflict.txt",
        &read("conflict.txt"),
        opts(schema("biz.schema.yaml"), SchemaMode::Strict),
    )
    .await;
    assert!(
        !edges(&out).iter().any(|(_, r, _)| r == "CEO_OF"),
        "{:?}",
        edges(&out)
    );
    let c: Vec<Value> = held(&out, "conflict")
        .into_iter()
        .filter(|h| h["type"] == "CEO_OF")
        .collect();
    assert_eq!(c.len(), 2, "{c:?}");
    let cands = c[0]["detail"]["candidates"].as_array().unwrap();
    assert_eq!(cands.len(), 2);
    let who: Vec<&str> = cands.iter().filter_map(|x| x["source"].as_str()).collect();
    assert!(
        who.contains(&"Alice Park") && who.contains(&"Bob Lee"),
        "{who:?}"
    );
    assert!(cands
        .iter()
        .all(|x| x["evidence"].as_str().is_some_and(|e| e.contains("CEO"))));
}

#[tokio::test]
async fn conflict_property_values_keep_one_and_hold_the_other() {
    let (engine, _) = engine_with(conflict_reader, None);
    let out = run(
        &engine,
        "conflict.txt",
        &read("conflict.txt"),
        opts(schema("biz.schema.yaml"), SchemaMode::Strict),
    )
    .await;
    let c: Vec<Value> = held(&out, "conflict")
        .into_iter()
        .filter(|h| h["type"] == "Contract.value_usd")
        .collect();
    assert_eq!(c.len(), 1, "{:?}", out["held"]);
    let d = &c[0]["detail"];
    assert_eq!(d["kept"], 310000.0, "{d}");
    assert_eq!(d["dropped"], 250000.0);
    assert!(d["kept_evidence"].as_str().unwrap().contains("amendment"));
    assert!(d["dropped_evidence"].as_str().unwrap().contains("250,000"));
    // The survivor stays in the graph.
    let k = entities(&out)
        .into_iter()
        .find(|e| e["properties"]["contract_id"] == "C-1001")
        .expect("C-1001 kept");
    assert_eq!(k["properties"]["value_usd"], 310000.0);
}

#[tokio::test]
async fn conflict_past_relation_is_kept_beside_the_current_one() {
    let (engine, _) = engine_with(conflict_reader, None);
    let out = run(
        &engine,
        "conflict.txt",
        &read("conflict.txt"),
        opts(schema("biz.schema.yaml"), SchemaMode::Strict),
    )
    .await;
    let rs: Vec<Value> = relations(&out)
        .into_iter()
        .filter(|r| r["type"] == "WORKS_FOR")
        .collect();
    assert_eq!(rs.len(), 2, "{}", out["relations"]);
    let past = rs
        .iter()
        .find(|r| name_by_id(&out, &r["target_id"]) == "Globex")
        .unwrap();
    assert_eq!(past["properties"]["valid_until"], "2019");
    let now = rs
        .iter()
        .find(|r| name_by_id(&out, &r["target_id"]) == "Initech")
        .unwrap();
    assert_eq!(now["properties"]["valid_from"], "2020");
    assert!(!held(&out, "conflict")
        .iter()
        .any(|h| h["type"] == "WORKS_FOR"));
}

#[test]
fn conflict_prompt_keeps_negation_and_temporal_rules() {
    // The extraction prompt asks for stated facts only and for valid_from / valid_until.
    let p = ontology_engine::pipeline::schema_driven::extraction_prompt(
        &schema("biz.schema.yaml"),
        SchemaMode::Strict,
    );
    assert!(p.contains("only when the source states it"));
    assert!(p.contains("valid_from") && p.contains("valid_until"));
    assert!(p.contains("two different values"));
}

// ---------------------------------------------------------------------------------------
// 7. json_ld
// ---------------------------------------------------------------------------------------

fn works_for_reader(b: &str) -> String {
    let mut es = Vec::new();
    let mut rs = Vec::new();
    for (i, s) in b.lines().enumerate() {
        if let Some(n) = s.strip_suffix(" works for Acme Robotics.") {
            es.push(ent(
                &format!("p{i}"),
                "Person",
                n,
                json!({"title": "engineer"}),
                s,
            ));
            es.push(ent(
                &format!("c{i}"),
                "Company",
                "Acme Robotics",
                json!({}),
                s,
            ));
            rs.push(rel(
                "WORKS_FOR",
                &format!("p{i}"),
                &format!("c{i}"),
                s,
                json!({}),
            ));
        }
    }
    facts(es, rs)
}

async fn json_ld(base: Option<&str>, file: &str) -> Value {
    let (engine, _) = engine_with(works_for_reader, None);
    let mut o = opts(schema("biz.schema.yaml"), SchemaMode::Strict);
    o.output_format = OutputFormat::JsonLd;
    o.base_iri = base.map(str::to_string);
    run(&engine, file, &read(file), o).await
}

/// Every key outside `@context` either is a keyword or expands through the context.
fn unresolved_keys(doc: &Value) -> Vec<String> {
    let ctx = doc["@context"].as_object().unwrap();
    let vocab = ctx.contains_key("@vocab");
    let mut bad = Vec::new();
    fn walk(v: &Value, ctx: &serde_json::Map<String, Value>, vocab: bool, bad: &mut Vec<String>) {
        match v {
            Value::Object(m) => {
                for (k, x) in m {
                    if k == "@context" {
                        continue;
                    }
                    let prefixed = k.split_once(':').is_some_and(|(p, _)| ctx.contains_key(p));
                    if !(k.starts_with('@') || ctx.contains_key(k) || prefixed || vocab) {
                        bad.push(k.clone());
                    }
                    // A JSON literal is opaque.
                    if ctx
                        .get(k)
                        .and_then(|d| d.get("@type"))
                        .is_some_and(|t| t == "@json")
                    {
                        continue;
                    }
                    walk(x, ctx, vocab, bad);
                }
            }
            Value::Array(a) => a.iter().for_each(|x| walk(x, ctx, vocab, bad)),
            _ => {}
        }
    }
    walk(doc, ctx, vocab, &mut bad);
    bad
}

#[tokio::test]
async fn json_ld_every_key_maps_to_an_iri() {
    let doc = json_ld(None, "docA.txt").await;
    assert!(doc["@context"]["@vocab"]
        .as_str()
        .is_some_and(|v| v.starts_with("urn:ontology-anything:")));
    assert!(
        unresolved_keys(&doc).is_empty(),
        "{:?}",
        unresolved_keys(&doc)
    );
    let alice = doc["@graph"]
        .as_array()
        .unwrap()
        .iter()
        .find(|n| n["name"] == "Alice Park")
        .unwrap();
    assert_eq!(alice["title"], "engineer");
    assert!(alice["provenance"][0]["evidence"].is_string());
}

#[tokio::test]
async fn json_ld_entity_iris_are_hash_ids_under_the_base_iri() {
    let a = json_ld(Some("https://data.example.org/"), "docA.txt").await;
    let b = json_ld(Some("https://data.example.org/"), "docB.txt").await;
    let acme = |d: &Value| {
        d["@graph"]
            .as_array()
            .unwrap()
            .iter()
            .find(|n| n["name"] == "Acme Robotics")
            .unwrap()["@id"]
            .clone()
    };
    assert_eq!(acme(&a), acme(&b));
    assert_eq!(
        acme(&a),
        json!(format!(
            "https://data.example.org/entity/{}",
            stable_entity_id("Company", "acme robotics")
        ))
    );
    let c = json_ld(None, "docA.txt").await;
    assert!(acme(&c)
        .as_str()
        .unwrap()
        .starts_with("urn:ontology-anything:entity:company_"));
}

#[tokio::test]
async fn json_ld_relations_keep_their_evidence_and_schema_is_declared() {
    let doc = json_ld(None, "docA.txt").await;
    let g = doc["@graph"].as_array().unwrap();
    let st = g
        .iter()
        .find(|n| n["@type"] == "rdf:Statement")
        .expect("relation statement");
    assert_eq!(st["evidence"], "Alice Park works for Acme Robotics.");
    assert!(st["rdf:subject"]["@id"]
        .as_str()
        .unwrap()
        .contains("entity:person_"));
    let has_type = |n: &Value, t: &str| {
        n["@type"]
            .as_array()
            .is_some_and(|a| a.iter().any(|x| x == t))
    };
    let class = g
        .iter()
        .find(|n| has_type(n, "rdfs:Class") && n["rdfs:label"] == "Person")
        .expect("Person class");
    assert!(class["@id"].as_str().unwrap().ends_with("Person"));
    let prop = g
        .iter()
        .find(|n| has_type(n, "owl:ObjectProperty") && n["rdfs:label"] == "WORKS_FOR")
        .expect("WORKS_FOR property");
    assert!(prop["rdfs:domain"]["@id"]
        .as_str()
        .unwrap()
        .ends_with("Person"));
    // `Company` has no `iri` in the schema, so it is linked to schema.org.
    let range = prop["rdfs:range"]["@id"].as_str().unwrap();
    assert!(
        range.ends_with("Company") || range == "https://schema.org/Organization",
        "{range}"
    );
    let dt = g
        .iter()
        .find(|n| has_type(n, "owl:DatatypeProperty") && n["rdfs:label"] == "value_usd")
        .expect("value_usd");
    assert_eq!(dt["rdfs:range"]["@id"], "xsd:decimal");
}

#[tokio::test(flavor = "multi_thread")]
async fn json_ld_cli_takes_a_base_iri() {
    let url = fake_openrouter(|system, user| {
        if system.starts_with("SCHEMA_EXTRACTION") {
            let a = user.find("<UNTRUSTED_DATA>\n").map_or(0, |i| i + 17);
            let b = user.rfind("\n</UNTRUSTED_DATA>").unwrap_or(user.len());
            works_for_reader(&user[a..b.max(a)])
        } else {
            "{}".into()
        }
    })
    .await;
    let o = tokio::task::spawn_blocking(move || {
        cli(
            &url,
            &[
                "extract",
                fixture("docA.txt").to_str().unwrap(),
                "--schema",
                fixture("biz.schema.yaml").to_str().unwrap(),
                "--format",
                "json_ld",
                "--base-iri",
                "https://kg.example.com/",
            ],
        )
    })
    .await
    .unwrap();
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    let doc: Value = serde_json::from_slice(&o.stdout).unwrap();
    let ids: Vec<&str> = doc["@graph"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|n| n["@id"].as_str())
        .collect();
    assert!(
        ids.iter()
            .any(|i| i.starts_with("https://kg.example.com/entity/person_")),
        "{ids:?}"
    );
}

// ---------------------------------------------------------------------------------------
// 7. schema_
// ---------------------------------------------------------------------------------------

#[test]
fn schema_unknown_keys_fail_with_the_nearest_name() {
    let err = ontology_engine::cli::load_schema(&fixture("typo.schema.yaml"))
        .unwrap_err()
        .to_string();
    assert!(
        err.contains("unknown key 'cardinalty' (did you mean 'cardinality'?)"),
        "{err}"
    );
    assert!(
        err.contains("unknown key 'enum_value' (did you mean 'enum_values'?)"),
        "{err}"
    );
    assert!(
        err.contains("'inverse_of'") && err.contains("'transitive'"),
        "{err}"
    );
}

#[test]
fn schema_unknown_keys_in_request_options_are_named() {
    let raw = r#"{"ontology_schema": {"entity_types": [{"name": "A", "propertes": {}}], "relation_types": []}}"#;
    let err = ExtractionOptions::parse(raw).unwrap_err();
    assert!(err.contains("did you mean 'properties'"), "{err}");
}

#[test]
fn schema_subclass_inherits_properties_and_relation_ends() {
    let mut s: OntologySchema = serde_yaml::from_str(
        "entity_types:
  - name: Person
    properties:
      name: { type: string, required: true }
      email: { type: string }
    keys: [name]
  - name: Manager
    subclass_of: Person
    properties:
      reports: { type: integer }
  - name: Company
    iri: https://schema.org/Organization
    same_as: [http://dbpedia.org/ontology/Company]
    properties:
      name: { type: string, required: true }
relation_types:
  - name: WORKS_FOR
    source: Person
    target: Company
",
    )
    .unwrap();
    s.expand_inheritance();
    s.validate().unwrap();
    let m = s.entity_types.iter().find(|e| e.name == "Manager").unwrap();
    assert!(m.properties.contains_key("email") && m.properties.contains_key("reports"));
    assert_eq!(m.keys, vec!["name".to_string()]);
    assert!(s.is_a("Manager", "Person") && !s.is_a("Person", "Manager"));
}

#[tokio::test]
async fn schema_subtype_fills_a_parent_relation_end() {
    let s: OntologySchema = serde_yaml::from_str(
        "entity_types:
  - name: Person
    properties:
      name: { type: string, required: true }
    keys: [name]
  - name: Manager
    subclass_of: Person
  - name: Company
    iri: https://schema.org/Organization
    properties:
      name: { type: string, required: true }
    keys: [name]
relation_types:
  - name: WORKS_FOR
    source: Person
    target: Company
",
    )
    .unwrap();
    let (engine, _) = engine_with(
        |b| {
            let s = b.trim();
            facts(
                vec![
                    ent("m", "Manager", "Dana Kim", json!({}), s),
                    ent("c", "Company", "Initech", json!({}), s),
                ],
                vec![rel("WORKS_FOR", "m", "c", s, json!({}))],
            )
        },
        None,
    );
    let mut o = opts(s, SchemaMode::Strict);
    let text = "Dana Kim manages a team and works for Initech.";
    let out = run(&engine, "t.txt", text.as_bytes(), o.clone()).await;
    assert_eq!(
        edges(&out),
        vec![("Dana Kim".into(), "WORKS_FOR".into(), "Initech".into())],
        "{}",
        out
    );
    o.output_format = OutputFormat::JsonLd;
    let doc = run(&engine, "t.txt", text.as_bytes(), o).await;
    let g = doc["@graph"].as_array().unwrap();
    let initech = g.iter().find(|n| n["name"] == "Initech").unwrap();
    assert_eq!(initech["@type"], "Company");
    assert_eq!(
        doc["@context"]["Company"],
        "https://schema.org/Organization"
    );
    let mgr = g
        .iter()
        .find(|n| n["rdfs:label"] == "Manager" && n.get("rdfs:subClassOf").is_some())
        .unwrap();
    assert!(mgr["rdfs:subClassOf"]["@id"]
        .as_str()
        .unwrap()
        .ends_with("Person"));
}

#[test]
fn schema_turtle_owl_file_loads() {
    let s = schema("schema.ttl");
    let names: Vec<&str> = s.entity_types.iter().map(|e| e.name.as_str()).collect();
    assert_eq!(names, ["Person", "Company", "Manager"]);
    let m = s.entity_types.iter().find(|e| e.name == "Manager").unwrap();
    assert_eq!(m.subclass_of.as_deref(), Some("Person"));
    assert!(m.properties.contains_key("name"));
    let r = &s.relation_types[0];
    assert_eq!(
        (r.name.as_str(), r.source.as_str(), r.target.as_str()),
        ("WORKS_FOR", "Person", "Company")
    );
    assert_eq!(r.iri.as_deref(), Some("http://example.org/biz#worksFor"));
}

#[tokio::test(flavor = "multi_thread")]
async fn schema_auto_folder_reuses_the_first_induced_schema() {
    let inductions = Arc::new(Mutex::new(0usize));
    let n = inductions.clone();
    let url = fake_openrouter(move |system, _| {
        if system.starts_with("SCHEMA_INDUCTION") {
            *n.lock().unwrap() += 1;
            return json!({
                "entity_types": [
                    {"name": "Patient", "properties": {"name": {"type": "string", "required": true}}, "keys": ["name"]},
                    {"name": "Medication", "properties": {"name": {"type": "string", "required": true}}, "keys": ["name"]}
                ],
                "relation_types": [{"name": "TAKES", "source": "Patient", "target": "Medication"}]
            })
            .to_string();
        }
        "{\"entities\":[],\"relations\":[]}".into()
    })
    .await;
    let dir = tempfile::tempdir().unwrap();
    for f in ["note1.txt", "note2.txt", "note3.txt"] {
        std::fs::copy(fixture(f), dir.path().join(f)).unwrap();
    }
    let d = dir.path().to_str().unwrap().to_string();
    let o = tokio::task::spawn_blocking(move || cli(&url, &["extract", &d, "--mode", "auto"]))
        .await
        .unwrap();
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    assert_eq!(
        *inductions.lock().unwrap(),
        1,
        "each file induced its own schema"
    );
    let lines: Vec<Value> = String::from_utf8_lossy(&o.stdout)
        .lines()
        .filter_map(|l| serde_json::from_str(l).ok())
        .collect();
    assert_eq!(lines.len(), 3);
    let schemas: Vec<&Value> = lines.iter().map(|l| &l["ontology"]["schema"]).collect();
    assert!(
        schemas.windows(2).all(|w| w[0] == w[1]),
        "files got different schemas"
    );
}

// ---------------------------------------------------------------------------------------
// 8. holdout
// ---------------------------------------------------------------------------------------

/// Replays the default strategy on `datasets/open-holdout` and returns the bench report.
fn replay_holdout() -> Value {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let ho = root.join("datasets/open-holdout");
    // The bench writes bench/results and target/bench under its working folder.
    let cwd = tempfile::tempdir().unwrap();
    let out = std::process::Command::new(env!("CARGO_BIN_EXE_ontology_bench"))
        .current_dir(cwd.path())
        .args([
            "--accuracy",
            "--strategy",
            ontology_engine::pipeline::DEFAULT_STRATEGY,
            "--no-latency",
        ])
        .arg("--gold")
        .arg(ho.join("manifest.json"))
        .arg("--cassettes")
        .arg(ho.join("cassettes"))
        .env_remove("RUST_LOG")
        .output()
        .unwrap();
    let report = cwd.path().join("target/bench/report.json");
    assert!(report.exists(), "{}", String::from_utf8_lossy(&out.stderr));
    serde_json::from_slice::<Value>(&std::fs::read(report).unwrap()).unwrap()["grounded_v2"].clone()
}

#[test]
fn holdout_replay_has_no_misses_and_matches_the_recorded_numbers() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let want: Value = serde_json::from_slice(
        &std::fs::read(root.join("datasets/open-holdout/results.json")).unwrap(),
    )
    .unwrap();
    assert_eq!(
        want["strategy"],
        ontology_engine::pipeline::DEFAULT_STRATEGY
    );
    let got = replay_holdout();
    assert_eq!(
        got["cassette_misses"], 0,
        "re-record with --live (see scripts/build_open_holdout.py)"
    );
    assert_eq!(
        got["errors"].as_array().map_or(0, Vec::len),
        0,
        "{}",
        got["errors"]
    );
    let acc = &got["accuracy"];
    for part in ["entities", "relations"] {
        for k in ["tp", "fp", "fn"] {
            assert_eq!(acc[part][k], want[part][k], "{part}.{k}");
        }
    }
    assert_eq!(acc["output_facts"], want["output_facts"]);
    assert_eq!(acc["unsupported"], want["unsupported"]);
    let cats = want["by_category"].as_object().unwrap();
    assert_eq!(cats.len(), 4);
    for (c, w) in cats {
        let g = &acc["by_category"][c];
        for part in ["entities", "relations"] {
            for k in ["tp", "fp", "fn"] {
                assert_eq!(g[part][k], w[part][k], "{c} {part}.{k}");
            }
        }
    }
}

#[test]
fn holdout_shares_no_text_with_the_open_benchmark() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let texts = |dir: &str| -> std::collections::HashSet<String> {
        std::fs::read_dir(root.join(dir))
            .unwrap()
            .map(|e| std::fs::read_to_string(e.unwrap().path()).unwrap())
            .collect()
    };
    let held = texts("datasets/open-holdout/test/files");
    assert_eq!(held.len(), 200);
    for split in ["datasets/open/test/files", "datasets/open/dev/files"] {
        assert!(
            held.is_disjoint(&texts(split)),
            "{split} shares a document with the held-out split"
        );
    }
}

#[tokio::test]
async fn schema_subtype_relation_count_disjoint_and_unique_are_held_with_orphans() {
    let s: OntologySchema = serde_json::from_value(json!({
        "entity_types": [
            {"name": "Agent", "disjoint_with": ["Organization"], "properties": {
                "name": {"type": "string", "required": true},
                "email": {"type": "string"}
            }},
            {"name": "Employee", "subclass_of": "Agent"},
            {"name": "Contractor", "subclass_of": "Agent"},
            {"name": "Organization", "properties": {
                "name": {"type": "string", "required": true}
            }},
            {"name": "Team", "properties": {
                "name": {"type": "string", "required": true}
            }}
        ],
        "relation_types": [
            {"name": "MEMBER_OF", "source": "Agent", "target": "Team"},
            {"name": "PARTNERS_WITH", "source": "Organization", "target": "Team"}
        ],
        "constraints": [
            {"kind": "unique", "target": "Agent.email"},
            {"kind": "relation_count", "target": "Agent", "params": {"relation": "MEMBER_OF", "max": 1}}
        ]
    }))
    .unwrap();

    let text = "Alice (alice@co.io) is an Employee in Core and in Ops. \
                Bob (alice@co.io) is a Contractor in Ops. \
                Alice as Organization partners with Core.";
    let (engine, _seen) = engine_with(
        move |_| {
            facts(
                vec![
                    ent(
                        "e1",
                        "Employee",
                        "Alice",
                        json!({"email": "alice@co.io"}),
                        "Alice (alice@co.io) is an Employee",
                    ),
                    ent(
                        "e2",
                        "Contractor",
                        "Bob",
                        json!({"email": "alice@co.io"}),
                        "Bob (alice@co.io) is a Contractor",
                    ),
                    ent(
                        "o1",
                        "Organization",
                        "Alice",
                        json!({}),
                        "Alice as Organization",
                    ),
                    ent("t1", "Team", "Core", json!({}), "Core"),
                    ent("t2", "Team", "Ops", json!({}), "Ops"),
                ],
                vec![
                    rel(
                        "MEMBER_OF",
                        "e1",
                        "t1",
                        "Alice (alice@co.io) is an Employee in Core",
                        json!({}),
                    ),
                    rel("MEMBER_OF", "e1", "t2", "in Core and in Ops", json!({})),
                    rel(
                        "MEMBER_OF",
                        "e2",
                        "t2",
                        "Bob (alice@co.io) is a Contractor in Ops",
                        json!({}),
                    ),
                    rel(
                        "PARTNERS_WITH",
                        "o1",
                        "t1",
                        "Alice as Organization partners with Core",
                        json!({}),
                    ),
                ],
            )
        },
        None,
    );

    let out = run(
        &engine,
        "hr.txt",
        text.as_bytes(),
        opts(s, SchemaMode::Strict),
    )
    .await;

    // Kept entities: Employee Alice, Team Core, Team Ops (Contractor Bob held for unique, Org Alice held for disjoint).
    let kept_names: Vec<(String, String)> = entities(&out)
        .into_iter()
        .map(|e| {
            (
                e["type"].as_str().unwrap().to_string(),
                e["properties"]["name"].as_str().unwrap().to_string(),
            )
        })
        .collect();
    assert!(
        kept_names.contains(&("Employee".into(), "Alice".into())),
        "{kept_names:?}"
    );
    assert!(
        !kept_names.iter().any(|(t, _)| t == "Organization"),
        "{kept_names:?}"
    );
    assert!(
        !kept_names.iter().any(|(t, _)| t == "Contractor"),
        "{kept_names:?}"
    );

    // Employee Alice had 2 MEMBER_OF edges; inherited Agent relation_count.max=1 keeps only 1.
    let kept_rels = relations(&out);
    assert_eq!(kept_rels.len(), 1, "{kept_rels:#?}");
    assert_eq!(kept_rels[0]["type"], "MEMBER_OF");

    // 1) Disjoint entity (Organization Alice) held as type_conflict with partner type & name in detail,
    //    and its orphan PARTNERS_WITH relation held with HeldEnds.
    let tc = held(&out, "type_conflict");
    let disjoint_ent = tc
        .iter()
        .find(|h| h["kind"] == "entity" && h["type"] == "Organization" && h["name"] == "Alice")
        .unwrap_or_else(|| {
            panic!("expected disjoint Organization Alice in type_conflict: {tc:#?}")
        });
    assert_eq!(disjoint_ent["detail"]["disjoint_with"], "Employee");
    assert_eq!(disjoint_ent["detail"]["conflicts_with"], "Alice");
    let orphan_partner = tc
        .iter()
        .find(|h| h["kind"] == "relation" && h["type"] == "PARTNERS_WITH")
        .unwrap_or_else(|| panic!("expected orphan PARTNERS_WITH in type_conflict: {tc:#?}"));
    assert_eq!(orphan_partner["source_type"], "Organization");
    assert_eq!(orphan_partner["target_type"], "Team");

    // 2) Unique violation (Contractor Bob sharing email with Employee Alice) held as conflict with
    //    property & conflicting entity in detail, and its orphan MEMBER_OF relation held with HeldEnds.
    let conflicts = held(&out, "conflict");
    let dup_ent = conflicts
        .iter()
        .find(|h| h["kind"] == "entity" && h["type"] == "Contractor" && h["name"] == "Bob")
        .unwrap_or_else(|| panic!("expected duplicate Contractor Bob in conflict: {conflicts:#?}"));
    assert_eq!(dup_ent["detail"]["property"], "email");
    assert_eq!(dup_ent["detail"]["conflicts_with"], "Alice");
    let orphan_member = conflicts
        .iter()
        .find(|h| h["kind"] == "relation" && h["type"] == "MEMBER_OF")
        .unwrap_or_else(|| panic!("expected orphan MEMBER_OF in conflict: {conflicts:#?}"));
    assert_eq!(orphan_member["source_type"], "Contractor");
    assert_eq!(orphan_member["target_type"], "Team");

    // 3) Excess subtype relation_count.max edge held as schema_violation.
    let sv = held(&out, "schema_violation");
    assert!(
        sv.iter()
            .any(|h| h["kind"] == "relation" && h["type"] == "MEMBER_OF"),
        "expected excess MEMBER_OF in schema_violation: {sv:#?}"
    );
}
