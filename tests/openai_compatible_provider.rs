//! A local OpenAI-compatible server (Ollama, vLLM, LM Studio) as a model provider, with
//! no API key and nothing OpenRouter-specific on the wire. Everything runs against a
//! stand-in server on 127.0.0.1: no network, no paid key.

use axum::http::{HeaderMap, StatusCode};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde_json::{json, Value};
use std::path::Path;
use std::process::Command;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use ontology_engine::api::OntologyEngine;
use ontology_engine::config::{EngineConfig, OpenRouterConfig, ProviderEntry};
use ontology_engine::schema::{ExtractionOptions, OntologySchema, ProviderOptions, SchemaMode};

const TEXT: &str = "Order ORD-1001 was placed by Dana Whitfield on March 3, 2024. \
Order ORD-1001 contains 2 units of the Aurora Desk.";
const TEXT_2: &str = "Order ORD-2002 was placed by Mark Rivera on May 9, 2024. \
Order ORD-2002 contains 1 unit of the Lumen Lamp.";

fn schema() -> Value {
    json!({
        "entity_types": [
            {"name": "Order", "properties": {"order_id": {"type": "string"}}},
            {"name": "Customer", "properties": {"name": {"type": "string"}}},
            {"name": "Product", "properties": {"name": {"type": "string"}}}
        ],
        "relation_types": [
            {"name": "PLACED_BY", "source": "Order", "target": "Customer"},
            {"name": "CONTAINS", "source": "Order", "target": "Product"}
        ]
    })
}

/// The facts a model would give for whichever order the prompt holds, plus one made-up
/// product quoted from nowhere in the text.
fn reply(system: &str, user: &str) -> String {
    if system.starts_with("SCHEMA_REPAIR") {
        return json!({"items": []}).to_string();
    }
    if !system.starts_with("SCHEMA_EXTRACTION") {
        return "NONE".to_string();
    }
    let mut ents = vec![
        json!({"id": "ghost", "type": "Product", "name": "Quantum Chair",
        "evidence": "Quantum Chair in stock"}),
    ];
    let mut rels = vec![];
    for (order, customer, product) in [
        ("ORD-1001", "Dana Whitfield", "Aurora Desk"),
        ("ORD-2002", "Mark Rivera", "Lumen Lamp"),
    ] {
        if !user.contains(order) {
            continue;
        }
        ents.push(json!({"id": "o", "type": "Order", "name": order,
            "properties": {"order_id": order}, "evidence": format!("Order {order}")}));
        ents.push(json!({"id": "c", "type": "Customer", "name": customer, "evidence": customer}));
        ents.push(json!({"id": "p", "type": "Product", "name": product, "evidence": product}));
        rels.push(
            json!({"type": "PLACED_BY", "source_id": "o", "target_id": "c",
            "evidence": format!("placed by {customer}")}),
        );
        rels.push(
            json!({"type": "CONTAINS", "source_id": "o", "target_id": "p",
            "evidence": format!("the {product}")}),
        );
    }
    json!({"entities": ents, "relations": rels}).to_string()
}

/// One request the stand-in server got.
#[derive(Debug, Clone)]
struct Seen {
    path: String,
    authorization: bool,
    referer: bool,
    title: bool,
    body: Value,
}

impl Seen {
    fn model(&self) -> &str {
        self.body["model"].as_str().unwrap_or_default()
    }
    fn format(&self) -> &str {
        self.body["response_format"]["type"]
            .as_str()
            .unwrap_or("none")
    }
}

#[derive(Clone, Default)]
struct Server {
    seen: Arc<Mutex<Vec<Seen>>>,
    /// Answer `response_format: json_schema` with 400, like a server without it.
    reject_json_schema: Arc<AtomicBool>,
}

impl Server {
    fn seen(&self) -> Vec<Seen> {
        self.seen.lock().unwrap().clone()
    }
    fn chats(&self) -> Vec<Seen> {
        self.seen()
            .into_iter()
            .filter(|s| s.path == "/v1/chat/completions")
            .collect()
    }
}

/// Starts the stand-in server and returns its `/v1` address.
async fn start(reject_json_schema: bool) -> (String, Server) {
    let server = Server::default();
    server
        .reject_json_schema
        .store(reject_json_schema, Ordering::SeqCst);
    let record = |s: &Server, path: &str, headers: &HeaderMap, body: Value| {
        s.seen.lock().unwrap().push(Seen {
            path: path.to_string(),
            authorization: headers.contains_key("authorization"),
            referer: headers.contains_key("http-referer"),
            title: headers.contains_key("x-title"),
            body,
        });
    };
    let (chat, models, other) = (server.clone(), server.clone(), server.clone());
    let app = Router::new()
        .route(
            "/v1/chat/completions",
            post(move |headers: HeaderMap, Json(body): Json<Value>| {
                let s = chat.clone();
                async move {
                    record(&s, "/v1/chat/completions", &headers, body.clone());
                    let model = body["model"].as_str().unwrap_or_default().to_string();
                    if body["response_format"]["type"] == "json_schema"
                        && s.reject_json_schema.load(Ordering::SeqCst)
                    {
                        return (
                            StatusCode::BAD_REQUEST,
                            Json(json!({"error": "response_format json_schema is not supported"})),
                        );
                    }
                    if model == "flaky" {
                        return (
                            StatusCode::SERVICE_UNAVAILABLE,
                            Json(json!({"error": "model is loading"})),
                        );
                    }
                    let system = body["messages"][0]["content"].as_str().unwrap_or_default();
                    let user = body["messages"][1]["content"][0]["text"]
                        .as_str()
                        .or_else(|| body["messages"][1]["content"].as_str())
                        .unwrap_or_default();
                    (
                        StatusCode::OK,
                        Json(json!({
                            "model": model,
                            "choices": [{"message": {"content": reply(system, user)},
                                         "finish_reason": "stop"}],
                            "usage": {"prompt_tokens": 30, "completion_tokens": 10}
                        })),
                    )
                }
            }),
        )
        .route(
            "/v1/models",
            get(move |headers: HeaderMap| {
                let s = models.clone();
                async move {
                    record(&s, "/v1/models", &headers, Value::Null);
                    Json(json!({"object": "list", "data": [
                        {"id": "llama3.1", "object": "model"},
                        {"id": "steady", "object": "model"}
                    ]}))
                }
            }),
        )
        .fallback(move |uri: axum::http::Uri, headers: HeaderMap| {
            let s = other.clone();
            async move {
                record(&s, uri.path(), &headers, Value::Null);
                (
                    StatusCode::NOT_FOUND,
                    Json(json!({"error": "no such route"})),
                )
            }
        });
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });
    (format!("http://{addr}/v1"), server)
}

/// Runs the CLI with no OpenRouter key in its environment.
async fn cli(args: Vec<String>, config: Option<&Path>) -> std::process::Output {
    let config = config.map(Path::to_path_buf);
    tokio::task::spawn_blocking(move || {
        let mut c = Command::new(env!("CARGO_BIN_EXE_ontology-anything"));
        c.args(&args)
            .env_remove("OPENROUTER_API_KEY")
            .env_remove("ONTOLOGY_CONFIG")
            .env_remove("OPENROUTER_BASE_URL")
            .env("RUST_LOG", "warn");
        if let Some(p) = config {
            c.env("ONTOLOGY_CONFIG", p);
        }
        c.output().unwrap()
    })
    .await
    .unwrap()
}

fn write(dir: &Path, name: &str, body: &str) -> String {
    let p = dir.join(name);
    std::fs::write(&p, body).unwrap();
    p.to_string_lossy().into_owned()
}

fn named<'a>(doc: &'a Value, name: &str) -> Option<&'a Value> {
    doc["entities"]
        .as_array()?
        .iter()
        .find(|e| e["properties"]["name"] == name || e["properties"]["order_id"] == name)
}

fn has_location(fact: &Value) -> bool {
    fact["provenance"].as_array().is_some_and(|ps| {
        ps.iter()
            .any(|p| p["char_start"].is_u64() && p["char_end"].is_u64())
    })
}

fn held_names(doc: &Value) -> Vec<String> {
    doc["held"]
        .as_array()
        .map(|h| {
            h.iter()
                .map(|x| {
                    format!(
                        "{} [{}]",
                        x["name"].as_str().unwrap_or(""),
                        x["reason"].as_str().unwrap_or("")
                    )
                })
                .collect()
        })
        .unwrap_or_default()
}

fn assert_plain_wire(chats: &[Seen]) {
    assert!(!chats.is_empty(), "the server got no chat request");
    for s in chats {
        assert!(!s.authorization, "Authorization header sent without a key");
        assert!(!s.referer && !s.title, "OpenRouter headers sent: {s:?}");
        assert!(s.body.get("usage").is_none(), "OpenRouter usage field sent");
        assert!(
            !s.model().starts_with("openai/") && !s.model().starts_with("google/"),
            "cloud model id sent to the local server: {}",
            s.model()
        );
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn cli_extracts_prose_from_a_local_server_without_any_key() {
    let (base, server) = start(false).await;
    let dir = tempfile::tempdir().unwrap();
    let doc = write(dir.path(), "notes.md", TEXT);
    let schema = write(dir.path(), "shop.schema.json", &schema().to_string());

    let out = cli(
        vec![
            "extract".into(),
            doc,
            "--schema".into(),
            schema,
            "--base-url".into(),
            base,
            "--model".into(),
            "llama3.1".into(),
        ],
        None,
    )
    .await;
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "exit {:?}: {stderr}", out.status);
    let doc: Value = serde_json::from_slice(&out.stdout).unwrap();

    assert_eq!(doc["meta"]["provider"], "local", "{:#}", doc["meta"]);
    assert_eq!(doc["meta"]["model_used"], "llama3.1");
    for name in ["ORD-1001", "Dana Whitfield", "Aurora Desk"] {
        let e = named(&doc, name).unwrap_or_else(|| panic!("no {name}: {doc:#}"));
        assert!(has_location(e), "{name} has no source location: {e:#}");
    }
    let rels = doc["relations"].as_array().unwrap();
    assert!(rels.len() >= 2, "{doc:#}");
    assert!(
        rels.iter().all(has_location),
        "relation without a source location: {rels:#?}"
    );
    // The made-up product quotes text that is not in the file.
    assert!(named(&doc, "Quantum Chair").is_none());
    assert!(
        held_names(&doc).iter().any(|h| h.contains("Quantum Chair")),
        "{:?}",
        held_names(&doc)
    );

    let chats = server.chats();
    assert_plain_wire(&chats);
    assert!(chats.iter().all(|s| s.model() == "llama3.1"), "{chats:?}");
    assert!(
        chats.iter().any(|s| s.format() == "json_schema"),
        "structured output asked for first"
    );
    // No Decisions API on a local server.
    assert!(server.seen().iter().all(|s| s.path.starts_with("/v1/")));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn json_schema_rejection_falls_back_to_json_object_and_is_remembered() {
    let (base, server) = start(true).await;
    let dir = tempfile::tempdir().unwrap();
    let docs = dir.path().join("docs");
    std::fs::create_dir(&docs).unwrap();
    write(&docs, "a.txt", TEXT);
    write(&docs, "b.txt", TEXT_2);
    let schema = write(dir.path(), "shop.schema.json", &schema().to_string());

    let out = cli(
        vec![
            "extract".into(),
            docs.to_string_lossy().into_owned(),
            "--schema".into(),
            schema,
            "--base-url".into(),
            base,
            "--model".into(),
            "llama3.1".into(),
        ],
        None,
    )
    .await;
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "exit {:?}: {stderr}", out.status);
    assert!(
        stderr.contains("server rejected response_format"),
        "the switch is logged: {stderr}"
    );
    let lines: Vec<Value> = String::from_utf8_lossy(&out.stdout)
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert_eq!(lines.len(), 2, "{lines:#?}");
    let all = lines.iter().map(Value::to_string).collect::<String>();
    for name in ["ORD-1001", "Dana Whitfield", "ORD-2002", "Lumen Lamp"] {
        assert!(all.contains(name), "{name} missing: {all}");
    }

    let chats = server.chats();
    assert_plain_wire(&chats);
    let schema_calls: Vec<&Seen> = chats
        .iter()
        .filter(|s| s.format() == "json_schema")
        .collect();
    assert!(!schema_calls.is_empty());
    assert!(chats.iter().any(|s| s.format() == "json_object"));
    // The second file never gets json_schema again.
    assert!(
        schema_calls
            .iter()
            .all(|s| !s.body.to_string().contains("ORD-2002")),
        "json_schema was sent again for the second file"
    );
    let first_object = chats
        .iter()
        .position(|s| s.format() == "json_object")
        .unwrap();
    assert!(
        chats[first_object..]
            .iter()
            .all(|s| s.format() != "json_schema"),
        "json_schema sent after the server rejected it"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn fallback_stays_on_the_configured_server_models() {
    let (base, server) = start(false).await;
    let dir = tempfile::tempdir().unwrap();
    let doc = write(dir.path(), "notes.txt", TEXT);
    let schema = write(dir.path(), "shop.schema.json", &schema().to_string());
    let config = dir.path().join("engine.toml");
    std::fs::write(
        &config,
        format!(
            r#"
[provider]
default_provider = "openrouter"

[[providers]]
name = "ollama"
kind = "openai_compatible"
base_url = "{base}"
text_model = "flaky"
fallback_models = ["steady"]
timeout_secs = 10
max_retries = 1
base_backoff_ms = 10
"#
        ),
    )
    .unwrap();

    let out = cli(
        vec![
            "extract".into(),
            doc,
            "--schema".into(),
            schema,
            "--provider".into(),
            "ollama".into(),
        ],
        Some(&config),
    )
    .await;
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "exit {:?}: {stderr}", out.status);
    let doc: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(doc["meta"]["provider"], "ollama");
    assert!(named(&doc, "Aurora Desk").is_some(), "{doc:#}");

    let chats = server.chats();
    assert_plain_wire(&chats);
    let models: std::collections::BTreeSet<&str> = chats.iter().map(Seen::model).collect();
    assert_eq!(
        models,
        ["flaky", "steady"].into_iter().collect(),
        "only this server's models are tried"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn base_url_without_model_uses_the_first_listed_model_and_doctor_checks_providers() {
    let (base, server) = start(false).await;
    let dir = tempfile::tempdir().unwrap();
    let doc = write(dir.path(), "notes.txt", TEXT);
    let schema = write(dir.path(), "shop.schema.json", &schema().to_string());
    let out = cli(
        vec![
            "extract".into(),
            doc,
            "--schema".into(),
            schema,
            "--base-url".into(),
            base.clone(),
        ],
        None,
    )
    .await;
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(server.chats().iter().all(|s| s.model() == "llama3.1"));

    let config = dir.path().join("engine.toml");
    std::fs::write(
        &config,
        format!(
            "[[providers]]\nname = \"ollama\"\nkind = \"openai_compatible\"\nbase_url = \"{base}\"\ntext_model = \"llama3.1\"\n\n\
             [[providers]]\nname = \"missing\"\nkind = \"openai_compatible\"\nbase_url = \"{base}\"\ntext_model = \"qwen2.5\"\n"
        ),
    )
    .unwrap();
    let out = cli(vec!["doctor".into(), "--json".into()], Some(&config)).await;
    let checks: Value = serde_json::from_slice(&out.stdout).unwrap();
    let providers: Vec<&Value> = checks
        .as_array()
        .unwrap()
        .iter()
        .filter(|c| c["name"] == "provider")
        .collect();
    assert_eq!(providers.len(), 2, "{checks:#}");
    assert_eq!(providers[0]["ok"], true, "{:#}", providers[0]);
    assert!(providers[0]["detail"]
        .as_str()
        .unwrap()
        .contains("llama3.1"));
    assert_eq!(providers[1]["ok"], false);
    assert!(providers[1]["detail"].as_str().unwrap().contains("qwen2.5"));
    assert!(server.seen().iter().any(|s| s.path == "/v1/models"));
}

fn engine_with(local: &str, openrouter: &str) -> Arc<OntologyEngine> {
    let mut cfg = EngineConfig::default();
    cfg.provider.openrouter = OpenRouterConfig {
        base_url: openrouter.to_string(),
        api_key: Some("sk-or-test".into()),
        text_model: "llama3.1".into(),
        vision_model: "llama3.1".into(),
        audio_model: "llama3.1".into(),
        decisions_enabled: false,
        fallback_models: vec![],
        max_retries: 1,
        base_backoff_ms: 10,
        ..OpenRouterConfig::default()
    };
    cfg.providers = vec![ProviderEntry::openai_compatible("local", local, "llama3.1")];
    Arc::new(OntologyEngine::new(cfg).unwrap())
}

async fn http_extract(engine: &Arc<OntologyEngine>, options: Value) -> (StatusCode, Value) {
    use tower::ServiceExt;
    let app = ontology_engine::api::http::router(engine.clone());
    let boundary = "OA207BOUNDARY";
    let mut body = Vec::new();
    body.extend_from_slice(format!("--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"order.txt\"\r\nContent-Type: text/plain\r\n\r\n").as_bytes());
    body.extend_from_slice(TEXT.as_bytes());
    body.extend_from_slice(format!("\r\n--{boundary}\r\nContent-Disposition: form-data; name=\"options\"\r\nContent-Type: application/json\r\n\r\n{options}\r\n--{boundary}--\r\n").as_bytes());
    let resp = app
        .oneshot(
            axum::http::Request::builder()
                .method("POST")
                .uri("/v1/ontology/extract")
                .header(
                    "content-type",
                    format!("multipart/form-data; boundary={boundary}"),
                )
                .body(axum::body::Body::from(body))
                .unwrap(),
        )
        .await
        .unwrap();
    let status = resp.status();
    let bytes = http_body_util::BodyExt::collect(resp.into_body())
        .await
        .unwrap()
        .to_bytes();
    (
        status,
        serde_json::from_slice(&bytes).unwrap_or(Value::Null),
    )
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn http_provider_name_picks_the_server_and_keys_the_cache() {
    let (local, local_server) = start(false).await;
    let (cloud, cloud_server) = start(false).await;
    let engine = engine_with(&local, &cloud);
    let opts = |name: &str| json!({"schema_mode": "hybrid", "ontology_schema": schema(), "provider": {"name": name}});

    let (status, doc) = http_extract(&engine, opts("local")).await;
    assert_eq!(status, StatusCode::OK, "{doc:#}");
    assert_eq!(doc["meta"]["provider"], "local");
    assert!(named(&doc, "Aurora Desk").is_some(), "{doc:#}");
    let local_calls = local_server.chats().len();
    assert!(local_calls > 0);
    assert!(
        cloud_server.chats().is_empty(),
        "local run reached the other server"
    );
    assert_plain_wire(&local_server.chats());

    // Same input, same provider: served from the cache.
    let (status, _) = http_extract(&engine, opts("local")).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(local_server.chats().len(), local_calls);

    // Same input, the other provider: not the local result.
    let (status, doc) = http_extract(&engine, opts("openrouter")).await;
    assert_eq!(status, StatusCode::OK, "{doc:#}");
    assert_eq!(doc["meta"]["provider"], "openrouter");
    assert!(
        !cloud_server.chats().is_empty(),
        "cache answered for another provider"
    );
    assert_eq!(local_server.chats().len(), local_calls);

    let (status, doc) = http_extract(&engine, opts("nope")).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{doc:#}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn tuned_grounded_v17_runs_llm_only_on_a_local_server() {
    let (local, server) = start(false).await;
    let engine = engine_with(&local, "http://127.0.0.1:9/unused");
    let provider = engine.providers.read().unwrap().get(Some("local")).unwrap();
    assert_eq!(provider.decision_model(), None);

    let open: OntologySchema =
        serde_json::from_str(&std::fs::read_to_string("datasets/open/schema.json").unwrap())
            .unwrap();
    let doc = engine
        .extract_sync(
            b"Ada Lovelace worked for the Analytical Society in London. She was born in London, England.",
            "bio.txt".into(),
            Some("text/plain".into()),
            ExtractionOptions {
                schema_mode: SchemaMode::Strict,
                ontology_schema: Some(open),
                provider: Some(ProviderOptions {
                    name: Some("local".into()),
                    model: None,
                }),
                ..Default::default()
            },
        )
        .await
        .expect("grounded_v17 finishes without a Decisions API");
    assert_eq!(doc["meta"]["extraction_strategy"], "grounded_v17");
    assert_eq!(doc["meta"]["model_used"], "llama3.1");
    let seen = server.seen();
    assert!(!seen.is_empty());
    assert!(
        seen.iter().all(|s| s.path == "/v1/chat/completions"),
        "only chat completions are called: {:?}",
        seen.iter().map(|s| &s.path).collect::<Vec<_>>()
    );
    assert_plain_wire(&server.chats());
}

#[test]
fn bad_provider_entries_are_rejected_at_start() {
    let entry = ProviderEntry::openai_compatible("ollama", "http://localhost:11434/v1", "llama3.1");

    let cfg = EngineConfig {
        providers: vec![ProviderEntry {
            kind: "anthropic".into(),
            ..entry.clone()
        }],
        ..EngineConfig::default()
    };
    let err = OntologyEngine::new(cfg)
        .err()
        .expect("unknown kind")
        .to_string();
    assert!(err.contains("unknown kind 'anthropic'"), "{err}");

    let cfg = EngineConfig {
        providers: vec![entry.clone(), entry.clone()],
        ..EngineConfig::default()
    };
    let err = OntologyEngine::new(cfg)
        .err()
        .expect("duplicate")
        .to_string();
    assert!(err.contains("defined twice"), "{err}");

    let cfg = EngineConfig {
        providers: vec![ProviderEntry {
            name: "openrouter".into(),
            ..entry.clone()
        }],
        ..EngineConfig::default()
    };
    assert!(OntologyEngine::new(cfg).is_err(), "built-in name reused");

    let mut cfg = EngineConfig::default();
    cfg.provider.default_provider = "ollama".into();
    let err = OntologyEngine::new(cfg)
        .err()
        .expect("unknown default")
        .to_string();
    assert!(err.contains("default_provider 'ollama'"), "{err}");

    // A misspelled field is a config error too.
    let toml = "[[providers]]\nname = \"x\"\nbase_url = \"http://h/v1\"\ntext_model = \"m\"\nmodel = \"oops\"\n";
    assert!(toml::from_str::<EngineConfig>(toml).is_err());
    let toml = "[provider]\ndefault_provider = \"x\"\n[[providers]]\nname = \"x\"\nbase_url = \"http://h/v1\"\ntext_model = \"m\"\n";
    let cfg: EngineConfig = toml::from_str(toml).unwrap();
    assert_eq!(cfg.providers[0].kind, "openai_compatible");
    assert!(OntologyEngine::new(cfg).is_ok());
}
