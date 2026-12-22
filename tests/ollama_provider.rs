//! Ollama provider, offline: every test talks to a local axum stand-in for the Ollama
//! server (or to nothing at all), so no Ollama install and no network are needed.

use axum::http::StatusCode;
use axum::routing::{get, post};
use axum::{Json, Router};
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use ontology_engine::api::OntologyEngine;
use ontology_engine::config::{EngineConfig, OpenRouterConfig, ProviderEntry};
use ontology_engine::ir::Modality;
use ontology_engine::preprocess::ImagePayload;
use ontology_engine::provider::ollama::{parse_decision_answers, OllamaProvider};
use ontology_engine::provider::{
    CompletionRequest, ModelProvider, StructuredDecisionAnswer, StructuredDecisionQuestion,
    StructuredDecisionRequest,
};
use ontology_engine::schema::{ExtractionOptions, ProviderOptions};

// ---------------------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------------------

async fn serve(app: Router) -> (String, tokio::task::JoinHandle<()>) {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let server = tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });
    (format!("http://{addr}"), server)
}

type Seen = Arc<Mutex<Vec<Value>>>;

/// A stand-in Ollama server: records every `/api/chat` and `/v1/systemone` body (with the
/// path under `_path`) and answers with `reply`.
async fn fake_ollama(
    reply: impl Fn(&Value) -> (StatusCode, Value) + Send + Sync + 'static,
) -> (String, Seen, tokio::task::JoinHandle<()>) {
    let reply = Arc::new(reply);
    let seen: Seen = Arc::new(Mutex::new(Vec::new()));
    let mut app = Router::new();
    for path in ["/api/chat", "/v1/systemone"] {
        let reply = reply.clone();
        let log = seen.clone();
        app = app.route(
            path,
            post(move |Json(body): Json<Value>| {
                let reply = reply.clone();
                let log = log.clone();
                async move {
                    let mut recorded = body.clone();
                    recorded["_path"] = json!(path);
                    log.lock().unwrap().push(recorded);
                    let (status, value) = reply(&body);
                    (status, Json(value))
                }
            }),
        );
    }
    let (base, server) = serve(app).await;
    (base, seen, server)
}

fn chat_reply(model: &str, content: &str) -> Value {
    json!({
        "model": model,
        "created_at": "2026-01-01T00:00:00Z",
        "message": { "role": "assistant", "content": content },
        "done": true,
        "done_reason": "stop",
        "prompt_eval_count": 42,
        "eval_count": 7
    })
}

fn ok_reply(content: &'static str) -> impl Fn(&Value) -> (StatusCode, Value) + Send + Sync {
    move |body: &Value| {
        let model = body["model"].as_str().unwrap_or("").to_string();
        (StatusCode::OK, chat_reply(&model, content))
    }
}

fn config(base: &str) -> ProviderEntry {
    ProviderEntry {
        vision_model: Some("local-vision".to_string()),
        timeout_secs: 5,
        max_retries: 2,
        base_backoff_ms: 10,
        ..ProviderEntry::ollama("ollama", base, "local-text")
    }
}

fn text_request() -> CompletionRequest {
    CompletionRequest {
        modality: Modality::Text,
        system_prompt: "SYSTEM PROMPT".to_string(),
        user_prompt: "USER PROMPT".to_string(),
        images: vec![],
        audio: None,
        json_schema: None,
        model_override: None,
        temperature: Some(0.0),
        max_tokens: None,
    }
}

fn png() -> ImagePayload {
    ImagePayload {
        mime_type: "image/png".to_string(),
        bytes: bytes::Bytes::from_static(b"\x89PNG fake"),
        width: 1,
        height: 1,
        frame_index: 0,
    }
}

/// A base URL nothing listens on.
async fn dead_base() -> String {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    drop(listener);
    format!("http://{addr}")
}

// ---------------------------------------------------------------------------------------
// Configuration
// ---------------------------------------------------------------------------------------

#[test]
fn ollama_entry_parses_from_toml_and_yaml() {
    let toml_cfg: EngineConfig = toml::from_str(
        r#"
[provider]
default_provider = "gpu-box"

[[providers]]
name = "gpu-box"
kind = "ollama"
base_url = "http://10.0.0.5:11434"
text_model = "qwen3:8b"
vision_model = "qwen2.5vl:7b"
decision_model = "d3"
num_ctx = 8192
keep_alive = "10m"
think = false
timeout_secs = 120
max_retries = 4
"#,
    )
    .unwrap();
    let yaml_cfg: EngineConfig = serde_yaml::from_str(
        r#"
provider:
  default_provider: gpu-box
providers:
  - name: gpu-box
    kind: ollama
    base_url: "http://10.0.0.5:11434"
    text_model: "qwen3:8b"
    vision_model: "qwen2.5vl:7b"
    decision_model: "d3"
    num_ctx: 8192
    keep_alive: "10m"
    think: false
    timeout_secs: 120
    max_retries: 4
"#,
    )
    .unwrap();
    for cfg in [toml_cfg, yaml_cfg] {
        assert_eq!(cfg.provider.default_provider, "gpu-box");
        let e = &cfg.providers[0];
        e.validate().unwrap();
        assert_eq!(e.kind, "ollama");
        assert_eq!(e.base_url, "http://10.0.0.5:11434");
        assert_eq!(e.text_model, "qwen3:8b");
        assert_eq!(e.vision_model.as_deref(), Some("qwen2.5vl:7b"));
        assert_eq!(e.decision_model.as_deref(), Some("d3"));
        assert_eq!(e.num_ctx, Some(8192));
        assert_eq!(e.keep_alive.as_deref(), Some("10m"));
        assert_eq!(e.think, Some(false));
        assert_eq!(e.timeout_secs, 120);
        assert_eq!(e.max_retries, 4);
    }
}

#[test]
fn config_example_still_defaults_to_openrouter() {
    let example: EngineConfig = toml::from_str(
        &std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/config.example.toml"))
            .unwrap(),
    )
    .unwrap();
    for cfg in [example, EngineConfig::default()] {
        assert_eq!(cfg.provider.default_provider, "openrouter");
        for entry in &cfg.providers {
            entry.validate().unwrap();
        }
    }
}

#[test]
fn bad_ollama_entries_are_rejected_with_a_reason() {
    let ok = ProviderEntry::ollama("ollama", "http://localhost:11434", "llama3.1");
    ok.validate().unwrap();
    let reject = |entry: ProviderEntry, needle: &str| {
        let err = entry.validate().unwrap_err().to_string();
        assert!(err.contains(needle), "{err}");
        let cfg = EngineConfig {
            providers: vec![entry],
            ..EngineConfig::default()
        };
        assert!(OntologyEngine::new(cfg).is_err());
    };
    // /v1 is the OpenAI-compatible endpoint.
    reject(
        ProviderEntry::ollama("ollama", "http://localhost:11434/v1", "llama3.1"),
        "openai_compatible",
    );
    reject(
        ProviderEntry {
            audio_model: Some("a".into()),
            ..ok.clone()
        },
        "audio",
    );
    reject(
        ProviderEntry {
            fallback_models: vec!["b".into()],
            ..ok.clone()
        },
        "fallback_models",
    );
    // The extra keys belong to kind = "ollama".
    let compat = ProviderEntry::openai_compatible("x", "http://localhost:11434/v1", "llama3.1");
    for entry in [
        ProviderEntry {
            num_ctx: Some(1),
            ..compat.clone()
        },
        ProviderEntry {
            keep_alive: Some("1m".into()),
            ..compat.clone()
        },
        ProviderEntry {
            think: Some(true),
            ..compat.clone()
        },
        ProviderEntry {
            decision_model: Some("d3".into()),
            ..compat.clone()
        },
    ] {
        reject(entry, "only applies to kind");
    }
}

// ---------------------------------------------------------------------------------------
// Registration
// ---------------------------------------------------------------------------------------

#[tokio::test]
async fn engine_registers_an_ollama_entry_without_changing_the_default() {
    let mut cfg = EngineConfig {
        providers: vec![config("http://127.0.0.1:11434")],
        ..EngineConfig::default()
    };
    let engine = OntologyEngine::new(cfg.clone()).unwrap();
    {
        let reg = engine.providers.read().unwrap();
        assert_eq!(reg.default_name(), "openrouter");
        assert_eq!(reg.get(Some("ollama")).unwrap().name(), "ollama");
    }
    cfg.provider.default_provider = "ollama".to_string();
    let engine = OntologyEngine::new(cfg).unwrap();
    let reg = engine.providers.read().unwrap();
    assert_eq!(reg.get(None).unwrap().name(), "ollama");
    assert_eq!(reg.get(Some("openrouter")).unwrap().name(), "openrouter");
}

#[test]
fn endpoint_carries_the_base_url_into_the_cache_key() {
    let a = OllamaProvider::new(config("http://127.0.0.1:11434/")).unwrap();
    let b = OllamaProvider::new(config("http://127.0.0.1:22434")).unwrap();
    assert_eq!(a.endpoint().as_deref(), Some("http://127.0.0.1:11434"));
    assert_ne!(a.endpoint(), b.endpoint());
}

// ---------------------------------------------------------------------------------------
// Completions
// ---------------------------------------------------------------------------------------

#[tokio::test]
async fn text_completion_uses_native_chat_api_and_reports_usage() {
    let (base, seen, server) = fake_ollama(ok_reply("plain answer")).await;
    let provider = OllamaProvider::new(config(&base)).unwrap();

    let resp = provider.complete(text_request()).await.unwrap();
    assert_eq!(resp.content, "plain answer");
    assert_eq!(resp.model_used, "local-text");
    assert_eq!(resp.prompt_tokens, 42);
    assert_eq!(resp.completion_tokens, 7);
    assert_eq!(resp.cached_tokens, 0);
    assert!(!resp.truncated);

    let body = seen.lock().unwrap()[0].clone();
    assert_eq!(body["model"], "local-text");
    assert_eq!(body["stream"], false);
    assert_eq!(body["messages"][0]["role"], "system");
    assert_eq!(body["messages"][0]["content"], "SYSTEM PROMPT");
    assert_eq!(body["messages"][1]["role"], "user");
    assert_eq!(body["messages"][1]["content"], "USER PROMPT");
    assert!(body.get("format").is_none());
    assert!(body["messages"][1].get("images").is_none());
    assert_eq!(body["options"]["num_ctx"], 16_384);
    assert!(body["options"]["num_predict"].as_u64().unwrap() > 0);
    // Thinking is left to the model unless configured.
    assert!(body.get("think").is_none());
    server.abort();
}

#[tokio::test]
async fn think_is_sent_only_when_configured() {
    let (base, seen, server) = fake_ollama(ok_reply("ok")).await;
    let cfg = ProviderEntry {
        think: Some(false),
        ..config(&base)
    };
    let provider = OllamaProvider::new(cfg).unwrap();
    provider.complete(text_request()).await.unwrap();
    assert_eq!(seen.lock().unwrap()[0]["think"], false);
    server.abort();
}

#[tokio::test]
async fn request_model_override_wins() {
    let (base, seen, server) = fake_ollama(ok_reply("ok")).await;
    let provider = OllamaProvider::new(config(&base)).unwrap();
    let mut req = text_request();
    req.model_override = Some("override-model".to_string());
    let resp = provider.complete(req).await.unwrap();
    assert_eq!(resp.model_used, "override-model");
    assert_eq!(seen.lock().unwrap()[0]["model"], "override-model");
    server.abort();
}

#[tokio::test]
async fn json_schema_goes_into_format_and_non_json_is_rejected() {
    let schema = json!({
        "type": "object",
        "properties": { "entities": { "type": "array" } },
        "required": ["entities"]
    });
    let (base, seen, server) = fake_ollama(ok_reply(r#"{"entities":[]}"#)).await;
    let provider = OllamaProvider::new(config(&base)).unwrap();
    let mut req = text_request();
    req.json_schema = Some(schema.clone());
    let resp = provider.complete(req.clone()).await.unwrap();
    let parsed: Value = serde_json::from_str(&resp.content).unwrap();
    assert_eq!(parsed, json!({ "entities": [] }));
    assert_eq!(seen.lock().unwrap()[0]["format"], schema);
    server.abort();

    let (base, _seen, server) = fake_ollama(ok_reply("not json at all")).await;
    let provider = OllamaProvider::new(config(&base)).unwrap();
    let err = provider.complete(req).await.unwrap_err().to_string();
    assert!(err.contains("did not return JSON"), "{err}");
    server.abort();
}

#[tokio::test]
async fn images_go_to_the_vision_model_only() {
    let (base, seen, server) = fake_ollama(ok_reply("a chart")).await;
    let provider = OllamaProvider::new(config(&base)).unwrap();

    assert!(provider.capabilities(Some("local-vision")).vision);
    assert!(!provider.capabilities(Some("local-text")).vision);
    assert!(provider.capabilities(None).vision);
    assert_eq!(provider.default_model_for(Modality::Image), "local-vision");
    assert_eq!(provider.default_model_for(Modality::Text), "local-text");

    let mut req = text_request();
    req.modality = Modality::Image;
    req.images = vec![png()];
    let resp = provider.complete(req.clone()).await.unwrap();
    assert_eq!(resp.model_used, "local-vision");
    let body = seen.lock().unwrap()[0].clone();
    use base64::Engine as _;
    let expected = base64::engine::general_purpose::STANDARD.encode(b"\x89PNG fake");
    assert_eq!(body["messages"][1]["images"], json!([expected]));

    // A text model asked to read an image fails before any request is sent.
    req.model_override = Some("local-text".to_string());
    let err = provider.complete(req).await.unwrap_err().to_string();
    assert!(err.contains("vision_model"), "{err}");
    assert_eq!(seen.lock().unwrap().len(), 1);
    server.abort();

    // No vision model configured: no vision at all.
    let cfg = ProviderEntry {
        vision_model: None,
        ..config("http://127.0.0.1:1")
    };
    let provider = OllamaProvider::new(cfg).unwrap();
    assert!(!provider.capabilities(None).vision);
    assert_eq!(provider.default_model_for(Modality::Image), "local-text");
}

#[tokio::test]
async fn audio_is_not_supported_and_never_sent() {
    let (base, seen, server) = fake_ollama(ok_reply("ok")).await;
    let provider = OllamaProvider::new(config(&base)).unwrap();
    assert!(!provider.capabilities(None).audio);
    assert!(!provider.capabilities(Some("local-vision")).audio);
    assert!(provider.capabilities(None).structured_output);

    let mut req = text_request();
    req.modality = Modality::Audio;
    req.audio = Some(ontology_engine::preprocess::AudioPayload {
        mime_type: "audio/wav".to_string(),
        bytes: bytes::Bytes::from_static(b"RIFF"),
        duration_ms: 1000,
    });
    let err = provider.complete(req).await.unwrap_err().to_string();
    assert!(err.contains("no audio input"), "{err}");
    assert!(seen.lock().unwrap().is_empty());
    server.abort();
}

#[tokio::test]
async fn output_limit_marks_the_reply_truncated() {
    let (base, _seen, server) = fake_ollama(|body: &Value| {
        let mut reply = chat_reply(body["model"].as_str().unwrap(), "cut off");
        reply["done_reason"] = json!("length");
        (StatusCode::OK, reply)
    })
    .await;
    let provider = OllamaProvider::new(config(&base)).unwrap();
    assert!(provider.complete(text_request()).await.unwrap().truncated);
    server.abort();
}

// ---------------------------------------------------------------------------------------
// Errors
// ---------------------------------------------------------------------------------------

#[tokio::test]
async fn missing_model_says_how_to_pull_it() {
    let (base, seen, server) = fake_ollama(|_: &Value| {
        (
            StatusCode::NOT_FOUND,
            json!({ "error": "model \"local-text\" not found, try pulling it first" }),
        )
    })
    .await;
    let provider = OllamaProvider::new(config(&base)).unwrap();
    let err = provider
        .complete(text_request())
        .await
        .unwrap_err()
        .to_string();
    assert!(err.contains("ollama pull local-text"), "{err}");
    // Not retried: pulling is up to the user.
    assert_eq!(seen.lock().unwrap().len(), 1);
    server.abort();
}

#[tokio::test]
async fn server_errors_are_retried_on_the_same_model_then_fail() {
    let (base, seen, server) = fake_ollama(|_: &Value| {
        (
            StatusCode::INTERNAL_SERVER_ERROR,
            json!({ "error": "model runner has unexpectedly stopped" }),
        )
    })
    .await;
    let provider = OllamaProvider::new(config(&base)).unwrap();
    let err = provider
        .complete(text_request())
        .await
        .unwrap_err()
        .to_string();
    assert!(err.contains("HTTP 500"), "{err}");
    // The server's own text stays out of the error.
    assert!(!err.contains("unexpectedly stopped"), "{err}");
    let seen = seen.lock().unwrap();
    assert_eq!(seen.len(), 2, "max_retries = 2 attempts");
    assert!(seen.iter().all(|b| b["model"] == "local-text"));
    server.abort();
}

#[tokio::test]
async fn unreachable_server_says_to_start_ollama() {
    let provider = OllamaProvider::new(config(&dead_base().await)).unwrap();
    let err = provider
        .complete(text_request())
        .await
        .unwrap_err()
        .to_string();
    assert!(err.contains("ollama serve"), "{err}");
}

#[tokio::test]
async fn slow_server_times_out_with_a_hint() {
    let app = Router::new().route(
        "/api/chat",
        post(|| async {
            tokio::time::sleep(Duration::from_secs(5)).await;
            Json(json!({}))
        }),
    );
    let (base, server) = serve(app).await;
    let cfg = ProviderEntry {
        timeout_secs: 1,
        max_retries: 1,
        ..config(&base)
    };
    let provider = OllamaProvider::new(cfg).unwrap();
    let err = provider
        .complete(text_request())
        .await
        .unwrap_err()
        .to_string();
    assert!(err.contains("timeout_secs"), "{err}");
    server.abort();
}

#[tokio::test]
async fn malformed_replies_are_errors_without_echoing_the_prompt() {
    for body in [json!({ "done": true }), json!({ "error": "boom" })] {
        let (base, _seen, server) =
            fake_ollama(move |_: &Value| (StatusCode::OK, body.clone())).await;
        let provider = OllamaProvider::new(config(&base)).unwrap();
        let err = provider
            .complete(text_request())
            .await
            .unwrap_err()
            .to_string();
        assert!(
            !err.contains("USER PROMPT") && !err.contains("SYSTEM PROMPT"),
            "{err}"
        );
        server.abort();
    }
}

// ---------------------------------------------------------------------------------------
// Structured decisions
// ---------------------------------------------------------------------------------------

fn questions() -> BTreeMap<String, StructuredDecisionQuestion> {
    BTreeMap::from([
        (
            "q0".to_string(),
            StructuredDecisionQuestion::Noul {
                instructions: "Does the text say Ada worked with Babbage?".to_string(),
            },
        ),
        (
            "q1".to_string(),
            StructuredDecisionQuestion::Choice {
                instructions: "What is Ada's role?".to_string(),
                criteria: BTreeMap::from([
                    ("author".to_string(), "She wrote it".to_string()),
                    ("subject".to_string(), "It is about her".to_string()),
                ]),
            },
        ),
        (
            "q2".to_string(),
            StructuredDecisionQuestion::Score {
                instructions: "How explicit is the claim?".to_string(),
                criteria: vec![
                    "not stated".to_string(),
                    "implied".to_string(),
                    "stated".to_string(),
                ],
            },
        ),
    ])
}

fn valid_answers() -> Value {
    json!({
        "q0": { "noul": 0.9 },
        "q1": { "choice": "subject", "probabilities": { "author": 0.2, "subject": 0.8 } },
        "q2": { "score": 1.6, "probabilities": { "0": 0.1, "1": 0.2, "2": 0.7 } }
    })
}

#[test]
fn valid_decision_answers_parse() {
    let answers = parse_decision_answers(&questions(), &valid_answers()).unwrap();
    assert_eq!(answers["q0"].as_noul(), Some(0.9));
    let (choice, probs) = answers["q1"].as_choice().unwrap();
    assert_eq!(choice, "subject");
    assert!((probs["subject"] - 0.8).abs() < 1e-9);
    assert_eq!(answers["q2"].as_score(), Some(1.6));
}

#[test]
fn invalid_or_incomplete_decision_answers_are_rejected() {
    type Mutation = Box<dyn Fn(&mut Value)>;
    let cases: Vec<(&str, Mutation)> = vec![
        (
            "missing key",
            Box::new(|v: &mut Value| {
                v.as_object_mut().unwrap().remove("q1");
            }),
        ),
        (
            "noul above 1",
            Box::new(|v: &mut Value| v["q0"]["noul"] = json!(1.5)),
        ),
        (
            "noul below 0",
            Box::new(|v: &mut Value| v["q0"]["noul"] = json!(-0.1)),
        ),
        (
            "noul as string",
            Box::new(|v: &mut Value| v["q0"]["noul"] = json!("yes")),
        ),
        (
            "unknown choice",
            Box::new(|v: &mut Value| v["q1"]["choice"] = json!("editor")),
        ),
        (
            "choice missing",
            Box::new(|v: &mut Value| {
                v["q1"].as_object_mut().unwrap().remove("choice");
            }),
        ),
        (
            "unknown probability key",
            Box::new(|v: &mut Value| {
                v["q1"]["probabilities"] = json!({ "author": 0.2, "editor": 0.8 })
            }),
        ),
        (
            "probabilities not summing to 1",
            Box::new(|v: &mut Value| {
                v["q1"]["probabilities"] = json!({ "author": 0.9, "subject": 0.9 })
            }),
        ),
        (
            "confidence out of range",
            Box::new(|v: &mut Value| v["q1"]["confidence"] = json!(3)),
        ),
        (
            "score above scale",
            Box::new(|v: &mut Value| v["q2"]["score"] = json!(3)),
        ),
        (
            "score below scale",
            Box::new(|v: &mut Value| v["q2"]["score"] = json!(-1)),
        ),
        (
            "score missing",
            Box::new(|v: &mut Value| {
                v["q2"].as_object_mut().unwrap().remove("score");
            }),
        ),
        (
            "answer not an object",
            Box::new(|v: &mut Value| v["q0"] = json!(0.9)),
        ),
    ];
    for (name, mutate) in cases {
        let mut v = valid_answers();
        mutate(&mut v);
        assert!(
            parse_decision_answers(&questions(), &v).is_err(),
            "{name} should be rejected"
        );
    }
    assert!(parse_decision_answers(&questions(), &json!([1, 2])).is_err());
}

/// A System One reply in Ollama's shape: typed answers plus usage.
fn systemone_reply(model: &str, answers: Value) -> Value {
    json!({
        "model": model,
        "answers": answers,
        "usage": { "input_tokens": 174, "output_tokens": 1 }
    })
}

fn typed_answers() -> Value {
    let mut answers = valid_answers();
    answers["q0"]["type"] = json!("noul");
    answers["q1"]["type"] = json!("choice");
    answers["q1"]["confidence"] = json!(0.6);
    answers["q2"]["type"] = json!("score");
    answers["q2"]["legend"] = json!({ "0": "not stated", "1": "implied", "2": "stated" });
    answers
}

fn decision_config(base: &str) -> ProviderEntry {
    ProviderEntry {
        decision_model: Some("local-judge".to_string()),
        ..config(base)
    }
}

#[tokio::test]
async fn decide_structured_calls_system_one_with_the_decisions_api_shape() {
    let (base, seen, server) = fake_ollama(|body: &Value| {
        (
            StatusCode::OK,
            systemone_reply(body["model"].as_str().unwrap(), typed_answers()),
        )
    })
    .await;
    let provider = OllamaProvider::new(decision_config(&base)).unwrap();
    assert_eq!(provider.decision_model().as_deref(), Some("local-judge"));

    let resp = provider
        .decide_structured(StructuredDecisionRequest {
            model: "local-judge".to_string(),
            state: "Ada Lovelace worked with Charles Babbage.".to_string(),
            questions: questions(),
        })
        .await
        .unwrap();
    assert_eq!(resp.model_used, "local-judge");
    assert_eq!(resp.answers.len(), 3);
    assert_eq!(resp.answers["q0"].as_noul(), Some(0.9));
    assert!(matches!(
        resp.answers["q1"],
        StructuredDecisionAnswer::Choice { confidence: Some(c), .. } if (c - 0.6).abs() < 1e-9
    ));
    assert_eq!(resp.answers["q2"].as_score(), Some(1.6));
    assert_eq!(resp.prompt_tokens, 174);
    assert_eq!(resp.completion_tokens, 1);

    let body = seen.lock().unwrap()[0].clone();
    assert_eq!(body["_path"], "/v1/systemone");
    assert_eq!(body["model"], "local-judge");
    assert_eq!(body["state"], "Ada Lovelace worked with Charles Babbage.");
    assert_eq!(
        body["questions"],
        serde_json::to_value(questions()).unwrap()
    );
    assert_eq!(body["questions"]["q0"]["type"], "noul");
    assert_eq!(body["questions"]["q2"]["criteria"][2], "stated");
    server.abort();
}

#[tokio::test]
async fn decide_structured_rejects_an_invalid_reply() {
    for answers in [
        json!({ "q0": { "type": "noul", "noul": 7 } }),
        {
            let mut a = typed_answers();
            a["q1"]["choice"] = json!("editor");
            a
        },
        json!(null),
    ] {
        let (base, _seen, server) = fake_ollama(move |body: &Value| {
            (
                StatusCode::OK,
                systemone_reply(body["model"].as_str().unwrap(), answers.clone()),
            )
        })
        .await;
        let provider = OllamaProvider::new(decision_config(&base)).unwrap();
        let err = provider
            .decide_structured(StructuredDecisionRequest {
                model: "local-judge".to_string(),
                state: "text".to_string(),
                questions: questions(),
            })
            .await
            .unwrap_err()
            .to_string();
        assert!(err.contains("invalid answer"), "{err}");
        server.abort();
    }
}

#[tokio::test]
async fn a_missing_decision_model_says_how_to_pull_it() {
    let (base, _seen, server) = fake_ollama(|_: &Value| {
        (
            StatusCode::NOT_FOUND,
            json!({ "error": "model 'local-judge' not found" }),
        )
    })
    .await;
    let provider = OllamaProvider::new(decision_config(&base)).unwrap();
    let err = provider
        .decide_structured(StructuredDecisionRequest {
            model: "local-judge".to_string(),
            state: "text".to_string(),
            questions: questions(),
        })
        .await
        .unwrap_err()
        .to_string();
    assert!(err.contains("ollama pull local-judge"), "{err}");
    server.abort();
}

#[tokio::test]
async fn without_a_decision_model_there_is_no_decision_path() {
    let (base, seen, server) = fake_ollama(ok_reply("{}")).await;
    let provider = OllamaProvider::new(config(&base)).unwrap();
    assert_eq!(provider.decision_model(), None);
    let err = provider
        .decide_structured(StructuredDecisionRequest {
            model: "typesafe/jev-1.14".to_string(),
            state: "text".to_string(),
            questions: questions(),
        })
        .await
        .unwrap_err()
        .to_string();
    assert!(err.contains("no local decision model"), "{err}");
    assert!(seen.lock().unwrap().is_empty());

    // An empty name is off, like leaving the key out.
    let cfg = ProviderEntry {
        decision_model: Some("  ".to_string()),
        ..config(&base)
    };
    assert_eq!(OllamaProvider::new(cfg).unwrap().decision_model(), None);
    server.abort();
}

// ---------------------------------------------------------------------------------------
// Engine: LLM-only path and no cloud fallback
// ---------------------------------------------------------------------------------------

/// An OpenRouter stand-in that counts every request it gets, on any path.
async fn counting_openrouter() -> (String, Arc<AtomicUsize>, tokio::task::JoinHandle<()>) {
    let hits = Arc::new(AtomicUsize::new(0));
    let h = hits.clone();
    let app = Router::new().fallback(move || {
        let h = h.clone();
        async move {
            h.fetch_add(1, Ordering::SeqCst);
            (
                StatusCode::OK,
                Json(json!({
                    "model": "cloud/model",
                    "choices": [{ "message": { "content": "{\"entities\":[],\"relations\":[]}" } }],
                    "usage": { "prompt_tokens": 1, "completion_tokens": 1 }
                })),
            )
        }
    });
    let (base, server) = serve(app).await;
    (format!("{base}/api/v1"), hits, server)
}

fn ollama_engine(ollama_base: &str, openrouter_base: &str) -> Arc<OntologyEngine> {
    let mut cfg = EngineConfig::default();
    cfg.provider.default_provider = "ollama".to_string();
    cfg.providers = vec![config(ollama_base)];
    cfg.provider.openrouter = OpenRouterConfig {
        base_url: openrouter_base.to_string(),
        api_key: Some("sk-or-test".to_string()),
        max_retries: 1,
        base_backoff_ms: 10,
        ..OpenRouterConfig::default()
    };
    Arc::new(OntologyEngine::new(cfg).unwrap())
}

const NOTE: &str = "Ada Lovelace worked with Charles Babbage on the Analytical Engine in London.";

#[tokio::test]
async fn ollama_runs_llm_only_without_a_decision_model_and_never_touches_the_cloud() {
    let (cloud, cloud_hits, cloud_server) = counting_openrouter().await;
    let (base, seen, server) = fake_ollama(ok_reply(r#"{"entities":[],"relations":[]}"#)).await;
    let engine = ollama_engine(&base, &cloud);

    // Whatever the strategy makes of the empty replies, it must have asked Ollama only,
    // and never with a decision schema.
    let _ = engine
        .extract_sync(
            NOTE.as_bytes(),
            "note.txt".to_string(),
            Some("text/plain".to_string()),
            ExtractionOptions::default(),
        )
        .await;
    let seen = seen.lock().unwrap();
    assert!(!seen.is_empty(), "the default provider should be ollama");
    assert!(seen.iter().all(|b| b["_path"] == "/api/chat"));
    assert_eq!(cloud_hits.load(Ordering::SeqCst), 0);
    server.abort();
    cloud_server.abort();
}

#[tokio::test]
async fn a_failing_local_server_does_not_fall_back_to_the_cloud() {
    let (cloud, cloud_hits, cloud_server) = counting_openrouter().await;
    let (base, seen, server) =
        fake_ollama(|_: &Value| (StatusCode::SERVICE_UNAVAILABLE, json!({ "error": "busy" })))
            .await;
    let engine = ollama_engine(&base, &cloud);
    let _ = engine
        .extract_sync(
            NOTE.as_bytes(),
            "note.txt".to_string(),
            Some("text/plain".to_string()),
            ExtractionOptions::default(),
        )
        .await;
    assert!(!seen.lock().unwrap().is_empty());
    assert_eq!(cloud_hits.load(Ordering::SeqCst), 0);
    server.abort();

    // Nothing listening at all: still no cloud call.
    let engine = ollama_engine(&dead_base().await, &cloud);
    let _ = engine
        .extract_sync(
            NOTE.as_bytes(),
            "note.txt".to_string(),
            Some("text/plain".to_string()),
            ExtractionOptions::default(),
        )
        .await;
    assert_eq!(cloud_hits.load(Ordering::SeqCst), 0);
    cloud_server.abort();
}

/// Built-in strategies name OpenRouter models (`google/gemini-2.5-flash-lite`,
/// `google/gemini-3-flash-preview`, `typesafe/jev-1.14`). Against a real Ollama those are
/// 404s, so every one must reach the server as a configured model.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn every_strategy_asks_only_for_configured_models() {
    let (cloud, cloud_hits, cloud_server) = counting_openrouter().await;
    let (base, seen, server) = fake_ollama(|body: &Value| {
        if body.get("state").is_some() {
            (
                StatusCode::BAD_REQUEST,
                json!({ "error": "no decisions here" }),
            )
        } else {
            let model = body["model"].as_str().unwrap_or("").to_string();
            (
                StatusCode::OK,
                chat_reply(&model, r#"{"entities":[],"relations":[]}"#),
            )
        }
    })
    .await;
    let mut cfg = EngineConfig::default();
    cfg.provider.default_provider = "ollama".to_string();
    cfg.provider.openrouter = OpenRouterConfig {
        base_url: cloud,
        api_key: Some("sk-or-test".to_string()),
        max_retries: 1,
        base_backoff_ms: 10,
        ..OpenRouterConfig::default()
    };
    cfg.providers = vec![ProviderEntry {
        decision_model: Some("local-judge".to_string()),
        ..config(&base)
    }];
    let engine = Arc::new(OntologyEngine::new(cfg).unwrap());
    let strategies = engine.strategies.read().unwrap().names();
    assert!(strategies.len() >= 10, "{strategies:?}");

    let schema: ontology_engine::schema::OntologySchema = serde_json::from_value(json!({
        "entity_types": [
            {"name": "Person", "properties": {"name": {"type": "string"}}},
            {"name": "Place", "properties": {"name": {"type": "string"}}}
        ],
        "relation_types": [{"name": "WORKED_IN", "source": "Person", "target": "Place"}]
    }))
    .unwrap();
    for strategy in &strategies {
        for (pin_models, with_schema, model) in [
            (false, false, None),
            (false, true, None),
            (false, false, Some("google/gemini-3-flash-preview")),
        ] {
            let options = ExtractionOptions {
                extraction_strategy: strategy.clone(),
                pin_models,
                ontology_schema: with_schema.then(|| schema.clone()),
                provider: Some(ProviderOptions {
                    name: Some("ollama".to_string()),
                    model: model.map(str::to_string),
                }),
                ..ExtractionOptions::default()
            };
            // The empty replies may make a strategy fail or return nothing; what is
            // checked is which models it asked for.
            let _ = engine
                .extract_sync(
                    NOTE.as_bytes(),
                    "note.txt".to_string(),
                    Some("text/plain".to_string()),
                    options,
                )
                .await;
        }
    }

    let seen = seen.lock().unwrap();
    let chat_models: BTreeSet<String> = seen
        .iter()
        .filter(|b| b["_path"] == "/api/chat")
        .map(|b| b["model"].as_str().unwrap_or("").to_string())
        .collect();
    let decision_models: BTreeSet<String> = seen
        .iter()
        .filter(|b| b["_path"] == "/v1/systemone")
        .map(|b| b["model"].as_str().unwrap_or("").to_string())
        .collect();
    assert!(!chat_models.is_empty(), "no strategy called the server");
    assert!(
        chat_models.is_subset(&BTreeSet::from([
            "local-text".to_string(),
            "local-vision".to_string()
        ])),
        "models other than the configured ones were requested: {chat_models:?}"
    );
    assert!(
        decision_models.is_subset(&BTreeSet::from(["local-judge".to_string()])),
        "decision models other than the configured one were requested: {decision_models:?}"
    );
    assert_eq!(cloud_hits.load(Ordering::SeqCst), 0);
    server.abort();
    cloud_server.abort();
}

#[tokio::test]
async fn builtin_cloud_model_ids_become_the_configured_model() {
    let (base, seen, server) = fake_ollama(ok_reply("ok")).await;
    let provider = OllamaProvider::new(ProviderEntry {
        decision_model: Some("local-judge".to_string()),
        ..config(&base)
    })
    .unwrap();
    for cloud_id in [
        "google/gemini-3-flash-preview",
        "google/gemini-2.5-flash-lite",
    ] {
        let mut request = text_request();
        request.model_override = Some(cloud_id.to_string());
        provider.complete(request).await.unwrap();
    }
    // A model the user names that is not a built-in cloud id is passed through.
    let mut request = text_request();
    request.model_override = Some("my-own:7b".to_string());
    provider.complete(request).await.unwrap();
    let models: Vec<String> = seen
        .lock()
        .unwrap()
        .iter()
        .map(|b| b["model"].as_str().unwrap().to_string())
        .collect();
    assert_eq!(models, ["local-text", "local-text", "my-own:7b"]);
    // Capabilities follow the swapped model: a cloud id is the vision model for images.
    assert!(provider.capabilities(Some("local-vision")).vision);
    assert!(!provider.capabilities(Some("local-text")).vision);
    server.abort();
}

// ---------------------------------------------------------------------------------------
// Upstream error text, redirects, base_url normalization, pinned runs
// ---------------------------------------------------------------------------------------

/// What a gateway or model server might quote back from the document.
const SECRET: &str = "CONFIDENTIAL: Ada's salary is 4200";

/// Every log line of this test binary. One global subscriber, because a thread-local
/// default misses events whose callsite another test thread registered first.
#[derive(Clone, Default)]
struct Logs(Arc<Mutex<Vec<u8>>>);

impl std::io::Write for Logs {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.0.lock().unwrap().extend_from_slice(buf);
        Ok(buf.len())
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

impl Logs {
    fn global() -> &'static Logs {
        static LOGS: std::sync::OnceLock<Logs> = std::sync::OnceLock::new();
        LOGS.get_or_init(|| {
            let logs = Logs::default();
            let sink = logs.clone();
            let subscriber = tracing_subscriber::fmt()
                .with_max_level(tracing::Level::DEBUG)
                .with_ansi(false)
                .with_writer(move || sink.clone())
                .finish();
            tracing::subscriber::set_global_default(subscriber)
                .expect("no other test sets a global subscriber");
            logs
        })
    }

    fn text(&self) -> String {
        String::from_utf8_lossy(&self.0.lock().unwrap()).into_owned()
    }
}

#[tokio::test]
async fn upstream_error_text_reaches_neither_the_caller_nor_the_log() {
    let logs = Logs::global();
    let cases: Vec<(StatusCode, Value, &str)> = vec![
        (
            StatusCode::INTERNAL_SERVER_ERROR,
            json!({ "error": SECRET }),
            "HTTP 500",
        ),
        (
            StatusCode::TOO_MANY_REQUESTS,
            json!({ "error": SECRET }),
            "HTTP 429",
        ),
        (
            StatusCode::BAD_REQUEST,
            json!({ "error": SECRET }),
            "HTTP 400",
        ),
        (
            StatusCode::NOT_FOUND,
            json!({ "error": SECRET }),
            "ollama pull local-text",
        ),
        // Not JSON at all, as a proxy's HTML error page.
        (
            StatusCode::BAD_GATEWAY,
            json!(format!("<html>{SECRET}</html>")),
            "HTTP 502",
        ),
        // A 200 that carries an error.
        (StatusCode::OK, json!({ "error": SECRET }), "HTTP 200"),
    ];
    for (status, body, expected) in cases {
        let (base, _seen, server) = fake_ollama(move |_: &Value| (status, body.clone())).await;
        let provider = OllamaProvider::new(config(&base)).unwrap();
        let err = provider
            .complete(text_request())
            .await
            .unwrap_err()
            .to_string();
        assert!(err.contains(expected), "{status}: {err}");
        assert!(
            !err.contains("CONFIDENTIAL") && !err.contains("4200"),
            "{status}: {err}"
        );
        server.abort();
    }

    // Model listing (`doctor`) names the status only, too.
    let app = Router::new().route(
        "/api/tags",
        get(|| async {
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(json!({ "error": SECRET })),
            )
        }),
    );
    let (base, server) = serve(app).await;
    let err = ontology_engine::provider::ollama::list_models(&base, None, Duration::from_secs(5))
        .await
        .unwrap_err()
        .to_string();
    assert!(err.contains("HTTP 500"), "{err}");
    assert!(!err.contains("CONFIDENTIAL"), "{err}");
    server.abort();

    let log = logs.text();
    assert!(
        log.contains("Ollama call failed"),
        "nothing was logged: {log}"
    );
    assert!(log.contains("retryable Ollama error"), "{log}");
    assert!(
        !log.contains("CONFIDENTIAL") && !log.contains("4200"),
        "{log}"
    );
}

#[tokio::test]
async fn invalid_decision_answers_do_not_quote_the_model() {
    let logs = Logs::global();
    for answers in [
        json!({
            "q0": { "noul": 0.9 },
            "q1": { "choice": SECRET },
            "q2": { "score": 2.0 }
        }),
        json!({
            "q0": { "noul": 0.9 },
            "q1": { "choice": "subject", "probabilities": { SECRET: 1.0 } },
            "q2": { "score": 2.0 }
        }),
    ] {
        let err = parse_decision_answers(&questions(), &answers).unwrap_err();
        assert!(err.contains("q1"), "{err}");
        assert!(!err.contains("CONFIDENTIAL"), "{err}");

        let reply = systemone_reply("local-judge", answers.clone());
        let (base, _seen, server) =
            fake_ollama(move |_: &Value| (StatusCode::OK, reply.clone())).await;
        let provider = OllamaProvider::new(decision_config(&base)).unwrap();
        let err = provider
            .decide_structured(StructuredDecisionRequest {
                model: "local-judge".to_string(),
                state: "text".to_string(),
                questions: questions(),
            })
            .await
            .unwrap_err()
            .to_string();
        assert!(err.contains("invalid answer"), "{err}");
        assert!(!err.contains("CONFIDENTIAL"), "{err}");
        server.abort();
    }
    assert!(!logs.text().contains("CONFIDENTIAL"), "{}", logs.text());
}

#[tokio::test]
async fn redirects_are_not_followed() {
    let elsewhere_hits = Arc::new(AtomicUsize::new(0));
    let hits = elsewhere_hits.clone();
    let elsewhere = Router::new().fallback(move || {
        let hits = hits.clone();
        async move {
            hits.fetch_add(1, Ordering::SeqCst);
            Json(chat_reply("local-text", "ok"))
        }
    });
    let (elsewhere_base, elsewhere_server) = serve(elsewhere).await;
    let target = format!("{elsewhere_base}/api/chat");
    let tags_target = format!("{elsewhere_base}/api/tags");
    let app = Router::new()
        .route(
            "/api/chat",
            post(move || {
                let target = target.clone();
                async move { axum::response::Redirect::temporary(&target) }
            }),
        )
        .route(
            "/api/tags",
            get(move || {
                let target = tags_target.clone();
                async move { axum::response::Redirect::temporary(&target) }
            }),
        );
    let (base, server) = serve(app).await;

    let provider = OllamaProvider::new(config(&base)).unwrap();
    let err = provider
        .complete(text_request())
        .await
        .unwrap_err()
        .to_string();
    assert!(err.contains("redirect"), "{err}");
    let err = ontology_engine::provider::ollama::list_models(&base, None, Duration::from_secs(5))
        .await
        .unwrap_err()
        .to_string();
    assert!(err.contains("redirect"), "{err}");
    assert_eq!(
        elsewhere_hits.load(Ordering::SeqCst),
        0,
        "a request left the configured server"
    );
    server.abort();
    elsewhere_server.abort();
}

#[tokio::test]
async fn base_url_is_normalized_once_for_requests_cache_key_and_doctor() {
    let (base, seen, server) = fake_ollama(ok_reply("ok")).await;
    let messy = format!("  {base}/ \n");
    let entry = ProviderEntry {
        base_url: messy.clone(),
        ..config(&base)
    };
    entry.validate().unwrap();
    assert_eq!(entry.server_url(), base);

    let provider = OllamaProvider::new(entry.clone()).unwrap();
    assert_eq!(provider.endpoint().as_deref(), Some(base.as_str()));
    provider.complete(text_request()).await.unwrap();
    assert_eq!(seen.lock().unwrap().len(), 1);
    server.abort();

    // `doctor` lists the models of the same address.
    let app = Router::new().route(
        "/api/tags",
        get(|| async { Json(json!({ "models": [{ "name": "local-text:latest" }] })) }),
    );
    let (tags_base, tags_server) = serve(app).await;
    let cfg = EngineConfig {
        providers: vec![ProviderEntry {
            base_url: format!("{tags_base}/  "),
            ..config(&tags_base)
        }],
        ..EngineConfig::default()
    };
    let checks = ontology_engine::cli::provider_checks(&cfg).await;
    assert!(checks[0].ok, "{}", checks[0].detail);
    assert!(
        checks[0].detail.contains(&format!("at {tags_base}:")),
        "{}",
        checks[0].detail
    );
    tags_server.abort();

    // A value that is no URL once trimmed is still rejected.
    for bad in ["http://", "  https:// /", "http://exa mple.com"] {
        let entry = ProviderEntry {
            base_url: bad.to_string(),
            ..config(&base)
        };
        assert!(entry.validate().is_err(), "{bad:?} was accepted");
    }
}

#[tokio::test]
async fn pin_models_is_rejected_with_the_native_provider() {
    let (cloud, cloud_hits, cloud_server) = counting_openrouter().await;
    let (base, seen, server) = fake_ollama(ok_reply(r#"{"entities":[],"relations":[]}"#)).await;
    let engine = ollama_engine(&base, &cloud);
    // Picked by name or as the default provider: both refuse a pinned run.
    for provider in [
        Some(ProviderOptions {
            name: Some("ollama".to_string()),
            model: None,
        }),
        None,
    ] {
        let err = engine
            .extract_sync(
                NOTE.as_bytes(),
                "note.txt".to_string(),
                Some("text/plain".to_string()),
                ExtractionOptions {
                    pin_models: true,
                    provider,
                    ..ExtractionOptions::default()
                },
            )
            .await
            .unwrap_err()
            .to_string();
        assert!(err.contains("pin_models"), "{err}");
        assert!(err.contains("google/gemini-3-flash-preview"), "{err}");
    }
    assert!(
        seen.lock().unwrap().is_empty(),
        "a pinned run reached Ollama"
    );
    assert_eq!(cloud_hits.load(Ordering::SeqCst), 0);
    server.abort();
    cloud_server.abort();
}
