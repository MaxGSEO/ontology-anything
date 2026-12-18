//! The server reads tables and nested documents without a model, `offline` is a provider
//! picked by name like any other, and the result cache never answers with another
//! upload's name or type. No API key and no network: every server binds port 0 or runs
//! in process.
use axum::body::Body;
use axum::http::{Request, StatusCode};
use http_body_util::BodyExt;
use serde_json::{json, Value};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Duration;
use tower::ServiceExt;

mod columnar_fixtures;

use ontology_engine::api::grpc::pb::ontology_service_client::OntologyServiceClient;
use ontology_engine::api::grpc::pb::submit_job_chunk::Payload;
use ontology_engine::api::grpc::pb::{
    ExtractOntologyRequest, JobIdRequest, JobMetadata, SubmitJobChunk,
};
use ontology_engine::api::grpc::GrpcOntologyService;
use ontology_engine::api::http;
use ontology_engine::api::OntologyEngine;
use ontology_engine::config::{EngineConfig, VaultContext};
use ontology_engine::provider::mock::MockModelProvider;
use ontology_engine::schema::contradictions::SchemaContradiction;
use ontology_engine::schema::property_rules::PropertyRuleAdded;
use ontology_engine::schema::{
    AomOnConflict, EntityTypingOptions, ExecutionMode, ExtractionOptions, KnownEntity,
    OntologySchema, OutputFormat, ProviderOptions, SchemaLineage, SchemaMode, VerificationLevel,
    VerificationPolicy,
};

const CSV: &[u8] = b"name,organization\nAlice,Acme\nBob,Globex\n";
const NESTED_JSON: &[u8] =
    br#"{"company": {"name": "Acme", "founded": 1999, "people": [{"name": "Alice", "role": "CEO"}, {"name": "Bob", "role": "CTO"}]}}"#;
const PROSE: &[u8] = "김철수 CTO가 Acme에서 일합니다.".as_bytes();

fn multipart(filename: &str, content_type: &str, data: &[u8], options: &Value) -> Vec<u8> {
    let b = "OA242BOUNDARY";
    let mut body = Vec::new();
    body.extend_from_slice(
        format!(
            "--{b}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"{filename}\"\r\n\
             Content-Type: {content_type}\r\n\r\n"
        )
        .as_bytes(),
    );
    body.extend_from_slice(data);
    body.extend_from_slice(
        format!(
            "\r\n--{b}\r\nContent-Disposition: form-data; name=\"options\"\r\n\
             Content-Type: application/json\r\n\r\n{options}\r\n--{b}--\r\n"
        )
        .as_bytes(),
    );
    body
}

async fn post(
    app: &axum::Router,
    uri: &str,
    filename: &str,
    content_type: &str,
    data: &[u8],
    options: Value,
) -> (StatusCode, Value) {
    let req = Request::builder()
        .method("POST")
        .uri(uri)
        .header(
            "content-type",
            "multipart/form-data; boundary=OA242BOUNDARY",
        )
        .body(Body::from(multipart(
            filename,
            content_type,
            data,
            &options,
        )))
        .unwrap();
    let resp = app.clone().oneshot(req).await.unwrap();
    let status = resp.status();
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    let v = serde_json::from_slice(&bytes)
        .unwrap_or_else(|_| Value::String(String::from_utf8_lossy(&bytes).into_owned()));
    (status, v)
}

async fn extract(
    app: &axum::Router,
    filename: &str,
    content_type: &str,
    data: &[u8],
    options: Value,
) -> Value {
    let (status, v) = post(
        app,
        "/v1/ontology/extract",
        filename,
        content_type,
        data,
        options,
    )
    .await;
    assert_eq!(status, StatusCode::OK, "extract failed: {v}");
    v
}

async fn get(app: &axum::Router, uri: &str) -> (StatusCode, Value) {
    let resp = app
        .clone()
        .oneshot(Request::builder().uri(uri).body(Body::empty()).unwrap())
        .await
        .unwrap();
    let status = resp.status();
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    (
        status,
        serde_json::from_slice(&bytes).unwrap_or(Value::Null),
    )
}

/// An engine whose default provider is a mock that counts its calls.
fn engine_with_mock() -> (Arc<OntologyEngine>, Arc<AtomicUsize>) {
    let engine = Arc::new(OntologyEngine::new(EngineConfig::default()).unwrap());
    let mock = MockModelProvider::new("mock");
    let calls = mock.call_counter();
    engine.register_provider(Arc::new(mock), true);
    (engine, calls)
}

fn entities(v: &Value) -> &Vec<Value> {
    v["entities"].as_array().expect("entities array")
}

/// Every entity cites at least one source with a `line`.
fn assert_line_provenance(v: &Value) {
    let ents = entities(v);
    assert!(!ents.is_empty(), "no entities: {v}");
    for e in ents {
        let lines = e["provenance"]
            .as_array()
            .map(|ps| ps.iter().any(|p| p.to_string().contains("\"line\"")))
            .unwrap_or(false);
        assert!(lines, "entity without a line source: {e}");
    }
}

fn assert_deterministic(v: &Value) {
    let meta = &v["meta"];
    assert_eq!(meta["ai_calls"], 0, "meta: {meta}");
    assert_eq!(meta["route"], "deterministic", "meta: {meta}");
}

#[tokio::test]
async fn offline_provider_over_http_reads_a_csv_without_a_model() {
    let (engine, calls) = engine_with_mock();
    let app = http::router(engine);
    let v = extract(
        &app,
        "a.csv",
        "text/csv",
        CSV,
        json!({"provider": {"name": "offline"}}),
    )
    .await;
    assert_deterministic(&v);
    assert_eq!(v["meta"]["provider"], "offline");
    assert_line_provenance(&v);
    let text = v.to_string();
    assert!(
        text.contains("Globex") && text.contains("organization"),
        "{v}"
    );
    assert_eq!(calls.load(Ordering::SeqCst), 0);
}

#[tokio::test]
async fn offline_provider_over_grpc_matches_http() {
    let (engine, calls) = engine_with_mock();
    let app = http::router(engine.clone());
    let over_http = extract(
        &app,
        "a.csv",
        "text/csv",
        CSV,
        json!({"provider": {"name": "offline"}, "schema_mode": "auto"}),
    )
    .await;

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let incoming = tokio_stream::wrappers::TcpListenerStream::new(listener);
    let svc = GrpcOntologyService::new(engine).into_server();
    let server = tokio::spawn(async move {
        tonic::transport::Server::builder()
            .add_service(svc)
            .serve_with_incoming(incoming)
            .await
            .unwrap();
    });
    let mut client = OntologyServiceClient::connect(format!("http://{addr}"))
        .await
        .unwrap();

    // A different name than the HTTP upload, so this is no cache hit.
    let resp = client
        .extract_ontology(ExtractOntologyRequest {
            data: CSV.to_vec(),
            filename: "grpc.csv".into(),
            content_type: "text/csv".into(),
            options_json: json!({"provider": {"name": "offline"}}).to_string(),
            encoding: String::new(),
        })
        .await
        .expect("ExtractOntology with provider offline")
        .into_inner();
    assert_eq!(resp.provider, "offline");
    assert!(!resp.cache_hit);
    let over_grpc: Value = serde_json::from_str(&resp.result_json).unwrap();
    assert_deterministic(&over_grpc);
    assert_line_provenance(&over_grpc);
    assert_eq!(entities(&over_grpc).len(), entities(&over_http).len());

    // SubmitExtractionJob takes the provider the same way.
    let chunks = vec![
        SubmitJobChunk {
            payload: Some(Payload::Metadata(JobMetadata {
                filename: "job.csv".into(),
                content_type: "text/csv".into(),
                options_json: json!({"provider": {"name": "offline"}}).to_string(),
                encoding: String::new(),
            })),
        },
        SubmitJobChunk {
            payload: Some(Payload::ChunkData(CSV.to_vec())),
        },
    ];
    let job = client
        .submit_extraction_job(tokio_stream::iter(chunks))
        .await
        .expect("SubmitExtractionJob with provider offline")
        .into_inner();
    let mut done = false;
    for _ in 0..200 {
        let st = client
            .get_job_status(JobIdRequest {
                job_id: job.job_id.clone(),
            })
            .await
            .unwrap()
            .into_inner();
        assert_ne!(st.status, "failed", "job failed: {}", st.error);
        if st.status == "completed" {
            done = true;
            break;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    assert!(done, "gRPC job did not complete");
    let res = client
        .get_job_result(JobIdRequest { job_id: job.job_id })
        .await
        .unwrap()
        .into_inner();
    assert_eq!(res.provider, "offline");
    let job_val: Value = serde_json::from_str(&res.result_json).unwrap();
    assert_deterministic(&job_val);
    assert_eq!(entities(&job_val).len(), entities(&over_http).len());
    assert_eq!(calls.load(Ordering::SeqCst), 0);
    server.abort();
}

#[tokio::test]
async fn offline_as_default_provider_serves_sync_and_async_jobs() {
    let mut config = EngineConfig::default();
    config.provider.default_provider = "offline".into();
    let engine = Arc::new(OntologyEngine::new(config).unwrap());
    let app = http::router(engine);

    let (status, ready) = get(&app, "/readyz").await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(ready["default_provider"], "offline");

    let v = extract(&app, "a.csv", "text/csv", CSV, json!({})).await;
    assert_eq!(v["meta"]["provider"], "offline");
    assert_deterministic(&v);

    let (status, job) = post(
        &app,
        "/v1/ontology/jobs",
        "a.csv",
        "text/csv",
        CSV,
        json!({}),
    )
    .await;
    assert_eq!(status, StatusCode::ACCEPTED, "{job}");
    let id = job["job_id"].as_str().unwrap().to_string();
    let mut done = false;
    for _ in 0..200 {
        let (_, st) = get(&app, &format!("/v1/ontology/jobs/{id}")).await;
        assert_ne!(st["status"], "failed", "{st}");
        if st["status"] == "completed" {
            done = true;
            break;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    assert!(done, "async job did not complete");
    let (status, res) = get(&app, &format!("/v1/ontology/jobs/{id}/result")).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(res["meta"]["provider"], "offline");
    assert_deterministic(&res);
}

#[tokio::test]
async fn deterministic_first_tables_and_nested_json_never_call_the_model() {
    let (engine, calls) = engine_with_mock();
    let app = http::router(engine);

    let csv = extract(&app, "a.csv", "text/csv", CSV, json!({})).await;
    assert_deterministic(&csv);
    assert_line_provenance(&csv);
    assert_eq!(calls.load(Ordering::SeqCst), 0, "a CSV reached the model");

    let nested = extract(&app, "org.json", "application/json", NESTED_JSON, json!({})).await;
    assert_deterministic(&nested);
    assert!(nested.to_string().contains("Alice"), "{nested}");
    assert_eq!(
        calls.load(Ordering::SeqCst),
        0,
        "nested JSON reached the model"
    );
}

#[tokio::test]
async fn deterministic_first_reads_columnar_files_without_a_model() {
    let (engine, calls) = engine_with_mock();
    let app = http::router(engine);
    let batch = columnar_fixtures::orders_batch(columnar_fixtures::ORDERS);
    for (name, ct, data) in [
        (
            "orders.parquet",
            "application/vnd.apache.parquet",
            columnar_fixtures::parquet(std::slice::from_ref(&batch), 10),
        ),
        (
            "orders.avro",
            "application/vnd.apache.avro",
            columnar_fixtures::avro_orders("deflate"),
        ),
        (
            "orders.arrows",
            "application/vnd.apache.arrow.stream",
            columnar_fixtures::arrow_stream(std::slice::from_ref(&batch)),
        ),
        (
            "orders.feather",
            "application/octet-stream",
            columnar_fixtures::arrow_file(std::slice::from_ref(&batch)),
        ),
    ] {
        let v = extract(&app, name, ct, &data, json!({})).await;
        assert_deterministic(&v);
        assert_line_provenance(&v);
        assert!(v.to_string().contains("Alice Kim"), "{name}: {v}");
    }
    assert_eq!(
        calls.load(Ordering::SeqCst),
        0,
        "a columnar file reached the model"
    );
}

#[tokio::test]
async fn deterministic_first_read_tables_with_model_sends_the_table_to_the_model() {
    let (engine, calls) = engine_with_mock();
    let app = http::router(engine);
    let first = extract(&app, "a.csv", "text/csv", CSV, json!({})).await;
    assert_eq!(calls.load(Ordering::SeqCst), 0);

    let v = extract(
        &app,
        "a.csv",
        "text/csv",
        CSV,
        json!({"read_tables_with_model": true}),
    )
    .await;
    assert!(
        calls.load(Ordering::SeqCst) > 0,
        "read_tables_with_model did not call the model"
    );
    // The opt-in is keyed: the model's read is not the cached deterministic one.
    assert_eq!(first["meta"]["cache_hit"], false);
    assert_eq!(v["meta"]["cache_hit"], false);
    assert_eq!(v["meta"]["provider"], "mock");
}

#[tokio::test]
async fn deterministic_first_leaves_prose_to_the_model() {
    let (engine, calls) = engine_with_mock();
    let app = http::router(engine);
    let v = extract(&app, "note.txt", "text/plain", PROSE, json!({})).await;
    assert!(
        calls.load(Ordering::SeqCst) > 0,
        "prose did not reach the model"
    );
    assert_eq!(v["meta"]["provider"], "mock");
}

#[tokio::test]
async fn cache_never_answers_with_another_upload_name() {
    let engine = Arc::new(OntologyEngine::new(EngineConfig::default()).unwrap());
    let app = http::router(engine);
    let opts = json!({"provider": {"name": "offline"}, "output_format": "auto_ontology_mcp"});

    let alpha = extract(&app, "alpha.csv", "text/csv", CSV, opts.clone()).await;
    assert_eq!(alpha["source"]["title"], "alpha.csv", "{alpha}");
    let beta = extract(&app, "beta.csv", "text/csv", CSV, opts.clone()).await;
    assert_eq!(beta["source"]["title"], "beta.csv", "{beta}");
    assert_eq!(beta["meta"]["cache_hit"], false);

    let again = extract(&app, "beta.csv", "text/csv", CSV, opts.clone()).await;
    assert_eq!(again["meta"]["cache_hit"], true);
    assert_eq!(again["source"]["title"], "beta.csv");

    // Another option is another key.
    let mut other = opts.clone();
    other["source_tags"] = json!({"kind": "crm"});
    let tagged = extract(&app, "beta.csv", "text/csv", CSV, other).await;
    assert_eq!(tagged["meta"]["cache_hit"], false);
}

#[tokio::test]
async fn cache_keys_the_declared_and_detected_type() {
    let engine = Arc::new(OntologyEngine::new(EngineConfig::default()).unwrap());
    let app = http::router(engine);
    let tsv = b"name\torganization\nAlice\tAcme\nBob\tGlobex\n";
    let opts = json!({"provider": {"name": "offline"}});
    let as_tsv = extract(
        &app,
        "upload",
        "text/tab-separated-values",
        tsv,
        opts.clone(),
    )
    .await;
    assert_eq!(as_tsv["meta"]["cache_hit"], false);
    let (_, as_text) = post(
        &app,
        "/v1/ontology/extract",
        "upload",
        "text/plain",
        tsv,
        opts.clone(),
    )
    .await;
    assert_ne!(
        as_text["meta"]["cache_hit"], true,
        "text/plain was answered from the TSV's cache entry: {as_text}"
    );
    let again = extract(&app, "upload", "text/tab-separated-values", tsv, opts).await;
    assert_eq!(again["meta"]["cache_hit"], true);
}

/// Every option, set to something other than its default. The struct literal names every
/// field, so a new option fails to compile here until it is given a variant below.
fn every_option_changed() -> Vec<(&'static str, ExtractionOptions)> {
    let base = ExtractionOptions::for_request;
    let schema: OntologySchema = serde_json::from_value(json!({
        "entity_types": [{"name": "Person", "properties": {"name": {"type": "string"}}}]
    }))
    .unwrap();
    let known: KnownEntity =
        serde_json::from_value(json!({"type": "Organization", "name": "Acme"})).unwrap();
    let all = ExtractionOptions {
        schema_mode: SchemaMode::Strict,
        output_format: OutputFormat::JsonLd,
        extraction_strategy: "grounded_v2".into(),
        provider: Some(ProviderOptions {
            name: Some("offline".into()),
            model: Some("m".into()),
        }),
        ontology_schema: Some(schema.clone()),
        source_title: Some("t".into()),
        source_author: Some("a".into()),
        source_uri: Some("https://example.com/a".into()),
        pin_models: true,
        base_iri: Some("urn:x:".into()),
        known_entities: vec![known.clone()],
        verifier: "fuzzy".into(),
        source_tags: [("kind".to_string(), "crm".to_string())].into(),
        schema_warnings: vec!["w".into()],
        schema_derived_from: Some(SchemaLineage {
            tool: "auto-ontology-mcp".into(),
            report_sha256: None,
            sources: 3,
        }),
        schema_not_exported: Some(serde_json::json!({"not_carried": {"sub": 1}})),
        schema_contradictions: vec![SchemaContradiction {
            type_name: "Lead".into(),
            property: None,
            rules: vec![serde_json::json!({"kind": "required", "target": "Lead.age"})],
        }],
        property_rule_added: vec![PropertyRuleAdded {
            relations: vec!["authors".into(), "writes".into()],
            added: vec!["domain".into()],
        }],
        check_direction: true,
        execution_mode: Some(ExecutionMode::Fast),
        verification_level: Some(VerificationLevel::L2),
        verification_policy: Some(VerificationPolicy::Reject),
        prompt_version: Some("v2".into()),
        on_conflict: Some(AomOnConflict::Skip),
        create_missing_refs: Some(false),
        loss_report: true,
        current_only: true,
        no_location: true,
        reject_damaged: true,
        read_tables_with_model: true,
        vault_root: Some("/vault".into()),
        encoding: Some("windows-1251".into()),
        vault: Some(Arc::new(VaultContext {
            notes: None,
            path: Some("a.md".into()),
            original: true,
        })),
        entity_typing: Some(EntityTypingOptions {
            batch_size: Some(7),
        }),
        ir_out: None,
    };
    let ExtractionOptions {
        schema_mode,
        output_format,
        extraction_strategy,
        provider,
        ontology_schema,
        source_title,
        source_author,
        source_uri,
        pin_models,
        base_iri,
        known_entities,
        verifier,
        source_tags,
        schema_warnings,
        schema_derived_from,
        schema_not_exported,
        schema_contradictions,
        property_rule_added,
        check_direction,
        execution_mode,
        verification_level,
        verification_policy,
        prompt_version,
        on_conflict,
        create_missing_refs,
        loss_report,
        current_only,
        no_location,
        reject_damaged,
        read_tables_with_model,
        vault_root,
        encoding,
        vault,
        entity_typing,
        ir_out,
    } = all;
    macro_rules! one {
        ($field:ident) => {
            (stringify!($field), ExtractionOptions { $field, ..base() })
        };
    }
    vec![
        one!(schema_mode),
        one!(output_format),
        one!(extraction_strategy),
        one!(provider),
        one!(ontology_schema),
        one!(source_title),
        one!(source_author),
        one!(source_uri),
        one!(pin_models),
        one!(base_iri),
        one!(known_entities),
        one!(verifier),
        one!(source_tags),
        one!(schema_warnings),
        one!(schema_derived_from),
        one!(schema_not_exported),
        one!(schema_contradictions),
        one!(property_rule_added),
        one!(check_direction),
        one!(execution_mode),
        one!(verification_level),
        one!(verification_policy),
        one!(prompt_version),
        one!(on_conflict),
        one!(create_missing_refs),
        one!(loss_report),
        one!(current_only),
        one!(no_location),
        one!(reject_damaged),
        one!(read_tables_with_model),
        one!(vault_root),
        one!(encoding),
        one!(vault),
        one!(entity_typing),
        one!(ir_out),
    ]
}

#[test]
fn cache_digest_changes_with_every_option_that_reaches_the_output() {
    // Keyed by the engine from what they resolve to (schema hash, provider and model,
    // strategy, verifier, vault digest), or never part of the cached result.
    const KEYED_ELSEWHERE: [&str; 7] = [
        "extraction_strategy",
        "provider",
        "ontology_schema",
        "verifier",
        "loss_report",
        "vault",
        // Set only by `--merge` to recover passages. It is not serialized, and a run
        // that sets it does not read or write the result cache.
        "ir_out",
    ];
    let base = ExtractionOptions::for_request().cache_digest();
    assert_eq!(
        base,
        ExtractionOptions::for_request().cache_digest(),
        "digest is not stable"
    );
    let mut seen = std::collections::HashMap::new();
    for (field, opts) in every_option_changed() {
        let d = opts.cache_digest();
        if KEYED_ELSEWHERE.contains(&field) {
            assert_eq!(
                d, base,
                "{field} is keyed elsewhere; it should not move the digest"
            );
            continue;
        }
        assert_ne!(d, base, "option `{field}` does not change the cache key");
        if let Some(other) = seen.insert(d, field) {
            panic!("options `{other}` and `{field}` give the same cache key");
        }
    }
}

#[test]
fn cache_digest_ignores_map_order() {
    let a: ExtractionOptions = ExtractionOptions::parse(
        r#"{"source_tags": {"a": "1", "b": "2"}, "known_entities": [{"type": "Org", "name": "Acme", "aliases": ["A"]}]}"#,
    )
    .unwrap();
    let b: ExtractionOptions = ExtractionOptions::parse(
        r#"{"known_entities": [{"name": "Acme", "aliases": ["A"], "type": "Org"}], "source_tags": {"b": "2", "a": "1"}}"#,
    )
    .unwrap();
    assert_eq!(a.cache_digest(), b.cache_digest());
}
