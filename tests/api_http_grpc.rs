use axum::body::Body;
use axum::http::{Request, StatusCode};
use http_body_util::BodyExt;
use serde_json::{json, Value};
use std::sync::Arc;
use std::time::Duration;
use tokio_stream::StreamExt;
use tower::ServiceExt;

use ontology_engine::api::grpc::pb::ontology_service_client::OntologyServiceClient;
use ontology_engine::api::grpc::pb::submit_job_chunk::Payload;
use ontology_engine::api::grpc::pb::{
    ExtractOntologyRequest, JobIdRequest, JobMetadata, SubmitJobChunk,
};
use ontology_engine::api::grpc::GrpcOntologyService;
use ontology_engine::api::http;
use ontology_engine::api::OntologyEngine;
use ontology_engine::config::EngineConfig;
use ontology_engine::provider::mock::MockModelProvider;
use ontology_engine::provider::ProviderCapabilities;

fn build_multipart(
    boundary: &str,
    filename: &str,
    content_type: &str,
    file_bytes: &[u8],
    options_json: Option<&str>,
) -> Vec<u8> {
    let mut body = Vec::new();
    body.extend_from_slice(format!("--{boundary}\r\n").as_bytes());
    body.extend_from_slice(
        format!(
            "Content-Disposition: form-data; name=\"file\"; filename=\"{filename}\"\r\n\
             Content-Type: {content_type}\r\n\r\n"
        )
        .as_bytes(),
    );
    body.extend_from_slice(file_bytes);
    body.extend_from_slice(b"\r\n");

    if let Some(opts) = options_json {
        body.extend_from_slice(format!("--{boundary}\r\n").as_bytes());
        body.extend_from_slice(
            b"Content-Disposition: form-data; name=\"options\"\r\n\
              Content-Type: application/json\r\n\r\n",
        );
        body.extend_from_slice(opts.as_bytes());
        body.extend_from_slice(b"\r\n");
    }

    body.extend_from_slice(format!("--{boundary}--\r\n").as_bytes());
    body
}

#[tokio::test]
async fn test_http_healthz_readyz_metrics() {
    let engine = Arc::new(OntologyEngine::new(EngineConfig::default()).unwrap());
    let app = http::router(engine);

    let resp = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/healthz")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);

    let resp = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/readyz")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);

    let resp = app
        .oneshot(
            Request::builder()
                .uri("/metrics")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let body = resp.into_body().collect().await.unwrap().to_bytes();
    let text = String::from_utf8(body.to_vec()).unwrap();
    assert!(text.contains("ontology_requests_total"));
    assert!(text.contains("ontology_cache_hits_total"));
}

#[tokio::test]
async fn test_http_sync_and_async_jobs_with_spool_cleanup() {
    let engine = Arc::new(OntologyEngine::new(EngineConfig::default()).unwrap());
    engine.register_provider(Arc::new(MockModelProvider::new("mock")), true);
    let app = http::router(engine.clone());

    let boundary = "TESTBOUNDARY123";
    let opts = json!({
        "schema_mode": "auto",
        "output_format": "property_graph"
    })
    .to_string();

    // 1. Sync extraction via HTTP multipart
    let mp = build_multipart(
        boundary,
        "note.txt",
        "text/plain",
        "김철수 CTO가 Rust 엔진을 설계합니다.".as_bytes(),
        Some(&opts),
    );
    let req = Request::builder()
        .method("POST")
        .uri("/v1/ontology/extract")
        .header(
            "content-type",
            format!("multipart/form-data; boundary={boundary}"),
        )
        .body(Body::from(mp))
        .unwrap();

    let resp = app.clone().oneshot(req).await.unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    let val: Value = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(val["meta"]["input_modality"], "text");
    assert!(!val["entities"].as_array().unwrap().is_empty());

    // 2. Async Job submission -> poll until completed -> fetch result -> verify spool cleaned up
    let mp_job = build_multipart(
        boundary,
        "big.txt",
        "text/plain",
        "대용량 문서 비동기 처리 테스트입니다. 김철수 CTO가 Ontology Engine을 설계합니다."
            .as_bytes(),
        Some(&opts),
    );
    let req = Request::builder()
        .method("POST")
        .uri("/v1/ontology/jobs")
        .header(
            "content-type",
            format!("multipart/form-data; boundary={boundary}"),
        )
        .body(Body::from(mp_job))
        .unwrap();

    let resp = app.clone().oneshot(req).await.unwrap();
    assert_eq!(resp.status(), StatusCode::ACCEPTED);
    let job_val: Value =
        serde_json::from_slice(&resp.into_body().collect().await.unwrap().to_bytes()).unwrap();
    let job_id = job_val["job_id"].as_str().unwrap().to_string();

    let mut completed = false;
    for _ in 0..40 {
        let st_resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri(format!("/v1/ontology/jobs/{job_id}"))
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(st_resp.status(), StatusCode::OK);
        let st_val: Value =
            serde_json::from_slice(&st_resp.into_body().collect().await.unwrap().to_bytes())
                .unwrap();
        if st_val["status"] == "completed" {
            completed = true;
            break;
        }
        tokio::time::sleep(Duration::from_millis(25)).await;
    }
    assert!(completed, "async job did not complete in time");

    let res_resp = app
        .clone()
        .oneshot(
            Request::builder()
                .uri(format!("/v1/ontology/jobs/{job_id}/result"))
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res_resp.status(), StatusCode::OK);
    let res_val: Value =
        serde_json::from_slice(&res_resp.into_body().collect().await.unwrap().to_bytes()).unwrap();
    assert!(!res_val["entities"].as_array().unwrap().is_empty());

    // 3. Submit a failing job (corrupted PNG) and verify spool cleanup on failure too
    let mp_bad = build_multipart(
        boundary,
        "broken.png",
        "image/png",
        b"not a real png at all",
        Some(&opts),
    );
    let bad_resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/ontology/jobs")
                .header(
                    "content-type",
                    format!("multipart/form-data; boundary={boundary}"),
                )
                .body(Body::from(mp_bad))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(bad_resp.status(), StatusCode::ACCEPTED);
    let bad_job: Value =
        serde_json::from_slice(&bad_resp.into_body().collect().await.unwrap().to_bytes()).unwrap();
    let bad_id = bad_job["job_id"].as_str().unwrap().to_string();

    for _ in 0..40 {
        let st_resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri(format!("/v1/ontology/jobs/{bad_id}"))
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        let st_val: Value =
            serde_json::from_slice(&st_resp.into_body().collect().await.unwrap().to_bytes())
                .unwrap();
        if st_val["status"] == "failed" {
            break;
        }
        tokio::time::sleep(Duration::from_millis(25)).await;
    }

    // 4. Cancel endpoint works
    let cancel_resp = app
        .oneshot(
            Request::builder()
                .method("DELETE")
                .uri(format!("/v1/ontology/jobs/{job_id}"))
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(cancel_resp.status(), StatusCode::OK);

    // Verify zero leftover spool files in spool directory
    let leftover: Vec<_> = std::fs::read_dir(engine.jobs.spool_dir())
        .unwrap()
        .filter_map(|e| e.ok())
        .collect();
    assert!(
        leftover.is_empty(),
        "spool files leaked: {:?}",
        leftover.iter().map(|e| e.path()).collect::<Vec<_>>()
    );
}

#[tokio::test]
async fn test_grpc_sync_and_streaming_watch_job() {
    let engine = Arc::new(OntologyEngine::new(EngineConfig::default()).unwrap());
    engine.register_provider(Arc::new(MockModelProvider::new("mock")), true);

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
        .expect("connect gRPC client");

    // 1. Sync ExtractOntology RPC
    let sync_resp = client
        .extract_ontology(ExtractOntologyRequest {
            encoding: String::new(),
            data: "김철수 CTO가 gRPC API를 설계합니다.".as_bytes().to_vec(),
            filename: "grpc.txt".to_string(),
            content_type: "text/plain".to_string(),
            options_json: json!({ "schema_mode": "auto", "output_format": "property_graph" })
                .to_string(),
        })
        .await
        .expect("ExtractOntology RPC")
        .into_inner();
    assert_eq!(sync_resp.input_modality, "text");
    let parsed: Value = serde_json::from_str(&sync_resp.result_json).unwrap();
    assert!(!parsed["entities"].as_array().unwrap().is_empty());

    // 2. Client-streaming SubmitExtractionJob + Server-streaming WatchJob + GetJobResult
    let chunks = vec![
        SubmitJobChunk {
            payload: Some(Payload::Metadata(JobMetadata {
                encoding: String::new(),
                filename: "streamed.txt".to_string(),
                content_type: "text/plain".to_string(),
                options_json: json!({ "schema_mode": "auto" }).to_string(),
            })),
        },
        SubmitJobChunk {
            payload: Some(Payload::ChunkData(
                "스트리밍 업로드로 전달된 텍스트 문서입니다. "
                    .as_bytes()
                    .to_vec(),
            )),
        },
        SubmitJobChunk {
            payload: Some(Payload::ChunkData(
                "김철수 CTO가 Ontology Engine을 설계합니다."
                    .as_bytes()
                    .to_vec(),
            )),
        },
    ];

    let job_status = client
        .submit_extraction_job(tokio_stream::iter(chunks))
        .await
        .expect("SubmitExtractionJob")
        .into_inner();
    assert!(!job_status.job_id.is_empty());

    let mut watch = client
        .watch_job(JobIdRequest {
            job_id: job_status.job_id.clone(),
        })
        .await
        .expect("WatchJob")
        .into_inner();

    let mut saw_completed = false;
    while let Some(msg) = watch.next().await {
        let st = msg.unwrap();
        if st.status == "completed" {
            saw_completed = true;
            break;
        }
    }
    assert!(saw_completed, "WatchJob stream should emit completed");

    let job_res = client
        .get_job_result(JobIdRequest {
            job_id: job_status.job_id,
        })
        .await
        .expect("GetJobResult")
        .into_inner();
    let res_val: Value = serde_json::from_str(&job_res.result_json).unwrap();
    assert!(!res_val["entities"].as_array().unwrap().is_empty());

    server.abort();
}

#[tokio::test]
async fn test_error_codes_and_backpressure_429() {
    let mut cfg = EngineConfig::default();
    cfg.limits.sync_max_bytes = 256;
    cfg.limits.max_concurrent_requests = 1;

    let engine = Arc::new(OntologyEngine::new(cfg).unwrap());
    let no_audio_mock = Arc::new(MockModelProvider::new("no_audio_mock").with_capabilities(
        ProviderCapabilities {
            vision: true,
            audio: false,
            structured_output: true,
        },
    ));
    let ai_calls = no_audio_mock.call_counter();
    engine.register_provider(no_audio_mock, true);

    let app = http::router(engine.clone());
    let boundary = "ERRBOUND";

    // 1. 400 Bad Request: corrupted/spoofed media (claims image/png, sends plain text)
    let mp_spoof = build_multipart(boundary, "fake.png", "image/png", b"hello not png", None);
    let resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/ontology/extract")
                .header(
                    "content-type",
                    format!("multipart/form-data; boundary={boundary}"),
                )
                .body(Body::from(mp_spoof))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::BAD_REQUEST);

    // 2. 400 Bad Request: invalid schema (strict mode without ontology_schema)
    let mp_bad_schema = build_multipart(
        boundary,
        "doc.txt",
        "text/plain",
        b"valid utf8 text",
        Some(r#"{"schema_mode":"strict"}"#),
    );
    let resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/ontology/extract")
                .header(
                    "content-type",
                    format!("multipart/form-data; boundary={boundary}"),
                )
                .body(Body::from(mp_bad_schema))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::BAD_REQUEST);

    // 3. 413 Payload Too Large: exceeds sync_max_bytes (256)
    let big = vec![b'a'; 512];
    let mp_big = build_multipart(boundary, "big.txt", "text/plain", &big, None);
    let resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/ontology/extract")
                .header(
                    "content-type",
                    format!("multipart/form-data; boundary={boundary}"),
                )
                .body(Body::from(mp_big))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::PAYLOAD_TOO_LARGE);

    // 4. 422 Unprocessable Entity: valid WAV audio with provider lacking audio capability
    let mut wav = Vec::new();
    wav.extend_from_slice(b"RIFF");
    wav.extend_from_slice(&44u32.to_le_bytes());
    wav.extend_from_slice(b"WAVEfmt ");
    wav.extend_from_slice(&16u32.to_le_bytes());
    wav.extend_from_slice(&1u16.to_le_bytes());
    wav.extend_from_slice(&1u16.to_le_bytes());
    wav.extend_from_slice(&16000u32.to_le_bytes());
    wav.extend_from_slice(&32000u32.to_le_bytes());
    wav.extend_from_slice(&2u16.to_le_bytes());
    wav.extend_from_slice(&16u16.to_le_bytes());
    wav.extend_from_slice(b"data");
    wav.extend_from_slice(&8u32.to_le_bytes());
    wav.extend_from_slice(&[0u8; 8]);

    let mp_wav = build_multipart(boundary, "clip.wav", "audio/wav", &wav, None);
    let resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/ontology/extract")
                .header(
                    "content-type",
                    format!("multipart/form-data; boundary={boundary}"),
                )
                .body(Body::from(mp_wav))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::UNPROCESSABLE_ENTITY);

    // All 4 error cases above must have rejected BEFORE calling external AI!
    assert_eq!(ai_calls.load(std::sync::atomic::Ordering::SeqCst), 0);

    // 5. 429 Too Many Requests: saturate concurrency semaphore (limit = 1)
    let _held_permit = engine.request_semaphore.acquire().await.unwrap();
    let mp_ok = build_multipart(boundary, "ok.txt", "text/plain", b"hello world", None);
    let resp = app
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/ontology/extract")
                .header(
                    "content-type",
                    format!("multipart/form-data; boundary={boundary}"),
                )
                .body(Body::from(mp_ok))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::TOO_MANY_REQUESTS);
}

/// Text formats by name: HTTP answers with the text and its media type (neo4j_csv, two
/// files, stays a JSON object), gRPC carries the JSON envelope and names the format.
#[tokio::test]
async fn test_text_output_formats_by_name_over_http_and_grpc() {
    let engine = Arc::new(OntologyEngine::new(EngineConfig::default()).unwrap());
    engine.register_provider(Arc::new(MockModelProvider::new("mock")), true);
    let app = http::router(engine.clone());
    let boundary = "FORMATBOUNDARY";
    let text = "김철수 CTO가 Rust 엔진을 설계합니다.".as_bytes();

    for (format, media, marker) in [
        ("turtle", "text/turtle", "@prefix oa: "),
        (
            "graphml",
            "application/graphml+xml",
            "<data key=\"g_extraction_strategy\">",
        ),
        ("mermaid", "text/vnd.mermaid", "graph LR"),
    ] {
        let opts = json!({ "schema_mode": "auto", "output_format": format }).to_string();
        let mp = build_multipart(boundary, "note.txt", "text/plain", text, Some(&opts));
        let req = Request::builder()
            .method("POST")
            .uri("/v1/ontology/extract")
            .header(
                "content-type",
                format!("multipart/form-data; boundary={boundary}"),
            )
            .body(Body::from(mp))
            .unwrap();
        let resp = app.clone().oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK, "{format}");
        let ct = resp.headers()["content-type"].to_str().unwrap().to_string();
        assert!(ct.starts_with(media), "{format}: {ct}");
        let body = resp.into_body().collect().await.unwrap().to_bytes();
        let body = String::from_utf8(body.to_vec()).unwrap();
        assert!(body.contains(marker), "{format}: {body}");
    }

    let opts = json!({ "schema_mode": "auto", "output_format": "neo4j_csv" }).to_string();
    let mp = build_multipart(boundary, "note.txt", "text/plain", text, Some(&opts));
    let req = Request::builder()
        .method("POST")
        .uri("/v1/ontology/extract")
        .header(
            "content-type",
            format!("multipart/form-data; boundary={boundary}"),
        )
        .body(Body::from(mp))
        .unwrap();
    let resp = app.clone().oneshot(req).await.unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let val: Value =
        serde_json::from_slice(&resp.into_body().collect().await.unwrap().to_bytes()).unwrap();
    assert_eq!(val["format"], "neo4j_csv");
    assert!(val["files"]["nodes.csv"]
        .as_str()
        .unwrap()
        .starts_with("id:ID,:LABEL"));
    assert!(val["meta"]["extraction_strategy"].is_string());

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
    let resp = client
        .extract_ontology(ExtractOntologyRequest {
            encoding: String::new(),
            data: text.to_vec(),
            filename: "grpc.txt".to_string(),
            content_type: "text/plain".to_string(),
            options_json: json!({ "schema_mode": "auto", "output_format": "mermaid" }).to_string(),
        })
        .await
        .unwrap()
        .into_inner();
    assert_eq!(resp.output_format, "mermaid");
    assert_eq!(resp.input_modality, "text");
    let env: Value = serde_json::from_str(&resp.result_json).unwrap();
    assert_eq!(env["media_type"], "text/vnd.mermaid");
    assert!(env["content"]
        .as_str()
        .unwrap()
        .contains("%% meta.extraction_strategy: "));
    server.abort();
}

#[tokio::test]
async fn test_source_uri_option_and_cache_separation_over_http_and_grpc() {
    let engine = Arc::new(OntologyEngine::new(EngineConfig::default()).unwrap());
    engine.register_provider(Arc::new(MockModelProvider::new("mock")), true);
    let app = http::router(engine.clone());
    let boundary = "URIBOUNDARY";
    let text = "Alice leads the Ontology Engine at Acme Corp.".as_bytes();

    // 1. HTTP sync extraction with source_uri v1 (miss -> hit) and v2 (miss).
    let run_http = |uri: &str| {
        let app = app.clone();
        let opts = json!({
            "schema_mode": "auto",
            "output_format": "auto_ontology_mcp",
            "source_title": "Spec",
            "source_uri": uri
        })
        .to_string();
        async move {
            let mp = build_multipart(boundary, "spec.txt", "text/plain", text, Some(&opts));
            let req = Request::builder()
                .method("POST")
                .uri("/v1/ontology/extract")
                .header(
                    "content-type",
                    format!("multipart/form-data; boundary={boundary}"),
                )
                .body(Body::from(mp))
                .unwrap();
            let resp = app.oneshot(req).await.unwrap();
            assert_eq!(resp.status(), StatusCode::OK);
            let body = resp.into_body().collect().await.unwrap().to_bytes();
            serde_json::from_slice::<Value>(&body).unwrap()
        }
    };

    let h1 = run_http("https://example.com/spec/v1").await;
    assert_eq!(h1["source"]["uri"], "https://example.com/spec/v1");
    assert_eq!(h1["meta"]["cache_hit"], false);

    let h1_hit = run_http("https://example.com/spec/v1").await;
    assert_eq!(h1_hit["source"]["uri"], "https://example.com/spec/v1");
    assert_eq!(h1_hit["meta"]["cache_hit"], true);

    let h2 = run_http("https://example.com/spec/v2").await;
    assert_eq!(h2["source"]["uri"], "https://example.com/spec/v2");
    assert_eq!(h2["meta"]["cache_hit"], false);

    // 2. gRPC extraction with source_uri v1 (miss -> hit) and v2 (miss).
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

    async fn call_grpc(
        client: &mut OntologyServiceClient<tonic::transport::Channel>,
        text: &[u8],
        uri: &str,
    ) -> (bool, Value) {
        let opts = json!({
            "schema_mode": "auto",
            "output_format": "auto_ontology_mcp",
            "source_title": "gRPC Spec",
            "source_uri": uri
        })
        .to_string();
        let req = ExtractOntologyRequest {
            encoding: String::new(),
            data: text.to_vec(),
            filename: "grpc_spec.txt".to_string(),
            content_type: "text/plain".to_string(),
            options_json: opts,
        };
        let resp = client.extract_ontology(req).await.unwrap().into_inner();
        let val: Value = serde_json::from_str(&resp.result_json).unwrap();
        (resp.cache_hit, val)
    }

    let (g1_hit, g1_val) = call_grpc(&mut client, text, "https://example.com/grpc/v1").await;
    assert!(!g1_hit);
    assert_eq!(g1_val["source"]["uri"], "https://example.com/grpc/v1");

    let (g1_hit2, g1_val2) = call_grpc(&mut client, text, "https://example.com/grpc/v1").await;
    assert!(g1_hit2);
    assert_eq!(g1_val2["source"]["uri"], "https://example.com/grpc/v1");

    let (g2_hit, g2_val) = call_grpc(&mut client, text, "https://example.com/grpc/v2").await;
    assert!(!g2_hit);
    assert_eq!(g2_val["source"]["uri"], "https://example.com/grpc/v2");

    server.abort();
}

#[tokio::test]
async fn test_aom_on_conflict_and_create_missing_refs_over_http_and_grpc_with_cache_separation() {
    let engine = Arc::new(OntologyEngine::new(EngineConfig::default()).unwrap());
    engine.register_provider(Arc::new(MockModelProvider::new("mock")), true);
    let app = http::router(engine.clone());
    let boundary = "AOMCONFLICTBOUNDARY";
    let text = "Alice leads the Ontology Engine at Acme Corp.".as_bytes();

    // 1. HTTP sync extraction: flag + create_missing_refs=false -> cache hit -> skip (cache miss).
    let run_http = |on_conflict: &str, create_missing_refs: bool| {
        let app = app.clone();
        let opts = json!({
            "schema_mode": "auto",
            "output_format": "auto_ontology_mcp",
            "source_title": "Conflict Spec",
            "on_conflict": on_conflict,
            "create_missing_refs": create_missing_refs
        })
        .to_string();
        async move {
            let mp = build_multipart(boundary, "spec.txt", "text/plain", text, Some(&opts));
            let req = Request::builder()
                .method("POST")
                .uri("/v1/ontology/extract")
                .header(
                    "content-type",
                    format!("multipart/form-data; boundary={boundary}"),
                )
                .body(Body::from(mp))
                .unwrap();
            let resp = app.oneshot(req).await.unwrap();
            assert_eq!(resp.status(), StatusCode::OK);
            let body = resp.into_body().collect().await.unwrap().to_bytes();
            serde_json::from_slice::<Value>(&body).unwrap()
        }
    };

    let h_flag = run_http("flag", false).await;
    assert_eq!(h_flag["meta"]["cache_hit"], false);
    let flag_batches = h_flag["records"].as_array().expect("records array");
    assert!(!flag_batches.is_empty(), "expected records batches");
    for batch in flag_batches {
        assert_eq!(batch["on_conflict"], "flag");
        assert_eq!(batch["create_missing_refs"], false);
    }

    let h_flag_hit = run_http("flag", false).await;
    assert_eq!(h_flag_hit["meta"]["cache_hit"], true);
    for batch in h_flag_hit["records"].as_array().unwrap() {
        assert_eq!(batch["on_conflict"], "flag");
        assert_eq!(batch["create_missing_refs"], false);
    }

    let h_skip = run_http("skip", false).await;
    assert_eq!(h_skip["meta"]["cache_hit"], false);
    for batch in h_skip["records"].as_array().unwrap() {
        assert_eq!(batch["on_conflict"], "skip");
        assert_eq!(batch["create_missing_refs"], false);
    }

    // 2. gRPC extraction with on_conflict=error and cache separation on create_missing_refs.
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

    async fn call_grpc(
        client: &mut OntologyServiceClient<tonic::transport::Channel>,
        text: &[u8],
        on_conflict: &str,
        create_missing_refs: bool,
    ) -> (bool, Value) {
        let opts = json!({
            "schema_mode": "auto",
            "output_format": "auto_ontology_mcp",
            "source_title": "gRPC Conflict Spec",
            "on_conflict": on_conflict,
            "create_missing_refs": create_missing_refs
        })
        .to_string();
        let req = ExtractOntologyRequest {
            encoding: String::new(),
            data: text.to_vec(),
            filename: "grpc_conflict.txt".to_string(),
            content_type: "text/plain".to_string(),
            options_json: opts,
        };
        let resp = client.extract_ontology(req).await.unwrap().into_inner();
        let val: Value = serde_json::from_str(&resp.result_json).unwrap();
        (resp.cache_hit, val)
    }

    let (g1_hit, g1_val) = call_grpc(&mut client, text, "error", false).await;
    assert!(!g1_hit);
    assert!(!g1_val["records"].as_array().unwrap().is_empty());
    for batch in g1_val["records"].as_array().unwrap() {
        assert_eq!(batch["on_conflict"], "error");
        assert_eq!(batch["create_missing_refs"], false);
    }

    let (g2_hit, g2_val) = call_grpc(&mut client, text, "error", true).await;
    assert!(!g2_hit);
    for batch in g2_val["records"].as_array().unwrap() {
        assert_eq!(batch["on_conflict"], "error");
        assert_eq!(batch["create_missing_refs"], true);
    }

    server.abort();
}

#[tokio::test]
async fn test_http_async_queue_limit_429_and_spool_cleanup() {
    let mut cfg = EngineConfig::default();
    cfg.limits.max_concurrent_jobs = 1;
    cfg.limits.max_queued_jobs = 1;

    let engine = Arc::new(OntologyEngine::new(cfg).unwrap());
    engine.register_provider(Arc::new(MockModelProvider::new("mock")), true);
    let app = http::router(engine.clone());

    // Occupy the single queued slot directly in JobManager so the queue is deterministically full.
    let held_spool = engine.jobs.allocate_spool_path("held-slot");
    std::fs::write(&held_spool, b"held").unwrap();
    engine
        .jobs
        .create_job(
            "held-slot".to_string(),
            held_spool.clone(),
            ontology_engine::schema::OutputFormat::PropertyGraph,
        )
        .await
        .unwrap();

    let boundary = "QUEUECAP429";
    let mp = build_multipart(
        boundary,
        "burst.txt",
        "text/plain",
        b"Alice works at Acme Corp.",
        None,
    );
    let resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/ontology/jobs")
                .header(
                    "content-type",
                    format!("multipart/form-data; boundary={boundary}"),
                )
                .body(Body::from(mp))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::TOO_MANY_REQUESTS);

    // Release the held slot and verify zero leftover spool files in the spool directory.
    engine.jobs.cancel_job("held-slot").await.unwrap();
    let leftover: Vec<_> = std::fs::read_dir(engine.jobs.spool_dir())
        .unwrap()
        .filter_map(|e| e.ok())
        .collect();
    assert!(
        leftover.is_empty(),
        "spool files leaked after 429 rejection: {:?}",
        leftover.iter().map(|e| e.path()).collect::<Vec<_>>()
    );
}

#[tokio::test]
async fn test_async_job_prevalidation_rejects_invalid_provider_strategy_verifier() {
    let engine = Arc::new(OntologyEngine::new(EngineConfig::default()).unwrap());
    engine.register_provider(Arc::new(MockModelProvider::new("mock")), true);
    let app = http::router(engine.clone());
    let boundary = "PREVALBOUND";

    let bad_options = [
        json!({"extraction_strategy": "no_such_strategy"}).to_string(),
        json!({"verifier": "no_such_verifier"}).to_string(),
        json!({"provider": {"name": "no_such_provider"}}).to_string(),
    ];

    // 1. HTTP POST /v1/ontology/jobs immediately returns 400 Bad Request
    for opts in &bad_options {
        let mp = build_multipart(
            boundary,
            "doc.txt",
            "text/plain",
            b"Alice works at Acme Corp.",
            Some(opts),
        );
        let resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/ontology/jobs")
                    .header(
                        "content-type",
                        format!("multipart/form-data; boundary={boundary}"),
                    )
                    .body(Body::from(mp))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(
            resp.status(),
            StatusCode::BAD_REQUEST,
            "expected 400 for options {opts}"
        );
    }

    // 2. gRPC SubmitExtractionJob immediately returns InvalidArgument
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let incoming = tokio_stream::wrappers::TcpListenerStream::new(listener);
    let svc = GrpcOntologyService::new(engine.clone()).into_server();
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

    for opts in &bad_options {
        let chunks = vec![
            SubmitJobChunk {
                payload: Some(Payload::Metadata(JobMetadata {
                    encoding: String::new(),
                    filename: "doc.txt".to_string(),
                    content_type: "text/plain".to_string(),
                    options_json: opts.clone(),
                })),
            },
            SubmitJobChunk {
                payload: Some(Payload::ChunkData(b"Alice works at Acme Corp.".to_vec())),
            },
        ];
        let err = client
            .submit_extraction_job(tokio_stream::iter(chunks))
            .await
            .unwrap_err();
        assert_eq!(
            err.code(),
            tonic::Code::InvalidArgument,
            "expected InvalidArgument for options {opts}, got {err:?}"
        );
    }
    server.abort();

    // Verify zero leftover spool files
    let leftover: Vec<_> = std::fs::read_dir(engine.jobs.spool_dir())
        .unwrap()
        .filter_map(|e| e.ok())
        .collect();
    assert!(
        leftover.is_empty(),
        "spool files leaked after prevalidation failures: {:?}",
        leftover.iter().map(|e| e.path()).collect::<Vec<_>>()
    );
}

#[tokio::test]
async fn test_http_async_job_result_returns_raw_text_for_turtle_and_mermaid() {
    let engine = Arc::new(OntologyEngine::new(EngineConfig::default()).unwrap());
    engine.register_provider(Arc::new(MockModelProvider::new("mock")), true);
    let app = http::router(engine.clone());
    let boundary = "TEXTJOBBOUND";

    for (fmt, expected_ct, expected_marker) in [
        ("turtle", "text/turtle; charset=utf-8", "@prefix"),
        ("mermaid", "text/vnd.mermaid; charset=utf-8", "graph LR"),
    ] {
        let opts = json!({
            "schema_mode": "auto",
            "output_format": fmt
        })
        .to_string();
        let mp = build_multipart(
            boundary,
            "note.txt",
            "text/plain",
            "김철수 CTO가 Rust 엔진을 설계합니다.".as_bytes(),
            Some(&opts),
        );
        let resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/ontology/jobs")
                    .header(
                        "content-type",
                        format!("multipart/form-data; boundary={boundary}"),
                    )
                    .body(Body::from(mp))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::ACCEPTED);
        let job_val: Value =
            serde_json::from_slice(&resp.into_body().collect().await.unwrap().to_bytes()).unwrap();
        let job_id = job_val["job_id"].as_str().unwrap().to_string();

        let mut completed = false;
        for _ in 0..40 {
            let st_resp = app
                .clone()
                .oneshot(
                    Request::builder()
                        .uri(format!("/v1/ontology/jobs/{job_id}"))
                        .body(Body::empty())
                        .unwrap(),
                )
                .await
                .unwrap();
            let st_val: Value =
                serde_json::from_slice(&st_resp.into_body().collect().await.unwrap().to_bytes())
                    .unwrap();
            if st_val["status"] == "completed" {
                completed = true;
                break;
            }
            tokio::time::sleep(Duration::from_millis(25)).await;
        }
        assert!(completed, "job for {fmt} did not complete in time");

        let res_resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri(format!("/v1/ontology/jobs/{job_id}/result"))
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(res_resp.status(), StatusCode::OK);
        let ct = res_resp
            .headers()
            .get(axum::http::header::CONTENT_TYPE)
            .unwrap()
            .to_str()
            .unwrap()
            .to_string();
        assert_eq!(ct, expected_ct, "wrong content-type for {fmt}");
        let body = res_resp.into_body().collect().await.unwrap().to_bytes();
        let text = String::from_utf8(body.to_vec()).unwrap();
        assert!(
            text.contains(expected_marker),
            "expected raw {fmt} containing {expected_marker:?}, got:\n{text}"
        );
        assert!(
            !text.trim_start().starts_with('{'),
            "expected raw {fmt}, not JSON envelope:\n{text}"
        );
    }
}

#[tokio::test]
async fn test_grpc_async_job_result_preserves_output_format() {
    let engine = Arc::new(OntologyEngine::new(EngineConfig::default()).unwrap());
    engine.register_provider(Arc::new(MockModelProvider::new("mock")), true);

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

    for fmt in ["property_graph", "json_ld", "auto_ontology_mcp", "turtle"] {
        let chunks = vec![
            SubmitJobChunk {
                payload: Some(Payload::Metadata(JobMetadata {
                    encoding: String::new(),
                    filename: "grpc_fmt.txt".to_string(),
                    content_type: "text/plain".to_string(),
                    options_json: json!({
                        "schema_mode": "auto",
                        "output_format": fmt
                    })
                    .to_string(),
                })),
            },
            SubmitJobChunk {
                payload: Some(Payload::ChunkData(
                    "김철수 CTO가 Ontology Engine을 설계합니다."
                        .as_bytes()
                        .to_vec(),
                )),
            },
        ];

        let job = client
            .submit_extraction_job(tokio_stream::iter(chunks))
            .await
            .unwrap()
            .into_inner();

        let mut watch = client
            .watch_job(JobIdRequest {
                job_id: job.job_id.clone(),
            })
            .await
            .unwrap()
            .into_inner();
        while let Some(msg) = watch.next().await {
            if msg.unwrap().status == "completed" {
                break;
            }
        }

        let res = client
            .get_job_result(JobIdRequest { job_id: job.job_id })
            .await
            .unwrap()
            .into_inner();
        assert_eq!(
            res.output_format, fmt,
            "gRPC GetJobResult should preserve output_format '{fmt}'"
        );
    }

    server.abort();
}

#[tokio::test]
async fn test_http_get_verifiers_lists_default_and_registered() {
    let engine = Arc::new(OntologyEngine::new(EngineConfig::default()).unwrap());
    let app = http::router(engine);

    let resp = app
        .oneshot(
            Request::builder()
                .uri("/v1/verifiers")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let body = resp.into_body().collect().await.unwrap().to_bytes();
    let val: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(val["default"], "exact");
    let names: Vec<&str> = val["verifiers"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v["name"].as_str().unwrap())
        .collect();
    assert!(names.contains(&"exact"));
    assert!(names.contains(&"fuzzy"));
    assert!(names.contains(&"off"));
}
