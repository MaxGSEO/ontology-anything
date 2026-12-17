use serde_json::{json, Value};
use std::collections::{BTreeMap, HashSet};
use std::path::Path;
use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::time::Instant;

use ontology_engine::api::OntologyEngine;
use ontology_engine::config::{EngineConfig, PreprocessingConfig};
use ontology_engine::dataset::{DatasetBenchmarkProvider, DatasetManifest};
use ontology_engine::error::EngineError;
use ontology_engine::ir::{Entity, Modality, Provenance, Relation};
use ontology_engine::pipeline::resolver::resolve_entities_and_relations;
use ontology_engine::preprocess::preprocess_input;
use ontology_engine::schema::{ExtractionOptions, OutputFormat, SchemaMode};

const MANIFEST_PATH: &str = "datasets/sample/manifest.json";

#[tokio::test]
async fn test_sample_dataset_manifest_and_e2e() {
    let (manifest, base_dir) =
        DatasetManifest::load(MANIFEST_PATH).expect("load datasets/sample/manifest.json");
    assert!(
        manifest.samples.len() >= 4,
        "expected at least 4 multimodal samples"
    );

    // Ensure all 4 modalities (text, image, audio, video) are represented
    let modalities: HashSet<&str> = manifest
        .samples
        .iter()
        .map(|s| s.modality.as_str())
        .collect();
    for expected in ["text", "image", "audio", "video"] {
        assert!(
            modalities.contains(expected),
            "manifest missing required modality '{expected}'"
        );
    }

    let mut cfg = EngineConfig::default();
    cfg.preprocessing.text_chunk_chars = 1200;
    cfg.preprocessing.text_overlap_ratio = 0.15;
    let engine = Arc::new(OntologyEngine::new(cfg).unwrap());
    engine.register_provider(
        Arc::new(DatasetBenchmarkProvider::new("dataset_mock", 0)),
        true,
    );

    for sample in &manifest.samples {
        let path = sample.file_path(&base_dir);
        assert!(
            Path::new(&path).exists(),
            "sample file missing: {}",
            path.display()
        );

        let bytes = sample.load_bytes(&base_dir).expect("read sample bytes");
        assert!(!bytes.is_empty(), "sample '{}' is empty", sample.id);
        let opts = sample.build_options(&base_dir).expect("build options");
        let filename = path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("sample")
            .to_string();

        let result = engine
            .extract_sync(
                &bytes,
                filename,
                Some(sample.content_type.clone()),
                opts.clone(),
            )
            .await
            .unwrap_or_else(|e| panic!("E2E failed for sample '{}': {e}", sample.id));

        assert_eq!(
            result["meta"]["input_modality"], sample.modality,
            "modality mismatch on '{}'",
            sample.id
        );
        assert_eq!(result["meta"]["cache_hit"], json!(false));

        match sample.output_format {
            OutputFormat::PropertyGraph => {
                let ents = result["entities"]
                    .as_array()
                    .expect("property_graph entities array");
                let rels = result["relations"]
                    .as_array()
                    .expect("property_graph relations array");
                assert!(
                    ents.len() >= sample.expected_min_entities,
                    "sample '{}' expected >= {} entities, got {}",
                    sample.id,
                    sample.expected_min_entities,
                    ents.len()
                );
                assert!(
                    rels.len() >= sample.expected_min_relations,
                    "sample '{}' expected >= {} relations, got {}",
                    sample.id,
                    sample.expected_min_relations,
                    rels.len()
                );
                for ent in ents {
                    let provs = ent["provenance"].as_array().expect("entity provenance");
                    assert!(
                        !provs.is_empty(),
                        "missing provenance on entity in '{}'",
                        sample.id
                    );
                }
            }
            OutputFormat::JsonLd => {
                assert!(result["@context"].is_object());
                let graph = result["@graph"].as_array().expect("json_ld @graph");
                assert!(
                    graph.len() >= sample.expected_min_entities,
                    "sample '{}' json_ld @graph too small",
                    sample.id
                );
            }
            OutputFormat::AutoOntologyMcp => {
                assert!(result["source"].is_object());
                let entities = result["entities"].as_array().expect("mcp entities");
                let records = result["records"].as_array().expect("mcp records");
                let concepts = result["concepts"].as_array().expect("mcp concepts");
                assert!(
                    !entities.is_empty(),
                    "mcp entities empty on '{}'",
                    sample.id
                );
                assert!(!records.is_empty(), "mcp records empty on '{}'", sample.id);
                assert!(
                    !concepts.is_empty(),
                    "mcp concepts empty on '{}'",
                    sample.id
                );
            }
            text => {
                assert_eq!(result["format"], text.as_str());
                assert!(result["meta"].is_object());
            }
        }
    }
}

#[tokio::test]
async fn test_dataset_cache_hit_performance() {
    let (manifest, base_dir) =
        DatasetManifest::load(MANIFEST_PATH).expect("load datasets/sample/manifest.json");

    let mut cfg = EngineConfig::default();
    cfg.preprocessing.text_chunk_chars = 1200;
    let engine = Arc::new(OntologyEngine::new(cfg).unwrap());
    // 15ms simulated AI latency to make cold vs warm cache speedup clearly observable
    let provider = Arc::new(DatasetBenchmarkProvider::new("cache_bench_mock", 15));
    let ai_counter = provider.call_counter();
    engine.register_provider(provider, true);

    // Pick text, image, audio samples for fast deterministic cache comparison
    let selected: Vec<_> = manifest
        .samples
        .iter()
        .filter(|s| matches!(s.modality.as_str(), "text" | "image" | "audio"))
        .collect();
    assert!(selected.len() >= 3);

    let mut cold_total_ms = 0.0f64;
    let mut warm_total_ms = 0.0f64;

    for sample in selected {
        let bytes = sample.load_bytes(&base_dir).unwrap();
        let opts = sample.build_options(&base_dir).unwrap();
        let filename = sample.file.clone();

        let t_cold = Instant::now();
        let r_cold = engine
            .extract_sync(
                &bytes,
                filename.clone(),
                Some(sample.content_type.clone()),
                opts.clone(),
            )
            .await
            .expect("cold run");
        cold_total_ms += t_cold.elapsed().as_secs_f64() * 1000.0;
        assert_eq!(r_cold["meta"]["cache_hit"], json!(false));

        let calls_after_cold = ai_counter.load(Ordering::SeqCst);
        assert!(calls_after_cold > 0);

        let t_warm = Instant::now();
        let r_warm = engine
            .extract_sync(&bytes, filename, Some(sample.content_type.clone()), opts)
            .await
            .expect("warm run");
        warm_total_ms += t_warm.elapsed().as_secs_f64() * 1000.0;

        assert_eq!(
            r_warm["meta"]["cache_hit"],
            json!(true),
            "expected cache hit on repeated '{}'",
            sample.id
        );
        assert_eq!(
            ai_counter.load(Ordering::SeqCst),
            calls_after_cold,
            "cache hit must trigger 0 AI calls on '{}'",
            sample.id
        );
    }

    assert!(
        warm_total_ms < cold_total_ms,
        "expected warm cached total ({warm_total_ms:.2}ms) < cold total ({cold_total_ms:.2}ms)"
    );
}

#[test]
fn test_preprocessing_and_entity_resolution_scale() {
    let (manifest, base_dir) = DatasetManifest::load(MANIFEST_PATH).unwrap();
    let cfg = PreprocessingConfig {
        text_chunk_chars: 1200,
        text_overlap_ratio: 0.15,
        image_max_dimension: 1280,
        ..PreprocessingConfig::default()
    };

    // Verify multi-chunk text splitting on incident_postmortem.md
    let md_sample = manifest
        .samples
        .iter()
        .find(|s| s.id == "text_incident_postmortem")
        .expect("incident postmortem sample");
    let md_bytes = md_sample.load_bytes(&base_dir).unwrap();
    let pre_md = preprocess_input(&md_bytes, Some(&md_sample.content_type), &cfg).unwrap();
    assert!(
        pre_md.chunks.len() >= 3,
        "expected >= 3 chunks for postmortem, got {}",
        pre_md.chunks.len()
    );

    // Verify high-res 1920x1080 PNG is downscaled to <= 1280px
    let hi_sample = manifest
        .samples
        .iter()
        .find(|s| s.id == "image_highres_board")
        .expect("highres_board sample");
    let hi_bytes = hi_sample.load_bytes(&base_dir).unwrap();
    let pre_img = preprocess_input(&hi_bytes, Some(&hi_sample.content_type), &cfg).unwrap();
    let img_payload = &pre_img.chunks[0].images[0];
    assert!(
        img_payload.width <= 1280 && img_payload.height <= 1280,
        "expected downscaled image <= 1280, got {}x{}",
        img_payload.width,
        img_payload.height
    );

    // Verify Union-Find entity resolution deduplicates 200 entities (50 distinct x 4 variants) cleanly & quickly
    let distinct_services = [
        "AuthGateway",
        "BillingLedger",
        "CacheProxy",
        "DataCatalog",
        "EdgeRouter",
        "FeatureStore",
        "GraphIndexer",
        "HealthMonitor",
        "IngestWorker",
        "JobScheduler",
        "KeyVault",
        "LogCollector",
        "MetricsAgent",
        "NotifyBroker",
        "OrderService",
        "PolicyEngine",
        "QueryPlanner",
        "RateLimiter",
        "SearchCluster",
        "TraceSink",
        "UserDirectory",
        "VideoEncoder",
        "WebhookRelay",
        "XmlParser",
        "YieldTracker",
        "ZoneManager",
        "AlertBridge",
        "BackupDaemon",
        "ConfigServer",
        "DeployRunner",
        "EventBus",
        "FileSpooler",
        "GeoResolver",
        "HookDispatcher",
        "ImageResizer",
        "JwtVerifier",
        "KafkaConsumer",
        "LoadBalancer",
        "MailSender",
        "NodeRegistry",
        "OauthProvider",
        "PdfExtractor",
        "QueueManager",
        "ReportBuilder",
        "SchemaRegistry",
        "TokenIssuer",
        "UploadHandler",
        "VaultUnsealer",
        "WorkflowHost",
        "ZipArchiver",
    ];
    let mut entities = Vec::with_capacity(200);
    let mut relations = Vec::with_capacity(100);
    for i in 0..200 {
        let group = i % distinct_services.len();
        let base_name = distinct_services[group];
        let mut props = BTreeMap::new();
        let name = match i / distinct_services.len() {
            0 => base_name.to_string(),
            1 => format!("  {}  ", base_name.to_lowercase()),
            2 => base_name.to_uppercase(),
            _ => format!(" {base_name} "),
        };
        props.insert("name".to_string(), Value::String(name));
        entities.push(Entity {
            typed_by_source: false,
            lineage: Default::default(),
            status: None,
            retracted_reason: None,
            id: format!("e_{i}"),
            entity_type: "Service".to_string(),
            properties: props,
            aliases: vec![],
            provenance: vec![Provenance {
                modality: Modality::Text,
                chunk_id: Some(i % 4),
                char_start: Some(0),
                char_end: Some(10),
                frame_index: None,
                start_ms: None,
                end_ms: None,
                evidence: None,
                bbox: None,
                verified: None,
                doc: Default::default(),
            }],
            confidence: None,
        });
        if i > 0 && i % 2 == 1 {
            relations.push(Relation {
                roles: Default::default(),
                lineage: Default::default(),
                status: None,
                retracted_reason: None,
                id: format!("r_{i}"),
                relation_type: "DEPENDS_ON".to_string(),
                source_id: format!("e_{}", i - 1),
                target_id: format!("e_{i}"),
                properties: BTreeMap::new(),
                provenance: vec![],
                confidence: None,
            });
        }
    }

    let started = Instant::now();
    let (merged_ents, merged_rels) = resolve_entities_and_relations(entities, relations);
    let elapsed_ms = started.elapsed().as_secs_f64() * 1000.0;

    assert_eq!(
        merged_ents.len(),
        distinct_services.len(),
        "200 entities with 4x duplicates must merge to 50"
    );
    assert!(!merged_rels.is_empty());
    assert!(
        elapsed_ms < 500.0,
        "entity resolution for 200 entities took {elapsed_ms:.2}ms (> 500ms)"
    );
}

#[tokio::test]
async fn test_concurrent_load_backpressure_stability() {
    let mut cfg = EngineConfig::default();
    cfg.limits.max_concurrent_requests = 4;
    cfg.limits.max_concurrent_ai_calls = 4;
    let engine = Arc::new(OntologyEngine::new(cfg).unwrap());
    engine.register_provider(
        Arc::new(DatasetBenchmarkProvider::new("load_mock", 20)),
        true,
    );

    let mut handles = Vec::new();
    for i in 0..16 {
        let eng = engine.clone();
        handles.push(tokio::spawn(async move {
            let payload =
                format!("Concurrent doc #{i}: 김철수 CTO가 Ontology Engine을 설계합니다.");
            eng.extract_sync(
                payload.as_bytes(),
                format!("doc_{i}.txt"),
                Some("text/plain".to_string()),
                ExtractionOptions {
                    schema_mode: SchemaMode::Auto,
                    output_format: OutputFormat::PropertyGraph,
                    ..Default::default()
                },
            )
            .await
        }));
    }

    let mut ok_count = 0usize;
    let mut backpressure_count = 0usize;
    for h in handles {
        match h.await.unwrap() {
            Ok(_) => ok_count += 1,
            Err(EngineError::TooManyRequests(_)) => backpressure_count += 1,
            Err(other) => panic!("unexpected error under concurrent load: {other}"),
        }
    }

    assert!(
        ok_count >= 4,
        "expected at least 4 succeeded requests, got {ok_count}"
    );
    assert!(
        backpressure_count > 0,
        "expected backpressure 429 when firing 16 concurrent requests against limit 4"
    );
    assert_eq!(ok_count + backpressure_count, 16);
}
