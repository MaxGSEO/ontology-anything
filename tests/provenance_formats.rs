//! Every output format keeps every source location of every fact, or says how many it
//! lost: the loss report counts locators and evidence quotes fact by fact. Offline, no
//! API key.

use std::collections::BTreeMap;
use std::process::{Command, Output};
use std::sync::Arc;

use axum::body::Body;
use axum::http::{Request, StatusCode};
use http_body_util::BodyExt;
use serde_json::{json, Value};
use tower::ServiceExt;

use ontology_engine::api::grpc::pb::ontology_service_client::OntologyServiceClient;
use ontology_engine::api::grpc::pb::ExtractOntologyRequest;
use ontology_engine::api::grpc::GrpcOntologyService;
use ontology_engine::api::{http, OntologyEngine};
use ontology_engine::config::EngineConfig;
use ontology_engine::ir::{Entity, ExtractionMeta, Modality, OntologyIR, Provenance, Relation};
use ontology_engine::provider::offline::OfflineProvider;
use ontology_engine::schema::{turtle, OntologySchema, OutputFormat, SchemaMode};
use ontology_engine::serializer::loss_report::{compute_loss_report, LossReport};
use ontology_engine::serializer::serialize_ir;

const P3: &str = "Alice joined Acme in 2024.";
const P9: &str = "Alice now leads the Berlin office.";
const WHEN: &str = "2024-05-01T10:00:00Z";

fn at_page(page: u32, quote: &str) -> Provenance {
    let mut p = Provenance::empty(Modality::Text);
    p.doc.page = Some(page);
    p.evidence = Some(quote.into());
    p.verified = Some(true);
    p
}

/// Alice, merged from page 3 and page 9 with a quote from each; Acme from page 3; and
/// a WORKS_AT relation read from a chat message posted at `WHEN`.
fn merged_ir() -> OntologyIR {
    let schema: OntologySchema = serde_json::from_value(json!({
        "entity_types": [{"name": "Person"}, {"name": "Company"}],
        "relation_types": [{"name": "WORKS_AT", "source": "Person", "target": "Company"}]
    }))
    .unwrap();
    let ent = |id: &str, ty: &str, name: &str, prov: Vec<Provenance>| Entity {
        typed_by_source: false,
        id: id.into(),
        entity_type: ty.into(),
        properties: BTreeMap::from([("name".to_string(), json!(name))]),
        aliases: Vec::new(),
        provenance: prov,
        confidence: Some(0.9),
        lineage: None,
        status: None,
        retracted_reason: None,
    };
    let mut chat = Provenance::empty(Modality::Text);
    chat.doc.timestamp = Some(WHEN.into());
    chat.evidence = Some(P3.into());
    chat.verified = Some(true);
    OntologyIR {
        meta: ExtractionMeta {
            source_encoding: None,
            source_encoding_method: None,
            entity_typing: None,
            schema_derived_from: None,
            schema_not_exported: None,
            schema_contradictions: Vec::new(),
            property_rule_added: Vec::new(),
            input_modality: Modality::Text,
            schema_mode: SchemaMode::Strict,
            extraction_strategy: "test".into(),
            provider: "test".into(),
            model_used: "test".into(),
            cache_hit: false,
            elapsed_ms: 1,
            tokens_in: None,
            tokens_out: None,
            cost_usd: Some(0.0),
            ai_calls: Some(0),
            route: Some("deterministic".into()),
            warnings: Vec::new(),
            partial: false,
            source_blake3: None,
            source_tags: Default::default(),
            verifier: None,
        },
        schema,
        entities: vec![
            ent(
                "e1",
                "Person",
                "Alice",
                vec![at_page(3, P3), at_page(9, P9)],
            ),
            ent("e2", "Company", "Acme", vec![at_page(3, P3)]),
        ],
        relations: vec![Relation {
            roles: Default::default(),
            id: "r1".into(),
            relation_type: "WORKS_AT".into(),
            source_id: "e1".into(),
            target_id: "e2".into(),
            properties: BTreeMap::new(),
            provenance: vec![chat],
            confidence: Some(0.8),
            lineage: None,
            status: None,
            retracted_reason: None,
        }],
        proposed_extensions: Default::default(),
        held: Vec::new(),
        passages: Vec::new(),
        glossary: Vec::new(),
        source: Default::default(),
    }
}

const ALL: [OutputFormat; 7] = [
    OutputFormat::PropertyGraph,
    OutputFormat::JsonLd,
    OutputFormat::Turtle,
    OutputFormat::GraphMl,
    OutputFormat::Neo4jCsv,
    OutputFormat::Mermaid,
    OutputFormat::AutoOntologyMcp,
];

/// The serialized output as one text: a text format's content or files, else the JSON.
fn text(v: &Value) -> String {
    if let Some(c) = v.get("content").and_then(Value::as_str) {
        return c.to_string();
    }
    if let Some(files) = v.get("files").and_then(Value::as_object) {
        return files
            .values()
            .filter_map(Value::as_str)
            .collect::<Vec<_>>()
            .join("\n");
    }
    v.to_string()
}

fn item<'a>(
    r: &'a LossReport,
    feature: &str,
) -> Option<&'a ontology_engine::serializer::loss_report::LossItem> {
    r.losses.iter().find(|l| l.feature == feature)
}

#[test]
fn every_format_writes_every_location_and_quote_of_merged_facts() {
    let ir = merged_ir();
    // Text formats: every place (and, but for Mermaid, every quote) is in the text.
    for format in [
        OutputFormat::Turtle,
        OutputFormat::GraphMl,
        OutputFormat::Neo4jCsv,
        OutputFormat::Mermaid,
    ] {
        let t = text(&serialize_ir(&ir, format));
        for place in ["page 3", "page 9", WHEN] {
            assert!(t.contains(place), "{format:?} lost {place}:\n{t}");
        }
        if format != OutputFormat::Mermaid {
            for quote in [P3, P9] {
                assert!(t.contains(quote), "{format:?} lost {quote:?}:\n{t}");
            }
        }
    }
    // JSON formats: each fact's provenance array holds every place and quote.
    let places = |prov: &Value| -> Vec<String> {
        prov.as_array()
            .unwrap()
            .iter()
            .map(|p| serde_json::from_value::<Provenance>(p.clone()).unwrap())
            .map(|p| format!("{} | {}", p.to_locator(), p.evidence.unwrap_or_default()))
            .collect()
    };
    let alice = [format!("page 3 | {P3}"), format!("page 9 | {P9}")];
    let works_at = [format!("{WHEN} | {P3}")];
    let pg = serialize_ir(&ir, OutputFormat::PropertyGraph);
    assert_eq!(places(&pg["entities"][0]["provenance"]), alice);
    assert_eq!(places(&pg["relations"][0]["provenance"]), works_at);
    let ld = serialize_ir(&ir, OutputFormat::JsonLd);
    let graph = ld["@graph"].as_array().unwrap();
    let alice_node = graph.iter().find(|n| n["entity_id"] == "e1").unwrap();
    assert_eq!(places(&alice_node["provenance"]), alice);
    let statement = graph
        .iter()
        .find(|n| n["@type"] == "rdf:Statement")
        .unwrap();
    assert_eq!(places(&statement["provenance"]), works_at);

    // Turtle: both places and both quotes of Alice, the relation's place on its statement,
    // and the text still reads with the schema reader.
    let ttl = text(&serialize_ir(&ir, OutputFormat::Turtle));
    let triples = turtle::parse_triples(&ttl).expect("valid Turtle");
    let objects = |pred: &str| -> Vec<(String, String)> {
        triples
            .iter()
            .filter(|(_, p, _)| p.ends_with(pred))
            .map(|(s, _, o)| (s.clone(), o.clone()))
            .collect()
    };
    let locators = objects("vocab:locator");
    let alice: Vec<&str> = locators
        .iter()
        .filter(|(s, _)| s.contains("entity:person_"))
        .map(|(_, o)| o.as_str())
        .collect();
    assert_eq!(alice, ["page 3", "page 9"], "{ttl}");
    assert!(
        locators
            .iter()
            .any(|(s, o)| s.contains("relation:rel_") && o == WHEN),
        "the statement carries its place: {ttl}"
    );
    let quotes: Vec<String> = objects("vocab:evidence")
        .into_iter()
        .filter(|(s, _)| s.contains("entity:person_"))
        .map(|(_, o)| o)
        .collect();
    assert_eq!(quotes, [P3, P9], "{ttl}");

    // GraphML and Neo4j CSV: every place and quote as a JSON list, on nodes and edges.
    let gml = text(&serialize_ir(&ir, OutputFormat::GraphMl));
    assert!(
        gml.contains(r#"<data key="n_locators">[&quot;page 3&quot;,&quot;page 9&quot;]</data>"#),
        "{gml}"
    );
    assert!(
        gml.contains(&format!(r#"<data key="e_locator">{WHEN}</data>"#)),
        "{gml}"
    );
    assert!(
        gml.contains(&format!(
            r#"<data key="e_locators">[&quot;{WHEN}&quot;]</data>"#
        )),
        "{gml}"
    );
    let csv = serialize_ir(&ir, OutputFormat::Neo4jCsv);
    let nodes = csv["files"]["nodes.csv"].as_str().unwrap();
    assert!(nodes.contains(r#""[""page 3"",""page 9""]""#), "{nodes}");
    assert!(
        nodes.contains(&format!(r#""[""{P3}"",""{P9}""]""#)),
        "{nodes}"
    );
    let rels = csv["files"]["relationships.csv"].as_str().unwrap();
    assert!(rels.contains(&format!(r#""[""{WHEN}""]""#)), "{rels}");

    // Mermaid: places as comments beside the lineage comments.
    let mmd = text(&serialize_ir(&ir, OutputFormat::Mermaid));
    assert!(
        mmd.lines()
            .any(|l| l.starts_with("%% provenance.n_person_") && l.ends_with(": page 3; page 9")),
        "{mmd}"
    );
    assert!(
        mmd.lines().any(|l| l.starts_with("%% provenance.n_person_")
            && l.contains("-WORKS_AT->")
            && l.ends_with(WHEN)),
        "{mmd}"
    );
}

#[test]
fn loss_report_counts_kept_locations_and_quotes_per_format() {
    let ir = merged_ir();
    for format in ALL {
        let r = compute_loss_report(&ir, format, &serialize_ir(&ir, format));
        assert_eq!(r.provenance_locators.total, 4, "{r:?}");
        assert_eq!(r.provenance_evidence.total, 4, "{r:?}");
        match format {
            OutputFormat::Mermaid => {
                assert_eq!(r.provenance_locators.kept, 4, "{r:?}");
                assert_eq!(r.provenance_evidence.kept, 0, "{r:?}");
                let lost = item(&r, "provenance_evidence").expect("quotes lost");
                assert_eq!((lost.count, lost.severity.as_str()), (4, "loss"));
                assert!(item(&r, "provenance_locators").is_none(), "{r:?}");
                assert!(!r.lossless && !r.preserves_provenance);
            }
            OutputFormat::AutoOntologyMcp => {
                // One `_locator` per record (page 3 of Alice, page 3 of Acme), none on relations.
                assert_eq!(r.provenance_locators.kept, 2, "{r:?}");
                // One quote per record and relation: Alice's page 9 quote is not carried.
                assert_eq!(r.provenance_evidence.kept, 3, "{r:?}");
                let lost = item(&r, "provenance_locators").expect("locators lost");
                assert_eq!((lost.count, lost.severity.as_str()), (2, "warning"));
                let lost = item(&r, "provenance_evidence").expect("quotes lost");
                assert_eq!((lost.count, lost.severity.as_str()), (1, "warning"));
                assert!(!r.lossless && !r.preserves_provenance);
            }
            _ => {
                assert_eq!(r.provenance_locators.kept, 4, "{format:?}: {r:?}");
                assert_eq!(r.provenance_evidence.kept, 4, "{format:?}: {r:?}");
                assert!(r.preserves_provenance && r.lossless, "{format:?}: {r:?}");
            }
        }
    }
}

#[test]
fn one_dropped_location_makes_the_report_lossy() {
    let ir = merged_ir();
    // Turtle without Alice's second place: the old "contains evidence" check passed this.
    let ttl = text(&serialize_ir(&ir, OutputFormat::Turtle));
    let cut = ttl.replace(" , \"page 9\"", "");
    assert_ne!(cut, ttl);
    assert!(cut.contains("evidence") && cut.contains("provenance") == ttl.contains("provenance"));
    let r = compute_loss_report(&ir, OutputFormat::Turtle, &Value::String(cut));
    assert!(!r.lossless && !r.preserves_provenance, "{r:?}");
    assert_eq!(r.provenance_locators.kept, 3);
    assert_eq!(item(&r, "provenance_locators").unwrap().count, 1, "{r:?}");

    // Neo4j CSV without the second place in Alice's `locators` cell.
    let mut csv = serialize_ir(&ir, OutputFormat::Neo4jCsv);
    let nodes = csv["files"]["nodes.csv"]
        .as_str()
        .unwrap()
        .replace(r#",""page 9"""#, "");
    csv["files"]["nodes.csv"] = json!(nodes);
    let r = compute_loss_report(&ir, OutputFormat::Neo4jCsv, &csv);
    assert!(!r.lossless, "{r:?}");
    assert_eq!(item(&r, "provenance_locators").unwrap().count, 1, "{r:?}");

    // A property graph without the page 9 provenance item.
    let mut pg = serialize_ir(&ir, OutputFormat::PropertyGraph);
    pg["entities"][0]["provenance"][1]["page"] = json!(3);
    let r = compute_loss_report(&ir, OutputFormat::PropertyGraph, &pg);
    assert_eq!(
        r.provenance_locators,
        ontology_engine::serializer::loss_report::Kept { kept: 3, total: 4 }
    );
    assert_eq!(item(&r, "provenance_locators").unwrap().count, 1, "{r:?}");
}

#[test]
fn old_graphml_keys_and_neo4j_columns_stay_as_they_were() {
    let ir = merged_ir();
    let gml = text(&serialize_ir(&ir, OutputFormat::GraphMl));
    for decl in [
        r#"<key id="n_type" for="node" attr.name="type" attr.type="string"/>"#,
        r#"<key id="n_evidence" for="node" attr.name="evidence" attr.type="string"/>"#,
        r#"<key id="n_locator" for="node" attr.name="locator" attr.type="string"/>"#,
        r#"<key id="e_type" for="edge" attr.name="type" attr.type="string"/>"#,
        r#"<key id="e_evidence" for="edge" attr.name="evidence" attr.type="string"/>"#,
        r#"<key id="n_locators" for="node" attr.name="locators" attr.type="string"/>"#,
        r#"<key id="n_evidences" for="node" attr.name="evidences" attr.type="string"/>"#,
        r#"<key id="e_locator" for="edge" attr.name="locator" attr.type="string"/>"#,
        r#"<key id="e_locators" for="edge" attr.name="locators" attr.type="string"/>"#,
        r#"<key id="e_evidences" for="edge" attr.name="evidences" attr.type="string"/>"#,
    ] {
        assert!(gml.contains(decl), "missing {decl}:\n{gml}");
    }
    // The single-value keys keep the first place and quote.
    assert!(
        gml.contains(r#"<data key="n_locator">page 3</data>"#),
        "{gml}"
    );
    assert!(
        gml.contains(&format!(r#"<data key="n_evidence">{P3}</data>"#)),
        "{gml}"
    );
    assert!(
        gml.contains(&format!(r#"<data key="e_evidence">{P3}</data>"#)),
        "{gml}"
    );

    let csv = serialize_ir(&ir, OutputFormat::Neo4jCsv);
    let nodes = csv["files"]["nodes.csv"].as_str().unwrap();
    let header = nodes.lines().next().unwrap();
    assert_eq!(
        header,
        "id:ID,:LABEL,aliases:string[],confidence:float,evidence,locator,source_blake3,strategy,models:string[],accepted_by,name,locators,evidences"
    );
    let alice = nodes.lines().find(|l| l.contains("Alice")).unwrap();
    assert!(alice.contains(&format!(",{P3},page 3,")), "{alice}");
    let rels = csv["files"]["relationships.csv"].as_str().unwrap();
    assert_eq!(
        rels.lines().next().unwrap(),
        ":START_ID,:END_ID,:TYPE,id,confidence:float,evidence,locator,source_blake3,strategy,models:string[],accepted_by,locators,evidences"
    );
    assert!(rels.contains(&format!(",{P3},{WHEN},")), "{rels}");
}

#[test]
fn turtle_statement_is_kept_for_a_relation_with_only_provenance() {
    let mut ir = merged_ir();
    ir.relations[0].confidence = None;
    let ttl = text(&serialize_ir(&ir, OutputFormat::Turtle));
    assert!(ttl.contains("a rdf:Statement"), "{ttl}");
    let r = compute_loss_report(&ir, OutputFormat::Turtle, &Value::String(ttl));
    assert!(r.lossless, "{r:?}");
    // A relation with no provenance and nothing else still gets no statement.
    ir.relations[0].provenance.clear();
    let ttl = text(&serialize_ir(&ir, OutputFormat::Turtle));
    assert!(!ttl.contains("rdf:Statement"), "{ttl}");
}

fn bin() -> Command {
    let mut c = Command::new(env!("CARGO_BIN_EXE_ontology-anything"));
    c.current_dir(env!("CARGO_MANIFEST_DIR"))
        .env_remove("OPENROUTER_API_KEY")
        .env_remove("ONTOLOGY_CONFIG")
        .env_remove("RUST_LOG");
    c
}

fn extract(format: &str, extra: &[&str]) -> Output {
    let mut args = vec![
        "extract",
        "examples/team.csv",
        "--offline",
        "--schema",
        "examples/team.schema.yaml",
        "-m",
        "strict",
        "-f",
        format,
    ];
    args.extend_from_slice(extra);
    let out = bin().args(&args).output().expect("binary runs");
    assert!(
        out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    out
}

/// stdout without the run's timing, which differs between two runs.
fn stable(out: &Output) -> String {
    String::from_utf8_lossy(&out.stdout)
        .lines()
        .filter(|l| !l.contains("elapsed_ms"))
        .collect::<Vec<_>>()
        .join("\n")
}

fn report_line(out: &Output) -> Value {
    let err = String::from_utf8_lossy(&out.stderr);
    let line = err
        .lines()
        .rev()
        .find(|l| l.starts_with('{'))
        .unwrap_or_else(|| panic!("no JSON report on stderr: {err}"));
    serde_json::from_str(line).unwrap()
}

#[test]
fn cli_loss_report_goes_to_stderr_and_leaves_stdout_alone() {
    for format in ["turtle", "mermaid"] {
        let plain = extract(format, &[]);
        let with = extract(format, &["--loss-report"]);
        assert_eq!(stable(&plain), stable(&with), "{format}: stdout changed");
        assert!(!String::from_utf8_lossy(&plain.stderr).contains("\"provenance_locators\""));
        let r = report_line(&with);
        assert_eq!(r["format"], format);
        let locators = &r["provenance_locators"];
        assert!(locators["total"].as_u64().unwrap() > 0, "{r}");
        assert_eq!(locators["kept"], locators["total"], "{r}");
        if format == "mermaid" {
            assert_eq!(r["lossless"], false, "{r}");
            assert_eq!(r["provenance_evidence"]["kept"], 0, "{r}");
        } else {
            assert_eq!(r["lossless"], true, "{r}");
        }
    }
    // JSON output: the report is not left in `meta`.
    let pg = extract("property_graph", &["--loss-report"]);
    let doc: Value = serde_json::from_slice(&pg.stdout).unwrap();
    assert!(doc["meta"].get("loss_report").is_none());
    assert_eq!(report_line(&pg)["format"], "property_graph");
}

fn options(format: &str, loss_report: bool) -> String {
    let schema = std::fs::read_to_string("examples/team.schema.yaml").unwrap();
    let mut o = json!({
        "schema_mode": "strict",
        "output_format": format,
        "ontology_schema": schema,
    });
    if loss_report {
        o["loss_report"] = json!(true);
    }
    o.to_string()
}

fn offline_engine() -> Arc<OntologyEngine> {
    let engine = Arc::new(OntologyEngine::new(EngineConfig::default()).unwrap());
    engine.register_provider(Arc::new(OfflineProvider), true);
    engine
}

#[tokio::test]
async fn http_and_grpc_return_meta_loss_report_only_when_asked() {
    let csv = std::fs::read("examples/team.csv").unwrap();
    let engine = offline_engine();
    let opts = |f: &str, on: bool| {
        ontology_engine::schema::ExtractionOptions::parse(&options(f, on)).unwrap()
    };
    let run = |format: &'static str, on: bool| {
        let engine = engine.clone();
        let csv = csv.clone();
        async move {
            let bytes = engine
                .extract_sync_json(
                    &csv,
                    "team.csv".into(),
                    Some("text/csv".into()),
                    opts(format, on),
                )
                .await
                .unwrap();
            serde_json::from_slice::<Value>(&bytes).unwrap()
        }
    };
    let without = |mut v: Value| {
        let m = v["meta"].as_object_mut().unwrap();
        for k in ["cache_hit", "elapsed_ms", "loss_report"] {
            m.remove(k);
        }
        v
    };
    let plain = run("turtle", false).await;
    assert!(plain["meta"].get("loss_report").is_none());
    // No report is cached yet: the run is redone, and the result cached under the same key.
    let asked = run("turtle", true).await;
    assert_eq!(asked["meta"]["cache_hit"], false);
    let report = asked["meta"]["loss_report"].clone();
    assert_eq!(report["format"], "turtle", "{asked}");
    assert_eq!(report["lossless"], true, "{report}");
    // Without the flag: the cached result, with no report in it.
    let again = run("turtle", false).await;
    assert_eq!(again["meta"]["cache_hit"], true);
    assert!(again["meta"].get("loss_report").is_none());
    assert_eq!(without(again), without(asked.clone()));
    // With the flag again: a cache hit that carries the cached report.
    let cached = run("turtle", true).await;
    assert_eq!(cached["meta"]["cache_hit"], true);
    assert_eq!(cached["meta"]["loss_report"], report);
    assert_eq!(without(cached), without(asked));
    // Off by default, and left out of the options JSON.
    assert!(!serde_json::to_string(&opts("turtle", false))
        .unwrap()
        .contains("loss_report"));

    // HTTP: a text format asked with loss_report comes back in its JSON envelope.
    let app = http::router(engine.clone());
    let boundary = "LOSSBOUNDARY";
    for (on, json_body) in [(false, false), (true, true)] {
        let mut body = Vec::new();
        body.extend_from_slice(format!("--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"team.csv\"\r\nContent-Type: text/csv\r\n\r\n").as_bytes());
        body.extend_from_slice(&csv);
        body.extend_from_slice(format!("\r\n--{boundary}\r\nContent-Disposition: form-data; name=\"options\"\r\nContent-Type: application/json\r\n\r\n{}\r\n--{boundary}--\r\n", options("mermaid", on)).as_bytes());
        let req = Request::builder()
            .method("POST")
            .uri("/v1/ontology/extract")
            .header(
                "content-type",
                format!("multipart/form-data; boundary={boundary}"),
            )
            .body(Body::from(body))
            .unwrap();
        let resp = app.clone().oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let bytes = resp.into_body().collect().await.unwrap().to_bytes();
        if json_body {
            let v: Value = serde_json::from_slice(&bytes).unwrap();
            let r = &v["meta"]["loss_report"];
            assert_eq!(r["format"], "mermaid", "{v}");
            assert_eq!(r["lossless"], false);
            assert!(v["content"].as_str().unwrap().contains("%% provenance."));
        } else {
            assert!(
                String::from_utf8_lossy(&bytes).starts_with("%% ontology-anything Mermaid export")
            );
        }
    }

    // gRPC: the options JSON flag puts the report in the result's meta.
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
    for (format, on) in [("auto_ontology_mcp", true), ("auto_ontology_mcp", false)] {
        let resp = client
            .extract_ontology(ExtractOntologyRequest {
                encoding: String::new(),
                data: csv.clone(),
                filename: "team.csv".into(),
                content_type: "text/csv".into(),
                options_json: options(format, on),
            })
            .await
            .unwrap()
            .into_inner();
        let v: Value = serde_json::from_str(&resp.result_json).unwrap();
        assert_eq!(v["meta"].get("loss_report").is_some(), on, "{format} {on}");
        if on {
            assert_eq!(v["meta"]["loss_report"]["format"], format);
        }
    }
    server.abort();
}
