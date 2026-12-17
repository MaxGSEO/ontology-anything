//! Documents end to end: PDF, DOCX, PPTX, XLSX, EPUB and EML go through the engine,
//! and every fact keeps its page, slide, sheet/cells, chapter or e-mail part.
#![cfg(feature = "documents")]

#[path = "../crates/oa-convert/tests/fixtures/mod.rs"]
mod fixtures;

use axum::body::Body;
use axum::http::{Request, StatusCode};
use http_body_util::BodyExt;
use serde_json::{json, Value};
use std::io::Cursor;
use std::sync::Arc;
use tower::ServiceExt;

use ontology_engine::api::grpc::pb::ontology_service_client::OntologyServiceClient;
use ontology_engine::api::grpc::pb::ExtractOntologyRequest;
use ontology_engine::api::grpc::GrpcOntologyService;
use ontology_engine::api::{http, OntologyEngine};
use ontology_engine::config::{EngineConfig, PreprocessingConfig};
use ontology_engine::ir::Modality;
use ontology_engine::preprocess::{detect_modality, preprocess_parts};
use ontology_engine::provider::mock::MockModelProvider;
use ontology_engine::provider::offline::OfflineProvider;
use ontology_engine::schema::{ExtractionOptions, OntologySchema, OutputFormat, SchemaMode};

const NAMES: [&str; 3] = ["Alice Park", "Bob Lee", "Carol Diaz"];

fn person_schema() -> OntologySchema {
    serde_yaml::from_str("entity_types:\n  - name: Person\n    properties:\n      name: { type: string, required: true }\n    keys: [name]\n").unwrap()
}

/// Answers grounded_v2 prompts: text units naming a known person become Person facts;
/// an image is read as one OCR line about Carol Diaz.
fn engine() -> Arc<OntologyEngine> {
    let engine = Arc::new(OntologyEngine::new(EngineConfig::default()).unwrap());
    let mock = MockModelProvider::new("docmock").with_handler(|req, _| {
        if req.system_prompt.starts_with("GROUNDED_EXTRACT_IMAGE") {
            return Ok(
                "O|o1|10,10,200,20|Memo from Carol Diaz.\nE|e1|Person|Carol Diaz|o1\n".to_string(),
            );
        }
        let mut out = String::new();
        for line in req.user_prompt.lines() {
            let Some(rest) = line.strip_prefix("[s") else {
                continue;
            };
            let Some((n, text)) = rest.split_once("] ") else {
                continue;
            };
            for (k, name) in NAMES.iter().enumerate() {
                if text.contains(name) {
                    out.push_str(&format!("E|e{n}x{k}|Person|{name}|s{n}\n"));
                }
            }
        }
        Ok(if out.is_empty() {
            "NONE".to_string()
        } else {
            out
        })
    });
    engine.register_provider(Arc::new(mock), true);
    engine
}

fn opts(format: OutputFormat) -> ExtractionOptions {
    ExtractionOptions {
        schema_mode: SchemaMode::Strict,
        output_format: format,
        ontology_schema: Some(person_schema()),
        ..Default::default()
    }
}

async fn extract(
    engine: &Arc<OntologyEngine>,
    data: &[u8],
    name: &str,
    format: OutputFormat,
) -> Value {
    engine
        .extract_sync(data, name.to_string(), None, opts(format))
        .await
        .unwrap_or_else(|e| panic!("{name}: {e}"))
}

/// The first provenance of the entity with this name.
fn prov<'a>(doc: &'a Value, name: &str) -> &'a Value {
    let e = doc["entities"]
        .as_array()
        .unwrap()
        .iter()
        .find(|e| e["properties"]["name"] == name)
        .unwrap_or_else(|| panic!("no entity {name} in {doc:#}"));
    &e["provenance"][0]
}

#[tokio::test]
async fn pdf_pages_and_scanned_pages_keep_page_numbers() {
    let engine = engine();
    let pdf = fixtures::pdf(&[
        Some(&["Alice Park leads Project Atlas."]),
        None,
        Some(&["Bob Lee reviews the plan."]),
    ]);
    let doc = extract(&engine, &pdf, "plan.pdf", OutputFormat::PropertyGraph).await;
    assert_eq!(prov(&doc, "Alice Park")["page"], 1);
    assert_eq!(prov(&doc, "Bob Lee")["page"], 3);
    let carol = prov(&doc, "Carol Diaz");
    assert_eq!(
        carol["page"], 2,
        "scanned page went through the image path: {carol}"
    );
    assert_eq!(carol["modality"], "image");
    assert!(carol.get("frame_index").is_none());

    // The same locator reaches auto_ontology_mcp's `_locator`, and JSON-LD provenance.
    let mcp = extract(&engine, &pdf, "plan.pdf", OutputFormat::AutoOntologyMcp).await;
    let rows: Vec<&Value> = mcp["records"]
        .as_array()
        .unwrap()
        .iter()
        .flat_map(|r| r["records"].as_array().unwrap())
        .collect();
    let locators: Vec<&str> = rows.iter().filter_map(|r| r["_locator"].as_str()).collect();
    for want in ["page 1", "page 2", "page 3"] {
        assert!(locators.contains(&want), "{want} missing from {locators:?}");
    }
    let ld = extract(&engine, &pdf, "plan.pdf", OutputFormat::JsonLd).await;
    assert!(ld.to_string().contains("\"page\":3"), "{ld}");
}

#[tokio::test]
async fn docx_pptx_epub_and_eml_keep_their_locators() {
    let engine = engine();

    let docx = fixtures::docx(
        &[
            ("Heading1", "Overview"),
            ("", "Alice Park leads Project Atlas."),
        ],
        &[&["Bob Lee", "Reviewer"]],
    );
    let doc = extract(&engine, &docx, "brief.docx", OutputFormat::PropertyGraph).await;
    let p = prov(&doc, "Alice Park");
    assert_eq!(
        (p["paragraph"].as_u64(), p["section"].as_str()),
        (Some(2), Some("Overview"))
    );
    assert_eq!(prov(&doc, "Bob Lee")["paragraph"], 3);

    let pptx = fixtures::pptx(&[
        (&["Kickoff"], None),
        (&["Timeline"], Some("Bob Lee presents the dates.")),
    ]);
    let doc = extract(&engine, &pptx, "deck.pptx", OutputFormat::PropertyGraph).await;
    let p = prov(&doc, "Bob Lee");
    assert_eq!(
        (p["slide"].as_u64(), p["section"].as_str()),
        (Some(2), Some("notes"))
    );

    let epub = fixtures::epub(
        "Atlas",
        &[
            ("Origins", &["Nothing here."]),
            ("Growth", &["Carol Diaz joined in 2024."]),
        ],
    );
    let doc = extract(&engine, &epub, "book.epub", OutputFormat::PropertyGraph).await;
    let p = prov(&doc, "Carol Diaz");
    assert_eq!(
        (p["chapter"].as_u64(), p["section"].as_str()),
        (Some(2), Some("Growth"))
    );
    let mcp = extract(&engine, &epub, "book.epub", OutputFormat::AutoOntologyMcp).await;
    assert_eq!(
        mcp["source"]["title"], "Atlas",
        "document title fills the source title"
    );
    assert_eq!(mcp["concepts"][0]["locator"], "chapter 2, Growth");

    let eml = fixtures::eml().into_bytes();
    let doc = extract(&engine, &eml, "mail.eml", OutputFormat::AutoOntologyMcp).await;
    let rec = |name: &str| {
        doc["records"]
            .as_array()
            .unwrap()
            .iter()
            .flat_map(|r| r["records"].as_array().unwrap())
            .find(|r| r["name"] == name)
            .cloned()
            .unwrap()
    };
    assert_eq!(rec("Bob Lee")["_locator"], "headers");
    assert_eq!(doc["source"]["title"], "Q4 roadmap – Atlas");
    let pg = extract(&engine, &eml, "mail.eml", OutputFormat::PropertyGraph).await;
    let alice = &pg["entities"]
        .as_array()
        .unwrap()
        .iter()
        .find(|e| e["properties"]["name"] == "Alice Park")
        .unwrap()["provenance"];
    let sections: Vec<&str> = alice
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|p| p["section"].as_str())
        .collect();
    assert!(
        sections.contains(&"headers") && sections.contains(&"body"),
        "{sections:?}"
    );
}

#[tokio::test]
async fn hwp_and_hwpx_keep_their_locators() {
    let engine = engine();
    let paras: &[(&str, &str)] = &[
        ("Outline1", "Overview"),
        ("", "Alice Park leads Project Atlas."),
    ];
    let table: &[&[&str]] = &[&["Bob Lee", "Reviewer"]];
    let hwp = fixtures::hwp5(
        paras,
        table,
        fixtures::HwpOpts {
            compressed: true,
            ..Default::default()
        },
    );
    let hwpx = fixtures::hwpx("Atlas", paras, table);
    for (data, name) in [(hwp, "brief.hwp"), (hwpx, "brief.hwpx")] {
        let doc = extract(&engine, &data, name, OutputFormat::PropertyGraph).await;
        let p = prov(&doc, "Alice Park");
        assert_eq!(
            (p["paragraph"].as_u64(), p["section"].as_str()),
            (Some(2), Some("Overview")),
            "{name}"
        );
        assert_eq!(prov(&doc, "Bob Lee")["paragraph"], 3, "{name}");
    }
}

#[tokio::test]
async fn xlsx_tables_run_offline_with_sheet_and_cells() {
    let engine = Arc::new(OntologyEngine::new(EngineConfig::default()).unwrap());
    engine.register_provider(Arc::new(OfflineProvider), true);
    let csv = std::fs::read_to_string("examples/team.csv").unwrap();
    let rows: Vec<Vec<&str>> = csv.lines().map(|l| l.split(',').collect()).collect();
    let rows: Vec<&[&str]> = rows.iter().map(Vec::as_slice).collect();
    let xlsx = fixtures::xlsx(&[
        ("Team", &rows),
        (
            "Extra",
            &[
                &["person", "organization"],
                &["Mina Cho", "Core Platform Team"],
            ],
        ),
    ]);
    let schema =
        ontology_engine::cli::load_schema(std::path::Path::new("examples/team.schema.yaml"))
            .unwrap();
    let doc = engine
        .extract_sync(
            &xlsx,
            "team.xlsx".into(),
            None,
            ExtractionOptions {
                schema_mode: SchemaMode::Strict,
                ontology_schema: Some(schema),
                ..Default::default()
            },
        )
        .await
        .unwrap();
    assert_eq!(doc["meta"]["ai_calls"], 0);
    let p = prov(&doc, "Naru Sol");
    assert_eq!(p["sheet"], "Team");
    assert_eq!(p["cell_range"], "A1:E5");
    assert!(doc["relations"].as_array().unwrap().len() >= 8, "{doc:#}");
    assert!(doc["relations"][0]["provenance"][0]["sheet"].is_string());
    assert_eq!(prov(&doc, "Mina Cho")["sheet"], "Extra");
}

#[tokio::test]
async fn http_and_grpc_accept_document_uploads() {
    let engine = engine();
    let docx = fixtures::docx(&[("", "Alice Park leads Project Atlas.")], &[]);
    let options =
        json!({ "schema_mode": "strict", "ontology_schema": person_schema() }).to_string();

    let boundary = "DOCBOUNDARY";
    let mut body = Vec::new();
    body.extend_from_slice(format!("--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"brief.docx\"\r\nContent-Type: application/vnd.openxmlformats-officedocument.wordprocessingml.document\r\n\r\n").as_bytes());
    body.extend_from_slice(&docx);
    body.extend_from_slice(format!("\r\n--{boundary}\r\nContent-Disposition: form-data; name=\"options\"\r\n\r\n{options}\r\n--{boundary}--\r\n").as_bytes());
    let req = Request::builder()
        .method("POST")
        .uri("/v1/ontology/extract")
        .header(
            "content-type",
            format!("multipart/form-data; boundary={boundary}"),
        )
        .body(Body::from(body))
        .unwrap();
    let resp = http::router(engine.clone()).oneshot(req).await.unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let v: Value =
        serde_json::from_slice(&resp.into_body().collect().await.unwrap().to_bytes()).unwrap();
    assert_eq!(prov(&v, "Alice Park")["paragraph"], 1);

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
    let pdf = fixtures::pdf(&[Some(&["Bob Lee reviews the plan."])]);
    let resp = client
        .extract_ontology(ExtractOntologyRequest {
            encoding: String::new(),
            data: pdf,
            filename: "plan.pdf".into(),
            content_type: "application/pdf".into(),
            options_json: options,
        })
        .await
        .unwrap()
        .into_inner();
    let v: Value = serde_json::from_str(&resp.result_json).unwrap();
    assert_eq!(prov(&v, "Bob Lee")["page"], 1);
    server.abort();
}

#[test]
fn magic_bytes_pick_documents_and_new_image_formats() {
    let cfg = PreprocessingConfig::default();
    let ooxml = "application/vnd.openxmlformats-officedocument";
    let cases: Vec<(Vec<u8>, String)> = vec![
        (fixtures::pdf(&[Some(&["x y z"])]), "application/pdf".into()),
        (
            fixtures::docx(&[("", "a")], &[]),
            format!("{ooxml}.wordprocessingml.document"),
        ),
        (
            fixtures::pptx(&[(&["a"], None)]),
            format!("{ooxml}.presentationml.presentation"),
        ),
        (
            fixtures::xlsx(&[("S", &[&["a"]])]),
            format!("{ooxml}.spreadsheetml.sheet"),
        ),
        (
            fixtures::epub("t", &[("h", &["p"])]),
            "application/epub+zip".into(),
        ),
        (fixtures::eml().into_bytes(), "message/rfc822".into()),
        (
            fixtures::hwp5(&[("", "a")], &[], fixtures::HwpOpts::default()),
            "application/x-hwp".into(),
        ),
        (
            fixtures::hwpx("t", &[("", "a")], &[]),
            "application/hwp+zip".into(),
        ),
    ];
    for (data, mime) in cases {
        let (m, detected) = detect_modality(&data, None).unwrap();
        assert_eq!((m, detected.as_str()), (Modality::Text, mime.as_str()));
        // A misleading image claim is still refused.
        assert!(detect_modality(&data, Some("image/png")).is_err());
    }
    // Plain notes that open like a mail header stay text when claimed as text.
    let notes = b"From: me\nSubject: groceries\n\nmilk";
    assert_eq!(
        detect_modality(notes, Some("text/plain")).unwrap().1,
        "text/plain"
    );
    assert_eq!(
        detect_modality(b"BMW drives well.", None).unwrap().0,
        Modality::Text
    );
    // A plain ZIP is not a document: it is an archive whose files are read one by one.
    assert_eq!(
        detect_modality(&fixtures::zip_of(&[("a.txt", "x".into())]), None)
            .unwrap()
            .1,
        "application/zip"
    );

    for (fmt, mime) in [
        (image::ImageFormat::Gif, "image/gif"),
        (image::ImageFormat::Bmp, "image/bmp"),
        (image::ImageFormat::Tiff, "image/tiff"),
    ] {
        let img = image::DynamicImage::ImageRgb8(image::RgbImage::from_pixel(
            40,
            30,
            image::Rgb([200, 10, 10]),
        ));
        let mut bytes = Vec::new();
        img.write_to(&mut Cursor::new(&mut bytes), fmt).unwrap();
        assert_eq!(
            detect_modality(&bytes, None).unwrap(),
            (Modality::Image, mime.to_string())
        );
        let parts = preprocess_parts(&bytes, None, &cfg).unwrap();
        let out = &parts[0].input.chunks[0].images[0];
        assert_eq!(
            (out.mime_type.as_str(), out.width, out.height),
            ("image/png", 40, 30)
        );
    }
}

#[test]
fn a_mixed_pdf_splits_into_text_and_image_parts() {
    let cfg = PreprocessingConfig::default();
    let parts =
        preprocess_parts(&fixtures::pdf(&[Some(&["Alice Park."]), None]), None, &cfg).unwrap();
    assert_eq!(parts.len(), 2);
    assert_eq!(parts[0].input.modality, Modality::Text);
    assert_eq!(parts[0].input.chunks[0].provenance.doc.page, Some(1));
    assert_eq!(parts[1].input.modality, Modality::Image);
    assert_eq!(parts[1].input.chunks[0].provenance.doc.page, Some(2));
}
