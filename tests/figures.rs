//! Charts and diagrams on PDF text pages reach the vision path: their facts come back
//! merged with the page text, located by page, picture number and box, and traced to the
//! model that read the picture. Offline, the pictures are skipped with a warning and the
//! text is still read. No network: a scripted stand-in answers for the model.

use serde_json::Value;
use std::path::Path;
use std::process::Command;
use std::sync::Arc;

use ontology_engine::api::OntologyEngine;
use ontology_engine::bench::fixtures::{FixtureProvider, FIXTURE_MODEL};
use ontology_engine::config::EngineConfig;
use ontology_engine::schema::{ExtractionOptions, OutputFormat, SchemaMode};

const DIR: &str = "datasets/figures";

fn root() -> &'static Path {
    Path::new(env!("CARGO_MANIFEST_DIR"))
}

async fn extract(doc: &str, verifier: &str) -> Value {
    let mut cfg = EngineConfig::default();
    cfg.cache.max_entries = 0;
    let engine = Arc::new(OntologyEngine::new(cfg).unwrap());
    let fx = FixtureProvider::load(&root().join(DIR).join("fixtures.json")).unwrap();
    engine.register_provider(Arc::new(fx), true);
    let schema =
        ontology_engine::cli::load_schema(&root().join(DIR).join("charts/schema.json")).unwrap();
    let opts = ExtractionOptions {
        schema_mode: SchemaMode::Strict,
        output_format: OutputFormat::PropertyGraph,
        ontology_schema: Some(schema),
        verifier: verifier.to_string(),
        ..ExtractionOptions::for_request()
    };
    let bytes = std::fs::read(root().join(DIR).join("charts/test/files").join(doc)).unwrap();
    engine
        .extract_sync(
            &bytes,
            doc.to_string(),
            Some("application/pdf".into()),
            opts,
        )
        .await
        .unwrap()
}

fn entity<'a>(doc: &'a Value, name: &str) -> &'a Value {
    doc["entities"]
        .as_array()
        .unwrap()
        .iter()
        .find(|e| e["properties"]["name"] == name)
        .unwrap_or_else(|| panic!("no entity {name}: {}", doc["entities"]))
}

#[tokio::test]
async fn chart_facts_join_the_page_text_with_their_place_and_reader() {
    let doc = extract("figures_01.pdf", "").await;
    // From the page text.
    let group = entity(&doc, "Harborline Group");
    assert_eq!(group["provenance"][0]["page"], 1);
    // Only the org chart names the subsidiaries.
    let air = entity(&doc, "Harborline Air");
    let p = &air["provenance"][0];
    assert_eq!(p["modality"], "image");
    assert_eq!(p["page"], 1);
    assert_eq!(p["image"], 1);
    assert_eq!(p["image_bbox"], serde_json::json!([60, 380, 480, 224]));
    assert_eq!(air["lineage"]["accepted_by"], "vision_model");
    assert_eq!(air["lineage"]["models"][0], FIXTURE_MODEL);
    let subs = doc["relations"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|r| r["type"] == "SUBSIDIARY_OF")
        .count();
    assert_eq!(
        subs, 3,
        "the chart's three ownership edges: {}",
        doc["relations"]
    );
    // The vision model typed the chart's facts: the only warning is MOL-132's.
    let ws = doc["meta"]["warnings"].as_array().unwrap();
    assert!(
        ws.len() == 1 && ws[0].as_str().unwrap().contains("MOL-132"),
        "{}",
        doc["meta"]
    );
}

#[tokio::test]
async fn a_logo_on_every_page_never_reaches_the_model() {
    // figures_03 draws the logo on both pages and the partner map on page 2 only.
    let doc = extract("figures_03.pdf", "").await;
    let solenne = entity(&doc, "Solenne Grid");
    assert_eq!(solenne["provenance"][0]["page"], 2);
    assert_eq!(solenne["provenance"][0]["image"], 1);
}

#[tokio::test]
async fn pictures_are_not_text_claims_for_the_verifier() {
    // `fuzzy` re-checks text facts against the page text; chart facts pass through.
    let doc = extract("figures_02.pdf", "fuzzy").await;
    let p = entity(&doc, "Nimbus 7");
    assert_eq!(p["lineage"]["accepted_by"], "vision_model");
    assert_eq!(doc["meta"]["verifier"], "fuzzy");
}

#[test]
fn offline_skips_pictures_with_a_warning_and_keeps_going() {
    let out = Command::new(env!("CARGO_BIN_EXE_ontology-anything"))
        .current_dir(env!("CARGO_MANIFEST_DIR"))
        .env_remove("OPENROUTER_API_KEY")
        .env_remove("ONTOLOGY_CONFIG")
        .env_remove("RUST_LOG")
        .args([
            "extract",
            "datasets/figures/offline_table.pdf",
            "--offline",
            "--schema",
            "datasets/figures/charts/schema.json",
        ])
        .output()
        .unwrap();
    // Exit status 3 means a partial result: written, with what was skipped named.
    assert_eq!(
        out.status.code(),
        Some(3),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let v: Value = serde_json::from_slice(&out.stdout).unwrap();
    let w = v["meta"]["warnings"].to_string();
    assert!(
        w.contains("1 embedded picture") && w.contains("offline"),
        "{w}"
    );
    assert_eq!(v["meta"]["partial"], true);
    assert_eq!(v["meta"]["provider"], "offline");
}
