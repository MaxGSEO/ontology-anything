//! Who typed each entity, for Meta Ontology Lean's AI-typed cases rule (MOL-132,
//! meta-ontology-lean `6fabc1e8`). `property_graph` 1.5 writes `by` on every entity:
//! `source` when a table, SQL, RDF or the user's schema gave the type, `ai:<model>` when a
//! model chose it, also when its quote passed `exact_quote_verifier`. MOL lets a case
//! with an AI actor test a 'same' mapping but never ground a match, so a model's typing
//! must not read as independent evidence. Offline: tables need no model, and the model
//! paths use the mock provider. No network, no API key.

use serde_json::{json, Value};
use std::process::Command;
use std::sync::Arc;

use ontology_engine::api::OntologyEngine;
use ontology_engine::config::EngineConfig;
use ontology_engine::pipeline::grounded_v2::{GroundedV2Config, GroundedV2Strategy};
use ontology_engine::provider::mock::MockModelProvider;
use ontology_engine::provider::CompletionRequest;
use ontology_engine::schema::{
    EntityTypingOptions, ExtractionOptions, OntologySchema, OutputFormat, SchemaMode,
};

/// MOL's `isAiActor` (`MetaOntology/Read/Workspace.lean`), copied from its rule: the value
/// lowercased and trimmed is one of these words...
const AI_WORDS: [&str; 4] = ["ai", "agent", "llm", "model"];
/// ...or starts with one of these prefixes. Anything else is not AI.
const AI_PREFIXES: [&str; 2] = ["ai:", "agent:"];

fn is_ai_actor(by: &str) -> bool {
    let s = by.trim().to_lowercase();
    AI_WORDS.contains(&s.as_str()) || AI_PREFIXES.iter().any(|p| s.starts_with(p))
}

/// The copied rule says what MOL says on the values its rule names.
#[test]
fn the_copied_rule_reads_actors_as_mol_does() {
    for (by, ai) in [
        ("ai:gpt-5", true),
        ("AI", true),
        ("  llm ", true),
        ("model", true),
        ("Agent:reviewer", true),
        ("agent", true),
        ("source", false),
        ("human", false),
        ("aimodel", false),
        ("", false),
    ] {
        assert_eq!(is_ai_actor(by), ai, "{by:?}");
    }
}

fn cli(args: &[&str]) -> Value {
    let out = Command::new(env!("CARGO_BIN_EXE_ontology-anything"))
        .current_dir(env!("CARGO_MANIFEST_DIR"))
        .env_remove("OPENROUTER_API_KEY")
        .env_remove("ONTOLOGY_CONFIG")
        .env_remove("ONTOLOGY_DEFAULT_STRATEGY")
        .env_remove("RUST_LOG")
        .arg("extract")
        .args(args)
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "{args:?}: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    serde_json::from_slice(&out.stdout).expect("stdout is JSON")
}

fn entities(doc: &Value) -> &Vec<Value> {
    let e = doc["entities"].as_array().expect("entities");
    assert!(!e.is_empty(), "no entities: {doc:#}");
    e
}

fn mol_warnings(doc: &Value) -> usize {
    doc["meta"]["warnings"].as_array().map_or(0, |w| {
        w.iter()
            .filter(|w| w.to_string().contains("MOL-132"))
            .count()
    })
}

/// A table read offline is typed by its own header or the user's schema: every entity
/// is `source`, MOL reads none as AI, and the run says nothing about it. Rewriting the
/// check (`--verifier fuzzy|off`) does not make a table row a model's answer.
#[test]
fn an_offline_table_is_typed_by_the_source() {
    let runs = [
        vec!["examples/team.csv", "--offline"],
        vec![
            "examples/team.csv",
            "--schema",
            "examples/team.schema.yaml",
            "--offline",
        ],
        vec![
            "examples/team.csv",
            "--schema",
            "examples/team.schema.yaml",
            "--offline",
            "--verifier",
            "fuzzy",
        ],
        vec![
            "examples/team.csv",
            "--schema",
            "examples/team.schema.yaml",
            "--offline",
            "--verifier",
            "off",
        ],
    ];
    for args in runs {
        let doc = cli(&args);
        assert_eq!(doc["meta"]["contract_version"], "1.5");
        for e in entities(&doc) {
            assert_eq!(e["by"], "source", "{args:?}: {e}");
            assert!(!is_ai_actor(e["by"].as_str().unwrap()));
        }
        assert!(
            doc["meta"].get("entity_typed_by").is_none(),
            "{args:?}: {}",
            doc["meta"]
        );
        assert_eq!(mol_warnings(&doc), 0, "{args:?}: {}", doc["meta"]);
    }
    // Headers matched by the schema-driven path, whose lineage names the run's model
    // (`offline/none`) and not `deterministic`.
    for verifier in ["exact", "fuzzy", "off"] {
        let doc = cli(&[
            "tests/fixtures/header_matching/exact.csv",
            "--schema",
            "tests/fixtures/header_matching/schema.yaml",
            "--offline",
            "--verifier",
            verifier,
        ]);
        for e in entities(&doc) {
            assert_eq!(e["by"], "source", "{verifier}: {e}");
        }
        assert!(doc["meta"].get("entity_typed_by").is_none(), "{verifier}");
    }
    // auto-ontology-mcp loses nothing either: a record without `by` reads as not AI.
    let aom = cli(&[
        "examples/team.csv",
        "--offline",
        "-f",
        "auto_ontology_mcp",
        "--loss-report",
    ]);
    let losses = aom["meta"]["loss_report"]["losses"].to_string();
    assert!(!losses.contains("entity_typed_by"), "{losses}");
}

const TEXT: &str = "Mina Park joined Lumen Labs as CTO in 2021. Lumen Labs is based in Busan.";

const SCHEMA: &str = "entity_types:
  - name: Person
    properties: { name: { type: string }, role: { type: string } }
    keys: [name]
  - name: Organization
    properties: { name: { type: string } }
    keys: [name]
  - name: Location
    properties: { name: { type: string } }
    keys: [name]
relation_types:
  - { name: WORKS_FOR, source: Person, target: Organization }
";

/// The `[sN]` id of the unit holding `needle` in a grounded_v2 prompt.
fn sid(prompt: &str, needle: &str) -> String {
    prompt
        .lines()
        .find(|l| l.starts_with("[s") && l.contains(needle))
        .and_then(|l| l[1..].split(']').next())
        .unwrap_or("s999")
        .to_string()
}

/// A model that types three things and quotes the sentence each is in.
fn text_model(req: &CompletionRequest, _: usize) -> ontology_engine::error::Result<String> {
    let p = &req.user_prompt;
    let (s1, s2) = (sid(p, "Mina Park joined"), sid(p, "based in Busan"));
    Ok(format!(
        "E|e1|Person|Mina Park|{s1}|role=CTO\n\
         E|e2|Organization|Lumen Labs|{s1}\n\
         E|e3|Location|Busan|{s2}\n\
         R|WORKS_FOR|e1|e2|{s1}\n"
    ))
}

async fn text_run(format: OutputFormat) -> Value {
    let engine = Arc::new(OntologyEngine::new(EngineConfig::default()).unwrap());
    engine.register_provider(
        Arc::new(MockModelProvider::new("mock").with_handler(text_model)),
        true,
    );
    engine.register_strategy(Arc::new(GroundedV2Strategy::new(
        GroundedV2Config::default(),
    )));
    let schema: OntologySchema = serde_yaml::from_str(SCHEMA).unwrap();
    engine
        .extract_sync(
            TEXT.as_bytes(),
            "doc.txt".into(),
            Some("text/plain".into()),
            ExtractionOptions {
                schema_mode: SchemaMode::Strict,
                output_format: format,
                extraction_strategy: "grounded_v2".into(),
                ontology_schema: Some(schema),
                loss_report: format == OutputFormat::AutoOntologyMcp,
                ..Default::default()
            },
        )
        .await
        .expect("extraction")
}

/// A model's entity is `ai:<model>` even when `exact_quote_verifier` accepted it: the
/// quote shows the name is in the text, not that the model chose the right type.
#[tokio::test]
async fn model_typed_text_is_ai_even_with_a_verified_quote() {
    let doc = text_run(OutputFormat::PropertyGraph).await;
    let ents = entities(&doc);
    let mut verified = 0;
    for e in ents {
        let by = e["by"].as_str().unwrap_or_else(|| panic!("no by: {e}"));
        assert!(by.starts_with("ai:"), "{e}");
        assert_eq!(
            by,
            format!("ai:{}", e["lineage"]["models"][0].as_str().unwrap())
        );
        assert!(is_ai_actor(by), "{by}");
        if e["lineage"]["accepted_by"] == "exact_quote_verifier" {
            verified += 1;
        }
    }
    assert!(verified > 0, "no quote-verified entity: {doc:#}");
    assert_eq!(
        doc["meta"]["entity_typed_by"],
        json!({"ai": ents.len(), "source": 0})
    );
    assert_eq!(mol_warnings(&doc), 1, "{}", doc["meta"]);

    // auto-ontology-mcp's add_records has no field for it: the loss report says so.
    let aom = text_run(OutputFormat::AutoOntologyMcp).await;
    let losses = aom["meta"]["loss_report"]["losses"].as_array().unwrap();
    let lost = losses
        .iter()
        .find(|l| l["feature"] == "entity_typed_by")
        .unwrap_or_else(|| panic!("{losses:#?}"));
    assert_eq!(lost["count"], ents.len());
    assert_eq!(lost["severity"], "info");
}

/// An entity-typing run (MOL-118, `meta.entity_typing`) is a model putting things into
/// classes: every entity it writes is `ai:<model>`.
#[tokio::test]
async fn an_entity_typing_run_is_typed_by_its_model() {
    let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/entity_typing");
    let mock = MockModelProvider::new("typing_mock").with_handler(|req, _| {
        let things: Vec<Value> = [
            ("dblp:pid/000/0001", "Author"),
            ("person:jane-roe", "Reviewer"),
            ("event:xconf-2023", "Conference"),
        ]
        .into_iter()
        .filter(|(k, _)| req.user_prompt.contains(&format!("\"{k}\"")))
        .map(|(k, c)| json!({"key": k, "classes": [c]}))
        .collect();
        Ok(json!({ "things": things }).to_string())
    });
    let engine = Arc::new(OntologyEngine::new(EngineConfig::default()).unwrap());
    engine.register_provider(Arc::new(mock), true);
    let schema =
        ontology_engine::cli::load_schema(std::path::Path::new(&format!("{dir}/conference.owl")))
            .unwrap();
    let doc = engine
        .extract_sync(
            &std::fs::read(format!("{dir}/entities.json")).unwrap(),
            "entities.json".into(),
            Some("application/json".into()),
            ExtractionOptions {
                ontology_schema: Some(schema),
                schema_mode: SchemaMode::Hybrid,
                entity_typing: Some(EntityTypingOptions { batch_size: None }),
                ..ExtractionOptions::for_request()
            },
        )
        .await
        .unwrap();
    assert!(doc["meta"]["entity_typing"].is_object(), "{}", doc["meta"]);
    let ents = entities(&doc);
    assert_eq!(ents.len(), 3, "{doc:#}");
    for e in ents {
        assert_eq!(e["by"], "ai:mock/ontology-v1", "{e}");
        assert!(is_ai_actor(e["by"].as_str().unwrap()));
    }
    assert_eq!(
        doc["meta"]["entity_typed_by"],
        json!({"ai": 3, "source": 0})
    );
    assert_eq!(mol_warnings(&doc), 1, "{}", doc["meta"]);
}

/// One document with a table and prose: the table's rows are typed by their headers and
/// the schema (`source`), the prose by the model (`ai:`), and one named in both is
/// `source`. A verifier rewrites `accepted_by` but not who typed the entity.
#[tokio::test]
async fn table_rows_stay_source_next_to_prose_a_model_read() {
    const DOC: &str = "# Staff\n\n\
        | name | role |\n|---|---|\n| Mina Park | CTO |\n| Ben Cho | Engineer |\n\n\
        Lumen Labs hired Mina Park in 2021. Dana Reed advises the company.\n";
    for verifier in ["exact", "fuzzy", "off"] {
        let engine = Arc::new(OntologyEngine::new(EngineConfig::default()).unwrap());
        engine.register_provider(
            Arc::new(MockModelProvider::new("mock").with_handler(|_, _| {
                Ok(json!({
                    "entities": [
                        {"id": "a", "type": "Organization", "properties": {"name": "Lumen Labs"},
                         "quote": "Lumen Labs hired Mina Park in 2021."},
                        {"id": "b", "type": "Person", "properties": {"name": "Mina Park"},
                         "quote": "Lumen Labs hired Mina Park in 2021."},
                        {"id": "c", "type": "Person", "properties": {"name": "Dana Reed"},
                         "quote": "Dana Reed advises the company."}
                    ],
                    "relations": []
                })
                .to_string())
            })),
            true,
        );
        let schema: OntologySchema = serde_yaml::from_str(SCHEMA).unwrap();
        let doc = engine
            .extract_sync(
                DOC.as_bytes(),
                "staff.md".into(),
                Some("text/markdown".into()),
                ExtractionOptions {
                    schema_mode: SchemaMode::Strict,
                    ontology_schema: Some(schema),
                    verifier: verifier.into(),
                    ..ExtractionOptions::for_request()
                },
            )
            .await
            .unwrap();
        let mut by: Vec<(&str, &str)> = entities(&doc)
            .iter()
            .map(|e| {
                (
                    e["properties"]["name"].as_str().unwrap(),
                    e["by"].as_str().unwrap(),
                )
            })
            .collect();
        by.sort_unstable();
        assert_eq!(
            by,
            [
                ("Ben Cho", "source"),
                ("Dana Reed", "ai:mock/ontology-v1"),
                ("Lumen Labs", "ai:mock/ontology-v1"),
                ("Mina Park", "source"),
            ],
            "{verifier}: {doc:#}"
        );
        assert_eq!(
            doc["meta"]["entity_typed_by"],
            json!({"ai": 2, "source": 2})
        );
    }
}
