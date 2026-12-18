//! `--known-entities` (and `known_entities` in API options): an extracted entity that
//! matches a known one comes out under the known name, with the known keys and the id
//! they derive, in every document and from every strategy. Offline, no API key.

use axum::body::Body;
use axum::http::{Request, StatusCode};
use http_body_util::BodyExt;
use serde_json::{json, Value};
use std::path::Path;
use std::process::Command;
use std::sync::Arc;
use tower::ServiceExt;

use ontology_engine::api::{http, OntologyEngine};
use ontology_engine::config::EngineConfig;
use ontology_engine::ir::stable_entity_id;
use ontology_engine::provider::offline::OfflineProvider;

const KNOWN_YAML: &str = "\
- type: Organization
  name: Acme Corporation
  aliases: [Acme Corp, ACME]
  keys: {ticker: ACME}
";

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

fn entity<'a>(pg: &'a Value, ty: &str, name: &str) -> &'a Value {
    pg["entities"]
        .as_array()
        .unwrap()
        .iter()
        .find(|e| e["type"] == ty && e["properties"]["name"] == name)
        .unwrap_or_else(|| panic!("no {ty} {name} in {pg}"))
}

fn write_docs(dir: &Path) -> Vec<String> {
    let header = "person,role,project,language,organization\n";
    [
        "Alex Chen,CTO,Ontology Engine,Rust,Acme Corp\nPriya Natarajan,Staff Engineer,Evidence Verifier,Rust,Core Platform Team\n",
        "Mateo Alvarez,ML Infra Lead,OpenRouter Adapter,Rust,Core Platform Team\nNaru Sol,Designer,Review Console,TypeScript,ACME  corp.\n",
    ]
    .iter()
    .enumerate()
    .map(|(i, d)| {
        let p = dir.join(format!("doc{i}.csv"));
        std::fs::write(&p, format!("{header}{d}")).unwrap();
        p.to_str().unwrap().to_string()
    })
    .collect()
}

#[test]
fn known_entities_give_one_name_key_and_id_across_documents() {
    let dir = tempfile::tempdir().unwrap();
    let known = dir.path().join("known.yaml");
    std::fs::write(&known, KNOWN_YAML).unwrap();
    let known = known.to_str().unwrap();
    let docs = write_docs(dir.path());
    let want_id = stable_entity_id("Organization", "Acme Corporation");

    let mut records = Vec::new();
    for (doc, surface) in docs.iter().zip(["Acme Corp", "ACME  corp."]) {
        let base = [
            doc.as_str(),
            "--schema",
            "examples/team.schema.yaml",
            "--offline",
            "--known-entities",
            known,
        ];
        let pg = cli(&base);
        let acme = entity(&pg, "Organization", "Acme Corporation");
        assert_eq!(acme["id"], want_id.as_str(), "{doc}");
        assert_eq!(acme["properties"]["ticker"], "ACME");
        assert!(
            acme["aliases"]
                .as_array()
                .unwrap()
                .iter()
                .any(|a| a == surface),
            "surface form kept as an alias: {acme}"
        );
        // Relations follow the new id.
        assert!(pg["relations"]
            .as_array()
            .unwrap()
            .iter()
            .any(|r| r["type"] == "WORKS_AT" && r["target_id"] == want_id.as_str()));
        let ids: Vec<&str> = pg["entities"]
            .as_array()
            .unwrap()
            .iter()
            .map(|e| e["id"].as_str().unwrap())
            .collect();
        for r in pg["relations"].as_array().unwrap() {
            assert!(ids.contains(&r["source_id"].as_str().unwrap()));
            assert!(ids.contains(&r["target_id"].as_str().unwrap()));
        }
        // Unknown entities are left as they were.
        entity(&pg, "Organization", "Core Platform Team");

        let mut args = base.to_vec();
        args.extend(["-f", "auto_ontology_mcp"]);
        let aom = cli(&args);
        let row = aom["records"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|r| r["entity"] == "Organization")
            .flat_map(|r| r["records"].as_array().unwrap())
            .find(|r| r["ticker"] == "ACME")
            .cloned()
            .expect("Acme record");
        records.push((row["name"].clone(), row["ticker"].clone()));
    }
    // Identical upsert keys from both documents.
    assert_eq!(records[0], records[1]);
    assert_eq!(records[0].0, "Acme Corporation");
}

#[test]
fn known_entities_apply_to_plugin_strategies_too() {
    let dir = tempfile::tempdir().unwrap();
    let notes = dir.path().join("notes.txt");
    std::fs::write(
        &notes,
        "Alex Chen met ACME Corp in Berlin. Acme Corp hired Alex Chen.",
    )
    .unwrap();
    let known = dir.path().join("known.json");
    std::fs::write(
        &known,
        json!([{"type": "Thing", "name": "Acme Corporation", "aliases": ["Acme Corp"]}])
            .to_string(),
    )
    .unwrap();
    let pg = cli(&[
        notes.to_str().unwrap(),
        "--strategy",
        "examples/plugins/cooccurrence.py",
        "--known-entities",
        known.to_str().unwrap(),
    ]);
    let acmes: Vec<&Value> = pg["entities"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|e| e["properties"]["name"] == "Acme Corporation")
        .collect();
    assert_eq!(acmes.len(), 1, "both surface forms merge into one: {pg}");
    let acme = acmes[0];
    assert_eq!(
        acme["id"],
        stable_entity_id("Thing", "Acme Corporation").as_str()
    );
    let aliases = acme["aliases"].as_array().unwrap();
    assert!(aliases.iter().any(|a| a == "ACME Corp") && aliases.iter().any(|a| a == "Acme Corp"));
    assert!(pg["relations"]
        .as_array()
        .unwrap()
        .iter()
        .any(|r| r["target_id"] == acme["id"] || r["source_id"] == acme["id"]));
}

#[test]
fn a_bad_known_entities_file_fails_clearly() {
    let dir = tempfile::tempdir().unwrap();
    let bad = dir.path().join("bad.json");
    std::fs::write(&bad, r#"[{"name": "Acme"}]"#).unwrap();
    let out = Command::new(env!("CARGO_BIN_EXE_ontology-anything"))
        .current_dir(env!("CARGO_MANIFEST_DIR"))
        .env_remove("OPENROUTER_API_KEY")
        .args([
            "extract",
            "examples/team.csv",
            "--schema",
            "examples/team.schema.yaml",
            "--offline",
            "--known-entities",
            bad.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(!out.status.success());
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(err.contains("type"), "{err}");
}

#[tokio::test]
async fn known_entities_work_through_http_options() {
    let engine = Arc::new(OntologyEngine::new(EngineConfig::default()).unwrap());
    engine.register_provider(Arc::new(OfflineProvider), true);
    let app = http::router(engine);
    let schema: Value =
        serde_yaml::from_str(&std::fs::read_to_string("examples/team.schema.yaml").unwrap())
            .unwrap();
    let csv =
        "person,role,project,language,organization\nAlex Chen,CTO,Ontology Engine,Rust,acme corp\n";

    let ask = |known: Value| {
        let opts = json!({
            "schema_mode": "hybrid",
            "ontology_schema": schema,
            "known_entities": known,
        })
        .to_string();
        let boundary = "KNOWNBOUNDARY";
        let body = format!(
            "--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"team.csv\"\r\n\
             Content-Type: text/csv\r\n\r\n{csv}\r\n--{boundary}\r\nContent-Disposition: form-data; \
             name=\"options\"\r\n\r\n{opts}\r\n--{boundary}--\r\n"
        );
        Request::builder()
            .method("POST")
            .uri("/v1/ontology/extract")
            .header(
                "content-type",
                format!("multipart/form-data; boundary={boundary}"),
            )
            .body(Body::from(body))
            .unwrap()
    };

    let known = serde_yaml::from_str::<Value>(KNOWN_YAML).unwrap();
    let resp = app.clone().oneshot(ask(known)).await.unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let pg: Value =
        serde_json::from_slice(&resp.into_body().collect().await.unwrap().to_bytes()).unwrap();
    let acme = entity(&pg, "Organization", "Acme Corporation");
    assert_eq!(
        acme["id"],
        stable_entity_id("Organization", "Acme Corporation").as_str()
    );

    // Another list is another result, not a cached copy of the first.
    let resp = app.clone().oneshot(ask(json!([]))).await.unwrap();
    let pg: Value =
        serde_json::from_slice(&resp.into_body().collect().await.unwrap().to_bytes()).unwrap();
    entity(&pg, "Organization", "acme corp");

    // A malformed list is a 400.
    let resp = app.oneshot(ask(json!([{"name": "x"}]))).await.unwrap();
    assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
}

#[test]
fn known_entities_reads_wrapped_export_ontology_tool_reply() {
    let dir = tempfile::tempdir().unwrap();
    let inner_json = json!({
        "format": "auto-ontology-mcp/v1",
        "terms": [],
        "known_entities": [
            {
                "type": "Organization",
                "name": "Acme Corporation",
                "aliases": ["Acme Corp", "ACME"],
                "keys": {"ticker": "ACME"}
            }
        ]
    });
    let reply_json = json!({
        "format": "json",
        "document": inner_json.to_string()
    });
    let json_path = dir.path().join("export_reply.json");
    std::fs::write(&json_path, reply_json.to_string()).unwrap();

    let docs = write_docs(dir.path());
    let pg = cli(&[
        docs[0].as_str(),
        "--schema",
        "examples/team.schema.yaml",
        "--offline",
        "--known-entities",
        json_path.to_str().unwrap(),
    ]);
    let want_id = stable_entity_id("Organization", "Acme Corporation");
    let acme = entity(&pg, "Organization", "Acme Corporation");
    assert_eq!(acme["id"], want_id.as_str());
    assert_eq!(acme["properties"]["ticker"], "ACME");

    // YAML-wrapped export_ontology(known_entities=true) reply also works through API options.
    let inner_yaml = format!("format: auto-ontology-mcp/v1\nknown_entities:\n{KNOWN_YAML}");
    let reply_yaml = json!({
        "format": "yaml",
        "document": inner_yaml
    });
    let opts = ontology_engine::schema::ExtractionOptions::parse(
        &json!({ "known_entities": reply_yaml }).to_string(),
    )
    .unwrap();
    assert_eq!(opts.known_entities.len(), 1);
    assert_eq!(opts.known_entities[0].name, "Acme Corporation");
    assert_eq!(opts.known_entities[0].entity_type, "Organization");
}

#[test]
fn meta_ontology_known_entities_and_concepts_json_apply_via_cli_and_api() {
    let known_entities_json = json!({
        "format": "ontology-anything-known-entities",
        "version": "0.1.0",
        "count": 1,
        "entities": [
            {
                "name": "Acme Corporation",
                "entity_type": "Organization",
                "canonical_key": "org-acme-001",
                "aliases": ["Acme Corp", "ACME"],
                "sources": ["sales", "billing"]
            }
        ]
    });

    let concepts_json = json!({
        "format": "meta-ontology-concepts/v1",
        "ontology_anything_schema": {
            "name": "meta_ontology_shared_schema",
            "version": "0.1.0",
            "description": "Shared schema",
            "entity_types": [
                {
                    "name": "Organization",
                    "iri": "urn:meta-ontology:shared:Organization",
                    "attributes": [
                        {"name": "key", "data_type": "string", "required": true, "is_key": true}
                    ]
                }
            ],
            "relation_types": []
        },
        "known_entities": known_entities_json
    });

    // API options parsing for both standalone known_entities.json and combined concepts.json.
    for (label, doc) in [
        ("known_entities.json", &known_entities_json),
        ("concepts.json", &concepts_json),
    ] {
        let parsed = ontology_engine::schema::known_entities_from_value(doc.clone())
            .unwrap_or_else(|e| panic!("{label}: {e}"));
        assert_eq!(parsed.len(), 1);
        assert_eq!(parsed[0].entity_type, "Organization");
        assert_eq!(parsed[0].name, "Acme Corporation");
        assert_eq!(parsed[0].canonical_key.as_deref(), Some("org-acme-001"));
        assert_eq!(parsed[0].sources, ["sales", "billing"]);

        let opts = ontology_engine::schema::ExtractionOptions::parse(
            &json!({ "known_entities": doc }).to_string(),
        )
        .unwrap_or_else(|e| panic!("{label} via API options: {e}"));
        assert_eq!(opts.known_entities.len(), 1);
        assert_eq!(opts.known_entities[0].entity_type, "Organization");
    }

    // CLI `--known-entities` applies both files consistently and injects `canonical_key`.
    let dir = tempfile::tempdir().unwrap();
    let docs = write_docs(dir.path());
    for (fname, doc) in [
        ("known_entities.json", &known_entities_json),
        ("concepts.json", &concepts_json),
    ] {
        let ke_path = dir.path().join(fname);
        std::fs::write(&ke_path, serde_json::to_string_pretty(doc).unwrap()).unwrap();
        let pg = cli(&[
            docs[0].as_str(),
            "--schema",
            "examples/team.schema.yaml",
            "--offline",
            "--known-entities",
            ke_path.to_str().unwrap(),
        ]);
        let acme = entity(&pg, "Organization", "Acme Corporation");
        assert_eq!(
            acme["properties"]["key"], "org-acme-001",
            "{fname}: canonical_key injected"
        );
    }

    // Missing `type`/`entity_type` still fails clearly.
    let bad = json!({
        "format": "ontology-anything-known-entities",
        "entities": [{"name": "MissingType", "canonical_key": "k1"}]
    });
    let err = ontology_engine::schema::known_entities_from_value(bad).unwrap_err();
    assert!(err.contains("type"), "{err}");
}

#[test]
fn meta_ontology_mol66_member_types_match_local_schema_via_cli_and_api() {
    // MOL-66 output shape: `aliases` is empty and source-ontology class names live in
    // `member_types`, while `entity_type` is the shared concept class (`SharedOrg`).
    let mol66_known_entities = json!({
        "format": "ontology-anything-known-entities",
        "version": "0.1.0",
        "count": 1,
        "entities": [
            {
                "name": "Acme Corp",
                "entity_type": "SharedOrg",
                "canonical_key": "acme-shared-001",
                "aliases": [],
                "member_types": ["Organization", "Company"],
                "sources": ["sales", "billing"]
            }
        ]
    });

    let mol66_concepts = json!({
        "format": "meta-ontology-concepts/v1",
        "ontology_anything_schema": {
            "name": "meta_ontology_shared_schema",
            "version": "0.1.0",
            "entity_types": [
                {
                    "name": "SharedOrg",
                    "iri": "urn:meta-ontology:shared:SharedOrg",
                    "attributes": [
                        {"name": "key", "data_type": "string", "required": true, "is_key": true}
                    ]
                }
            ],
            "relation_types": []
        },
        "known_entities": mol66_known_entities
    });

    for (label, doc) in [
        ("known_entities.json", &mol66_known_entities),
        ("concepts.json", &mol66_concepts),
    ] {
        let parsed = ontology_engine::schema::known_entities_from_value(doc.clone())
            .unwrap_or_else(|e| panic!("{label}: {e}"));
        assert_eq!(parsed.len(), 1);
        assert_eq!(parsed[0].entity_type, "SharedOrg");
        assert!(parsed[0].aliases.is_empty());
        assert_eq!(parsed[0].member_types, ["Organization", "Company"]);
        assert_eq!(parsed[0].canonical_key.as_deref(), Some("acme-shared-001"));
        assert_eq!(parsed[0].sources, ["sales", "billing"]);

        let opts = ontology_engine::schema::ExtractionOptions::parse(
            &json!({ "known_entities": doc }).to_string(),
        )
        .unwrap_or_else(|e| panic!("{label} via API options: {e}"));
        assert_eq!(opts.known_entities.len(), 1);
        assert_eq!(
            opts.known_entities[0].member_types,
            ["Organization", "Company"]
        );
    }

    // Local schema (`examples/team.schema.yaml`) declares `Organization` without `SharedOrg`.
    // Both MOL-66 empty-aliases shape and aliased `member_types`-only matching normalize cleanly.
    let dir = tempfile::tempdir().unwrap();
    let docs = write_docs(dir.path());
    for (fname, doc) in [
        ("mol66_known_entities.json", &mol66_known_entities),
        ("mol66_concepts.json", &mol66_concepts),
    ] {
        let ke_path = dir.path().join(fname);
        std::fs::write(&ke_path, serde_json::to_string_pretty(doc).unwrap()).unwrap();
        let pg = cli(&[
            docs[0].as_str(),
            "--schema",
            "examples/team.schema.yaml",
            "--offline",
            "--known-entities",
            ke_path.to_str().unwrap(),
        ]);
        let acme = entity(&pg, "Organization", "Acme Corp");
        assert_eq!(
            acme["properties"]["key"], "acme-shared-001",
            "{fname}: matched via member_types on local schema"
        );
    }

    // Extracted type is `Organization`, known entity has `entity_type: "SharedOrg"`,
    // `member_types: ["Organization", "Company"]`, `aliases: ["Acme Corp"]`.
    let aliased_member_types = json!({
        "format": "ontology-anything-known-entities",
        "version": "0.1.0",
        "count": 1,
        "entities": [
            {
                "name": "Acme Corporation",
                "entity_type": "SharedOrg",
                "canonical_key": "org-acme-shared",
                "aliases": ["Acme Corp"],
                "member_types": ["Organization", "Company"],
                "sources": ["sales", "billing"]
            }
        ]
    });
    let ke_path = dir.path().join("aliased_member_types.json");
    std::fs::write(
        &ke_path,
        serde_json::to_string_pretty(&aliased_member_types).unwrap(),
    )
    .unwrap();
    let pg = cli(&[
        docs[0].as_str(),
        "--schema",
        "examples/team.schema.yaml",
        "--offline",
        "--known-entities",
        ke_path.to_str().unwrap(),
    ]);
    let acme = entity(&pg, "Organization", "Acme Corporation");
    assert_eq!(acme["properties"]["key"], "org-acme-shared");
    assert!(
        acme["aliases"]
            .as_array()
            .unwrap()
            .iter()
            .any(|a| a == "Acme Corp"),
        "surface form kept as alias: {acme}"
    );
}

/// auto-ontology-mcp's `export_ontology(known_entities=true)` after facts were superseded
/// or retracted (AOM-231, the store of `test_known_entities_keep_their_shape_after_a_fact_is_superseded`
/// plus a renamed and a withdrawn company): `retired_entities` never become current known
/// entities. A renamed record's old name maps to its successor; the rest are only counted,
/// and `meta.warnings` says how many.
#[test]
fn retired_entities_stay_apart() {
    let fixture = "tests/fixtures/aom/store_export_retired.json";
    let raw = std::fs::read_to_string(Path::new(env!("CARGO_MANIFEST_DIR")).join(fixture)).unwrap();
    let doc: Value = serde_json::from_str(&raw).unwrap();
    assert_eq!(doc["known_entities"].as_array().unwrap().len(), 2);
    assert_eq!(doc["retired_entities"].as_array().unwrap().len(), 3);

    let list = ontology_engine::schema::parse_known_entities(&raw).unwrap();
    let current: Vec<&str> = list
        .iter()
        .filter(|k| k.is_current())
        .map(|k| k.name.as_str())
        .collect();
    assert_eq!(current, ["Acme", "Beta Holdings"]);
    let retired: Vec<(&str, &str)> = list
        .iter()
        .filter_map(|k| k.status.map(|s| (k.name.as_str(), s.as_str())))
        .collect();
    assert_eq!(
        retired,
        [
            ("Acme", "superseded"),
            ("Beta Corp", "superseded"),
            ("Gamma", "retracted")
        ]
    );

    // The export_ontology tool reply ({"format", "document"}) reads the same, also as API options.
    let reply = json!({"format": "json", "document": raw});
    let opts = ontology_engine::schema::ExtractionOptions::parse(
        &json!({ "known_entities": reply }).to_string(),
    )
    .unwrap();
    assert_eq!(opts.known_entities, list);

    let dir = tempfile::tempdir().unwrap();
    let csv = dir.path().join("companies.csv");
    std::fs::write(&csv, "company,ceo\nBeta Corp,Bea\nAcme,Bob\nGamma,Carol\n").unwrap();
    let schema = dir.path().join("company.schema.yaml");
    std::fs::write(
        &schema,
        "entity_types:\n  - name: Company\n    properties:\n      name: { type: string, required: true }\n      ceo: { type: string }\n    keys: [name]\n",
    )
    .unwrap();
    let reply_path = dir.path().join("reply.json");
    std::fs::write(&reply_path, reply.to_string()).unwrap();
    for known in [fixture, reply_path.to_str().unwrap()] {
        let pg = cli(&[
            csv.to_str().unwrap(),
            "--schema",
            schema.to_str().unwrap(),
            "--offline",
            "--known-entities",
            known,
        ]);
        let names: Vec<&str> = pg["entities"]
            .as_array()
            .unwrap()
            .iter()
            .map(|e| e["properties"]["name"].as_str().unwrap())
            .collect();
        assert_eq!(names, ["Beta Holdings", "Acme", "Gamma"], "{known}");
        // The old name leads to the current record, under its name, keys and id.
        let beta = entity(&pg, "Company", "Beta Holdings");
        assert_eq!(
            beta["id"],
            stable_entity_id("Company", "Beta Holdings").as_str()
        );
        assert_eq!(beta["aliases"], json!(["Beta Corp"]));
        let acme = entity(&pg, "Company", "Acme");
        assert_eq!(acme["id"], stable_entity_id("Company", "Acme").as_str());
        // A withdrawn record is no known entity: Gamma stays as the document has it.
        let gamma = entity(&pg, "Company", "Gamma");
        assert_ne!(gamma["id"], stable_entity_id("Company", "Gamma").as_str());
        let warnings: Vec<&str> = pg["meta"]["warnings"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(Value::as_str)
            .filter(|w| w.contains("retired"))
            .collect();
        assert_eq!(
            warnings,
            ["known entities: 3 retired (superseded or retracted) entities kept apart from the current ones; 1 old name(s) map to their successor as aliases"],
            "{known}"
        );
    }
}
