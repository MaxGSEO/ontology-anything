//! Entity typing (`--type-entities`, `options.entity_typing`): a given entity list typed
//! into a schema's classes, as Meta Ontology Lean's `bench/realdata` (MOL-118, c0fdada9)
//! needs its cases. A hand-written conference ontology (`tests/fixtures/entity_typing/`)
//! and a mock model that answers from the keys it is shown. Offline and deterministic.

use serde_json::{json, Value};
use std::collections::BTreeSet;
use std::sync::{Arc, Mutex};

use ontology_engine::api::OntologyEngine;
use ontology_engine::config::EngineConfig;
use ontology_engine::ir::{Entity, Relation};
use ontology_engine::provider::mock::MockModelProvider;
use ontology_engine::schema::{EntityTypingOptions, ExtractionOptions, OntologySchema};

#[path = "common/pg_shape.rs"]
mod pg_shape;
use pg_shape::shape_of;

const DIR: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/entity_typing");

const PAPER: &str = "dblp:conf/xconf/DoeR23";
const ADA: &str = "dblp:pid/000/0001";
const JANE: &str = "person:jane-roe";
const XCONF: &str = "event:xconf-2023";
const LUNCH: &str = "event:lunch-day-1";
const BOB: &str = "person:bob-poe";
const ALL: [&str; 6] = [PAPER, ADA, JANE, XCONF, LUNCH, BOB];

/// The keys a prompt names, in the order the entity list has them.
fn keys_in(prompt: &str) -> Vec<&'static str> {
    ALL.into_iter()
        .filter(|k| prompt.contains(&format!("\"{k}\"")))
        .collect()
}

fn reply(answers: &[(&str, &[&str])]) -> String {
    let things: Vec<Value> = answers
        .iter()
        .map(|(k, c)| json!({"key": k, "classes": c}))
        .collect();
    json!({ "things": things }).to_string()
}

/// Types the fixture's entity list with a mock model: `first` answers the first request
/// of each batch, `repair` the repair request (the one whose prompt states problems).
/// Returns the property graph and every user prompt the model was sent.
async fn run(
    first: fn(&str) -> &'static [&'static str],
    repair: fn(&str) -> &'static [&'static str],
    batch_size: Option<usize>,
) -> (Value, Vec<String>) {
    let prompts = Arc::new(Mutex::new(Vec::<String>::new()));
    let seen = prompts.clone();
    let mock = MockModelProvider::new("typing_mock").with_handler(move |req, _| {
        seen.lock().unwrap().push(req.user_prompt.clone());
        let is_repair = req.user_prompt.contains("\"problem\"");
        let pick = if is_repair { repair } else { first };
        let answers: Vec<(&str, &[&str])> = keys_in(&req.user_prompt)
            .into_iter()
            .map(|k| (k, pick(k)))
            .collect();
        Ok(reply(&answers))
    });
    let engine = Arc::new(OntologyEngine::new(EngineConfig::default()).unwrap());
    engine.register_provider(Arc::new(mock), true);
    let schema =
        ontology_engine::cli::load_schema(std::path::Path::new(&format!("{DIR}/conference.owl")))
            .unwrap();
    let options = ExtractionOptions {
        ontology_schema: Some(schema),
        schema_mode: ontology_engine::schema::SchemaMode::Hybrid,
        entity_typing: Some(EntityTypingOptions { batch_size }),
        ..ExtractionOptions::for_request()
    };
    let data = std::fs::read(format!("{DIR}/entities.json")).unwrap();
    let out = engine
        .extract_sync(
            &data,
            "entities.json".into(),
            Some("application/json".into()),
            options,
        )
        .await
        .unwrap();
    let prompts = prompts.lock().unwrap().clone();
    (out, prompts)
}

/// A model that gets everything right on the first try.
fn good(key: &str) -> &'static [&'static str] {
    match key {
        PAPER => &["AcceptedPaper"],
        ADA => &["Author", "Chair"],
        JANE => &["Reviewer"],
        XCONF => &["Conference"],
        BOB => &["Person"],
        _ => &[],
    }
}

fn rows<'a>(out: &'a Value, key: &str) -> Vec<&'a str> {
    out["entities"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|e| e["properties"]["key"] == key)
        .map(|e| e["type"].as_str().unwrap())
        .collect()
}

#[tokio::test]
async fn typing_multi_class_rows() {
    let (out, prompts) = run(good, good, None).await;
    assert_eq!(
        prompts.len(),
        1,
        "six things fit one batch of 45; no repair"
    );
    assert_eq!(rows(&out, ADA), ["Author", "Chair"], "{out:#}");
    for e in out["entities"].as_array().unwrap() {
        if e["properties"]["key"] == ADA {
            assert_eq!(e["properties"]["name"], "Ada Example");
        }
    }
    assert_eq!(rows(&out, PAPER), ["AcceptedPaper"]);
    assert!(
        rows(&out, LUNCH).is_empty(),
        "an empty answer makes no entity"
    );
    assert_eq!(out["entities"].as_array().unwrap().len(), 6);
    let stats = &out["meta"]["entity_typing"];
    assert_eq!(stats["sent"], 6);
    assert_eq!(stats["typed"], 5);
    assert_eq!(stats["empty"], 1);
    assert_eq!(stats["sent_back"], 0);
    assert_eq!(stats["dropped"], 0);
    assert_eq!(stats["batch_size"], 45);
    assert_eq!(stats["model"], "mock/ontology-v1");
    assert_eq!(out["meta"]["extraction_strategy"], "entity_typing");
    // The prompt carries the schema: parents, comments, properties and disjoint pairs.
    let p = &prompts[0];
    for needle in [
        "- AcceptedPaper (parent: Paper): A paper the program committee accepted",
        "- WRITES: Author -> Paper",
        "- Document / Person",
        "- Document / Event",
    ] {
        assert!(p.contains(needle), "prompt misses {needle:?}:\n{p}");
    }

    // A smaller batch splits the list; the result is the same.
    let (small, prompts) = run(good, good, Some(4)).await;
    assert_eq!(prompts.len(), 2);
    assert_eq!(small["entities"], out["entities"]);
    assert_eq!(small["meta"]["entity_typing"]["batch_size"], 4);
}

#[tokio::test]
async fn typing_repair_round_once() {
    // Bob gets a class the ontology does not have; Jane gets Reviewer (a Person) and
    // AcceptedPaper (a Document through Paper): disjoint through both parents.
    fn first(key: &str) -> &'static [&'static str] {
        match key {
            BOB => &["Speaker"],
            JANE => &["Reviewer", "AcceptedPaper"],
            k => good(k),
        }
    }
    // The repair fixes Jane and names another unknown class for Bob.
    fn repair(key: &str) -> &'static [&'static str] {
        match key {
            BOB => &["Keynote"],
            JANE => &["Reviewer"],
            _ => panic!("{key} was sent back but had nothing wrong"),
        }
    }
    let (out, prompts) = run(first, repair, None).await;
    assert_eq!(
        prompts.len(),
        2,
        "one typing request and exactly one repair"
    );
    let repair_prompt = &prompts[1];
    assert_eq!(keys_in(repair_prompt), [JANE, BOB], "{repair_prompt}");
    assert!(repair_prompt.contains("'Speaker' is not a class of the ontology"));
    assert!(
        repair_prompt.contains("are disjoint"),
        "the disjoint pair is stated: {repair_prompt}"
    );
    assert_eq!(rows(&out, JANE), ["Reviewer"]);
    assert!(
        rows(&out, BOB).is_empty(),
        "still wrong after repair: dropped"
    );
    let stats = &out["meta"]["entity_typing"];
    assert_eq!(stats["sent"], 6);
    assert_eq!(stats["sent_back"], 2);
    assert_eq!(stats["dropped"], 1);
    assert_eq!(stats["typed"], 4);
    assert_eq!(stats["empty"], 1);
    let warnings = out["meta"]["warnings"].as_array().unwrap();
    assert!(
        warnings
            .iter()
            .any(|w| w.as_str().unwrap().contains("1 of 6 things dropped")),
        "{warnings:?}"
    );
}

#[tokio::test]
async fn typing_mol_case_keys() {
    let (out, _) = run(good, good, None).await;
    let types = out["schema"]["entity_types"].as_array().unwrap();
    let ents = out["entities"].as_array().unwrap();
    assert!(!ents.is_empty());
    // MOL's PropertyGraph reader: an entity whose type is declared, with that type's
    // `keys` present in `properties`, is one case keyed by those values.
    for e in ents {
        let ty = e["type"].as_str().unwrap();
        let def = types
            .iter()
            .find(|t| t["name"] == ty)
            .unwrap_or_else(|| panic!("{ty} is not in schema.entity_types"));
        assert_eq!(def["keys"], json!(["key"]), "{ty}");
        let key = e["properties"]["key"].as_str().unwrap_or_default();
        assert!(!key.is_empty(), "{e}");
        assert!(e.get("status").is_none(), "no retired rows");
        // Lineage and provenance as on other model paths: the name is the evidence.
        let lineage = &e["lineage"];
        assert_eq!(lineage["strategy"], "entity_typing");
        assert_eq!(lineage["models"], json!(["mock/ontology-v1"]));
        let prov = &e["provenance"][0];
        assert_eq!(prov["evidence"], e["properties"]["name"]);
        assert_eq!(prov["verified"], true);
        let raw = std::fs::read_to_string(format!("{DIR}/entities.json")).unwrap();
        let (s, t) = (
            prov["char_start"].as_u64().unwrap() as usize,
            prov["char_end"].as_u64().unwrap() as usize,
        );
        let span: String = raw.chars().skip(s).take(t - s).collect();
        assert_eq!(span, e["properties"]["name"].as_str().unwrap());
    }
    let cases: BTreeSet<(String, String)> = ents
        .iter()
        .map(|e| {
            (
                e["properties"]["key"].as_str().unwrap().to_string(),
                e["type"].as_str().unwrap().to_string(),
            )
        })
        .collect();
    assert_eq!(cases.len(), ents.len(), "one row per (key, class)");

    // The pinned contract checks of tests/property_graph_contract.rs: contract name and
    // version, no key path the example lacks (beyond `meta.entity_typing`, a run key that
    // appears only on this path, and `meta.same_extent_types`, whose `told_apart_by` is
    // null here and a string in the example, and `meta.entity_typed_by`, written only when
    // a model typed an entity, as it does here), a schema that reads back and validates, entities and
    // relations that read back.
    let example: Value = serde_json::from_str(
        &std::fs::read_to_string(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/fixtures/property_graph/example.json"
        ))
        .unwrap(),
    )
    .unwrap();
    assert_eq!(out["meta"]["contract"], example["meta"]["contract"]);
    assert_eq!(
        out["meta"]["contract_version"],
        example["meta"]["contract_version"]
    );
    // Keys under `schema` follow the schema file (the contract's rule): the input
    // schema's own paths are allowed too.
    let input_schema =
        ontology_engine::cli::load_schema(std::path::Path::new(&format!("{DIR}/conference.owl")))
            .unwrap();
    let mut allowed = shape_of(&example);
    allowed.extend(shape_of(&json!({ "schema": input_schema })));
    let extra: Vec<String> = shape_of(&out)
        .difference(&allowed)
        .filter(|p| {
            !p.starts_with("/meta/entity_typing")
                && !p.starts_with("/meta/same_extent_types")
                && !p.starts_with("/meta/entity_typed_by")
        })
        .cloned()
        .collect();
    assert!(
        extra.is_empty(),
        "key paths the contract does not have: {extra:?}"
    );
    let schema: OntologySchema = serde_json::from_value(out["schema"].clone()).unwrap();
    schema.validate().unwrap();
    let _: Vec<Entity> = serde_json::from_value(out["entities"].clone()).unwrap();
    let _: Vec<Relation> = serde_json::from_value(out["relations"].clone()).unwrap();
    // The disjoint rules stay in the schema for MOL to check the cases against.
    let person = types.iter().find(|t| t["name"] == "Person").unwrap();
    assert_eq!(person["disjoint_with"], json!(["Document"]));
}

#[tokio::test]
async fn typing_result_is_cached_by_batch_size() {
    let prompts = Arc::new(Mutex::new(0usize));
    let seen = prompts.clone();
    let mock = MockModelProvider::new("typing_mock").with_handler(move |req, _| {
        *seen.lock().unwrap() += 1;
        let answers: Vec<(&str, &[&str])> = keys_in(&req.user_prompt)
            .into_iter()
            .map(|k| (k, good(k)))
            .collect();
        Ok(reply(&answers))
    });
    let engine = Arc::new(OntologyEngine::new(EngineConfig::default()).unwrap());
    engine.register_provider(Arc::new(mock), true);
    let schema =
        ontology_engine::cli::load_schema(std::path::Path::new(&format!("{DIR}/conference.owl")))
            .unwrap();
    let data = std::fs::read(format!("{DIR}/entities.json")).unwrap();
    let go = |batch_size| {
        let options = ExtractionOptions {
            ontology_schema: Some(schema.clone()),
            schema_mode: ontology_engine::schema::SchemaMode::Hybrid,
            entity_typing: Some(EntityTypingOptions { batch_size }),
            ..ExtractionOptions::for_request()
        };
        engine.extract_sync(&data, "entities.json".into(), None, options)
    };
    assert_eq!(go(None).await.unwrap()["meta"]["cache_hit"], false);
    assert_eq!(go(None).await.unwrap()["meta"]["cache_hit"], true);
    assert_eq!(*prompts.lock().unwrap(), 1);
    assert_eq!(go(Some(2)).await.unwrap()["meta"]["cache_hit"], false);
    assert_eq!(*prompts.lock().unwrap(), 4);

    // Without a schema there is nothing to type into.
    let err = engine
        .extract_sync(
            &data,
            "entities.json".into(),
            None,
            ExtractionOptions {
                entity_typing: Some(EntityTypingOptions::default()),
                ..ExtractionOptions::for_request()
            },
        )
        .await
        .unwrap_err();
    assert!(err.to_string().contains("needs ontology_schema"), "{err}");
}

#[tokio::test]
async fn typing_cut_off_reply_is_partial() {
    // The model's reply stops at its output token limit: the things it never reached
    // count as empty, and the result says it is partial.
    let mock = MockModelProvider::new("typing_mock")
        .with_handler(|req, _| {
            let answers: Vec<(&str, &[&str])> = keys_in(&req.user_prompt)
                .into_iter()
                .map(|k| (k, good(k)))
                .collect();
            Ok(reply(&answers))
        })
        .with_output_limit(90);
    let engine = Arc::new(OntologyEngine::new(EngineConfig::default()).unwrap());
    engine.register_provider(Arc::new(mock), true);
    let schema =
        ontology_engine::cli::load_schema(std::path::Path::new(&format!("{DIR}/conference.owl")))
            .unwrap();
    let data = std::fs::read(format!("{DIR}/entities.json")).unwrap();
    let out = engine
        .extract_sync(
            &data,
            "entities.json".into(),
            None,
            ExtractionOptions {
                ontology_schema: Some(schema),
                entity_typing: Some(EntityTypingOptions::default()),
                ..ExtractionOptions::for_request()
            },
        )
        .await
        .unwrap();
    assert_eq!(out["meta"]["partial"], true, "{}", out["meta"]);
    let warnings = out["meta"]["warnings"].to_string();
    assert!(
        warnings.contains("hit the output token limit"),
        "{warnings}"
    );
    assert_eq!(out["meta"]["entity_typing"]["sent"], 6);
}
