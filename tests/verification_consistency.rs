//! Offline integration tests verifying consistent layered verification (`L0`..`L4`),
//! L4 entity logic violation + dangling edge handling, BLAKE3 cache key isolation,
//! and CLI flags + `--merge` post-merge verification. No API key or network required.

use std::collections::{BTreeMap, HashSet};
use std::io::{Cursor, Write};
use std::process::Command;
use std::sync::Arc;

use serde_json::{json, Value};

use ontology_engine::api::OntologyEngine;
use ontology_engine::config::EngineConfig;
use ontology_engine::ir::{
    Entity, ExtractionMeta, HeldReason, Modality, OntologyIR, Provenance, Relation,
};
use ontology_engine::pipeline::evidence_levels::{apply_verification, ConflictKind};
use ontology_engine::provider::offline::OfflineProvider;
use ontology_engine::schema::{
    ExecutionMode, ExtractionOptions, OntologySchema, OutputFormat, SchemaMode, VerificationLevel,
    VerificationPolicy,
};
use ontology_engine::serializer::serialize_ir;

fn offline_engine() -> Arc<OntologyEngine> {
    let mut cfg = EngineConfig::default();
    cfg.cache.max_entries = 64;
    let engine = Arc::new(OntologyEngine::new(cfg).expect("engine builds"));
    engine.register_provider(Arc::new(OfflineProvider), true);
    engine
}

fn team_schema() -> OntologySchema {
    serde_json::from_value(json!({
        "entity_types": [
            {
                "name": "Person",
                "keys": ["name"],
                "properties": {
                    "name": { "type": "string", "required": true }
                }
            },
            {
                "name": "Project",
                "keys": ["name"],
                "properties": {
                    "name": { "type": "string", "required": true }
                }
            }
        ],
        "relation_types": [
            { "name": "LEADS", "source": "Person", "target": "Project" }
        ]
    }))
    .unwrap()
}

fn make_zip(entries: &[(&str, &[u8])]) -> Vec<u8> {
    let mut buf = Cursor::new(Vec::new());
    {
        let mut zw = zip::ZipWriter::new(&mut buf);
        let opts = zip::write::SimpleFileOptions::default()
            .compression_method(zip::CompressionMethod::Deflated);
        for (name, body) in entries {
            zw.start_file(*name, opts).expect("start zip entry");
            zw.write_all(body).expect("write zip entry");
        }
        zw.finish().expect("finish zip");
    }
    buf.into_inner()
}

fn entity_name_by_id<'a>(doc: &'a Value, id: &'a str) -> &'a str {
    doc["entities"]
        .as_array()
        .unwrap()
        .iter()
        .find(|e| e["id"] == id)
        .and_then(|e| e["properties"]["name"].as_str())
        .unwrap_or(id)
}

fn rel_triples(doc: &Value) -> Vec<(String, String, String)> {
    doc["relations"]
        .as_array()
        .unwrap()
        .iter()
        .map(|r| {
            (
                entity_name_by_id(doc, r["source_id"].as_str().unwrap()).to_string(),
                r["type"].as_str().unwrap().to_string(),
                entity_name_by_id(doc, r["target_id"].as_str().unwrap()).to_string(),
            )
        })
        .collect()
}

fn mk_ent(id: &str, ty: &str, name: Option<&str>, extra: Value) -> Entity {
    let mut props = BTreeMap::new();
    if let Some(n) = name {
        props.insert("name".into(), json!(n));
    }
    if let Some(obj) = extra.as_object() {
        for (k, v) in obj {
            props.insert(k.clone(), v.clone());
        }
    }
    let mut p = Provenance::empty(Modality::Text);
    p.evidence = name.map(|s| s.to_string());
    p.verified = Some(true);
    Entity {
        typed_by_source: false,
        id: id.into(),
        entity_type: ty.into(),
        properties: props,
        aliases: Vec::new(),
        provenance: vec![p],
        confidence: Some(0.95),
        lineage: None,
        status: None,
        retracted_reason: None,
    }
}

fn mk_rel(id: &str, ty: &str, src: &str, dst: &str, ev: &str) -> Relation {
    let mut p1 = Provenance::empty(Modality::Text);
    p1.doc.file = Some("doc1.txt".into());
    p1.evidence = Some(ev.into());
    p1.verified = Some(true);
    let mut p2 = Provenance::empty(Modality::Text);
    p2.doc.file = Some("doc2.txt".into());
    p2.evidence = Some(ev.into());
    p2.verified = Some(true);
    Relation {
        roles: Default::default(),
        id: id.into(),
        relation_type: ty.into(),
        source_id: src.into(),
        target_id: dst.into(),
        properties: BTreeMap::new(),
        provenance: vec![p1, p2],
        confidence: Some(0.9),
        lineage: None,
        status: None,
        retracted_reason: None,
    }
}

fn mk_ir(schema: OntologySchema, entities: Vec<Entity>, relations: Vec<Relation>) -> OntologyIR {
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
            provider: "offline".into(),
            model_used: "deterministic".into(),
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
        entities,
        relations,
        proposed_extensions: Default::default(),
        held: Vec::new(),
        passages: Vec::new(),
        glossary: Vec::new(),
        source: Default::default(),
    }
}

// ===========================================================================
// 1. Multi-part / archive / deterministic input L0~L4 verification consistency
// ===========================================================================

#[tokio::test]
async fn zip_archive_applies_l3_cross_source_verification_with_hold_reject_warn() {
    let engine = offline_engine();
    let schema = team_schema();

    let csv_a = b"person,project\nAlex Chen,Ontology Engine\nNaru Sol,Data Pipeline\n";
    let csv_b = b"person,project\nAlex Chen,Ontology Engine\nMinho Park,Search Index\n";
    let zip_bytes = make_zip(&[("team_a.csv", csv_a), ("team_b.csv", csv_b)]);

    // L0: all 3 relations pass untouched.
    let res_l0 = engine
        .extract_sync(
            &zip_bytes,
            "teams.zip".into(),
            Some("application/zip".into()),
            ExtractionOptions {
                schema_mode: SchemaMode::Strict,
                ontology_schema: Some(schema.clone()),
                verification_level: Some(VerificationLevel::L0),
                verification_policy: Some(VerificationPolicy::Hold),
                ..Default::default()
            },
        )
        .await
        .expect("L0 archive extract");
    assert_eq!(rel_triples(&res_l0).len(), 3);

    // L3 + Hold: only the relation corroborated by both files survives; single-file relations move to held.
    let res_hold = engine
        .extract_sync(
            &zip_bytes,
            "teams.zip".into(),
            Some("application/zip".into()),
            ExtractionOptions {
                schema_mode: SchemaMode::Strict,
                ontology_schema: Some(schema.clone()),
                verification_level: Some(VerificationLevel::L3),
                verification_policy: Some(VerificationPolicy::Hold),
                ..Default::default()
            },
        )
        .await
        .expect("L3+Hold archive extract");
    let triples_hold = rel_triples(&res_hold);
    assert_eq!(
        triples_hold,
        vec![("Alex Chen".into(), "LEADS".into(), "Ontology Engine".into())],
        "only cross-file relation should survive L3+Hold: {triples_hold:?}"
    );
    let held = res_hold["held"].as_array().expect("held array");
    assert_eq!(
        held.len(),
        2,
        "two single-file relations should be held: {held:?}"
    );
    for h in held {
        assert_eq!(h["kind"], "relation");
        assert_eq!(h["reason"], "low_agreement");
        assert_eq!(h["detail"]["level"], "L3");
        assert_eq!(h["detail"]["conflict_kind"], "single_source_only");
    }

    // L3 + Reject: single-file relations are dropped (neither in relations nor in held) with warnings.
    let res_reject = engine
        .extract_sync(
            &zip_bytes,
            "teams.zip".into(),
            Some("application/zip".into()),
            ExtractionOptions {
                schema_mode: SchemaMode::Strict,
                ontology_schema: Some(schema.clone()),
                verification_level: Some(VerificationLevel::L3),
                verification_policy: Some(VerificationPolicy::Reject),
                ..Default::default()
            },
        )
        .await
        .expect("L3+Reject archive extract");
    assert_eq!(
        rel_triples(&res_reject),
        vec![("Alex Chen".into(), "LEADS".into(), "Ontology Engine".into())]
    );
    assert!(
        res_reject
            .get("held")
            .and_then(Value::as_array)
            .is_none_or(Vec::is_empty),
        "L3+Reject should not put rejected relations in held: {}",
        res_reject
    );
    let warnings = res_reject["meta"]["warnings"].as_array().unwrap();
    assert!(
        warnings.iter().any(|w| w
            .as_str()
            .unwrap_or("")
            .contains("[L3][single_source_only][reject]")),
        "expected L3 reject warning: {warnings:?}"
    );

    // L3 + Warn: all 3 relations kept, warnings recorded.
    let res_warn = engine
        .extract_sync(
            &zip_bytes,
            "teams.zip".into(),
            Some("application/zip".into()),
            ExtractionOptions {
                schema_mode: SchemaMode::Strict,
                ontology_schema: Some(schema),
                verification_level: Some(VerificationLevel::L3),
                verification_policy: Some(VerificationPolicy::Warn),
                ..Default::default()
            },
        )
        .await
        .expect("L3+Warn archive extract");
    assert_eq!(rel_triples(&res_warn).len(), 3);
    let warn_msgs = res_warn["meta"]["warnings"].as_array().unwrap();
    assert!(
        warn_msgs.iter().any(|w| w
            .as_str()
            .unwrap_or("")
            .contains("[L3][single_source_only][warn]")),
        "expected L3 warn diagnostic: {warn_msgs:?}"
    );
}

#[tokio::test]
async fn deterministic_source_code_input_applies_layered_verification() {
    let engine = offline_engine();
    let py = b"def helper():\n    return 1\n\ndef main():\n    return helper()\n";

    // Without verification_level, deterministic Python extractor emits CALLS / DEFINES relations.
    let baseline = engine
        .extract_sync(
            py,
            "app.py".into(),
            None,
            ExtractionOptions {
                schema_mode: SchemaMode::Auto,
                ..Default::default()
            },
        )
        .await
        .expect("baseline python extract");
    let base_rel_count = baseline["relations"].as_array().unwrap().len();
    assert!(
        base_rel_count > 0,
        "expected deterministic relations from app.py"
    );

    // With L3 + Hold on single file, single-source relations are held (proving non-plain deterministic path runs apply_verification).
    let verified = engine
        .extract_sync(
            py,
            "app.py".into(),
            None,
            ExtractionOptions {
                schema_mode: SchemaMode::Auto,
                verification_level: Some(VerificationLevel::L3),
                verification_policy: Some(VerificationPolicy::Hold),
                ..Default::default()
            },
        )
        .await
        .expect("L3 python extract");
    assert_eq!(
        verified["relations"].as_array().unwrap().len(),
        0,
        "single-file deterministic relations must not pass L3+Hold"
    );
    let held = verified["held"].as_array().unwrap();
    assert_eq!(held.len(), base_rel_count);
}

// ===========================================================================
// 2. L4 entity logic violations and dangling edge removal
// ===========================================================================

#[test]
fn l4_entity_violations_and_dangling_edges_enforced_across_policies_and_formats() {
    let schema: OntologySchema = serde_json::from_value(json!({
        "entity_types": [
            {
                "name": "Person",
                "keys": ["name"],
                "disjoint_with": ["Organization"],
                "properties": {
                    "name": { "type": "string", "required": true },
                    "email": { "type": "string", "required": false },
                    "age": { "type": "integer", "required": false }
                }
            },
            {
                "name": "Organization",
                "keys": ["name"],
                "properties": {
                    "name": { "type": "string", "required": true }
                }
            }
        ],
        "relation_types": [
            { "name": "WORKS_FOR", "source": "Person", "target": "Organization" }
        ],
        "constraints": [
            { "kind": "unique", "target": "Person.email", "params": {} },
            { "kind": "range", "target": "Person.age", "params": { "min": 0, "max": 120 } }
        ]
    }))
    .unwrap();

    let source =
        "Alice works for Acme. Bob works for Acme. Ghost works for Acme. Acme works for Acme.";

    let base_ir = || {
        mk_ir(
            schema.clone(),
            vec![
                // Valid Person
                mk_ent(
                    "p_ok",
                    "Person",
                    Some("Alice"),
                    json!({"email": "alice@example.com", "age": 30}),
                ),
                // Valid Organization
                mk_ent("o_ok", "Organization", Some("Acme"), json!({})),
                // DISJOINT_TYPE_CONFLICT: Organization named "Alice" conflicts with Person "Alice"
                mk_ent("o_disjoint", "Organization", Some("Alice"), json!({})),
                // CONSTRAINT_UNIQUE: duplicate email "alice@example.com"
                mk_ent(
                    "p_dup",
                    "Person",
                    Some("Bob"),
                    json!({"email": "alice@example.com", "age": 40}),
                ),
                // CONSTRAINT_RANGE: age 999 > 120
                mk_ent(
                    "p_range",
                    "Person",
                    Some("Carol"),
                    json!({"email": "carol@example.com", "age": 999}),
                ),
                // MISSING_REQUIRED_PROPERTY: missing required "name"
                mk_ent(
                    "p_noname",
                    "Person",
                    None,
                    json!({"email": "ghost@example.com", "age": 25}),
                ),
            ],
            vec![
                // Valid relation between valid entities
                mk_rel("r_ok", "WORKS_FOR", "p_ok", "o_ok", "Alice works for Acme."),
                // Relations referencing violating entities (must become dangling and be held/rejected)
                mk_rel(
                    "r_to_disjoint",
                    "WORKS_FOR",
                    "p_ok",
                    "o_disjoint",
                    "Alice works for Acme.",
                ),
                mk_rel(
                    "r_from_dup",
                    "WORKS_FOR",
                    "p_dup",
                    "o_ok",
                    "Bob works for Acme.",
                ),
                mk_rel(
                    "r_from_range",
                    "WORKS_FOR",
                    "p_range",
                    "o_ok",
                    "Carol works for Acme.",
                ),
                mk_rel(
                    "r_from_noname",
                    "WORKS_FOR",
                    "p_noname",
                    "o_ok",
                    "Ghost works for Acme.",
                ),
            ],
        )
    };

    // --- L4 + Hold ---
    let mut ir_hold = base_ir();
    let rep_hold = apply_verification(
        &mut ir_hold,
        Some(&schema),
        source,
        VerificationLevel::L4,
        VerificationPolicy::Hold,
    );
    // Only p_ok and o_ok remain in entities
    let kept_eids: HashSet<&str> = ir_hold.entities.iter().map(|e| e.id.as_str()).collect();
    assert_eq!(kept_eids, HashSet::from(["p_ok", "o_ok"]));
    // Only r_ok remains in relations; zero dangling edges
    assert_eq!(ir_hold.relations.len(), 1);
    assert_eq!(ir_hold.relations[0].id, "r_ok");
    for r in &ir_hold.relations {
        assert!(kept_eids.contains(r.source_id.as_str()));
        assert!(kept_eids.contains(r.target_id.as_str()));
    }
    // Check HeldReason mapping for violating entities
    let held_disjoint = ir_hold
        .held
        .iter()
        .find(|h| h.kind == "entity" && h.fact_type == "Organization" && h.name == "Alice")
        .expect("disjoint entity held");
    assert_eq!(held_disjoint.reason, HeldReason::TypeConflict);
    assert_eq!(
        held_disjoint.detail.as_ref().unwrap()["code"],
        "DISJOINT_TYPE_CONFLICT"
    );

    let held_dup = ir_hold
        .held
        .iter()
        .find(|h| h.kind == "entity" && h.name == "Bob")
        .expect("unique violation entity held");
    assert_eq!(held_dup.reason, HeldReason::Conflict);
    assert_eq!(
        held_dup.detail.as_ref().unwrap()["code"],
        "CONSTRAINT_UNIQUE"
    );

    let held_range = ir_hold
        .held
        .iter()
        .find(|h| h.kind == "entity" && h.name == "Carol")
        .expect("range violation entity held");
    assert_eq!(held_range.reason, HeldReason::SchemaViolation);

    let held_noname = ir_hold
        .held
        .iter()
        .find(|h| h.kind == "entity" && h.name == "p_noname")
        .expect("missing required property entity held");
    assert_eq!(held_noname.reason, HeldReason::SchemaViolation);

    // 4 entities + 4 dangling relations held
    assert_eq!(rep_hold.held, 8);
    assert_eq!(ir_hold.held.len(), 8);

    // Serialize to property_graph and auto_ontology_mcp and confirm no violating entity or dangling edge leaks.
    let pg = serialize_ir(&ir_hold, OutputFormat::PropertyGraph);
    assert_eq!(pg["entities"].as_array().unwrap().len(), 2);
    assert_eq!(pg["relations"].as_array().unwrap().len(), 1);
    let pg_eids: HashSet<&str> = pg["entities"]
        .as_array()
        .unwrap()
        .iter()
        .map(|e| e["id"].as_str().unwrap())
        .collect();
    for r in pg["relations"].as_array().unwrap() {
        assert!(pg_eids.contains(r["source_id"].as_str().unwrap()));
        assert!(pg_eids.contains(r["target_id"].as_str().unwrap()));
    }

    let aom = serialize_ir(&ir_hold, OutputFormat::AutoOntologyMcp);
    let aom_str = serde_json::to_string(&aom).unwrap();
    assert!(!aom_str.contains("carol@example.com"));
    assert!(!aom_str.contains("ghost@example.com"));

    // --- L4 + Reject ---
    let mut ir_reject = base_ir();
    let rep_reject = apply_verification(
        &mut ir_reject,
        Some(&schema),
        source,
        VerificationLevel::L4,
        VerificationPolicy::Reject,
    );
    assert_eq!(ir_reject.entities.len(), 2);
    assert_eq!(ir_reject.relations.len(), 1);
    assert!(ir_reject.held.is_empty());
    assert_eq!(rep_reject.rejected, 8);
    assert!(ir_reject
        .meta
        .warnings
        .iter()
        .any(|w| w.contains("[L4][logical_violation][reject]")));

    // --- L4 + Warn ---
    let mut ir_warn = base_ir();
    let rep_warn = apply_verification(
        &mut ir_warn,
        Some(&schema),
        source,
        VerificationLevel::L4,
        VerificationPolicy::Warn,
    );
    assert_eq!(ir_warn.entities.len(), 6);
    assert_eq!(ir_warn.relations.len(), 5);
    assert!(ir_warn.held.is_empty());
    assert_eq!(rep_warn.warned, 4);
    assert!(rep_warn
        .findings
        .iter()
        .all(|f| f.conflict_kind == ConflictKind::LogicalViolation));
    assert!(ir_warn
        .meta
        .warnings
        .iter()
        .any(|w| w.contains("[L4][logical_violation][warn]")));
}

/// L4 with `asymmetric`, relation `disjoint_with` (direct and inherited) and
/// `property_chain` rules: every conflicting relation is held, a past/current pair in
/// opposite directions is kept, and the chain never adds an edge of its own.
#[test]
fn l4_relation_disjointness_asymmetry_and_property_chains_are_enforced() {
    let schema: OntologySchema = serde_json::from_value(json!({
        "entity_types": [
            {"name": "Person", "keys": ["name"], "properties": {"name": {"type": "string"}}}
        ],
        "relation_types": [
            {"name": "HAS_PARENT", "source": "Person", "target": "Person", "disjoint_with": ["HAS_SPOUSE"]},
            {"name": "HAS_MOTHER", "source": "Person", "target": "Person", "subclass_of": "HAS_PARENT"},
            {"name": "HAS_SPOUSE", "source": "Person", "target": "Person"},
            {"name": "HAS_WIFE", "source": "Person", "target": "Person", "subclass_of": "HAS_SPOUSE"},
            {"name": "HAS_BROTHER", "source": "Person", "target": "Person"},
            {"name": "HAS_UNCLE", "source": "Person", "target": "Person", "disjoint_with": ["HAS_FATHER_IN_LAW"]},
            {"name": "HAS_FATHER_IN_LAW", "source": "Person", "target": "Person"}
        ],
        "constraints": [
            {"kind": "asymmetric", "target": "HAS_PARENT"},
            {"kind": "irreflexive", "target": "HAS_UNCLE"},
            {"kind": "property_chain", "target": "HAS_UNCLE", "params": {"chain": ["HAS_PARENT", "HAS_BROTHER"]}}
        ]
    }))
    .unwrap();
    schema.validate().unwrap();

    let names = [
        "Ann", "Ben", "Cal", "Dee", "Eve", "Fay", "Gus", "Hal", "Ivy", "Jon", "Kim", "Lou", "Max",
        "Ned",
    ];
    let ents: Vec<Entity> = names
        .iter()
        .map(|n| mk_ent(&n.to_lowercase(), "Person", Some(n), json!({})))
        .collect();
    let rel = |id: &str, ty: &str, s: &str, t: &str, props: Value| {
        let cap = |x: &str| {
            names
                .iter()
                .find(|n| n.to_lowercase() == x)
                .unwrap()
                .to_string()
        };
        let mut r = mk_rel(id, ty, s, t, &format!("{} and {}", cap(s), cap(t)));
        r.properties = serde_json::from_value(props).unwrap();
        r
    };
    let rels = vec![
        // Direct disjointness on the same ends.
        rel("r_parent", "HAS_PARENT", "ann", "ben", json!({})),
        rel("r_spouse", "HAS_SPOUSE", "ann", "ben", json!({})),
        // Inherited: HAS_MOTHER under HAS_PARENT, HAS_WIFE under HAS_SPOUSE.
        rel("r_mother", "HAS_MOTHER", "cal", "dee", json!({})),
        rel("r_wife", "HAS_WIFE", "cal", "dee", json!({})),
        // Asymmetric both ways, but one ended before the other began: kept.
        rel(
            "r_past",
            "HAS_PARENT",
            "eve",
            "fay",
            json!({"valid_until": "2000"}),
        ),
        rel(
            "r_now",
            "HAS_PARENT",
            "fay",
            "eve",
            json!({"valid_from": "2001"}),
        ),
        // Chain + disjoint: Gus -parent-> Hal -brother-> Ivy implies HAS_UNCLE(Gus, Ivy).
        rel("r_c1", "HAS_PARENT", "gus", "hal", json!({})),
        rel("r_c2", "HAS_BROTHER", "hal", "ivy", json!({})),
        rel("r_in_law", "HAS_FATHER_IN_LAW", "gus", "ivy", json!({})),
        // Chain + irreflexive: Jon -parent-> Kim -brother-> Jon implies HAS_UNCLE(Jon, Jon).
        rel("r_l1", "HAS_PARENT", "jon", "kim", json!({})),
        rel("r_l2", "HAS_BROTHER", "kim", "jon", json!({})),
        // Clean chain: Lou -parent-> Max -brother-> Ned.
        rel("r_ok1", "HAS_PARENT", "lou", "max", json!({})),
        rel("r_ok2", "HAS_BROTHER", "max", "ned", json!({})),
    ];
    let source = names.join(" ");
    let mut ir = mk_ir(schema.clone(), ents, rels);
    let before = ir.relations.len();
    let rep = apply_verification(
        &mut ir,
        Some(&schema),
        &source,
        VerificationLevel::L4,
        VerificationPolicy::Hold,
    );
    let mut kept: Vec<&str> = ir.relations.iter().map(|r| r.id.as_str()).collect();
    kept.sort_unstable();
    assert_eq!(
        kept,
        ["r_c1", "r_c2", "r_l1", "r_mother", "r_now", "r_ok1", "r_ok2", "r_parent", "r_past"],
        "{:#?}",
        ir.held
    );
    assert_eq!(rep.held, before - kept.len());
    let msg = |ty: &str| -> String {
        ir.held
            .iter()
            .find(|h| h.fact_type == ty)
            .and_then(|h| h.detail.as_ref())
            .map(|d| d["message"].as_str().unwrap_or("").to_string())
            .unwrap_or_else(|| panic!("{ty} not held: {:#?}", ir.held))
    };
    assert!(msg("HAS_SPOUSE").starts_with("DISJOINT_RELATION_CONFLICT"));
    assert!(msg("HAS_WIFE").starts_with("DISJOINT_RELATION_CONFLICT"));
    assert!(msg("HAS_FATHER_IN_LAW").starts_with("DISJOINT_RELATION_CONFLICT"));
    assert!(msg("HAS_BROTHER").starts_with("CONSTRAINT_PROPERTY_CHAIN"));
    assert!(ir
        .held
        .iter()
        .all(|h| h.reason == HeldReason::SchemaViolation));
    // No implied HAS_UNCLE edge was written into the output.
    assert!(!ir.relations.iter().any(|r| r.relation_type == "HAS_UNCLE"));

    // An asymmetric relation stated both ways at once, or looping, is held too.
    let mut ir = mk_ir(
        schema.clone(),
        vec![
            mk_ent("ann", "Person", Some("Ann"), json!({})),
            mk_ent("ben", "Person", Some("Ben"), json!({})),
        ],
        vec![
            rel("r_ab", "HAS_PARENT", "ann", "ben", json!({})),
            rel("r_ba", "HAS_MOTHER", "ben", "ann", json!({})),
            rel("r_aa", "HAS_MOTHER", "ann", "ann", json!({})),
        ],
    );
    let rep = apply_verification(
        &mut ir,
        Some(&schema),
        "Ann Ben",
        VerificationLevel::L4,
        VerificationPolicy::Hold,
    );
    assert!(
        ir.relations.iter().all(|r| r.id == "r_ab"),
        "{:#?}",
        ir.relations
    );
    assert_eq!(rep.held, 2, "{:#?}", ir.held);
}

// ===========================================================================
// 3. BLAKE3 cache key isolation
// ===========================================================================

#[tokio::test]
async fn blake3_cache_key_isolates_verification_execution_prompt_and_source_metadata() {
    let engine = offline_engine();
    let schema = team_schema();
    let csv = b"person,project\nAlex Chen,Ontology Engine\n";

    let base_opts = || ExtractionOptions {
        schema_mode: SchemaMode::Strict,
        ontology_schema: Some(schema.clone()),
        ..Default::default()
    };

    // Baseline: miss, then hit.
    let r0 = engine
        .extract_sync(csv, "team.csv".into(), Some("text/csv".into()), base_opts())
        .await
        .unwrap();
    assert_eq!(r0["meta"]["cache_hit"], false);
    assert_eq!(r0["relations"].as_array().unwrap().len(), 1);

    let r0_again = engine
        .extract_sync(csv, "team.csv".into(), Some("text/csv".into()), base_opts())
        .await
        .unwrap();
    assert_eq!(r0_again["meta"]["cache_hit"], true);

    // 1) verification_level differs (None -> L3)
    let mut opts_l3 = base_opts();
    opts_l3.verification_level = Some(VerificationLevel::L3);
    let r_l3 = engine
        .extract_sync(
            csv,
            "team.csv".into(),
            Some("text/csv".into()),
            opts_l3.clone(),
        )
        .await
        .unwrap();
    assert_eq!(r_l3["meta"]["cache_hit"], false);
    assert_eq!(r_l3["relations"].as_array().unwrap().len(), 0);
    assert_eq!(r_l3["held"].as_array().unwrap().len(), 1);

    let r_l3_hit = engine
        .extract_sync(
            csv,
            "team.csv".into(),
            Some("text/csv".into()),
            opts_l3.clone(),
        )
        .await
        .unwrap();
    assert_eq!(r_l3_hit["meta"]["cache_hit"], true);

    // 2) verification_policy differs (None/Hold -> Reject -> Warn)
    let mut opts_l3_reject = opts_l3.clone();
    opts_l3_reject.verification_policy = Some(VerificationPolicy::Reject);
    let r_reject = engine
        .extract_sync(
            csv,
            "team.csv".into(),
            Some("text/csv".into()),
            opts_l3_reject.clone(),
        )
        .await
        .unwrap();
    assert_eq!(r_reject["meta"]["cache_hit"], false);
    assert_eq!(r_reject["relations"].as_array().unwrap().len(), 0);
    assert!(r_reject
        .get("held")
        .and_then(Value::as_array)
        .is_none_or(Vec::is_empty));

    let mut opts_l3_warn = opts_l3.clone();
    opts_l3_warn.verification_policy = Some(VerificationPolicy::Warn);
    let r_warn = engine
        .extract_sync(
            csv,
            "team.csv".into(),
            Some("text/csv".into()),
            opts_l3_warn,
        )
        .await
        .unwrap();
    assert_eq!(r_warn["meta"]["cache_hit"], false);
    assert_eq!(r_warn["relations"].as_array().unwrap().len(), 1);

    // 3) execution_mode differs
    let mut opts_fast = base_opts();
    opts_fast.execution_mode = Some(ExecutionMode::Fast);
    let r_fast = engine
        .extract_sync(
            csv,
            "team.csv".into(),
            Some("text/csv".into()),
            opts_fast.clone(),
        )
        .await
        .unwrap();
    assert_eq!(r_fast["meta"]["cache_hit"], false);
    let r_fast_hit = engine
        .extract_sync(csv, "team.csv".into(), Some("text/csv".into()), opts_fast)
        .await
        .unwrap();
    assert_eq!(r_fast_hit["meta"]["cache_hit"], true);

    let mut opts_verified = base_opts();
    opts_verified.execution_mode = Some(ExecutionMode::Verified);
    let r_verified = engine
        .extract_sync(
            csv,
            "team.csv".into(),
            Some("text/csv".into()),
            opts_verified,
        )
        .await
        .unwrap();
    assert_eq!(r_verified["meta"]["cache_hit"], false);

    // 4) prompt_version differs
    let mut opts_pv1 = base_opts();
    opts_pv1.prompt_version = Some("v1".into());
    let r_pv1 = engine
        .extract_sync(
            csv,
            "team.csv".into(),
            Some("text/csv".into()),
            opts_pv1.clone(),
        )
        .await
        .unwrap();
    assert_eq!(r_pv1["meta"]["cache_hit"], false);
    let r_pv1_hit = engine
        .extract_sync(csv, "team.csv".into(), Some("text/csv".into()), opts_pv1)
        .await
        .unwrap();
    assert_eq!(r_pv1_hit["meta"]["cache_hit"], true);

    let mut opts_pv2 = base_opts();
    opts_pv2.prompt_version = Some("v2".into());
    let r_pv2 = engine
        .extract_sync(csv, "team.csv".into(), Some("text/csv".into()), opts_pv2)
        .await
        .unwrap();
    assert_eq!(r_pv2["meta"]["cache_hit"], false);

    // 5) source_title differs (also visible in auto_ontology_mcp output)
    let mut opts_t1 = base_opts();
    opts_t1.output_format = OutputFormat::AutoOntologyMcp;
    opts_t1.source_title = Some("Report A".into());
    let r_t1 = engine
        .extract_sync(
            csv,
            "team.csv".into(),
            Some("text/csv".into()),
            opts_t1.clone(),
        )
        .await
        .unwrap();
    assert_eq!(r_t1["meta"]["cache_hit"], false);
    assert_eq!(r_t1["source"]["title"], "Report A");

    let mut opts_t2 = opts_t1.clone();
    opts_t2.source_title = Some("Report B".into());
    let r_t2 = engine
        .extract_sync(csv, "team.csv".into(), Some("text/csv".into()), opts_t2)
        .await
        .unwrap();
    assert_eq!(r_t2["meta"]["cache_hit"], false);
    assert_eq!(r_t2["source"]["title"], "Report B");

    // 6) source_author differs
    let mut opts_a1 = opts_t1.clone();
    opts_a1.source_author = Some("Alice".into());
    let r_a1 = engine
        .extract_sync(
            csv,
            "team.csv".into(),
            Some("text/csv".into()),
            opts_a1.clone(),
        )
        .await
        .unwrap();
    assert_eq!(r_a1["meta"]["cache_hit"], false);
    assert_eq!(r_a1["source"]["author"], "Alice");

    let r_a1_hit = engine
        .extract_sync(csv, "team.csv".into(), Some("text/csv".into()), opts_a1)
        .await
        .unwrap();
    assert_eq!(r_a1_hit["meta"]["cache_hit"], true);

    let mut opts_a2 = opts_t1.clone();
    opts_a2.source_author = Some("Bob".into());
    let r_a2 = engine
        .extract_sync(csv, "team.csv".into(), Some("text/csv".into()), opts_a2)
        .await
        .unwrap();
    assert_eq!(r_a2["meta"]["cache_hit"], false);
    assert_eq!(r_a2["source"]["author"], "Bob");

    // 7) source_uri differs
    let mut opts_u1 = opts_t1.clone();
    opts_u1.source_uri = Some("https://example.com/report/v1".into());
    let r_u1 = engine
        .extract_sync(
            csv,
            "team.csv".into(),
            Some("text/csv".into()),
            opts_u1.clone(),
        )
        .await
        .unwrap();
    assert_eq!(r_u1["meta"]["cache_hit"], false);
    assert_eq!(r_u1["source"]["uri"], "https://example.com/report/v1");

    let r_u1_hit = engine
        .extract_sync(csv, "team.csv".into(), Some("text/csv".into()), opts_u1)
        .await
        .unwrap();
    assert_eq!(r_u1_hit["meta"]["cache_hit"], true);

    let mut opts_u2 = opts_t1;
    opts_u2.source_uri = Some("https://example.com/report/v2".into());
    let r_u2 = engine
        .extract_sync(csv, "team.csv".into(), Some("text/csv".into()), opts_u2)
        .await
        .unwrap();
    assert_eq!(r_u2["meta"]["cache_hit"], false);
    assert_eq!(r_u2["source"]["uri"], "https://example.com/report/v2");
}

// ===========================================================================
// 4. CLI flags and `--merge` post-merge verification
// ===========================================================================

fn cli_bin() -> Command {
    let mut c = Command::new(env!("CARGO_BIN_EXE_ontology-anything"));
    c.current_dir(env!("CARGO_MANIFEST_DIR"))
        .env_remove("OPENROUTER_API_KEY")
        .env_remove("ONTOLOGY_CONFIG")
        .env_remove("RUST_LOG");
    c
}

#[test]
fn cli_flags_and_merge_folder_apply_post_merge_l3_verification() {
    let dir = tempfile::tempdir().expect("tempdir");
    let schema_path = dir.path().join("schema.json");
    std::fs::write(
        &schema_path,
        serde_json::to_string_pretty(&team_schema()).unwrap(),
    )
    .unwrap();

    let data_dir = dir.path().join("inbox");
    std::fs::create_dir_all(&data_dir).unwrap();
    let file_a = data_dir.join("a.csv");
    let file_b = data_dir.join("b.csv");
    std::fs::write(
        &file_a,
        "person,project\nAlex Chen,Ontology Engine\nNaru Sol,Data Pipeline\n",
    )
    .unwrap();
    std::fs::write(
        &file_b,
        "person,project\nAlex Chen,Ontology Engine\nMinho Park,Search Index\n",
    )
    .unwrap();

    // Single file with --verification-level L3 --verification-policy hold --execution-mode verified
    let single_out = cli_bin()
        .args([
            "extract",
            file_a.to_str().unwrap(),
            "--offline",
            "--schema",
            schema_path.to_str().unwrap(),
            "-m",
            "strict",
            "--verification-level",
            "L3",
            "--verification-policy",
            "hold",
            "--execution-mode",
            "verified",
        ])
        .output()
        .expect("run single-file CLI");
    assert!(
        single_out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&single_out.stderr)
    );
    let single_doc: Value = serde_json::from_slice(&single_out.stdout).expect("valid JSON");
    assert_eq!(single_doc["relations"].as_array().unwrap().len(), 0);
    assert_eq!(single_doc["held"].as_array().unwrap().len(), 2);

    // Folder with --merge --verification-level l3 --verification-policy hold:
    // cross-file relation (Alex Chen -> Ontology Engine) survives, single-file relations go to held.
    let merge_hold = cli_bin()
        .args([
            "extract",
            data_dir.to_str().unwrap(),
            "--offline",
            "--schema",
            schema_path.to_str().unwrap(),
            "-m",
            "strict",
            "--merge",
            "--verification-level",
            "l3",
            "--verification-policy",
            "hold",
            "--execution-mode",
            "balanced",
        ])
        .output()
        .expect("run --merge hold CLI");
    assert!(
        merge_hold.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&merge_hold.stderr)
    );
    let merged_doc: Value = serde_json::from_slice(&merge_hold.stdout).expect("valid JSON");
    assert_eq!(
        rel_triples(&merged_doc),
        vec![("Alex Chen".into(), "LEADS".into(), "Ontology Engine".into())],
        "only cross-file relation should remain after --merge L3+Hold: {merged_doc}"
    );
    let held = merged_doc["held"].as_array().expect("held array");
    assert_eq!(
        held.len(),
        2,
        "two single-file relations should be held: {held:?}"
    );
    for h in held {
        assert_eq!(h["reason"], "low_agreement");
        assert_eq!(h["detail"]["level"], "L3");
    }

    // Folder with --merge --verification-level l3 --verification-policy reject:
    let merge_reject = cli_bin()
        .args([
            "extract",
            data_dir.to_str().unwrap(),
            "--offline",
            "--schema",
            schema_path.to_str().unwrap(),
            "-m",
            "strict",
            "--merge",
            "--verification-level",
            "l3",
            "--verification-policy",
            "reject",
        ])
        .output()
        .expect("run --merge reject CLI");
    assert!(
        merge_reject.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&merge_reject.stderr)
    );
    let reject_doc: Value = serde_json::from_slice(&merge_reject.stdout).expect("valid JSON");
    assert_eq!(
        rel_triples(&reject_doc),
        vec![("Alex Chen".into(), "LEADS".into(), "Ontology Engine".into())]
    );
    assert!(reject_doc
        .get("held")
        .and_then(Value::as_array)
        .is_none_or(Vec::is_empty));
}
