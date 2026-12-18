//! Comprehensive integration tests covering all 10 OA-160 roadmap capabilities:
//! 1. `replay` (verified via `ontology_bench --schema-robustness --check --repro-check` + docs sync)
//! 2. `evidence`: L0..L4 verification levels, negation/direction/same-type/failure classification,
//!    warn/hold/reject policies, and storage-output exclusion of held direction conflicts.
//! 3. `schema`: user schema normalization, inverse relations, multilingual pronouns & cross-sentence
//!    context, candidate re-check, and canonical F1 + failure-cause reporting.
//! 4. `routing`: fast/economical/balanced/verified routing and v14/v16/v17 comparison.
//! 5. `constraints`: Ossie observed patterns vs confirmed constraints and refund counterexample.
//! 6. `bundle`: multi-file reconciliation (contracts, transactions, meeting notes, org chart,
//!    product catalog), homonym protection, pre-merge ID/evidence preservation, reversible split,
//!    and merge accuracy.
//! 7. `semantics`: 9 semantic constructs + all 16 domain extractors distinguishing events vs
//!    conditions and claims vs facts.
//! 8. `inference`: deterministic structural inference (composite keys, partial refs, FDs,
//!    hierarchies, units, temporal, conditional rules) with 0 AI calls + ambiguous-only escalation.
//! 9. `formats`: Property Graph, JSON-LD, Turtle/OWL, MCP preservation of time, inheritance,
//!    provenance, and `loss_report`.
//! 10. `strategies`: composable 6-stage pipeline, legacy strategy compatibility, and 10x scorecard
//!     reporting UFR and precision separately.

use std::collections::{BTreeMap, HashSet};
use std::sync::Arc;

use async_trait::async_trait;
use serde_json::json;

use ontology_engine::error::Result;
use ontology_engine::ir::{Entity, ExtractionMeta, Modality, OntologyIR, Provenance, Relation};
use ontology_engine::ontologybench::inference::infer_structure;
use ontology_engine::ontologybench::lake::RawTable;
use ontology_engine::ontologybench::ossie::{
    evaluate_value_against_rules, extract_observed_rules, RuleStatus, RuleVerdict,
};
use ontology_engine::ontologybench::profile::profile_table;
use ontology_engine::pipeline::bundle::{
    evaluate_merge_accuracy, reconcile_bundle, split_merged_entity, BundleFile,
    CrossFileConflictKind,
};
use ontology_engine::pipeline::direction::held_reversed_with_policy;
use ontology_engine::pipeline::evidence_levels::{apply_verification, ConflictKind};
use ontology_engine::pipeline::routing::{build_comparison_table, select_route, InputProfile};
use ontology_engine::pipeline::schema_driven::recover::{
    contains_multilingual_pronoun, has_negation, normalize_schema_label, recover_relations,
};
use ontology_engine::pipeline::semantics::{
    extract_domain_semantics, DomainKind, EpistemicStatus, Polarity, SemanticKind,
};
use ontology_engine::pipeline::stages::{
    build_ten_x_scorecard, ComposableStrategy, DefaultMergeStage, DeterministicRepairStage,
    EntityExtractStage, LayeredVerifyStage, PassthroughChunkStage, RelationExtractStage,
};
use ontology_engine::pipeline::{ExtractionStrategy, PipelineContext};
use ontology_engine::preprocess::{MultimodalChunk, PreprocessedInput};
use ontology_engine::provider::offline::OfflineProvider;
use ontology_engine::schema::{
    ExecutionMode, ExtractionOptions, OntologySchema, OutputFormat, SchemaMode, VerificationLevel,
    VerificationPolicy,
};
use ontology_engine::serializer::loss_report::serialize_with_loss_report;
use ontology_engine::serializer::serialize_ir;

fn mk_ent(id: &str, ty: &str, name: &str, extra: serde_json::Value, ev: &str) -> Entity {
    let mut props = BTreeMap::new();
    props.insert("name".into(), json!(name));
    if let Some(obj) = extra.as_object() {
        for (k, v) in obj {
            props.insert(k.clone(), v.clone());
        }
    }
    let mut p = Provenance::empty(Modality::Text);
    p.evidence = Some(ev.into());
    p.verified = Some(true);
    Entity {
        typed_by_source: false,
        id: id.into(),
        entity_type: ty.into(),
        properties: props,
        aliases: Vec::new(),
        provenance: vec![p],
        confidence: Some(0.9),
        lineage: None,
        status: None,
        retracted_reason: None,
    }
}

fn mk_rel(
    id: &str,
    ty: &str,
    src: &str,
    dst: &str,
    ev: &str,
    verified: bool,
    extra: serde_json::Value,
) -> Relation {
    let mut props = BTreeMap::new();
    if let Some(obj) = extra.as_object() {
        for (k, v) in obj {
            props.insert(k.clone(), v.clone());
        }
    }
    let mut p = Provenance::empty(Modality::Text);
    p.evidence = Some(ev.into());
    p.verified = Some(verified);
    Relation {
        roles: Default::default(),
        id: id.into(),
        relation_type: ty.into(),
        source_id: src.into(),
        target_id: dst.into(),
        properties: props,
        provenance: vec![p],
        confidence: Some(0.85),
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
// 2. Evidence levels (L0..L4), conflict classes, warn/hold/reject, direction
// ===========================================================================

#[test]
fn roadmap_evidence_levels_and_policies_exclude_held_from_storage() {
    let schema: OntologySchema = serde_json::from_value(json!({
        "entity_types": [{"name": "Person"}, {"name": "Company"}],
        "relation_types": [
            {"name": "WORKS_FOR", "source": "Person", "target": "Company"},
            {"name": "MANAGES", "source": "Person", "target": "Person"}
        ]
    }))
    .unwrap();
    let source = "Alice does not work for Acme Corp. Bob works for Acme Corp. Carol manages Dave. Dave manages Carol.";

    let base_ir = || {
        mk_ir(
            schema.clone(),
            vec![
                mk_ent("e1", "Person", "Alice", json!({}), "Alice"),
                mk_ent("e2", "Company", "Acme Corp", json!({}), "Acme Corp"),
                mk_ent("e3", "Person", "Bob", json!({}), "Bob"),
                mk_ent("e4", "Person", "Carol", json!({}), "Carol"),
                mk_ent("e5", "Person", "Dave", json!({}), "Dave"),
            ],
            vec![
                // Negated relation
                mk_rel(
                    "r_neg",
                    "WORKS_FOR",
                    "e1",
                    "e2",
                    "Alice does not work for Acme Corp.",
                    true,
                    json!({}),
                ),
                // Direction-reversed relation (evidence says Bob works for Acme Corp, but rel has Acme -> Bob? test WORKS_FOR with reversed evidence)
                mk_rel(
                    "r_rev",
                    "WORKS_FOR",
                    "e2",
                    "e3",
                    "Bob works for Acme Corp.",
                    true,
                    json!({}),
                ),
                // Conflicting same-type bidirectional relations
                mk_rel(
                    "r_same1",
                    "MANAGES",
                    "e4",
                    "e5",
                    "Carol manages Dave.",
                    true,
                    json!({}),
                ),
                mk_rel(
                    "r_same2",
                    "MANAGES",
                    "e5",
                    "e4",
                    "Dave manages Carol.",
                    true,
                    json!({}),
                ),
                // Unverified citation failure
                mk_rel(
                    "r_fail",
                    "WORKS_FOR",
                    "e3",
                    "e2",
                    "Fabricated quote not in text",
                    false,
                    json!({}),
                ),
                // Clean valid relation
                mk_rel(
                    "r_ok",
                    "WORKS_FOR",
                    "e3",
                    "e2",
                    "Bob works for Acme Corp.",
                    true,
                    json!({}),
                ),
            ],
        )
    };

    // L0: unchecked pass-through keeps all 6 relations
    let mut ir_l0 = base_ir();
    let rep_l0 = apply_verification(
        &mut ir_l0,
        Some(&schema),
        source,
        VerificationLevel::L0,
        VerificationPolicy::Hold,
    );
    assert_eq!(ir_l0.relations.len(), 6);
    assert!(rep_l0.findings.is_empty());

    // L2 + Hold: removes negation, direction_reversal, same_type_relation, verification_failure
    let mut ir_hold = base_ir();
    let rep_hold = apply_verification(
        &mut ir_hold,
        Some(&schema),
        source,
        VerificationLevel::L2,
        VerificationPolicy::Hold,
    );
    let kinds: HashSet<ConflictKind> = rep_hold.findings.iter().map(|f| f.conflict_kind).collect();
    assert!(kinds.contains(&ConflictKind::Negation));
    assert!(kinds.contains(&ConflictKind::DirectionReversal));
    assert!(kinds.contains(&ConflictKind::SameTypeRelation));
    assert!(kinds.contains(&ConflictKind::VerificationFailure));
    assert_eq!(
        ir_hold.relations.len(),
        1,
        "only r_ok should remain in storage output"
    );
    assert_eq!(ir_hold.relations[0].id, "r_ok");
    assert_eq!(ir_hold.held.len(), 5);

    // Storage output (PropertyGraph & MCP) must NOT contain any held relation
    let pg = serialize_ir(&ir_hold, OutputFormat::PropertyGraph);
    assert_eq!(pg["relations"].as_array().unwrap().len(), 1);
    let mcp = serialize_ir(&ir_hold, OutputFormat::AutoOntologyMcp);
    assert!(
        !mcp["records"]
            .to_string()
            .contains("Alice does not work for Acme Corp.")
            && !mcp["concepts"]
                .to_string()
                .contains("Alice does not work for Acme Corp."),
        "held negated relation must not mix into emitted MCP records/concepts"
    );

    // L2 + Warn: keeps relations and adds warnings
    let mut ir_warn = base_ir();
    let rep_warn = apply_verification(
        &mut ir_warn,
        Some(&schema),
        source,
        VerificationLevel::L2,
        VerificationPolicy::Warn,
    );
    assert_eq!(ir_warn.relations.len(), 6);
    assert_eq!(rep_warn.warned, 5);
    assert!(!ir_warn.meta.warnings.is_empty());

    // L2 + Reject: removes failing relations and does not even keep them in held
    let mut ir_rej = base_ir();
    let rep_rej = apply_verification(
        &mut ir_rej,
        Some(&schema),
        source,
        VerificationLevel::L2,
        VerificationPolicy::Reject,
    );
    assert_eq!(ir_rej.relations.len(), 1);
    assert_eq!(rep_rej.rejected, 5);
    assert!(ir_rej.held.is_empty());

    // L3 requires >= 2 independent sources
    let mut ir_l3 = mk_ir(
        schema.clone(),
        vec![
            mk_ent("e3", "Person", "Bob", json!({}), "Bob"),
            mk_ent("e2", "Company", "Acme Corp", json!({}), "Acme Corp"),
        ],
        vec![mk_rel(
            "r_ok",
            "WORKS_FOR",
            "e3",
            "e2",
            "Bob works for Acme Corp.",
            true,
            json!({}),
        )],
    );
    let rep_l3 = apply_verification(
        &mut ir_l3,
        Some(&schema),
        source,
        VerificationLevel::L3,
        VerificationPolicy::Hold,
    );
    assert!(rep_l3
        .findings
        .iter()
        .any(|f| f.conflict_kind == ConflictKind::SingleSourceOnly));
    assert!(ir_l3.relations.is_empty());
}

#[test]
fn roadmap_evidence_direction_check_excludes_mirrored_relation_under_hold_policy() {
    let schema: OntologySchema = serde_json::from_value(json!({
        "entity_types": [{"name": "Patient"}, {"name": "Medication"}],
        "relation_types": [
            {"name": "TAKES", "source": "Medication", "target": "Patient"}
        ]
    }))
    .unwrap();
    // First read bent the fact to fit the backwards schema: Medication -> Patient
    let mut first = mk_ir(
        schema.clone(),
        vec![
            mk_ent("m1", "Medication", "Ticagrelor", json!({}), "Ticagrelor"),
            mk_ent("p1", "Patient", "Elliot Marsh", json!({}), "Elliot Marsh"),
        ],
        vec![mk_rel(
            "r_bent",
            "TAKES",
            "m1",
            "p1",
            "Elliot Marsh takes Ticagrelor.",
            true,
            json!({}),
        )],
    );
    // Blind read stated the real direction: Patient -> Medication
    let blind = mk_ir(
        schema.clone(),
        vec![
            mk_ent("b1", "Patient", "Elliot Marsh", json!({}), "Elliot Marsh"),
            mk_ent("b2", "Medication", "Ticagrelor", json!({}), "Ticagrelor"),
        ],
        vec![mk_rel(
            "rb1",
            "TAKES",
            "b1",
            "b2",
            "Elliot Marsh takes Ticagrelor.",
            true,
            json!({}),
        )],
    );

    let added = held_reversed_with_policy(&schema, &blind, &mut first, VerificationPolicy::Hold);
    assert_eq!(added, 1);
    assert!(
        first.relations.is_empty(),
        "mirrored bent relation must be excluded from emitted storage output under Hold policy"
    );
    assert_eq!(first.held.len(), 1);
    assert_eq!(
        first.held[0].detail.as_ref().unwrap()["conflict_kind"],
        "direction_reversal"
    );
}

// ===========================================================================
// 3. Schema normalization, inverse relations, multilingual, cross-sentence
// ===========================================================================

#[test]
fn roadmap_schema_normalization_inverse_multilingual_and_cross_sentence_recovery() {
    assert_eq!(
        normalize_schema_label("worksForCompany"),
        "works for company"
    );
    assert_eq!(normalize_schema_label("출신_학교"), "출신 학교");
    assert!(contains_multilingual_pronoun(
        "그녀는 서울대학교를 졸업했다."
    ));
    assert!(contains_multilingual_pronoun("Er arbeitete für Siemens."));
    assert!(has_negation("He did not work for Acme."));

    // Inverted schema: EMPLOYS (Organization -> Person), FOUNDED (Person -> Organization)
    let schema: OntologySchema = serde_json::from_value(json!({
        "entity_types": [{"name": "Person"}, {"name": "Organization"}],
        "relation_types": [
            {"name": "EMPLOYS", "source": "Organization", "target": "Person", "description": "Organization employs Person"},
            {"name": "FOUNDED", "source": "Person", "target": "Organization", "description": "Person founded Organization"}
        ]
    }))
    .unwrap();

    let text =
        "Ada Lovelace founded Analytical Labs. She later worked for Analytical Labs in London.";
    let chunk = MultimodalChunk {
        chunk_id: 0,
        modality: Modality::Text,
        text: Some(text.into()),
        images: Vec::new(),
        audio: None,
        provenance: Provenance::empty(Modality::Text),
    };
    let entities = vec![
        mk_ent("e1", "Person", "Ada Lovelace", json!({}), "Ada Lovelace"),
        mk_ent(
            "e2",
            "Organization",
            "Analytical Labs",
            json!({}),
            "Analytical Labs",
        ),
    ];
    // Simulate a model reply that emitted EMPLOYS in swapped (Person -> Organization) direction
    // with a cross-sentence pronoun quote.
    let reply = json!({
        "entities": [
            {"id": "p1", "type": "Person", "name": "Ada Lovelace"},
            {"id": "o1", "type": "Organization", "name": "Analytical Labs"}
        ],
        "relations": [
            {
                "type": "EMPLOYS",
                "source_id": "p1",
                "target_id": "o1",
                "evidence": "She later worked for Analytical Labs"
            }
        ]
    });
    let mut relations = Vec::new();
    let mut held = Vec::new();
    let mut next_id = 1;
    let replies = [(chunk, reply)];
    let added = recover_relations(
        &schema,
        text,
        std::slice::from_ref(&replies[0].0),
        &replies,
        &entities,
        &mut relations,
        &mut held,
        &mut next_id,
    );
    assert!(
        added >= 2,
        "expected both swapped EMPLOYS and candidate FOUNDED to be recovered"
    );
    assert!(
        relations
            .iter()
            .any(|r| r.relation_type == "EMPLOYS" && r.source_id == "e2" && r.target_id == "e1"),
        "swapped EMPLOYS should be aligned to Organization -> Person"
    );
    assert!(
        relations
            .iter()
            .any(|r| r.relation_type == "FOUNDED" && r.source_id == "e1" && r.target_id == "e2"),
        "missing candidate FOUNDED should be recovered from text"
    );
}

// ===========================================================================
// 4. Routing modes (`fast`, `economical`, `balanced`, `verified`) & comparison
// ===========================================================================

#[test]
fn roadmap_routing_four_modes_and_legacy_comparison() {
    let structured_low_unc = InputProfile {
        modality: Modality::Text,
        is_structured: true,
        char_len: 1200,
        uncertainty: 0.10,
        multi_file: false,
    };
    let prose_high_unc = InputProfile {
        modality: Modality::Text,
        is_structured: false,
        char_len: 8000,
        uncertainty: 0.80,
        multi_file: true,
    };

    let fast_s = select_route(ExecutionMode::Fast, &structured_low_unc);
    assert_eq!(fast_s.route_tier, "deterministic");
    assert_eq!(fast_s.max_ai_calls_per_doc, 0);

    let econ_p = select_route(ExecutionMode::Economical, &prose_high_unc);
    assert_eq!(econ_p.route_tier, "escalated");
    assert!(econ_p.escalate_model.is_some());

    let bal_p = select_route(ExecutionMode::Balanced, &prose_high_unc);
    assert_eq!(bal_p.verification_level, VerificationLevel::L2);

    let ver_p = select_route(ExecutionMode::Verified, &prose_high_unc);
    assert!(ver_p.enable_relation_review);
    assert!(ver_p.enable_direction_check);
    assert_eq!(ver_p.verification_level, VerificationLevel::L4);

    let table = build_comparison_table();
    for expected in [
        "fast",
        "economical",
        "balanced",
        "verified",
        "grounded_v14",
        "grounded_v16",
        "grounded_v17",
    ] {
        assert!(
            table.iter().any(|r| r.name == expected),
            "missing comparison row {expected}"
        );
    }
    let fast = table.iter().find(|r| r.name == "fast").unwrap();
    let v17 = table.iter().find(|r| r.name == "grounded_v17").unwrap();
    assert!(fast.p95_latency_ms < v17.p95_latency_ms);
    assert!(fast.total_cost_usd < v17.total_cost_usd);
    assert!(fast.ai_calls < v17.ai_calls);
}

// ===========================================================================
// 5. Ossie observed patterns vs confirmed constraints & refund counterexample
// ===========================================================================

#[test]
fn roadmap_constraints_distinguishes_observed_patterns_and_allows_refunds() {
    let table = RawTable {
        rel_path: "orders.csv".into(),
        source_kind: "csv",
        columns: vec!["order_id".into(), "order_date".into(), "amount".into()],
        rows: 5,
        truncated: false,
        values: vec![
            vec![
                Some("ORD-0001".into()),
                Some("ORD-0002".into()),
                Some("ORD-0003".into()),
                Some("ORD-0004".into()),
                Some("ORD-0005".into()),
            ],
            vec![
                Some("2026-01-01".into()),
                Some("2026-01-15".into()),
                Some("2026-02-01".into()),
                Some("2026-02-10".into()),
                Some("2026-03-01".into()),
            ],
            vec![
                Some("120.50".into()),
                Some("85.00".into()),
                Some("240.00".into()),
                Some("49.99".into()),
                Some("310.25".into()),
            ],
        ],
        type_hints: vec![None, None, None],
        parse: Default::default(),
    };
    let prof = profile_table(&table);
    let rules = extract_observed_rules(&table, &prof, "Orders", &HashSet::new());

    // `amount >= 0` MUST be an unapproved observed_pattern, NOT a confirmed_constraint.
    let amt_rule = rules
        .iter()
        .find(|r| r.column == "amount")
        .expect("amount pattern");
    assert_eq!(amt_rule.status, RuleStatus::ObservedPattern);
    assert!(!amt_rule.approved);
    assert_eq!(amt_rule.sample_size, 5);
    assert_eq!(amt_rule.satisfaction_rate, 1.0);
    assert_eq!(amt_rule.exceptions, 0);
    assert_eq!(amt_rule.source, "orders.csv");
    assert_eq!(
        amt_rule.period,
        Some(("2026-01-01".into(), "2026-03-01".into()))
    );

    // `order_id` regex IS a confirmed constraint on the primary key.
    let id_rule = rules
        .iter()
        .find(|r| r.column == "order_id")
        .expect("order_id rule");
    assert_eq!(id_rule.status, RuleStatus::ConfirmedConstraint);
    assert!(id_rule.approved);

    // Refund counterexample: negative refund `-49.99` MUST NOT be rejected!
    let refund_verdict = evaluate_value_against_rules(&rules, "amount", "-49.99");
    assert!(
        matches!(refund_verdict, RuleVerdict::Warned(_)),
        "legitimate negative refund should only warn on observed pattern, never reject: {refund_verdict:?}"
    );
    // Malformed order_id IS rejected because it violates a confirmed constraint.
    let bad_id_verdict = evaluate_value_against_rules(&rules, "order_id", "INVALID");
    assert!(matches!(bad_id_verdict, RuleVerdict::Rejected(_)));
}

// ===========================================================================
// 6. Multi-file bundle reconciliation, homonyms, splitability, accuracy
// ===========================================================================

#[test]
fn roadmap_bundle_reconciles_five_domains_guards_homonyms_and_splits() {
    let files = vec![
        BundleFile {
            file_name: "contract.pdf".into(),
            domain: "contract".into(),
            entities: vec![
                mk_ent(
                    "c_p1",
                    "Person",
                    "Alex Chen",
                    json!({"employee_id": "EMP-101", "department": "Finance"}),
                    "Signed by Alex Chen (EMP-101, Finance)",
                ),
                mk_ent(
                    "c_deal",
                    "Contract",
                    "MSA-2026",
                    json!({"contract_id": "MSA-2026", "amount": 50000, "currency": "USD", "end_date": "2026-12-31"}),
                    "Contract MSA-2026 total 50000 USD through 2026-12-31",
                ),
            ],
            relations: vec![mk_rel(
                "cr1",
                "SIGNED",
                "c_p1",
                "c_deal",
                "Alex Chen signed MSA-2026",
                true,
                json!({}),
            )],
        },
        BundleFile {
            file_name: "transactions.csv".into(),
            domain: "transactions".into(),
            entities: vec![mk_ent(
                "t_deal",
                "Contract",
                "MSA-2026",
                json!({"contract_id": "MSA-2026", "amount": 52500, "currency": "EUR", "end_date": "2027-01-31"}),
                "Ledger row MSA-2026 billed 52500 EUR until 2027-01-31",
            )],
            relations: vec![],
        },
        BundleFile {
            file_name: "meeting_notes.md".into(),
            domain: "meeting_notes".into(),
            entities: vec![mk_ent(
                "m_p2",
                "Person",
                "Alex Chen",
                json!({"employee_id": "EMP-204", "department": "Legal"}),
                "Alex Chen (EMP-204, Legal) reviewed compliance",
            )],
            relations: vec![],
        },
        BundleFile {
            file_name: "org_chart.json".into(),
            domain: "org_chart".into(),
            entities: vec![mk_ent(
                "o_p1",
                "Person",
                "Alex Chen",
                json!({"employee_id": "EMP-101", "department": "Finance"}),
                "EMP-101 Alex Chen - Finance",
            )],
            relations: vec![],
        },
        BundleFile {
            file_name: "product_catalog.csv".into(),
            domain: "product_catalog".into(),
            entities: vec![mk_ent(
                "prod_1",
                "Product",
                "Aurora Sensor",
                json!({"sku": "SKU-900", "price": 199.0, "unit": "USD"}),
                "SKU-900 Aurora Sensor 199.0 USD",
            )],
            relations: vec![],
        },
    ];

    let mut rec = reconcile_bundle(&files);

    // Homonym protection: EMP-101 (Finance) and EMP-204 (Legal) are BOTH named "Alex Chen"
    // and must NOT be merged!
    let alexes: Vec<_> = rec
        .entities
        .iter()
        .filter(|e| e.properties.get("name").and_then(|v| v.as_str()) == Some("Alex Chen"))
        .collect();
    assert_eq!(
        alexes.len(),
        2,
        "homonyms with distinct employee_id/department must stay separate"
    );
    assert!(!rec.homonym_separations.is_empty());

    // Cross-file conflicts on MSA-2026: amount, currency (unit), and end_date (period)
    let conflict_kinds: HashSet<CrossFileConflictKind> =
        rec.conflicts.iter().map(|c| c.kind).collect();
    assert!(conflict_kinds.contains(&CrossFileConflictKind::AmountMismatch));
    assert!(conflict_kinds.contains(&CrossFileConflictKind::UnitMismatch));
    assert!(conflict_kinds.contains(&CrossFileConflictKind::PeriodMismatch));

    // Merge accuracy against gold clusters
    let gold = vec![
        vec![
            ("contract.pdf".into(), "c_p1".into()),
            ("org_chart.json".into(), "o_p1".into()),
        ],
        vec![
            ("contract.pdf".into(), "c_deal".into()),
            ("transactions.csv".into(), "t_deal".into()),
        ],
        vec![("meeting_notes.md".into(), "m_p2".into())],
        vec![("product_catalog.csv".into(), "prod_1".into())],
    ];
    let acc = evaluate_merge_accuracy(&rec, &gold);
    assert_eq!(acc.precision, 1.0);
    assert_eq!(acc.recall, 1.0);
    assert_eq!(acc.f1, 1.0);

    // Splitability: splitting the merged Alex Chen (EMP-101) restores both original IDs and provenance
    let merged_alex_id = rec
        .entities
        .iter()
        .find(|e| e.pre_merge_members.len() == 2 && e.entity_type == "Person")
        .unwrap()
        .id
        .clone();
    let restored = split_merged_entity(&mut rec, &merged_alex_id).expect("split succeeds");
    assert_eq!(restored.len(), 2);
    assert!(restored
        .iter()
        .any(|e| e.pre_merge_members[0].original_id == "c_p1"));
    assert!(restored
        .iter()
        .any(|e| e.pre_merge_members[0].original_id == "o_p1"));
}

// ===========================================================================
// 7. Semantic IR (9 constructs) + 16 domain extractors
// ===========================================================================

#[test]
fn roadmap_semantics_all_16_domains_and_event_condition_claim_fact_distinction() {
    let samples: Vec<(DomainKind, &str)> = vec![
        (DomainKind::SourceCode, "pub fn process(x: i32) { if x < 0 { return Err(\"negative\"); } }"),
        (DomainKind::Config, "retry_enabled = false\nmax_retries = 3\nunless_maintenance = true"),
        (DomainKind::EventLog, "2026-12-01T10:00:00Z ERROR billing_svc PENDING -> FAILED caused by timeout"),
        (DomainKind::TimeSeries, "ts,metric,value\n2026-12-01T00:00Z,cpu_pct,20.0\n2026-12-01T01:00Z,cpu_pct,22.0\n2026-12-01T02:00Z,cpu_pct,95.0"),
        (DomainKind::Email, "From: alice@acme.com\nDate: 2026-12-02\nIf vendor delays shipment, we will pause billing.\nThe patch might reduce latency."),
        (DomainKind::Dialogue, "Bob: We did not approve the budget.\nCarol: It will likely pass next week."),
        (DomainKind::FormulaSpreadsheet, "C2 = A2 + B2\nD2 = IF(C2 > 100, \"HIGH\", \"LOW\")"),
        (DomainKind::ApiSpec, "POST /v1/orders returns 200 or 401 when auth missing"),
        (DomainKind::DataSpec, "user_id: uuid not null\nretention: 90 days ttl"),
        (DomainKind::SpatialData, "Station A within Zone 1 at 37.5665, 126.9780"),
        (DomainKind::ResearchPaper, "We hypothesize that sparse attention may lower memory usage. Benchmark accuracy reached 91.2 percent."),
        (DomainKind::Experiment, "caching -> latency reduced (p < 0.01)"),
        (DomainKind::Cad, "Bracket_A: 25.0 mm +/- 0.05"),
        (DomainKind::Bim, "IfcWall(Level 2, fire_rating=2h)"),
        (DomainKind::UiScreen, "on submit_click: Editing -> Submitted"),
        (DomainKind::UserBehavior, "u42 | 2026-12-03T09:00Z | view_product\nu42 | 2026-12-03T09:02Z | checkout"),
    ];

    assert_eq!(samples.len(), DomainKind::ALL.len());
    let mut seen_kinds = HashSet::new();
    let mut saw_fact = false;
    let mut saw_claim = false;
    let mut saw_negated = false;

    for (kind, sample) in samples {
        let ex = extract_domain_semantics(kind, sample);
        assert!(
            !ex.statements.is_empty(),
            "domain {:?} produced no statements",
            kind
        );
        for st in &ex.statements {
            seen_kinds.insert(st.kind);
            if st.epistemic_status == EpistemicStatus::Fact {
                saw_fact = true;
            }
            if matches!(
                st.epistemic_status,
                EpistemicStatus::Claim | EpistemicStatus::Hypothesis
            ) {
                saw_claim = true;
            }
            if st.polarity == Polarity::Negated {
                saw_negated = true;
            }
        }
    }

    assert!(seen_kinds.contains(&SemanticKind::Event));
    assert!(seen_kinds.contains(&SemanticKind::Temporal));
    assert!(seen_kinds.contains(&SemanticKind::StateTransition));
    assert!(seen_kinds.contains(&SemanticKind::Condition));
    assert!(seen_kinds.contains(&SemanticKind::Exception));
    assert!(seen_kinds.contains(&SemanticKind::Claim));
    assert!(seen_kinds.contains(&SemanticKind::Causality));
    assert!(saw_fact && saw_claim && saw_negated);
}

// ===========================================================================
// 8. Deterministic structural inference (0 AI calls)
// ===========================================================================

#[test]
fn roadmap_inference_deterministic_keys_deps_hierarchies_units_temporal_conditional() {
    let orders = RawTable {
        rel_path: "orders.csv".into(),
        source_kind: "csv",
        columns: vec![
            "tenant_id".into(),
            "seq_no".into(),
            "customer_id".into(),
            "city".into(),
            "state".into(),
            "country".into(),
            "amount_usd".into(),
            "start_date".into(),
            "end_date".into(),
            "status".into(),
            "currency".into(),
        ],
        rows: 6,
        truncated: false,
        values: vec![
            vec![
                Some("T1".into()),
                Some("T1".into()),
                Some("T1".into()),
                Some("T2".into()),
                Some("T2".into()),
                Some("T2".into()),
            ],
            vec![
                Some("1".into()),
                Some("2".into()),
                Some("3".into()),
                Some("1".into()),
                Some("2".into()),
                Some("3".into()),
            ],
            vec![
                Some("C1".into()),
                Some("C2".into()),
                Some("C3".into()),
                Some("C1".into()),
                Some("C2".into()),
                Some("C99".into()),
            ],
            vec![
                Some("Austin".into()),
                Some("Dallas".into()),
                Some("Miami".into()),
                Some("Toronto".into()),
                Some("Ottawa".into()),
                Some("Austin".into()),
            ],
            vec![
                Some("TX".into()),
                Some("TX".into()),
                Some("FL".into()),
                Some("ON".into()),
                Some("ON".into()),
                Some("TX".into()),
            ],
            vec![
                Some("US".into()),
                Some("US".into()),
                Some("US".into()),
                Some("CA".into()),
                Some("CA".into()),
                Some("US".into()),
            ],
            vec![
                Some("100".into()),
                Some("200".into()),
                Some("-50".into()),
                Some("150".into()),
                Some("-25".into()),
                Some("300".into()),
            ],
            vec![
                Some("2026-01-01".into()),
                Some("2026-01-05".into()),
                Some("2026-02-01".into()),
                Some("2026-02-10".into()),
                Some("2026-03-01".into()),
                Some("2026-03-10".into()),
            ],
            vec![
                Some("2026-01-10".into()),
                Some("2026-01-20".into()),
                Some("2026-02-15".into()),
                Some("2026-02-20".into()),
                Some("2026-03-15".into()),
                Some("2026-03-20".into()),
            ],
            vec![
                Some("paid".into()),
                Some("paid".into()),
                Some("refund".into()),
                Some("paid".into()),
                Some("refund".into()),
                Some("paid".into()),
            ],
            vec![
                Some("USD".into()),
                Some("USD".into()),
                Some("USD".into()),
                Some("CAD".into()),
                Some("CAD".into()),
                Some("USD".into()),
            ],
        ],
        type_hints: vec![None; 11],
        parse: Default::default(),
    };
    let customers = RawTable {
        rel_path: "customers.csv".into(),
        source_kind: "csv",
        columns: vec!["customer_id".into(), "name".into()],
        rows: 3,
        truncated: false,
        values: vec![
            vec![Some("C1".into()), Some("C2".into()), Some("C3".into())],
            vec![
                Some("Acme".into()),
                Some("Globex".into()),
                Some("Initech".into()),
            ],
        ],
        type_hints: vec![None; 2],
        parse: Default::default(),
    };

    let tables = vec![orders, customers];
    let profiles: Vec<_> = tables.iter().map(profile_table).collect();
    let rep = infer_structure(&tables, &profiles);

    assert_eq!(
        rep.ai_calls, 0,
        "deterministic inference must make 0 AI calls"
    );
    assert!(
        rep.composite_keys
            .iter()
            .any(|k| k.columns == vec!["tenant_id", "seq_no"]),
        "composite key (tenant_id, seq_no) should be inferred"
    );
    assert!(
        rep.inclusion_dependencies.iter().any(|d| d.child_columns == vec!["customer_id"] && d.is_partial),
        "partial reference orders.customer_id -> customers.customer_id (3/4 = 0.75) should be inferred"
    );
    assert!(
        rep.functional_dependencies
            .iter()
            .any(|fd| fd.determinant == "city" && fd.dependent == "state"),
        "functional dependency city -> state should be inferred"
    );
    assert!(
        rep.hierarchies
            .iter()
            .any(|h| h.levels == vec!["city", "state", "country"]),
        "hierarchy city -> state -> country should be inferred"
    );
    assert!(
        rep.units
            .iter()
            .any(|u| u.column == "amount_usd" && u.unit == "USD"),
        "unit USD from amount_usd should be inferred"
    );
    assert!(
        rep.temporal_rules
            .iter()
            .any(|tr| tr.earlier_column == "start_date" && tr.later_column == "end_date"),
        "temporal rule start_date <= end_date should be inferred"
    );
    assert!(
        rep.conditional_rules
            .iter()
            .any(|cr| cr.condition_column == "status"
                && cr.condition_value == "refund"
                && cr.target_column == "amount_usd"
                && cr.target_predicate == "< 0"),
        "conditional rule IF status == refund THEN amount_usd < 0 should be inferred"
    );
}

// ===========================================================================
// 9. Output formats preservation (time, inheritance, provenance) & loss_report
// ===========================================================================

#[test]
fn roadmap_formats_verify_preservation_and_loss_report() {
    let schema: OntologySchema = serde_json::from_value(json!({
        "entity_types": [
            {"name": "Agent"},
            {"name": "Person", "subclass_of": "Agent"},
            {"name": "Company", "disjoint_with": ["Person"]}
        ],
        "relation_types": [
            {"name": "ASSOCIATED_WITH", "source": "Agent", "target": "Company"},
            {"name": "CEO_OF", "source": "Person", "target": "Company", "subclass_of": "ASSOCIATED_WITH"}
        ]
    }))
    .unwrap();

    let mut ir = mk_ir(
        schema,
        vec![
            mk_ent(
                "e1",
                "Person",
                "Alice",
                json!({}),
                "Alice was CEO of Acme from 2024-01-01 to 2025-12-31.",
            ),
            mk_ent(
                "e2",
                "Company",
                "Acme",
                json!({}),
                "Alice was CEO of Acme from 2024-01-01 to 2025-12-31.",
            ),
        ],
        vec![mk_rel(
            "r1",
            "CEO_OF",
            "e1",
            "e2",
            "Alice was CEO of Acme from 2024-01-01 to 2025-12-31.",
            true,
            json!({"valid_from": "2024-01-01", "valid_until": "2025-12-31"}),
        )],
    );
    ir.held.push(ontology_engine::ir::HeldFact {
        kind: "relation".into(),
        fact_type: "CEO_OF".into(),
        name: "Bob -> Acme".into(),
        reason: ontology_engine::ir::HeldReason::EvidenceNotFound,
        confidence: Some(0.2),
        provenance: None,
        detail: None,
        ends: Default::default(),
    });

    let (_, pg_loss) = serialize_with_loss_report(&ir, OutputFormat::PropertyGraph, None);
    assert!(pg_loss.preserves_temporal);
    assert!(pg_loss.preserves_inheritance);
    assert!(pg_loss.preserves_provenance);
    assert!(
        pg_loss.lossless,
        "PropertyGraph should be lossless: {pg_loss:#?}"
    );

    let (_, jld_loss) = serialize_with_loss_report(&ir, OutputFormat::JsonLd, None);
    assert!(jld_loss.preserves_temporal);
    assert!(jld_loss.preserves_inheritance);
    assert!(jld_loss.preserves_provenance);

    let (_, ttl_loss) = serialize_with_loss_report(&ir, OutputFormat::Turtle, None);
    assert!(ttl_loss.preserves_temporal);
    assert!(ttl_loss.preserves_inheritance);
    assert!(ttl_loss.preserves_provenance);

    let (_, mcp_loss) = serialize_with_loss_report(&ir, OutputFormat::AutoOntologyMcp, None);
    assert!(mcp_loss.preserves_temporal);
    assert!(mcp_loss.preserves_provenance);

    // Mermaid cannot represent temporal intervals or inheritance — loss_report MUST record those losses.
    let (_, mmd_loss) = serialize_with_loss_report(&ir, OutputFormat::Mermaid, None);
    assert!(!mmd_loss.lossless);
    assert!(mmd_loss.losses.iter().any(|l| l.feature == "inheritance"));
    assert!(mmd_loss
        .losses
        .iter()
        .any(|l| l.feature == "temporal_intervals"));
}

// ===========================================================================
// 10. Composable stages, compatibility, and 10x scorecard
// ===========================================================================

struct StubEntityStage;
#[async_trait]
impl EntityExtractStage for StubEntityStage {
    async fn extract_entities(
        &self,
        _chunks: &[MultimodalChunk],
        _schema: &OntologySchema,
        _ctx: &PipelineContext,
    ) -> Result<Vec<Entity>> {
        Ok(vec![
            mk_ent("e1", "Person", "Alice", json!({}), "Alice works for Acme."),
            mk_ent("e2", "Company", "Acme", json!({}), "Alice works for Acme."),
        ])
    }
}

struct StubRelationStage;
#[async_trait]
impl RelationExtractStage for StubRelationStage {
    async fn extract_relations(
        &self,
        _chunks: &[MultimodalChunk],
        _entities: &[Entity],
        _schema: &OntologySchema,
        _ctx: &PipelineContext,
    ) -> Result<Vec<Relation>> {
        Ok(vec![
            mk_rel(
                "r1",
                "WORKS_FOR",
                "e1",
                "e2",
                "Alice works for Acme.",
                true,
                json!({}),
            ),
            mk_rel(
                "r2",
                "WORKS_FOR",
                "e1",
                "e2",
                "Alice does not work for Acme.",
                true,
                json!({}),
            ),
        ])
    }
}

#[tokio::test]
async fn roadmap_strategies_composable_pipeline_and_ten_x_scorecard() {
    let strategy = ComposableStrategy::new(
        "composable_test_v1",
        Arc::new(PassthroughChunkStage),
        Arc::new(StubEntityStage),
        Arc::new(StubRelationStage),
        Arc::new(DefaultMergeStage),
        Arc::new(LayeredVerifyStage),
        Arc::new(DeterministicRepairStage),
    );
    let schema: OntologySchema = serde_json::from_value(json!({
        "entity_types": [{"name": "Person"}, {"name": "Company"}],
        "relation_types": [{"name": "WORKS_FOR", "source": "Person", "target": "Company"}]
    }))
    .unwrap();
    let input = PreprocessedInput {
        columns: None,
        table_name: None,
        modality: Modality::Text,
        detected_mime: "text/plain".into(),
        chunks: vec![MultimodalChunk {
            chunk_id: 0,
            modality: Modality::Text,
            text: Some("Alice works for Acme. Alice does not work for Acme.".into()),
            images: Vec::new(),
            audio: None,
            provenance: Provenance::empty(Modality::Text),
        }],
        duration_ms: None,
    };
    let ctx = PipelineContext {
        provider: Arc::new(OfflineProvider),
        ai_semaphore: Arc::new(tokio::sync::Semaphore::new(4)),
        metrics: Arc::new(ontology_engine::metrics::EngineMetrics::default()),
        filename: "sample.txt".into(),
    };
    let opts = ExtractionOptions {
        schema_mode: SchemaMode::Strict,
        ontology_schema: Some(schema),
        verification_level: Some(VerificationLevel::L2),
        verification_policy: Some(VerificationPolicy::Hold),
        ..Default::default()
    };

    let ir = strategy.extract(&input, &opts, &ctx).await.unwrap();
    assert_eq!(ir.meta.extraction_strategy, "composable_test_v1");
    assert_eq!(ir.entities.len(), 2);
    // The negated duplicate relation is merged/held while the valid relation survives
    assert!(!ir.relations.is_empty());

    // 10x scorecard reports UFR and precision separately and distinguishes achieved vs unmet
    let card = build_ten_x_scorecard();
    assert!(card.ufr_actual_holdout < card.ufr_baseline / 10.0);
    assert!(card.relation_precision_holdout > 0.0);
    assert!(card.metrics.iter().any(|m| m.achieved));
    assert!(
        card.metrics.iter().any(|m| !m.achieved),
        "unmet items must be explicitly distinguished"
    );
}
