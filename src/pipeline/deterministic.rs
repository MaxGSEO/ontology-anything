//! Results for input parts whose facts were read without a model (source code, chat
//! exports, calendars, contacts, GeoJSON, GPX). Every strategy gets the same result: the
//! facts fitted to the request's schema mode, with zero model calls.

use std::collections::{BTreeMap, HashMap, HashSet};

use serde_json::json;
use tracing::{debug, info};

use crate::ir::{
    resolve_held_ends, Entity, ExtractionMeta, HeldEnds, HeldFact, HeldReason, Modality,
    OntologyIR, ProposedEntityType, ProposedExtensions, ProposedRelationType, Relation,
    SourceMetadata,
};
use crate::pipeline::validator::validate_graph;
use crate::preprocess::Prebuilt;
use crate::schema::{
    EntityTypeDef, ExtractionOptions, OntologySchema, RelationTypeDef, SchemaMode,
};

/// `model_used` of a result no model touched.
pub const DETERMINISTIC_MODEL: &str = "deterministic";

pub(crate) fn entity_def(name: &str) -> EntityTypeDef {
    EntityTypeDef {
        name: name.to_string(),
        description: None,
        properties: BTreeMap::new(),
        keys: Vec::new(),
        synonyms: Vec::new(),
        iri: None,
        iri_source: None,
        same_as: Vec::new(),
        subclass_of: None,
        disjoint_with: Vec::new(),
        partition_key: Vec::new(),
        implied_name: false,
        related_synonyms: Vec::new(),
        broad_synonyms: Vec::new(),
        narrow_synonyms: Vec::new(),
        label: None,
    }
}

fn relation_def(name: &str, source: &str, target: &str) -> RelationTypeDef {
    RelationTypeDef {
        aliases: Vec::new(),
        roles: Default::default(),
        name: name.to_string(),
        description: None,
        source: source.to_string(),
        target: target.to_string(),
        properties: BTreeMap::new(),
        cardinality: None,
        iri: None,
        iri_source: None,
        same_as: Vec::new(),
        subclass_of: None,
        disjoint_with: Vec::new(),
        key_columns: Vec::new(),
        key_name: None,
        label: None,
        separator: None,
    }
}

/// The schema type a fact type maps to: same name (any case) or a listed synonym.
fn schema_entity<'a>(schema: &'a OntologySchema, ty: &str) -> Option<&'a str> {
    schema
        .entity_types
        .iter()
        .find(|t| {
            t.name.eq_ignore_ascii_case(ty) || t.synonyms.iter().any(|s| s.eq_ignore_ascii_case(ty))
        })
        .map(|t| t.name.as_str())
}

fn endpoint_matches(schema: &OntologySchema, actual: &str, declared: &str) -> bool {
    if declared == "*" || declared.eq_ignore_ascii_case(actual) {
        return true;
    }
    let canon_actual = schema_entity(schema, actual).unwrap_or(actual);
    let canon_declared = schema_entity(schema, declared).unwrap_or(declared);
    schema.is_a(canon_actual, canon_declared)
}

fn schema_relation<'a>(
    schema: &'a OntologySchema,
    ty: &str,
    src: &str,
    dst: &str,
) -> Option<&'a str> {
    schema
        .relation_types
        .iter()
        .find(|r| {
            r.name.eq_ignore_ascii_case(ty)
                && schema
                    .relation_source_types(&r.name)
                    .into_iter()
                    .all(|req| endpoint_matches(schema, src, req))
                && schema
                    .relation_target_types(&r.name)
                    .into_iter()
                    .all(|req| endpoint_matches(schema, dst, req))
        })
        .map(|r| r.name.as_str())
}

fn rel_label(entities: &[Entity], r: &Relation) -> String {
    let name = |id: &str| {
        entities
            .iter()
            .find(|e| e.id == id)
            .and_then(Entity::display_name)
            .unwrap_or_else(|| id.to_string())
    };
    format!("{} -> {}", name(&r.source_id), name(&r.target_id))
}

/// Reads the values of properties that declare a `unit` (see
/// [`crate::schema::units::check`]): a value written in another unit of the same dimension
/// is converted to the declared one (`3 lb` -> 1.36077711 kg), and one in a unit of
/// another dimension or currency, or in a unit not known, leaves the entity and is held as
/// `schema_violation` with rule `unit`. Returns one `meta.warnings` line per type,
/// property and unit; cell values are never quoted.
fn apply_declared_units(
    schema: &OntologySchema,
    entities: &mut [Entity],
    held: &mut Vec<HeldFact>,
) -> Vec<String> {
    use crate::pipeline::schema_driven::declared_unit;
    use crate::schema::units::{check, Check};
    let mut counts = crate::schema::units::Counts::new();
    for e in entities.iter_mut() {
        let Some(def) = schema_entity(schema, &e.entity_type)
            .and_then(|t| schema.entity_types.iter().find(|d| d.name == t))
        else {
            continue;
        };
        for (prop, pdef) in &def.properties {
            let Some(unit) = declared_unit(pdef) else {
                continue;
            };
            let Some(v) = e.properties.get(prop) else {
                continue;
            };
            match check(v, None, unit) {
                Check::Pass => {}
                Check::Value { value, from } => {
                    if from != unit.symbol {
                        *counts
                            .entry((
                                e.entity_type.clone(),
                                prop.clone(),
                                from.to_string(),
                                unit.symbol,
                                false,
                            ))
                            .or_default() += 1;
                    }
                    if let Some(n) = serde_json::Number::from_f64(value) {
                        let int =
                            matches!(pdef.prop_type.to_lowercase().as_str(), "integer" | "int");
                        let n = match (int, value.fract() == 0.0 && value.abs() < 9.0e15) {
                            (true, true) => serde_json::Number::from(value as i64),
                            _ => n,
                        };
                        e.properties
                            .insert(prop.clone(), serde_json::Value::Number(n));
                    }
                }
                Check::Mismatch {
                    written,
                    unit: wrote,
                } => {
                    *counts
                        .entry((
                            e.entity_type.clone(),
                            prop.clone(),
                            wrote.clone(),
                            unit.symbol,
                            true,
                        ))
                        .or_default() += 1;
                    let value = e.properties.remove(prop).unwrap_or_default();
                    let prov = e
                        .provenance
                        .iter()
                        .find(|p| {
                            p.evidence
                                .as_deref()
                                .is_some_and(|ev| ev.contains(written.as_str()))
                        })
                        .or(e.provenance.first())
                        .cloned();
                    held.push(HeldFact {
                        kind: "property".to_string(),
                        fact_type: e.entity_type.clone(),
                        name: e.display_name().unwrap_or_else(|| e.id.clone()),
                        reason: HeldReason::SchemaViolation,
                        confidence: e.confidence,
                        provenance: prov,
                        detail: Some(json!({
                            "property": prop,
                            "value": value,
                            "expected": unit.symbol,
                            "rule": "unit",
                            "written": written,
                            "unit": wrote,
                        })),
                        ends: HeldEnds::default(),
                    });
                }
            }
        }
    }
    crate::schema::units::count_lines(counts)
}

fn held_entity(e: &Entity, reason: HeldReason, detail: Option<serde_json::Value>) -> HeldFact {
    HeldFact {
        kind: "entity".to_string(),
        fact_type: e.entity_type.clone(),
        name: e.display_name().unwrap_or_else(|| e.id.clone()),
        reason,
        confidence: e.confidence,
        provenance: e.provenance.first().cloned(),
        detail,
        ends: HeldEnds::default(),
    }
}

fn held_relation(
    r: &Relation,
    entities: &[Entity],
    reason: HeldReason,
    detail: Option<serde_json::Value>,
) -> HeldFact {
    HeldFact {
        kind: "relation".to_string(),
        fact_type: r.relation_type.clone(),
        name: rel_label(entities, r),
        reason,
        confidence: r.confidence,
        provenance: r.provenance.first().cloned(),
        detail,
        ends: HeldEnds::of(r, entities),
    }
}

fn violation_reason(code: &str) -> Option<HeldReason> {
    match code {
        "DISJOINT_TYPE_CONFLICT" => Some(HeldReason::TypeConflict),
        "CONSTRAINT_UNIQUE" | "CARDINALITY_VIOLATION" | "DISJOINT_RELATION_CONFLICT" => {
            Some(HeldReason::Conflict)
        }
        "MISSING_REQUIRED_PROPERTY"
        | "CONSTRAINT_REQUIRED"
        | "ENUM_VIOLATION"
        | "CONSTRAINT_ENUM"
        | "CONSTRAINT_RANGE"
        | "CONSTRAINT_PATTERN"
        | "CONSTRAINT_LESS_THAN"
        | "CONSTRAINT_IRREFLEXIVE"
        | "CONSTRAINT_ASYMMETRIC"
        | "CONSTRAINT_PROPERTY_CHAIN" => Some(HeldReason::SchemaViolation),
        _ => None,
    }
}

fn reason_priority(r: HeldReason) -> u8 {
    match r {
        HeldReason::TypeConflict => 3,
        HeldReason::Conflict => 2,
        HeldReason::SchemaViolation => 1,
        _ => 0,
    }
}

/// The prebuilt facts as a result. `user_schema` is the schema the caller sent (not one a
/// strategy induced from an earlier part).
pub fn prebuilt_ir(
    p: Prebuilt,
    options: &ExtractionOptions,
    user_schema: Option<&OntologySchema>,
    strategy: &str,
    provider: &str,
    file: &str,
) -> OntologyIR {
    let started = std::time::Instant::now();
    let (mut entities, mut relations) = (p.entities, p.relations);
    let (induced, mut notes) = (p.schema, p.notes);
    let (passages, source_kind, original) = (p.passages, p.source_kind, p.original);
    let (before_e, before_r) = (entities.len(), relations.len());
    let mut ext = ProposedExtensions::default();
    let mut held: Vec<HeldFact> = p.held;
    let schema = match (options.schema_mode, user_schema) {
        (SchemaMode::Strict, Some(s)) => {
            let mut schema = s.clone();
            schema.expand_inheritance();

            // Normalize matching entity types first so `all_entities` carries canonical types
            // for kept entities while preserving original types for held entities.
            let mut kept_entities = Vec::with_capacity(entities.len());
            let mut all_entities = Vec::with_capacity(entities.len());
            for mut e in entities {
                if let Some(t) = schema_entity(&schema, &e.entity_type) {
                    e.entity_type = t.to_string();
                    all_entities.push(e.clone());
                    kept_entities.push(e);
                } else {
                    held.push(held_entity(&e, HeldReason::TypeConflict, None));
                    all_entities.push(e);
                }
            }
            entities = kept_entities;

            let kept: BTreeMap<&str, &str> = entities
                .iter()
                .map(|e| (e.id.as_str(), e.entity_type.as_str()))
                .collect();
            let mut keep_rel = Vec::with_capacity(relations.len());
            for mut r in relations {
                let (Some(st), Some(tt)) = (
                    kept.get(r.source_id.as_str()),
                    kept.get(r.target_id.as_str()),
                ) else {
                    held.push(held_relation(
                        &r,
                        &all_entities,
                        HeldReason::TypeConflict,
                        None,
                    ));
                    continue;
                };
                if let Some(name) = schema_relation(&schema, &r.relation_type, st, tt) {
                    r.relation_type = name.to_string();
                    keep_rel.push(r);
                } else {
                    held.push(held_relation(
                        &r,
                        &all_entities,
                        HeldReason::TypeConflict,
                        None,
                    ));
                }
            }
            relations = keep_rel;
            schema
        }
        (mode, user) => {
            // Without the caller's schema, a schema induced from the input itself (tables
            // read without a model) stands where a model-induced one would.
            let mut schema = match (user, induced) {
                (Some(u), _) => u.clone(),
                (None, Some(i)) => i,
                (None, None) => OntologySchema::default(),
            };
            if user.is_some() {
                schema.expand_inheritance();
                // Normalize entity types matched via case-insensitive name or synonym.
                for e in &mut entities {
                    if let Some(t) = schema_entity(&schema, &e.entity_type) {
                        e.entity_type = t.to_string();
                    }
                }
            }
            // Borrowed, not copied: a table gives one entity per row.
            let mut types: HashMap<&str, &str> = HashMap::with_capacity(entities.len());
            types.extend(
                entities
                    .iter()
                    .map(|e| (e.id.as_str(), e.entity_type.as_str())),
            );
            let mut new_entity: Vec<String> = Vec::new();
            {
                let mut checked: HashSet<&str> = HashSet::new();
                for e in &entities {
                    let ty = e.entity_type.as_str();
                    if checked.insert(ty) && schema_entity(&schema, ty).is_none() {
                        new_entity.push(ty.to_string());
                    }
                }
            }
            // Each (relation type, source type, target type) is looked up in the schema
            // once; new ones are listed in the order they first appear.
            let mut new_rel: Vec<(String, String, String)> = Vec::new();
            let mut canon: Vec<Option<&str>> = Vec::with_capacity(relations.len());
            {
                let mut memo: HashMap<(&str, &str, &str), Option<&str>> = HashMap::new();
                for r in &relations {
                    let (Some(&st), Some(&tt)) = (
                        types.get(r.source_id.as_str()),
                        types.get(r.target_id.as_str()),
                    ) else {
                        canon.push(None);
                        continue;
                    };
                    let key = (r.relation_type.as_str(), st, tt);
                    let c = *memo.entry(key).or_insert_with(|| {
                        let c = schema_relation(&schema, key.0, st, tt);
                        if c.is_none() {
                            new_rel.push((key.0.to_string(), st.to_string(), tt.to_string()));
                        }
                        c
                    });
                    canon.push(c);
                }
            }
            drop(types);
            for (r, c) in relations.iter_mut().zip(canon) {
                match c {
                    Some(c) if r.relation_type != c => r.relation_type = c.to_string(),
                    _ => {}
                }
            }
            if mode == SchemaMode::Hybrid && user.is_some() {
                // Keep the facts; report the types the schema lacks as proposals.
                ext.entity_types = new_entity
                    .into_iter()
                    .map(|name| ProposedEntityType {
                        name,
                        description: Some("read deterministically from the source".to_string()),
                        suggested_entities: Vec::new(),
                    })
                    .collect();
                ext.relation_types = new_rel
                    .into_iter()
                    .map(|(name, source, target)| ProposedRelationType {
                        name,
                        source,
                        target,
                        description: None,
                    })
                    .collect();
            } else {
                schema
                    .entity_types
                    .extend(new_entity.iter().map(|n| entity_def(n)));
                schema
                    .relation_types
                    .extend(new_rel.iter().map(|(n, s, t)| relation_def(n, s, t)));
            }
            schema
        }
    };

    if user_schema.is_some() {
        notes.extend(apply_declared_units(&schema, &mut entities, &mut held));
    }

    // Enforce schema constraints via `validate_graph` in Strict and Hybrid modes when a
    // user schema is supplied. Hybrid's `proposed_extensions` facts are not flagged by
    // `validate_graph` for being outside the schema.
    if user_schema.is_some()
        && matches!(options.schema_mode, SchemaMode::Strict | SchemaMode::Hybrid)
    {
        let violations = validate_graph(&schema, options.schema_mode, &entities, &relations);
        let mut bad_entities: HashMap<String, (HeldReason, String, String)> = HashMap::new();
        let mut bad_relations: HashMap<String, (HeldReason, String, String)> = HashMap::new();
        for v in violations {
            let Some(reason) = violation_reason(&v.code) else {
                continue;
            };
            let target_map = if v.item_kind == "entity" {
                &mut bad_entities
            } else {
                &mut bad_relations
            };
            target_map
                .entry(v.item_id)
                .and_modify(|cur| {
                    if reason_priority(reason) > reason_priority(cur.0) {
                        *cur = (reason, v.code.clone(), v.message.clone());
                    }
                })
                .or_insert((reason, v.code, v.message));
        }

        if !bad_entities.is_empty() || !bad_relations.is_empty() {
            let prev_entities = std::mem::take(&mut entities);
            let mut kept_entities = Vec::with_capacity(prev_entities.len());
            for e in &prev_entities {
                if let Some((reason, code, msg)) = bad_entities.get(&e.id) {
                    held.push(held_entity(
                        e,
                        *reason,
                        Some(json!({"code": code, "message": msg})),
                    ));
                } else {
                    kept_entities.push(e.clone());
                }
            }
            entities = kept_entities;

            let live: HashSet<&str> = entities.iter().map(|e| e.id.as_str()).collect();
            let prev_relations = std::mem::take(&mut relations);
            let mut kept_relations = Vec::with_capacity(prev_relations.len());
            for r in prev_relations {
                if let Some((reason, code, msg)) = bad_relations.get(&r.id) {
                    held.push(held_relation(
                        &r,
                        &prev_entities,
                        *reason,
                        Some(json!({"code": code, "message": msg})),
                    ));
                } else if !live.contains(r.source_id.as_str())
                    || !live.contains(r.target_id.as_str())
                {
                    let orphan_reason = bad_entities
                        .get(&r.source_id)
                        .or_else(|| bad_entities.get(&r.target_id))
                        .map(|(reason, _, _)| *reason)
                        .unwrap_or(HeldReason::SchemaViolation);
                    held.push(held_relation(&r, &prev_entities, orphan_reason, None));
                } else {
                    kept_relations.push(r);
                }
            }
            relations = kept_relations;
        }
    }

    if entities.len() < before_e || relations.len() < before_r {
        debug!(
            file,
            held_entities = before_e - entities.len(),
            held_relations = before_r - relations.len(),
            held_total = held.len(),
            "schema enforcement held deterministic facts"
        );
    }
    info!(
        file,
        strategy,
        entities = entities.len(),
        relations = relations.len(),
        held = held.len(),
        "deterministic facts used; no model called"
    );
    let mut ir = OntologyIR {
        meta: ExtractionMeta {
            source_encoding: None,
            source_encoding_method: None,
            entity_typing: None,
            schema_derived_from: None,
            schema_not_exported: None,
            source_blake3: Default::default(),
            source_tags: Default::default(),
            verifier: Default::default(),
            input_modality: Modality::Text,
            schema_mode: options.schema_mode,
            extraction_strategy: strategy.to_string(),
            cache_hit: false,
            provider: provider.to_string(),
            model_used: DETERMINISTIC_MODEL.to_string(),
            elapsed_ms: started.elapsed().as_millis() as u64,
            cost_usd: Some(0.0),
            tokens_in: Some(0),
            tokens_out: Some(0),
            ai_calls: Some(0),
            route: Some("deterministic".to_string()),
            warnings: notes,
            partial: false,
        },
        schema,
        entities,
        relations,
        proposed_extensions: ext,
        source: SourceMetadata {
            title: options
                .source_title
                .clone()
                .unwrap_or_else(|| file.to_string()),
            kind: source_kind.unwrap_or_else(|| "structured".to_string()),
            original,
            ..SourceMetadata::default()
        },
        passages,
        glossary: Vec::new(),
        held,
    };
    if !ir.held.is_empty() {
        resolve_held_ends(&mut ir);
    }
    ir
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::Provenance;
    use serde_json::{json, Value};

    fn ent(id: &str, ty: &str, props: Value, evidence: &str) -> Entity {
        let mut prov = Provenance::empty(Modality::Text);
        prov.evidence = Some(evidence.to_string());
        Entity {
            typed_by_source: false,
            id: id.to_string(),
            entity_type: ty.to_string(),
            properties: props
                .as_object()
                .cloned()
                .map(|m| m.into_iter().collect())
                .unwrap_or_default(),
            aliases: Vec::new(),
            provenance: vec![prov],
            confidence: Some(1.0),
            lineage: None,
            status: None,
            retracted_reason: None,
        }
    }

    fn rel(id: &str, ty: &str, s: &str, t: &str, props: Value, evidence: &str) -> Relation {
        let mut prov = Provenance::empty(Modality::Text);
        prov.evidence = Some(evidence.to_string());
        Relation {
            roles: Default::default(),
            id: id.to_string(),
            relation_type: ty.to_string(),
            source_id: s.to_string(),
            target_id: t.to_string(),
            properties: props
                .as_object()
                .cloned()
                .map(|m| m.into_iter().collect())
                .unwrap_or_default(),
            provenance: vec![prov],
            confidence: Some(1.0),
            lineage: None,
            status: None,
            retracted_reason: None,
        }
    }

    fn sample_schema() -> OntologySchema {
        serde_json::from_value(json!({
            "entity_types": [
                {"name": "Agent", "disjoint_with": ["Organization"], "properties": {
                    "name": {"type": "string", "required": true},
                    "email": {"type": "string"},
                    "score": {"type": "number"}
                }},
                {"name": "Employee", "subclass_of": "Agent", "synonyms": ["Staff"]},
                {"name": "Organization", "properties": {
                    "name": {"type": "string", "required": true}
                }},
                {"name": "Note", "properties": {
                    "name": {"type": "string", "required": true}
                }}
            ],
            "relation_types": [
                {"name": "WORKS_FOR", "source": "Agent", "target": "Organization", "cardinality": "many_to_one"},
                {"name": "TAGGED", "source": "*", "target": "Note"}
            ],
            "constraints": [
                {"kind": "unique", "target": "Agent.email"},
                {"kind": "range", "target": "Agent.score", "params": {"min": 0, "max": 100}}
            ]
        }))
        .unwrap()
    }

    #[test]
    fn strict_prebuilt_allows_wildcard_and_subtypes_and_holds_violations_instead_of_dropping() {
        let schema = sample_schema();
        let prebuilt = Prebuilt {
            entities: vec![
                ent(
                    "e1",
                    "Employee",
                    json!({"name": "Alice", "email": "a@co.io", "score": 80}),
                    "row 1",
                ),
                ent(
                    "e2",
                    "Employee",
                    json!({"name": "Bob", "email": "a@co.io", "score": 50}),
                    "row 2",
                ),
                ent(
                    "e3",
                    "Employee",
                    json!({"name": "Carol", "score": 150}),
                    "row 3",
                ),
                ent("o1", "Organization", json!({"name": "Acme"}), "row 4"),
                ent("o2", "Organization", json!({"name": "Alice"}), "row 5"),
                ent("n1", "Note", json!({"name": "Q4"}), "row 6"),
                ent("x1", "Widget", json!({"name": "Bolt"}), "row 7"),
            ],
            relations: vec![
                rel("r1", "WORKS_FOR", "e1", "o1", json!({}), "rel 1"),
                rel("r2", "TAGGED", "e1", "n1", json!({}), "rel 2"),
                rel("r3", "WORKS_FOR", "e2", "o1", json!({}), "rel 3"),
                rel("r4", "USES", "e1", "x1", json!({}), "rel 4"),
            ],
            ..Prebuilt::default()
        };
        let opts = ExtractionOptions {
            schema_mode: SchemaMode::Strict,
            ..Default::default()
        };
        let ir = prebuilt_ir(
            prebuilt,
            &opts,
            Some(&schema),
            "schema_driven",
            "offline",
            "data.json",
        );

        // Kept entities: e1 (Employee Alice), o1 (Organization Acme), n1 (Note Q4).
        let kept_ids: Vec<&str> = ir.entities.iter().map(|e| e.id.as_str()).collect();
        assert_eq!(kept_ids, vec!["e1", "o1", "n1"]);

        // Kept relations: r1 (subclass Employee -> Organization) and r2 (wildcard * -> Note).
        let kept_rel_ids: Vec<&str> = ir.relations.iter().map(|r| r.id.as_str()).collect();
        assert_eq!(kept_rel_ids, vec!["r1", "r2"]);

        // Out-of-schema entity Widget and relation USES are held as type_conflict (not silently dropped).
        assert!(ir.held.iter().any(|h| {
            h.kind == "entity" && h.fact_type == "Widget" && h.reason == HeldReason::TypeConflict
        }));
        let held_uses = ir
            .held
            .iter()
            .find(|h| h.kind == "relation" && h.fact_type == "USES")
            .expect("USES relation should be held");
        assert_eq!(held_uses.reason, HeldReason::TypeConflict);
        assert_eq!(held_uses.ends.source_type.as_deref(), Some("Employee"));
        assert_eq!(held_uses.ends.target_type.as_deref(), Some("Widget"));
        assert_eq!(
            held_uses
                .provenance
                .as_ref()
                .and_then(|p| p.evidence.as_deref()),
            Some("rel 4")
        );

        // Disjoint entity o2 (Organization "Alice") held as type_conflict.
        assert!(ir.held.iter().any(|h| {
            h.kind == "entity"
                && h.fact_type == "Organization"
                && h.name == "Alice"
                && h.reason == HeldReason::TypeConflict
        }));

        // Unique violation e2 (Bob) and its orphan relation r3 held as conflict.
        assert!(ir.held.iter().any(|h| {
            h.kind == "entity" && h.name == "Bob" && h.reason == HeldReason::Conflict
        }));
        assert!(ir.held.iter().any(|h| {
            h.kind == "relation"
                && h.fact_type == "WORKS_FOR"
                && h.ends.source_name.as_deref() == Some("Bob")
                && h.reason == HeldReason::Conflict
        }));

        // Range violation e3 (Carol) held as schema_violation.
        assert!(ir.held.iter().any(|h| {
            h.kind == "entity" && h.name == "Carol" && h.reason == HeldReason::SchemaViolation
        }));
    }

    #[test]
    fn hybrid_prebuilt_normalizes_synonyms_keeps_proposals_and_enforces_constraints() {
        let schema = sample_schema();
        let prebuilt = Prebuilt {
            entities: vec![
                ent(
                    "e1",
                    "Staff",
                    json!({"name": "Alice", "email": "a@co.io", "score": 90}),
                    "row 1",
                ),
                ent(
                    "e2",
                    "Staff",
                    json!({"name": "BadScore", "score": -5}),
                    "row 2",
                ),
                ent("x1", "Widget", json!({"name": "Bolt"}), "row 3"),
            ],
            relations: vec![rel("r1", "USES", "e1", "x1", json!({}), "rel 1")],
            ..Prebuilt::default()
        };
        let opts = ExtractionOptions {
            schema_mode: SchemaMode::Hybrid,
            ..Default::default()
        };
        let ir = prebuilt_ir(
            prebuilt,
            &opts,
            Some(&schema),
            "schema_driven",
            "offline",
            "data.json",
        );

        // Synonym "Staff" normalized to canonical "Employee".
        let alice = ir.entities.iter().find(|e| e.id == "e1").expect("e1 kept");
        assert_eq!(alice.entity_type, "Employee");

        // Proposed extension type "Widget" and relation "USES" stay in output, not held.
        assert!(ir
            .entities
            .iter()
            .any(|e| e.id == "x1" && e.entity_type == "Widget"));
        assert!(ir
            .relations
            .iter()
            .any(|r| r.id == "r1" && r.relation_type == "USES"));
        assert!(ir
            .proposed_extensions
            .entity_types
            .iter()
            .any(|p| p.name == "Widget"));
        assert!(ir
            .proposed_extensions
            .relation_types
            .iter()
            .any(|p| p.name == "USES" && p.source == "Employee" && p.target == "Widget"));

        // Constraint violation on normalized Staff->Employee (BadScore) is held.
        assert!(ir.held.iter().any(|h| {
            h.kind == "entity"
                && h.fact_type == "Employee"
                && h.name == "BadScore"
                && h.reason == HeldReason::SchemaViolation
        }));
    }

    #[test]
    fn strict_prebuilt_enforces_subrelation_ancestor_endpoints() {
        let schema: OntologySchema = serde_json::from_value(json!({
            "entity_types": [
                {"name": "Person", "properties": {"name": {"type": "string", "required": true}}},
                {"name": "Manager", "subclass_of": "Person"},
                {"name": "Company", "properties": {"name": {"type": "string", "required": true}}}
            ],
            "relation_types": [
                {"name": "REPORTS_TO", "source": "Person", "target": "Manager"},
                {"name": "DIRECTLY_REPORTS_TO", "source": "*", "target": "*", "subclass_of": "REPORTS_TO"}
            ]
        }))
        .unwrap();
        let prebuilt = Prebuilt {
            entities: vec![
                ent("p1", "Person", json!({"name": "Alice"}), "row 1"),
                ent("m1", "Manager", json!({"name": "Bob"}), "row 2"),
                ent("c1", "Company", json!({"name": "Acme"}), "row 3"),
            ],
            relations: vec![
                rel("r1", "DIRECTLY_REPORTS_TO", "p1", "m1", json!({}), "rel 1"),
                rel("r2", "DIRECTLY_REPORTS_TO", "p1", "c1", json!({}), "rel 2"),
            ],
            ..Prebuilt::default()
        };
        let opts = ExtractionOptions {
            schema_mode: SchemaMode::Strict,
            ..Default::default()
        };
        let ir = prebuilt_ir(
            prebuilt,
            &opts,
            Some(&schema),
            "schema_driven",
            "offline",
            "data.json",
        );

        assert_eq!(
            ir.relations
                .iter()
                .map(|r| r.id.as_str())
                .collect::<Vec<_>>(),
            vec!["r1"]
        );
        assert!(ir.held.iter().any(|h| {
            h.kind == "relation"
                && h.fact_type == "DIRECTLY_REPORTS_TO"
                && h.reason == HeldReason::TypeConflict
                && h.ends.target_type.as_deref() == Some("Company")
        }));
    }
}
