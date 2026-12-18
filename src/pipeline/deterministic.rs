//! Results for input parts whose facts were read without a model (source code, chat
//! exports, calendars, contacts, GeoJSON, GPX). Every strategy gets the same result: the
//! facts fitted to the request's schema mode, with zero model calls.

use std::collections::{BTreeMap, HashMap, HashSet};

use serde_json::json;
use tracing::{debug, info, warn};

use crate::ir::{
    resolve_held_ends, Entity, ExtractionMeta, HeldEnds, HeldFact, HeldReason, Modality,
    OntologyIR, ProposedEntityType, ProposedExtensions, ProposedRelationType, Provenance, Relation,
    SourceMetadata,
};
use crate::pipeline::validator::{validate_graph, value_matches_type};
use crate::preprocess::Prebuilt;
use crate::schema::{
    EntityTypeDef, ExtractionOptions, OntologySchema, PropertyDef, RelationTypeDef, SchemaMode,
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
pub(super) fn schema_entity<'a>(schema: &'a OntologySchema, ty: &str) -> Option<&'a str> {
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

/// The schema relations an edge from a `src` entity to a `dst` entity can stand for,
/// each with `true` when the schema declares it the other way (`dst` -> `src`). Endpoints
/// match through synonyms and inheritance, as [`schema_relation`] does.
fn fitting_relations<'a>(schema: &'a OntologySchema, src: &str, dst: &str) -> Vec<(&'a str, bool)> {
    let fits = |r: &RelationTypeDef, a: &str, b: &str| {
        schema
            .relation_source_types(&r.name)
            .into_iter()
            .all(|req| endpoint_matches(schema, a, req))
            && schema
                .relation_target_types(&r.name)
                .into_iter()
                .all(|req| endpoint_matches(schema, b, req))
    };
    let mut out = Vec::new();
    for r in &schema.relation_types {
        if fits(r, src, dst) {
            out.push((r.name.as_str(), false));
        }
        // An edge between two entities of one type fits both ways: its direction is not
        // known, so it counts as two candidates and is never mapped.
        if fits(r, dst, src) {
            out.push((r.name.as_str(), true));
        }
    }
    out
}

/// Case, spacing and punctuation folded away.
fn fold(s: &str) -> String {
    s.chars()
        .filter(|c| c.is_alphanumeric())
        .flat_map(char::to_lowercase)
        .collect()
}

/// A type's name and synonyms, folded.
fn type_names(d: &EntityTypeDef) -> impl Iterator<Item = String> + '_ {
    std::iter::once(&d.name).chain(&d.synonyms).map(|n| fold(n))
}

fn type_def<'a>(schema: &'a OntologySchema, name: &str) -> Option<&'a EntityTypeDef> {
    schema.entity_types.iter().find(|d| d.name == name)
}

/// True when the nested-document reader named the edge after its target's type only:
/// `HAS_ORDER` for `orders` inside a customer, `CUSTOMER` for a `customer` field. Such a
/// name says that the two objects are joined, not how. `APPROVED_BY` says how, so it is
/// never renamed.
fn names_only_its_target(schema: &OntologySchema, edge: &str, target: &str) -> bool {
    let edge = fold(edge);
    let edge = edge.strip_prefix("has").unwrap_or(&edge);
    type_def(schema, target).is_some_and(|d| type_names(d).any(|n| n == edge))
}

/// What a nested edge of one name between two types becomes under the schema.
enum EdgeFit {
    AsRead,
    Relation { name: String, reversed: bool },
    Several(String),
}

fn edge_fit(schema: &OntologySchema, edge: &str, st: &str, tt: &str) -> EdgeFit {
    if type_def(schema, st).is_none()
        || schema_relation(schema, edge, st, tt).is_some()
        || !names_only_its_target(schema, edge, tt)
    {
        return EdgeFit::AsRead;
    }
    match fitting_relations(schema, st, tt).as_slice() {
        [] => EdgeFit::AsRead,
        [(name, reversed)] => EdgeFit::Relation {
            name: name.to_string(),
            reversed: *reversed,
        },
        several => EdgeFit::Several(
            several
                .iter()
                .map(|(n, rev)| format!("{n}{}", if *rev { " (reversed)" } else { "" }))
                .collect::<Vec<_>>()
                .join(", "),
        ),
    }
}

/// Maps the nesting edges of a document ([`names_only_its_target`]) to the schema relation
/// that joins their two endpoint types when exactly one does, turned around when the
/// schema declares it the other way (`Order -PLACED_BY-> Customer`). With several
/// candidates the edge is left as read and a returned `meta.warnings` line names them.
fn map_nesting_edges(
    schema: &OntologySchema,
    entities: &[Entity],
    relations: &mut Vec<Relation>,
) -> Vec<String> {
    let types: HashMap<&str, &str> = entities
        .iter()
        .map(|e| (e.id.as_str(), e.entity_type.as_str()))
        .collect();
    // Each (edge name, source type, target type) is looked up in the schema once.
    let mut fits: BTreeMap<(String, &str, &str), (EdgeFit, usize)> = BTreeMap::new();
    for r in relations.iter_mut() {
        let (Some(&st), Some(&tt)) = (
            types.get(r.source_id.as_str()),
            types.get(r.target_id.as_str()),
        ) else {
            continue;
        };
        let (fit, n) = fits
            .entry((r.relation_type.clone(), st, tt))
            .or_insert_with_key(|(edge, st, tt)| (edge_fit(schema, edge, st, tt), 0));
        *n += 1;
        if let EdgeFit::Relation { name, reversed } = fit {
            r.relation_type.clone_from(name);
            if *reversed {
                std::mem::swap(&mut r.source_id, &mut r.target_id);
            }
            r.id = crate::ir::stable_relation_id(name, &r.source_id, &r.target_id);
        }
    }
    let mut notes = Vec::new();
    let mut mapped = false;
    for ((edge, st, tt), (fit, n)) in fits {
        match fit {
            EdgeFit::AsRead => {}
            EdgeFit::Relation { name, reversed } => {
                mapped = true;
                info!(edge, source_type = st, target_type = tt, relation = %name, reversed, count = n, "nesting edge mapped to the schema relation joining its endpoint types");
            }
            EdgeFit::Several(names) => {
                let w = format!(
                    "{n} {edge} edge(s) from {st} to {tt} fit several schema relations ({names}); left as read"
                );
                warn!("{w}");
                notes.push(w);
            }
        }
    }
    if mapped {
        // An order inside a customer that also names that customer states one relation twice.
        let mut at: HashMap<String, usize> = HashMap::new();
        let mut out: Vec<Relation> = Vec::with_capacity(relations.len());
        for r in relations.drain(..) {
            match at.get(&r.id) {
                Some(&i) => out[i].provenance.extend(r.provenance),
                None => {
                    at.insert(r.id.clone(), out.len());
                    out.push(r);
                }
            }
        }
        *relations = out;
    }
    notes
}

/// The text of a scalar a reference can hold.
fn scalar_key(v: &serde_json::Value) -> Option<String> {
    let t = match v {
        serde_json::Value::String(s) => crate::ir::identity::normalize(s),
        serde_json::Value::Number(n) => n.to_string(),
        _ => return None,
    };
    (!t.is_empty()).then_some(t)
}

/// An undeclared field that names another schema type (`customer`, `customer_id`) and
/// holds the key or name of exactly one entity of that type becomes the schema relation
/// joining the two types, when exactly one does, as a record table's reference column
/// does. The field leaves the entity; the relation cites its value.
fn link_reference_fields(
    schema: &OntologySchema,
    entities: &mut [Entity],
    relations: &mut Vec<Relation>,
) {
    let defs: HashMap<&str, &EntityTypeDef> = schema
        .entity_types
        .iter()
        .map(|d| (d.name.as_str(), d))
        .collect();
    let mut by_name: HashMap<String, &str> = HashMap::new();
    for d in &schema.entity_types {
        for n in type_names(d) {
            by_name.entry(n).or_insert(&d.name);
        }
    }
    let target_type = |field: &str| -> Option<&str> {
        let f = fold(field);
        by_name.get(&f).copied().or_else(|| {
            ["id", "ref", "key"]
                .iter()
                .find_map(|s| by_name.get(f.strip_suffix(s)?).copied())
        })
    };
    let mut fields: Vec<(usize, String, &str, String)> = Vec::new();
    for (i, e) in entities.iter().enumerate() {
        let Some(def) = defs.get(e.entity_type.as_str()) else {
            continue;
        };
        for (k, v) in &e.properties {
            if k == "name" || def.properties.contains_key(k) || def.keys.contains(k) {
                continue;
            }
            if let (Some(ty), Some(text)) = (target_type(k), scalar_key(v)) {
                fields.push((i, k.clone(), ty, text));
            }
        }
    }
    if fields.is_empty() {
        return;
    }
    let mut index: HashMap<(&str, String), Vec<usize>> = HashMap::new();
    for (i, e) in entities.iter().enumerate() {
        let Some((ty, def)) = defs.get_key_value(e.entity_type.as_str()) else {
            continue;
        };
        // One part of a composite key does not identify an entity.
        let key = match def.keys.as_slice() {
            [k] => e.properties.get(k).and_then(scalar_key),
            _ => None,
        };
        let name = e.properties.get("name").and_then(scalar_key);
        let same = key == name;
        for v in key.into_iter().chain(name.filter(|_| !same)) {
            index.entry((*ty, v)).or_default().push(i);
        }
    }
    let mut seen: HashSet<String> = relations.iter().map(|r| r.id.clone()).collect();
    let mut linked = 0usize;
    for (i, field, ty, text) in fields {
        let Some(&[j]) = index.get(&(ty, text)).map(Vec::as_slice) else {
            continue;
        };
        let [(name, reversed)] = fitting_relations(schema, &entities[i].entity_type, ty)[..] else {
            continue;
        };
        if i == j {
            continue;
        }
        let (s, t) = if reversed { (j, i) } else { (i, j) };
        let (src, dst) = (entities[s].id.clone(), entities[t].id.clone());
        let Some(value) = entities[i].properties.remove(&field) else {
            continue;
        };
        linked += 1;
        let id = crate::ir::stable_relation_id(name, &src, &dst);
        if !seen.insert(id.clone()) {
            continue;
        }
        relations.push(Relation {
            roles: Default::default(),
            lineage: None,
            status: None,
            retracted_reason: None,
            id,
            relation_type: name.to_string(),
            source_id: src,
            target_id: dst,
            properties: Default::default(),
            provenance: value_evidence(&entities[i], &field, &value)
                .into_iter()
                .collect(),
            confidence: Some(1.0),
        });
    }
    if linked > 0 {
        info!(
            fields = linked,
            "reference fields linked by the schema relation joining their types"
        );
    }
}

/// The evidence of one property of a nested object: the one at the field's own path, else
/// the one that is the value, else the object's first.
pub(crate) fn value_evidence(
    e: &Entity,
    field: &str,
    value: &serde_json::Value,
) -> Option<Provenance> {
    let text = value
        .as_str()
        .map_or_else(|| value.to_string(), str::to_string);
    let path = fold(field);
    let at_path = |p: &&Provenance| {
        p.doc
            .pointer
            .as_deref()
            .and_then(|x| x.rsplit('/').next())
            .is_some_and(|last| fold(last) == path)
    };
    e.provenance
        .iter()
        .find(at_path)
        .or_else(|| {
            e.provenance
                .iter()
                .find(|p| p.evidence.as_deref() == Some(text.as_str()))
        })
        .or(e.provenance.first())
        .cloned()
}

/// The root element around an XML list (`<customers>` around `<customer>`) reads as one
/// more Customer that holds nothing. When the caller's schema has the type, that element
/// is the list and not a record: it goes, with its edges to the records.
fn drop_list_root(
    schema: &OntologySchema,
    entities: &mut Vec<Entity>,
    relations: &mut Vec<Relation>,
) {
    // The root object is the first one read.
    let Some(root) = entities.first() else {
        return;
    };
    let Some(def) = type_def(schema, &root.entity_type) else {
        return;
    };
    let Some(element) = root
        .provenance
        .first()
        .and_then(|p| p.doc.pointer.as_deref())
        .and_then(|p| p.strip_prefix('/'))
        .filter(|p| !p.is_empty() && !p.contains('/'))
    else {
        return;
    };
    let named_as_type = type_names(def).any(|n| n == fold(element));
    if named_as_type || root.properties.keys().any(|k| k != "name") {
        return;
    }
    let types: HashMap<&str, &str> = entities
        .iter()
        .map(|e| (e.id.as_str(), e.entity_type.as_str()))
        .collect();
    let mut edges = relations
        .iter()
        .filter(|r| r.source_id == root.id || r.target_id == root.id)
        .peekable();
    if edges.peek().is_none()
        || !edges.all(|r| types.get(r.target_id.as_str()) == Some(&def.name.as_str()))
    {
        return;
    }
    info!(element, entity_type = %def.name, "root element is a list of records, not a record");
    let id = entities.remove(0).id;
    relations.retain(|r| r.source_id != id && r.target_id != id);
}

/// Fits the edges of a nested document to the caller's schema, once its entity types are
/// the schema's. Returns `meta.warnings` lines.
fn fit_nested(
    schema: &OntologySchema,
    entities: &mut Vec<Entity>,
    relations: &mut Vec<Relation>,
) -> Vec<String> {
    drop_list_root(schema, entities, relations);
    let notes = map_nesting_edges(schema, entities, relations);
    link_reference_fields(schema, entities, relations);
    notes
}

/// In strict mode, a `name` the nested-document reader made up for an object that has
/// none (`Order 1`, `Order O-1`: its type and a counter or id) is not a fact: it leaves
/// the entity unless the schema declares `name` or the entity's own evidence holds it.
/// Names other readers build from the source (a code symbol's qualified path) stay.
fn drop_synthesized_names(schema: &OntologySchema, entities: &mut [Entity]) {
    let mut dropped = 0usize;
    for e in entities.iter_mut() {
        let Some(def) = schema.entity_types.iter().find(|d| d.name == e.entity_type) else {
            continue;
        };
        if def.properties.contains_key("name") || def.keys.iter().any(|k| k == "name") {
            continue;
        }
        let Some(name) = e.properties.get("name").and_then(|v| v.as_str()) else {
            continue;
        };
        let made_up = std::iter::once(&def.name)
            .chain(def.synonyms.iter())
            .any(|t| {
                name.get(..t.len())
                    .is_some_and(|head| head.eq_ignore_ascii_case(t))
                    && name[t.len()..].starts_with(' ')
            });
        if !made_up {
            continue;
        }
        let quoted = e
            .provenance
            .iter()
            .any(|p| p.evidence.as_deref().is_some_and(|ev| ev.contains(name)));
        if !quoted {
            e.properties.remove("name");
            dropped += 1;
        }
    }
    if dropped > 0 {
        debug!(
            entities = dropped,
            "made-up display names left out in strict mode"
        );
    }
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

/// Violations of kept facts that another step already says or settles:
/// `relation_count` and `different_from` run on the finished result
/// ([`crate::pipeline::relation_counts::settle`], the engine's last step), values of the
/// wrong type get a line each from [`wrong_type_lines`], a type or a pair of ends the
/// schema lacks is held in strict mode and listed in `proposed_extensions` in hybrid.
fn handled_elsewhere(code: &str) -> bool {
    matches!(
        code,
        "CONSTRAINT_RELATION_COUNT"
            | "CONSTRAINT_DIFFERENT_FROM"
            | "PROPERTY_TYPE_MISMATCH"
            | "UNKNOWN_ENTITY_TYPE"
            | "UNKNOWN_RELATION_TYPE"
            | "INVALID_RELATION_SOURCE"
            | "INVALID_RELATION_TARGET"
    )
}

/// One `meta.warnings` line per type and property whose values are not of the declared
/// type. Graph files and other facts read without a model keep such values as written.
fn wrong_type_lines(
    schema: &OntologySchema,
    entities: &[Entity],
    relations: &[Relation],
) -> Vec<String> {
    let entity_defs = schema.entity_types.iter().map(|t| (&t.name, &t.properties));
    let relation_defs = schema
        .relation_types
        .iter()
        .map(|t| (&t.name, &t.properties));
    let defs: [HashMap<&String, &BTreeMap<String, PropertyDef>>; 2] =
        [entity_defs.collect(), relation_defs.collect()];
    let facts = entities
        .iter()
        .map(|e| (0, &e.entity_type, &e.properties))
        .chain(
            relations
                .iter()
                .map(|r| (1, &r.relation_type, &r.properties)),
        );
    let mut counts: BTreeMap<(&str, &str, &str), usize> = BTreeMap::new();
    for (kind, ty, props) in facts {
        let Some(declared) = defs[kind].get(ty) else {
            continue;
        };
        for (name, value) in props.iter().filter(|(_, v)| !v.is_null()) {
            if let Some(def) = declared
                .get(name)
                .filter(|d| !value_matches_type(value, &d.prop_type))
            {
                *counts.entry((ty, name, &def.prop_type)).or_default() += 1;
            }
        }
    }
    counts
        .into_iter()
        .map(|((ty, name, declared), n)| {
            warn!(
                ty,
                property = name,
                declared,
                count = n,
                "values are not of the declared type; kept as read"
            );
            format!(
                "{ty}.{name}: {n} value(s) are not of the declared type {declared}; kept as read"
            )
        })
        .collect()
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
    let nested = p.nested;
    let (before_e, before_r) = (entities.len(), relations.len());
    let mut ext = ProposedExtensions::default();
    let mut held: Vec<HeldFact> = p.held;
    if let Some(s) = user_schema.filter(|_| {
        !nested && matches!(options.schema_mode, SchemaMode::Strict | SchemaMode::Hybrid)
    }) {
        let mut schema = s.clone();
        schema.expand_inheritance();
        notes.extend(super::junction_rows::fold(
            &schema,
            &mut entities,
            &mut relations,
            &mut held,
        ));
    }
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
            if nested {
                notes.extend(fit_nested(&schema, &mut entities, &mut relations));
            }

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
                if nested && mode == SchemaMode::Hybrid {
                    notes.extend(fit_nested(&schema, &mut entities, &mut relations));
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
    if nested
        && user_schema.is_some()
        && matches!(options.schema_mode, SchemaMode::Strict | SchemaMode::Hybrid)
    {
        notes.extend(crate::pipeline::schema_driven::type_prebuilt_entities(
            &schema,
            &mut entities,
            &mut held,
        ));
        if options.schema_mode == SchemaMode::Strict {
            drop_synthesized_names(&schema, &mut entities);
        }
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
        let mut unhandled: BTreeMap<String, usize> = BTreeMap::new();
        for v in violations {
            let Some(reason) = violation_reason(&v.code) else {
                if !handled_elsewhere(&v.code) {
                    *unhandled.entry(v.code).or_default() += 1;
                }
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

        for (code, n) in unhandled {
            let w = format!("{n} fact(s) break a schema rule ({code}); kept as read");
            warn!(file, "{w}");
            notes.push(w);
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
        notes.extend(wrong_type_lines(&schema, &entities, &relations));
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
            schema_contradictions: Vec::new(),
            property_rule_added: Vec::new(),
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
