use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::borrow::Cow;
use std::collections::{BTreeMap, HashMap, HashSet};
use tracing::debug;

use crate::ir::identity::name_form;
use crate::ir::{temporal, Entity, Relation};
use crate::schema::{
    Cardinality, ConstraintKind, EntityTypeDef, OntologySchema, PropertyDef, RelationTypeDef,
    SchemaConstraint, SchemaMode,
};
use crate::serializer::auto_ontology_mcp::relations_temporally_conflict;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ValidationViolation {
    pub item_kind: String, // "entity" | "relation"
    pub item_id: String,
    pub code: String,
    pub message: String,
}

fn violation(kind: &str, id: &str, code: &str, message: String) -> ValidationViolation {
    ValidationViolation {
        item_kind: kind.to_string(),
        item_id: id.to_string(),
        code: code.to_string(),
        message,
    }
}

/// Deterministic O(V + E) validator. Checks entity and relation types, required
/// properties, property types and enums on entities *and* relations, dangling edges,
/// relation source/target types, relation cardinality and every `SchemaConstraint`.
pub fn validate_graph(
    schema: &OntologySchema,
    mode: SchemaMode,
    entities: &[Entity],
    relations: &[Relation],
) -> Vec<ValidationViolation> {
    let mut violations = Vec::new();

    let entity_defs: HashMap<&str, &EntityTypeDef> = schema
        .entity_types
        .iter()
        .map(|et| (et.name.as_str(), et))
        .collect();
    let relation_defs: HashMap<&str, &RelationTypeDef> = schema
        .relation_types
        .iter()
        .map(|rt| (rt.name.as_str(), rt))
        .collect();

    let mut entity_type_by_id: HashMap<&str, &str> = HashMap::with_capacity(entities.len());

    // O(V) entity checks
    for ent in entities {
        entity_type_by_id.insert(ent.id.as_str(), ent.entity_type.as_str());

        if let Some(def) = entity_defs.get(ent.entity_type.as_str()) {
            check_properties(
                "entity",
                &ent.id,
                &ent.entity_type,
                &def.properties,
                &ent.properties,
                &mut violations,
            );
        } else if mode == SchemaMode::Strict {
            violations.push(violation(
                "entity",
                &ent.id,
                "UNKNOWN_ENTITY_TYPE",
                format!(
                    "entity '{}' has type '{}' which is not defined in strict schema",
                    ent.id, ent.entity_type
                ),
            ));
        }
    }

    // O(E) relation checks
    for rel in relations {
        let src_type = entity_type_by_id.get(rel.source_id.as_str()).copied();
        let dst_type = entity_type_by_id.get(rel.target_id.as_str()).copied();

        let (Some(st), Some(dt)) = (src_type, dst_type) else {
            violations.push(violation(
                "relation",
                &rel.id,
                "DANGLING_EDGE",
                format!(
                    "relation '{}' references missing entity (source='{}', target='{}')",
                    rel.id, rel.source_id, rel.target_id
                ),
            ));
            continue;
        };

        if relation_defs.contains_key(rel.relation_type.as_str()) {
            for req in schema.relation_source_types(&rel.relation_type) {
                if !schema.is_a(st, req) {
                    violations.push(violation(
                        "relation",
                        &rel.id,
                        "INVALID_RELATION_SOURCE",
                        format!(
                            "relation '{}' of type '{}' expects source type '{}' but got '{}'",
                            rel.id, rel.relation_type, req, st
                        ),
                    ));
                }
            }
            for req in schema.relation_target_types(&rel.relation_type) {
                if !schema.is_a(dt, req) {
                    violations.push(violation(
                        "relation",
                        &rel.id,
                        "INVALID_RELATION_TARGET",
                        format!(
                            "relation '{}' of type '{}' expects target type '{}' but got '{}'",
                            rel.id, rel.relation_type, req, dt
                        ),
                    ));
                }
            }
            let rel_props = schema.relation_properties(&rel.relation_type);
            check_properties(
                "relation",
                &rel.id,
                &rel.relation_type,
                &rel_props,
                &rel.properties,
                &mut violations,
            );
        } else if mode == SchemaMode::Strict {
            violations.push(violation(
                "relation",
                &rel.id,
                "UNKNOWN_RELATION_TYPE",
                format!(
                    "relation '{}' has type '{}' which is not defined in strict schema",
                    rel.id, rel.relation_type
                ),
            ));
        }
    }

    check_disjoint(schema, entities, &mut violations);
    let (live_entities, live_relations) = current_facts(entities, relations);
    check_disjoint_relations(schema, &live_relations, &mut violations);
    check_cardinality(schema, &live_relations, &mut violations);
    for c in &schema.constraints {
        // The logic and count checks read current facts only, as Meta Ontology Lean does
        // (MOL-116); property checks still look at every stated fact.
        let current = matches!(
            ConstraintKind::parse(&c.kind),
            Some(
                ConstraintKind::Irreflexive
                    | ConstraintKind::Asymmetric
                    | ConstraintKind::PropertyChain
                    | ConstraintKind::DifferentFrom
                    | ConstraintKind::RelationCount
            )
        );
        let (es, rs) = if current {
            (&*live_entities, &*live_relations)
        } else {
            (entities, relations)
        };
        check_constraint(schema, c, es, rs, &mut violations);
    }

    violations
}

/// The facts that still hold: entities and relations without `status`, minus the relations
/// whose source or target entity is superseded or retracted. Meta Ontology Lean (MOL-116)
/// leaves the same facts out of its closed-world check, cardinality, keys and
/// `different_from`. Borrowed as is when no fact is retired, so such outputs validate
/// exactly as before.
fn current_facts<'a>(
    entities: &'a [Entity],
    relations: &'a [Relation],
) -> (Cow<'a, [Entity]>, Cow<'a, [Relation]>) {
    let retired: HashSet<&str> = entities
        .iter()
        .filter(|e| e.status.is_some())
        .map(|e| e.id.as_str())
        .collect();
    if retired.is_empty() && relations.iter().all(|r| r.status.is_none()) {
        return (Cow::Borrowed(entities), Cow::Borrowed(relations));
    }
    let (mut retired_relations, mut with_retired_end) = (0usize, 0usize);
    let live_relations: Vec<Relation> = relations
        .iter()
        .filter(|r| {
            if r.status.is_some() {
                retired_relations += 1;
                false
            } else if retired.contains(r.source_id.as_str())
                || retired.contains(r.target_id.as_str())
            {
                with_retired_end += 1;
                false
            } else {
                true
            }
        })
        .cloned()
        .collect();
    let live_entities: Cow<'a, [Entity]> = if retired.is_empty() {
        Cow::Borrowed(entities)
    } else {
        Cow::Owned(
            entities
                .iter()
                .filter(|e| e.status.is_none())
                .cloned()
                .collect(),
        )
    };
    debug!(
        retired_entities = retired.len(),
        retired_relations,
        relations_with_retired_end = with_retired_end,
        "validator: retired facts left out of cardinality, disjoint relation, asymmetric, irreflexive, property_chain, relation_count and different_from checks"
    );
    (live_entities, Cow::Owned(live_relations))
}

#[derive(Debug, Clone)]
pub(crate) struct DisjointConflict {
    pub entity_id: String,
    pub conflicts_with_id: String,
    pub conflicts_with_type: String,
    pub conflicts_with_name: String,
    pub matched_on: String,
}

fn norm_display_name(s: &str) -> String {
    s.split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_lowercase()
}

fn schema_non_name_keys<'a>(schema: &'a OntologySchema, ty: &str) -> Vec<&'a str> {
    let mut keys = Vec::new();
    let mut cur = Some(ty);
    let mut hops = 0;
    while let Some(t) = cur {
        hops += 1;
        if hops > schema.entity_types.len() {
            break;
        }
        let Some(def) = schema.entity_types.iter().find(|e| e.name == t) else {
            break;
        };
        for k in &def.keys {
            if k != "name" && !keys.contains(&k.as_str()) {
                keys.push(k.as_str());
            }
        }
        cur = def.subclass_of.as_deref();
    }
    keys
}

/// Finds entities whose normalized display name or non-name schema key matches an
/// earlier entity of a `disjoint_with` type (direct or inherited via `subclass_of`).
pub(crate) fn find_disjoint_conflicts(
    schema: &OntologySchema,
    entities: &[Entity],
) -> Vec<DisjointConflict> {
    if !schema
        .entity_types
        .iter()
        .any(|et| !et.disjoint_with.is_empty())
    {
        return Vec::new();
    }
    let mut by_name: HashMap<String, Vec<usize>> = HashMap::new();
    let mut by_key: HashMap<(String, String), Vec<usize>> = HashMap::new();
    let mut conflicts = Vec::new();

    for (idx, ent) in entities.iter().enumerate() {
        let norm_name = ent
            .display_name()
            .map(|n| norm_display_name(&n))
            .filter(|n| !n.is_empty());
        let key_vals: Vec<(String, String)> = schema_non_name_keys(schema, &ent.entity_type)
            .into_iter()
            .filter_map(|k| {
                let v = ent.properties.get(k).filter(|v| !v.is_null())?;
                if v.as_str().is_some_and(|s| s.trim().is_empty()) {
                    return None;
                }
                Some((k.to_string(), unique_key(v)))
            })
            .collect();

        let mut hit: Option<(usize, String)> = None;
        if let Some(ref nm) = norm_name {
            if let Some(prevs) = by_name.get(nm) {
                if let Some(&prev_idx) = prevs
                    .iter()
                    .find(|&&p| schema.are_disjoint(&entities[p].entity_type, &ent.entity_type))
                {
                    hit = Some((prev_idx, "name".to_string()));
                }
            }
        }
        if hit.is_none() {
            for kv in &key_vals {
                if let Some(prevs) = by_key.get(kv) {
                    if let Some(&prev_idx) = prevs
                        .iter()
                        .find(|&&p| schema.are_disjoint(&entities[p].entity_type, &ent.entity_type))
                    {
                        hit = Some((prev_idx, kv.0.clone()));
                        break;
                    }
                }
            }
        }

        if let Some((prev_idx, matched_on)) = hit {
            let prev = &entities[prev_idx];
            conflicts.push(DisjointConflict {
                entity_id: ent.id.clone(),
                conflicts_with_id: prev.id.clone(),
                conflicts_with_type: prev.entity_type.clone(),
                conflicts_with_name: prev.display_name().unwrap_or_else(|| prev.id.clone()),
                matched_on,
            });
            continue;
        }

        if let Some(nm) = norm_name {
            by_name.entry(nm).or_default().push(idx);
        }
        for kv in key_vals {
            by_key.entry(kv).or_default().push(idx);
        }
    }

    conflicts
}

fn check_disjoint(
    schema: &OntologySchema,
    entities: &[Entity],
    out: &mut Vec<ValidationViolation>,
) {
    for c in find_disjoint_conflicts(schema, entities) {
        let ty = entities
            .iter()
            .find(|e| e.id == c.entity_id)
            .map(|e| e.entity_type.as_str())
            .unwrap_or("");
        out.push(violation(
            "entity",
            &c.entity_id,
            "DISJOINT_TYPE_CONFLICT",
            format!(
                "entity '{}' of type '{ty}' conflicts with disjoint entity '{}' of type '{}' (matched on '{}')",
                c.entity_id, c.conflicts_with_id, c.conflicts_with_type, c.matched_on
            ),
        ));
    }
}

/// Pairs `(earlier, later)` of relation indexes linking the same `(source_id, target_id)`
/// with disjoint types (`owl:propertyDisjointWith`, direct or inherited) whose validity
/// intervals overlap.
pub(crate) fn find_disjoint_relation_pairs(
    schema: &OntologySchema,
    relations: &[Relation],
) -> Vec<(usize, usize)> {
    if !schema
        .relation_types
        .iter()
        .any(|rt| !rt.disjoint_with.is_empty())
    {
        return Vec::new();
    }
    let mut by_ends: HashMap<(&str, &str), Vec<usize>> = HashMap::new();
    let mut out = Vec::new();
    for (j, r) in relations.iter().enumerate() {
        let group = by_ends
            .entry((r.source_id.as_str(), r.target_id.as_str()))
            .or_default();
        for &i in group.iter() {
            let prev = &relations[i];
            if schema.are_relations_disjoint(&prev.relation_type, &r.relation_type)
                && relations_temporally_conflict(&prev.properties, &r.properties)
            {
                out.push((i, j));
            }
        }
        group.push(j);
    }
    out
}

/// Pairs `(earlier, later)` of relation indexes that link `x -> y` and `y -> x` at
/// overlapping times under an `asymmetric` relation type (or a sub-relation of one).
pub(crate) fn find_asymmetric_pairs(
    schema: &OntologySchema,
    relations: &[Relation],
) -> Vec<(usize, usize)> {
    let targets: Vec<&str> = schema
        .constraints
        .iter()
        .filter(|c| ConstraintKind::parse(&c.kind) == Some(ConstraintKind::Asymmetric))
        .map(|c| c.target.trim())
        .collect();
    if targets.is_empty() {
        return Vec::new();
    }
    let mut out = Vec::new();
    for ty in targets {
        for pair in asymmetric_pairs_for(schema, ty, relations) {
            if !out.contains(&pair) {
                out.push(pair);
            }
        }
    }
    out
}

/// [`find_asymmetric_pairs`] for one asymmetric relation type `ty`.
fn asymmetric_pairs_for(
    schema: &OntologySchema,
    ty: &str,
    relations: &[Relation],
) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    let mut by_ends: HashMap<(&str, &str), Vec<usize>> = HashMap::new();
    for (j, r) in relations.iter().enumerate() {
        if r.source_id == r.target_id || !schema.is_sub_relation(&r.relation_type, ty) {
            continue;
        }
        if let Some(rev) = by_ends.get(&(r.target_id.as_str(), r.source_id.as_str())) {
            for &i in rev {
                if relations_temporally_conflict(&relations[i].properties, &r.properties) {
                    out.push((i, j));
                }
            }
        }
        by_ends
            .entry((r.source_id.as_str(), r.target_id.as_str()))
            .or_default()
            .push(j);
    }
    out
}

fn check_disjoint_relations(
    schema: &OntologySchema,
    relations: &[Relation],
    out: &mut Vec<ValidationViolation>,
) {
    for (i, j) in find_disjoint_relation_pairs(schema, relations) {
        let (a, b) = (&relations[i], &relations[j]);
        out.push(violation(
            "relation",
            &b.id,
            "DISJOINT_RELATION_CONFLICT",
            format!(
                "relation '{}' of type '{}' and relation '{}' of type '{}' both link '{}' to '{}', but the types are disjoint",
                b.id, b.relation_type, a.id, a.relation_type, b.source_id, b.target_id
            ),
        ));
    }
}

/// Upper bound on the `(x, z)` pairs one `property_chain` may imply; past it the check
/// stops (the output is never extended, so this only limits the logic check).
const MAX_CHAIN_PAIRS: usize = 100_000;

/// The `(x, z)` pairs the chain `p1 ∘ … ∘ pk` implies over `relations`, each with the
/// indexes of one supporting path. Consecutive edges must overlap in time. Nothing is
/// added to the output: the pairs only feed the logic checks.
pub(crate) fn chain_implied_pairs(
    schema: &OntologySchema,
    chain: &[&str],
    relations: &[Relation],
) -> BTreeMap<(String, String), Vec<usize>> {
    let mut out: BTreeMap<(String, String), Vec<usize>> = BTreeMap::new();
    let Some((first, rest)) = chain.split_first() else {
        return out;
    };
    if rest.is_empty() {
        return out;
    }
    let mut paths: Vec<Vec<usize>> = relations
        .iter()
        .enumerate()
        .filter(|(_, r)| schema.is_sub_relation(&r.relation_type, first))
        .map(|(i, _)| vec![i])
        .collect();
    for step in rest {
        let mut by_source: HashMap<&str, Vec<usize>> = HashMap::new();
        for (i, r) in relations.iter().enumerate() {
            if schema.is_sub_relation(&r.relation_type, step) {
                by_source.entry(r.source_id.as_str()).or_default().push(i);
            }
        }
        let mut next: Vec<Vec<usize>> = Vec::new();
        let mut seen: HashSet<(usize, usize)> = HashSet::new();
        for path in &paths {
            let last = &relations[*path.last().unwrap_or(&0)];
            let head = path[0];
            for &e in by_source.get(last.target_id.as_str()).into_iter().flatten() {
                if path.contains(&e)
                    || !relations_temporally_conflict(&last.properties, &relations[e].properties)
                {
                    continue;
                }
                // One path per (start edge, end edge) keeps the walk linear in practice.
                if !seen.insert((head, e)) {
                    continue;
                }
                let mut p = path.clone();
                p.push(e);
                next.push(p);
                if next.len() >= MAX_CHAIN_PAIRS {
                    break;
                }
            }
        }
        paths = next;
        if paths.is_empty() {
            return out;
        }
    }
    for p in paths {
        let x = relations[p[0]].source_id.clone();
        let z = relations[*p.last().unwrap_or(&0)].target_id.clone();
        out.entry((x, z)).or_insert(p);
    }
    out
}

fn path_label(relations: &[Relation], path: &[usize]) -> String {
    path.iter()
        .map(|&i| {
            let r = &relations[i];
            format!("{}({} -> {})", r.relation_type, r.source_id, r.target_id)
        })
        .collect::<Vec<_>>()
        .join(" ∘ ")
}

/// Logic conflicts of `p1 ∘ … ∘ pk ⊑ r` without adding the implied `r` edges: a loop
/// when `r` is irreflexive or asymmetric, a reverse edge when `r` is asymmetric, and an
/// explicit edge on the same ends whose type is disjoint with `r`.
fn check_property_chain(
    schema: &OntologySchema,
    c: &SchemaConstraint,
    relations: &[Relation],
    out: &mut Vec<ValidationViolation>,
) {
    let r = c.target.trim();
    let chain = c.chain();
    let implied = chain_implied_pairs(schema, &chain, relations);
    if implied.is_empty() {
        return;
    }
    let irreflexive = schema.relation_has_constraint(r, ConstraintKind::Irreflexive);
    let asymmetric = schema.relation_has_constraint(r, ConstraintKind::Asymmetric);
    let chain_txt = chain.join(" ∘ ");
    for ((x, z), path) in &implied {
        let last = &relations[*path.last().unwrap_or(&0)];
        let via = path_label(relations, path);
        if x == z && (irreflexive || asymmetric) {
            out.push(violation(
                "relation",
                &last.id,
                "CONSTRAINT_PROPERTY_CHAIN",
                format!(
                    "chain {chain_txt} ⊑ '{r}' implies '{r}' from '{x}' to itself via {via}, but '{r}' is {}",
                    if irreflexive { "irreflexive" } else { "asymmetric" }
                ),
            ));
            continue;
        }
        let overlaps = |e: &Relation| {
            path.iter()
                .all(|&i| relations_temporally_conflict(&relations[i].properties, &e.properties))
        };
        if asymmetric {
            for e in relations.iter().filter(|e| {
                e.source_id == *z
                    && e.target_id == *x
                    && schema.is_sub_relation(&e.relation_type, r)
            }) {
                if overlaps(e) {
                    out.push(violation(
                        "relation",
                        &e.id,
                        "CONSTRAINT_PROPERTY_CHAIN",
                        format!(
                            "relation '{}' links '{z}' to '{x}', but chain {chain_txt} ⊑ '{r}' implies '{r}' from '{x}' to '{z}' via {via} and '{r}' is asymmetric",
                            e.id
                        ),
                    ));
                }
            }
            if x < z {
                if let Some(rev) = implied.get(&(z.clone(), x.clone())) {
                    out.push(violation(
                        "relation",
                        &last.id,
                        "CONSTRAINT_PROPERTY_CHAIN",
                        format!(
                            "chain {chain_txt} ⊑ '{r}' implies '{r}' both from '{x}' to '{z}' via {via} and back via {}, but '{r}' is asymmetric",
                            path_label(relations, rev)
                        ),
                    ));
                }
            }
        }
        for e in relations.iter().filter(|e| {
            e.source_id == *x
                && e.target_id == *z
                && schema.are_relations_disjoint(r, &e.relation_type)
        }) {
            if overlaps(e) {
                out.push(violation(
                    "relation",
                    &e.id,
                    "DISJOINT_RELATION_CONFLICT",
                    format!(
                        "relation '{}' of type '{}' links '{x}' to '{z}', but chain {chain_txt} ⊑ '{r}' implies '{r}' on the same ends via {via} and the types are disjoint",
                        e.id, e.relation_type
                    ),
                ));
            }
        }
    }
}

#[derive(Debug, Clone)]
pub(crate) struct UniqueConflict {
    pub item_kind: &'static str,
    pub item_id: String,
    pub property: String,
    pub value: Value,
    pub first_id: String,
    pub first_name: Option<String>,
}

/// Entities and relations that break a `less_than` constraint (`CONSTRAINT_LESS_THAN`),
/// one violation per item.
pub(crate) fn find_less_than_breaks(
    schema: &OntologySchema,
    entities: &[Entity],
    relations: &[Relation],
) -> Vec<ValidationViolation> {
    let mut out = Vec::new();
    for c in schema
        .constraints
        .iter()
        .filter(|c| ConstraintKind::parse(&c.kind) == Some(ConstraintKind::LessThan))
    {
        check_constraint(schema, c, entities, relations, &mut out);
    }
    out
}

/// Finds entities and relations that violate any `unique` constraint (including subtypes).
pub(crate) fn find_unique_conflicts(
    schema: &OntologySchema,
    entities: &[Entity],
    relations: &[Relation],
) -> Vec<UniqueConflict> {
    let mut out = Vec::new();
    for c in &schema.constraints {
        if ConstraintKind::parse(&c.kind) != Some(ConstraintKind::Unique) {
            continue;
        }
        let (ty, _) = c.split_target();
        let Some(p) = c.property() else { continue };
        let mut seen: HashMap<String, (&str, Option<String>)> = HashMap::new();
        for (k, id, props) in current_items_of(schema, ty, entities, relations) {
            let Some(v) = props.get(p).filter(|v| !v.is_null()) else {
                continue;
            };
            let key = unique_key(v);
            if let Some((first_id, first_name)) = seen.get(&key) {
                out.push(UniqueConflict {
                    item_kind: k,
                    item_id: id.to_string(),
                    property: p.to_string(),
                    value: v.clone(),
                    first_id: (*first_id).to_string(),
                    first_name: first_name.clone(),
                });
            } else {
                let first_name = if k == "entity" {
                    entities
                        .iter()
                        .find(|e| e.id == id)
                        .and_then(Entity::display_name)
                } else {
                    None
                };
                seen.insert(key, (id, first_name));
            }
        }
    }
    out
}

fn check_properties(
    kind: &str,
    id: &str,
    type_name: &str,
    defs: &BTreeMap<String, PropertyDef>,
    props: &BTreeMap<String, Value>,
    out: &mut Vec<ValidationViolation>,
) {
    for (prop_name, prop_def) in defs {
        match props.get(prop_name) {
            None | Some(Value::Null) if prop_def.required => {
                out.push(violation(
                    kind,
                    id,
                    "MISSING_REQUIRED_PROPERTY",
                    format!(
                        "{kind} '{id}' of type '{type_name}' is missing required property '{prop_name}'"
                    ),
                ));
            }
            Some(val) if !val.is_null() => {
                if !value_matches_type(val, &prop_def.prop_type) {
                    tracing::debug!(kind, id, ty = type_name, property = %prop_name, expected = %prop_def.prop_type, value = %val, "property value does not match its declared type");
                    out.push(violation(
                        kind,
                        id,
                        "PROPERTY_TYPE_MISMATCH",
                        format!(
                            "{kind} '{id}' property '{prop_name}' expected type '{}' but got {val}",
                            prop_def.prop_type
                        ),
                    ));
                }
                if let Some(ref allowed) = prop_def.enum_values {
                    if !enum_allows(allowed, val) {
                        out.push(violation(
                            kind,
                            id,
                            "ENUM_VIOLATION",
                            format!(
                                "{kind} '{id}' property '{prop_name}' value {val} not in allowed enum {allowed:?}"
                            ),
                        ));
                    }
                }
            }
            _ => {}
        }
    }
}

fn enum_allows(allowed: &[String], val: &Value) -> bool {
    match val {
        Value::String(s) => allowed.iter().any(|a| a == s),
        Value::Array(items) => items.iter().all(|v| enum_allows(allowed, v)),
        other => {
            let s = other.to_string();
            allowed.contains(&s)
        }
    }
}

fn check_cardinality(
    schema: &OntologySchema,
    relations: &[Relation],
    out: &mut Vec<ValidationViolation>,
) {
    let mut cards: HashMap<&str, Option<Cardinality>> = HashMap::new();
    // (relation type, source) -> relations; (relation type, target) -> relations
    let mut by_source: HashMap<(&str, &str), Vec<&Relation>> = HashMap::new();
    let mut by_target: HashMap<(&str, &str), Vec<&Relation>> = HashMap::new();
    // A superseded or retracted relation no longer takes a slot.
    for rel in relations.iter().filter(|r| r.status.is_none()) {
        for anc in schema.relation_ancestors(&rel.relation_type) {
            let card = *cards
                .entry(anc)
                .or_insert_with(|| schema.cardinality_of(anc));
            let Some(card) = card else { continue };
            if card.single_target() {
                by_source
                    .entry((anc, rel.source_id.as_str()))
                    .or_default()
                    .push(rel);
            }
            if card.single_source() {
                by_target
                    .entry((anc, rel.target_id.as_str()))
                    .or_default()
                    .push(rel);
            }
        }
    }
    let mut report = |groups: HashMap<(&str, &str), Vec<&Relation>>, side: &str| {
        let mut groups: Vec<_> = groups.into_iter().collect();
        groups.sort_by(|a, b| a.0.cmp(&b.0));
        for ((rt, end), rels) in groups {
            fn distinct<'a>(r: &'a Relation, side: &str) -> &'a str {
                if side == "source" {
                    r.target_id.as_str()
                } else {
                    r.source_id.as_str()
                }
            }
            for (idx, rel) in rels.iter().enumerate().skip(1) {
                let d_cur = distinct(rel, side);
                let conflicts = rels[..idx].iter().any(|prev| {
                    distinct(prev, side) != d_cur
                        && relations_temporally_conflict(&prev.properties, &rel.properties)
                });
                if conflicts {
                    let mut others: Vec<&str> = rels.iter().map(|r| distinct(r, side)).collect();
                    others.sort();
                    others.dedup();
                    out.push(violation(
                        "relation",
                        &rel.id,
                        "CARDINALITY_VIOLATION",
                        format!(
                            "relation type '{rt}' allows one edge per {side} but {side} '{end}' has {}",
                            others.len()
                        ),
                    ));
                }
            }
        }
    };
    report(by_source, "source");
    report(by_target, "target");
}

/// Items an entity/relation constraint applies to: `(kind, id, properties)`.
/// [`items_of`] without superseded or retracted facts: an older value shares its key
/// with the current one by design, so uniqueness and cardinality count current facts.
fn current_items_of<'a>(
    schema: &OntologySchema,
    ty: &str,
    entities: &'a [Entity],
    relations: &'a [Relation],
) -> Vec<(&'static str, &'a str, &'a BTreeMap<String, Value>)> {
    let retired: HashSet<&str> = entities
        .iter()
        .filter(|e| e.status.is_some())
        .map(|e| e.id.as_str())
        .chain(
            relations
                .iter()
                .filter(|r| r.status.is_some())
                .map(|r| r.id.as_str()),
        )
        .collect();
    let mut v = items_of(schema, ty, entities, relations);
    if !retired.is_empty() {
        v.retain(|(_, id, _)| !retired.contains(id));
    }
    v
}

fn items_of<'a>(
    schema: &OntologySchema,
    ty: &str,
    entities: &'a [Entity],
    relations: &'a [Relation],
) -> Vec<(&'static str, &'a str, &'a BTreeMap<String, Value>)> {
    let mut v: Vec<(&'static str, &'a str, &'a BTreeMap<String, Value>)> = entities
        .iter()
        .filter(|e| schema.is_a(&e.entity_type, ty))
        .map(|e| ("entity", e.id.as_str(), &e.properties))
        .collect();
    v.extend(
        relations
            .iter()
            .filter(|r| schema.is_sub_relation(&r.relation_type, ty))
            .map(|r| ("relation", r.id.as_str(), &r.properties)),
    );
    v
}

fn check_constraint(
    schema: &OntologySchema,
    c: &SchemaConstraint,
    entities: &[Entity],
    relations: &[Relation],
    out: &mut Vec<ValidationViolation>,
) {
    let Some(kind) = ConstraintKind::parse(&c.kind) else {
        return;
    };
    let (ty, _) = c.split_target();
    let prop = c.property();
    match kind {
        ConstraintKind::Unique if c.properties().len() >= 2 => {
            // `UNIQUE (a, b)`: the values together; a row missing one of them is not compared.
            let props = c.properties();
            let mut seen: HashMap<Vec<String>, &str> = HashMap::new();
            for (k, id, item) in current_items_of(schema, ty, entities, relations) {
                let Some(key) = props
                    .iter()
                    .map(|p| item.get(*p).filter(|v| !v.is_null()).map(unique_key))
                    .collect::<Option<Vec<String>>>()
                else {
                    continue;
                };
                if let Some(first) = seen.get(&key) {
                    out.push(violation(
                        k,
                        id,
                        "CONSTRAINT_UNIQUE",
                        format!(
                            "'{ty}({})' values ({}) are also used by '{first}'",
                            props.join(", "),
                            key.join(", ")
                        ),
                    ));
                } else {
                    seen.insert(key, id);
                }
            }
        }
        ConstraintKind::Unique => {
            let Some(p) = prop else { return };
            let mut seen: HashMap<String, &str> = HashMap::new();
            for (k, id, props) in current_items_of(schema, ty, entities, relations) {
                let Some(v) = props.get(p).filter(|v| !v.is_null()) else {
                    continue;
                };
                let key = unique_key(v);
                if let Some(first) = seen.get(&key) {
                    out.push(violation(
                        k,
                        id,
                        "CONSTRAINT_UNIQUE",
                        format!("'{ty}.{p}' value {v} is also used by '{first}'"),
                    ));
                } else {
                    seen.insert(key, id);
                }
            }
        }
        ConstraintKind::Required => {
            let Some(p) = prop else { return };
            for (k, id, props) in items_of(schema, ty, entities, relations) {
                if props.get(p).is_none_or(Value::is_null) {
                    out.push(violation(
                        k,
                        id,
                        "CONSTRAINT_REQUIRED",
                        format!("{k} '{id}' of type '{ty}' is missing required '{p}'"),
                    ));
                }
            }
        }
        ConstraintKind::Enum => {
            let Some(p) = prop else { return };
            let allowed: Vec<String> = c
                .params
                .get("values")
                .and_then(Value::as_array)
                .map(|a| {
                    a.iter()
                        .map(|v| {
                            v.as_str()
                                .map(str::to_string)
                                .unwrap_or_else(|| v.to_string())
                        })
                        .collect()
                })
                .unwrap_or_default();
            for (k, id, props) in items_of(schema, ty, entities, relations) {
                if let Some(v) = props.get(p).filter(|v| !v.is_null()) {
                    if !enum_allows(&allowed, v) {
                        out.push(violation(
                            k,
                            id,
                            "CONSTRAINT_ENUM",
                            format!("'{ty}.{p}' value {v} not in {allowed:?}"),
                        ));
                    }
                }
            }
        }
        ConstraintKind::Range => {
            let Some(p) = prop else { return };
            for (k, id, props) in items_of(schema, ty, entities, relations) {
                if let Some(v) = props.get(p).filter(|v| !v.is_null()) {
                    if !in_range(v, &c.params) {
                        out.push(violation(
                            k,
                            id,
                            "CONSTRAINT_RANGE",
                            format!("'{ty}.{p}' value {v} outside {}", range_text(&c.params)),
                        ));
                    }
                }
            }
        }
        ConstraintKind::Pattern => {
            let Some(p) = prop else { return };
            let Some(Ok(re)) = crate::schema::constraint_pattern(&c.params) else {
                return;
            };
            for (k, id, props) in items_of(schema, ty, entities, relations) {
                if let Some(v) = props.get(p).filter(|v| !v.is_null()) {
                    let s = v
                        .as_str()
                        .map(str::to_string)
                        .unwrap_or_else(|| v.to_string());
                    if !re.is_match(&s) {
                        out.push(violation(
                            k,
                            id,
                            "CONSTRAINT_PATTERN",
                            format!("'{ty}.{p}' value {v} does not match /{}/", re.as_str()),
                        ));
                    }
                }
            }
        }
        // Checked once per relation type in `check_cardinality`.
        ConstraintKind::Cardinality => {}
        // Each only implies facts (the reverse, the chained or the inverse edge), which are
        // left to downstream reasoners: no stated fact can break them.
        ConstraintKind::Symmetric | ConstraintKind::Transitive | ConstraintKind::InverseOf => {}
        ConstraintKind::Irreflexive => {
            for r in relations
                .iter()
                .filter(|r| schema.is_sub_relation(&r.relation_type, ty))
            {
                if r.source_id == r.target_id {
                    let msg = if r.relation_type == ty {
                        format!(
                            "relation '{}' of type '{ty}' links '{}' to itself",
                            r.id, r.source_id
                        )
                    } else {
                        format!(
                            "relation '{}' of type '{}' (sub-relation of '{ty}') links '{}' to itself",
                            r.id, r.relation_type, r.source_id
                        )
                    };
                    out.push(violation("relation", &r.id, "CONSTRAINT_IRREFLEXIVE", msg));
                }
            }
        }
        ConstraintKind::Asymmetric => {
            for r in relations.iter().filter(|r| {
                r.source_id == r.target_id && schema.is_sub_relation(&r.relation_type, ty)
            }) {
                out.push(violation(
                    "relation",
                    &r.id,
                    "CONSTRAINT_ASYMMETRIC",
                    format!(
                        "relation '{}' of type '{}' links '{}' to itself, but '{ty}' is asymmetric",
                        r.id, r.relation_type, r.source_id
                    ),
                ));
            }
            for (i, j) in asymmetric_pairs_for(schema, ty, relations) {
                let (a, b) = (&relations[i], &relations[j]);
                out.push(violation(
                    "relation",
                    &b.id,
                    "CONSTRAINT_ASYMMETRIC",
                    format!(
                        "relation '{}' links '{}' to '{}' while relation '{}' links them the other way, but '{ty}' is asymmetric",
                        b.id, b.source_id, b.target_id, a.id
                    ),
                ));
            }
        }
        ConstraintKind::PropertyChain => check_property_chain(schema, c, relations, out),
        ConstraintKind::DifferentFrom => {
            let members = c.members();
            let forms: Vec<String> = members.iter().map(|m| name_form(m)).collect();
            for e in entities
                .iter()
                .filter(|e| schema.is_a(&e.entity_type, ty) || schema.is_a(ty, &e.entity_type))
            {
                let names: HashSet<String> = e
                    .display_name()
                    .iter()
                    .chain(&e.aliases)
                    .map(|n| name_form(n))
                    .collect();
                let hit: Vec<&str> = members
                    .iter()
                    .zip(&forms)
                    .filter(|(_, f)| names.contains(*f))
                    .map(|(m, _)| *m)
                    .collect();
                if hit.len() > 1 {
                    out.push(violation(
                        "entity",
                        &e.id,
                        "CONSTRAINT_DIFFERENT_FROM",
                        format!(
                            "entity '{}' of type '{}' is named {hit:?}, which '{ty}' declares to be different",
                            e.id, e.entity_type
                        ),
                    ));
                }
            }
        }
        ConstraintKind::LessThan => {
            let (Some(p), Some(o)) = (prop, c.less_than_other()) else {
                return;
            };
            let or_equals = c.less_than_or_equals();
            let values = |v: Option<&'_ Value>| -> Vec<Value> {
                match v {
                    None | Some(Value::Null) => Vec::new(),
                    Some(Value::Array(a)) => a.iter().filter(|x| !x.is_null()).cloned().collect(),
                    Some(x) => vec![x.clone()],
                }
            };
            for (k, id, props) in items_of(schema, ty, entities, relations) {
                let (lo, hi) = (values(props.get(p)), values(props.get(o)));
                let broken = lo
                    .iter()
                    .flat_map(|a| hi.iter().map(move |b| (a, b)))
                    .find(|(a, b)| !less_than_holds(a, b, or_equals));
                if let Some((a, b)) = broken {
                    out.push(violation(
                        k,
                        id,
                        "CONSTRAINT_LESS_THAN",
                        format!(
                            "'{ty}.{p}' value {a} is not less than {}'{o}' value {b}",
                            if or_equals { "or equal to " } else { "" }
                        ),
                    ));
                }
            }
        }
        ConstraintKind::RelationCount => {
            let Some(rel) = c.params.get("relation").and_then(Value::as_str) else {
                return;
            };
            let incoming = c.params.get("direction").and_then(Value::as_str) == Some("in");
            let min = c.params.get("min").and_then(Value::as_u64);
            let max = c.params.get("max").and_then(Value::as_u64);
            let class_filter = c.params.get("class").and_then(Value::as_str);
            let entity_type_by_id: HashMap<&str, &str> = if class_filter.is_some() {
                entities
                    .iter()
                    .map(|e| (e.id.as_str(), e.entity_type.as_str()))
                    .collect()
            } else {
                HashMap::new()
            };
            let mut counts: HashMap<&str, u64> = HashMap::new();
            for r in relations
                .iter()
                .filter(|r| schema.is_sub_relation(&r.relation_type, rel))
            {
                if let Some(req_class) = class_filter {
                    let other_id = if incoming { &r.source_id } else { &r.target_id };
                    let matches = entity_type_by_id
                        .get(other_id.as_str())
                        .is_some_and(|ot| schema.is_a(ot, req_class));
                    if !matches {
                        continue;
                    }
                }
                let end = if incoming { &r.target_id } else { &r.source_id };
                *counts.entry(end.as_str()).or_default() += 1;
            }
            for e in entities.iter().filter(|e| schema.is_a(&e.entity_type, ty)) {
                let n = counts.get(e.id.as_str()).copied().unwrap_or(0);
                let low = min.is_some_and(|m| n < m);
                let high = max.is_some_and(|m| n > m);
                if low || high {
                    out.push(violation(
                        "entity",
                        &e.id,
                        "CONSTRAINT_RELATION_COUNT",
                        format!(
                            "entity '{}' of type '{ty}' has {n} '{rel}' edges ({}), allowed {}..={}",
                            e.id,
                            if incoming { "in" } else { "out" },
                            min.map(|m| m.to_string()).unwrap_or_else(|| "0".into()),
                            max.map(|m| m.to_string()).unwrap_or_else(|| "∞".into())
                        ),
                    ));
                }
            }
        }
    }
}

/// A value as `less_than` compares it: numbers and ISO dates / date-times as values,
/// booleans as `false < true`, other text as text.
#[derive(Debug, PartialEq, PartialOrd)]
enum Ordered {
    Number(f64),
    Boolean(bool),
    Date(chrono::NaiveDate),
    DateTime(chrono::NaiveDateTime),
    /// A date-time with a `Z` or `+09:00` offset, as a UTC instant.
    Instant(chrono::DateTime<chrono::Utc>),
    Text(String),
}

fn ordered(v: &Value) -> Option<Ordered> {
    use chrono::{DateTime, NaiveDate, NaiveDateTime, Utc};
    Some(match v {
        Value::Number(n) => Ordered::Number(n.as_f64()?),
        Value::Bool(b) => Ordered::Boolean(*b),
        Value::String(s) => {
            let t = s.trim();
            let b = t.as_bytes();
            let iso_day = b.len() >= 10
                && b[..4].iter().all(u8::is_ascii_digit)
                && b[4] == b'-'
                && b[5..7].iter().all(u8::is_ascii_digit)
                && b[7] == b'-'
                && b[8..10].iter().all(u8::is_ascii_digit);
            if iso_day && b.len() == 10 {
                match NaiveDate::parse_from_str(t, "%Y-%m-%d") {
                    Ok(d) => Ordered::Date(d),
                    Err(_) => Ordered::Text(s.clone()),
                }
            } else if iso_day && matches!(b[10], b'T' | b't' | b' ') {
                if let Ok(i) = DateTime::parse_from_rfc3339(&t.replacen(' ', "T", 1)) {
                    Ordered::Instant(i.with_timezone(&Utc))
                } else if let Some(d) = ["%Y-%m-%dT%H:%M:%S%.f", "%Y-%m-%dT%H:%M"]
                    .iter()
                    .find_map(|f| NaiveDateTime::parse_from_str(&t.replacen(' ', "T", 1), f).ok())
                {
                    Ordered::DateTime(d)
                } else {
                    Ordered::Text(s.clone())
                }
            } else {
                Ordered::Text(s.clone())
            }
        }
        _ => return None,
    })
}

/// True when `a < b` (`or_equals`: `a <= b`) under the `less_than` rule. Values of
/// different kinds (a number and a date, a date and a date-time) cannot be compared, and
/// that breaks the rule, as SPARQL's `<` and Meta Ontology Lean's `sh:lessThan` do.
pub(crate) fn less_than_holds(a: &Value, b: &Value, or_equals: bool) -> bool {
    use std::cmp::Ordering;
    let (Some(x), Some(y)) = (ordered(a), ordered(b)) else {
        return false;
    };
    if std::mem::discriminant(&x) != std::mem::discriminant(&y) {
        return false;
    }
    match x.partial_cmp(&y) {
        Some(Ordering::Less) => true,
        Some(Ordering::Equal) => or_equals,
        _ => false,
    }
}

fn unique_key(v: &Value) -> String {
    match v {
        Value::String(s) => s.trim().to_lowercase(),
        other => other.to_string(),
    }
}

/// True when `v` keeps a `range` constraint's params: `min` / `max` (inclusive, or
/// exclusive when `min_exclusive` / `max_exclusive` is true) and `min_length` /
/// `max_length` (characters of the value's text). Numbers compare numerically; strings
/// (e.g. ISO dates) compare lexicographically.
pub(crate) fn in_range(v: &Value, params: &Value) -> bool {
    use std::cmp::Ordering;
    let flag = |k: &str| params.get(k).and_then(Value::as_bool).unwrap_or(false);
    let bound = |k: &str| params.get(k).filter(|b| !b.is_null());
    let min_ok = |o: Ordering| -> bool {
        if flag("min_exclusive") {
            o == Ordering::Greater
        } else {
            o != Ordering::Less
        }
    };
    let max_ok = |o: Ordering| -> bool {
        if flag("max_exclusive") {
            o == Ordering::Less
        } else {
            o != Ordering::Greater
        }
    };
    let ok = |bound: &Value, cmp: &dyn Fn(Ordering) -> bool| -> bool {
        match (v, bound) {
            (Value::Number(a), Value::Number(b)) => match (a.as_f64(), b.as_f64()) {
                (Some(a), Some(b)) => a.partial_cmp(&b).map(cmp).unwrap_or(false),
                _ => true,
            },
            (Value::String(a), Value::String(b)) => cmp(a.as_str().cmp(b.as_str())),
            (Value::String(a), Value::Number(b)) => match (a.trim().parse::<f64>(), b.as_f64()) {
                (Ok(a), Some(b)) => a.partial_cmp(&b).map(cmp).unwrap_or(false),
                _ => false,
            },
            _ => true,
        }
    };
    let length_ok = || {
        let (lo, hi) = (
            params.get("min_length").and_then(Value::as_u64),
            params.get("max_length").and_then(Value::as_u64),
        );
        if lo.is_none() && hi.is_none() {
            return true;
        }
        let n = match v {
            Value::String(s) => s.chars().count(),
            Value::Array(_) | Value::Object(_) => return true,
            other => other.to_string().chars().count(),
        } as u64;
        lo.is_none_or(|lo| n >= lo) && hi.is_none_or(|hi| n <= hi)
    };
    bound("min").is_none_or(|m| ok(m, &min_ok))
        && bound("max").is_none_or(|m| ok(m, &max_ok))
        && length_ok()
}

/// A `range` constraint's params as interval text: `[0, 150]`, `(0, null]`, `length [2, 8]`.
pub(crate) fn range_text(params: &Value) -> String {
    let flag = |k: &str| params.get(k).and_then(Value::as_bool).unwrap_or(false);
    let at = |k: &str| params.get(k).cloned().unwrap_or(Value::Null);
    let mut parts = Vec::new();
    if params.get("min").is_some() || params.get("max").is_some() {
        parts.push(format!(
            "range {}{}, {}{}",
            if flag("min_exclusive") { '(' } else { '[' },
            at("min"),
            at("max"),
            if flag("max_exclusive") { ')' } else { ']' }
        ));
    }
    if params.get("min_length").is_some() || params.get("max_length").is_some() {
        parts.push(format!(
            "length [{}, {}]",
            at("min_length"),
            at("max_length")
        ));
    }
    parts.join(" and ")
}

pub(crate) fn value_matches_type(val: &Value, prop_type: &str) -> bool {
    if prop_type.starts_with("ref:") {
        return val.is_string();
    }
    match prop_type.to_lowercase().as_str() {
        "string" | "text" => val.is_string(),
        // A date or date-time must be one on the calendar: `next Tuesday` and `2024-02-30`
        // are strings, not dates.
        "date" => temporal::is_temporal(val, false),
        "datetime" => temporal::is_temporal(val, true),
        "integer" | "int" => val.is_i64() || val.is_u64(),
        "number" | "float" => val.is_number(),
        "boolean" | "bool" => val.is_boolean(),
        "array" => val.is_array(),
        "object" => val.is_object(),
        _ => true,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn ent(id: &str, ty: &str, props: Value) -> Entity {
        serde_json::from_value(json!({"id": id, "type": ty, "properties": props})).unwrap()
    }
    fn rel(id: &str, ty: &str, s: &str, t: &str, props: Value) -> Relation {
        serde_json::from_value(
            json!({"id": id, "type": ty, "source_id": s, "target_id": t, "properties": props}),
        )
        .unwrap()
    }

    #[test]
    fn less_than_compares_numbers_dates_and_text_and_breaks_on_mixed_kinds() {
        let lt = |a: Value, b: Value| less_than_holds(&a, &b, false);
        let le = |a: Value, b: Value| less_than_holds(&a, &b, true);
        // Numbers by value, not as text.
        assert!(lt(json!(9), json!(10)));
        assert!(lt(json!(1.5), json!(2)));
        assert!(!lt(json!(10), json!(10)));
        assert!(le(json!(10), json!(10)));
        // ISO dates and date-times by value, offsets as instants.
        assert!(lt(json!("2024-01-31"), json!("2024-02-01")));
        assert!(!lt(json!("2024-07-01"), json!("2024-06-30")));
        assert!(lt(json!("2024-01-01T09:00:00"), json!("2024-01-01T10:00")));
        assert!(lt(
            json!("2024-01-01T10:00:00+09:00"),
            json!("2024-01-01T02:00:00Z")
        ));
        // Other text as text; booleans false < true.
        assert!(lt(json!("alpha"), json!("beta")));
        assert!(lt(json!(false), json!(true)));
        // Values that cannot be compared break the rule.
        assert!(!le(json!("2024-01-01"), json!("2024-01-01T00:00:00")));
        assert!(!le(json!(5), json!("10")));
        assert!(!le(
            json!("2024-01-01T00:00:00Z"),
            json!("2024-01-02T00:00:00")
        ));
        assert!(!le(json!({"a": 1}), json!(1)));
        // `2024-02-30` is not on the calendar: it compares as text, against a date it breaks.
        assert!(!le(json!("2024-02-30"), json!("2024-03-01")));
    }

    #[test]
    fn validator_reads_dates_on_the_calendar() {
        for (v, ty, ok) in [
            (json!("2024-03-05"), "date", true),
            (json!("2024-02-30"), "date", false),
            (json!("next Tuesday"), "date", false),
            (json!("2024-03-05T09:00:00+09:00"), "datetime", true),
            (json!("2024-03-05"), "datetime", true),
            (json!("yesterday"), "datetime", false),
            (json!("2024-03-05T24:00"), "datetime", false),
            (json!(2024), "date", false),
        ] {
            assert_eq!(value_matches_type(&v, ty), ok, "{v} as {ty}");
        }
    }

    fn shop_schema() -> OntologySchema {
        serde_json::from_value(json!({
            "entity_types": [
                {"name": "Order", "properties": {"order_id": {"type": "string", "required": true}}},
                {"name": "Product", "properties": {
                    "name": {"type": "string", "required": true},
                    "sku": {"type": "string"},
                    "price": {"type": "number"},
                    "status": {"type": "string", "enum_values": ["active", "discontinued"]}
                }},
                {"name": "Customer", "properties": {"name": {"type": "string", "required": true}}}
            ],
            "relation_types": [
                {"name": "CONTAINS", "source": "Order", "target": "Product",
                 "properties": {"quantity": {"type": "integer", "required": true},
                                "unit": {"type": "string", "enum_values": ["pcs", "box"]}}},
                {"name": "PLACED_BY", "source": "Order", "target": "Customer", "cardinality": "many_to_one"},
                {"name": "REPLACES", "source": "Product", "target": "Product"}
            ],
            "constraints": [
                {"kind": "unique", "target": "Product.sku"},
                {"kind": "range", "target": "Product.price", "params": {"min": 0}},
                {"kind": "pattern", "target": "Order.order_id", "params": {"pattern": "^ORD-\\d+$"}},
                {"kind": "irreflexive", "target": "REPLACES"},
                {"kind": "relation_count", "target": "Order", "params": {"relation": "CONTAINS", "min": 1}}
            ]
        }))
        .unwrap()
    }

    fn codes(v: &[ValidationViolation]) -> Vec<&str> {
        let mut c: Vec<&str> = v.iter().map(|v| v.code.as_str()).collect();
        c.sort();
        c
    }

    #[test]
    fn composite_unique_checks_values_together() {
        let s: OntologySchema = serde_json::from_value(json!({
            "entity_types": [{"name": "Seat", "properties": {
                "room": {"type": "string"}, "seat_no": {"type": "integer"}}}],
            "constraints": [{"kind": "unique", "target": "Seat",
                             "params": {"properties": ["room", "seat_no"]}}]
        }))
        .unwrap();
        s.validate()
            .expect("a unique rule over two properties is valid");
        let ents = vec![
            ent("s1", "Seat", json!({"room": "A", "seat_no": 1})),
            ent("s2", "Seat", json!({"room": "A", "seat_no": 2})),
            ent("s3", "Seat", json!({"room": "B", "seat_no": 1})),
            ent("s4", "Seat", json!({"room": "a", "seat_no": 1})),
            ent("s5", "Seat", json!({"room": "A"})),
        ];
        let v = validate_graph(&s, SchemaMode::Strict, &ents, &[]);
        let ids: Vec<&str> = v
            .iter()
            .filter(|v| v.code == "CONSTRAINT_UNIQUE")
            .map(|v| v.item_id.as_str())
            .collect();
        // Only s4 repeats both values of s1; one shared value alone is no conflict.
        assert_eq!(ids, ["s4"], "{v:#?}");
    }

    #[test]
    fn schema_with_constraints_and_cardinality_validates() {
        shop_schema().validate().unwrap();
        let mut bad = shop_schema();
        bad.relation_types[1].cardinality = Some("sometimes".into());
        assert!(bad.validate().is_err());
        let mut bad = shop_schema();
        bad.constraints[0].kind = "frobnicate".into();
        assert!(bad.validate().is_err());
        let mut bad = shop_schema();
        bad.constraints[2].params = json!({"pattern": "("});
        assert!(bad.validate().is_err());
        let mut bad = shop_schema();
        bad.constraints[0].target = "Ghost.sku".into();
        assert!(bad.validate().is_err());
    }

    #[test]
    fn clean_graph_has_no_violations() {
        let s = shop_schema();
        let ents = vec![
            ent("o1", "Order", json!({"order_id": "ORD-1"})),
            ent(
                "p1",
                "Product",
                json!({"name": "Desk", "sku": "D-1", "price": 99.5, "status": "active"}),
            ),
            ent("c1", "Customer", json!({"name": "Ann"})),
        ];
        let rels = vec![
            rel(
                "r1",
                "CONTAINS",
                "o1",
                "p1",
                json!({"quantity": 2, "unit": "pcs"}),
            ),
            rel("r2", "PLACED_BY", "o1", "c1", json!({})),
        ];
        let v = validate_graph(&s, SchemaMode::Strict, &ents, &rels);
        assert!(v.is_empty(), "{v:?}");
    }

    #[test]
    fn flags_relation_properties_cardinality_and_constraints() {
        let s = shop_schema();
        let ents = vec![
            ent("o1", "Order", json!({"order_id": "12"})),
            ent("o2", "Order", json!({"order_id": "ORD-2"})),
            ent(
                "p1",
                "Product",
                json!({"name": "Desk", "sku": "D-1", "price": -1}),
            ),
            ent(
                "p2",
                "Product",
                json!({"name": "Desk v2", "sku": "d-1", "status": "gone"}),
            ),
            ent("c1", "Customer", json!({"name": "Ann"})),
            ent("c2", "Customer", json!({"name": "Bob"})),
        ];
        let rels = vec![
            rel(
                "r1",
                "CONTAINS",
                "o1",
                "p1",
                json!({"quantity": "two", "unit": "crate"}),
            ),
            rel("r2", "CONTAINS", "o1", "p2", json!({})),
            rel("r3", "PLACED_BY", "o1", "c1", json!({})),
            rel("r4", "PLACED_BY", "o1", "c2", json!({})),
            rel("r5", "REPLACES", "p1", "p1", json!({})),
        ];
        let v = validate_graph(&s, SchemaMode::Strict, &ents, &rels);
        assert_eq!(
            codes(&v),
            vec![
                "CARDINALITY_VIOLATION",
                "CONSTRAINT_IRREFLEXIVE",
                "CONSTRAINT_PATTERN",
                "CONSTRAINT_RANGE",
                "CONSTRAINT_RELATION_COUNT",
                "CONSTRAINT_UNIQUE",
                "ENUM_VIOLATION",
                "ENUM_VIOLATION",
                "MISSING_REQUIRED_PROPERTY",
                "PROPERTY_TYPE_MISMATCH",
            ],
            "{v:#?}"
        );
        let card = v
            .iter()
            .find(|x| x.code == "CARDINALITY_VIOLATION")
            .unwrap();
        assert_eq!(card.item_id, "r4");
        let count = v
            .iter()
            .find(|x| x.code == "CONSTRAINT_RELATION_COUNT")
            .unwrap();
        assert_eq!(count.item_id, "o2");
        let missing = v
            .iter()
            .find(|x| x.code == "MISSING_REQUIRED_PROPERTY")
            .unwrap();
        assert_eq!(
            (missing.item_kind.as_str(), missing.item_id.as_str()),
            ("relation", "r2")
        );
    }

    #[test]
    fn cardinality_parses_common_spellings() {
        assert_eq!(
            Cardinality::parse("One-To-Many"),
            Some(Cardinality::OneToMany)
        );
        assert_eq!(Cardinality::parse("N:1"), Some(Cardinality::ManyToOne));
        assert_eq!(Cardinality::parse("1:1"), Some(Cardinality::OneToOne));
        assert_eq!(Cardinality::parse("many"), None);
    }

    #[test]
    fn one_to_one_flags_both_sides() {
        let s: OntologySchema = serde_json::from_value(json!({
            "entity_types": [{"name": "Person"}, {"name": "Passport"}],
            "relation_types": [{"name": "HOLDS", "source": "Person", "target": "Passport", "cardinality": "one_to_one"}]
        }))
        .unwrap();
        let ents = vec![
            ent("a", "Person", json!({})),
            ent("b", "Person", json!({})),
            ent("x", "Passport", json!({})),
        ];
        let rels = vec![
            rel("r1", "HOLDS", "a", "x", json!({})),
            rel("r2", "HOLDS", "b", "x", json!({})),
        ];
        let v = validate_graph(&s, SchemaMode::Strict, &ents, &rels);
        assert_eq!(codes(&v), vec!["CARDINALITY_VIOLATION"]);
        assert_eq!(v[0].item_id, "r2");
    }

    #[test]
    fn parent_constraints_apply_to_subtypes() {
        let mut s: OntologySchema = serde_json::from_value(json!({
            "entity_types": [
                {"name": "Agent", "properties": {
                    "name": {"type": "string"},
                    "email": {"type": "string"},
                    "code": {"type": "string"},
                    "score": {"type": "number"},
                    "tier": {"type": "string"}
                }},
                {"name": "Employee", "subclass_of": "Agent"},
                {"name": "Department", "properties": {"name": {"type": "string"}}}
            ],
            "relation_types": [
                {"name": "MEMBER_OF", "source": "Agent", "target": "Department"}
            ],
            "constraints": [
                {"kind": "unique", "target": "Agent.email"},
                {"kind": "required", "target": "Agent.name"},
                {"kind": "enum", "target": "Agent.tier", "params": {"values": ["gold", "silver"]}},
                {"kind": "range", "target": "Agent.score", "params": {"min": 0, "max": 100}},
                {"kind": "pattern", "target": "Agent.code", "params": {"pattern": "^AG-\\d+$"}},
                {"kind": "relation_count", "target": "Agent", "params": {"relation": "MEMBER_OF", "min": 1, "max": 1}}
            ]
        }))
        .unwrap();
        s.expand_inheritance();

        let ents = vec![
            ent(
                "e1",
                "Employee",
                json!({"name": "Alice", "email": "dup@co.io", "code": "AG-1", "score": 50, "tier": "gold"}),
            ),
            ent(
                "e2",
                "Employee",
                json!({"email": "DUP@CO.IO", "code": "BAD", "score": 150, "tier": "bronze"}),
            ),
            ent("d1", "Department", json!({"name": "Core"})),
            ent("d2", "Department", json!({"name": "Ops"})),
        ];
        let rels = vec![
            rel("r1", "MEMBER_OF", "e1", "d1", json!({})),
            rel("r2", "MEMBER_OF", "e1", "d2", json!({})),
        ];

        let v = validate_graph(&s, SchemaMode::Strict, &ents, &rels);
        assert_eq!(
            codes(&v),
            vec![
                "CONSTRAINT_ENUM",
                "CONSTRAINT_PATTERN",
                "CONSTRAINT_RANGE",
                "CONSTRAINT_RELATION_COUNT",
                "CONSTRAINT_RELATION_COUNT",
                "CONSTRAINT_REQUIRED",
                "CONSTRAINT_UNIQUE",
            ],
            "{v:#?}"
        );
    }

    #[test]
    fn disjoint_with_flags_direct_and_inherited_conflicts() {
        let mut s: OntologySchema = serde_json::from_value(json!({
            "entity_types": [
                {"name": "Person", "disjoint_with": ["Organization"], "keys": ["tax_id"]},
                {"name": "Employee", "subclass_of": "Person"},
                {"name": "Organization", "keys": ["tax_id"]},
                {"name": "Company", "subclass_of": "Organization"}
            ]
        }))
        .unwrap();
        s.expand_inheritance();

        assert!(s.are_disjoint("Person", "Organization"));
        assert!(s.are_disjoint("Organization", "Person"));
        assert!(s.are_disjoint("Employee", "Organization"));
        assert!(s.are_disjoint("Employee", "Company"));
        assert!(!s.are_disjoint("Employee", "Person"));

        // Direct disjoint conflict via display name + inherited disjoint conflict via non-name key.
        let ents = vec![
            ent("p1", "Person", json!({"name": "Acme"})),
            ent("o1", "Organization", json!({"name": "  acme  "})),
            ent("e1", "Employee", json!({"name": "Jane", "tax_id": "TX-9"})),
            ent(
                "c1",
                "Company",
                json!({"name": "Jane LLC", "tax_id": "tx-9"}),
            ),
        ];
        let v = validate_graph(&s, SchemaMode::Strict, &ents, &[]);
        let ids: Vec<&str> = v
            .iter()
            .filter(|x| x.code == "DISJOINT_TYPE_CONFLICT")
            .map(|x| x.item_id.as_str())
            .collect();
        assert_eq!(ids, vec!["o1", "c1"], "{v:#?}");
    }

    #[test]
    fn check_cardinality_ignores_past_relations_with_valid_until() {
        let s: OntologySchema = serde_json::from_value(json!({
            "entity_types": [{"name": "Person"}, {"name": "Company"}],
            "relation_types": [
                {"name": "CEO_OF", "source": "Person", "target": "Company", "cardinality": "one_to_one"}
            ]
        }))
        .unwrap();
        let ents = vec![
            ent("p1", "Person", json!({"name": "Former"})),
            ent("p2", "Person", json!({"name": "Current"})),
            ent("c1", "Company", json!({"name": "Acme"})),
        ];
        let rels = vec![
            rel(
                "r1",
                "CEO_OF",
                "p1",
                "c1",
                json!({"valid_until": "2024-01-01"}),
            ),
            rel("r2", "CEO_OF", "p2", "c1", json!({})),
        ];
        let v = validate_graph(&s, SchemaMode::Strict, &ents, &rels);
        assert!(v.is_empty(), "{v:#?}");
    }

    #[test]
    fn inherited_cardinality_detects_cross_subrelation_conflict() {
        let s: OntologySchema = serde_json::from_value(json!({
            "entity_types": [{"name": "Person"}],
            "relation_types": [
                {"name": "HAS_PARENT", "source": "Person", "target": "Person", "cardinality": "many_to_one"},
                {"name": "HAS_MOTHER", "source": "Person", "target": "Person", "subclass_of": "HAS_PARENT"},
                {"name": "HAS_FATHER", "source": "Person", "target": "Person", "subclass_of": "HAS_PARENT"}
            ]
        }))
        .unwrap();
        s.validate().unwrap();
        let ents = vec![
            ent("c", "Person", json!({"name": "Child"})),
            ent("a", "Person", json!({"name": "Alice"})),
            ent("b", "Person", json!({"name": "Bob"})),
        ];
        // Active HAS_MOTHER -> Alice and HAS_FATHER -> Bob violate functional HAS_PARENT.
        let rels = vec![
            rel("r1", "HAS_MOTHER", "c", "a", json!({})),
            rel("r2", "HAS_FATHER", "c", "b", json!({})),
        ];
        let v = validate_graph(&s, SchemaMode::Strict, &ents, &rels);
        assert!(
            v.iter().any(|x| x.code == "CARDINALITY_VIOLATION"),
            "expected inherited CARDINALITY_VIOLATION, got {v:#?}"
        );

        // Ended edge (`valid_until`) is still excluded.
        let rels_ended = vec![
            rel(
                "r1",
                "HAS_MOTHER",
                "c",
                "a",
                json!({"valid_until": "2020-01-01"}),
            ),
            rel("r2", "HAS_FATHER", "c", "b", json!({})),
        ];
        let v_ok = validate_graph(&s, SchemaMode::Strict, &ents, &rels_ended);
        assert!(v_ok.is_empty(), "{v_ok:#?}");
    }

    #[test]
    fn subrelation_irreflexive_and_qualified_relation_count() {
        let s: OntologySchema = serde_json::from_value(json!({
            "entity_types": [
                {"name": "Person"},
                {"name": "Manager", "subclass_of": "Person"},
                {"name": "Bot"}
            ],
            "relation_types": [
                {"name": "REPORTS_TO", "source": "Person", "target": "*"},
                {"name": "DIRECTLY_REPORTS_TO", "source": "Person", "target": "*", "subclass_of": "REPORTS_TO"}
            ],
            "constraints": [
                {"kind": "irreflexive", "target": "REPORTS_TO"},
                {"kind": "relation_count", "target": "Person", "params": {"relation": "REPORTS_TO", "min": 1, "class": "Person"}}
            ]
        }))
        .unwrap();
        s.validate().unwrap();
        let ents = vec![
            ent("p1", "Person", json!({"name": "Alice"})),
            ent("m1", "Manager", json!({"name": "Bob"})),
            ent("p2", "Person", json!({"name": "Carol"})),
            ent("bot", "Bot", json!({"name": "HelperBot"})),
        ];
        let rels = vec![
            // p1 -> m1 via sub-relation satisfies min:1 class:Person (Manager is_a Person)
            rel("r1", "DIRECTLY_REPORTS_TO", "p1", "m1", json!({})),
            // m1 -> m1 via sub-relation violates irreflexive on REPORTS_TO
            rel("r2", "DIRECTLY_REPORTS_TO", "m1", "m1", json!({})),
            // p2 -> bot does NOT satisfy class:Person
            rel("r3", "DIRECTLY_REPORTS_TO", "p2", "bot", json!({})),
        ];
        let v = validate_graph(&s, SchemaMode::Strict, &ents, &rels);
        assert!(
            v.iter()
                .any(|x| x.code == "CONSTRAINT_IRREFLEXIVE" && x.item_id == "r2"),
            "{v:#?}"
        );
        assert!(
            v.iter()
                .any(|x| x.code == "CONSTRAINT_RELATION_COUNT" && x.item_id == "p2"),
            "{v:#?}"
        );
        assert!(
            !v.iter()
                .any(|x| x.code == "CONSTRAINT_RELATION_COUNT" && x.item_id == "p1"),
            "p1 should satisfy relation_count via sub-relation to Manager: {v:#?}"
        );
    }

    #[test]
    fn subrelation_inherits_ancestor_endpoints_and_parent_constraints() {
        let s: OntologySchema = serde_json::from_value(json!({
            "entity_types": [
                {"name": "Person"},
                {"name": "Manager", "subclass_of": "Person"},
                {"name": "Company"}
            ],
            "relation_types": [
                {
                    "name": "REPORTS_TO",
                    "source": "Person",
                    "target": "Manager",
                    "properties": {
                        "ref_id": {"type": "string"},
                        "level": {"type": "string"},
                        "weight": {"type": "number"},
                        "code": {"type": "string"},
                        "note": {"type": "string", "required": true}
                    }
                },
                {
                    "name": "DIRECTLY_REPORTS_TO",
                    "source": "*",
                    "target": "*",
                    "subclass_of": "REPORTS_TO"
                }
            ],
            "constraints": [
                {"kind": "unique", "target": "REPORTS_TO.ref_id"},
                {"kind": "required", "target": "REPORTS_TO.code"},
                {"kind": "enum", "target": "REPORTS_TO.level", "params": {"values": ["direct", "dotted"]}},
                {"kind": "range", "target": "REPORTS_TO.weight", "params": {"min": 1, "max": 10}},
                {"kind": "pattern", "target": "REPORTS_TO.code", "params": {"pattern": "^REP-\\d+$"}}
            ]
        }))
        .unwrap();
        s.validate().unwrap();

        let ents = vec![
            ent("p1", "Person", json!({"name": "Alice"})),
            ent("m1", "Manager", json!({"name": "Bob"})),
            ent("c1", "Company", json!({"name": "Acme"})),
        ];
        let rels = vec![
            // Valid sub-relation
            rel(
                "r1",
                "DIRECTLY_REPORTS_TO",
                "p1",
                "m1",
                json!({"ref_id": "R-1", "level": "direct", "weight": 5, "code": "REP-1", "note": "ok"}),
            ),
            // Violates ancestor target (Company is not Manager), unique ref_id, enum, range, pattern, required note
            rel(
                "r2",
                "DIRECTLY_REPORTS_TO",
                "p1",
                "c1",
                json!({"ref_id": "r-1", "level": "indirect", "weight": 20, "code": "BAD"}),
            ),
            // Violates ancestor source (Company is not Person) and required code constraint
            rel(
                "r3",
                "DIRECTLY_REPORTS_TO",
                "c1",
                "m1",
                json!({"note": "ok"}),
            ),
        ];
        let v = validate_graph(&s, SchemaMode::Strict, &ents, &rels);
        assert!(
            v.iter()
                .any(|x| x.code == "INVALID_RELATION_TARGET" && x.item_id == "r2"),
            "{v:#?}"
        );
        assert!(
            v.iter()
                .any(|x| x.code == "INVALID_RELATION_SOURCE" && x.item_id == "r3"),
            "{v:#?}"
        );
        assert!(
            v.iter()
                .any(|x| x.code == "MISSING_REQUIRED_PROPERTY" && x.item_id == "r2"),
            "{v:#?}"
        );
        assert!(
            v.iter()
                .any(|x| x.code == "CONSTRAINT_UNIQUE" && x.item_id == "r2"),
            "{v:#?}"
        );
        assert!(
            v.iter()
                .any(|x| x.code == "CONSTRAINT_ENUM" && x.item_id == "r2"),
            "{v:#?}"
        );
        assert!(
            v.iter()
                .any(|x| x.code == "CONSTRAINT_RANGE" && x.item_id == "r2"),
            "{v:#?}"
        );
        assert!(
            v.iter()
                .any(|x| x.code == "CONSTRAINT_PATTERN" && x.item_id == "r2"),
            "{v:#?}"
        );
        assert!(
            v.iter()
                .any(|x| x.code == "CONSTRAINT_REQUIRED" && x.item_id == "r3"),
            "{v:#?}"
        );
    }

    #[test]
    fn check_cardinality_temporal_overlap_and_non_overlap() {
        let s: OntologySchema = serde_json::from_value(json!({
            "entity_types": [{"name": "Person"}, {"name": "Company"}],
            "relation_types": [
                {"name": "CEO_OF", "source": "Person", "target": "Company", "cardinality": "one_to_one"}
            ]
        }))
        .unwrap();
        let ents = vec![
            ent("p1", "Person", json!({"name": "Alice"})),
            ent("p2", "Person", json!({"name": "Bob"})),
            ent("c1", "Company", json!({"name": "Acme"})),
        ];

        // Non-overlapping intervals (including fullwidth, '/', '.', single-digit month/day) -> OK
        let non_overlap = vec![
            rel(
                "r1",
                "CEO_OF",
                "p1",
                "c1",
                json!({"valid_from": "２０２３／１／１", "valid_until": "２０２４．１．１"}),
            ),
            rel(
                "r2",
                "CEO_OF",
                "p2",
                "c1",
                json!({"valid_from": "2024/1/1", "valid_until": "2024.12.31"}),
            ),
        ];
        assert!(
            validate_graph(&s, SchemaMode::Strict, &ents, &non_overlap).is_empty(),
            "boundary-touching intervals should not conflict"
        );

        // Overlapping bounded intervals (with fullwidth & slash/dot separators) -> conflict
        let overlap_bounded = vec![
            rel(
                "r1",
                "CEO_OF",
                "p1",
                "c1",
                json!({"valid_from": "２０２４／１／１", "valid_until": "2024.6.30"}),
            ),
            rel(
                "r2",
                "CEO_OF",
                "p2",
                "c1",
                json!({"valid_from": "2024/3/1", "valid_until": "2024-09-01"}),
            ),
        ];
        let v1 = validate_graph(&s, SchemaMode::Strict, &ents, &overlap_bounded);
        assert_eq!(codes(&v1), vec!["CARDINALITY_VIOLATION"], "{v1:#?}");

        // Bounded past interval overlapping an open-ended interval with valid_from -> conflict
        let overlap_open = vec![
            rel(
                "r1",
                "CEO_OF",
                "p1",
                "c1",
                json!({"valid_from": "2023-01-01", "valid_until": "2024-06-01"}),
            ),
            rel(
                "r2",
                "CEO_OF",
                "p2",
                "c1",
                json!({"valid_from": "2024-01-01"}),
            ),
        ];
        let v2 = validate_graph(&s, SchemaMode::Strict, &ents, &overlap_open);
        assert_eq!(codes(&v2), vec!["CARDINALITY_VIOLATION"], "{v2:#?}");
    }

    fn kin_schema() -> OntologySchema {
        serde_json::from_value(json!({
            "entity_types": [{"name": "Person"}],
            "relation_types": [
                {"name": "HAS_PARENT", "source": "Person", "target": "Person", "disjoint_with": ["HAS_SPOUSE"]},
                {"name": "HAS_MOTHER", "source": "Person", "target": "Person", "subclass_of": "HAS_PARENT"},
                {"name": "HAS_SPOUSE", "source": "Person", "target": "Person"},
                {"name": "HAS_WIFE", "source": "Person", "target": "Person", "subclass_of": "HAS_SPOUSE"},
                {"name": "HAS_BROTHER", "source": "Person", "target": "Person"},
                {"name": "HAS_UNCLE", "source": "Person", "target": "Person", "disjoint_with": ["HAS_FATHER_IN_LAW"]},
                {"name": "HAS_FATHER_IN_LAW", "source": "Person", "target": "Person"},
                {"name": "HAS_ANCESTOR", "source": "Person", "target": "Person"}
            ],
            "constraints": [
                {"kind": "asymmetric", "target": "HAS_PARENT"},
                {"kind": "irreflexive", "target": "HAS_UNCLE"},
                {"kind": "asymmetric", "target": "HAS_ANCESTOR"},
                {"kind": "property_chain", "target": "HAS_UNCLE", "params": {"chain": ["HAS_PARENT", "HAS_BROTHER"]}},
                {"kind": "property_chain", "target": "HAS_ANCESTOR", "params": {"chain": ["HAS_PARENT", "HAS_PARENT"]}}
            ]
        }))
        .unwrap()
    }

    fn people() -> Vec<Entity> {
        ["a", "b", "c", "d"]
            .iter()
            .map(|id| ent(id, "Person", json!({"name": id})))
            .collect()
    }

    fn check(rels: &[Relation]) -> Vec<ValidationViolation> {
        let s = kin_schema();
        s.validate().unwrap();
        validate_graph(&s, SchemaMode::Strict, &people(), rels)
    }

    #[test]
    fn disjoint_relations_on_the_same_ends_conflict_directly_and_inherited() {
        let v = check(&[
            rel("r1", "HAS_PARENT", "a", "b", json!({})),
            rel("r2", "HAS_SPOUSE", "a", "b", json!({})),
        ]);
        assert_eq!(codes(&v), ["DISJOINT_RELATION_CONFLICT"], "{v:#?}");
        assert_eq!(v[0].item_id, "r2");
        // Inherited through `subclass_of` on both sides.
        let v = check(&[
            rel("r1", "HAS_MOTHER", "a", "b", json!({})),
            rel("r2", "HAS_WIFE", "a", "b", json!({})),
        ]);
        assert_eq!(codes(&v), ["DISJOINT_RELATION_CONFLICT"], "{v:#?}");
        // Other ends, or times that do not overlap: no conflict.
        assert!(check(&[
            rel("r1", "HAS_PARENT", "a", "b", json!({})),
            rel("r2", "HAS_SPOUSE", "a", "c", json!({})),
        ])
        .is_empty());
        assert!(check(&[
            rel("r1", "HAS_PARENT", "a", "b", json!({"valid_until": "2001"})),
            rel("r2", "HAS_SPOUSE", "a", "b", json!({"valid_from": "2002"})),
        ])
        .is_empty());
    }

    #[test]
    fn asymmetric_flags_loops_and_reverse_pairs_but_not_past_ones() {
        let v = check(&[rel("r1", "HAS_MOTHER", "a", "a", json!({}))]);
        assert_eq!(codes(&v), ["CONSTRAINT_ASYMMETRIC"], "{v:#?}");
        let v = check(&[
            rel("r1", "HAS_PARENT", "a", "b", json!({})),
            rel("r2", "HAS_MOTHER", "b", "a", json!({})),
        ]);
        let asym: Vec<&ValidationViolation> = v
            .iter()
            .filter(|x| x.code == "CONSTRAINT_ASYMMETRIC")
            .collect();
        assert_eq!(asym.len(), 1, "{v:#?}");
        assert_eq!(asym[0].item_id, "r2");
        assert!(check(&[
            rel(
                "r1",
                "HAS_PARENT",
                "a",
                "b",
                json!({"valid_from": "1990", "valid_until": "2000"})
            ),
            rel("r2", "HAS_PARENT", "b", "a", json!({"valid_from": "2001"})),
        ])
        .is_empty());
        // `find_asymmetric_pairs` gives the same pair the L4 path holds.
        let rels = [
            rel("r1", "HAS_PARENT", "a", "b", json!({})),
            rel("r2", "HAS_PARENT", "b", "a", json!({})),
        ];
        assert_eq!(find_asymmetric_pairs(&kin_schema(), &rels), [(0, 1)]);
    }

    #[test]
    fn property_chain_checks_implied_edges_without_adding_them() {
        // a -parent-> b -brother-> c: HAS_UNCLE(a, c) is implied, and nothing breaks.
        let clean = [
            rel("r1", "HAS_PARENT", "a", "b", json!({})),
            rel("r2", "HAS_BROTHER", "b", "c", json!({})),
        ];
        assert!(check(&clean).is_empty());
        let implied = chain_implied_pairs(&kin_schema(), &["HAS_PARENT", "HAS_BROTHER"], &clean);
        assert_eq!(
            implied.keys().cloned().collect::<Vec<_>>(),
            [("a".to_string(), "c".to_string())]
        );

        // Chain + disjoint: HAS_FATHER_IN_LAW(a, c) next to the implied HAS_UNCLE(a, c).
        let v = check(&[
            rel("r1", "HAS_PARENT", "a", "b", json!({})),
            rel("r2", "HAS_BROTHER", "b", "c", json!({})),
            rel("r3", "HAS_FATHER_IN_LAW", "a", "c", json!({})),
        ]);
        assert_eq!(codes(&v), ["DISJOINT_RELATION_CONFLICT"], "{v:#?}");
        assert_eq!(v[0].item_id, "r3");
        assert!(v[0]
            .message
            .contains("HAS_PARENT(a -> b) ∘ HAS_BROTHER(b -> c)"));

        // Chain + irreflexive: the implied HAS_UNCLE loops on a.
        let v = check(&[
            rel("r1", "HAS_PARENT", "a", "b", json!({})),
            rel("r2", "HAS_BROTHER", "b", "a", json!({})),
        ]);
        assert_eq!(codes(&v), ["CONSTRAINT_PROPERTY_CHAIN"], "{v:#?}");
        assert!(v[0].message.contains("irreflexive"));

        // Chain + asymmetric: the implied HAS_ANCESTOR(a, c) against an explicit (c, a).
        let v = check(&[
            rel("r1", "HAS_PARENT", "a", "b", json!({})),
            rel("r2", "HAS_PARENT", "b", "c", json!({})),
            rel("r3", "HAS_ANCESTOR", "c", "a", json!({})),
        ]);
        assert_eq!(codes(&v), ["CONSTRAINT_PROPERTY_CHAIN"], "{v:#?}");
        assert_eq!(v[0].item_id, "r3");

        // Chain + asymmetric: two implied edges in opposite directions.
        let v = check(&[
            rel("r1", "HAS_PARENT", "a", "b", json!({})),
            rel("r2", "HAS_PARENT", "b", "c", json!({})),
            rel("r3", "HAS_PARENT", "c", "d", json!({})),
            rel("r4", "HAS_PARENT", "d", "a", json!({})),
        ]);
        assert!(
            v.iter().any(|x| x.code == "CONSTRAINT_PROPERTY_CHAIN"),
            "{v:#?}"
        );

        // A step whose time does not overlap the next breaks the chain.
        assert!(check(&[
            rel("r1", "HAS_PARENT", "a", "b", json!({"valid_until": "2000"})),
            rel("r2", "HAS_BROTHER", "b", "a", json!({"valid_from": "2001"})),
        ])
        .is_empty());
    }

    fn retire<T: serde::Serialize + serde::de::DeserializeOwned>(x: T, status: &str) -> T {
        let mut v = serde_json::to_value(x).unwrap();
        v["status"] = json!(status);
        serde_json::from_value(v).unwrap()
    }

    /// MOL-116: a superseded or retracted fact, and a relation whose end is one, is left
    /// out of the logic checks; the same facts without `status` still break the rules.
    #[test]
    fn retired_facts_and_relations_ending_at_them_are_left_out_like_mol() {
        // (a) The corrected HAS_PARENT(b, a) replaces the superseded HAS_PARENT(a, b).
        let wrong = rel("r1", "HAS_PARENT", "a", "b", json!({}));
        let right = rel("r2", "HAS_PARENT", "b", "a", json!({}));
        // Without status: the reverse pair, and HAS_PARENT ∘ HAS_PARENT ⊑ HAS_ANCESTOR loops.
        assert_eq!(
            codes(&check(&[wrong.clone(), right.clone()])),
            [
                "CONSTRAINT_ASYMMETRIC",
                "CONSTRAINT_PROPERTY_CHAIN",
                "CONSTRAINT_PROPERTY_CHAIN"
            ]
        );
        let v = check(&[retire(wrong, "superseded"), right]);
        assert!(v.is_empty(), "{v:#?}");

        // (c) A superseded HAS_SPOUSE next to the current HAS_PARENT on the same ends.
        let spouse = rel("r1", "HAS_SPOUSE", "a", "b", json!({}));
        let parent = rel("r2", "HAS_PARENT", "a", "b", json!({}));
        assert_eq!(
            codes(&check(&[spouse.clone(), parent.clone()])),
            ["DISJOINT_RELATION_CONFLICT"]
        );
        let v = check(&[retire(spouse, "superseded"), parent]);
        assert!(v.is_empty(), "{v:#?}");

        // Irreflexive: a retracted HAS_UNCLE loop.
        let lp = rel("r1", "HAS_UNCLE", "a", "a", json!({}));
        assert_eq!(
            codes(&check(std::slice::from_ref(&lp))),
            ["CONSTRAINT_IRREFLEXIVE"]
        );
        assert!(check(&[retire(lp, "retracted")]).is_empty());

        // Property chain: HAS_PARENT ∘ HAS_BROTHER loops on a, through a superseded
        // step or through a retracted middle entity.
        let p = rel("r1", "HAS_PARENT", "a", "b", json!({}));
        let b = rel("r2", "HAS_BROTHER", "b", "a", json!({}));
        assert_eq!(
            codes(&check(&[p.clone(), b.clone()])),
            ["CONSTRAINT_PROPERTY_CHAIN"]
        );
        assert!(check(&[p.clone(), retire(b.clone(), "superseded")]).is_empty());
        let s = kin_schema();
        let mut ents = people();
        ents[1] = retire(ents[1].clone(), "retracted");
        let v = validate_graph(&s, SchemaMode::Strict, &ents, &[p, b]);
        assert!(v.is_empty(), "{v:#?}");
    }

    /// (b) A `many_to_one` edge to a retracted customer no longer takes the order's slot.
    #[test]
    fn cardinality_leaves_out_relations_ending_at_a_retired_entity() {
        let s: OntologySchema = serde_json::from_value(json!({
            "entity_types": [{"name": "Order"}, {"name": "Customer"}],
            "relation_types": [
                {"name": "PLACED_BY", "source": "Order", "target": "Customer", "cardinality": "many_to_one"}
            ]
        }))
        .unwrap();
        let o = ent("o1", "Order", json!({"name": "A-17"}));
        let ann = ent("c1", "Customer", json!({"name": "Ann Park"}));
        let ben = ent("c2", "Customer", json!({"name": "Ben Cho"}));
        let rels = [
            rel("r1", "PLACED_BY", "o1", "c1", json!({})),
            rel("r2", "PLACED_BY", "o1", "c2", json!({})),
        ];
        let v = validate_graph(
            &s,
            SchemaMode::Strict,
            &[o.clone(), ann.clone(), ben.clone()],
            &rels,
        );
        assert_eq!(codes(&v), ["CARDINALITY_VIOLATION"], "{v:#?}");
        let v = validate_graph(
            &s,
            SchemaMode::Strict,
            &[o, retire(ann, "retracted"), ben],
            &rels,
        );
        assert!(v.is_empty(), "{v:#?}");
    }

    /// A retracted entity named by two `different_from` members is not checked.
    #[test]
    fn different_from_leaves_out_retired_entities() {
        let s: OntologySchema = serde_json::from_value(json!({
            "entity_types": [{"name": "Person"}],
            "constraints": [{"kind": "different_from", "target": "Person", "params": {"members": ["Bob", "Robert"]}}]
        }))
        .unwrap();
        let e: Entity = serde_json::from_value(json!({
            "id": "p1", "type": "Person", "properties": {"name": "Bob"}, "aliases": ["Robert"]
        }))
        .unwrap();
        let v = validate_graph(&s, SchemaMode::Strict, std::slice::from_ref(&e), &[]);
        assert_eq!(codes(&v), ["CONSTRAINT_DIFFERENT_FROM"], "{v:#?}");
        let v = validate_graph(&s, SchemaMode::Strict, &[retire(e, "retracted")], &[]);
        assert!(v.is_empty(), "{v:#?}");
    }
}
