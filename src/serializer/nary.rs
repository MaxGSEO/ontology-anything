//! N-ary relation facts in formats with no relation of more than two ends.
//!
//! Only `property_graph` (1.4) keeps a fact's `roles`. Every other output (JSON-LD,
//! Turtle, `auto_ontology_mcp`, `neo4j_csv`, GraphML, Mermaid) gets each n-ary relation
//! reified the way Meta Ontology Lean reads one (MOL-120): the relation type becomes an
//! entity type with the relation's properties, each role a relation from it to the
//! role's type (`many_to_one`, or `many_to_many` for a multivalued role, with the role's
//! counts as a `relation_count` rule), and each fact a node with one edge per role
//! entity. Nothing is dropped, and `meta.warnings` says what was rewritten.

use std::collections::HashSet;

use serde_json::json;

use crate::ir::{Entity, OntologyIR, Relation};
use crate::schema::turtle::upper_snake;
use crate::schema::{EntityTypeDef, OutputFormat, RelationTypeDef, SchemaConstraint};

/// `PRESCRIBED_TO` -> `PrescribedTo`; a name with a lower-case letter stays.
fn class_name(rel: &str) -> String {
    if rel.chars().any(char::is_lowercase) {
        return rel.to_string();
    }
    rel.split('_')
        .filter(|w| !w.is_empty())
        .map(|w| {
            let mut c = w.chars();
            let first = c.next().map(|f| f.to_ascii_uppercase());
            first
                .into_iter()
                .chain(c.flat_map(char::to_lowercase))
                .collect::<String>()
        })
        .collect()
}

/// How one n-ary relation type is written: its node type and a relation per role.
struct Plan {
    relation: String,
    node_type: String,
    role_relations: Vec<(String, String)>,
}

/// Rewrites the n-ary relation types of `ir.schema` and their facts as reified nodes.
/// Returns the number of facts rewritten. Nothing happens without an n-ary type.
pub fn reify(ir: &mut OntologyIR, format: OutputFormat) -> usize {
    if !ir
        .schema
        .relation_types
        .iter()
        .any(RelationTypeDef::is_nary)
    {
        return 0;
    }
    let mut entity_names: HashSet<String> = ir
        .schema
        .entity_types
        .iter()
        .map(|e| e.name.clone())
        .collect();
    let mut relation_names: HashSet<String> = ir
        .schema
        .relation_types
        .iter()
        .map(|r| r.name.clone())
        .collect();
    let nary: Vec<RelationTypeDef> = ir
        .schema
        .relation_types
        .iter()
        .filter(|r| r.is_nary())
        .cloned()
        .collect();
    let gone: HashSet<String> = nary.iter().map(|r| r.name.clone()).collect();
    ir.schema.relation_types.retain(|r| !gone.contains(&r.name));
    // Rules about the relation itself have no relation to hold them now.
    let before = ir.schema.constraints.len();
    ir.schema.constraints.retain(|c| {
        !gone.contains(&c.target)
            && !c
                .params
                .get("relation")
                .and_then(|v| v.as_str())
                .is_some_and(|r| gone.contains(r))
    });
    let dropped_rules = before - ir.schema.constraints.len();
    let mut plans: Vec<Plan> = Vec::with_capacity(nary.len());
    for rt in &nary {
        let mut node_type = class_name(&rt.name);
        if !entity_names.insert(node_type.clone()) {
            node_type = format!("{node_type}Fact");
            entity_names.insert(node_type.clone());
        }
        ir.schema.entity_types.push(EntityTypeDef {
            name: node_type.clone(),
            description: rt.description.clone(),
            properties: rt.properties.clone(),
            keys: Vec::new(),
            synonyms: Vec::new(),
            related_synonyms: Vec::new(),
            broad_synonyms: Vec::new(),
            narrow_synonyms: Vec::new(),
            label: rt.label.clone(),
            iri: None,
            iri_source: None,
            same_as: Vec::new(),
            subclass_of: None,
            disjoint_with: Vec::new(),
            partition_key: Vec::new(),
            implied_name: false,
        });
        let mut role_relations = Vec::with_capacity(rt.roles.len());
        for role in &rt.roles {
            let mut name = upper_snake(&role.name);
            if relation_names.contains(&name) {
                name = format!("{}_{name}", upper_snake(&rt.name));
            }
            relation_names.insert(name.clone());
            ir.schema.relation_types.push(RelationTypeDef {
                aliases: Vec::new(),
                name: name.clone(),
                description: Some(format!("The {} of a {}.", role.name, rt.name)),
                source: node_type.clone(),
                target: role.role_type.clone(),
                roles: Vec::new(),
                properties: Default::default(),
                cardinality: Some(
                    if role.multivalued {
                        "many_to_many"
                    } else {
                        "many_to_one"
                    }
                    .into(),
                ),
                label: None,
                iri: None,
                iri_source: None,
                same_as: Vec::new(),
                subclass_of: None,
                disjoint_with: Vec::new(),
                key_columns: Vec::new(),
                key_name: None,
                separator: None,
            });
            let min = role.min.or(role.required.then_some(1));
            if min.is_some() || role.max.is_some() {
                let mut params = json!({ "relation": name });
                if let Some(m) = min {
                    params["min"] = json!(m);
                }
                if let Some(m) = role.max {
                    params["max"] = json!(m);
                }
                ir.schema.constraints.push(SchemaConstraint {
                    kind: "relation_count".into(),
                    target: node_type.clone(),
                    params,
                });
            }
            role_relations.push((role.name.clone(), name));
        }
        plans.push(Plan {
            relation: rt.name.clone(),
            node_type,
            role_relations,
        });
    }
    let mut facts = 0usize;
    let mut kept = Vec::with_capacity(ir.relations.len());
    for r in std::mem::take(&mut ir.relations) {
        let Some(plan) = plans.iter().find(|p| p.relation == r.relation_type) else {
            kept.push(r);
            continue;
        };
        facts += 1;
        // A fact read with no roles (a model's binary reading) keeps its two ends.
        let roles = if r.roles.is_empty() {
            let mut m = std::collections::BTreeMap::new();
            let names: Vec<&String> = plan.role_relations.iter().map(|(n, _)| n).collect();
            if let [a, b, ..] = names.as_slice() {
                m.insert((*a).clone(), vec![r.source_id.clone()]);
                m.insert((*b).clone(), vec![r.target_id.clone()]);
            }
            m
        } else {
            r.roles.clone()
        };
        for (role, rel_name) in &plan.role_relations {
            for (i, id) in roles.get(role).into_iter().flatten().enumerate() {
                kept.push(Relation {
                    id: format!("{}_{}_{}", r.id, role, i + 1),
                    relation_type: rel_name.clone(),
                    source_id: r.id.clone(),
                    target_id: id.clone(),
                    roles: Default::default(),
                    properties: Default::default(),
                    provenance: r.provenance.clone(),
                    confidence: r.confidence,
                    lineage: r.lineage.clone(),
                    status: r.status,
                    retracted_reason: r.retracted_reason.clone(),
                });
            }
        }
        ir.entities.push(Entity {
            typed_by_source: false,
            id: r.id,
            entity_type: plan.node_type.clone(),
            properties: r.properties,
            aliases: Vec::new(),
            provenance: r.provenance,
            confidence: r.confidence,
            lineage: r.lineage,
            status: r.status,
            retracted_reason: r.retracted_reason,
        });
    }
    ir.relations = kept;
    let types: Vec<String> = plans
        .iter()
        .map(|p| {
            if p.relation == p.node_type {
                p.relation.clone()
            } else {
                format!("{} (node type {})", p.relation, p.node_type)
            }
        })
        .collect();
    let mut w = format!(
        "{} has no relation with more than two ends: n-ary relation type{} {} written as a node with one relation per role ({facts} fact{}); property_graph keeps them as `roles`",
        format.as_str(),
        if plans.len() == 1 { "" } else { "s" },
        types.join(", "),
        if facts == 1 { "" } else { "s" },
    );
    if dropped_rules > 0 {
        w.push_str(&format!(
            "; {dropped_rules} rule{} on the relation itself not written",
            if dropped_rules == 1 { "" } else { "s" }
        ));
    }
    ir.meta.warnings.push(w);
    tracing::info!(
        format = format.as_str(),
        relation_types = plans.len(),
        facts,
        dropped_rules,
        "n-ary relations reified for a format without roles"
    );
    facts
}

#[cfg(test)]
mod tests {
    use super::class_name;

    #[test]
    fn upper_snake_relations_become_class_names() {
        assert_eq!(class_name("PRESCRIBED_TO"), "PrescribedTo");
        assert_eq!(class_name("Prescription"), "Prescription");
    }
}
