//! `relation_count` on a finished result, whatever read it: relations above `max` are held
//! as `conflict`, entities below `min` stay and are counted in `meta.warnings`.

use std::collections::{BTreeMap, HashMap};

use serde_json::{json, Value};
use tracing::info;

use crate::ir::{HeldEnds, HeldFact, HeldReason, OntologyIR, Relation};
use crate::schema::{ConstraintKind, OntologySchema, SchemaConstraint, SchemaMode};

pub(crate) const CODE: &str = "CONSTRAINT_RELATION_COUNT";

/// One `relation_count` constraint, read.
pub(crate) struct CountRule<'a> {
    pub ty: &'a str,
    pub relation: &'a str,
    pub incoming: bool,
    pub min: Option<u64>,
    pub max: Option<u64>,
    pub class: Option<&'a str>,
}

impl<'a> CountRule<'a> {
    pub fn of(c: &'a SchemaConstraint) -> Option<Self> {
        if ConstraintKind::parse(&c.kind) != Some(ConstraintKind::RelationCount) {
            return None;
        }
        let text = |k: &str| c.params.get(k).and_then(Value::as_str);
        Some(Self {
            ty: c.split_target().0,
            relation: text("relation")?,
            incoming: text("direction") == Some("in"),
            min: c.params.get("min").and_then(Value::as_u64),
            max: c.params.get("max").and_then(Value::as_u64),
            class: text("class"),
        })
    }

    /// What a violation of the rule says of the entity `id` that has `n` such relations.
    pub fn message(&self, id: &str, n: u64) -> String {
        format!(
            "entity '{id}' of type '{}' has {n} '{}' edges ({}), allowed {}..={}",
            self.ty,
            self.relation,
            if self.incoming { "in" } else { "out" },
            self.min.unwrap_or(0),
            self.max.map_or_else(|| "∞".to_string(), |m| m.to_string())
        )
    }
}

/// Type tests of one schema, each pair of names looked up once: a table has one relation
/// per row and a handful of types.
struct Types<'a> {
    schema: &'a OntologySchema,
    entity: HashMap<(&'a str, &'a str), bool>,
    relation: HashMap<(&'a str, &'a str), bool>,
}

impl<'a> Types<'a> {
    fn new(schema: &'a OntologySchema) -> Self {
        Self {
            schema,
            entity: HashMap::new(),
            relation: HashMap::new(),
        }
    }

    fn is_a(&mut self, ty: &'a str, of: &'a str) -> bool {
        let schema = self.schema;
        *self
            .entity
            .entry((ty, of))
            .or_insert_with(|| schema.is_a(ty, of))
    }

    /// The entity whose relations `rule` counts, when it counts `r`.
    fn counted_end(
        &mut self,
        rule: &CountRule<'a>,
        r: &'a Relation,
        type_of: &HashMap<&'a str, &'a str>,
    ) -> Option<&'a str> {
        let schema = self.schema;
        if !*self
            .relation
            .entry((r.relation_type.as_str(), rule.relation))
            .or_insert_with(|| schema.is_sub_relation(&r.relation_type, rule.relation))
        {
            return None;
        }
        let (end, other) = if rule.incoming {
            (r.target_id.as_str(), r.source_id.as_str())
        } else {
            (r.source_id.as_str(), r.target_id.as_str())
        };
        if !self.is_a(type_of.get(end)?, rule.ty) {
            return None;
        }
        if let Some(class) = rule.class {
            if !self.is_a(type_of.get(other)?, class) {
                return None;
            }
        }
        Some(end)
    }
}

/// How strongly a relation is backed: confidence first, then a verified quote, then the
/// number of sources.
pub(crate) fn rank(r: &Relation) -> (u32, usize) {
    let verified = r.provenance.iter().any(|p| p.verified == Some(true));
    (
        (r.confidence.unwrap_or(0.0) * 1000.0) as u32 + u32::from(verified),
        r.provenance.len(),
    )
}

/// The relations of `candidates` (indexes into `relations`) that exceed a
/// `relation_count.max`, each with the message of the rule it breaks. The best backed
/// relations keep the slots ([`rank`]), the first stated among equals; sub-relations and
/// the rule's `class` count as in `validate_graph`.
pub(crate) fn above_max(
    schema: &OntologySchema,
    type_of: &HashMap<&str, &str>,
    relations: &[Relation],
    mut candidates: Vec<usize>,
) -> BTreeMap<usize, String> {
    let rules: Vec<CountRule> = schema
        .constraints
        .iter()
        .filter_map(CountRule::of)
        .filter(|r| r.max.is_some())
        .collect();
    let mut over = BTreeMap::new();
    if rules.is_empty() {
        return over;
    }
    let mut types = Types::new(schema);
    let mut totals: HashMap<(usize, &str), u64> = HashMap::new();
    let mut slots: HashMap<usize, Vec<(usize, &str)>> = HashMap::new();
    for &i in &candidates {
        for (k, rule) in rules.iter().enumerate() {
            if let Some(end) = types.counted_end(rule, &relations[i], type_of) {
                *totals.entry((k, end)).or_default() += 1;
                slots.entry(i).or_default().push((k, end));
            }
        }
    }
    candidates.sort_by(|&a, &b| {
        rank(&relations[b])
            .cmp(&rank(&relations[a]))
            .then(a.cmp(&b))
    });
    let mut taken: HashMap<(usize, &str), u64> = HashMap::new();
    for i in candidates {
        let Some(keys) = slots.get(&i) else { continue };
        let full = keys.iter().find(|key| {
            taken.get(*key).copied().unwrap_or(0) >= rules[key.0].max.unwrap_or(u64::MAX)
        });
        if let Some(key) = full {
            over.insert(i, rules[key.0].message(key.1, totals[key]));
            continue;
        }
        for key in keys {
            *taken.entry(*key).or_default() += 1;
        }
    }
    over
}

/// The `detail` of a relation held because it is above a `relation_count.max`.
pub(crate) fn held_detail(message: &str) -> Value {
    json!({"code": CODE, "message": message})
}

/// Marks the lines [`settle`] writes about entities below a minimum, so that a result
/// merged from several files replaces the lines of each file with its own.
const BELOW: &str = " relations than the schema's minimum of ";

/// Names written in one line before "and n more".
const NAMED: usize = 5;

/// Applies every `relation_count` of the caller's `schema` to the facts that hold now
/// (superseded and retracted ones are not counted): relations above `max` move to `held`
/// as `conflict`, and each rule with entities below its `min` gets one `meta.warnings`
/// line. Entities never leave: a missing relation is one the source does not state. Runs
/// on the whole result, after statuses are settled, and again on merged results. `auto`
/// mode does not enforce a schema, so nothing is done there.
pub fn settle(ir: &mut OntologyIR, schema: &OntologySchema) {
    if ir.meta.schema_mode == SchemaMode::Auto {
        return;
    }
    let rules: Vec<CountRule> = schema
        .constraints
        .iter()
        .filter_map(CountRule::of)
        .collect();
    if rules.is_empty() {
        return;
    }
    ir.meta.warnings.retain(|w| !w.contains(BELOW));

    let current = |ir: &OntologyIR| -> Vec<usize> {
        let retired: std::collections::HashSet<&str> = ir
            .entities
            .iter()
            .filter(|e| e.status.is_some())
            .map(|e| e.id.as_str())
            .collect();
        (0..ir.relations.len())
            .filter(|&i| {
                let r = &ir.relations[i];
                r.status.is_none()
                    && !retired.contains(r.source_id.as_str())
                    && !retired.contains(r.target_id.as_str())
            })
            .collect()
    };
    let over = {
        let type_of: HashMap<&str, &str> = ir
            .entities
            .iter()
            .map(|e| (e.id.as_str(), e.entity_type.as_str()))
            .collect();
        above_max(schema, &type_of, &ir.relations, current(ir))
    };
    if !over.is_empty() {
        info!(
            relations = over.len(),
            "relations above a relation_count maximum held as conflict"
        );
        let mut i = 0;
        let (entities, held) = (&ir.entities, &mut ir.held);
        ir.relations.retain(|r| {
            let message = over.get(&i);
            i += 1;
            let Some(message) = message else { return true };
            let ends = HeldEnds::of(r, entities);
            let name = |n: &Option<String>, id: &str| n.clone().unwrap_or_else(|| id.to_string());
            held.push(HeldFact {
                kind: "relation".to_string(),
                fact_type: r.relation_type.clone(),
                name: format!(
                    "{} -> {}",
                    name(&ends.source_name, &r.source_id),
                    name(&ends.target_name, &r.target_id)
                ),
                reason: HeldReason::Conflict,
                confidence: r.confidence,
                provenance: r.provenance.first().cloned(),
                detail: Some(held_detail(message)),
                ends,
            });
            false
        });
    }

    let mut lines: Vec<String> = Vec::new();
    {
        let type_of: HashMap<&str, &str> = ir
            .entities
            .iter()
            .map(|e| (e.id.as_str(), e.entity_type.as_str()))
            .collect();
        let live = current(ir);
        let mut types = Types::new(schema);
        for rule in &rules {
            let Some(min) = rule.min.filter(|m| *m > 0) else {
                continue;
            };
            let mut counts: HashMap<&str, u64> = HashMap::new();
            for &i in &live {
                if let Some(end) = types.counted_end(rule, &ir.relations[i], &type_of) {
                    *counts.entry(end).or_default() += 1;
                }
            }
            let mut below = 0usize;
            let mut names: Vec<String> = Vec::new();
            for e in ir.entities.iter().filter(|e| e.status.is_none()) {
                if types.is_a(&e.entity_type, rule.ty)
                    && counts.get(e.id.as_str()).copied().unwrap_or(0) < min
                {
                    below += 1;
                    if names.len() < NAMED {
                        names.push(e.display_name().unwrap_or_else(|| e.id.clone()));
                    }
                }
            }
            if below == 0 {
                continue;
            }
            let more = match below - names.len() {
                0 => String::new(),
                n => format!(" and {n} more"),
            };
            let line = format!(
                "{below} {} {} fewer {}{}{}{BELOW}{min}: {}{more}; kept as read",
                rule.ty,
                if below == 1 {
                    "entity has"
                } else {
                    "entities have"
                },
                if rule.incoming { "incoming " } else { "" },
                rule.relation,
                rule.class.map(|c| format!(" ({c})")).unwrap_or_default(),
                names.join(", ")
            );
            info!(
                entity_type = rule.ty,
                relation = rule.relation,
                min,
                below,
                "entities below a relation_count minimum"
            );
            if !lines.contains(&line) {
                lines.push(line);
            }
        }
    }
    ir.meta.warnings.extend(lines);
}
