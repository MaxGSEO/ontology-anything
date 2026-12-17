//! Known entities: the caller's canonical names, keys and aliases, applied to a result
//! after any strategy ran. Stateless: the list comes with each request.

use std::collections::{HashMap, HashSet};
use tracing::{debug, info};
use unicode_normalization::UnicodeNormalization;

use super::{entity_identity, stable_entity_id, stable_relation_id, Entity, OntologyIR};
use crate::schema::KnownEntity;

/// The form names are compared in: Unicode NFKC, lowercase, punctuation and symbols
/// dropped, whitespace collapsed. `"ACME  Corp."` and `"Acme Corp"` compare equal.
pub fn normalize_name(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut gap = false;
    for c in s.nfkc().flat_map(char::to_lowercase) {
        if c.is_alphanumeric() {
            if gap && !out.is_empty() {
                out.push(' ');
            }
            gap = false;
            out.push(c);
        } else if c.is_whitespace() || c == '-' || c == '_' || c == '/' {
            gap = true;
        }
        // Other punctuation (`.`, `,`, `'`, `&`...) is dropped without a gap.
    }
    out
}

fn type_matches(ir: &OntologyIR, entity_type: &str, known_type: &str) -> bool {
    entity_type == known_type
        || entity_type.eq_ignore_ascii_case(known_type)
        || ir.schema.is_a(entity_type, known_type)
}

/// The property that holds an entity's display name (`name`, `title` or `label`).
fn name_key(e: &Entity) -> &'static str {
    for k in ["name", "title", "label"] {
        if e.properties
            .get(k)
            .and_then(|v| v.as_str())
            .is_some_and(|s| !s.trim().is_empty())
        {
            return k;
        }
    }
    "name"
}

/// Adds the name of each retired item whose successor has another name to the index as
/// a form of the successor's current known entity (same type, and the successor's name or
/// keys). A name a current entity of that type already uses keeps pointing there. Returns
/// how many names were added.
fn alias_retired_names(known: &[KnownEntity], index: &mut HashMap<String, Vec<usize>>) -> usize {
    let mut added = 0usize;
    for k in known.iter().filter(|k| !k.is_current()) {
        let Some(next) = &k.superseded_by else {
            continue;
        };
        let old = normalize_name(&k.name);
        let new = normalize_name(&next.name);
        if old.is_empty() || old == new {
            continue;
        }
        let Some(c) = known.iter().position(|cur| {
            cur.is_current()
                && cur.entity_type == k.entity_type
                && (normalize_name(&cur.name) == new
                    || (!next.keys.is_empty() && cur.keys == next.keys))
        }) else {
            debug!(name = %k.name, successor = %next.name, "retired known entity: successor not listed");
            continue;
        };
        let slot = index.entry(old).or_default();
        if slot
            .iter()
            .any(|&i| known[i].entity_type == known[c].entity_type)
        {
            continue;
        }
        slot.push(c);
        added += 1;
        debug!(name = %k.name, successor = %known[c].name, "retired known entity mapped to its successor");
    }
    added
}

/// Rewrites entities that match a known one: the known name, its key values and the
/// id they derive ([`stable_entity_id`]); the surface form stays as an alias. Entities
/// that end up with one id are merged and relation ends follow. Returns how many
/// extracted entities matched.
///
/// Retired items (auto-ontology-mcp's `retired_entities`, with a `status`) are never
/// matched themselves: a retired name that differs from its successor's becomes an alias
/// of the successor's known entity, and the rest are only counted. A warning in
/// `meta.warnings` gives both counts.
pub fn apply_known_entities(ir: &mut OntologyIR, known: &[KnownEntity]) -> usize {
    if known.is_empty() {
        return 0;
    }
    let mut index: HashMap<String, Vec<usize>> = HashMap::new();
    for (i, k) in known.iter().enumerate().filter(|(_, k)| k.is_current()) {
        for form in std::iter::once(&k.name)
            .chain(k.aliases.iter())
            .chain(k.canonical_key.iter())
        {
            let n = normalize_name(form);
            if !n.is_empty() {
                let slot = index.entry(n).or_default();
                if !slot.contains(&i) {
                    slot.push(i);
                }
            }
        }
    }
    let retired = known.len() - known.iter().filter(|k| k.is_current()).count();
    if retired > 0 {
        let aliased = alias_retired_names(known, &mut index);
        let msg = format!(
            "known entities: {retired} retired (superseded or retracted) entit{} kept apart from the current ones; {aliased} old name(s) map to their successor as aliases",
            if retired == 1 { "y" } else { "ies" }
        );
        info!(
            retired,
            aliased, "known entities: retired entities kept apart"
        );
        if !ir.meta.warnings.contains(&msg) {
            ir.meta.warnings.push(msg);
        }
    }
    if ir.entities.is_empty() {
        return 0;
    }

    let mut remap: HashMap<String, String> = HashMap::new();
    let mut matched = 0usize;
    let schema = ir.schema.clone();
    for idx in 0..ir.entities.len() {
        let e = &ir.entities[idx];
        let forms: Vec<String> = e
            .display_name()
            .into_iter()
            .chain(e.aliases.iter().cloned())
            .collect();
        let hit = forms.iter().find_map(|f| {
            index.get(&normalize_name(f)).and_then(|cands| {
                cands.iter().copied().find(|&c| {
                    type_matches(ir, &e.entity_type, &known[c].entity_type)
                        || known[c]
                            .member_types
                            .iter()
                            .any(|mt| type_matches(ir, &e.entity_type, mt))
                })
            })
        });
        let Some(c) = hit else {
            continue;
        };
        let k = &known[c];
        let e = &mut ir.entities[idx];
        let surface = e.display_name();
        let nk = name_key(e);
        e.properties
            .insert(nk.to_string(), serde_json::Value::String(k.name.clone()));
        for (pk, pv) in &k.keys {
            e.properties.insert(pk.clone(), pv.clone());
        }
        if k.keys.is_empty() {
            if let Some(ck) = k
                .canonical_key
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                let key_prop = schema
                    .entity_types
                    .iter()
                    .find(|t| t.name == e.entity_type)
                    .and_then(|t| t.keys.iter().find(|k| k.as_str() != "name"))
                    .map(String::as_str)
                    .unwrap_or("key");
                e.properties.insert(
                    key_prop.to_string(),
                    serde_json::Value::String(ck.to_string()),
                );
            }
        }
        if let Some(s) = surface.filter(|s| *s != k.name) {
            if !e.aliases.contains(&s) {
                e.aliases.push(s);
            }
        }
        e.aliases.retain(|a| *a != k.name);
        let new_id = stable_entity_id(&e.entity_type, &entity_identity(&schema, e));
        debug!(from = %e.id, to = %new_id, known = %k.name, "known entity matched");
        if e.id != new_id {
            remap.insert(std::mem::replace(&mut e.id, new_id.clone()), new_id);
        }
        matched += 1;
    }
    if matched == 0 {
        info!(known = known.len(), matched, "known entities applied");
        return 0;
    }

    // Merge entities that now share an id (two surface forms of one known entity).
    let entities_before = ir.entities.len();
    let mut merged: Vec<Entity> = Vec::with_capacity(entities_before);
    let mut pos: HashMap<String, usize> = HashMap::new();
    for e in std::mem::take(&mut ir.entities) {
        match pos.get(&e.id) {
            Some(&i) => {
                let t = &mut merged[i];
                t.provenance.extend(e.provenance);
                t.typed_by_source |= e.typed_by_source;
                for a in e.aliases {
                    if !t.aliases.contains(&a) {
                        t.aliases.push(a);
                    }
                }
                for (pk, pv) in e.properties {
                    t.properties.entry(pk).or_insert(pv);
                }
                t.confidence = match (t.confidence, e.confidence) {
                    (Some(a), Some(b)) => Some(a.max(b)),
                    (a, b) => a.or(b),
                };
            }
            None => {
                pos.insert(e.id.clone(), merged.len());
                merged.push(e);
            }
        }
    }
    ir.entities = merged;

    // Relation ends follow; relations that now coincide become one.
    let mut seen: HashMap<(String, String, String), usize> = HashMap::new();
    let mut rels = Vec::with_capacity(ir.relations.len());
    for mut r in std::mem::take(&mut ir.relations) {
        let mut moved = false;
        if let Some(s) = remap.get(&r.source_id) {
            r.source_id = s.clone();
            moved = true;
        }
        if let Some(t) = remap.get(&r.target_id) {
            r.target_id = t.clone();
            moved = true;
        }
        if moved {
            r.id = stable_relation_id(&r.relation_type, &r.source_id, &r.target_id);
        }
        let key = (
            r.relation_type.clone(),
            r.source_id.clone(),
            r.target_id.clone(),
        );
        match seen.get(&key) {
            Some(&i) => {
                let t: &mut super::Relation = &mut rels[i];
                t.provenance.extend(r.provenance);
                for (pk, pv) in r.properties {
                    t.properties.entry(pk).or_insert(pv);
                }
            }
            None => {
                seen.insert(key, rels.len());
                rels.push(r);
            }
        }
    }
    // Relation ids stay unique.
    let mut ids: HashSet<String> = HashSet::new();
    for r in &mut rels {
        let base = r.id.clone();
        let mut k = 2;
        while !ids.insert(r.id.clone()) {
            r.id = format!("{base}_{k}");
            k += 1;
        }
    }
    ir.relations = rels;
    info!(
        known = known.len(),
        matched,
        entities = ir.entities.len(),
        merged = entities_before - ir.entities.len(),
        "known entities applied"
    );
    matched
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalizes_case_space_punctuation_and_width() {
        assert_eq!(normalize_name("  ACME   Corp. "), "acme corp");
        assert_eq!(normalize_name("Ａｃｍｅ Corp"), "acme corp");
        assert_eq!(normalize_name("Acme-Corp"), "acme corp");
        assert_eq!(normalize_name("O'Brien & Co."), "obrien co");
    }
}
