//! Deterministic graph hygiene for `grounded_v6`: anonymized-initial canonicalization,
//! pronoun Person removal, same-type surface merging (articles, initialisms, repeats),
//! relation re-pointing, self-loop removal and relation de-duplication.
//!
//! Every step only removes, renames to a substring of the source surface, or merges
//! facts that were already verified, so it can never add an unsupported fact.

use std::collections::{HashMap, HashSet};

use serde_json::Value;

use crate::ir::{Entity, HeldFact, HeldReason, OntologyIR, Relation};
use crate::pipeline::grounded_v4::closure::is_pronoun_alias;

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct HygieneReport {
    pub renamed: usize,
    pub merged: usize,
    pub pronouns_held: usize,
    pub self_loops_held: usize,
    pub duplicate_relations: usize,
}

/// Suffixes Korean news writing puts after an anonymized initial (`A 씨`, `K기자`).
const INITIAL_SUFFIXES: [&str; 5] = ["씨", "기자", "군", "양", "모씨"];

/// `A 씨` -> `A`, `K기자` -> `K`, `JY 씨` -> `JY`. Only for one or two capital letters:
/// Hangul names are canonicalized upstream (`canonicalize_person_name`).
pub fn strip_initial_suffix(name: &str) -> Option<String> {
    let t = name.trim();
    for suffix in INITIAL_SUFFIXES {
        if let Some(stem) = t.strip_suffix(suffix) {
            let stem = stem.trim_end();
            let n = stem.chars().count();
            if (1..=2).contains(&n) && stem.chars().all(|c| c.is_ascii_uppercase()) {
                return Some(stem.to_string());
            }
        }
    }
    None
}

const ARTICLES: [&str; 3] = ["the ", "a ", "an "];
const MINOR_WORDS: [&str; 6] = ["of", "the", "and", "for", "de", "&"];

/// Case-folded name without a leading English article or periods: `the U.S.` -> `us`.
fn surface_key(name: &str) -> String {
    let mut s = name.trim().to_lowercase();
    for a in ARTICLES {
        if let Some(rest) = s.strip_prefix(a) {
            if !rest.trim().is_empty() {
                s = rest.trim().to_string();
            }
            break;
        }
    }
    s.chars()
        .filter(|c| *c != '.')
        .collect::<String>()
        .trim()
        .to_string()
}

/// `U.S.` / `USA` / `UK` -> `us` / `usa` / `uk` when the surface is an initialism: 2-5
/// capital letters, optionally dotted.
fn initialism(name: &str) -> Option<String> {
    let t = name.trim();
    let letters: String = t.chars().filter(|c| *c != '.').collect();
    let n = letters.chars().count();
    ((2..=5).contains(&n) && letters.chars().all(|c| c.is_ascii_uppercase()))
        .then(|| letters.to_lowercase())
}

/// Initials of a multi-word name, skipping minor words: `United States of America` ->
/// `usa`, `United Kingdom` -> `uk`. `None` for one-word names.
fn initials_of(name: &str) -> Option<String> {
    let words: Vec<&str> = name
        .split_whitespace()
        .filter(|w| !MINOR_WORDS.contains(&w.to_lowercase().as_str()))
        .collect();
    if words.len() < 2
        || !words
            .iter()
            .all(|w| w.chars().next().is_some_and(char::is_uppercase))
    {
        return None;
    }
    Some(
        words
            .iter()
            .filter_map(|w| w.chars().next())
            .flat_map(char::to_lowercase)
            .collect(),
    )
}

fn name_of(e: &Entity) -> String {
    e.display_name().unwrap_or_default()
}

fn set_name(e: &mut Entity, name: &str) {
    e.properties
        .insert("name".to_string(), Value::String(name.to_string()));
}

/// How good a name is as the merged entity's display name: no leading article, then
/// not an initialism, then longer.
fn name_rank(name: &str) -> (bool, bool, usize) {
    let lower = name.trim().to_lowercase();
    (
        !ARTICLES.iter().any(|a| lower.starts_with(a)),
        initialism(name).is_none(),
        name.chars().count(),
    )
}

struct UnionFind(Vec<usize>);

impl UnionFind {
    fn find(&mut self, x: usize) -> usize {
        let mut r = x;
        while self.0[r] != r {
            r = self.0[r];
        }
        let mut c = x;
        while self.0[c] != r {
            let n = self.0[c];
            self.0[c] = r;
            c = n;
        }
        r
    }
    fn union(&mut self, a: usize, b: usize) -> bool {
        let (ra, rb) = (self.find(a), self.find(b));
        if ra != rb {
            self.0[rb] = ra;
        }
        ra != rb
    }
}

pub fn apply(ir: &mut OntologyIR) -> HygieneReport {
    let mut report = HygieneReport::default();
    let entity_name: HashMap<String, String> = ir
        .entities
        .iter()
        .map(|e| (e.id.clone(), name_of(e)))
        .collect();

    // 1. Anonymized initials.
    for e in ir.entities.iter_mut().filter(|e| e.entity_type == "Person") {
        let name = name_of(e);
        if let Some(stem) = strip_initial_suffix(&name) {
            set_name(e, &stem);
            e.aliases.retain(|a| a != &stem);
            report.renamed += 1;
        }
    }

    // 2. A Person named only by a pronoun is not a named entity.
    let mut dropped: HashSet<String> = HashSet::new();
    let mut held: Vec<HeldFact> = Vec::new();
    ir.entities.retain(|e| {
        let name = name_of(e);
        if e.entity_type == "Person" && is_pronoun_alias(&name) {
            dropped.insert(e.id.clone());
            held.push(HeldFact {
                ends: Default::default(),
                detail: None,
                kind: "entity".into(),
                fact_type: e.entity_type.clone(),
                name,
                reason: HeldReason::InferredOnly,
                confidence: e.confidence,
                provenance: e.provenance.first().cloned(),
            });
            false
        } else {
            true
        }
    });
    report.pronouns_held = held.len();

    // 3. Same-type surface merging.
    let n = ir.entities.len();
    let mut uf = UnionFind((0..n).collect());
    let mut by_key: HashMap<(String, String), usize> = HashMap::new();
    for (i, e) in ir.entities.iter().enumerate() {
        let mut keys = vec![surface_key(&name_of(e))];
        keys.extend(e.aliases.iter().map(|a| surface_key(a)));
        for k in keys.into_iter().filter(|k| !k.is_empty()) {
            match by_key.get(&(e.entity_type.clone(), k.clone())) {
                Some(&j) => {
                    uf.union(j, i);
                }
                None => {
                    by_key.insert((e.entity_type.clone(), k), i);
                }
            }
        }
    }
    // Initialisms join the one same-type multi-word name they abbreviate.
    let mut by_initials: HashMap<(String, String), Vec<usize>> = HashMap::new();
    for (i, e) in ir.entities.iter().enumerate() {
        if let Some(k) = initials_of(&surface_key_case(&name_of(e))) {
            by_initials
                .entry((e.entity_type.clone(), k))
                .or_default()
                .push(i);
        }
    }
    for (i, e) in ir.entities.iter().enumerate() {
        let Some(k) = initialism(&name_of(e)) else {
            continue;
        };
        let Some(cands) = by_initials.get(&(e.entity_type.clone(), k)) else {
            continue;
        };
        let roots: HashSet<usize> = cands.iter().map(|&c| uf.find(c)).collect();
        if roots.len() == 1 {
            uf.union(cands[0], i);
        }
    }

    let mut groups: HashMap<usize, Vec<usize>> = HashMap::new();
    for i in 0..n {
        let r = uf.find(i);
        groups.entry(r).or_default().push(i);
    }
    let mut remap: HashMap<String, String> = HashMap::new();
    let mut keep = vec![true; n];
    let mut order: Vec<&Vec<usize>> = groups.values().filter(|g| g.len() > 1).collect();
    order.sort();
    let merges: Vec<Vec<usize>> = order.into_iter().cloned().collect();
    for g in merges {
        let head = *g
            .iter()
            .max_by_key(|&&i| (name_rank(&name_of(&ir.entities[i])), std::cmp::Reverse(i)))
            .unwrap();
        let head_name = name_of(&ir.entities[head]);
        for &i in g.iter().filter(|&&i| i != head) {
            keep[i] = false;
            report.merged += 1;
            let other = ir.entities[i].clone();
            remap.insert(other.id.clone(), ir.entities[head].id.clone());
            let h = &mut ir.entities[head];
            let mut surfaces = vec![name_of(&other)];
            surfaces.extend(other.aliases);
            for s in surfaces {
                if s != head_name && !h.aliases.contains(&s) {
                    h.aliases.push(s);
                }
            }
            for p in other.provenance {
                if !h.provenance.contains(&p) {
                    h.provenance.push(p);
                }
            }
            for (k, v) in other.properties {
                h.properties.entry(k).or_insert(v);
            }
            h.confidence = match (h.confidence, other.confidence) {
                (Some(a), Some(b)) => Some(a.max(b)),
                (a, b) => a.or(b),
            };
        }
    }
    let mut idx = 0;
    ir.entities.retain(|_| {
        idx += 1;
        keep[idx - 1]
    });

    // 4. Relations: drop the pronoun's, re-point merged ends, hold self-loops, dedupe.
    let mut seen: HashMap<(String, String, String), usize> = HashMap::new();
    let mut out: Vec<Relation> = Vec::with_capacity(ir.relations.len());
    for mut r in std::mem::take(&mut ir.relations) {
        let label = |r: &Relation| {
            format!(
                "{} -> {}",
                entity_name
                    .get(&r.source_id)
                    .map(String::as_str)
                    .unwrap_or_default(),
                entity_name
                    .get(&r.target_id)
                    .map(String::as_str)
                    .unwrap_or_default()
            )
        };
        if dropped.contains(&r.source_id) || dropped.contains(&r.target_id) {
            held.push(HeldFact {
                ends: Default::default(),
                detail: None,
                kind: "relation".into(),
                fact_type: r.relation_type.clone(),
                name: label(&r),
                reason: HeldReason::InferredOnly,
                confidence: r.confidence,
                provenance: r.provenance.first().cloned(),
            });
            continue;
        }
        if let Some(s) = remap.get(&r.source_id) {
            r.source_id = s.clone();
        }
        if let Some(t) = remap.get(&r.target_id) {
            r.target_id = t.clone();
        }
        if r.source_id == r.target_id {
            report.self_loops_held += 1;
            held.push(HeldFact {
                ends: Default::default(),
                detail: None,
                kind: "relation".into(),
                fact_type: r.relation_type.clone(),
                name: label(&r),
                reason: HeldReason::TypeConflict,
                confidence: r.confidence,
                provenance: r.provenance.first().cloned(),
            });
            continue;
        }
        let key = (
            r.relation_type.clone(),
            r.source_id.clone(),
            r.target_id.clone(),
        );
        if let Some(&k) = seen.get(&key) {
            report.duplicate_relations += 1;
            let kept: &mut Relation = &mut out[k];
            for p in r.provenance {
                if !kept.provenance.contains(&p) {
                    kept.provenance.push(p);
                }
            }
            kept.confidence = match (kept.confidence, r.confidence) {
                (Some(a), Some(b)) => Some(a.max(b)),
                (a, b) => a.or(b),
            };
            continue;
        }
        seen.insert(key, out.len());
        out.push(r);
    }
    ir.relations = out;
    ir.held.extend(held);
    report
}

/// The name with its leading article removed, case kept (for initials).
fn surface_key_case(name: &str) -> String {
    let t = name.trim();
    let lower = t.to_lowercase();
    for a in ARTICLES {
        if lower.starts_with(a) && t.len() > a.len() {
            return t[a.len()..].trim().to_string();
        }
    }
    t.to_string()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::Provenance;
    use std::collections::BTreeMap;

    fn ent(id: &str, ty: &str, name: &str) -> Entity {
        let mut properties = BTreeMap::new();
        properties.insert("name".into(), Value::String(name.into()));
        Entity {
            typed_by_source: false,
            lineage: Default::default(),
            status: None,
            retracted_reason: None,
            id: id.into(),
            entity_type: ty.into(),
            properties,
            aliases: vec![],
            provenance: vec![],
            confidence: Some(0.9),
        }
    }

    fn rel(id: &str, ty: &str, s: &str, t: &str) -> Relation {
        Relation {
            roles: Default::default(),
            lineage: Default::default(),
            status: None,
            retracted_reason: None,
            id: id.into(),
            relation_type: ty.into(),
            source_id: s.into(),
            target_id: t.into(),
            properties: BTreeMap::new(),
            provenance: Vec::<Provenance>::new(),
            confidence: Some(0.9),
        }
    }

    fn ir(entities: Vec<Entity>, relations: Vec<Relation>) -> OntologyIR {
        OntologyIR {
            meta: crate::ir::ExtractionMeta {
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
                partial: false,
                warnings: Vec::new(),
                input_modality: crate::ir::Modality::Text,
                schema_mode: crate::schema::SchemaMode::Strict,
                extraction_strategy: super::super::NAME.into(),
                cache_hit: false,
                provider: "test".into(),
                model_used: "test".into(),
                elapsed_ms: 0,
                cost_usd: None,
                tokens_in: None,
                tokens_out: None,
                ai_calls: None,
                route: None,
            },
            schema: Default::default(),
            entities,
            relations,
            proposed_extensions: Default::default(),
            source: Default::default(),
            passages: vec![],
            glossary: vec![],
            held: vec![],
        }
    }

    #[test]
    fn strips_anonymized_initial_suffixes_only() {
        assert_eq!(strip_initial_suffix("A 씨").as_deref(), Some("A"));
        assert_eq!(strip_initial_suffix("K기자").as_deref(), Some("K"));
        assert_eq!(strip_initial_suffix("JY 씨").as_deref(), Some("JY"));
        assert_eq!(strip_initial_suffix("박씨"), None);
        assert_eq!(strip_initial_suffix("Alex 씨"), None);
        assert_eq!(strip_initial_suffix("ABC 씨"), None);
    }

    #[test]
    fn merges_articles_initialisms_and_repeats() {
        let mut g = ir(
            vec![
                ent("e1", "Location", "United States"),
                ent("e2", "Location", "the United States"),
                ent("e3", "Location", "U.S."),
                ent("e4", "Location", "USA"),
                ent("e5", "Location", "Portland"),
                ent("e6", "Location", "Ireland"),
                ent("e7", "Location", "Ireland"),
                ent("e8", "Organization", "US"),
            ],
            vec![
                rel("r1", "WITHIN", "e5", "e1"),
                rel("r2", "WITHIN", "e5", "e3"),
                rel("r3", "WITHIN", "e7", "e6"),
            ],
        );
        let rep = apply(&mut g);
        let names: Vec<String> = g.entities.iter().map(name_of).collect();
        // `USA` abbreviates `United States of America`, which is not in this graph.
        assert_eq!(names, ["United States", "USA", "Portland", "Ireland", "US"]);
        let us = &g.entities[0];
        assert!(us.aliases.contains(&"the United States".to_string()));
        assert!(us.aliases.contains(&"U.S.".to_string()));
        // r2 duplicates r1 after merging; r3 became a self-loop.
        assert_eq!(g.relations.len(), 1);
        assert_eq!(rep.duplicate_relations, 1);
        assert_eq!(rep.self_loops_held, 1);
        assert_eq!(rep.merged, 3);
        assert_eq!(g.held.len(), 1);
    }

    #[test]
    fn ambiguous_initialisms_stay_apart() {
        let mut g = ir(
            vec![
                ent("e1", "Organization", "United Nations"),
                ent("e2", "Organization", "Universal Networks"),
                ent("e3", "Organization", "UN"),
            ],
            vec![],
        );
        apply(&mut g);
        assert_eq!(g.entities.len(), 3);
    }

    #[test]
    fn holds_pronoun_people_and_their_relations() {
        let mut g = ir(
            vec![
                ent("e1", "Person", "He"),
                ent("e2", "Organization", "Baltic Fleet"),
                ent("e3", "Person", "A 씨"),
            ],
            vec![
                rel("r1", "WORKS_FOR", "e1", "e2"),
                rel("r2", "WORKS_FOR", "e3", "e2"),
            ],
        );
        let rep = apply(&mut g);
        assert_eq!(rep.pronouns_held, 1);
        assert_eq!(rep.renamed, 1);
        let names: Vec<String> = g.entities.iter().map(name_of).collect();
        assert_eq!(names, ["Baltic Fleet", "A"]);
        assert_eq!(g.relations.len(), 1);
        assert_eq!(g.held.len(), 2);
    }
}
