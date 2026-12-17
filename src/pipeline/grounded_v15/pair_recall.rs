//! Stage 5A — Jev pair recall: score schema-compatible entity pairs that `grounded_v14`
//! already extracted but left unlinked.
//!
//! Most relations `grounded_v14` misses are not missing entities: both endpoints are in the
//! graph and mentioned within the grounding window, only the link is absent. This stage
//! enumerates those pairs deterministically (schema types, not already linked, inside the
//! same window the final grounding gate enforces), asks TypeSafe Jev one `noul` question per
//! candidate in batches, and admits a candidate when its probability clears the calibrated
//! per-relation threshold. No generative call, so the cost is one Jev batch per 20 pairs.

use std::collections::{BTreeMap, HashMap, HashSet};

use crate::ir::{Entity, Modality, OntologyIR, Provenance, Relation};
use crate::pipeline::grounded_v14::decision::{norm_name, DiscourseMode, JEV_BATCH_SIZE};
use crate::pipeline::grounded_v7::glean::{self, entity_name, MAX_SENTENCE_GAP};
use crate::provider::{StructuredDecisionQuestion, StructuredDecisionRequest};
use crate::schema::OntologySchema;

/// One unlinked, schema-compatible pair to ask Jev about.
#[derive(Debug, Clone)]
pub struct PairCandidate {
    pub rel_type: String,
    pub src: usize,
    pub dst: usize,
    /// Smallest sentence distance between the two entities' mentions.
    pub gap: usize,
    /// First sentence of that closest co-mention, for provenance.
    pub sent: usize,
    /// Index into `ir.relations` when the pair is an existing relation being re-verified.
    pub existing: Option<usize>,
}

/// Sentence distance and position of the closest co-mention of `a` and `b`, if any is
/// within `max_gap`.
fn closest(a: &[usize], b: &[usize], max_gap: usize) -> Option<(usize, usize)> {
    let mut best: Option<(usize, usize)> = None;
    for &x in a {
        for &y in b {
            let g = x.abs_diff(y);
            if g <= max_gap && best.is_none_or(|(bg, _)| g < bg) {
                best = Some((g, x.min(y)));
            }
        }
    }
    best
}

/// Existing relations of the types in `verify`, then unlinked pairs inside the grounding
/// window (nearest first, at most `max` of them). `types` limits the relation types of new
/// pairs (schema order is kept).
pub fn candidates(
    ir: &OntologyIR,
    schema: &OntologySchema,
    norm_sents: &[Vec<char>],
    mode: DiscourseMode,
    types: &[&str],
    verify: &[&str],
    max: usize,
) -> Vec<PairCandidate> {
    let max_gap = if mode == DiscourseMode::Independent {
        0
    } else {
        MAX_SENTENCE_GAP
    };
    let mentions: Vec<Vec<usize>> = ir
        .entities
        .iter()
        .map(|e| glean::mention_sentences(norm_sents, e))
        .collect();
    let idx: HashMap<&str, usize> = ir
        .entities
        .iter()
        .enumerate()
        .map(|(i, e)| (e.id.as_str(), i))
        .collect();
    // Pairs already linked by any relation, in either direction: a second link between
    // the same two entities is rarely right, and the verifier already judged the first.
    let mut linked: HashSet<(usize, usize)> = HashSet::new();
    for r in &ir.relations {
        if let (Some(&s), Some(&t)) = (idx.get(r.source_id.as_str()), idx.get(r.target_id.as_str()))
        {
            linked.insert((s, t));
            linked.insert((t, s));
        }
    }
    let names: Vec<String> = ir
        .entities
        .iter()
        .map(|e| norm_name(&entity_name(e)))
        .collect();
    let mut existing = Vec::new();
    for (k, r) in ir.relations.iter().enumerate() {
        if !verify.contains(&r.relation_type.as_str()) {
            continue;
        }
        if let (Some(&s), Some(&t)) = (idx.get(r.source_id.as_str()), idx.get(r.target_id.as_str()))
        {
            let (gap, sent) = closest(&mentions[s], &mentions[t], usize::MAX).unwrap_or((0, 0));
            existing.push(PairCandidate {
                rel_type: r.relation_type.clone(),
                src: s,
                dst: t,
                gap,
                sent,
                existing: Some(k),
            });
        }
    }
    let mut out = Vec::new();
    for rt in &schema.relation_types {
        if !types.contains(&rt.name.as_str()) {
            continue;
        }
        for (si, s) in ir.entities.iter().enumerate() {
            if s.entity_type != rt.source || mentions[si].is_empty() {
                continue;
            }
            for (ti, t) in ir.entities.iter().enumerate() {
                if si == ti
                    || t.entity_type != rt.target
                    || linked.contains(&(si, ti))
                    || names[si] == names[ti]
                    || nested(&names[si], &names[ti])
                {
                    continue;
                }
                if let Some((gap, sent)) = closest(&mentions[si], &mentions[ti], max_gap) {
                    out.push(PairCandidate {
                        rel_type: rt.name.clone(),
                        src: si,
                        dst: ti,
                        gap,
                        sent,
                        existing: None,
                    });
                }
            }
        }
    }
    out.sort_by_key(|c| (c.gap, c.sent));
    out.truncate(max);
    existing.extend(out);
    existing
}

/// One name contains the other as whole words ("Paris" / "Paris Saint-Germain"): such
/// pairs are usually a mention boundary problem, not a relation.
fn nested(a: &str, b: &str) -> bool {
    let (short, long) = if a.len() <= b.len() { (a, b) } else { (b, a) };
    !short.is_empty() && format!(" {long} ").contains(&format!(" {short} "))
}

fn label(e: &Entity) -> String {
    let name = entity_name(e);
    let aliases: Vec<&str> = e
        .aliases
        .iter()
        .map(String::as_str)
        .filter(|a| norm_name(a) != norm_name(&name))
        .take(2)
        .collect();
    if aliases.is_empty() {
        format!("'{name}'")
    } else {
        format!("'{name}' (also written {})", aliases.join(", "))
    }
}

/// Jev `noul` batches, one question per candidate, keyed `p_<k>`.
pub fn requests(
    world: bool,
    model: &str,
    text: &str,
    schema: &OntologySchema,
    ir: &OntologyIR,
    cands: &[PairCandidate],
) -> Vec<StructuredDecisionRequest> {
    let desc: HashMap<&str, &str> = schema
        .relation_types
        .iter()
        .map(|r| (r.name.as_str(), r.description.as_deref().unwrap_or("")))
        .collect();
    let mut reqs = Vec::new();
    for (b, chunk) in cands.chunks(JEV_BATCH_SIZE).enumerate() {
        let mut questions = BTreeMap::new();
        for (j, c) in chunk.iter().enumerate() {
            let d = desc.get(c.rel_type.as_str()).copied().unwrap_or("");
            questions.insert(
                format!("p_{}", b * JEV_BATCH_SIZE + j),
                StructuredDecisionQuestion::Noul {
                    instructions: if world {
                        format!(
                            "Relation {} means: {d}. Taking the text together with well-known facts about the entities it names, is it true that this relation holds from {} to {}? Answer yes only for this specific relation and direction.",
                            c.rel_type,
                            label(&ir.entities[c.src]),
                            label(&ir.entities[c.dst]),
                        )
                    } else {
                        format!(
                            "Relation {} means: {d}. Does the text state or clearly imply that this relation holds from {} to {}? Answer yes only if the text supports this specific relation and direction.",
                            c.rel_type,
                            label(&ir.entities[c.src]),
                            label(&ir.entities[c.dst]),
                        )
                    },
                },
            );
        }
        reqs.push(StructuredDecisionRequest {
            model: model.to_string(),
            state: text.to_string(),
            questions,
        });
    }
    reqs
}

/// Drop re-verified relations below their keep threshold and add new candidates above
/// their admit threshold. A candidate Jev did not answer keeps its current state.
/// Returns `(added, dropped)`.
pub fn apply(
    ir: &mut OntologyIR,
    raw_sents: &[String],
    cands: &[PairCandidate],
    probs: &HashMap<usize, f64>,
    keep: impl Fn(&str) -> f64,
    admit: impl Fn(&str) -> f64,
) -> (usize, usize) {
    let mut drop: HashSet<usize> = HashSet::new();
    for (k, c) in cands.iter().enumerate() {
        if let (Some(r), Some(&p)) = (c.existing, probs.get(&k)) {
            if p < keep(&c.rel_type) {
                drop.insert(r);
            }
        }
    }
    let dropped = drop.len();
    if dropped > 0 {
        let mut k = 0;
        ir.relations.retain(|_| {
            k += 1;
            !drop.contains(&(k - 1))
        });
    }
    let mut added = 0;
    let mut next = ir.relations.len() + 1;
    for (k, c) in cands.iter().enumerate() {
        if c.existing.is_some() {
            continue;
        }
        let Some(&p) = probs.get(&k) else { continue };
        if p < admit(&c.rel_type) {
            continue;
        }
        let mut id = format!("rel_v15_{next}");
        while ir.relations.iter().any(|r| r.id == id) {
            next += 1;
            id = format!("rel_v15_{next}");
        }
        next += 1;
        let mut prov = Provenance::empty(Modality::Text);
        prov.chunk_id = Some(0);
        prov.evidence = raw_sents.get(c.sent).cloned();
        ir.relations.push(Relation {
            roles: Default::default(),
            lineage: Default::default(),
            status: None,
            retracted_reason: None,
            id,
            relation_type: c.rel_type.clone(),
            source_id: ir.entities[c.src].id.clone(),
            target_id: ir.entities[c.dst].id.clone(),
            properties: BTreeMap::new(),
            confidence: Some(p as f32),
            provenance: vec![prov],
        });
        added += 1;
    }
    (added, dropped)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nested_names_are_whole_word_containment() {
        assert!(nested("paris", "paris saint germain"));
        assert!(!nested("par", "paris"));
        assert!(!nested("berlin", "munich"));
    }

    #[test]
    fn closest_picks_smallest_gap_in_window() {
        assert_eq!(closest(&[0, 5], &[3, 6], 2), Some((1, 5)));
        assert_eq!(closest(&[0], &[4], 2), None);
    }
}
