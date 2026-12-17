//! Stage 5B/5C — entity refinement on top of `grounded_v14`'s graph.
//!
//! * **5B acronym split (`Independent` only)**: v14 folds a parenthesised acronym into the
//!   full name's aliases ("Socialist Party (PS)"). In a collection of standalone sentences
//!   each surface mention is its own entity, so a short all-capitals alias becomes a
//!   separate entity of the same type. Coherent narratives and snippets keep the merge,
//!   where one entity per referent is right.
//! * **5C location sense check (TypeSafe Jev)**: in `Independent` collections a nationality
//!   adjective ("Italian", "American") describes something else and is not a place, so
//!   Locations Jev reads as demonyms are dropped. In `Snippet`s a nationality adjective and
//!   the country it names ("canadien" / "Canada") are one referent, so pairs Jev reads as
//!   the same place are merged into one entity with both names.

use std::collections::{BTreeMap, HashMap, HashSet};

use crate::ir::{Entity, OntologyIR};
use crate::pipeline::grounded_v14::decision::{norm_name, JEV_BATCH_SIZE};
use crate::pipeline::grounded_v7::glean::{self, entity_name};
use crate::provider::{StructuredDecisionQuestion, StructuredDecisionRequest};

/// A short all-capitals token such as `PS`, `SDI`, `MpS`, `ADQ`: 2-6 alphanumeric
/// characters, starting with an upper-case letter, with at least two upper-case letters.
pub fn is_acronym(s: &str) -> bool {
    let n = s.chars().count();
    (2..=6).contains(&n)
        && s.chars().all(|c| c.is_alphanumeric())
        && s.chars().next().is_some_and(|c| c.is_uppercase())
        && s.chars().filter(|c| c.is_uppercase()).count() >= 2
}

/// True if `s` is a Hanja/CJK-only proper name (2-8 CJK Unified Ideographs) while `base`
/// is written in Hangul (e.g. `우로시다니 마사요시` with parenthetical alias `漆谷正義`).
fn is_cjk_parenthetical_of_hangul(base: &str, alias: &str) -> bool {
    let base_has_hangul = base.chars().any(|c| ('\u{AC00}'..='\u{D7A3}').contains(&c));
    let n = alias.chars().count();
    base_has_hangul
        && (2..=8).contains(&n)
        && alias
            .chars()
            .all(|c| ('\u{4E00}'..='\u{9FFF}').contains(&c))
}

/// 5B: split acronym aliases (and Hangul/Hanja parentheticals) into their own entities.
/// Returns how many were split.
pub fn split_acronyms(ir: &mut OntologyIR, norm_sents: &[Vec<char>]) -> usize {
    let mut taken: HashSet<String> = ir
        .entities
        .iter()
        .map(|e| norm_name(&entity_name(e)))
        .collect();
    let mut new = Vec::new();
    for e in &mut ir.entities {
        let base_name = entity_name(e);
        let own = norm_name(&base_name);
        let mut keep = Vec::with_capacity(e.aliases.len());
        for a in std::mem::take(&mut e.aliases) {
            let na = norm_name(&a);
            if (is_acronym(&a) || is_cjk_parenthetical_of_hangul(&base_name, &a))
                && na != own
                && !taken.contains(&na)
            {
                taken.insert(na);
                let mut props = BTreeMap::new();
                props.insert("name".to_string(), serde_json::Value::String(a));
                new.push(Entity {
                    typed_by_source: false,
                    lineage: Default::default(),
                    status: None,
                    retracted_reason: None,
                    id: String::new(),
                    entity_type: e.entity_type.clone(),
                    properties: props,
                    aliases: Vec::new(),
                    confidence: e.confidence,
                    provenance: e.provenance.clone(),
                });
            } else {
                keep.push(a);
            }
        }
        e.aliases = keep;
    }
    let mut n = 0;
    for mut e in new {
        if glean::mention_sentences(norm_sents, &e).is_empty() {
            continue;
        }
        let mut k = ir.entities.len() + 1;
        let mut id = format!("ent_v15_{k}");
        while ir.entities.iter().any(|x| x.id == id) {
            k += 1;
            id = format!("ent_v15_{k}");
        }
        e.id = id;
        ir.entities.push(e);
        n += 1;
    }
    n
}

fn locations(ir: &OntologyIR) -> Vec<usize> {
    ir.entities
        .iter()
        .enumerate()
        .filter(|(_, e)| e.entity_type == "Location")
        .map(|(i, _)| i)
        .collect()
}

/// 5C (Independent): one Jev `choice` per Location, keyed `l_<k>` over [`locations`].
pub fn demonym_requests(
    model: &str,
    text: &str,
    ir: &OntologyIR,
) -> (Vec<usize>, Vec<StructuredDecisionRequest>) {
    let locs = locations(ir);
    let mut criteria = BTreeMap::new();
    criteria.insert(
        "place".to_string(),
        "A proper name of a geographic place or political territory (country, region, city, river, landmark) used to refer to that place.".to_string(),
    );
    criteria.insert(
        "demonym".to_string(),
        "A nationality, ethnic, or language adjective or noun derived from a place (for example Italian, American, Soviet), describing people or things rather than naming the place.".to_string(),
    );
    let mut reqs = Vec::new();
    for (b, chunk) in locs.chunks(JEV_BATCH_SIZE).enumerate() {
        let mut questions = BTreeMap::new();
        for (j, &i) in chunk.iter().enumerate() {
            questions.insert(
                format!("l_{}", b * JEV_BATCH_SIZE + j),
                StructuredDecisionQuestion::Choice {
                    instructions: format!(
                        "In this text, is '{}' the name of a place, or a nationality/ethnic adjective or demonym?",
                        entity_name(&ir.entities[i])
                    ),
                    criteria: criteria.clone(),
                },
            );
        }
        reqs.push(StructuredDecisionRequest {
            model: model.to_string(),
            state: text.to_string(),
            questions,
        });
    }
    (locs, reqs)
}

/// Remove entities (and their relations) by index. Returns how many were removed.
pub fn drop_entities(ir: &mut OntologyIR, drop: &HashSet<usize>) -> usize {
    if drop.is_empty() {
        return 0;
    }
    let ids: HashSet<String> = drop.iter().map(|&i| ir.entities[i].id.clone()).collect();
    ir.entities.retain(|e| !ids.contains(&e.id));
    ir.relations
        .retain(|r| !ids.contains(&r.source_id) && !ids.contains(&r.target_id));
    ids.len()
}

/// 5C (Snippet): Location pairs to ask "same place?", keyed `m_<k>`, at most `max`.
pub fn same_place_requests(
    model: &str,
    text: &str,
    ir: &OntologyIR,
    max: usize,
) -> (Vec<(usize, usize)>, Vec<StructuredDecisionRequest>) {
    let locs = locations(ir);
    let mut pairs = Vec::new();
    for (x, &a) in locs.iter().enumerate() {
        for &b in &locs[x + 1..] {
            if norm_name(&entity_name(&ir.entities[a])) != norm_name(&entity_name(&ir.entities[b]))
            {
                pairs.push((a, b));
            }
        }
    }
    pairs.truncate(max);
    let mut reqs = Vec::new();
    for (bi, chunk) in pairs.chunks(JEV_BATCH_SIZE).enumerate() {
        let mut questions = BTreeMap::new();
        for (j, &(a, b)) in chunk.iter().enumerate() {
            questions.insert(
                format!("m_{}", bi * JEV_BATCH_SIZE + j),
                StructuredDecisionQuestion::Noul {
                    instructions: format!(
                        "In this text, do '{}' and '{}' refer to the same country or place (for example a country and its nationality adjective, or two names of one country)? Answer no if one is only located inside the other.",
                        entity_name(&ir.entities[a]),
                        entity_name(&ir.entities[b])
                    ),
                },
            );
        }
        reqs.push(StructuredDecisionRequest {
            model: model.to_string(),
            state: text.to_string(),
            questions,
        });
    }
    (pairs, reqs)
}

/// Merge each accepted pair `(keep, gone)` into one entity: `gone`'s names become aliases
/// of `keep`, its relations move to `keep`, and duplicate or self relations are dropped.
pub fn merge_pairs(ir: &mut OntologyIR, pairs: &[(usize, usize)]) -> usize {
    let mut target: HashMap<usize, usize> = HashMap::new();
    let root = |t: &HashMap<usize, usize>, mut i: usize| {
        while let Some(&n) = t.get(&i) {
            i = n;
        }
        i
    };
    for &(a, b) in pairs {
        let (ra, rb) = (root(&target, a), root(&target, b));
        if ra != rb {
            target.insert(rb.max(ra), rb.min(ra));
        }
    }
    if target.is_empty() {
        return 0;
    }
    let mut id_map: HashMap<String, String> = HashMap::new();
    let mut gone: HashSet<usize> = HashSet::new();
    let keys: Vec<usize> = target.keys().copied().collect();
    for g in keys {
        let k = root(&target, g);
        let moved = ir.entities[g].clone();
        let keep = &mut ir.entities[k];
        let own = norm_name(&entity_name(keep));
        for n in std::iter::once(entity_name(&moved)).chain(moved.aliases) {
            let nn = norm_name(&n);
            if nn != own && !keep.aliases.iter().any(|a| norm_name(a) == nn) {
                keep.aliases.push(n);
            }
        }
        id_map.insert(moved.id.clone(), keep.id.clone());
        gone.insert(g);
    }
    for r in &mut ir.relations {
        if let Some(n) = id_map.get(&r.source_id) {
            r.source_id = n.clone();
        }
        if let Some(n) = id_map.get(&r.target_id) {
            r.target_id = n.clone();
        }
    }
    let mut seen = HashSet::new();
    ir.relations.retain(|r| {
        r.source_id != r.target_id
            && seen.insert((
                r.relation_type.clone(),
                r.source_id.clone(),
                r.target_id.clone(),
            ))
    });
    let n = gone.len();
    let mut i = 0;
    ir.entities.retain(|_| {
        i += 1;
        !gone.contains(&(i - 1))
    });
    n
}

/// Zero-call legal-suffix alias enrichment for `Snippet` organizations:
/// adds a verbatim-grounded stem (e.g. `Alibaba Group Holding Limited` -> alias `Alibaba Group`,
/// `Inditex S.A.` -> alias `Inditex`) without creating duplicate entities.
pub fn add_legal_suffix_aliases(ir: &mut OntologyIR, norm_sents: &[Vec<char>]) -> usize {
    const SUFFIXES: &[&str] = &[
        " Holding Limited",
        " Holdings Limited",
        " Holding Ltd.",
        " Holdings Ltd.",
        " Limited",
        " Ltd.",
        " Ltd",
        " Inc.",
        " Inc",
        " Corp.",
        " Corporation",
        " S.A.",
        " S. A.",
        " S.\u{00A0}A.",
        " GmbH",
        " AG",
        " PLC",
        " plc",
        " LLC",
    ];
    let mut added = 0usize;
    for e in &mut ir.entities {
        if e.entity_type != "Organization" {
            continue;
        }
        let name = entity_name(e);
        let own = norm_name(&name);
        for suf in SUFFIXES {
            if let Some(stem) = name.strip_suffix(suf) {
                let stem = stem.trim().trim_end_matches([',', ';']).trim();
                let nstem = norm_name(stem);
                if stem.chars().count() >= 3
                    && nstem != own
                    && !e.aliases.iter().any(|a| norm_name(a) == nstem)
                    && crate::pipeline::grounded_v14::decision::is_grounded_name(norm_sents, stem)
                        .is_some()
                {
                    e.aliases.push(stem.to_string());
                    added += 1;
                    break;
                }
            }
        }
    }
    added
}

/// Zero-call Korean `<1-2 Hangul chars>씨` guard: a 1-2 syllable Hangul surname followed by `씨`
/// (e.g. `후씨`, `박씨`) mis-typed as `Location` is retyped to `Person` with canonical name
/// stripped of `씨` when verbatim-grounded.
pub fn fix_korean_surname_locations(ir: &mut OntologyIR, norm_sents: &[Vec<char>]) -> usize {
    let mut fixed = 0usize;
    for e in &mut ir.entities {
        if e.entity_type != "Location" {
            continue;
        }
        let name = entity_name(e);
        if let Some(stem) = name.strip_suffix('씨') {
            let n = stem.chars().count();
            if (1..=2).contains(&n)
                && stem.chars().all(|c| ('\u{AC00}'..='\u{D7A3}').contains(&c))
                && crate::pipeline::grounded_v14::decision::is_grounded_name(norm_sents, stem)
                    .is_some()
            {
                e.entity_type = "Person".to_string();
                e.properties.insert(
                    "name".to_string(),
                    serde_json::Value::String(stem.to_string()),
                );
                fixed += 1;
            }
        }
    }
    fixed
}

/// Zero-call `Independent` guard: drop `LOCATED_IN(Org -> Loc)` if `Loc` only appears inside
/// `Organization` entity names in every shared sentence (e.g. `Conservative Party of Canada -> Canada`
/// when `Canada` is not mentioned separately outside organization names in that sentence).
pub fn prune_self_contained_located_in(ir: &mut OntologyIR, raw_sents: &[String]) -> usize {
    let id_to_idx: HashMap<&str, usize> = ir
        .entities
        .iter()
        .enumerate()
        .map(|(i, e)| (e.id.as_str(), i))
        .collect();
    let lower_sents: Vec<String> = raw_sents.iter().map(|s| s.to_lowercase()).collect();
    let mut org_names: Vec<String> = ir
        .entities
        .iter()
        .filter(|e| e.entity_type == "Organization")
        .map(|e| entity_name(e).to_lowercase())
        .filter(|n| !n.is_empty())
        .collect();
    // Longest first so stripping removes full org names cleanly.
    org_names.sort_by_key(|n| std::cmp::Reverse(n.len()));
    let mut dropped = 0usize;
    ir.relations.retain(|r| {
        if r.relation_type != "LOCATED_IN" {
            return true;
        }
        let (Some(&si), Some(&ti)) = (
            id_to_idx.get(r.source_id.as_str()),
            id_to_idx.get(r.target_id.as_str()),
        ) else {
            return true;
        };
        let org = entity_name(&ir.entities[si]).to_lowercase();
        let loc = entity_name(&ir.entities[ti]).to_lowercase();
        if loc.is_empty() || org.len() <= loc.len() || !org.contains(&loc) {
            return true;
        }
        // Keep only if there is at least one sentence containing `org` where `loc` ALSO
        // appears as a whole word outside ALL extracted Organization names.
        let has_independent_mention = lower_sents.iter().any(|s| {
            if !s.contains(&org) {
                return false;
            }
            let mut stripped = s.clone();
            for on in &org_names {
                if on.contains(&loc) {
                    stripped = stripped.replace(on, " ");
                }
            }
            contains_whole_word(&stripped, &loc)
        });
        if !has_independent_mention {
            dropped += 1;
            false
        } else {
            true
        }
    });
    dropped
}

fn contains_whole_word(haystack: &str, needle: &str) -> bool {
    if needle.is_empty() {
        return false;
    }
    let mut start = 0;
    while let Some(pos) = haystack[start..].find(needle) {
        let abs = start + pos;
        let before_ok = haystack[..abs]
            .chars()
            .next_back()
            .is_none_or(|c| !c.is_alphanumeric());
        let after_ok = haystack[abs + needle.len()..]
            .chars()
            .next()
            .is_none_or(|c| !c.is_alphanumeric());
        if before_ok && after_ok {
            return true;
        }
        start = abs + needle.len();
    }
    false
}

/// Merge `secondary`'s entities and selected relation types (`rel_types`) into `primary`
/// (used for `Coherent` dual-prompt ensemble on the same fixed model backbone).
pub fn merge_coherent_ensemble(
    primary: &mut OntologyIR,
    secondary: &OntologyIR,
    norm_sents: &[Vec<char>],
    rel_types: &[&str],
) -> (usize, usize) {
    let mut name_to_idx: HashMap<String, usize> = HashMap::new();
    for (i, e) in primary.entities.iter().enumerate() {
        name_to_idx.entry(norm_name(&entity_name(e))).or_insert(i);
        for a in &e.aliases {
            name_to_idx.entry(norm_name(a)).or_insert(i);
        }
    }

    let mut sec_to_pri: HashMap<String, usize> = HashMap::new();
    let mut added_ents = 0usize;
    let mut next_ent = primary.entities.len() + 1;

    // Collect secondary entity IDs that participate in at least one mergeable relation.
    let rel_anchored_sec_ids: HashSet<&str> = secondary
        .relations
        .iter()
        .filter(|r| rel_types.contains(&r.relation_type.as_str()))
        .flat_map(|r| [r.source_id.as_str(), r.target_id.as_str()])
        .collect();

    for se in &secondary.entities {
        let sname = entity_name(se);
        let snn = norm_name(&sname);
        if snn.is_empty() {
            continue;
        }
        // Try matching by primary name or any alias.
        let mut matched = name_to_idx.get(&snn).copied();
        if matched.is_none() {
            for a in &se.aliases {
                if let Some(&pi) = name_to_idx.get(&norm_name(a)) {
                    matched = Some(pi);
                    break;
                }
            }
        }
        if let Some(pi) = matched {
            sec_to_pri.insert(se.id.clone(), pi);
            // Merge any new verbatim-grounded aliases if same type.
            if primary.entities[pi].entity_type == se.entity_type {
                for cand in std::iter::once(&sname).chain(se.aliases.iter()) {
                    let cn = norm_name(cand);
                    if !cn.is_empty()
                        && !name_to_idx.contains_key(&cn)
                        && crate::pipeline::grounded_v14::decision::is_grounded_name(
                            norm_sents, cand,
                        )
                        .is_some()
                    {
                        primary.entities[pi].aliases.push(cand.clone());
                        name_to_idx.insert(cn, pi);
                    }
                }
            }
        } else if rel_anchored_sec_ids.contains(se.id.as_str()) {
            if glean::mention_sentences(norm_sents, se).is_empty() {
                continue;
            }
            let mut new_e = se.clone();
            let mut id = format!("ent_v15e_{next_ent}");
            while primary.entities.iter().any(|x| x.id == id) {
                next_ent += 1;
                id = format!("ent_v15e_{next_ent}");
            }
            next_ent += 1;
            new_e.id = id;
            let pi = primary.entities.len();
            name_to_idx.insert(snn, pi);
            for a in &new_e.aliases {
                let an = norm_name(a);
                if !an.is_empty() {
                    name_to_idx.entry(an).or_insert(pi);
                }
            }
            primary.entities.push(new_e);
            sec_to_pri.insert(se.id.clone(), pi);
            added_ents += 1;
        }
    }

    let mut seen_rels: HashSet<(String, String, String)> = primary
        .relations
        .iter()
        .map(|r| {
            (
                r.relation_type.clone(),
                r.source_id.clone(),
                r.target_id.clone(),
            )
        })
        .collect();
    let mut added_rels = 0usize;
    let mut next_rel = primary.relations.len() + 1;
    for sr in &secondary.relations {
        if !rel_types.contains(&sr.relation_type.as_str()) {
            continue;
        }
        let (Some(&pi_s), Some(&pi_t)) =
            (sec_to_pri.get(&sr.source_id), sec_to_pri.get(&sr.target_id))
        else {
            continue;
        };
        if pi_s == pi_t {
            continue;
        }
        let sid = primary.entities[pi_s].id.clone();
        let tid = primary.entities[pi_t].id.clone();
        if !seen_rels.insert((sr.relation_type.clone(), sid.clone(), tid.clone())) {
            continue;
        }
        let mut new_r = sr.clone();
        let mut id = format!("rel_v15e_{next_rel}");
        while primary.relations.iter().any(|x| x.id == id) {
            next_rel += 1;
            id = format!("rel_v15e_{next_rel}");
        }
        next_rel += 1;
        new_r.id = id;
        new_r.source_id = sid;
        new_r.target_id = tid;
        primary.relations.push(new_r);
        added_rels += 1;
    }

    (added_ents, added_rels)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn acronyms_are_short_capitalised_tokens() {
        for a in ["PS", "SDI", "MpS", "UlS", "ADQ", "NDP"] {
            assert!(is_acronym(a), "{a}");
        }
        for a in ["Paris", "the PS", "S", "Socialist", "ABCDEFG", "pS"] {
            assert!(!is_acronym(a), "{a}");
        }
    }
}
