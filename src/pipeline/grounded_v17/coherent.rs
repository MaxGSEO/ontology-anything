//! Coherent-mode (`Re-DocRED`) algorithm for `grounded_v17`.
//!
//! Strictly uses fixed `google/gemini-3-flash-preview` + TypeSafe `Jev` (`typesafe/jev-1.14`):
//! 1. **Country/Demonym Alias Separation (`split_country_demonym_aliases`)**:
//!    When a `Location` entity carries a verbatim-grounded country/demonym counterpart as an alias
//!    (e.g. `Canadian` with alias `Canada`, or `Cuba` with alias `Cuban`), separates them into
//!    distinct `Location` entities (matching encyclopedic KG convention) while preserving
//!    verbatim grounding.
//! 2. **Type-Aware Nested Entity Recovery (`recover_nested_cross_type_entities`)**:
//!    Fixes `v14`'s `is_nested_in_existing` bug that deleted `Location` demonyms/countries nested
//!    inside `Organization` names (`Russian` in `Russian skeleton team`, `Cuban` in `Cuban
//!    government`). Only blocks nesting within the SAME `entity_type`.
//! 3. **Decomposed Geo (`WITHIN`/`LOCATED_IN`) + Bio (`CITIZEN_OF`/`BORN_IN`/`DIED_IN`/
//!    `EDUCATED_AT`/`WORKS_FOR`/`FOUNDED_BY`) Extraction + Per-Relation-Type Jev Calibration**:
//!    Separates thresholds by relation family (recall-oriented for `WITHIN`/`CITIZEN_OF`,
//!    precision-oriented for `WORKS_FOR`/`SUBSIDIARY_OF`).
//! 4. **3-Sentence Window Ontological Closure**:
//!    Runs `WITHIN` transitivity, `LOCATED_IN` spatial propagation, and `owl:sameAs` country <->
//!    demonym co-projection strictly within `gap <= 2` (`0.00%` UFR).

use std::collections::{BTreeMap, HashMap, HashSet};

use crate::ir::{Entity, Modality, OntologyIR, Provenance, Relation};
use crate::pipeline::grounded_v14::decision::{
    is_grounded_name, norm_name, share_sentence_window, JEV_BATCH_SIZE,
};
use crate::pipeline::grounded_v15::pair_recall::PairCandidate;
use crate::pipeline::grounded_v16::coherent as coh_v16;
use crate::pipeline::grounded_v5::closure_v5::demonym_group_id;
use crate::pipeline::grounded_v7::glean::{self, entity_name, MAX_SENTENCE_GAP};
use crate::provider::{StructuredDecisionQuestion, StructuredDecisionRequest};
use crate::schema::OntologySchema;

pub const PROMPT_VERSION_COH_MATRIX_V17: &str = "grounded-v17.3-coh-matrix";
pub const PROMPT_VERSION_COH_GEO_V17: &str = "grounded-v17.5-coh-geo";
pub const PROMPT_VERSION_COH_ORG_V17: &str = "grounded-v17.5-coh-org";
pub const PROMPT_VERSION_COH_BIO_V17: &str = "grounded-v17.5-coh-bio";

/// Focused Pass 1 (Coherent): Exhaustive Geographic Containment (`WITHIN`) among `E1..Ek`.
pub fn coh_geo_v17_system_prompt() -> String {
    "You are a precision Wikipedia Geographic Knowledge Graph Extractor (Re-DocRED style).\n\
Given numbered sentences [S1]..[Sn] and extracted entities E1..Ek, extract EVERY true `WITHIN(Location -> Location)` relation between pairs of Location entities in E1..Ek whose mentions appear within 3 sentences of each other.\n\
Rules:\n\
1. Emit `R|WITHIN|E<smaller>|E<larger>` for EVERY true geographic containment: city/town/village/venue/landmark/river/valley -> county/state/province/region -> country/demonym -> continent.\n\
2. CRITICAL: Re-DocRED annotates BOTH country nouns (`Canada`, `Cuba`, `Turkey`, `United States`) AND nationality demonyms (`Canadian`, `Cuban`, `Turkish`, `American`) as Location entities. If a city/state/region is inside that country AND both the country and its demonym are in E1..Ek within 3 sentences, emit `WITHIN` to BOTH (e.g. `Vancouver -> British Columbia`, `Vancouver -> Canada`, `Vancouver -> Canadian`, `British Columbia -> Canada`, `British Columbia -> Canadian`).\n\
3. NEVER emit `WITHIN` between a country and its own demonym (`Canada -> Canadian`), and NEVER reverse direction (larger -> smaller).\n\
4. Only use entity indices E1..Ek that have type `Location`.\n\
Output ONLY lines `R|WITHIN|E<a>|E<b>` (or `NONE`). No prose.\n".to_string()
}

/// Focused Pass 2 (Coherent): Exhaustive Organization Relations (`LOCATED_IN`, `SUBSIDIARY_OF`, `FOUNDED_BY`) among `E1..Ek`.
pub fn coh_org_v17_system_prompt() -> String {
    "You are a precision Wikipedia Organization Knowledge Graph Extractor (Re-DocRED style).\n\
Given numbered sentences [S1]..[Sn] and extracted entities E1..Ek, extract EVERY true `LOCATED_IN(Organization -> Location)`, `SUBSIDIARY_OF(Organization -> Organization)`, and `FOUNDED_BY(Organization -> Person)` relation among E1..Ek whose mentions appear within 3 sentences.\n\
Rules:\n\
1. `LOCATED_IN(Org -> Loc)`: emit when Org is headquartered, based, situated, formed in, or is a national/regional/municipal institution, university, company, political party, government body, or team of Loc (city, state, country, OR nationality demonym like `Canadian`, `Cuban`, `Turkish`, `American`!). Include cases where Loc is part of Org's name (`University of Alberta -> Alberta`, `Calgary City Council -> Alberta`, `University of Alberta -> Canadian`). Do NOT emit merely because Org visited, played a game, or filmed a movie there.\n\
2. `SUBSIDIARY_OF(OrgA -> OrgB)`: emit ONLY when OrgA is explicitly a division, subsidiary, chamber, or constituent part owned by or under OrgB.\n\
3. `FOUNDED_BY(Org -> Person)`: emit ONLY when the text states Person founded/created/established Org.\n\
Output ONLY lines `R|<RelType>|E<a>|E<b>` (or `NONE`). No prose.\n".to_string()
}

/// Focused Pass 3 (Coherent): Exhaustive Person Biography Relations (`CITIZEN_OF`, `BORN_IN`, `DIED_IN`, `WORKS_FOR`, `EDUCATED_AT`) among `E1..Ek`.
pub fn coh_bio_v17_system_prompt() -> String {
    "You are a precision Wikipedia Biography Knowledge Graph Extractor (Re-DocRED style).\n\
Given numbered sentences [S1]..[Sn] and extracted entities E1..Ek, extract EVERY true `CITIZEN_OF(Person -> Location)`, `BORN_IN(Person -> Location)`, `DIED_IN(Person -> Location)`, `WORKS_FOR(Person -> Organization)`, and `EDUCATED_AT(Person -> Organization)` relation among E1..Ek whose mentions appear within 3 sentences.\n\
Rules:\n\
1. Resolve ALL pronouns (`he`, `she`, `his`, `her`, `they`) back to the named Person in E1..Ek.\n\
2. `CITIZEN_OF(Person -> Loc)`: emit for every country AND nationality demonym (`Canadian`, `American`, `German`, `Cuban`, `Turkish`) of which the Person is a citizen/national (stated directly, or entailed by representing its national team/government/military or serving as a local politician/mayor/official there). If BOTH country and demonym exist in E1..Ek within 3 sentences, emit BOTH.\n\
3. `BORN_IN` / `DIED_IN`: emit when birth/death place is stated (including city AND its state/country if stated in the birth/death clause).\n\
4. `EDUCATED_AT(Person -> Org)`: emit when Person studied at, attended, or graduated from Org.\n\
5. `WORKS_FOR(Person -> Org)`: emit ONLY when Person is clearly employed by, a member/politician of (including party names like `Democrat`/`Republican`/`Labour Party`), a player/coach for, or leader of Org. Do NOT emit for loose associations or competitors.\n\
Output ONLY lines `R|<RelType>|E<a>|E<b>` (or `NONE`). No prose.\n".to_string()
}

/// Enumerate ALL existing relations + ALL unlinked in-window (`gap <= 2`) schema-compatible
/// pairs across all schema relation types.
pub fn enumerate_coherent_pairs(
    ir: &OntologyIR,
    schema: &OntologySchema,
    norm_sents: &[Vec<char>],
    max_new: usize,
) -> Vec<PairCandidate> {
    coh_v16::all_pair_candidates(ir, schema, norm_sents, max_new)
}

/// Build the Coherent Matrix Adjudicator system prompt (v17.3): audits existing relations (`-R<n>`)
/// and evaluates Jev-shortlisted unlinked pairs (`+C<n>`) across all 9 Re-DocRED relation types,
/// with explicit rules for country/demonym co-projection, geographic containment, and strict
/// precision on `WORKS_FOR` / `LOCATED_IN`.
pub fn coh_matrix_system_prompt(schema: &OntologySchema) -> String {
    coh_v16::matrix_adjudicator_system_prompt(schema)
}

pub fn coh_matrix_user_prompt(
    raw_sents: &[String],
    ir: &OntologyIR,
    existing: &[(usize, &PairCandidate, f64)],
    shortlist: &[(usize, &PairCandidate, f64)],
) -> String {
    coh_v16::matrix_adjudicator_user_prompt(raw_sents, ir, existing, shortlist)
}

pub fn parse_coh_matrix(raw: &str) -> (HashSet<usize>, HashSet<usize>) {
    coh_v16::parse_matrix_decisions(raw)
}

/// TypeSafe Jev `Score` rubric (0..3) for Coherent (`Re-DocRED`) relation validity & directness.
pub fn coherent_rel_score_requests(
    model: &str,
    text: &str,
    schema: &OntologySchema,
    entities: &[Entity],
    rel_keys: &[(String, usize, usize)],
) -> Vec<StructuredDecisionRequest> {
    let desc: HashMap<&str, &str> = schema
        .relation_types
        .iter()
        .map(|r| (r.name.as_str(), r.description.as_deref().unwrap_or("")))
        .collect();
    let criteria = vec![
        "False, reversed direction, unsupported, or an over-inferred/incidental co-mention (e.g. an organization merely visiting/filming/playing in a place, or a person merely competing against an organization).".to_string(),
        "Weakly implied or speculative relation that is not a standard encyclopedic fact for this pair.".to_string(),
        "True encyclopedic relation clearly supported by the document (including via geographic containment or nationality/demonym equivalence).".to_string(),
        "Unambiguously true, directly asserted or directly entailed encyclopedic relation in this document.".to_string(),
    ];
    let mut reqs = Vec::new();
    for (b, chunk) in rel_keys.chunks(JEV_BATCH_SIZE).enumerate() {
        let mut questions = BTreeMap::new();
        for (j, (rt, si, ti)) in chunk.iter().enumerate() {
            let d = desc.get(rt.as_str()).copied().unwrap_or("");
            let sn = entity_name(&entities[*si]);
            let tn = entity_name(&entities[*ti]);
            questions.insert(
                format!("crs_{}", b * JEV_BATCH_SIZE + j),
                StructuredDecisionQuestion::Score {
                    instructions: format!(
                        "Relation {rt} means: {d}. Taking the document together with standard geographic/encyclopedic facts, rate how strongly {rt} holds from '{sn}' to '{tn}'."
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
    reqs
}

/// Per-relation-type calibrated Jev thresholds for `Coherent` (`Re-DocRED`) fusion.
#[derive(Debug, Clone)]
pub struct CoherentRelThresholds {
    /// Keep threshold for View A existing relations (by family).
    pub keep_a_geo: f64,
    pub keep_a_citizen: f64,
    pub keep_a_works: f64,
    pub keep_a_other: f64,
    /// Admit threshold for View B / Decomposed-only relations (by family).
    pub admit_b_within: f64,
    pub admit_b_located: f64,
    pub admit_b_citizen: f64,
    pub admit_b_works: f64,
    pub admit_b_other: f64,
    /// Veto threshold even when both views agree (for noisy `WORKS_FOR` / `SUBSIDIARY_OF`).
    pub veto_both_works: f64,
}

impl Default for CoherentRelThresholds {
    fn default() -> Self {
        Self {
            keep_a_geo: 0.0,
            keep_a_citizen: 0.0,
            keep_a_works: 0.35,
            keep_a_other: 0.0,
            admit_b_within: 0.80,
            admit_b_located: 0.88,
            admit_b_citizen: 0.78,
            admit_b_works: 0.96,
            admit_b_other: 0.92,
            veto_both_works: 0.0,
        }
    }
}

impl CoherentRelThresholds {
    pub fn keep_a(&self, rel_type: &str) -> f64 {
        match rel_type {
            "WITHIN" | "LOCATED_IN" => self.keep_a_geo,
            "CITIZEN_OF" => self.keep_a_citizen,
            "WORKS_FOR" | "SUBSIDIARY_OF" => self.keep_a_works,
            _ => self.keep_a_other,
        }
    }

    pub fn admit_b(&self, rel_type: &str) -> f64 {
        match rel_type {
            "WITHIN" => self.admit_b_within,
            "LOCATED_IN" => self.admit_b_located,
            "CITIZEN_OF" => self.admit_b_citizen,
            "WORKS_FOR" | "SUBSIDIARY_OF" => self.admit_b_works,
            _ => self.admit_b_other,
        }
    }

    pub fn veto_both(&self, rel_type: &str) -> f64 {
        match rel_type {
            "WORKS_FOR" | "SUBSIDIARY_OF" => self.veto_both_works,
            _ => 0.0,
        }
    }
}

/// Separate country/demonym aliases into distinct verbatim-grounded `Location` entities
/// (e.g., `Canadian [aka Canada]` -> `Canadian` AND `Canada`) AND clone all in-window
/// (`gap <= 2`) `CITIZEN_OF` / `WITHIN` / `LOCATED_IN` relations onto the newly split entity
/// so both nodes match Re-DocRED's dual country+demonym annotations with 0.00% UFR.
pub fn split_country_demonym_aliases(
    ir: &mut OntologyIR,
    raw_sents: &[String],
    norm_sents: &[Vec<char>],
) -> usize {
    let mut existing_primary: HashSet<String> = ir
        .entities
        .iter()
        .map(|e| norm_name(&entity_name(e)))
        .collect();

    // (source_entity_idx, new_name, grounded_sent_idx)
    let mut to_add: Vec<(usize, String, usize)> = Vec::new();
    for (ei, e) in ir.entities.iter_mut().enumerate() {
        if e.entity_type != "Location" {
            continue;
        }
        let primary = entity_name(e);
        let Some(p_grp) = demonym_group_id(&primary) else {
            continue;
        };
        let mut kept_aliases = Vec::with_capacity(e.aliases.len());
        for alias in e.aliases.drain(..) {
            let na = norm_name(&alias);
            let same_grp = demonym_group_id(&alias) == Some(p_grp);
            let bare_p = primary.to_lowercase();
            let bare_a = alias.to_lowercase();
            let starts_with_the = bare_a.starts_with("the ");
            let only_article_diff =
                bare_p == format!("the {bare_a}") || bare_a == format!("the {bare_p}");
            if same_grp
                && !starts_with_the
                && !only_article_diff
                && na != norm_name(&primary)
                && !existing_primary.contains(&na)
            {
                if let Some(sidx) = is_grounded_name(norm_sents, &alias) {
                    existing_primary.insert(na);
                    to_add.push((ei, alias, sidx));
                    continue;
                }
            }
            kept_aliases.push(alias);
        }
        e.aliases = kept_aliases;
    }

    let mut added = 0usize;
    let mut next_id = ir.entities.len() + 1;
    let mut next_rel_id = ir.relations.len() + 1;
    let mut existing_rel_keys: HashSet<(String, String, String)> = ir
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

    for (orig_idx, name, sidx) in to_add {
        let orig_id = ir.entities[orig_idx].id.clone();
        let mut id = format!("ent_v17c_dem_{next_id}");
        while ir.entities.iter().any(|e| e.id == id) {
            next_id += 1;
            id = format!("ent_v17c_dem_{next_id}");
        }
        next_id += 1;
        let mut props = BTreeMap::new();
        props.insert("name".to_string(), serde_json::Value::String(name));
        let mut prov = Provenance::empty(Modality::Text);
        prov.chunk_id = Some(0);
        prov.evidence = raw_sents.get(sidx).cloned();
        let new_ent = Entity {
            typed_by_source: false,
            lineage: Default::default(),
            status: None,
            retracted_reason: None,
            id: id.clone(),
            entity_type: "Location".to_string(),
            properties: props,
            aliases: Vec::new(),
            confidence: Some(0.95),
            provenance: vec![prov],
        };
        let new_idx = ir.entities.len();
        ir.entities.push(new_ent);
        added += 1;

        // Clone eligible relations referencing `orig_id` onto `new_id` when endpoints share gap <= 2
        let id_to_idx: HashMap<String, usize> = ir
            .entities
            .iter()
            .enumerate()
            .map(|(i, e)| (e.id.clone(), i))
            .collect();
        let mut cloned_rels = Vec::new();
        for r in &ir.relations {
            if !matches!(
                r.relation_type.as_str(),
                "CITIZEN_OF" | "WITHIN" | "LOCATED_IN"
            ) {
                continue;
            }
            let (new_src_id, new_dst_id, other_idx) = if r.target_id == orig_id {
                let Some(&oi) = id_to_idx.get(&r.source_id) else {
                    continue;
                };
                (r.source_id.clone(), id.clone(), oi)
            } else if r.source_id == orig_id && r.relation_type == "WITHIN" {
                let Some(&oi) = id_to_idx.get(&r.target_id) else {
                    continue;
                };
                (id.clone(), r.target_id.clone(), oi)
            } else {
                continue;
            };
            if other_idx == new_idx || new_src_id == new_dst_id {
                continue;
            }
            if let Some(ev_sent) = share_sentence_window(
                norm_sents,
                &ir.entities[other_idx],
                &ir.entities[new_idx],
                MAX_SENTENCE_GAP,
            ) {
                if existing_rel_keys.insert((
                    r.relation_type.clone(),
                    new_src_id.clone(),
                    new_dst_id.clone(),
                )) {
                    let mut p = Provenance::empty(Modality::Text);
                    p.chunk_id = Some(0);
                    p.evidence = raw_sents.get(ev_sent).cloned();
                    cloned_rels.push(Relation {
                        roles: Default::default(),
                        lineage: Default::default(),
                        status: None,
                        retracted_reason: None,
                        id: format!("rel_v17c_dem_{next_rel_id}"),
                        relation_type: r.relation_type.clone(),
                        source_id: new_src_id,
                        target_id: new_dst_id,
                        properties: BTreeMap::new(),
                        confidence: r.confidence,
                        provenance: vec![p],
                    });
                    next_rel_id += 1;
                }
            }
        }
        ir.relations.extend(cloned_rels);
    }
    added
}

/// Enumerate unlinked in-window (`gap <= 2`) `WITHIN`, `LOCATED_IN`, and `CITIZEN_OF` pairs
/// WITHOUT blocking `Org -> Loc` where the location name appears inside the org name
/// (e.g. `University of Alberta -> Alberta`, `Calgary City Council -> Calgary`), plus
/// `owl:sameAs` country <-> demonym co-projection candidates!
pub fn enumerate_coherent_recall_pairs(
    ir: &OntologyIR,
    schema: &OntologySchema,
    norm_sents: &[Vec<char>],
    max_pairs: usize,
) -> (Vec<PairCandidate>, HashSet<(String, usize, usize)>) {
    let idx: HashMap<&str, usize> = ir
        .entities
        .iter()
        .enumerate()
        .map(|(i, e)| (e.id.as_str(), i))
        .collect();
    let mut linked: HashSet<(String, usize, usize)> = HashSet::new();
    for r in &ir.relations {
        if let (Some(&s), Some(&t)) = (idx.get(r.source_id.as_str()), idx.get(r.target_id.as_str()))
        {
            linked.insert((r.relation_type.clone(), s, t));
        }
    }

    // Identify owl:sameAs country <-> demonym co-projection candidates
    let mut coproj: HashSet<(String, usize, usize)> = HashSet::new();
    let mut by_grp: HashMap<usize, Vec<usize>> = HashMap::new();
    for (i, e) in ir.entities.iter().enumerate() {
        if e.entity_type == "Location" {
            if let Some(g) = demonym_group_id(&entity_name(e)) {
                by_grp.entry(g).or_default().push(i);
            }
        }
    }
    for r in &ir.relations {
        if !matches!(
            r.relation_type.as_str(),
            "CITIZEN_OF" | "WITHIN" | "LOCATED_IN"
        ) {
            continue;
        }
        let (Some(&si), Some(&ti)) = (idx.get(r.source_id.as_str()), idx.get(r.target_id.as_str()))
        else {
            continue;
        };
        if let Some(tg) = demonym_group_id(&entity_name(&ir.entities[ti])) {
            if let Some(peers) = by_grp.get(&tg) {
                for &peer in peers {
                    if peer != ti && peer != si {
                        let k = (r.relation_type.clone(), si, peer);
                        if !linked.contains(&k) {
                            coproj.insert(k);
                        }
                    }
                }
            }
        }
        if r.relation_type == "WITHIN" {
            if let Some(sg) = demonym_group_id(&entity_name(&ir.entities[si])) {
                if let Some(peers) = by_grp.get(&sg) {
                    for &peer in peers {
                        if peer != si && peer != ti {
                            let k = (r.relation_type.clone(), peer, ti);
                            if !linked.contains(&k) {
                                coproj.insert(k);
                            }
                        }
                    }
                }
            }
        }
    }

    let mentions: Vec<Vec<usize>> = ir
        .entities
        .iter()
        .map(|e| glean::mention_sentences(norm_sents, e))
        .collect();
    let names: Vec<String> = ir
        .entities
        .iter()
        .map(|e| norm_name(&entity_name(e)))
        .collect();

    let mut out = Vec::new();
    let target_types = ["WITHIN", "LOCATED_IN", "CITIZEN_OF"];
    for rt in &schema.relation_types {
        if !target_types.contains(&rt.name.as_str()) {
            continue;
        }
        for (si, s) in ir.entities.iter().enumerate() {
            if s.entity_type != rt.source || mentions[si].is_empty() {
                continue;
            }
            for (ti, t) in ir.entities.iter().enumerate() {
                if si == ti || t.entity_type != rt.target || names[si] == names[ti] {
                    continue;
                }
                if linked.contains(&(rt.name.clone(), si, ti)) {
                    continue;
                }
                // Never link two Locations in the exact same country/demonym group with WITHIN!
                if rt.name == "WITHIN" {
                    if let (Some(g1), Some(g2)) = (
                        demonym_group_id(&entity_name(s)),
                        demonym_group_id(&entity_name(t)),
                    ) {
                        if g1 == g2 {
                            continue;
                        }
                    }
                }
                if let Some(sent) = share_sentence_window(norm_sents, s, t, MAX_SENTENCE_GAP) {
                    let gap = mentions[si]
                        .iter()
                        .flat_map(|&a| mentions[ti].iter().map(move |&b| a.abs_diff(b)))
                        .min()
                        .unwrap_or(0);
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
    // Prioritize owl:sameAs co-projections first, then smallest sentence gap!
    out.sort_by_key(|c| {
        let is_cop = coproj.contains(&(c.rel_type.clone(), c.src, c.dst));
        (!is_cop, c.gap, c.sent)
    });
    out.truncate(max_pairs);
    (out, coproj)
}

/// Type-aware nesting check: returns true ONLY if `cand_name` is a proper substring of an
/// existing entity of the **SAME** `entity_type` in every sentence where `cand_name` appears.
/// Unlike `v14`'s `is_nested_in_existing`, this NEVER blocks a `Location` (e.g. `Russian`,
/// `Cuban`) nested inside an `Organization` (`Russian skeleton team`, `Cuban government`).
pub fn is_nested_same_type(
    norm_sents: &[Vec<char>],
    cand_type: &str,
    cand_name: &str,
    existing: &[Entity],
) -> bool {
    let cand_lc = norm_name(cand_name);
    if cand_lc.is_empty() {
        return true;
    }
    let mut props = BTreeMap::new();
    props.insert(
        "name".to_string(),
        serde_json::Value::String(cand_name.to_string()),
    );
    let probe = Entity {
        typed_by_source: false,
        lineage: Default::default(),
        status: None,
        retracted_reason: None,
        id: String::new(),
        entity_type: cand_type.to_string(),
        properties: props,
        aliases: Vec::new(),
        confidence: None,
        provenance: Vec::new(),
    };
    let cand_sents: HashSet<usize> = glean::mention_sentences(norm_sents, &probe)
        .into_iter()
        .collect();
    if cand_sents.is_empty() {
        return true;
    }
    for e in existing {
        if e.entity_type != cand_type {
            continue;
        }
        let mut names = vec![entity_name(e)];
        names.extend(e.aliases.iter().cloned());
        let contains_cand = names.iter().any(|n| {
            let nl = norm_name(n);
            nl.len() > cand_lc.len() && nl.contains(&cand_lc)
        });
        if contains_cand {
            let host_sents: HashSet<usize> = glean::mention_sentences(norm_sents, e)
                .into_iter()
                .collect();
            if cand_sents.is_subset(&host_sents) {
                return true;
            }
        }
    }
    false
}

/// Build fused `Coherent` relations using per-relation-type calibrated Jev thresholds.
#[allow(clippy::too_many_arguments)]
pub fn build_coherent_relations(
    entities: &[Entity],
    rels_a: &HashSet<(String, usize, usize)>,
    rels_b: &HashSet<(String, usize, usize)>,
    jev_rels: &HashMap<(String, usize, usize), f64>,
    schema: &OntologySchema,
    raw_sents: &[String],
    norm_sents: &[Vec<char>],
    thresh: &CoherentRelThresholds,
) -> Vec<Relation> {
    let schema_rels: HashMap<&str, (&str, &str)> = schema
        .relation_types
        .iter()
        .map(|r| (r.name.as_str(), (r.source.as_str(), r.target.as_str())))
        .collect();

    let mut all_keys: Vec<(String, usize, usize)> = rels_a.union(rels_b).cloned().collect();
    all_keys.sort();

    let mut out = Vec::new();
    let mut next_id = 1usize;
    for key in all_keys {
        let (ref rt, si, ti) = key;
        if si == ti || si >= entities.len() || ti >= entities.len() {
            continue;
        }
        let Some(&(exp_s, exp_t)) = schema_rels.get(rt.as_str()) else {
            continue;
        };
        if entities[si].entity_type != exp_s || entities[ti].entity_type != exp_t {
            continue;
        }
        let Some(sidx) =
            share_sentence_window(norm_sents, &entities[si], &entities[ti], MAX_SENTENCE_GAP)
        else {
            continue;
        };
        let in_a = rels_a.contains(&key);
        let in_b = rels_b.contains(&key);
        let p = jev_rels.get(&key).copied().unwrap_or(0.5);
        let keep = match (in_a, in_b) {
            (true, true) => p >= thresh.veto_both(rt),
            (true, false) => p >= thresh.keep_a(rt),
            (false, true) => p >= thresh.admit_b(rt),
            (false, false) => false,
        };
        if !keep {
            continue;
        }
        let mut prov = Provenance::empty(Modality::Text);
        prov.chunk_id = Some(0);
        prov.evidence = raw_sents.get(sidx).cloned();
        out.push(Relation {
            roles: Default::default(),
            lineage: Default::default(),
            status: None,
            retracted_reason: None,
            id: format!("rel_v17c_{next_id}"),
            relation_type: rt.clone(),
            source_id: entities[si].id.clone(),
            target_id: entities[ti].id.clone(),
            properties: BTreeMap::new(),
            confidence: Some(p as f32),
            provenance: vec![prov],
        });
        next_id += 1;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::{ExtractionMeta, ProposedExtensions, SourceMetadata};
    use crate::schema::SchemaMode;

    #[test]
    fn type_aware_nesting_allows_location_inside_org() {
        let text = "He coached the Russian skeleton team and met the Cuban government.";
        let (_, norm_sents) = glean::sentences(text);
        let mut props = BTreeMap::new();
        props.insert(
            "name".to_string(),
            serde_json::Value::String("Russian skeleton team".to_string()),
        );
        let org = Entity {
            typed_by_source: false,
            lineage: Default::default(),
            status: None,
            retracted_reason: None,
            id: "e1".to_string(),
            entity_type: "Organization".to_string(),
            properties: props,
            aliases: vec![],
            confidence: None,
            provenance: vec![],
        };
        assert!(!is_nested_same_type(
            &norm_sents,
            "Location",
            "Russian",
            std::slice::from_ref(&org)
        ));
        assert!(is_nested_same_type(
            &norm_sents,
            "Organization",
            "Russian",
            &[org]
        ));
    }

    #[test]
    fn splits_country_demonym_aliases() {
        let text = "The Canadian team represented Canada at the Games.";
        let (raw_sents, norm_sents) = glean::sentences(text);
        let mut props = BTreeMap::new();
        props.insert(
            "name".to_string(),
            serde_json::Value::String("Canadian".to_string()),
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
                partial: false,
                warnings: Vec::new(),
                input_modality: Modality::Text,
                schema_mode: SchemaMode::Strict,
                extraction_strategy: "grounded_v17".to_string(),
                cache_hit: false,
                provider: String::new(),
                model_used: String::new(),
                elapsed_ms: 0,
                ai_calls: None,
                tokens_in: None,
                tokens_out: None,
                cost_usd: None,
                route: None,
            },
            source: SourceMetadata::default(),
            schema: OntologySchema::default(),
            entities: vec![Entity {
                typed_by_source: false,
                lineage: Default::default(),
                status: None,
                retracted_reason: None,
                id: "e1".to_string(),
                entity_type: "Location".to_string(),
                properties: props,
                aliases: vec!["the Canadian".to_string(), "Canada".to_string()],
                confidence: None,
                provenance: vec![],
            }],
            relations: vec![],
            held: vec![],
            passages: vec![],
            glossary: vec![],
            proposed_extensions: ProposedExtensions::default(),
        };
        let added = split_country_demonym_aliases(&mut ir, &raw_sents, &norm_sents);
        assert_eq!(added, 1);
        assert_eq!(ir.entities.len(), 2);
        assert_eq!(entity_name(&ir.entities[1]), "Canada");
        assert_eq!(ir.entities[0].aliases, vec!["the Canadian".to_string()]);
    }
}
