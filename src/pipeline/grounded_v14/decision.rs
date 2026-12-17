//! TypeSafe Jev (`typesafe/jev-1.14`) System One Decision Model stages and
//! `google/gemini-3-flash-preview` mode-adaptive recall refinement for `grounded_v14`.
//!
//! All stages are schema-driven and language-agnostic:
//! 1. **Discourse Mode Router (`DiscourseMode`)**:
//!    Separates short single-paragraph `Snippet`s (zero-call heuristic) from multi-sentence
//!    documents, then asks `typesafe/jev-1.14` (`choice`) to classify `Coherent` narratives vs.
//!    `Independent` collections of standalone sentences.
//! 2. **Mode-Adaptive Recall Refinement (`google/gemini-3-flash-preview`)**:
//!    - `Coherent`: document-level missed entity (`+E`) and missed relation (`+R`) recovery.
//!    - `Independent`: per-sentence missed entity (`+E`) recovery (no cross-sentence relations).
//!    - `Snippet`: skipped (existing recall is high; focus is precision via Jev).
//! 3. **Jev Calibrated Entity Classifier (`choice` over schema types + `None`)**:
//!    Scores existing and newly proposed entities in parallel batches of up to 20 questions.
//!    Admits new entities only when Jev confirms a schema type with high probability, prunes
//!    high-confidence non-entities, and retypes high-confidence schema type confusions.
//! 4. **Jev Calibrated Relation Verifier (`noul` batch)**:
//!    Enforces same-sentence locality on `Independent` documents, then scores every candidate
//!    relation in parallel batches of up to 20 `noul` questions. Prunes unsupported speculative
//!    co-occurrences and admits newly recovered relations only above calibrated thresholds.

use std::collections::{BTreeMap, HashMap, HashSet};

use crate::ir::{Entity, HeldFact, HeldReason, Modality, OntologyIR, Provenance, Relation};
use crate::pipeline::grounded_v4::closure::canonicalize_person_name;
use crate::pipeline::grounded_v6::hygiene::strip_initial_suffix;
use crate::pipeline::grounded_v7::glean::{self, entity_name, MAX_SENTENCE_GAP};
use crate::provider::{
    StructuredDecisionAnswer, StructuredDecisionQuestion, StructuredDecisionRequest,
};
use crate::schema::OntologySchema;

pub const PROMPT_VERSION_RECALL_COHERENT_V14: &str = "grounded-v14.3-recall-coherent";
pub const PROMPT_VERSION_RECALL_INDEPENDENT_V14: &str = "grounded-v14.3-recall-independent";
pub const PROMPT_VERSION_REL_CRITIC_V14: &str = "grounded-v14.5-rel-critic";
pub const JEV_BATCH_SIZE: usize = 20;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DiscourseMode {
    Snippet,
    Independent,
    Coherent,
}

impl DiscourseMode {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Snippet => "snippet",
            Self::Independent => "independent",
            Self::Coherent => "coherent",
        }
    }
}

/// Zero-call heuristic identifying short single-paragraph snippets before invoking Jev.
pub fn is_snippet_heuristic(text: &str, sentence_count: usize) -> bool {
    if sentence_count <= 2 {
        return true;
    }
    let non_empty_lines = text.lines().filter(|l| !l.trim().is_empty()).count();
    non_empty_lines <= 1 && sentence_count <= 6 && text.chars().count() <= 800
}

/// Build the Jev `choice` request that classifies a multi-sentence document as either
/// a `Coherent` narrative or a collection of `Independent` standalone sentences.
pub fn discourse_router_request(model: &str, text: &str) -> StructuredDecisionRequest {
    let mut criteria = BTreeMap::new();
    criteria.insert(
        "coherent".to_string(),
        "A unified multi-sentence narrative, biography, or article about a single main subject where sentences share entities and build on each other.".to_string(),
    );
    criteria.insert(
        "independent".to_string(),
        "A collection of separate, unrelated standalone sentences or news snippets on different topics and subjects rather than one continuous narrative.".to_string(),
    );
    let mut questions = BTreeMap::new();
    questions.insert(
        "discourse_mode".to_string(),
        StructuredDecisionQuestion::Choice {
            instructions: "Is this text a single coherent narrative about one main subject, or a collection of independent unrelated sentences?".to_string(),
            criteria,
        },
    );
    StructuredDecisionRequest {
        model: model.to_string(),
        state: text.to_string(),
        questions,
    }
}

pub fn parse_discourse_mode(answers: &BTreeMap<String, StructuredDecisionAnswer>) -> DiscourseMode {
    if let Some(ans) = answers.get("discourse_mode") {
        if let Some((choice, probs)) = ans.as_choice() {
            let p_ind = probs.get("independent").copied().unwrap_or(0.0);
            if choice == "independent" || p_ind >= 0.55 {
                return DiscourseMode::Independent;
            }
        }
    }
    DiscourseMode::Coherent
}

/// System prompt for `Coherent` mode recall refinement (`google/gemini-3-flash-preview`).
pub fn coherent_recall_system_prompt(schema: &OntologySchema) -> String {
    let mut s = String::from(
        "You are a high-precision Knowledge Graph Recall Auditor for a coherent document.\n\
Given a document's text, already-extracted entities E1..Ek, and already-extracted relations R1..Rm, \
identify ONLY genuinely missed verbatim entities and missed directly-evidenced relations.\n\n\
Schema entity types:\n",
    );
    for et in &schema.entity_types {
        s.push_str(&format!("- {}", et.name));
        if let Some(ref d) = et.description {
            s.push_str(&format!(": {d}"));
        }
        s.push('\n');
    }
    s.push_str("\nSchema relation types (source -> target):\n");
    for rt in &schema.relation_types {
        s.push_str(&format!("- {}({} -> {})", rt.name, rt.source, rt.target));
        if let Some(ref d) = rt.description {
            s.push_str(&format!(": {d}"));
        }
        s.push('\n');
    }
    s.push_str(
        "\nRules:\n\
1. MISSED ENTITIES (`+E|<EntityType>|<exact verbatim span from text>`):\n\
   - Emit ONLY named entities that appear VERBATIM in the text and are missing from E1..Ek \
(including missed people, organizations, acronyms, geographic places, standalone nationalities/demonyms, \
or distinct official/translated organization names).\n\
   - Do NOT emit creative works (books, songs, albums, films, TV shows), awards, events, dates, or generic phrases.\n\
   - Do NOT duplicate an entity already in E1..Ek (including its aliases).\n\
2. MISSED RELATIONS (`+R|<RelationType>|<exact source name>|<exact target name>`):\n\
   - Emit ONLY schema-valid relations directly stated or clearly entailed by the text that are missing from R1..Rm.\n\
   - Both source and target must be either in E1..Ek or emitted in your `+E` lines above.\n\
   - Pay special attention to missed containment (`WITHIN`), nationality (`CITIZEN_OF`), \
organization location (`LOCATED_IN`), employment/membership (`WORKS_FOR`), birth/death place (`BORN_IN`, `DIED_IN`), \
education (`EDUCATED_AT`), founding (`FOUNDED_BY`), and sub-unit/coalition membership (`SUBSIDIARY_OF`).\n\
\nOutput ONLY lines of the form:\n\
+E|<EntityType>|<exact verbatim name>\n\
+R|<RelationType>|<source name>|<target name>\n\
Or `NONE` if nothing is missing.\n",
    );
    s
}

/// System prompt for Stage-3D Same-Sentence Relation Precision Critic (`google/gemini-3-flash-preview`)
/// on `Independent` and `Snippet` documents.
pub fn relation_critic_system_prompt(schema: &OntologySchema, mode: DiscourseMode) -> String {
    let mut s = String::from(
        "You are a strict Relation Precision Auditor.\n\
Given numbered sentences, extracted entities E1..Ek, and candidate relations R1..Rm, \
output `-R|R<n>` for EVERY relation that should be REMOVED because it is NOT directly and explicitly \
stated in the same sentence.\n\n\
Schema relation types (source -> target):\n",
    );
    for rt in &schema.relation_types {
        s.push_str(&format!("- {}({} -> {})", rt.name, rt.source, rt.target));
        if let Some(ref d) = rt.description {
            s.push_str(&format!(": {d}"));
        }
        s.push('\n');
    }
    s.push_str(
        "\nRemove `-R|R<n>` if:\n\
1. The relation is merely inferred from co-occurrence (e.g., an org or person mentioned in the same sentence \
as a country/city without explicitly stating `LOCATED_IN`, `CITIZEN_OF`, `BORN_IN`, or `FOUNDED_BY`).\n\
2. The relation has the wrong relation type or reversed direction.\n\
3. The two entities are not directly linked by that predicate in the sentence.\n",
    );
    if mode == DiscourseMode::Snippet {
        s.push_str(
            "4. The relation is a redundant indirect/transitive containment jump or a background biographical \
detail not directly asserted as a primary relation of the snippet.\n",
        );
    }
    s.push_str(
        "\nKEEP relations that ARE explicitly stated in the sentence (e.g., explicit membership/employment \
`WORKS_FOR`, explicit coalition/sub-unit `SUBSIDIARY_OF`, explicit `City, Country` or `in X` `WITHIN`, \
explicit `based/located in` `LOCATED_IN`, explicit nationality `CITIZEN_OF`).\n\
\nOutput ONLY lines of the form:\n\
-R|R<n>\n\
Or `OK` if all candidate relations are explicitly stated.\n",
    );
    s
}

/// Parse `-R|R<n>` indices (0-based) from Stage-3D Relation Precision Critic output.
pub fn parse_critic_removals(raw: &str) -> HashSet<usize> {
    let mut out = HashSet::new();
    for line in raw.lines() {
        let l = line.trim().trim_start_matches(['*', '`', ' ']).trim();
        if l.is_empty() || l.eq_ignore_ascii_case("OK") || l.eq_ignore_ascii_case("NONE") {
            continue;
        }
        let parts: Vec<&str> = l.split('|').map(str::trim).collect();
        if parts.len() >= 2 && parts[0] == "-R" {
            let num = parts[1].trim().trim_start_matches(['R', 'r']);
            if let Ok(n) = num.parse::<usize>() {
                if n > 0 {
                    out.insert(n - 1);
                }
            }
        }
    }
    out
}

/// System prompt for `Independent` mode per-sentence entity recall (`google/gemini-3-flash-preview`).
pub fn independent_recall_system_prompt(schema: &OntologySchema) -> String {
    let mut s = String::from(
        "You are a precision Named Entity Recall Auditor for a set of independent sentences.\n\
Given numbered sentences and already-extracted entities E1..Ek, find ONLY missed named entities \
that appear VERBATIM in any sentence.\n\n\
Schema entity types:\n",
    );
    for et in &schema.entity_types {
        s.push_str(&format!("- {}", et.name));
        if let Some(ref d) = et.description {
            s.push_str(&format!(": {d}"));
        }
        s.push('\n');
    }
    s.push_str(
        "\nRules:\n\
- Check EACH sentence independently for missed named entities matching the schema types.\n\
- Pay special attention to short acronyms/abbreviations of organizations or political parties, \
named government bodies/parliaments/teams, named people, and named locations/facilities.\n\
- Copy each entity name VERBATIM as it appears in the sentence (exact spelling and script).\n\
- Do NOT emit creative works (books, songs, albums, movies), awards, events, dates, numbers, \
or entities already in E1..Ek.\n\
- Do NOT output any relations.\n\
\nOutput ONLY lines of the form:\n\
+E|<EntityType>|<exact verbatim name>\n\
Or `NONE` if nothing is missing.\n",
    );
    s
}

pub fn recall_user_prompt(
    sentences: &[String],
    entities: &[(String, String, Vec<String>)],
    relations: &[(String, usize, usize)],
    include_relations: bool,
) -> String {
    let mut u = String::with_capacity(1024);
    u.push_str("Sentences:\n");
    for (i, s) in sentences.iter().enumerate() {
        u.push_str(&format!("[S{}] {}\n", i + 1, s));
    }
    u.push_str("\nAlready-extracted entities:\n");
    if entities.is_empty() {
        u.push_str("(none)\n");
    } else {
        for (i, (ty, name, aliases)) in entities.iter().enumerate() {
            u.push_str(&format!("E{}|{}|{}", i + 1, ty, name));
            if !aliases.is_empty() {
                u.push_str(&format!("|aka {}", aliases.join("; ")));
            }
            u.push('\n');
        }
    }
    if include_relations {
        u.push_str("\nAlready-extracted relations:\n");
        if relations.is_empty() {
            u.push_str("(none)\n");
        } else {
            for (i, (ty, s, t)) in relations.iter().enumerate() {
                u.push_str(&format!("R{}|{}|E{}|E{}\n", i + 1, ty, s + 1, t + 1));
            }
        }
    }
    u
}

#[derive(Debug, Default, PartialEq, Eq)]
pub struct ParsedRecallDelta {
    pub add_entities: Vec<(String, String)>,
    pub add_relations: Vec<(String, String, String)>,
}

pub fn parse_recall_delta(raw: &str) -> ParsedRecallDelta {
    let mut out = ParsedRecallDelta::default();
    for line in raw.lines() {
        let l = line.trim().trim_start_matches(['-', '*', ' ']).trim();
        if l.is_empty() || l.eq_ignore_ascii_case("NONE") || l.eq_ignore_ascii_case("OK") {
            continue;
        }
        let parts: Vec<&str> = l.split('|').map(|p| p.trim()).collect();
        if parts.len() >= 3 && parts[0] == "+E" {
            let ty = parts[1].to_string();
            let name = parts[2].to_string();
            if !ty.is_empty() && !name.is_empty() {
                out.add_entities.push((ty, name));
            }
        } else if parts.len() >= 4 && parts[0] == "+R" {
            let rt = parts[1].to_string();
            let src = parts[2].to_string();
            let dst = parts[3].to_string();
            if !rt.is_empty() && !src.is_empty() && !dst.is_empty() {
                out.add_relations.push((rt, src, dst));
            }
        }
    }
    out
}

fn entity_type_criterion(name: &str, desc: Option<&str>) -> String {
    match name {
        "Person" => "A named human individual, fictional character, or named solo musical artist (not a generic noun, title, or band).".to_string(),
        "Organization" => "A named company, political party, government body, ministry, law-enforcement agency, university, military unit, band, sports team, museum/cultural institution, or organization (NOT a geographic place, country, historical kingdom, or empire).".to_string(),
        "Location" => "A named geographic place, country, city, state, region, historical empire or kingdom, landmark, arena/station, or nationality/demonym.".to_string(),
        _ => {
            if let Some(d) = desc {
                if !d.trim().is_empty() {
                    return d.trim().to_string();
                }
            }
            format!("A named entity of type {name}.")
        }
    }
}

/// Build batched Jev `choice` requests to classify candidate entities into schema entity types or `"None"`.
pub fn entity_classifier_requests(
    model: &str,
    text: &str,
    schema: &OntologySchema,
    candidates: &[(usize, String, String)], // (candidate_id, proposed_type, name)
) -> Vec<StructuredDecisionRequest> {
    let mut criteria = BTreeMap::new();
    for et in &schema.entity_types {
        criteria.insert(
            et.name.clone(),
            entity_type_criterion(&et.name, et.description.as_deref()),
        );
    }
    criteria.insert(
        "None".to_string(),
        "Not a valid instance of any schema entity type above (e.g. a creative work, song, book, album, movie, TV show, award, event, scientific term, date, or generic non-entity phrase).".to_string(),
    );

    let mut reqs = Vec::new();
    for chunk in candidates.chunks(JEV_BATCH_SIZE) {
        let mut questions = BTreeMap::new();
        for (cid, _ty, name) in chunk {
            questions.insert(
                format!("e_{cid}"),
                StructuredDecisionQuestion::Choice {
                    instructions: format!(
                        "In this text, what entity type is '{name}'? Choose 'None' if it is not a named entity of the listed types."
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

/// Build batched Jev `noul` requests to verify candidate relations against the source text.
pub fn relation_verifier_requests(
    model: &str,
    text: &str,
    schema: &OntologySchema,
    candidates: &[(usize, String, String, String)], // (candidate_id, rel_type, src_name, dst_name)
) -> Vec<StructuredDecisionRequest> {
    let desc_map: HashMap<&str, String> = schema
        .relation_types
        .iter()
        .map(|rt| {
            let d = rt
                .description
                .as_deref()
                .filter(|s| !s.trim().is_empty())
                .map(|s| format!(" ({})", s.trim()))
                .unwrap_or_default();
            (rt.name.as_str(), d)
        })
        .collect();

    let mut reqs = Vec::new();
    for chunk in candidates.chunks(JEV_BATCH_SIZE) {
        let mut questions = BTreeMap::new();
        for (cid, rt, src, dst) in chunk {
            let desc = desc_map.get(rt.as_str()).cloned().unwrap_or_default();
            questions.insert(
                format!("r_{cid}"),
                StructuredDecisionQuestion::Noul {
                    instructions: format!(
                        "Does the text directly state or unambiguously entail the directed relation {rt}{desc} from '{src}' to '{dst}'? Answer yes only if the text actually supports this specific relation and direction, not merely because both appear in the text."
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
    reqs
}

#[derive(Debug, Clone, Copy)]
pub struct DecisionThresholds {
    /// Minimum Jev probability on the chosen schema type to admit a newly proposed `+E`.
    pub new_entity_min_prob: f64,
    /// Maximum Jev `P(None)` allowed to admit a newly proposed `+E`.
    pub new_entity_max_none_prob: f64,
    /// Minimum Jev `P(None)` to prune an existing entity (by discourse mode).
    pub existing_entity_drop_coherent: f64,
    pub existing_entity_drop_independent: f64,
    pub existing_entity_drop_snippet: f64,
    /// Minimum Jev `P(new_type)` to retype an existing entity when `P(old_type) <= 0.08`.
    pub entity_retype_min_prob: f64,
    /// Minimum Jev `noul` probability to KEEP an existing relation (by discourse mode).
    pub existing_rel_keep_coherent: f64,
    pub existing_rel_keep_independent: f64,
    pub existing_rel_keep_snippet: f64,
    /// Minimum Jev `noul` probability to ADMIT a newly proposed `+R` on `Coherent`.
    pub new_rel_min_prob: f64,
}

impl Default for DecisionThresholds {
    fn default() -> Self {
        Self {
            new_entity_min_prob: 0.80,
            new_entity_max_none_prob: 0.15,
            existing_entity_drop_coherent: 0.85,
            existing_entity_drop_independent: 0.78,
            existing_entity_drop_snippet: 0.20,
            entity_retype_min_prob: 0.85,
            existing_rel_keep_coherent: 0.12,
            existing_rel_keep_independent: 0.92,
            existing_rel_keep_snippet: 0.60,
            new_rel_min_prob: 0.25,
        }
    }
}

impl DecisionThresholds {
    pub fn entity_drop_for(&self, mode: DiscourseMode) -> f64 {
        match mode {
            DiscourseMode::Coherent => self.existing_entity_drop_coherent,
            DiscourseMode::Independent => self.existing_entity_drop_independent,
            DiscourseMode::Snippet => self.existing_entity_drop_snippet,
        }
    }

    pub fn rel_keep_for(&self, mode: DiscourseMode) -> f64 {
        match mode {
            DiscourseMode::Coherent => self.existing_rel_keep_coherent,
            DiscourseMode::Independent => self.existing_rel_keep_independent,
            DiscourseMode::Snippet => self.existing_rel_keep_snippet,
        }
    }
}

#[derive(Debug, Default, Clone, Copy)]
pub struct V14StageReport {
    pub mode: Option<DiscourseMode>,
    pub added_entities: usize,
    pub pruned_entities: usize,
    pub retyped_entities: usize,
    pub cross_sent_pruned_relations: usize,
    pub jev_pruned_relations: usize,
    pub added_relations: usize,
}

/// Normalize a name for deduplication lookup.
pub fn norm_name(s: &str) -> String {
    s.trim()
        .to_lowercase()
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

/// Check if an entity name appears verbatim in `norm_sents` via `glean::mention_sentences`.
pub fn is_grounded_name(norm_sents: &[Vec<char>], name: &str) -> Option<usize> {
    let mut props = BTreeMap::new();
    props.insert(
        "name".to_string(),
        serde_json::Value::String(name.to_string()),
    );
    let probe = Entity {
        typed_by_source: false,
        lineage: Default::default(),
        status: None,
        retracted_reason: None,
        id: String::new(),
        entity_type: String::new(),
        properties: props,
        aliases: Vec::new(),
        confidence: None,
        provenance: Vec::new(),
    };
    glean::mention_sentences(norm_sents, &probe)
        .first()
        .copied()
}

/// Check if two entities co-occur within `max_gap` sentences (0 = same sentence).
pub fn share_sentence_window(
    norm_sents: &[Vec<char>],
    src: &Entity,
    dst: &Entity,
    max_gap: usize,
) -> Option<usize> {
    let sm = glean::mention_sentences(norm_sents, src);
    let dm = glean::mention_sentences(norm_sents, dst);
    let mut best: Option<(usize, usize)> = None;
    for &si in &sm {
        for &di in &dm {
            let gap = si.abs_diff(di);
            if gap <= max_gap {
                match best {
                    None => best = Some((gap, si.min(di))),
                    Some((bg, _)) if gap < bg => best = Some((gap, si.min(di))),
                    _ => {}
                }
            }
        }
    }
    best.map(|(_, sidx)| sidx)
}

fn text_provenance(quote: Option<String>) -> Provenance {
    let mut p = Provenance::empty(Modality::Text);
    p.chunk_id = Some(0);
    p.evidence = quote;
    p
}

/// Returns true if `cand_norm` is a proper substring of an already-extracted longer entity name
/// (or alias) AND every sentence where `cand_norm` appears also contains that longer entity.
fn is_nested_in_existing(
    norm_sents: &[Vec<char>],
    cand_name: &str,
    existing_entities: &[Entity],
) -> bool {
    let cand_lc = norm_name(cand_name);
    if cand_lc.is_empty() {
        return true;
    }
    let mut cand_props = BTreeMap::new();
    cand_props.insert(
        "name".to_string(),
        serde_json::Value::String(cand_name.to_string()),
    );
    let probe = Entity {
        typed_by_source: false,
        lineage: Default::default(),
        status: None,
        retracted_reason: None,
        id: String::new(),
        entity_type: String::new(),
        properties: cand_props,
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
    for e in existing_entities {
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

/// Apply Jev entity classification decisions (pruning, retyping, and admitting new `+E`).
pub fn apply_entity_decisions(
    ir: &mut OntologyIR,
    schema: &OntologySchema,
    norm_sents: &[Vec<char>],
    raw_sents: &[String],
    mode: DiscourseMode,
    existing_ids: &[usize],              // indices into ir.entities
    new_candidates: &[(String, String)], // (proposed_type, verbatim_name)
    answers: &BTreeMap<String, StructuredDecisionAnswer>,
    thresholds: &DecisionThresholds,
    report: &mut V14StageReport,
) {
    let valid_types: HashSet<&str> = schema
        .entity_types
        .iter()
        .map(|e| e.name.as_str())
        .collect();
    let drop_thresh = thresholds.entity_drop_for(mode);

    let mut to_remove_entity_ids: HashSet<String> = HashSet::new();
    for (k, &eidx) in existing_ids.iter().enumerate() {
        let key = format!("e_{k}");
        let Some(ans) = answers.get(&key) else {
            continue;
        };
        let Some((choice, probs)) = ans.as_choice() else {
            continue;
        };
        let p_none = probs.get("None").copied().unwrap_or(0.0);
        if p_none >= drop_thresh {
            let e = &ir.entities[eidx];
            to_remove_entity_ids.insert(e.id.clone());
            ir.held.push(HeldFact {
                ends: Default::default(),
                detail: None,
                kind: "entity".to_string(),
                fact_type: e.entity_type.clone(),
                name: entity_name(e),
                reason: HeldReason::LowAgreement,
                confidence: Some((1.0 - p_none) as f32),
                provenance: e.provenance.first().cloned(),
            });
            report.pruned_entities += 1;
            continue;
        }
        if choice != "None" && valid_types.contains(choice) {
            let e = &mut ir.entities[eidx];
            if e.entity_type != choice {
                let p_new = probs.get(choice).copied().unwrap_or(0.0);
                let p_old = probs.get(&e.entity_type).copied().unwrap_or(0.0);
                if p_new >= thresholds.entity_retype_min_prob && p_old <= 0.15 {
                    e.entity_type = choice.to_string();
                    e.typed_by_source = false;
                    report.retyped_entities += 1;
                }
            }
        }
    }

    if !to_remove_entity_ids.is_empty() {
        ir.entities
            .retain(|e| !to_remove_entity_ids.contains(&e.id));
        ir.relations.retain(|r| {
            !to_remove_entity_ids.contains(&r.source_id)
                && !to_remove_entity_ids.contains(&r.target_id)
        });
    }

    // Track existing normalized names/aliases to avoid duplicates when adding new entities.
    let mut known_names: HashSet<String> = HashSet::new();
    for e in &ir.entities {
        known_names.insert(norm_name(&entity_name(e)));
        for a in &e.aliases {
            known_names.insert(norm_name(a));
        }
    }

    let base_cid = existing_ids.len();
    let mut next_ent_num = ir.entities.len() + 1;
    for (j, (proposed_ty, name)) in new_candidates.iter().enumerate() {
        let key = format!("e_{}", base_cid + j);
        let Some(ans) = answers.get(&key) else {
            continue;
        };
        let Some((choice, probs)) = ans.as_choice() else {
            continue;
        };
        let p_none = probs.get("None").copied().unwrap_or(0.0);
        let p_choice = probs.get(choice).copied().unwrap_or(0.0);
        if choice == "None"
            || !valid_types.contains(choice)
            || p_choice < thresholds.new_entity_min_prob
            || p_none > thresholds.new_entity_max_none_prob
        {
            continue;
        }
        let final_ty = if valid_types.contains(choice) {
            choice.to_string()
        } else if valid_types.contains(proposed_ty.as_str()) {
            proposed_ty.clone()
        } else {
            continue;
        };
        let mut clean_name = name.clone();
        if final_ty == "Person" {
            if let Some(stripped) = strip_initial_suffix(&clean_name) {
                if is_grounded_name(norm_sents, &stripped).is_some() {
                    clean_name = stripped;
                }
            } else {
                let (canon, removed) = canonicalize_person_name(&final_ty, &clean_name);
                if removed > 0 && is_grounded_name(norm_sents, &canon).is_some() {
                    clean_name = canon;
                }
            }
        }
        let nn = norm_name(&clean_name);
        if nn.is_empty() || !known_names.insert(nn) {
            continue;
        }
        if is_nested_in_existing(norm_sents, &clean_name, &ir.entities) {
            continue;
        }
        let Some(sidx) = is_grounded_name(norm_sents, &clean_name) else {
            continue;
        };
        let mut props = BTreeMap::new();
        props.insert("name".to_string(), serde_json::Value::String(clean_name));
        let mut id = format!("ent_v14_{next_ent_num}");
        while ir.entities.iter().any(|e| e.id == id) {
            next_ent_num += 1;
            id = format!("ent_v14_{next_ent_num}");
        }
        next_ent_num += 1;
        let quote = raw_sents.get(sidx).cloned();
        ir.entities.push(Entity {
            typed_by_source: false,
            lineage: Default::default(),
            status: None,
            retracted_reason: None,
            id,
            entity_type: final_ty,
            properties: props,
            aliases: Vec::new(),
            confidence: Some(p_choice as f32),
            provenance: vec![text_provenance(quote)],
        });
        report.added_entities += 1;
    }
}

/// Prune cross-sentence relations on `Independent` documents (zero AI calls).
pub fn prune_cross_sentence_relations(
    ir: &mut OntologyIR,
    norm_sents: &[Vec<char>],
    report: &mut V14StageReport,
) {
    let ent_map: HashMap<String, usize> = ir
        .entities
        .iter()
        .enumerate()
        .map(|(i, e)| (e.id.clone(), i))
        .collect();
    let mut keep = Vec::with_capacity(ir.relations.len());
    let mut held = Vec::new();
    for r in ir.relations.drain(..) {
        let same_sent = match (ent_map.get(&r.source_id), ent_map.get(&r.target_id)) {
            (Some(&si), Some(&ti)) => {
                share_sentence_window(norm_sents, &ir.entities[si], &ir.entities[ti], 0).is_some()
            }
            _ => false,
        };
        if same_sent {
            keep.push(r);
        } else {
            held.push(HeldFact {
                ends: Default::default(),
                detail: None,
                kind: "relation".to_string(),
                fact_type: r.relation_type.clone(),
                name: format!("{} -> {}", r.source_id, r.target_id),
                reason: HeldReason::LowAgreement,
                confidence: Some(0.0),
                provenance: r.provenance.first().cloned(),
            });
            report.cross_sent_pruned_relations += 1;
        }
    }
    ir.relations = keep;
    ir.held.extend(held);
}

/// Resolve a newly proposed `+R` candidate `(rel_type, src_name, dst_name)` into valid entity IDs
/// and check schema compatibility + 3-sentence grounding locality.
pub fn resolve_proposed_relations(
    ir: &OntologyIR,
    schema: &OntologySchema,
    norm_sents: &[Vec<char>],
    proposed: &[(String, String, String)],
) -> Vec<(String, String, String, String, String, usize)> {
    // Map normalized entity name / alias -> entity index
    let mut name_to_idx: HashMap<String, usize> = HashMap::new();
    for (i, e) in ir.entities.iter().enumerate() {
        name_to_idx.entry(norm_name(&entity_name(e))).or_insert(i);
        for a in &e.aliases {
            name_to_idx.entry(norm_name(a)).or_insert(i);
        }
    }

    let mut existing_triples: HashSet<(String, String, String)> = ir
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

    let mut resolved = Vec::new();
    for (rt_name, src_raw, dst_raw) in proposed {
        let Some(rt_def) = schema.relation_types.iter().find(|r| r.name == *rt_name) else {
            continue;
        };
        let Some(&si) = name_to_idx.get(&norm_name(src_raw)) else {
            continue;
        };
        let Some(&ti) = name_to_idx.get(&norm_name(dst_raw)) else {
            continue;
        };
        if si == ti {
            continue;
        }
        let src = &ir.entities[si];
        let dst = &ir.entities[ti];
        if src.entity_type != rt_def.source || dst.entity_type != rt_def.target {
            continue;
        }
        let key = (rt_name.clone(), src.id.clone(), dst.id.clone());
        if !existing_triples.insert(key) {
            continue;
        }
        let Some(sidx) = share_sentence_window(norm_sents, src, dst, MAX_SENTENCE_GAP) else {
            continue;
        };
        resolved.push((
            rt_name.clone(),
            src.id.clone(),
            dst.id.clone(),
            entity_name(src),
            entity_name(dst),
            sidx,
        ));
    }
    resolved
}

/// Apply Jev `noul` verification decisions to existing and newly proposed relations.
pub fn apply_relation_decisions(
    ir: &mut OntologyIR,
    raw_sents: &[String],
    mode: DiscourseMode,
    existing_count: usize,
    proposed_resolved: &[(String, String, String, String, String, usize)],
    answers: &BTreeMap<String, StructuredDecisionAnswer>,
    thresholds: &DecisionThresholds,
    report: &mut V14StageReport,
) {
    let keep_thresh = thresholds.rel_keep_for(mode);
    let mut keep = Vec::with_capacity(ir.relations.len());
    let mut held = Vec::new();

    for (k, r) in ir.relations.drain(..).enumerate() {
        if k < existing_count {
            let key = format!("r_{k}");
            if let Some(p) = answers.get(&key).and_then(|a| a.as_noul()) {
                // Preserve part-of/coalition SUBSIDIARY_OF (often phrased as coalition/member
                // rather than corporate subsidiary), Coherent document-level WITHIN/CITIZEN_OF,
                // and same-sentence WORKS_FOR/WITHIN on Independent collections unless Jev is
                // strongly negative; apply strict Jev verification to speculative LOCATED_IN etc.
                let eff_thresh = if r.relation_type == "SUBSIDIARY_OF"
                    || (mode == DiscourseMode::Coherent
                        && matches!(r.relation_type.as_str(), "WITHIN" | "CITIZEN_OF"))
                {
                    0.02
                } else if mode == DiscourseMode::Independent
                    && matches!(r.relation_type.as_str(), "WORKS_FOR" | "WITHIN")
                {
                    0.08
                } else {
                    keep_thresh
                };
                if p < eff_thresh {
                    held.push(HeldFact {
                        ends: Default::default(),
                        detail: None,
                        kind: "relation".to_string(),
                        fact_type: r.relation_type.clone(),
                        name: format!("{} -> {}", r.source_id, r.target_id),
                        reason: HeldReason::LowAgreement,
                        confidence: Some(p as f32),
                        provenance: r.provenance.first().cloned(),
                    });
                    report.jev_pruned_relations += 1;
                    continue;
                }
            }
        }
        keep.push(r);
    }
    ir.relations = keep;
    ir.held.extend(held);

    let mut next_rel_num = ir.relations.len() + 1;
    for (j, (rt, src_id, dst_id, _sn, _dn, sidx)) in proposed_resolved.iter().enumerate() {
        let key = format!("r_{}", existing_count + j);
        let Some(p) = answers.get(&key).and_then(|a| a.as_noul()) else {
            continue;
        };
        if p < thresholds.new_rel_min_prob {
            continue;
        }
        let mut id = format!("rel_v14_{next_rel_num}");
        while ir.relations.iter().any(|r| r.id == id) {
            next_rel_num += 1;
            id = format!("rel_v14_{next_rel_num}");
        }
        next_rel_num += 1;
        let quote = raw_sents.get(*sidx).cloned();
        ir.relations.push(Relation {
            roles: Default::default(),
            lineage: Default::default(),
            status: None,
            retracted_reason: None,
            id,
            relation_type: rt.clone(),
            source_id: src_id.clone(),
            target_id: dst_id.clone(),
            properties: BTreeMap::new(),
            confidence: Some(p as f32),
            provenance: vec![text_provenance(quote)],
        });
        report.added_relations += 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_recall_delta_lines() {
        let raw = "\
+E|Organization|SDI
+E|Person|Elder Wills
+R|CITIZEN_OF|Elder Wills|Canada
NONE
";
        let d = parse_recall_delta(raw);
        assert_eq!(d.add_entities.len(), 2);
        assert_eq!(d.add_entities[0], ("Organization".into(), "SDI".into()));
        assert_eq!(d.add_relations.len(), 1);
        assert_eq!(
            d.add_relations[0],
            ("CITIZEN_OF".into(), "Elder Wills".into(), "Canada".into())
        );
    }

    #[test]
    fn snippet_heuristic_detects_short_paragraphs() {
        assert!(is_snippet_heuristic("One sentence here. Two here.", 2));
        assert!(is_snippet_heuristic("One. Two. Three.", 3));
        assert!(!is_snippet_heuristic("A.\n\nB.\n\nC.\n\nD.", 4));
    }
}
