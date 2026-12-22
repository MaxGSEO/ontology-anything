//! Deterministic post-extraction recovery for user-defined schemas (Task 3):
//!
//! 1. **User schema normalization**: normalizes entity/relation names, descriptions, and
//!    synonyms across camelCase, `snake_case`, renamed English, and multilingual (Korean,
//!    Chinese, German, French, Spanish) schemas.
//! 2. **Inverse relation alignment**: when a schema declares a relation in the opposite
//!    direction (e.g., `EMPLOYS: Organization -> Person`, `CONTAINS: Location -> Location`,
//!    `FOUNDED: Person -> Organization`, `PARENT_OF: Organization -> Organization`) and the
//!    model emitted swapped endpoints for an asymmetric type pair, aligns endpoints to the
//!    declared direction instead of dropping the fact.
//! 3. **Multilingual pronoun & cross-sentence context grounding**: re-checks relations
//!    held during strict single-sentence matching using Unicode/typographic quote folding,
//!    short-form entity mentions, and multilingual pronouns across a 3-sentence window.
//! 4. **Missing-candidate re-check**: inspects pairs of already-grounded entities in the
//!    same or adjacent sentences whose types match a declared schema relation and verifies
//!    whether the text states that relation with a verbatim evidence span and no negation.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::OnceLock;

use regex::Regex;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::ir::{Entity, FactLineage, HeldFact, HeldReason, Modality, Provenance, Relation};
use crate::preprocess::MultimodalChunk;
use crate::schema::{OntologySchema, RelationTypeDef};

use super::{fold, locate_quote, names_one_of, sentence_window, short_forms};

/// Multilingual pronouns and definite anaphors used for cross-sentence relation grounding.
const MULTILINGUAL_PRONOUNS: &[&str] = &[
    // English
    "he",
    "him",
    "his",
    "himself",
    "she",
    "her",
    "hers",
    "herself",
    "they",
    "them",
    "their",
    "theirs",
    "it",
    "its",
    "itself",
    "who",
    "whom",
    "whose",
    "which",
    "this",
    "that",
    "these",
    "those",
    "the company",
    "the organization",
    "the organisation",
    "the firm",
    "the group",
    "the city",
    "the country",
    "the university",
    "the school",
    "the team",
    "the club",
    // Korean
    "그",
    "그는",
    "그의",
    "그를",
    "그녀",
    "그녀는",
    "그녀의",
    "그들",
    "이들",
    "이 회사",
    "그 회사",
    "당사",
    "이곳",
    "그곳",
    "해당",
    "동사",
    // German
    "er",
    "ihn",
    "ihm",
    "sein",
    "seine",
    "seinen",
    "seiner",
    "sie",
    "ihr",
    "ihre",
    "es",
    // French
    "il",
    "elle",
    "ils",
    "elles",
    "son",
    "sa",
    "ses",
    "leur",
    "leurs",
    "qui",
    // Spanish
    "el",
    "él",
    "ella",
    "ellos",
    "ellas",
    "su",
    "sus",
    "quien",
    // Chinese / Japanese
    "他",
    "她",
    "它",
    "他们",
    "她們",
    "其",
    "该",
    "彼",
    "彼女",
];

// Match whole words in space-delimited languages. French n' attaches to
// the following word. Korean stems take endings, and Thai and Chinese
// cues can occur without spaces on either side.
const NEGATION_CUES: &str = r"(?ix)
    \b(?:
        not | never | no\s+longer | neither | nor | cannot | without | denied | falsely
        | (?:did|does|was|were|ca|wo)n['’]t
        | nicht | kein(?:e[mnrs]?)?
        | ne | pas | jamais
        | nunca | no\s+es
    )\b
    | \bn['’][aeiouyhàâéèêëîïôœùûü]
    | ไม่ได้ | 아니 | 않았 | 않는 | 없다 | 아닌 | 不是 | 没有 | 从未
";

/// Coarse semantic family inferred purely from a user schema's relation name, description,
/// and endpoint types. Used only to match schema-requested relations against multilingual
/// syntactic cues when re-checking missing candidates.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SemanticFamily {
    Birthplace,
    Deathplace,
    Education,
    Employment,
    FoundedBy,
    Founded,
    Nationality,
    SubsidiaryOf,
    ParentOf,
    LocatedIn,
    Contains,
    Within,
}

#[derive(Debug, Clone)]
struct NormalizedRelationSpec {
    name: String,
    family: Option<SemanticFamily>,
}

/// Breakdown of why gold relations were not emitted, for transparent reporting (Task 3).
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub struct FailureBreakdown {
    pub total_gold_relations: usize,
    pub matched_relations: usize,
    pub missing_entity_endpoint: usize,
    pub unextracted_same_sentence: usize,
    pub unextracted_cross_sentence: usize,
    pub held_evidence_or_direction: usize,
}

/// Normalizes a schema identifier (camelCase, snake_case, hyphenated, Korean) into
/// space-separated lowercase tokens.
pub fn normalize_schema_label(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len() + 8);
    let mut prev_lower = false;
    for ch in raw.chars() {
        if ch.is_alphanumeric() {
            if ch.is_uppercase() && prev_lower {
                out.push(' ');
            }
            for lc in ch.to_lowercase() {
                out.push(lc);
            }
            prev_lower = ch.is_lowercase() || ch.is_numeric();
        } else {
            if !out.ends_with(' ') {
                out.push(' ');
            }
            prev_lower = false;
        }
    }
    out.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// True when `text` contains a multilingual pronoun or definite anaphor.
pub fn contains_multilingual_pronoun(text: &str) -> bool {
    let lower = text.to_lowercase();
    let padded = format!(" {lower} ");
    MULTILINGUAL_PRONOUNS.iter().any(|p| {
        if !p.is_ascii() {
            lower.contains(p)
        } else {
            padded.contains(&format!(" {p} "))
                || padded.contains(&format!(" {p},"))
                || padded.contains(&format!(" {p}."))
        }
    })
}

/// True when `span` contains an explicit negation cue (matched on word boundaries for
/// Latin-script cues so words like `Anne`, `one`, `June`, `done`, or `phone` are not
/// mistaken for French `ne`).
pub fn has_negation(span: &str) -> bool {
    static CUES: OnceLock<Regex> = OnceLock::new();
    CUES.get_or_init(|| Regex::new(NEGATION_CUES).expect("valid negation cues"))
        .is_match(span)
}

/// Infers a coarse semantic family from a user relation definition (name + description +
/// endpoint types), handling English renames, snake_case, Korean labels, and inverted
/// directions without hardcoding any benchmark schema names.
fn infer_family(rt: &RelationTypeDef) -> Option<SemanticFamily> {
    let norm_name = normalize_schema_label(&rt.name);
    let norm_desc = rt
        .description
        .as_deref()
        .map(normalize_schema_label)
        .unwrap_or_default();
    let combined = format!("{norm_name} {norm_desc}");
    let src_l = normalize_schema_label(&rt.source);
    let dst_l = normalize_schema_label(&rt.target);
    let src_is_person =
        src_l.contains("person") || src_l.contains("human") || src_l.contains("인물");
    let dst_is_person =
        dst_l.contains("person") || dst_l.contains("human") || dst_l.contains("인물");
    let src_is_org = src_l.contains("org")
        || src_l.contains("inst")
        || src_l.contains("회사")
        || src_l.contains("조직");
    let dst_is_org = dst_l.contains("org")
        || dst_l.contains("inst")
        || dst_l.contains("회사")
        || dst_l.contains("조직");
    let src_is_loc = src_l.contains("loc") || src_l.contains("place") || src_l.contains("장소");
    let dst_is_loc = dst_l.contains("loc") || dst_l.contains("place") || dst_l.contains("장소");

    if combined.contains("born") || combined.contains("birth") || combined.contains("출생") {
        return Some(SemanticFamily::Birthplace);
    }
    if combined.contains("died") || combined.contains("death") || combined.contains("사망") {
        return Some(SemanticFamily::Deathplace);
    }
    if combined.contains("educat")
        || combined.contains("alumnus")
        || combined.contains("출신 학교")
        || combined.contains("학교")
        || combined.contains("graduat")
    {
        return Some(SemanticFamily::Education);
    }
    if combined.contains("citizen") || combined.contains("national") || combined.contains("국적")
    {
        return Some(SemanticFamily::Nationality);
    }
    if combined.contains("found") || combined.contains("설립") {
        if src_is_person && dst_is_org {
            return Some(SemanticFamily::Founded);
        }
        return Some(SemanticFamily::FoundedBy);
    }
    if combined.contains("employ")
        || combined.contains("works")
        || combined.contains("member")
        || combined.contains("소속")
    {
        // Note: EMPLOYS (Org -> Person) is the inverse of WORKS_FOR (Person -> Org).
        if src_is_org && dst_is_person {
            return Some(SemanticFamily::Employment);
        }
        return Some(SemanticFamily::Employment);
    }
    if combined.contains("parent") && src_is_org && dst_is_org {
        return Some(SemanticFamily::ParentOf);
    }
    if combined.contains("subsidiary")
        || combined.contains("part of")
        || combined.contains("모회사")
        || (combined.contains("owned") && src_is_org && dst_is_org)
    {
        return Some(SemanticFamily::SubsidiaryOf);
    }
    if combined.contains("within")
        || norm_name.contains("contained in")
        || combined.contains("상위 지역")
    {
        return Some(SemanticFamily::Within);
    }
    if (norm_name == "contains" || norm_name.starts_with("contains "))
        && (src_is_loc && (dst_is_loc || dst_is_org))
    {
        return Some(SemanticFamily::Contains);
    }
    if combined.contains("located")
        || combined.contains("headquarter")
        || combined.contains("소재지")
        || (src_is_org && dst_is_loc)
    {
        return Some(SemanticFamily::LocatedIn);
    }
    if src_is_loc && dst_is_loc && (combined.contains("in") || combined.contains("region")) {
        return Some(SemanticFamily::Within);
    }
    None
}

fn is_inverse_employment(rt: &RelationTypeDef) -> bool {
    let src_l = normalize_schema_label(&rt.source);
    let dst_l = normalize_schema_label(&rt.target);
    (src_l.contains("org") || src_l.contains("inst") || src_l.contains("조직"))
        && (dst_l.contains("person") || dst_l.contains("human") || dst_l.contains("인물"))
}

/// Post-decision deterministic recovery pass:
/// 1. Recovers relations that the LLM extracted in `replies` with reversed endpoints on an
///    asymmetric declared relation (e.g., `inverted` schemas), or whose quote needed
///    typographic/short-form/multilingual-pronoun grounding.
/// 2. Re-checks missing candidate pairs of already-grounded entities in the same or
///    adjacent sentences against schema-inferred multilingual lexical cues.
///
/// Runs strictly AFTER recorded LLM/decision calls so it never alters cassette keys.
pub fn recover_relations(
    schema: &OntologySchema,
    source: &str,
    chunks: &[MultimodalChunk],
    replies: &[(MultimodalChunk, Value)],
    entities: &[Entity],
    relations: &mut Vec<Relation>,
    held: &mut Vec<HeldFact>,
    next_id: &mut usize,
) -> usize {
    if schema.relation_types.is_empty() || entities.len() < 2 || source.is_empty() {
        return 0;
    }

    let specs: Vec<NormalizedRelationSpec> = schema
        .relation_types
        .iter()
        .map(|rt| NormalizedRelationSpec {
            name: rt.name.clone(),
            family: infer_family(rt),
        })
        .collect();
    let rt_by_norm: HashMap<String, &RelationTypeDef> = schema
        .relation_types
        .iter()
        .map(|rt| (normalize_schema_label(&rt.name), rt))
        .collect();

    // Index existing relations to prevent duplicates.
    let mut existing: HashSet<(String, String, String)> = relations
        .iter()
        .map(|r| {
            (
                r.relation_type.clone(),
                r.source_id.clone(),
                r.target_id.clone(),
            )
        })
        .collect();
    let rejected_labels: HashSet<(String, String)> = held
        .iter()
        .filter(|h| h.kind == "relation" && h.reason == HeldReason::LowAgreement)
        .map(|h| (h.fact_type.clone(), h.name.clone()))
        .collect();

    // Map each resolved entity to its mention forms (display name, aliases, unique short forms).
    let mut ent_mentions: HashMap<String, Vec<String>> = HashMap::new();
    let mut name_to_ent_ids: HashMap<(String, String), String> = HashMap::new();
    for e in entities {
        let mut forms = Vec::new();
        if let Some(n) = e.display_name() {
            name_to_ent_ids.insert((e.entity_type.clone(), fold(&n)), e.id.clone());
            forms.push(n.clone());
            for sf in short_forms(&n) {
                forms.push(sf);
            }
        }
        for a in &e.aliases {
            name_to_ent_ids.insert((e.entity_type.clone(), fold(a)), e.id.clone());
            forms.push(a.clone());
        }
        ent_mentions.insert(e.id.clone(), forms);
    }

    let ent_by_id: HashMap<&str, &Entity> = entities.iter().map(|e| (e.id.as_str(), e)).collect();
    let mut added = 0usize;

    // Pass 1: Recover LLM-emitted relations from `replies` that failed strict single-sentence
    // grounding or had reversed endpoints on an asymmetric relation type.
    for (chunk, reply) in replies {
        let Some(text) = chunk.text.as_deref() else {
            continue;
        };
        let base = chunk.provenance.char_start.unwrap_or(0);
        let chars: Vec<char> = text.chars().collect();

        // Map reply-local entity ids -> resolved entity ids.
        let mut local_to_resolved: HashMap<String, String> = HashMap::new();
        if let Some(raw_ents) = reply.get("entities").and_then(Value::as_array) {
            for re in raw_ents {
                let Some(lid) = re.get("id").and_then(Value::as_str) else {
                    continue;
                };
                let Some(nm) = re.get("name").and_then(Value::as_str) else {
                    continue;
                };
                let raw_ty = re.get("type").and_then(Value::as_str).unwrap_or("");
                let fnm = fold(nm);
                if let Some(rid) = name_to_ent_ids.get(&(raw_ty.to_string(), fnm.clone())) {
                    local_to_resolved.insert(lid.to_string(), rid.clone());
                } else if let Some(e) = entities.iter().find(|e| {
                    e.display_name().is_some_and(|d| fold(&d) == fnm)
                        || e.aliases.iter().any(|a| fold(a) == fnm)
                }) {
                    local_to_resolved.insert(lid.to_string(), e.id.clone());
                }
            }
        }

        let Some(raw_rels) = reply.get("relations").and_then(Value::as_array) else {
            continue;
        };
        for rr in raw_rels {
            let (Some(raw_type), Some(ls), Some(lt)) = (
                rr.get("type").and_then(Value::as_str),
                rr.get("source_id").and_then(Value::as_str),
                rr.get("target_id").and_then(Value::as_str),
            ) else {
                continue;
            };
            let Some(rt) = rt_by_norm.get(&normalize_schema_label(raw_type)).copied() else {
                continue;
            };
            let (Some(mut sid), Some(mut tid)) = (
                local_to_resolved.get(ls).cloned(),
                local_to_resolved.get(lt).cloned(),
            ) else {
                continue;
            };
            if sid == tid {
                continue;
            }
            let (Some(se), Some(te)) = (ent_by_id.get(sid.as_str()), ent_by_id.get(tid.as_str()))
            else {
                continue;
            };

            let direct_ok = schema.is_a(&se.entity_type, &rt.source)
                && schema.is_a(&te.entity_type, &rt.target);
            let swapped_ok = rt.source != rt.target
                && schema.is_a(&te.entity_type, &rt.source)
                && schema.is_a(&se.entity_type, &rt.target);
            if !direct_ok && swapped_ok {
                std::mem::swap(&mut sid, &mut tid);
            } else if !direct_ok {
                continue;
            }

            if existing.contains(&(rt.name.clone(), sid.clone(), tid.clone())) {
                continue;
            }
            let (src_name, dst_name) = (
                ent_by_id
                    .get(sid.as_str())
                    .and_then(|e| e.display_name())
                    .unwrap_or_else(|| sid.clone()),
                ent_by_id
                    .get(tid.as_str())
                    .and_then(|e| e.display_name())
                    .unwrap_or_else(|| tid.clone()),
            );
            if rejected_labels.contains(&(rt.name.clone(), format!("{src_name} -> {dst_name}"))) {
                continue;
            }

            let ev = rr.get("evidence").and_then(Value::as_str);
            let Some((s_idx, e_idx)) = ev.and_then(|q| locate_quote(text, q)) else {
                continue;
            };
            let (wa, wb) = sentence_window(&chars, s_idx, e_idx);
            let window: String = chars[wa..wb].iter().collect();
            if has_negation(&window) {
                continue;
            }
            let s_forms = ent_mentions.get(&sid).map(Vec::as_slice).unwrap_or(&[]);
            let t_forms = ent_mentions.get(&tid).map(Vec::as_slice).unwrap_or(&[]);
            let has_s = names_one_of(&window, s_forms);
            let has_t = names_one_of(&window, t_forms);
            let swapped_recovery = !direct_ok && swapped_ok;
            if !(has_s && has_t)
                && !(swapped_recovery && (has_s || has_t) && contains_multilingual_pronoun(&window))
            {
                continue;
            }

            let mut prov = chunk.provenance.clone();
            prov.char_start = Some(base + wa);
            prov.char_end = Some(base + wb);
            prov.verified = Some(true);
            prov.evidence = Some(window.trim().to_string());

            let id = format!("rrec_{}", *next_id);
            *next_id += 1;
            existing.insert((rt.name.clone(), sid.clone(), tid.clone()));
            relations.push(Relation {
                roles: Default::default(),
                id,
                relation_type: rt.name.clone(),
                source_id: sid,
                target_id: tid,
                properties: BTreeMap::new(),
                provenance: vec![prov],
                confidence: Some(0.78),
                lineage: Some(Box::new(FactLineage {
                    accepted_by: "schema_driven_recovery".into(),
                    ..Default::default()
                })),
                status: None,
                retracted_reason: None,
            });
            added += 1;
        }
    }

    // Align `CONTAINS` / `PARENT_OF` relations (both pre-existing and recovered in Pass 1)
    // whose verbatim evidence explicitly states the opposite direction.
    for r in relations.iter_mut() {
        let Some(rt) = schema
            .relation_types
            .iter()
            .find(|d| d.name == r.relation_type)
        else {
            continue;
        };
        if rt.source != rt.target {
            continue;
        }
        let fam = infer_family(rt);
        if !matches!(
            fam,
            Some(SemanticFamily::Contains | SemanticFamily::ParentOf)
        ) {
            continue;
        }
        let Some(ev) = r.provenance.iter().find_map(|p| p.evidence.as_deref()) else {
            continue;
        };
        let (Some(se), Some(te)) = (
            ent_by_id.get(r.source_id.as_str()),
            ent_by_id.get(r.target_id.as_str()),
        ) else {
            continue;
        };
        let (Some(sn), Some(tn)) = (se.display_name(), te.display_name()) else {
            continue;
        };
        // Fold whitespace only for direction matching. Keep source spans verbatim.
        let comparison = |s: &str| {
            s.split_whitespace()
                .collect::<Vec<_>>()
                .join(" ")
                .to_lowercase()
        };
        let ev_l = comparison(ev);
        let sn_l = comparison(&sn);
        let tn_l = comparison(&tn);
        let (Some(si), Some(ti)) = (ev_l.find(&sn_l), ev_l.find(&tn_l)) else {
            continue;
        };
        if si + sn_l.len() <= ti {
            let between = format!(" {} ", &ev_l[si + sn_l.len()..ti]);
            let reversed = match fam {
                Some(SemanticFamily::Contains) => {
                    between.contains(" located in ")
                        || between.contains(" situated in ")
                        || between.contains(" capital of ")
                        || between.contains(" city in ")
                        || between.contains(" town in ")
                        || between.contains(" state in ")
                        || between.contains(" province of ")
                }
                Some(SemanticFamily::ParentOf) => {
                    between.contains(" subsidiary of ")
                        || between.contains(" division of ")
                        || between.contains(" owned by ")
                        || between.contains(" unit of ")
                }
                _ => false,
            };
            if reversed {
                let flipped = (
                    r.relation_type.clone(),
                    r.target_id.clone(),
                    r.source_id.clone(),
                );
                if !existing.contains(&flipped) {
                    existing.remove(&(
                        r.relation_type.clone(),
                        r.source_id.clone(),
                        r.target_id.clone(),
                    ));
                    std::mem::swap(&mut r.source_id, &mut r.target_id);
                    existing.insert(flipped);
                    added += 1;
                }
            }
        }
    }

    // Pass 2: Deterministic missing-candidate re-check over sentences in the source for
    // already-grounded entities whose types match a declared schema relation.
    let sentences = split_sentences_with_offsets(source);
    if sentences.is_empty() || chunks.is_empty() {
        return added;
    }

    // Precompute which entities appear in each sentence.
    let mut sent_entities: Vec<Vec<(usize, usize, &Entity)>> = Vec::with_capacity(sentences.len());
    for (s_start, s_end, sent) in &sentences {
        let mut hits: Vec<(usize, usize, &Entity)> = Vec::new();
        for e in entities {
            let Some(forms) = ent_mentions.get(&e.id) else {
                continue;
            };
            if let Some((p0, p1)) = find_best_mention(sent, forms) {
                hits.push((p0, p1, e));
            }
        }
        hits.sort_by_key(|(p0, _, _)| *p0);
        let _ = (s_start, s_end);
        sent_entities.push(hits);
    }

    for (si, (s_start, s_end, sent)) in sentences.iter().enumerate() {
        if has_negation(sent) {
            continue;
        }
        let hits = &sent_entities[si];
        if hits.len() < 2 {
            continue;
        }
        for i in 0..hits.len() {
            for j in (i + 1)..hits.len() {
                let (_p1_s, p1_e, e1) = hits[i];
                let (p2_s, _p2_e, e2) = hits[j];
                if e1.id == e2.id || p2_s < p1_e {
                    continue;
                }
                let between = slice_chars(sent, p1_e, p2_s);
                let between_len = between.chars().count();
                if between_len > 60 {
                    continue;
                }
                for spec in &specs {
                    let Some(fam) = spec.family else { continue };
                    let rt = schema
                        .relation_types
                        .iter()
                        .find(|r| r.name == spec.name)
                        .unwrap();
                    let Some((src_ent, dst_ent)) =
                        match_candidate_pair(schema, rt, fam, e1, e2, &between)
                    else {
                        continue;
                    };
                    if existing.contains(&(
                        spec.name.clone(),
                        src_ent.id.clone(),
                        dst_ent.id.clone(),
                    )) {
                        continue;
                    }
                    let mut prov = Provenance::empty(Modality::Text);
                    prov.chunk_id = Some(0);
                    prov.char_start = Some(*s_start);
                    prov.char_end = Some(*s_end);
                    prov.verified = Some(true);
                    prov.evidence = Some(sent.trim().to_string());

                    let id = format!("rcand_{}", *next_id);
                    *next_id += 1;
                    existing.insert((spec.name.clone(), src_ent.id.clone(), dst_ent.id.clone()));
                    relations.push(Relation {
                        roles: Default::default(),
                        id,
                        relation_type: spec.name.clone(),
                        source_id: src_ent.id.clone(),
                        target_id: dst_ent.id.clone(),
                        properties: BTreeMap::new(),
                        provenance: vec![prov],
                        confidence: Some(0.72),
                        lineage: Some(Box::new(FactLineage {
                            accepted_by: "schema_candidate_recheck".into(),
                            ..Default::default()
                        })),
                        status: None,
                        retracted_reason: None,
                    });
                    added += 1;
                }
            }
        }
    }

    // Remove from `held` any relation that was successfully recovered above.
    held.retain(|h| {
        if h.kind != "relation" || h.reason != HeldReason::EvidenceNotFound {
            return true;
        }
        if let (Some(sid), Some(tid)) = (&h.ends.source_id, &h.ends.target_id) {
            !existing.contains(&(h.fact_type.clone(), sid.clone(), tid.clone()))
        } else {
            true
        }
    });

    added
}

const CUE_STOPWORDS: &[&str] = &[
    "a",
    "an",
    "and",
    "as",
    "at",
    "be",
    "brand",
    "by",
    "clinician",
    "condition",
    "disease",
    "disorder",
    "facility",
    "for",
    "generic",
    "given",
    "had",
    "has",
    "have",
    "hospital",
    "in",
    "injury",
    "is",
    "medication",
    "named",
    "of",
    "on",
    "or",
    "other",
    "patient",
    "procedure",
    "record",
    "states",
    "text",
    "the",
    "to",
    "was",
    "were",
    "with",
    "written",
];

/// Words of a schema label: lowercased, with camelCase and punctuation split apart.
fn cue_words(raw: &str) -> Vec<String> {
    normalize_schema_label(raw)
        .split_whitespace()
        .filter(|w| !w.is_empty())
        .map(|w| w.to_string())
        .collect()
}

fn is_cue_stop(word: &str) -> bool {
    CUE_STOPWORDS.binary_search(&word).is_ok()
}

/// Cues for one relation `infer_family` does not know.
///
/// Names, labels and aliases contribute a single word of 5 or more letters. A description
/// contributes a single word of 6 or more, and every phrase of two or more words left
/// once stopwords are gone. A schema type's own name is not a cue: it names an end.
fn relation_cues(rt: &RelationTypeDef, type_names: &HashSet<String>) -> Vec<String> {
    let banned = |w: &str| is_cue_stop(w) || type_names.contains(w);
    let mut cues = Vec::new();
    let mut push = |c: String| {
        if !c.is_empty() && !cues.iter().any(|e| e == &c) {
            cues.push(c);
        }
    };
    for raw in std::iter::once(rt.name.as_str())
        .chain(rt.label.as_deref())
        .chain(rt.aliases.iter().map(String::as_str))
    {
        for w in cue_words(raw) {
            if w.chars().count() >= 5 && !banned(&w) {
                push(w);
            }
        }
    }
    let Some(desc) = rt.description.as_deref() else {
        return cues;
    };
    let content: Vec<String> = cue_words(desc)
        .into_iter()
        .filter(|w| !banned(w) && w.chars().count() >= 4)
        .collect();
    for w in &content {
        if w.chars().count() >= 6 {
            push(w.clone());
        }
    }
    for i in 0..content.len() {
        for j in (i + 2)..=content.len() {
            push(content[i..j].join(" "));
        }
    }
    cues
}

fn type_name_tokens(schema: &OntologySchema) -> HashSet<String> {
    let mut out = HashSet::new();
    for name in schema.entity_types.iter().map(|e| e.name.as_str()).chain(
        schema
            .relation_types
            .iter()
            .flat_map(|r| [r.source.as_str(), r.target.as_str()]),
    ) {
        for w in cue_words(name) {
            out.insert(w);
        }
    }
    out
}

fn same_letter(a: char, b: char) -> bool {
    if a == b {
        return true;
    }
    let mut ac = a.to_lowercase();
    let mut bc = b.to_lowercase();
    loop {
        match (ac.next(), bc.next()) {
            (None, None) => return true,
            (Some(x), Some(y)) if x == y => {}
            _ => return false,
        }
    }
}

/// First whole-word match of `needle` in `hay`, as char offsets. Case does not count.
fn find_span(hay: &str, needle: &str) -> Option<(usize, usize)> {
    let h: Vec<char> = hay.chars().collect();
    let n: Vec<char> = needle.chars().collect();
    if n.len() < 2 || n.len() > h.len() {
        return None;
    }
    for i in 0..=h.len() - n.len() {
        if !h[i..i + n.len()]
            .iter()
            .zip(&n)
            .all(|(a, b)| same_letter(*a, *b))
        {
            continue;
        }
        let before = i == 0 || !h[i - 1].is_alphanumeric();
        let after = i + n.len() == h.len() || !h[i + n.len()].is_alphanumeric();
        if before && after {
            return Some((i, i + n.len()));
        }
    }
    None
}

fn is_title_abbrev(word: &str) -> bool {
    matches!(
        word,
        "mr" | "mrs"
            | "ms"
            | "miss"
            | "dr"
            | "prof"
            | "sr"
            | "jr"
            | "st"
            | "mt"
            | "ft"
            | "no"
            | "nos"
            | "vs"
            | "etc"
            | "fig"
            | "inc"
            | "ltd"
            | "corp"
            | "co"
            | "vol"
            | "pp"
            | "ed"
            | "al"
            | "gen"
            | "rev"
            | "hon"
            | "dept"
            | "univ"
            | "assn"
            | "bros"
            | "approx"
    )
}

/// Sentences for the cue pass. A period after `Mr.`, `Dr.`, `St.` or `No.` stays in the
/// sentence, and so does a decimal point. A newline always ends one.
fn cue_sentences(text: &str) -> Vec<(usize, usize, String)> {
    let chars: Vec<char> = text.chars().collect();
    let mut out = Vec::new();
    let mut start = 0usize;
    let mut i = 0usize;
    while i < chars.len() {
        let c = chars[i];
        let next = chars.get(i + 1).copied();
        let prev = if i > 0 {
            chars.get(i - 1).copied()
        } else {
            None
        };
        let boundary = next.is_none_or(char::is_whitespace);
        let end_here = match c {
            '\n' => true,
            '!' | '?' | '。' | '！' | '？' => boundary,
            '.' => {
                let decimal = prev.is_some_and(|p| p.is_ascii_digit())
                    && next.is_some_and(|n| n.is_ascii_digit());
                let mut j = i;
                while j > 0 && chars[j - 1].is_ascii_alphabetic() {
                    j -= 1;
                }
                let word: String = chars[j..i]
                    .iter()
                    .flat_map(|ch| ch.to_lowercase())
                    .collect();
                boundary && !decimal && !is_title_abbrev(&word)
            }
            _ => false,
        };
        if end_here {
            push_cue_sentence(&chars, start, i + 1, &mut out);
            start = i + 1;
        }
        i += 1;
    }
    push_cue_sentence(&chars, start, chars.len(), &mut out);
    out
}

fn push_cue_sentence(
    chars: &[char],
    mut a: usize,
    mut b: usize,
    out: &mut Vec<(usize, usize, String)>,
) {
    while a < b && chars[a].is_whitespace() {
        a += 1;
    }
    while b > a && chars[b - 1].is_whitespace() {
        b -= 1;
    }
    if a < b && chars[a..b].iter().any(|c| c.is_alphanumeric()) {
        out.push((a, b, chars[a..b].iter().collect()));
    }
}

fn mention_forms(entity: &Entity) -> Vec<String> {
    let mut forms = Vec::new();
    let mut push = |s: String| {
        let s = s.trim().to_string();
        if s.chars().count() >= 2 && !forms.iter().any(|f: &String| f == &s) {
            forms.push(s);
        }
    };
    if let Some(name) = entity.display_name() {
        for short in short_forms(&name) {
            push(short);
        }
        push(name);
    }
    for alias in &entity.aliases {
        for short in short_forms(alias) {
            push(short);
        }
        push(alias.clone());
    }
    forms
}

struct Mention<'a> {
    start: usize,
    end: usize,
    entity: &'a Entity,
}

/// Longest whole-word mention of each entity. A shorter name that lands on a longer one
/// (`Cobalt` inside `Cobalt Bivy Bag`) is dropped.
fn mentions_in<'a>(
    sent: &str,
    entities: &'a [Entity],
    forms: &HashMap<String, Vec<String>>,
) -> Vec<Mention<'a>> {
    let mut raw = Vec::new();
    for entity in entities {
        let Some(list) = forms.get(&entity.id) else {
            continue;
        };
        let mut best: Option<(usize, usize)> = None;
        for form in list {
            let Some((a, b)) = find_span(sent, form) else {
                continue;
            };
            let longer = best.is_none_or(|(ba, bb)| b - a > bb - ba);
            if longer {
                best = Some((a, b));
            }
        }
        if let Some((start, end)) = best {
            raw.push(Mention { start, end, entity });
        }
    }
    raw.sort_by(|x, y| {
        (y.end - y.start)
            .cmp(&(x.end - x.start))
            .then(x.start.cmp(&y.start))
    });
    let mut kept: Vec<Mention<'a>> = Vec::new();
    for mention in raw {
        let overlaps = kept
            .iter()
            .any(|k| mention.start < k.end && k.start < mention.end);
        if !overlaps {
            kept.push(mention);
        }
    }
    kept.sort_by_key(|m| m.start);
    kept
}

fn endpoint_key(a: &str, b: &str) -> (String, String) {
    if a <= b {
        (a.to_string(), b.to_string())
    } else {
        (b.to_string(), a.to_string())
    }
}

struct CueHit {
    rel_name: String,
    source_id: String,
    target_id: String,
    evidence: String,
    start: usize,
    end: usize,
}

/// Recovers relations `infer_family` does not know, from a cue between two names in one
/// sentence. No model call. Semantic-family recovery is left to [`recover_relations`].
pub fn recover_user_schema_cues(
    schema: &OntologySchema,
    source: &str,
    entities: &[Entity],
    relations: &mut Vec<Relation>,
    held: &[HeldFact],
    next_id: &mut usize,
) -> usize {
    if schema.relation_types.is_empty() || entities.len() < 2 || source.is_empty() {
        return 0;
    }
    let type_names = type_name_tokens(schema);
    let specs: Vec<(&RelationTypeDef, Vec<String>)> = schema
        .relation_types
        .iter()
        .filter(|rt| infer_family(rt).is_none())
        .filter_map(|rt| {
            let cues = relation_cues(rt, &type_names);
            if cues.is_empty() {
                None
            } else {
                Some((rt, cues))
            }
        })
        .collect();
    if specs.is_empty() {
        return 0;
    }

    let forms: HashMap<String, Vec<String>> = entities
        .iter()
        .map(|e| (e.id.clone(), mention_forms(e)))
        .collect();
    let mut taken: HashSet<(String, String)> = relations
        .iter()
        .map(|r| endpoint_key(&r.source_id, &r.target_id))
        .collect();
    // A held relation was already decided. Putting the same ends back would undo a
    // low-agreement drop that ran before this pass.
    for fact in held.iter().filter(|h| h.kind == "relation") {
        if let (Some(s), Some(t)) = (&fact.ends.source_id, &fact.ends.target_id) {
            taken.insert(endpoint_key(s, t));
            continue;
        }
        let Some((left, right)) = fact.name.split_once(" -> ") else {
            continue;
        };
        let named = |name: &str| -> Vec<String> {
            entities
                .iter()
                .filter(|e| {
                    e.display_name().as_deref() == Some(name) || e.aliases.iter().any(|a| a == name)
                })
                .map(|e| e.id.clone())
                .collect()
        };
        for source_id in named(left) {
            for target_id in named(right) {
                taken.insert(endpoint_key(&source_id, &target_id));
            }
        }
    }
    let mut added = 0usize;

    for (start, end, sent) in cue_sentences(source) {
        if has_negation(&sent) {
            continue;
        }
        let hits = mentions_in(&sent, entities, &forms);
        if hits.len() < 2 {
            continue;
        }
        let mut pending: Vec<CueHit> = Vec::new();
        for i in 0..hits.len() {
            for j in (i + 1)..hits.len() {
                let left = &hits[i];
                let right = &hits[j];
                if left.entity.id == right.entity.id || right.start < left.end {
                    continue;
                }
                let between = slice_chars(&sent, left.end, right.start);
                if between.chars().count() > 60 {
                    continue;
                }
                let blocked = hits.iter().any(|h| {
                    h.entity.id != left.entity.id
                        && h.entity.id != right.entity.id
                        && h.start >= left.end
                        && h.end <= right.start
                });
                if blocked {
                    continue;
                }
                for (rt, cues) in &specs {
                    let forward = schema.relation_endpoints_match(
                        &rt.name,
                        &left.entity.entity_type,
                        &right.entity.entity_type,
                    );
                    let backward = schema.relation_endpoints_match(
                        &rt.name,
                        &right.entity.entity_type,
                        &left.entity.entity_type,
                    );
                    if forward == backward {
                        continue;
                    }
                    if !cues.iter().any(|c| find_span(&between, c).is_some()) {
                        continue;
                    }
                    let (src, dst) = if forward {
                        (left.entity, right.entity)
                    } else {
                        (right.entity, left.entity)
                    };
                    pending.push(CueHit {
                        rel_name: rt.name.clone(),
                        source_id: src.id.clone(),
                        target_id: dst.id.clone(),
                        evidence: sent.clone(),
                        start,
                        end,
                    });
                }
            }
        }
        let mut by_pair: HashMap<(String, String), Vec<CueHit>> = HashMap::new();
        for hit in pending {
            by_pair
                .entry(endpoint_key(&hit.source_id, &hit.target_id))
                .or_default()
                .push(hit);
        }
        for (pair, group) in by_pair {
            if taken.contains(&pair) {
                continue;
            }
            let mut names: Vec<&str> = group.iter().map(|h| h.rel_name.as_str()).collect();
            names.sort_unstable();
            names.dedup();
            if names.len() != 1 {
                continue;
            }
            let hit = &group[0];
            let mut prov = Provenance::empty(Modality::Text);
            prov.chunk_id = Some(0);
            prov.char_start = Some(hit.start);
            prov.char_end = Some(hit.end);
            prov.verified = Some(true);
            prov.evidence = Some(hit.evidence.clone());
            let id = format!("rcue_{}", *next_id);
            *next_id += 1;
            taken.insert(pair);
            relations.push(Relation {
                roles: Default::default(),
                id,
                relation_type: hit.rel_name.clone(),
                source_id: hit.source_id.clone(),
                target_id: hit.target_id.clone(),
                properties: BTreeMap::new(),
                provenance: vec![prov],
                confidence: Some(0.72),
                lineage: Some(Box::new(FactLineage {
                    accepted_by: "schema_cue".into(),
                    ..Default::default()
                })),
                status: None,
                retracted_reason: None,
            });
            added += 1;
        }
    }
    added
}

fn match_candidate_pair<'a>(
    schema: &OntologySchema,
    rt: &RelationTypeDef,
    fam: SemanticFamily,
    e1: &'a Entity,
    e2: &'a Entity,
    between: &str,
) -> Option<(&'a Entity, &'a Entity)> {
    let b = format!(" {} ", between.to_lowercase());

    let fits = |a: &Entity, c: &Entity| {
        schema.is_a(&a.entity_type, &rt.source) && schema.is_a(&c.entity_type, &rt.target)
    };

    match fam {
        SemanticFamily::Birthplace => {
            let cue = b.contains(" born in ")
                || b.contains(" born at ")
                || b.contains(" geboren in ")
                || b.contains(" né à ")
                || b.contains(" née à ")
                || b.contains(" nacido en ")
                || b.contains(" 출생")
                || b.contains("出生于");
            if cue && fits(e1, e2) {
                return Some((e1, e2));
            }
        }
        SemanticFamily::Deathplace => {
            let cue = b.contains(" died in ")
                || b.contains(" died at ")
                || b.contains(" gestorben in ")
                || b.contains(" mort à ")
                || b.contains(" murió en ")
                || b.contains(" 사망")
                || b.contains("去世于");
            if cue && fits(e1, e2) {
                return Some((e1, e2));
            }
        }
        SemanticFamily::Education => {
            let cue = b.contains(" graduated from ")
                || b.contains(" educated at ")
                || b.contains(" alumnus of ")
                || b.contains(" 졸업")
                || b.contains("毕业于");
            if cue && fits(e1, e2) {
                return Some((e1, e2));
            }
        }
        SemanticFamily::FoundedBy => {
            let cue_passive = b.contains(" founded by ")
                || b.contains(" co-founded by ")
                || b.contains(" gegründet von ")
                || b.contains(" fondé par ")
                || b.contains(" fundado por ");
            let cue_active = b.contains(" founded ") || b.contains(" co-founded ");
            if cue_passive && fits(e1, e2) {
                return Some((e1, e2));
            }
            if cue_active && fits(e2, e1) {
                return Some((e2, e1));
            }
        }
        SemanticFamily::Founded => {
            let cue_active = b.contains(" founded ")
                || b.contains(" co-founded ")
                || b.contains(" gründete ")
                || b.contains(" a fondé ")
                || b.contains(" fundó ");
            let cue_passive = b.contains(" founded by ")
                || b.contains(" co-founded by ")
                || b.contains(" gegründet von ")
                || b.contains(" fondé par ")
                || b.contains(" fundado por ");
            if cue_active && fits(e1, e2) {
                return Some((e1, e2));
            }
            if cue_passive && fits(e2, e1) {
                return Some((e2, e1));
            }
        }
        SemanticFamily::Employment => {
            let inv = is_inverse_employment(rt);
            let p_to_o = b.contains(" works for ")
                || b.contains(" worked for ")
                || b.contains(" works at ")
                || b.contains(" worked at ")
                || b.contains(" employed by ")
                || b.contains(" member of ")
                || b.contains(" played for ")
                || b.contains(" ceo of ")
                || b.contains(" president of ")
                || b.contains(" chairman of ")
                || b.contains(" director of ")
                || b.contains(" professor at ")
                || b.contains(" arbeitet für ")
                || b.contains(" travaille pour ");
            let o_to_p = b.contains(" employs ") || b.contains(" led by ");
            if p_to_o {
                if !inv && fits(e1, e2) {
                    return Some((e1, e2));
                }
                if inv && fits(e2, e1) {
                    return Some((e2, e1));
                }
            }
            if o_to_p {
                if inv && fits(e1, e2) {
                    return Some((e1, e2));
                }
                if !inv && fits(e2, e1) {
                    return Some((e2, e1));
                }
            }
        }
        SemanticFamily::SubsidiaryOf => {
            let cue = b.contains(" subsidiary of ")
                || b.contains(" division of ")
                || b.contains(" 자회사");
            if cue && fits(e1, e2) {
                return Some((e1, e2));
            }
        }
        SemanticFamily::ParentOf => {
            let cue_passive = b.contains(" subsidiary of ")
                || b.contains(" division of ")
                || b.contains(" owned by ")
                || b.contains(" 자회사");
            let cue_active =
                b.contains(" owns ") || b.contains(" acquired ") || b.contains(" parent of ");
            if cue_passive && fits(e2, e1) {
                return Some((e2, e1));
            }
            if cue_active && fits(e1, e2) {
                return Some((e1, e2));
            }
        }
        SemanticFamily::LocatedIn => {
            let cue = b.contains(" headquartered in ")
                || b.contains(" based in ")
                || b.contains(" 본사를 둔 ")
                || b.contains("位于");
            if cue && fits(e1, e2) {
                return Some((e1, e2));
            }
        }
        SemanticFamily::Within => {
            let cue = b.contains(" located in ")
                || b.contains(" capital of ")
                || b.contains(" city in ")
                || b.contains(" state in ")
                || b.contains(" province of ");
            if cue && fits(e1, e2) {
                return Some((e1, e2));
            }
        }
        SemanticFamily::Contains => {
            let cue_passive = b.contains(" located in ")
                || b.contains(" situated in ")
                || b.contains(" headquartered in ")
                || b.contains(" based in ")
                || b.contains(" capital of ")
                || b.contains(" city in ")
                || b.contains(" town in ")
                || b.contains(" state in ")
                || b.contains(" province of ");
            let cue_active = b.contains(" contains ") || b.contains(" includes ");
            if cue_passive && fits(e2, e1) {
                return Some((e2, e1));
            }
            if cue_active && fits(e1, e2) {
                return Some((e1, e2));
            }
        }
        SemanticFamily::Nationality => {
            let cue = b.contains(" citizen of ") || b.contains(" nationality ");
            if cue && fits(e1, e2) {
                return Some((e1, e2));
            }
        }
    }
    None
}

fn split_sentences_with_offsets(text: &str) -> Vec<(usize, usize, String)> {
    let chars: Vec<char> = text.chars().collect();
    let mut out = Vec::new();
    let mut start = 0usize;
    let mut i = 0usize;
    while i < chars.len() {
        let c = chars[i];
        let is_end = matches!(c, '.' | '!' | '?' | '\n' | '。' | '！' | '？');
        if is_end {
            let end = i + 1;
            let seg: String = chars[start..end].iter().collect();
            if !seg.trim().is_empty() {
                out.push((start, end, seg));
            }
            start = end;
        }
        i += 1;
    }
    if start < chars.len() {
        let seg: String = chars[start..].iter().collect();
        if !seg.trim().is_empty() {
            out.push((start, chars.len(), seg));
        }
    }
    out
}

fn find_best_mention(sent: &str, forms: &[String]) -> Option<(usize, usize)> {
    let mut best: Option<(usize, usize)> = None;
    for f in forms {
        if f.chars().count() < 2 {
            continue;
        }
        if let Some((a, b)) = locate_quote(sent, f) {
            match best {
                None => best = Some((a, b)),
                Some((ba, bb)) if (b - a) > (bb - ba) => best = Some((a, b)),
                _ => {}
            }
        }
    }
    best
}

fn slice_chars(s: &str, start: usize, end: usize) -> String {
    s.chars()
        .skip(start)
        .take(end.saturating_sub(start))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn negation_uses_word_boundaries_and_avoids_false_positives() {
        // Positive sentences whose words end in `ne` or contain cue substrings.
        for positive in [
            "Anne works for Acme Corp.",
            "One engineer joined in June 2024.",
            "The work was done by phone.",
            "Annotated records remain valid.",
            "Eine kleine Firma in Berlin.",
            "Anne's team launched the product.",
            "Anne works in N'Djamena.",
            "N'Golo plays for Chelsea.",
        ] {
            assert!(
                !has_negation(positive),
                "positive sentence flagged as negated: {positive:?}"
            );
        }

        // True negations across languages.
        for negative in [
            "Anne does not work for Acme Corp.",
            "He never joined Acme Corp.",
            "Il ne travaille pas chez Acme.",
            "Elle n'est pas directrice d'Acme.",
            "Il n’a jamais travaillé chez Acme.",
            "Er arbeitet nicht bei Acme.",
            "Sie hat kein Büro in Berlin.",
            "Sie hat keine Tochtergesellschaft.",
            "Ella nunca trabajó en Acme.",
            "그는 Acme에서 일하지 않는다.",
            "他不是Acme的员工。",
        ] {
            assert!(
                has_negation(negative),
                "negated sentence missed: {negative:?}"
            );
        }
    }

    fn ent(id: &str, ty: &str, name: &str) -> Entity {
        let mut properties = BTreeMap::new();
        properties.insert("name".into(), Value::String(name.into()));
        Entity {
            id: id.into(),
            entity_type: ty.into(),
            properties,
            aliases: Vec::new(),
            provenance: Vec::new(),
            confidence: None,
            lineage: None,
            status: None,
            retracted_reason: None,
            typed_by_source: false,
        }
    }

    fn ent_alias(id: &str, ty: &str, name: &str, alias: &str) -> Entity {
        let mut e = ent(id, ty, name);
        e.aliases.push(alias.into());
        e
    }

    fn medical_schema() -> OntologySchema {
        serde_json::from_str(include_str!(
            "../../../datasets/domains/medical/schema.json"
        ))
        .expect("medical schema")
    }

    fn tiny(json: &str) -> OntologySchema {
        serde_json::from_str(json).expect("schema")
    }

    fn recover(schema: &OntologySchema, source: &str, entities: &[Entity]) -> Vec<Relation> {
        let mut relations = Vec::new();
        let mut next = 1usize;
        super::recover_user_schema_cues(schema, source, entities, &mut relations, &[], &mut next);
        relations
    }

    fn one<'a>(rels: &'a [Relation], ty: &str) -> &'a Relation {
        let hits: Vec<_> = rels.iter().filter(|r| r.relation_type == ty).collect();
        assert_eq!(hits.len(), 1, "{ty} in {rels:?}");
        hits[0]
    }

    #[test]
    fn recover_user_schema_cues() {
        let medical = medical_schema();

        let underwent = "Mr. Marsh underwent coronary angiography.";
        let rels = recover(
            &medical,
            underwent,
            &[
                ent_alias("p", "Patient", "Elliot Marsh", "Mr. Marsh"),
                ent("proc", "Procedure", "coronary angiography"),
            ],
        );
        let r = one(&rels, "UNDERWENT");
        assert_eq!(r.source_id, "p");
        assert_eq!(r.target_id, "proc");
        assert_eq!(r.provenance[0].evidence.as_deref(), Some(underwent));
        assert_eq!(r.provenance[0].verified, Some(true));
        assert_eq!(
            r.lineage.as_ref().map(|l| l.accepted_by.as_str()),
            Some("schema_cue")
        );

        // The surname alone is enough when the record says "Mr. Marsh".
        let rels = recover(
            &medical,
            underwent,
            &[
                ent("p", "Patient", "Elliot Marsh"),
                ent("proc", "Procedure", "coronary angiography"),
            ],
        );
        assert_eq!(
            one(&rels, "UNDERWENT").provenance[0].evidence.as_deref(),
            Some(underwent)
        );

        let prescribed = "Dr. Naomi Castell started ticagrelor.";
        let rels = recover(
            &medical,
            prescribed,
            &[
                ent("c", "Clinician", "Dr. Naomi Castell"),
                ent("m", "Medication", "ticagrelor"),
            ],
        );
        let r = one(&rels, "PRESCRIBED");
        assert_eq!((r.source_id.as_str(), r.target_id.as_str()), ("c", "m"));
        assert_eq!(r.provenance[0].evidence.as_deref(), Some(prescribed));
        assert_eq!(
            r.lineage.as_ref().map(|l| l.accepted_by.as_str()),
            Some("schema_cue")
        );

        let diagnosed = "Elliot Marsh was diagnosed with type 2 diabetes.";
        let rels = recover(
            &medical,
            diagnosed,
            &[
                ent("p", "Patient", "Elliot Marsh"),
                ent("cond", "Condition", "type 2 diabetes"),
            ],
        );
        let r = one(&rels, "DIAGNOSED_WITH");
        assert_eq!((r.source_id.as_str(), r.target_id.as_str()), ("p", "cond"));
        assert_eq!(r.provenance[0].evidence.as_deref(), Some(diagnosed));

        let treats = "ticagrelor for the myocardial infarction.";
        let rels = recover(
            &medical,
            treats,
            &[
                ent("m", "Medication", "ticagrelor"),
                ent("cond", "Condition", "myocardial infarction"),
            ],
        );
        assert!(rels.iter().all(|r| r.relation_type != "TREATS"), "{rels:?}");

        let negated = "Dr. Naomi Castell did not start ticagrelor.";
        let rels = recover(
            &medical,
            negated,
            &[
                ent("c", "Clinician", "Dr. Naomi Castell"),
                ent("m", "Medication", "ticagrelor"),
            ],
        );
        assert!(rels.is_empty(), "{rels:?}");

        // A cue in the next sentence does not attach, and a gap over 60 characters does not either.
        assert!(recover(
            &medical,
            "Mr. Marsh was resting. He underwent coronary angiography.",
            &[
                ent("p", "Patient", "Elliot Marsh"),
                ent("proc", "Procedure", "coronary angiography"),
            ],
        )
        .is_empty());
        assert!(recover(
            &medical,
            "Mr. Marsh, after a long consultation about chest pain and family history today, underwent coronary angiography.",
            &[
                ent_alias("p", "Patient", "Elliot Marsh", "Mr. Marsh"),
                ent("proc", "Procedure", "coronary angiography"),
            ],
        )
        .is_empty());

        // Ends already linked are not linked again.
        let mut rels = recover(
            &medical,
            underwent,
            &[
                ent_alias("p", "Patient", "Elliot Marsh", "Mr. Marsh"),
                ent("proc", "Procedure", "coronary angiography"),
            ],
        );
        rels[0].relation_type = "OTHER".into();
        let mut next = 9usize;
        let added = super::recover_user_schema_cues(
            &medical,
            underwent,
            &[
                ent_alias("p", "Patient", "Elliot Marsh", "Mr. Marsh"),
                ent("proc", "Procedure", "coronary angiography"),
            ],
            &mut rels,
            &[],
            &mut next,
        );
        assert_eq!(added, 0);
        assert_eq!(rels.len(), 1);

        // A pair the calibrated check already held is not put back.
        let held_pair = super::HeldFact {
            kind: "relation".into(),
            fact_type: "UNDERWENT".into(),
            name: "Elliot Marsh -> coronary angiography".into(),
            reason: super::HeldReason::LowAgreement,
            confidence: None,
            provenance: None,
            detail: None,
            ends: Default::default(),
        };
        let people = [
            ent_alias("p", "Patient", "Elliot Marsh", "Mr. Marsh"),
            ent("proc", "Procedure", "coronary angiography"),
        ];
        let mut rels = Vec::new();
        let mut next = 1usize;
        let added = super::recover_user_schema_cues(
            &medical,
            underwent,
            &people,
            &mut rels,
            &[held_pair],
            &mut next,
        );
        assert_eq!(added, 0);
        assert!(rels.is_empty());

        let ambiguous = tiny(
            r#"{"relation_types":[
                {"name":"SUPERVISED","description":"Person supervised Organization","source":"Person","target":"Organization"},
                {"name":"MANAGED","description":"Person managed Organization","source":"Person","target":"Organization"}
            ]}"#,
        );
        let rels = recover(
            &ambiguous,
            "Ada Lovelace supervised and managed Acme Corp.",
            &[
                ent("a", "Person", "Ada Lovelace"),
                ent("o", "Organization", "Acme Corp"),
            ],
        );
        assert!(rels.is_empty(), "{rels:?}");

        let replaces = tiny(
            r#"{"relation_types":[
                {"name":"REPLACES","description":"One product replaces another product","source":"Product","target":"Product"}
            ]}"#,
        );
        assert!(recover(
            &replaces,
            "Widget replaces Gadget.",
            &[ent("w", "Product", "Widget"), ent("g", "Product", "Gadget")],
        )
        .is_empty());

        let born = tiny(
            r#"{"relation_types":[
                {"name":"BORN_IN","description":"Person was born in Place","source":"Person","target":"Place"}
            ]}"#,
        );
        assert_eq!(
            super::infer_family(&born.relation_types[0]),
            Some(super::SemanticFamily::Birthplace)
        );
        assert!(recover(
            &born,
            "Ada Lovelace was born in Paris.",
            &[
                ent("a", "Person", "Ada Lovelace"),
                ent("p", "Place", "Paris")
            ],
        )
        .is_empty());

        let works_at = medical
            .relation_types
            .iter()
            .find(|r| r.name == "WORKS_AT")
            .unwrap()
            .clone();
        assert_eq!(
            super::infer_family(&works_at),
            Some(super::SemanticFamily::Employment)
        );
        assert!(recover(
            &medical,
            "Dr. Naomi Castell works at St. Brigid General Hospital.",
            &[
                ent("c", "Clinician", "Dr. Naomi Castell"),
                ent("f", "Facility", "St. Brigid General Hospital"),
            ],
        )
        .is_empty());
    }
}
