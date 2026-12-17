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
        let ev_l = ev.to_lowercase();
        let sn_l = sn.to_lowercase();
        let tn_l = tn.to_lowercase();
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
}
