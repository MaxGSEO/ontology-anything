//! Mode-adaptive extraction prompts and verbatim-grounded parser for `grounded_v14`
//! (`google/gemini-3-flash-preview`).
//!
//! All prompts are strictly schema-driven and language-agnostic, parameterized only by
//! `OntologySchema` and the Jev-selected `DiscourseMode` (`Coherent`, `Independent`, `Snippet`).

use std::collections::{BTreeMap, HashMap, HashSet};

use crate::ir::{Entity, Modality, OntologyIR, Provenance, Relation};
use crate::pipeline::grounded_v4::closure::{canonicalize_person_name, ClosureTriple};
use crate::pipeline::grounded_v5::closure_v5::{self, ClosureEntity};
use crate::pipeline::grounded_v6::hygiene::strip_initial_suffix;
use crate::pipeline::grounded_v7::glean::{self, entity_name, MAX_SENTENCE_GAP};
use crate::schema::OntologySchema;

use super::decision::{is_grounded_name, norm_name, share_sentence_window, DiscourseMode};

pub const PROMPT_VERSION_EXTRACT_COHERENT_V14: &str = "grounded-v14.3-extract-coherent";
pub const PROMPT_VERSION_EXTRACT_INDEPENDENT_V14: &str = "grounded-v14.4-extract-independent";
pub const PROMPT_VERSION_EXTRACT_SNIPPET_V14: &str = "grounded-v14.3-extract-snippet";

#[derive(Debug, Default)]
pub struct ParsedPrimary {
    pub entities: Vec<(String, String, Vec<String>)>, // (type, name, aliases)
    pub relations: Vec<(String, String, String)>,     // (type, src_name, dst_name)
}

fn append_schema_block(s: &mut String, schema: &OntologySchema) {
    s.push_str("Schema entity types:\n");
    for et in &schema.entity_types {
        s.push_str(&format!("- {}", et.name));
        if let Some(ref d) = et.description {
            s.push_str(&format!(": {d}"));
        }
        s.push('\n');
    }
    if !schema.relation_types.is_empty() {
        s.push_str("\nSchema relation types (source -> target):\n");
        for rt in &schema.relation_types {
            s.push_str(&format!("- {}({} -> {})", rt.name, rt.source, rt.target));
            if let Some(ref d) = rt.description {
                s.push_str(&format!(": {d}"));
            }
            s.push('\n');
        }
    }
}

/// Primary extraction system prompt tailored to `DiscourseMode`.
pub fn primary_system_prompt(schema: &OntologySchema, mode: DiscourseMode) -> String {
    let mut s = String::with_capacity(2048);
    match mode {
        DiscourseMode::Coherent => {
            s.push_str(
                "You are a high-accuracy Knowledge Graph Extractor for a coherent multi-sentence document.\n\
Extract ALL named entities and ALL directly stated or clearly entailed relations that match the schema.\n\n",
            );
            append_schema_block(&mut s, schema);
            s.push_str(
                "\nEntity rules:\n\
1. Copy every entity name VERBATIM as it appears in the text (exact spelling, case, script).\n\
2. Merge coreferent mentions of the SAME entity into ONE line with aliases: `E|<Type>|<canonical verbatim name>|<alias1>; <alias2>`.\n\
3. Include ALL valid schema entities: people, organizations/companies/agencies/universities/military units/political parties/teams/bands, \
and locations (countries, cities, states/provinces, regions, geographic features, physical venues/arenas/stations/museums/libraries, \
historical empires/kingdoms, and standalone nationalities/demonyms when Location includes nationalities).\n\
4. Do NOT extract creative works (books, songs, albums, films, TV shows, journals), awards, events, dates, numbers, or generic common nouns.\n\
\nRelation rules:\n\
1. Extract EVERY schema-valid relation directly stated or clearly entailed anywhere in the document (including across sentences via coreference).\n\
2. Check systematically for:\n\
   - Geographic containment (`WITHIN`): city/town/county/venue/feature -> state/province/country/continent; sub-region -> region/country.\n\
   - Organization location (`LOCATED_IN`): organization/institution/unit/station/team -> city/state/country/nationality.\n\
   - Nationality (`CITIZEN_OF`): person -> country/nationality/demonym.\n\
   - Employment/membership (`WORKS_FOR`), birth/death place (`BORN_IN`, `DIED_IN`), education (`EDUCATED_AT`), founding (`FOUNDED_BY`), \
and sub-unit/division/coalition membership (`SUBSIDIARY_OF`).\n\
3. Keep exact direction (`source -> target`) matching the schema types.\n\
\nOutput ONLY lines in this format (no prose, no markdown fences):\n\
E|<EntityType>|<exact verbatim name>[|<alias1>; <alias2>]\n\
R|<RelationType>|<source name>|<target name>\n",
            );
        }
        DiscourseMode::Independent => {
            s.push_str(
                "You are a precision Named Entity & Same-Sentence Relation Extractor for a collection of independent standalone sentences.\n\
Process EACH numbered sentence [S1], [S2], ... INDEPENDENTLY.\n\n",
            );
            append_schema_block(&mut s, schema);
            s.push_str(
                "\nEntity rules:\n\
1. Extract ALL named entities in each sentence that match the schema types, copying each name VERBATIM from the sentence.\n\
2. Keep contiguous space-separated compound place/address names (written adjacently with NO comma or preposition between them, e.g. 'Country City' or 'City District Street') as ONE single Location entity rather than splitting them.\n\
3. Pay careful attention to:\n\
   - Named people (including solo artists/characters, bare surnames or anonymized initials like 'A'/'B'/'K' when standing for a person, WITHOUT honorifics or job titles attached).\n\
   - Named organizations (companies, political parties, short acronyms like 'SDI'/'ADQ', government bodies, police/law enforcement, ministries, universities, teams, bands, museums/cultural centers).\n\
   - Named locations (countries, cities, regions, landmarks, arenas/airports/stations, historical empires/kingdoms/dynasties treated as territories).\n\
4. Do NOT extract creative works (books, songs, albums, movies, TV shows), awards, events, dates, numbers, or generic common phrases.\n\
\nRelation rules (STRICT SAME-SENTENCE ONLY):\n\
1. NEVER link entities from different sentences.\n\
2. Extract EVERY relation EXPLICITLY stated within a single sentence, especially:\n\
   - `WORKS_FOR`: person is a member, leader, politician, player, artist, or employee of a party, team, band, company, university, or organization.\n\
   - `SUBSIDIARY_OF`: party, group, or unit is a member/part/division of a coalition, alliance, joint list, or parent organization.\n\
   - `WITHIN`: geographic place, territory, or venue explicitly situated in a larger region/city/country.\n\
   - `LOCATED_IN`: organization explicitly based/located/headquartered in a place.\n\
   - `BORN_IN`, `DIED_IN`, `EDUCATED_AT`, `CITIZEN_OF`, `FOUNDED_BY` when explicitly stated.\n\
3. Do NOT guess speculative `LOCATED_IN`, `CITIZEN_OF`, or `FOUNDED_BY` from mere co-occurrence.\n\
4. Keep exact direction (`source -> target`) matching the schema types.\n\
\nOutput ONLY lines in this format (no prose, no markdown fences):\n\
E|<EntityType>|<exact verbatim name>[|<alias1>; <alias2>]\n\
R|<RelationType>|<source name>|<target name>\n",
            );
        }
        DiscourseMode::Snippet => {
            s.push_str(
                "You are a precision-first Knowledge Graph Extractor for a short text snippet.\n\
Extract ONLY core named entities and EXPLICITLY stated relations that match the schema.\n\n",
            );
            append_schema_block(&mut s, schema);
            s.push_str(
                "\nEntity rules:\n\
1. Copy every entity name VERBATIM as it appears in the text (exact spelling, case, script, punctuation).\n\
2. Extract ONLY genuine named entities clearly matching the schema types (people, organizations, locations/countries/cities/regions/venues).\n\
3. Avoid peripheral generic modifiers, adjectival modifiers unless they directly express a stated nationality/origin relation, creative works, awards, events, dates, or generic common nouns.\n\
\nRelation rules (HIGH PRECISION):\n\
1. Extract ONLY relations EXPLICITLY asserted in the snippet between extracted entities.\n\
2. Do NOT over-generate indirect/transitive containment chains or speculative co-occurrence relations.\n\
3. Keep exact direction (`source -> target`) matching the schema types.\n\
\nOutput ONLY lines in this format (no prose, no markdown fences):\n\
E|<EntityType>|<exact verbatim name>[|<alias1>; <alias2>]\n\
R|<RelationType>|<source name>|<target name>\n",
            );
        }
    }
    s
}

pub fn primary_user_prompt(sentences: &[String]) -> String {
    let mut u = String::with_capacity(sentences.len() * 120 + 64);
    u.push_str("Sentences:\n");
    for (i, s) in sentences.iter().enumerate() {
        u.push_str(&format!("[S{}] {}\n", i + 1, s));
    }
    u
}

pub fn parse_primary(raw: &str) -> ParsedPrimary {
    let mut out = ParsedPrimary::default();
    for line in raw.lines() {
        let l = line.trim().trim_start_matches(['-', '*', '`', ' ']).trim();
        if l.is_empty()
            || l.starts_with("```")
            || l.eq_ignore_ascii_case("NONE")
            || l.eq_ignore_ascii_case("OK")
        {
            continue;
        }
        let parts: Vec<&str> = l.split('|').map(str::trim).collect();
        if parts.len() >= 3 && (parts[0] == "E" || parts[0] == "+E") {
            let ty = parts[1].to_string();
            let name = parts[2].to_string();
            if ty.is_empty() || name.is_empty() {
                continue;
            }
            let mut aliases = Vec::new();
            if parts.len() >= 4 && !parts[3].is_empty() {
                let raw_aliases = parts[3]
                    .strip_prefix("aka ")
                    .or_else(|| parts[3].strip_prefix("AKA "))
                    .unwrap_or(parts[3]);
                for a in raw_aliases.split(';') {
                    let a = a.trim();
                    if !a.is_empty() && !a.eq_ignore_ascii_case(&name) {
                        aliases.push(a.to_string());
                    }
                }
            }
            out.entities.push((ty, name, aliases));
        } else if parts.len() >= 4 && (parts[0] == "R" || parts[0] == "+R") {
            let rt = parts[1].to_string();
            let src = parts[2].to_string();
            let dst = parts[3].to_string();
            if !rt.is_empty() && !src.is_empty() && !dst.is_empty() {
                out.relations.push((rt, src, dst));
            }
        }
    }
    out
}

fn text_provenance(quote: Option<String>) -> Provenance {
    let mut p = Provenance::empty(Modality::Text);
    p.chunk_id = Some(0);
    p.evidence = quote;
    p
}

/// Build an initial grounded `OntologyIR` from parsed primary extraction.
/// Every entity is verbatim-grounded in `norm_sents`; every relation is schema-validated
/// and locality-checked (`gap == 0` for `Independent`, `gap <= MAX_SENTENCE_GAP` otherwise).
pub fn build_grounded_ir(
    mut base_ir: OntologyIR,
    schema: &OntologySchema,
    raw_sents: &[String],
    norm_sents: &[Vec<char>],
    mode: DiscourseMode,
    parsed: &ParsedPrimary,
) -> OntologyIR {
    let valid_types: HashSet<&str> = schema
        .entity_types
        .iter()
        .map(|e| e.name.as_str())
        .collect();

    // Map normalized name -> entity index in base_ir.entities
    let mut name_to_idx: HashMap<String, usize> = HashMap::new();
    let mut next_ent = 1usize;

    for (ty, name, aliases) in &parsed.entities {
        if !valid_types.contains(ty.as_str()) {
            continue;
        }
        // Must have verbatim grounding for primary name or at least one alias.
        let primary_sidx = is_grounded_name(norm_sents, name);
        let grounded_aliases: Vec<String> = aliases
            .iter()
            .filter(|a| is_grounded_name(norm_sents, a).is_some())
            .cloned()
            .collect();

        let (canonical_name, final_aliases, sidx) = match primary_sidx {
            Some(si) => {
                if ty == "Person" {
                    if let Some(stripped) = strip_initial_suffix(name) {
                        if is_grounded_name(norm_sents, &stripped).is_some() {
                            (stripped, grounded_aliases, si)
                        } else {
                            (name.clone(), grounded_aliases, si)
                        }
                    } else {
                        let (canon, removed) = canonicalize_person_name(ty, name);
                        if removed > 0 && is_grounded_name(norm_sents, &canon).is_some() {
                            (canon, grounded_aliases, si)
                        } else {
                            (name.clone(), grounded_aliases, si)
                        }
                    }
                } else {
                    (name.clone(), grounded_aliases, si)
                }
            }
            None => {
                // Promote first grounded alias if primary name wasn't verbatim.
                if let Some((first, rest)) = grounded_aliases.split_first() {
                    if let Some(si) = is_grounded_name(norm_sents, first) {
                        (first.clone(), rest.to_vec(), si)
                    } else {
                        continue;
                    }
                } else {
                    continue;
                }
            }
        };

        let nn = norm_name(&canonical_name);
        if nn.is_empty() {
            continue;
        }
        if let Some(&existing_idx) = name_to_idx.get(&nn) {
            // Merge grounded aliases into existing entity if same type.
            if base_ir.entities[existing_idx].entity_type == *ty {
                for a in final_aliases {
                    let an = norm_name(&a);
                    if !an.is_empty() && !name_to_idx.contains_key(&an) {
                        base_ir.entities[existing_idx].aliases.push(a);
                        name_to_idx.insert(an, existing_idx);
                    }
                }
            }
            continue;
        }

        // On Coherent mode, also check if any alias already matches an existing entity of same type.
        if mode == DiscourseMode::Coherent {
            let mut merged = false;
            for a in &final_aliases {
                let an = norm_name(a);
                if let Some(&existing_idx) = name_to_idx.get(&an) {
                    if base_ir.entities[existing_idx].entity_type == *ty {
                        base_ir.entities[existing_idx]
                            .aliases
                            .push(canonical_name.clone());
                        name_to_idx.insert(nn.clone(), existing_idx);
                        for a2 in &final_aliases {
                            let an2 = norm_name(a2);
                            if !an2.is_empty() && !name_to_idx.contains_key(&an2) {
                                base_ir.entities[existing_idx].aliases.push(a2.clone());
                                name_to_idx.insert(an2, existing_idx);
                            }
                        }
                        merged = true;
                        break;
                    }
                }
            }
            if merged {
                continue;
            }
        }

        let idx = base_ir.entities.len();
        let mut props = BTreeMap::new();
        props.insert(
            "name".to_string(),
            serde_json::Value::String(canonical_name.clone()),
        );
        let id = format!("ent_{next_ent}");
        next_ent += 1;
        let quote = raw_sents.get(sidx).cloned();
        base_ir.entities.push(Entity {
            typed_by_source: false,
            lineage: Default::default(),
            status: None,
            retracted_reason: None,
            id,
            entity_type: ty.clone(),
            properties: props,
            aliases: final_aliases.clone(),
            confidence: Some(0.90),
            provenance: vec![text_provenance(quote)],
        });
        name_to_idx.insert(nn, idx);
        for a in final_aliases {
            let an = norm_name(&a);
            if !an.is_empty() {
                name_to_idx.entry(an).or_insert(idx);
            }
        }
    }

    // Resolve relations
    let max_gap = if mode == DiscourseMode::Independent {
        0
    } else {
        MAX_SENTENCE_GAP
    };
    let mut seen_rels: HashSet<(String, String, String)> = HashSet::new();
    let mut next_rel = 1usize;

    for (rt_name, src_raw, dst_raw) in &parsed.relations {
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
        let src = &base_ir.entities[si];
        let dst = &base_ir.entities[ti];
        if src.entity_type != rt_def.source || dst.entity_type != rt_def.target {
            continue;
        }
        let key = (rt_name.clone(), src.id.clone(), dst.id.clone());
        if !seen_rels.insert(key) {
            continue;
        }
        let Some(sidx) = share_sentence_window(norm_sents, src, dst, max_gap) else {
            continue;
        };
        let quote = raw_sents.get(sidx).cloned();
        base_ir.relations.push(Relation {
            roles: Default::default(),
            lineage: Default::default(),
            status: None,
            retracted_reason: None,
            id: format!("rel_{next_rel}"),
            relation_type: rt_name.clone(),
            source_id: src.id.clone(),
            target_id: dst.id.clone(),
            properties: BTreeMap::new(),
            confidence: Some(0.90),
            provenance: vec![text_provenance(quote)],
        });
        next_rel += 1;
    }

    base_ir
}

/// Apply `closure_v5` deterministic ontological closure on `Coherent` documents ONLY,
/// strictly gated by 3-sentence grounding locality (`UFR = 0.000%`).
pub fn apply_coherent_closure(
    ir: &mut OntologyIR,
    schema: &OntologySchema,
    raw_sents: &[String],
    norm_sents: &[Vec<char>],
) -> usize {
    if ir.relations.is_empty() || schema.relation_types.is_empty() {
        return 0;
    }
    let id_to_idx: HashMap<String, usize> = ir
        .entities
        .iter()
        .enumerate()
        .map(|(i, e)| (e.id.clone(), i))
        .collect();
    let ent_names: Vec<String> = ir.entities.iter().map(entity_name).collect();
    let closure_entities: Vec<ClosureEntity<'_>> = ir
        .entities
        .iter()
        .enumerate()
        .map(|(i, e)| ClosureEntity {
            ty: e.entity_type.as_str(),
            name: ent_names[i].as_str(),
        })
        .collect();
    let existing: Vec<ClosureTriple> = ir
        .relations
        .iter()
        .filter_map(|r| {
            let &si = id_to_idx.get(&r.source_id)?;
            let &ti = id_to_idx.get(&r.target_id)?;
            Some(ClosureTriple {
                rel_ty: r.relation_type.clone(),
                src: si,
                dst: ti,
            })
        })
        .collect();

    let inferred = closure_v5::compute_closure_v5(schema, &closure_entities, &existing);
    if inferred.is_empty() {
        return 0;
    }

    let mut seen: HashSet<(String, String, String)> = ir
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
    let mut next_rel = ir.relations.len() + 1;
    let mut added = 0usize;
    for (inf, _premises) in inferred {
        if inf.src == inf.dst || inf.src >= ir.entities.len() || inf.dst >= ir.entities.len() {
            continue;
        }
        let src_id = ir.entities[inf.src].id.clone();
        let dst_id = ir.entities[inf.dst].id.clone();
        let key = (inf.rel_ty.clone(), src_id.clone(), dst_id.clone());
        if !seen.insert(key) {
            continue;
        }
        let Some(sidx) = share_sentence_window(
            norm_sents,
            &ir.entities[inf.src],
            &ir.entities[inf.dst],
            MAX_SENTENCE_GAP,
        ) else {
            continue;
        };
        let mut id = format!("rel_c5_{next_rel}");
        while ir.relations.iter().any(|r| r.id == id) {
            next_rel += 1;
            id = format!("rel_c5_{next_rel}");
        }
        next_rel += 1;
        ir.relations.push(Relation {
            roles: Default::default(),
            lineage: Default::default(),
            status: None,
            retracted_reason: None,
            id,
            relation_type: inf.rel_ty,
            source_id: src_id,
            target_id: dst_id,
            properties: BTreeMap::new(),
            confidence: Some(0.82),
            provenance: vec![text_provenance(raw_sents.get(sidx).cloned())],
        });
        added += 1;
    }
    added
}

/// 1-hop transitive `WITHIN` closure on `Snippet` documents (`WITHIN(A,B) ∧ WITHIN(B,C) => WITHIN(A,C)`),
/// strictly grounded within `MAX_SENTENCE_GAP`.
pub fn apply_snippet_within_transitivity(
    ir: &mut OntologyIR,
    schema: &OntologySchema,
    raw_sents: &[String],
    norm_sents: &[Vec<char>],
) -> usize {
    if !schema
        .relation_types
        .iter()
        .any(|r| r.name == "WITHIN" && r.source == r.target)
    {
        return 0;
    }
    let id_to_idx: HashMap<String, usize> = ir
        .entities
        .iter()
        .enumerate()
        .map(|(i, e)| (e.id.clone(), i))
        .collect();
    let mut existing: HashSet<(String, String)> = HashSet::new();
    let mut edges: Vec<(String, String)> = Vec::new();
    for r in &ir.relations {
        if r.relation_type == "WITHIN" {
            existing.insert((r.source_id.clone(), r.target_id.clone()));
            edges.push((r.source_id.clone(), r.target_id.clone()));
        }
    }
    let mut to_add: Vec<(String, String, usize)> = Vec::new();
    for (a, b) in &edges {
        for (b2, c) in &edges {
            if b != b2 || a == c {
                continue;
            }
            if existing.contains(&(a.clone(), c.clone())) {
                continue;
            }
            let (Some(&ai), Some(&ci)) = (id_to_idx.get(a), id_to_idx.get(c)) else {
                continue;
            };
            if let Some(sidx) = share_sentence_window(
                norm_sents,
                &ir.entities[ai],
                &ir.entities[ci],
                MAX_SENTENCE_GAP,
            ) {
                existing.insert((a.clone(), c.clone()));
                to_add.push((a.clone(), c.clone(), sidx));
            }
        }
    }
    let mut next_rel = ir.relations.len() + 1;
    let added = to_add.len();
    for (a, c, sidx) in to_add {
        let mut id = format!("rel_sw_{next_rel}");
        while ir.relations.iter().any(|r| r.id == id) {
            next_rel += 1;
            id = format!("rel_sw_{next_rel}");
        }
        next_rel += 1;
        ir.relations.push(Relation {
            roles: Default::default(),
            lineage: Default::default(),
            status: None,
            retracted_reason: None,
            id,
            relation_type: "WITHIN".to_string(),
            source_id: a,
            target_id: c,
            properties: BTreeMap::new(),
            confidence: Some(0.85),
            provenance: vec![text_provenance(raw_sents.get(sidx).cloned())],
        });
    }
    added
}

/// Coalesce immediately space-adjacent `Location` entities (`A` and `B` where `"A B"` appears
/// verbatim in `text` and neither `A` nor `B` occurs independently outside `"A B"`).
/// Handles contiguous multi-token geographic addresses (e.g., `"Country City"` or
/// `"City District Neighborhood"`) in a completely language-agnostic way.
pub fn coalesce_contiguous_locations(ir: &mut OntologyIR, text: &str) -> usize {
    let mut coalesced = 0usize;
    loop {
        let loc_indices: Vec<usize> = ir
            .entities
            .iter()
            .enumerate()
            .filter(|(_, e)| e.entity_type == "Location")
            .map(|(i, _)| i)
            .collect();
        let mut merge_pair: Option<(usize, usize, String)> = None;
        'outer: for &i in &loc_indices {
            let na = entity_name(&ir.entities[i]);
            if na.is_empty() || na.split_whitespace().count() > 1 {
                continue;
            }
            for &j in &loc_indices {
                if i == j {
                    continue;
                }
                let nb = entity_name(&ir.entities[j]);
                if nb.is_empty() {
                    continue;
                }
                let combined = format!("{na} {nb}");
                if !text.contains(&combined) {
                    continue;
                }
                // Check that neither `na` nor `nb` occurs outside `combined` in `text`.
                let stripped = text.replace(&combined, " ");
                if !stripped.contains(&na) && !stripped.contains(&nb) {
                    merge_pair = Some((i, j, combined));
                    break 'outer;
                }
            }
        }
        let Some((i, j, combined)) = merge_pair else {
            break;
        };
        let keep_id = ir.entities[i].id.clone();
        let drop_id = ir.entities[j].id.clone();
        ir.entities[i]
            .properties
            .insert("name".to_string(), serde_json::Value::String(combined));
        // Remap relations pointing to `drop_id` -> `keep_id`.
        for r in &mut ir.relations {
            if r.source_id == drop_id {
                r.source_id = keep_id.clone();
            }
            if r.target_id == drop_id {
                r.target_id = keep_id.clone();
            }
        }
        ir.relations.retain(|r| r.source_id != r.target_id);
        ir.entities.remove(j);
        coalesced += 1;
    }
    coalesced
}

/// Final strict grounding guard: removes any entity with zero verbatim mentions in `norm_sents`,
/// and any relation with missing endpoints, schema type mismatch, or locality violation.
pub fn enforce_strict_grounding(
    ir: &mut OntologyIR,
    schema: &OntologySchema,
    norm_sents: &[Vec<char>],
    mode: DiscourseMode,
) {
    let mut valid_ids: HashSet<String> = HashSet::new();
    ir.entities.retain(|e| {
        let ok = !glean::mention_sentences(norm_sents, e).is_empty();
        if ok {
            valid_ids.insert(e.id.clone());
        }
        ok
    });
    let id_to_idx: HashMap<String, usize> = ir
        .entities
        .iter()
        .enumerate()
        .map(|(i, e)| (e.id.clone(), i))
        .collect();
    let max_gap = if mode == DiscourseMode::Independent {
        0
    } else {
        MAX_SENTENCE_GAP
    };
    let mut seen: HashSet<(String, String, String)> = HashSet::new();
    ir.relations.retain(|r| {
        if r.source_id == r.target_id
            || !valid_ids.contains(&r.source_id)
            || !valid_ids.contains(&r.target_id)
        {
            return false;
        }
        let (Some(&si), Some(&ti)) = (id_to_idx.get(&r.source_id), id_to_idx.get(&r.target_id))
        else {
            return false;
        };
        let src = &ir.entities[si];
        let dst = &ir.entities[ti];
        let schema_ok = schema.relation_types.iter().any(|rt| {
            rt.name == r.relation_type
                && rt.source == src.entity_type
                && rt.target == dst.entity_type
        });
        if !schema_ok {
            return false;
        }
        if share_sentence_window(norm_sents, src, dst, max_gap).is_none() {
            return false;
        }
        seen.insert((
            r.relation_type.clone(),
            r.source_id.clone(),
            r.target_id.clone(),
        ))
    });
}
