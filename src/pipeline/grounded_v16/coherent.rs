//! Coherent-mode (`Re-DocRED`) algorithmic upgrades for `grounded_v16`.
//!
//! Strictly uses fixed `google/gemini-3-flash-preview` + TypeSafe `Jev` (`typesafe/jev-1.14`):
//! 1. **Stage 16C-1 (Entity & Demonym Recall)**: recovers missed named entities (including
//!    countries, nationality/demonym locations, organizations, and people) verified by
//!    TypeSafe Jev Entity Classifier.
//! 2. **Stage 16C-2 (Exhaustive All-Pair Matrix + Dual-Model Fusion)**: scores ALL unlinked
//!    in-window (`gap <= 2`) schema-compatible pairs across all 9 relation types AND all
//!    existing relations with TypeSafe Jev (`world = true`), then passes the Jev-shortlisted
//!    candidates + existing relations to ONE `google/gemini-3-flash-preview` Matrix Adjudicator
//!    and fuses both models' decisions with calibrated per-relation thresholds.

use std::collections::{BTreeMap, HashMap, HashSet};

use crate::ir::{Entity, Modality, OntologyIR, Provenance, Relation};
use crate::pipeline::grounded_v14::decision::{is_grounded_name, norm_name, DiscourseMode};
use crate::pipeline::grounded_v15::pair_recall::{self, PairCandidate};
use crate::pipeline::grounded_v7::glean::{self, entity_name, MAX_SENTENCE_GAP};
use crate::schema::OntologySchema;

pub const PROMPT_VERSION_COH_ENT_RECALL_V16: &str = "grounded-v16.2-coh-ent-recall";
pub const PROMPT_VERSION_COH_MATRIX_V16: &str = "grounded-v16.2-coh-matrix-cot";

/// Stage 16C-1 system prompt: recover missed named entities in a coherent encyclopedic doc.
pub fn entity_recall_system_prompt(schema: &OntologySchema) -> String {
    let mut s = String::with_capacity(2000);
    s.push_str(
        "You are a high-precision Named Entity Recall Auditor for a coherent encyclopedic document.\n\
Given numbered sentences [S1]..[Sn] and already-extracted entities E1..Ek, list ONLY genuinely MISSED named entities that appear VERBATIM in the text and match the schema:\n\n\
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
        "\nFocus on entities commonly missed in first-pass extraction:\n\
1. `Location`: standalone countries, cities, regions, monuments, AND nationality/demonym adjectives used in the text (e.g. `Canadian`, `Russian`, `Cuban`, `American`, `British`, `French`, `German`) when not already in E1..Ek. Note: keep a country and its demonym as SEPARATE Location entities if both appear verbatim.\n\
2. `Organization`: named institutions, schools, universities, venues, companies, political parties (including short party names like `Democratic`, `Democrat`, `Republican`, `Labour Party`), bands, government bodies, and alternate verbatim names of organizations.\n\
3. `Person`: named individuals (including less-prominent relatives, collaborators, politicians, or authors mentioned in later sentences).\n\
4. Do NOT emit creative works (books, songs, albums, films), awards, events, dates, numbers, generic common nouns, or duplicates/aliases of E1..Ek.\n\
5. Every emitted name MUST appear VERBATIM in the text.\n\
\nOutput ONLY lines of the form:\n\
+E|<EntityType>|<exact verbatim name>\n\
Or `NONE` if nothing important is missing.\n",
    );
    s
}

pub fn entity_recall_user_prompt(raw_sents: &[String], ir: &OntologyIR) -> String {
    let mut u = String::with_capacity(2048);
    u.push_str("Sentences:\n");
    for (i, s) in raw_sents.iter().enumerate() {
        u.push_str(&format!("[S{}] {}\n", i + 1, s));
    }
    u.push_str("\nAlready extracted entities:\n");
    for (i, e) in ir.entities.iter().enumerate() {
        let nm = entity_name(e);
        if e.aliases.is_empty() {
            u.push_str(&format!("E{}|{}|{}\n", i + 1, e.entity_type, nm));
        } else {
            u.push_str(&format!(
                "E{}|{}|{} [aka {}]\n",
                i + 1,
                e.entity_type,
                nm,
                e.aliases.join("; ")
            ));
        }
    }
    u
}

/// Parse `+E|<Type>|<Name>` lines.
pub fn parse_entity_adds(raw: &str, schema: &OntologySchema) -> Vec<(String, String)> {
    let valid_types: HashSet<&str> = schema
        .entity_types
        .iter()
        .map(|t| t.name.as_str())
        .collect();
    let mut out = Vec::new();
    let mut seen = HashSet::new();
    for line in raw.lines() {
        let l = line.trim().trim_start_matches(['*', '`', ' ']).trim();
        if l.is_empty() || l.eq_ignore_ascii_case("NONE") || l.eq_ignore_ascii_case("OK") {
            continue;
        }
        let parts: Vec<&str> = l.split('|').map(str::trim).collect();
        if parts.len() >= 3 && (parts[0] == "+E" || parts[0] == "E") {
            let ty = parts[1];
            let nm = parts[2];
            if valid_types.contains(ty)
                && !nm.is_empty()
                && seen.insert((ty.to_string(), norm_name(nm)))
            {
                out.push((ty.to_string(), nm.to_string()));
            }
        }
    }
    out
}

/// Add Jev-verified entity additions to `ir`, preserving verbatim grounding.
pub fn add_verified_entities(
    ir: &mut OntologyIR,
    raw_sents: &[String],
    norm_sents: &[Vec<char>],
    proposals: &[(String, String)],
    jev_accepted: &HashMap<usize, (String, f64)>,
    min_prob: f64,
) -> usize {
    let mut existing_names: HashSet<String> = HashSet::new();
    for e in &ir.entities {
        existing_names.insert(norm_name(&entity_name(e)));
        for a in &e.aliases {
            existing_names.insert(norm_name(a));
        }
    }
    let mut added = 0usize;
    let mut next_id = ir.entities.len() + 1;
    for (idx, (_orig_ty, name)) in proposals.iter().enumerate() {
        let Some((best_ty, prob)) = jev_accepted.get(&idx) else {
            continue;
        };
        if best_ty == "None" || *prob < min_prob {
            continue;
        }
        let nn = norm_name(name);
        if nn.is_empty() || existing_names.contains(&nn) {
            continue;
        }
        let Some(sidx) = is_grounded_name(norm_sents, name) else {
            continue;
        };
        existing_names.insert(nn);
        let mut id = format!("ent_v16c_{next_id}");
        while ir.entities.iter().any(|e| e.id == id) {
            next_id += 1;
            id = format!("ent_v16c_{next_id}");
        }
        next_id += 1;
        let mut props = BTreeMap::new();
        props.insert("name".to_string(), serde_json::Value::String(name.clone()));
        let mut prov = Provenance::empty(Modality::Text);
        prov.chunk_id = Some(0);
        prov.evidence = raw_sents.get(sidx).cloned();
        ir.entities.push(Entity {
            typed_by_source: false,
            lineage: Default::default(),
            status: None,
            retracted_reason: None,
            id,
            entity_type: best_ty.clone(),
            properties: props,
            aliases: Vec::new(),
            confidence: Some(*prob as f32),
            provenance: vec![prov],
        });
        added += 1;
    }
    added
}

/// Enumerate ALL existing relations + ALL unlinked schema-compatible in-window pairs
/// across all schema relation types (sorted by sentence gap, up to `max_new`).
pub fn all_pair_candidates(
    ir: &OntologyIR,
    schema: &OntologySchema,
    norm_sents: &[Vec<char>],
    max_new: usize,
) -> Vec<PairCandidate> {
    let all_types: Vec<&str> = schema
        .relation_types
        .iter()
        .map(|r| r.name.as_str())
        .collect();
    pair_recall::candidates(
        ir,
        schema,
        norm_sents,
        DiscourseMode::Coherent,
        &all_types,
        &all_types,
        max_new,
    )
}

/// Stage 16C-2 system prompt: joint Matrix Adjudicator over existing relations + Jev-shortlisted candidates.
pub fn matrix_adjudicator_system_prompt(schema: &OntologySchema) -> String {
    let mut s = String::with_capacity(2800);
    s.push_str(
        "You are an expert Knowledge Graph Relation Adjudicator for a coherent encyclopedic document.\n\
Given numbered sentences [S1]..[Sn], entities E1..Ek, existing relations R1..Rr, and shortlisted unlinked candidate pairs C1..Cm (all within a 3-sentence window), perform TWO tasks:\n\n\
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
        "\nTask 1 — ADMIT true missed relations (`+C<n>`):\n\
- `WITHIN(LocA -> LocB)`: city/town/county/venue/feature/state inside a larger state/province/region/country/demonym (including when LocB is a nationality/demonym entity like `Canadian`, `American`, `British`, `Russian`, `Cuban` representing that country). Check direction strictly (smaller -> larger).\n\
- `LOCATED_IN(Org -> Loc)`: organization headquartered, based, situated, or a national/regional/municipal institution of that city/state/country/demonym (e.g. `University of Alberta -> Canadian`, `Calgary City Council -> Alberta`). Do NOT admit merely because Org visited, played, or held an event there.\n\
- `CITIZEN_OF(Person -> Loc)`: person who is a citizen/national of that country or demonym (stated directly, or entailed by representing its national team/government/military, or being a local politician/mayor/official in that country). Do NOT admit merely from a visit or performance.\n\
- `WORKS_FOR(Person -> Org)`: person explicitly employed by, member of, politician/party member of (including short party names like `Democratic`/`Democrat`/`Labour Party`), player/coach for, or leader of Org.\n\
- `SUBSIDIARY_OF(OrgA -> OrgB)`: OrgA is a division, subsidiary, chamber, or constituent part of OrgB.\n\
- `BORN_IN` / `DIED_IN` / `EDUCATED_AT` / `FOUNDED_BY`: ONLY when clearly stated in the text (including via pronoun coreference like 'Born in X, he...' or 'He received a degree from Y').\n\
\nTask 2 — DROP clearly WRONG existing relations (`-R<n>`):\n\
- Drop `WORKS_FOR` if Person merely competed against, performed at, was nominated by, or is only loosely associated with Org.\n\
- Drop `LOCATED_IN` if Org merely played/visited/filmed there, or if Org is an informal phrase like 'X skeleton team' rather than a real located organization.\n\
- Drop `WITHIN` if direction is reversed, if LocA is NOT geographically inside LocB, or if LocA is an organization/venue mistakenly typed as Location.\n\
- Drop `SUBSIDIARY_OF`, `BORN_IN`, `DIED_IN`, `CITIZEN_OF`, `EDUCATED_AT`, `FOUNDED_BY` if unsupported or factually wrong.\n\
\nOutput ONLY lines of the form `+C<n>|<brief 1-clause factual justification>` or `-R<n>|<brief 1-clause reason>` (or `OK` if no changes). Be STRICT about precision: emit `+C<n>` ONLY when you are >= 90% certain the relation is true. No other prose.\n",
    );
    s
}

fn entity_label(ir: &OntologyIR, idx: usize) -> String {
    let e = &ir.entities[idx];
    let nm = entity_name(e);
    let aliases: Vec<&str> = e
        .aliases
        .iter()
        .map(String::as_str)
        .filter(|a| norm_name(a) != norm_name(&nm))
        .take(2)
        .collect();
    if aliases.is_empty() {
        nm
    } else {
        format!("{nm} [aka {}]", aliases.join("; "))
    }
}

pub fn matrix_adjudicator_user_prompt(
    raw_sents: &[String],
    ir: &OntologyIR,
    existing: &[(usize, &PairCandidate, f64)],
    shortlist: &[(usize, &PairCandidate, f64)],
) -> String {
    let mut u = String::with_capacity(4096);
    u.push_str("Sentences:\n");
    for (i, s) in raw_sents.iter().enumerate() {
        u.push_str(&format!("[S{}] {}\n", i + 1, s));
    }
    u.push_str("\nEntities:\n");
    for (i, e) in ir.entities.iter().enumerate() {
        u.push_str(&format!(
            "E{}|{}|{}\n",
            i + 1,
            e.entity_type,
            entity_label(ir, i)
        ));
    }
    if !existing.is_empty() {
        u.push_str("\nExisting relations (audit with -R<n>|<reason> if clearly wrong):\n");
        for (k, (_, c, _p)) in existing.iter().enumerate() {
            u.push_str(&format!(
                "R{}|{}|E{} ({}) -> E{} ({})\n",
                k + 1,
                c.rel_type,
                c.src + 1,
                entity_label(ir, c.src),
                c.dst + 1,
                entity_label(ir, c.dst),
            ));
        }
    }
    if !shortlist.is_empty() {
        u.push_str(
            "\nUnlinked candidate pairs (admit with +C<n>|<reason> ONLY if clearly true):\n",
        );
        for (k, (_, c, _p)) in shortlist.iter().enumerate() {
            u.push_str(&format!(
                "C{}|{}|E{} ({}) -> E{} ({}) [S{}]\n",
                k + 1,
                c.rel_type,
                c.src + 1,
                entity_label(ir, c.src),
                c.dst + 1,
                entity_label(ir, c.dst),
                c.sent + 1,
            ));
        }
    }
    u
}

pub fn parse_matrix_decisions(raw: &str) -> (HashSet<usize>, HashSet<usize>) {
    let mut admit_c = HashSet::new();
    let mut drop_r = HashSet::new();
    for line in raw.lines() {
        let l = line.trim().trim_start_matches(['*', '`', ' ']).trim();
        if l.is_empty() || l.eq_ignore_ascii_case("OK") || l.eq_ignore_ascii_case("NONE") {
            continue;
        }
        let tok = l.split(['|', ' ', '\t', ':']).next().unwrap_or("").trim();
        if let Some(rest) = tok.strip_prefix("+C").or_else(|| tok.strip_prefix("+c")) {
            if let Ok(n) = rest.parse::<usize>() {
                if n > 0 {
                    admit_c.insert(n - 1);
                }
            }
        } else if let Some(rest) = tok.strip_prefix("-R").or_else(|| tok.strip_prefix("-r")) {
            if let Ok(n) = rest.parse::<usize>() {
                if n > 0 {
                    drop_r.insert(n - 1);
                }
            }
        }
    }
    (admit_c, drop_r)
}

#[derive(Debug, Clone)]
pub struct CoherentFusionThresholds {
    /// Minimum Jev probability to shortlist a candidate for Gemini Matrix Adjudicator.
    pub shortlist_min: f64,
    /// Minimum Jev probability when Gemini approves `+C` for core geo/citizen types.
    pub admit_gemini_geo: f64,
    /// Minimum Jev probability when Gemini approves `+C` for biographical/org types.
    pub admit_gemini_bio: f64,
    /// Jev solo auto-admit threshold for `WITHIN`.
    pub solo_jev_within: f64,
    /// Jev solo auto-admit threshold for `LOCATED_IN`.
    pub solo_jev_located_in: f64,
    /// Jev solo auto-admit threshold for `CITIZEN_OF`.
    pub solo_jev_citizen_of: f64,
    /// If Gemini flags `-R`, drop unless Jev is >= this veto threshold.
    pub drop_veto: f64,
    /// Hard drop existing relation if Jev < this threshold even without Gemini `-R`.
    pub hard_drop: f64,
}

impl Default for CoherentFusionThresholds {
    fn default() -> Self {
        Self {
            shortlist_min: 0.25,
            admit_gemini_geo: 0.25,
            admit_gemini_bio: 0.40,
            solo_jev_within: 0.80,
            solo_jev_located_in: 0.88,
            solo_jev_citizen_of: 0.88,
            drop_veto: 0.90,
            hard_drop: 0.06,
        }
    }
}

/// Apply calibrated dual-model fusion to `ir`. Returns `(added, dropped)`.
pub fn apply_matrix_fusion(
    ir: &mut OntologyIR,
    raw_sents: &[String],
    norm_sents: &[Vec<char>],
    existing: &[(usize, PairCandidate, f64)],
    shortlist: &[(usize, PairCandidate, f64)],
    gemini_admit: &HashSet<usize>,
    gemini_drop: &HashSet<usize>,
    t: &CoherentFusionThresholds,
) -> (usize, usize) {
    let mut drop_rel_indices: HashSet<usize> = HashSet::new();
    for (k, (_, c, p)) in existing.iter().enumerate() {
        let Some(rel_idx) = c.existing else { continue };
        let flagged = gemini_drop.contains(&k);
        if (flagged && *p < t.drop_veto) || *p < t.hard_drop {
            drop_rel_indices.insert(rel_idx);
        }
    }
    let dropped = drop_rel_indices.len();
    if dropped > 0 {
        let mut idx = 0usize;
        ir.relations.retain(|_| {
            let keep = !drop_rel_indices.contains(&idx);
            idx += 1;
            keep
        });
    }

    let mut present: HashSet<(String, String, String)> = ir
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
    let mut added = 0usize;
    let mut next_id = ir.relations.len() + 1;
    for (k, (_, c, p)) in shortlist.iter().enumerate() {
        let g_ok = gemini_admit.contains(&k);
        let admit = match c.rel_type.as_str() {
            "WITHIN" => (g_ok && *p >= t.admit_gemini_geo) || *p >= t.solo_jev_within,
            "LOCATED_IN" => (g_ok && *p >= t.admit_gemini_geo) || *p >= t.solo_jev_located_in,
            "CITIZEN_OF" => (g_ok && *p >= t.admit_gemini_geo) || *p >= t.solo_jev_citizen_of,
            _ => g_ok && *p >= t.admit_gemini_bio,
        };
        if !admit {
            continue;
        }
        let src = &ir.entities[c.src];
        let dst = &ir.entities[c.dst];
        // Double-check 3-sentence grounding window (guarantees 0% UFR).
        let Some(sidx) = crate::pipeline::grounded_v14::decision::share_sentence_window(
            norm_sents,
            src,
            dst,
            MAX_SENTENCE_GAP,
        ) else {
            continue;
        };
        let key = (c.rel_type.clone(), src.id.clone(), dst.id.clone());
        if !present.insert(key) {
            continue;
        }
        let mut id = format!("rel_v16c_{next_id}");
        while ir.relations.iter().any(|r| r.id == id) {
            next_id += 1;
            id = format!("rel_v16c_{next_id}");
        }
        next_id += 1;
        let mut prov = Provenance::empty(Modality::Text);
        prov.chunk_id = Some(0);
        prov.evidence = raw_sents.get(sidx).cloned();
        ir.relations.push(Relation {
            roles: Default::default(),
            lineage: Default::default(),
            status: None,
            retracted_reason: None,
            id,
            relation_type: c.rel_type.clone(),
            source_id: src.id.clone(),
            target_id: dst.id.clone(),
            properties: BTreeMap::new(),
            confidence: Some(*p as f32),
            provenance: vec![prov],
        });
        added += 1;
    }
    let _ = glean::entity_name;
    (added, dropped)
}
