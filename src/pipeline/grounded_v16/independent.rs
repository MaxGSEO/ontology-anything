//! Independent-mode (`CrossRE` & `KLUE-NER`) algorithmic upgrades for `grounded_v16`.
//!
//! Strictly uses fixed `google/gemini-3-flash-preview` + TypeSafe `Jev` (`typesafe/jev-1.14`):
//! - **Non-Hangul (`CrossRE`)**:
//!   1. **Stage 16I-1**: Sentence-atomic entity extraction + zero-call leading-article alias
//!      enrichment + acronym splitting + Sentence-Local Jev Entity & Demonym classification.
//!   2. **Stage 16I-2**: Exhaustive Same-Sentence Pair Matrix (`WORKS_FOR`, `SUBSIDIARY_OF`,
//!      `LOCATED_IN`, `WITHIN`) scored jointly by **Sentence-Local TypeSafe Jev** (`state = S_i`)
//!      and **Single-Sentence Gemini Pair Matrix Classifier**, fused with per-relation thresholds.
//! - **Hangul (`KLUE-NER`)**:
//!   1. **Stage 16K-1**: Sentence-Local Jev Entity classification (`state = S_i`).
//!   2. **Stage 16K-2**: Korean Boundary, Type & Missed-Person Adjudicator (`FIX`/`SPLIT`/`+E`/`-E`).

use std::collections::{BTreeMap, HashMap, HashSet};

use crate::ir::{Entity, Modality, OntologyIR, Provenance};
use crate::pipeline::grounded_v14::decision::{is_grounded_name, norm_name, JEV_BATCH_SIZE};
use crate::pipeline::grounded_v7::glean::entity_name;
use crate::provider::{StructuredDecisionQuestion, StructuredDecisionRequest};
use crate::schema::OntologySchema;

pub const PROMPT_VERSION_IND_SENT_ENT_V16: &str = "grounded-v16.2-ind-sent-joint";
pub const PROMPT_VERSION_IND_PAIR_MATRIX_V16: &str = "grounded-v16.3-ind-pair-cot";
pub const PROMPT_VERSION_KO_ADJUDICATE_V16: &str = "grounded-v16.3-ko-adjudicate";

/// Zero-call Korean Person title stripper: strips trailing Korean job/role titles
/// (`국장`, `대위`, `총리`, `차관`, `감독`, `선수`, `회장`, `대표`, `의원`, `장관`, `대통령`, `교수`, `기자`, `박사`)
/// when the bare stem is >= 2 chars and verbatim-grounded.
pub fn strip_korean_person_titles(ir: &mut OntologyIR, norm_sents: &[Vec<char>]) -> usize {
    const TITLES: &[&str] = &[
        " 국장",
        " 대위",
        " 총리",
        " 차관",
        " 감독",
        " 선수",
        " 회장",
        " 대표",
        " 의원",
        " 장관",
        " 대통령",
        " 교수",
        " 기자",
        " 박사",
        " 판사",
        " 검사",
        " 청장",
        " 시장",
        " 지사",
        " 원장",
        " 위원장",
        " 부총리",
        " 대변인",
    ];
    let mut fixed = 0usize;
    for e in &mut ir.entities {
        if e.entity_type != "Person" {
            continue;
        }
        let nm = entity_name(e);
        for t in TITLES {
            if let Some(stem) = nm.strip_suffix(t) {
                let stem = stem.trim();
                if stem.chars().count() >= 2 && is_grounded_name(norm_sents, stem).is_some() {
                    e.properties.insert(
                        "name".to_string(),
                        serde_json::Value::String(stem.to_string()),
                    );
                    fixed += 1;
                    break;
                }
            }
        }
    }
    fixed
}

/// True if `a` and `b` appear as a parenthetical/appositive acronym pair in `sent`
/// (e.g. `Full Name (ACR)` or `Full Name, or ACR`).
fn is_parenthetical_acronym_pair(sent: &str, a: &str, b: &str) -> bool {
    let (short, long) = if a.len() <= b.len() { (a, b) } else { (b, a) };
    if short.chars().count() > 6 || long.len() <= short.len() + 2 {
        return false;
    }
    sent.contains(&format!("{long} ({short})"))
        || sent.contains(&format!("{long}({short})"))
        || sent.contains(&format!("{long}, or {short}"))
        || sent.contains(&format!("{long} or {short}"))
}

/// Zero-call leading-article alias enrichment: if an entity is named `The X` / `the X`,
/// add verbatim-grounded `X` as an alias (and vice versa if `the X` appears in text).
/// Preserves exact canonical name while preventing article-boundary mismatches.
pub fn add_leading_article_aliases(ir: &mut OntologyIR, norm_sents: &[Vec<char>]) -> usize {
    let mut added = 0usize;
    for e in &mut ir.entities {
        let nm = entity_name(e);
        let lower = nm.to_lowercase();
        let own = norm_name(&nm);
        if let Some(rest) = lower.strip_prefix("the ") {
            let bare = nm[4..].trim();
            let nb = norm_name(bare);
            if bare.chars().count() >= 3
                && nb != own
                && !e.aliases.iter().any(|a| norm_name(a) == nb)
                && is_grounded_name(norm_sents, bare).is_some()
            {
                e.aliases.push(bare.to_string());
                added += 1;
            }
            let _ = rest;
        } else if e.entity_type == "Organization" {
            let with_the = format!("the {nm}");
            let nt = norm_name(&with_the);
            if !e.aliases.iter().any(|a| norm_name(a) == nt)
                && is_grounded_name(norm_sents, &with_the).is_some()
            {
                e.aliases.push(with_the);
                added += 1;
            }
        }
    }
    added
}

/// Focused single-sentence entity extractor for non-Hangul `Independent` sentences.
pub fn non_hangul_sent_ent_system_prompt(schema: &OntologySchema) -> String {
    let mut s = String::with_capacity(2000);
    s.push_str(
        "You are a precision Named Entity Extractor for ONE standalone English Wikipedia sentence.\n\n\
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
        "\nEntity rules:\n\
1. Copy every entity name VERBATIM from the sentence.\n\
2. `Person`: named individuals (including surnames like `Radnitz`, `Rexer`, `Leakey`, initials like `J. S. Bach`, `L. Sprague de Camp`, and composers/authors/politicians/scientists). Strip honorifics/titles (`Bishop`, `Dr.`, `President`, `Senator`).\n\
3. `Organization`: companies, political parties, parliaments/legislatures (`Parliament`), universities, research institutes (`Gustav Hertz's Institute G`), air force bases, bands, ballet companies, coalitions, and parenthetical acronyms (`SDI`, `ADQ`, `NDP`, `SL`, `MpS`) as their OWN `Organization` lines.\n\
   Do NOT extract generic plural political labels (`Liberals`, `Democrats`, `Conservatives`, `Republicans`) unless used as a formal party name, and do NOT extract generic cabinets/phrases (`Canadian Cabinet`).\n\
4. `Location`: countries, cities, regions, states, constituencies (keep compound constituencies like `Oxford West and Abingdon` as ONE entity — do NOT split them!), venues/courses/roads.\n\
   Do NOT extract standalone nationality/ethnic adjectives (`Italian`, `Canadian`, `American`, `French`, `British`, `Russian`) as `Location`.\n\
5. Do NOT extract creative works (books, songs, albums, films, journals), awards, events, dates, numbers, or generic common nouns.\n\
\nRelation rules (EXPLICIT IN THIS SENTENCE ONLY — ONLY from these 4 types):\n\
- `WORKS_FOR(Person -> Organization)`: explicit member, leader, politician, player, researcher, artist, or employee of Organization.\n\
- `SUBSIDIARY_OF(Organization -> Organization)`: OrgA is explicitly a sub-unit, wing, division, or constituent member INSIDE a named parent organization, umbrella coalition, or joint electoral list OrgB. NEVER emit between co-equal coalition partners or for merger predecessors (`merged with ... to form`).\n\
- `LOCATED_IN(Organization -> Location)`: Org explicitly situated, based, headquartered, or operating as a local/national party or institution of Location. NEVER emit merely because Location is inside Org's own name or an event happened there.\n\
- `WITHIN(Location -> Location)`: LocA explicitly situated inside larger LocB.\n\
\nOutput ONLY lines of the form (or `NONE`):\n\
E|<EntityType>|<exact verbatim name>[|<alias1>; <alias2>]\n\
R|<RelationType>|<source name>|<target name>\n",
    );
    s
}

/// One schema-compatible pair inside a single sentence.
#[derive(Debug, Clone)]
pub struct SentPair {
    pub rel_type: String,
    pub src_local: usize,
    pub dst_local: usize,
    pub src_global: usize,
    pub dst_global: usize,
}

/// True if `loc_lower` only ever appears inside extracted `Organization` names in `sent_lower`.
fn loc_only_inside_org(sent_lower: &str, loc_lower: &str, org_names_lower: &[String]) -> bool {
    if loc_lower.is_empty() {
        return true;
    }
    let mut stripped = sent_lower.to_string();
    for org in org_names_lower {
        if org.len() > loc_lower.len() && org.contains(loc_lower) {
            stripped = stripped.replace(org.as_str(), " ");
        }
    }
    // Check whole-word occurrence of loc_lower in stripped sentence.
    let hay = format!(" {stripped} ");
    let bytes = hay.as_bytes();
    let needle = loc_lower.as_bytes();
    if needle.len() > bytes.len() {
        return true;
    }
    for i in 0..=(bytes.len() - needle.len()) {
        if &bytes[i..i + needle.len()] == needle {
            let left_ok = i == 0 || !bytes[i - 1].is_ascii_alphanumeric();
            let right_ok =
                i + needle.len() == bytes.len() || !bytes[i + needle.len()].is_ascii_alphanumeric();
            if left_ok && right_ok {
                return false;
            }
        }
    }
    true
}

/// Enumerate all schema-compatible pairs (`WORKS_FOR`, `SUBSIDIARY_OF`, `LOCATED_IN`, `WITHIN`)
/// among `local_ents` in a single sentence.
pub fn enumerate_sentence_pairs(
    ir: &OntologyIR,
    schema: &OntologySchema,
    sent: &str,
    local_ents: &[usize],
) -> Vec<SentPair> {
    let sent_lower = sent.to_lowercase();
    let mut org_names_lower: Vec<String> = local_ents
        .iter()
        .filter(|&&ei| ir.entities[ei].entity_type == "Organization")
        .map(|&ei| entity_name(&ir.entities[ei]).to_lowercase())
        .collect();
    org_names_lower.sort_by_key(|n| std::cmp::Reverse(n.len()));

    let allowed = ["WORKS_FOR", "SUBSIDIARY_OF", "LOCATED_IN", "WITHIN"];
    let mut pairs = Vec::new();
    for rt in &schema.relation_types {
        if !allowed.contains(&rt.name.as_str()) {
            continue;
        }
        for (lsi, &si) in local_ents.iter().enumerate() {
            if ir.entities[si].entity_type != rt.source {
                continue;
            }
            let sn = norm_name(&entity_name(&ir.entities[si]));
            for (lti, &ti) in local_ents.iter().enumerate() {
                if si == ti || ir.entities[ti].entity_type != rt.target {
                    continue;
                }
                let tn = norm_name(&entity_name(&ir.entities[ti]));
                if sn == tn {
                    continue;
                }
                let raw_s = entity_name(&ir.entities[si]);
                let raw_t = entity_name(&ir.entities[ti]);
                if rt.name == "SUBSIDIARY_OF" && is_parenthetical_acronym_pair(sent, &raw_s, &raw_t)
                {
                    continue;
                }
                // Skip duplicate LOCATED_IN for a parenthetical acronym when its full org is in the sentence.
                if rt.name == "LOCATED_IN"
                    && local_ents.iter().any(|&other| {
                        other != si
                            && ir.entities[other].entity_type == "Organization"
                            && is_parenthetical_acronym_pair(
                                sent,
                                &raw_s,
                                &entity_name(&ir.entities[other]),
                            )
                            && raw_s.len() < entity_name(&ir.entities[other]).len()
                    })
                {
                    continue;
                }
                if rt.name == "LOCATED_IN"
                    && loc_only_inside_org(&sent_lower, &raw_t.to_lowercase(), &org_names_lower)
                {
                    continue;
                }
                pairs.push(SentPair {
                    rel_type: rt.name.clone(),
                    src_local: lsi,
                    dst_local: lti,
                    src_global: si,
                    dst_global: ti,
                });
            }
        }
    }
    pairs
}

/// Build Sentence-Local TypeSafe Jev `noul` requests (`state = single sentence`, `world = false`)
/// for all enumerated pairs in one sentence.
pub fn sent_pair_jev_requests(
    model: &str,
    sent: &str,
    schema: &OntologySchema,
    ir: &OntologyIR,
    pairs: &[SentPair],
) -> Vec<StructuredDecisionRequest> {
    let desc: HashMap<&str, &str> = schema
        .relation_types
        .iter()
        .map(|r| (r.name.as_str(), r.description.as_deref().unwrap_or("")))
        .collect();
    let mut reqs = Vec::new();
    for (b, chunk) in pairs.chunks(JEV_BATCH_SIZE).enumerate() {
        let mut questions = BTreeMap::new();
        for (j, p) in chunk.iter().enumerate() {
            let d = desc.get(p.rel_type.as_str()).copied().unwrap_or("");
            let sn = entity_name(&ir.entities[p.src_global]);
            let tn = entity_name(&ir.entities[p.dst_global]);
            questions.insert(
                format!("p_{}", b * JEV_BATCH_SIZE + j),
                StructuredDecisionQuestion::Noul {
                    instructions: format!(
                        "Relation {} means: {d}. Does this sentence explicitly state that {} holds from '{}' to '{}'? Answer yes only if explicitly stated in this sentence with this exact direction.",
                        p.rel_type, p.rel_type, sn, tn
                    ),
                },
            );
        }
        reqs.push(StructuredDecisionRequest {
            model: model.to_string(),
            state: sent.to_string(),
            questions,
        });
    }
    reqs
}

/// Single-sentence Gemini Pair Matrix Classifier system prompt.
pub fn sent_pair_matrix_system_prompt() -> String {
    "You are a high-precision Same-Sentence Relation Classifier.\n\
You are given ONE standalone sentence, the entities E1..Em in it, and a numbered list of candidate directed pairs P1..Pk.\n\
Output `+P<n>` ONLY for pairs that are EXPLICITLY and UNAMBIGUOUSLY stated in this sentence:\n\
- `WORKS_FOR(Person -> Org)`: Person is explicitly a member, leader, politician, player, researcher, founder-member, artist, or employee of Org (including possessive forms like `Shulamit Aloni's Ratz`, or `X of Org`, or `X worked at Y's Institute`).\n\
  NEVER admit if Person merely competed against, criticized, visited, or was loosely associated with Org.\n\
- `SUBSIDIARY_OF(OrgA -> OrgB)`: OrgA is explicitly a sub-unit, wing, division, chapter, constituent member of a named parent organization/umbrella coalition/joint electoral list OrgB (e.g. `A, B, and C formed the joint list D` -> each constituent party `SUBSIDIARY_OF` `D`), OR a constituent party that merged with another party to form a unified successor party OrgB (`A and B merged to form C`).\n\
  NEVER admit between two co-equal partner parties that 'ran in a coalition with' or 'allied with' each other (neither is a subsidiary of the other).\n\
  NEVER admit between an organization and its own acronym.\n\
- `LOCATED_IN(Org -> Loc)`: Org is explicitly situated, based, headquartered, or operates as a local/national party or institution of Loc (e.g. `Edwards Air Force Base in California`, `party stood in Constituency`, `In Australia, parties such as X`).\n\
  NEVER admit merely because an election, conference, or event took place in Loc (e.g. `For the 2009 European Parliament election in Italy, party X...` is NOT `LOCATED_IN(X -> Italy)`!).\n\
  NEVER admit merely because Loc appears inside Org's name.\n\
- `WITHIN(LocA -> LocB)`: LocA is explicitly situated inside larger LocB in this sentence.\n\
  NEVER admit from mere co-mention or reversed direction.\n\
\nOutput ONLY lines of the form `+P<n>|<brief verbatim quote or reason>` (or `NONE` if none hold). Be STRICT about precision: emit `+P<n>` ONLY when clearly and directly stated in this sentence. No other prose.\n".to_string()
}

pub fn sent_pair_matrix_user_prompt(
    sent: &str,
    ir: &OntologyIR,
    local_ents: &[usize],
    pairs: &[SentPair],
    _jev_probs: &HashMap<usize, f64>,
) -> String {
    let mut u = format!("Sentence:\n{sent}\n\nEntities:\n");
    for (k, &ei) in local_ents.iter().enumerate() {
        let e = &ir.entities[ei];
        u.push_str(&format!(
            "E{}|{}|{}\n",
            k + 1,
            e.entity_type,
            entity_name(e)
        ));
    }
    u.push_str(
        "\nCandidate pairs (output +P<n>|<brief quote/reason> ONLY if explicitly stated):\n",
    );
    for (k, p) in pairs.iter().enumerate() {
        u.push_str(&format!(
            "P{}|{}|E{} ({}) -> E{} ({})\n",
            k + 1,
            p.rel_type,
            p.src_local + 1,
            entity_name(&ir.entities[p.src_global]),
            p.dst_local + 1,
            entity_name(&ir.entities[p.dst_global]),
        ));
    }
    u
}

pub fn parse_pair_matrix_admits(raw: &str) -> HashSet<usize> {
    let mut out = HashSet::new();
    for line in raw.lines() {
        let l = line.trim().trim_start_matches(['*', '`', ' ']).trim();
        if l.is_empty() || l.eq_ignore_ascii_case("NONE") || l.eq_ignore_ascii_case("OK") {
            continue;
        }
        let tok = l.split(['|', ' ', '\t', ':']).next().unwrap_or("").trim();
        if let Some(rest) = tok.strip_prefix("+P").or_else(|| tok.strip_prefix("+p")) {
            if let Ok(n) = rest.parse::<usize>() {
                if n > 0 {
                    out.insert(n - 1);
                }
            }
        }
    }
    out
}

/// Build Sentence-Local Jev Entity Classifier requests (`state = single sentence S_i`)
/// for a list of `(global_entity_idx, sentence_text)`.
pub fn sent_local_entity_jev_request(
    model: &str,
    sent: &str,
    schema: &OntologySchema,
    ir: &OntologyIR,
    local_ents: &[usize],
) -> Vec<StructuredDecisionRequest> {
    let mut criteria = BTreeMap::new();
    for et in &schema.entity_types {
        criteria.insert(
            et.name.clone(),
            et.description
                .clone()
                .unwrap_or_else(|| format!("A named {}", et.name)),
        );
    }
    criteria.insert(
        "None".to_string(),
        "Not a named entity of any schema type (e.g., a generic common noun, creative work, event, award, date, number, or nationality adjective).".to_string(),
    );
    let mut reqs = Vec::new();
    for (b, chunk) in local_ents.chunks(JEV_BATCH_SIZE).enumerate() {
        let mut questions = BTreeMap::new();
        for (j, &ei) in chunk.iter().enumerate() {
            let e = &ir.entities[ei];
            questions.insert(
                format!("e_{}", b * JEV_BATCH_SIZE + j),
                StructuredDecisionQuestion::Choice {
                    instructions: format!(
                        "In this sentence, what schema entity type is '{}' (currently tagged {})? Choose None if it is not a named entity of any schema type.",
                        entity_name(e),
                        e.entity_type
                    ),
                    criteria: criteria.clone(),
                },
            );
        }
        reqs.push(StructuredDecisionRequest {
            model: model.to_string(),
            state: sent.to_string(),
            questions,
        });
    }
    reqs
}

/// Korean NER Boundary, Type & Missed-Person Adjudicator prompt (`KLUE-NER`).
pub fn ko_adjudicate_system_prompt() -> String {
    "You are a precision Korean Named Entity Recognition (KLUE-NER) Auditor.\n\
Given numbered Korean sentences [S1]..[Sn] and extracted entities E1..Ek, output ONLY high-confidence corrections:\n\
1. `FIX|E<n>|<Type>|<exact verbatim span>`:\n\
   - Strip attached Korean titles, roles, or honorifics from Person names (e.g. `클래퍼 국장` -> `클래퍼`, `유시진 대위` -> `유시진`, `박씨` -> `박`, `이 전 회장` -> `이`, `김 선수` -> `김`).\n\
   - Retype a country/city acting as a sports team or national government/diplomatic agent from `Location` to `Organization` when the sentence clearly uses it as an institutional/team actor (e.g. `한국팀은 이탈리아를 꺾고` -> `Organization|이탈리아`, `미국의 안보과제` -> `Organization|미국`).\n\
2. `SPLIT|E<n>|<Type1>|<span1>|<Type2>|<span2>`:\n\
   - Split a merged `<Country> <media modifier> <Media>` phrase (e.g. `영국 일간 텔레그래프` -> `Location|영국` and `Organization|텔레그래프`).\n\
3. `+E|<Type>|<exact verbatim span>`:\n\
   - Add ONLY clearly missed named Persons (especially foreign/transliterated names like `두우항`, `바나`, `마니`, `클래퍼`, or bare surnames before `씨`/title), named Organizations (media outlets, committees like `국회 개헌특위`, `의경`), or named Locations (`한국`, `할리우드`, roads/venues) that appear VERBATIM in the sentences.\n\
4. `-E<n>`:\n\
   - Drop ONLY clearly generic common nouns (e.g. generic `보호관찰소` when unnamed) or creative works/events mistakenly extracted as entities.\n\
\nEvery span MUST appear VERBATIM in the sentences. Be conservative: output `OK` if nothing needs fixing.\n\
Output ONLY lines of the form `FIX|...`, `SPLIT|...`, `+E|...`, `-E<n>`, or `OK`. No prose.\n".to_string()
}

#[derive(Debug, Default)]
pub struct ParsedKoAdjudicate {
    pub fixes: Vec<(usize, String, String)>,
    pub splits: Vec<(usize, String, String, String, String)>,
    pub adds: Vec<(String, String)>,
    pub drops: HashSet<usize>,
}

pub fn parse_ko_adjudicate(raw: &str) -> ParsedKoAdjudicate {
    let mut out = ParsedKoAdjudicate::default();
    for line in raw.lines() {
        let l = line.trim().trim_start_matches(['*', '`', ' ']).trim();
        if l.is_empty() || l.eq_ignore_ascii_case("OK") || l.eq_ignore_ascii_case("NONE") {
            continue;
        }
        let parts: Vec<&str> = l.split('|').map(str::trim).collect();
        if parts.len() >= 4 && parts[0].eq_ignore_ascii_case("FIX") {
            if let Ok(n) = parts[1].trim_start_matches(['E', 'e']).parse::<usize>() {
                if n > 0 && !parts[2].is_empty() && !parts[3].is_empty() {
                    out.fixes
                        .push((n - 1, parts[2].to_string(), parts[3].to_string()));
                }
            }
        } else if parts.len() >= 6 && parts[0].eq_ignore_ascii_case("SPLIT") {
            if let Ok(n) = parts[1].trim_start_matches(['E', 'e']).parse::<usize>() {
                if n > 0
                    && !parts[2].is_empty()
                    && !parts[3].is_empty()
                    && !parts[4].is_empty()
                    && !parts[5].is_empty()
                {
                    out.splits.push((
                        n - 1,
                        parts[2].to_string(),
                        parts[3].to_string(),
                        parts[4].to_string(),
                        parts[5].to_string(),
                    ));
                }
            }
        } else if parts.len() >= 3 && parts[0] == "+E" {
            if !parts[1].is_empty() && !parts[2].is_empty() {
                out.adds.push((parts[1].to_string(), parts[2].to_string()));
            }
        } else {
            let tok = l.split(['|', ' ', '\t', ':']).next().unwrap_or("").trim();
            if let Some(rest) = tok.strip_prefix("-E").or_else(|| tok.strip_prefix("-e")) {
                if let Ok(n) = rest.parse::<usize>() {
                    if n > 0 {
                        out.drops.insert(n - 1);
                    }
                }
            }
        }
    }
    out
}

/// Apply parsed Korean NER adjudications with verbatim grounding checks.
pub fn apply_ko_adjudicate(
    ir: &mut OntologyIR,
    schema: &OntologySchema,
    raw_sents: &[String],
    norm_sents: &[Vec<char>],
    parsed: &ParsedKoAdjudicate,
) -> usize {
    let valid_types: HashSet<&str> = schema
        .entity_types
        .iter()
        .map(|t| t.name.as_str())
        .collect();
    let mut changes = 0usize;
    let mut drop_ids: HashSet<String> = HashSet::new();

    for &idx in &parsed.drops {
        if let Some(e) = ir.entities.get(idx) {
            drop_ids.insert(e.id.clone());
            changes += 1;
        }
    }
    for (idx, ty, span) in &parsed.fixes {
        if !valid_types.contains(ty.as_str()) || is_grounded_name(norm_sents, span).is_none() {
            continue;
        }
        if let Some(e) = ir.entities.get_mut(*idx) {
            if drop_ids.contains(&e.id) {
                continue;
            }
            e.entity_type = ty.clone();
            e.typed_by_source = false;
            e.properties
                .insert("name".to_string(), serde_json::Value::String(span.clone()));
            changes += 1;
        }
    }
    let mut to_add: Vec<(String, String, usize)> = Vec::new();
    for (idx, t1, s1, t2, s2) in &parsed.splits {
        if !valid_types.contains(t1.as_str()) || !valid_types.contains(t2.as_str()) {
            continue;
        }
        let (Some(i1), Some(i2)) = (
            is_grounded_name(norm_sents, s1),
            is_grounded_name(norm_sents, s2),
        ) else {
            continue;
        };
        if let Some(e) = ir.entities.get_mut(*idx) {
            e.entity_type = t1.clone();
            e.typed_by_source = false;
            e.properties
                .insert("name".to_string(), serde_json::Value::String(s1.clone()));
            let _ = i1;
            to_add.push((t2.clone(), s2.clone(), i2));
            changes += 1;
        }
    }
    for (ty, span) in &parsed.adds {
        if !valid_types.contains(ty.as_str()) {
            continue;
        }
        if let Some(si) = is_grounded_name(norm_sents, span) {
            to_add.push((ty.clone(), span.clone(), si));
        }
    }
    if !drop_ids.is_empty() {
        ir.entities.retain(|e| !drop_ids.contains(&e.id));
        ir.relations
            .retain(|r| !drop_ids.contains(&r.source_id) && !drop_ids.contains(&r.target_id));
    }
    let mut existing: HashSet<(String, String)> = ir
        .entities
        .iter()
        .map(|e| (e.entity_type.clone(), norm_name(&entity_name(e))))
        .collect();
    let mut next_id = ir.entities.len() + 1;
    for (ty, span, si) in to_add {
        let key = (ty.clone(), norm_name(&span));
        if existing.contains(&key) {
            continue;
        }
        existing.insert(key);
        let mut id = format!("ent_v16k_{next_id}");
        while ir.entities.iter().any(|e| e.id == id) {
            next_id += 1;
            id = format!("ent_v16k_{next_id}");
        }
        next_id += 1;
        let mut props = BTreeMap::new();
        props.insert("name".to_string(), serde_json::Value::String(span));
        let mut prov = Provenance::empty(Modality::Text);
        prov.chunk_id = Some(0);
        prov.evidence = raw_sents.get(si).cloned();
        ir.entities.push(Entity {
            typed_by_source: false,
            lineage: Default::default(),
            status: None,
            retracted_reason: None,
            id,
            entity_type: ty,
            properties: props,
            aliases: Vec::new(),
            confidence: Some(0.85),
            provenance: vec![prov],
        });
        changes += 1;
    }
    changes
}
