//! Stage 5D — Mode-adaptive Gemini 3 Flash candidate-pair recall & relation precision audit.
//!
//! Uses strictly `google/gemini-3-flash-preview` (same generative backbone as `grounded_v14`)
//! to simultaneously:
//! 1. **Recall missed in-window relations (`+C<n>`)** from an enumerated list of unlinked,
//!    schema-compatible entity pairs within the grounding window (`gap <= 2` for `Coherent` /
//!    `Snippet`, `gap == 0` for `Independent`).
//! 2. **Prune unsupported/wrong existing relations (`-R<n>`)** such as co-equal coalition
//!    partners mis-labeled `SUBSIDIARY_OF`, merger predecessors, reversed directions, or
//!    speculative co-occurrences.
//! 3. (On `Snippet` only) optionally flag peripheral adjectival-demonym or non-core entities
//!    (`-E<n>`) that are not anchored by any verified relation.

use std::collections::{BTreeMap, HashMap, HashSet};

use crate::ir::{HeldFact, HeldReason, Modality, OntologyIR, Provenance, Relation};
use crate::pipeline::grounded_v14::decision::{norm_name, DiscourseMode};
use crate::pipeline::grounded_v7::glean::entity_name;
use crate::schema::OntologySchema;

use super::pair_recall::PairCandidate;

pub const PROMPT_VERSION_AUDIT_COHERENT_V15: &str = "grounded-v15.1-audit-coherent";
pub const PROMPT_VERSION_AUDIT_INDEPENDENT_V15: &str = "grounded-v15.1-audit-independent";
pub const PROMPT_VERSION_CRITIC_INDEPENDENT_V15: &str = "grounded-v15.2-critic-independent";
pub const PROMPT_VERSION_CRITIC_SUBSIDIARY_V15: &str = "grounded-v15.4-critic-subsidiary";
pub const PROMPT_VERSION_CRITIC_COHERENT_V15: &str = "grounded-v15.5-critic-coherent";
pub const PROMPT_VERSION_CRITIC_SNIPPET_V15: &str = "grounded-v15.6-critic-snippet";
pub const PROMPT_VERSION_AUDIT_SNIPPET_V15: &str = "grounded-v15.1-audit-snippet";
pub const PROMPT_VERSION_KO_BOUNDARY_V15: &str = "grounded-v15.7-ko-boundary";
pub const PROMPT_VERSION_COHERENT_COT_V15: &str = "grounded-v15.7-coherent-cot";
pub const PROMPT_VERSION_SENT_REL_V15: &str = "grounded-v15.9-sent-rel";
pub const PROMPT_VERSION_SNIPPET_REL_V15: &str = "grounded-v15.9-snippet-rel";

/// Entity-conditioned single-sentence relation extractor for non-Hangul `Independent` mode.
/// Runs AFTER `acronym_split` and `demonym_drop` on ONLY the entities present in that sentence.
pub fn sent_rel_extract_system_prompt() -> String {
    "You are a precision Same-Sentence Relation Extractor.\n\
You are given ONE standalone sentence and ONLY the verified entities E1..Em that appear in it.\n\
Extract ONLY the directed relations EXPLICITLY stated in this sentence among E1..Em, from these 4 types:\n\
- `WORKS_FOR(Person -> Organization)`: Person is explicitly a member, leader, politician, player, researcher, artist, or employee of Organization.\n\
- `SUBSIDIARY_OF(Organization -> Organization)`: OrgA is explicitly a sub-unit, wing, division, or constituent member INSIDE a named parent organization, umbrella coalition, or joint list OrgB. \
NEVER emit between two co-equal partner parties that 'ran in a coalition with' or 'allied with' each other. \
NEVER emit when OrgA 'merged with' other parties 'to form OrgB'.\n\
- `LOCATED_IN(Organization -> Location)`: Organization is explicitly situated, based, headquartered, or operating as an organization/party of Location (e.g. 'In Australia, ... parties such as X', 'X in City/Country', 'X stood in Constituency'). \
NEVER emit if Location ONLY appears as part of Organization's own name without being separately stated.\n\
- `WITHIN(Location -> Location)`: LocA is explicitly situated inside larger LocB in this sentence.\n\
\nRules:\n\
1. Check EVERY schema-valid pair in E1..Em carefully, including parenthetical acronyms.\n\
2. Keep exact direction (`source -> target`) matching the types above.\n\
3. Write a brief verbatim quote/reason in the 5th field for each relation.\n\
4. Output ONLY lines of the form:\n\
+R|<RelationType>|E<src>|E<dst>|<brief reason>\n\
Or `NONE` if no explicit relation holds in this sentence.\n".to_string()
}

/// Entity-conditioned core relation extractor for `Snippet` mode (multilingual Wikipedia leads).
/// Runs AFTER `same_place_merge` and `legal_suffix_aliases`.
pub fn snippet_rel_extract_system_prompt(schema: &OntologySchema) -> String {
    let mut s = String::with_capacity(2000);
    s.push_str(
        "You are a precision Knowledge Graph Relation Extractor for a short multilingual encyclopedic lead snippet.\n\
You are given the snippet text and the verified entities E1..Ek (with aliases already merged).\n\
Extract ONLY the core, directly and unambiguously asserted relations among E1..Ek:\n\n\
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
        "\nRules:\n\
1. Extract direct, explicitly stated core facts about the snippet's main subject(s) and places (e.g. `WITHIN`, `LOCATED_IN`, `CITIZEN_OF`, `SUBSIDIARY_OF`, `FOUNDED_BY`).\n\
2. Include direct geographic containment (`City -> State`, `City -> Country`, `State -> Country`) when both are in E1..Ek.\n\
3. Do NOT emit `WITHIN(A -> C)` or `SUBSIDIARY_OF(A -> C)` when A 'merged with' B 'to form C'.\n\
4. Do NOT emit `BORN_IN`, `DIED_IN`, or `WORKS_FOR` from parenthetical life dates like '(* 1868 in X; † 1920 in Y)' unless explicitly stated in the main prose.\n\
5. Keep exact direction (`source -> target`) matching the schema types.\n\
6. Output ONLY lines of the form:\n\
+R|<RelationType>|E<src>|E<dst>|<brief reason>\n\
Or `NONE` if no clear relation holds.\n",
    );
    s
}

/// Parse `+R|<RelType>|E<src>|E<dst>[|<reason>]` for any schema relation type into 0-based `(rel_type, src_idx, dst_idx)`.
pub fn parse_indexed_rels(raw: &str) -> Vec<(String, usize, usize)> {
    let mut out = Vec::new();
    for line in raw.lines() {
        let l = line.trim().trim_start_matches(['*', '`', ' ']).trim();
        if l.is_empty() || l.eq_ignore_ascii_case("NONE") || l.eq_ignore_ascii_case("OK") {
            continue;
        }
        let parts: Vec<&str> = l.split('|').map(str::trim).collect();
        if parts.len() >= 4 && (parts[0] == "+R" || parts[0] == "R") {
            let rt = parts[1];
            let s = parts[2]
                .trim_start_matches(['E', 'e'])
                .parse::<usize>()
                .ok();
            let t = parts[3]
                .trim_start_matches(['E', 'e'])
                .parse::<usize>()
                .ok();
            if let (Some(si), Some(ti)) = (s, t) {
                if !rt.is_empty() && si > 0 && ti > 0 && si != ti {
                    out.push((rt.to_string(), si - 1, ti - 1));
                }
            }
        }
    }
    out
}

/// Korean NER boundary & type refiner for Hangul `Independent` sentence collections.
pub fn ko_boundary_system_prompt() -> String {
    "You are a precision Korean Named Entity Recognition (KLUE-NER) Boundary Auditor.\n\
Given numbered Korean sentences [S1]..[Sn] and already-extracted entities E1..Ek, fix ONLY clear Korean entity boundary or type errors:\n\
1. `FIX|E<n>|<Type>|<exact verbatim span>`: \n\
   - Strip attached Korean titles, roles, or honorifics from Person names (e.g. '유시진 대위' -> '유시진', '박씨' -> '박', '이 전 회장' -> '이', '김 선수' -> '김').\n\
   - Retype a country/city acting as a sports team or national government agent from `Location` to `Organization` ONLY when the sentence clearly uses it as an institutional/team agent (e.g. '한국팀은 이탈리아를 꺾고', '미국의 안보과제').\n\
2. `SPLIT|E<n>|<Type1>|<exact span1>|<Type2>|<exact span2>`: \n\
   - Split a merged `<Country> <media modifier> <Media>` phrase (e.g. '영국 일간 텔레그래프' -> `Location|영국` and `Organization|텔레그래프`).\n\
3. `+E|<Type>|<exact verbatim span>`: \n\
   - Add ONLY clearly missed Korean institutional organizations (`정부`, `검찰`, `경찰`, `국회`, `법원`) or bare Korean person surnames before `씨`/`전`/`현` + title (`장`, `박`, `이`) that appear VERBATIM in a sentence and are missing from E1..Ek.\n\
\nEvery span MUST appear VERBATIM in the sentences. Be conservative: output `OK` if nothing needs fixing.\n\
Output ONLY lines of the form `FIX|...`, `SPLIT|...`, `+E|...`, or `OK`. No prose.\n".to_string()
}

#[derive(Debug, Default)]
pub struct ParsedKoBoundary {
    pub fixes: Vec<(usize, String, String)>,
    pub splits: Vec<(usize, String, String, String, String)>,
    pub adds: Vec<(String, String)>,
}

pub fn parse_ko_boundary(raw: &str) -> ParsedKoBoundary {
    let mut out = ParsedKoBoundary::default();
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
        } else if parts.len() >= 3
            && parts[0] == "+E"
            && !parts[1].is_empty()
            && !parts[2].is_empty()
        {
            out.adds.push((parts[1].to_string(), parts[2].to_string()));
        }
    }
    out
}

/// Evidence-grounded CoT relation recovery prompt for `Coherent` mode (`WITHIN`, `LOCATED_IN`, `CITIZEN_OF`).
pub fn coherent_cot_system_prompt() -> String {
    "You are a high-precision Knowledge Graph Relation Auditor for a coherent encyclopedic document.\n\
Given numbered sentences [S1]..[Sn], extracted entities E1..Ek, and already-extracted relations R1..Rm, \
find ONLY high-confidence MISSED relations among E1..Ek of these three types:\n\
- `WITHIN(Location -> Location)`: city/town/county/venue/feature inside a state/province/country, or state/province/region inside a country/demonym. \
NEVER reverse direction; NEVER link a country to a broad continent/region unless explicitly stated.\n\
- `LOCATED_IN(Organization -> Location)`: organization headquartered, based, or a national/regional/municipal institution of that city/state/country/demonym. \
NEVER admit merely because the organization visited, filmed, played, or held an event there.\n\
- `CITIZEN_OF(Person -> Location)`: person who is a citizen/national of that country/demonym (stated directly, or clearly entailed by representing its national team/military/government, or described with that nationality). \
NEVER admit merely because the person visited, competed, or performed there.\n\
\nRules:\n\
1. Both E<src> and E<dst> MUST be from E1..Ek, match the exact types above, NOT already be in R1..Rm, and appear within 3 consecutive sentences of each other.\n\
2. For EACH missed relation, write a brief factual justification in the 5th field.\n\
3. Be STRICT about precision: emit ONLY relations you are >= 90% confident are true.\n\
\nOutput ONLY lines of the form:\n\
+R|<RelationType>|E<src>|E<dst>|<brief factual justification>\n\
Or `NONE` if no high-confidence relations are missing.\n".to_string()
}

/// Parse `+R|<RelType>|E<src>|E<dst>[|<reason>]` into 0-based `(rel_type, src_idx, dst_idx)`.
pub fn parse_coherent_cot(raw: &str) -> Vec<(String, usize, usize)> {
    let mut out = Vec::new();
    for line in raw.lines() {
        let l = line.trim().trim_start_matches(['*', '`', ' ']).trim();
        if l.is_empty() || l.eq_ignore_ascii_case("NONE") || l.eq_ignore_ascii_case("OK") {
            continue;
        }
        let parts: Vec<&str> = l.split('|').map(str::trim).collect();
        if parts.len() >= 4 && parts[0] == "+R" {
            let rt = parts[1];
            if !matches!(rt, "WITHIN" | "LOCATED_IN" | "CITIZEN_OF") {
                continue;
            }
            let s = parts[2]
                .trim_start_matches(['E', 'e'])
                .parse::<usize>()
                .ok();
            let t = parts[3]
                .trim_start_matches(['E', 'e'])
                .parse::<usize>()
                .ok();
            if let (Some(si), Some(ti)) = (s, t) {
                if si > 0 && ti > 0 && si != ti {
                    out.push((rt.to_string(), si - 1, ti - 1));
                }
            }
        }
    }
    out
}

/// Laser-focused drop-only critic for `Coherent` mode auditing ONLY high-FP biographical/org
/// relations (`WORKS_FOR`, `SUBSIDIARY_OF`, `BORN_IN`, `DIED_IN`, `FOUNDED_BY`).
pub fn coherent_biographical_critic_system_prompt() -> String {
    "You are a precision auditor checking biographical and organizational relations (`WORKS_FOR`, `SUBSIDIARY_OF`, `BORN_IN`, `DIED_IN`, `FOUNDED_BY`) in a coherent document.\n\
Output `-R<n>` ONLY when a listed relation is clearly WRONG or UNSUPPORTED by the text:\n\
1. DROP `WORKS_FOR(Person -> Org)` if Person merely competed against, performed at, was nominated by, ran for office in (without being a member), or is only loosely associated with Org.\n\
2. DROP `SUBSIDIARY_OF(OrgA -> OrgB)` if OrgA is NOT actually a division, subsidiary, or sub-unit owned/controlled by OrgB (e.g. a school merely funded by a government, or two separate bodies).\n\
3. DROP `BORN_IN` / `DIED_IN` / `FOUNDED_BY` if the text does NOT explicitly state that birth place, death place, or founder.\n\
\nKEEP every relation that IS genuinely supported by the text. Be conservative: when in doubt, KEEP.\n\
\nOutput ONLY lines of the form `-R<n>` (or `OK` if all listed relations should be kept). No prose.\n".to_string()
}

/// Laser-focused drop-only critic for `Snippet` mode removing ONLY merger-into containment
/// and parenthetical life-date links while preserving all direct `WITHIN`/`LOCATED_IN`/`CITIZEN_OF`.
pub fn snippet_precision_critic_system_prompt() -> String {
    "You are a conservative Relation Precision Auditor for a short encyclopedic lead snippet.\n\
Output `-R<n>` ONLY when a listed relation is clearly WRONG because of one of these specific errors:\n\
1. `WITHIN(A -> C)` or `SUBSIDIARY_OF(A -> C)` where A 'merged with' B 'to form C' (predecessor municipalities/organizations that merged to form a new entity are NOT contained in or subsidiaries of C).\n\
2. `BORN_IN` or `DIED_IN` extracted ONLY from parenthetical life dates like '(* 7. November 1868 in X; † 1. Juli 1920 in Y)' or '(City, Region; 1996)'.\n\
3. Reversed direction (e.g. Country `WITHIN` City) or completely unsupported relation.\n\
\nKEEP all direct, valid `WITHIN`, `CITIZEN_OF`, `LOCATED_IN`, `SUBSIDIARY_OF`, `FOUNDED_BY` relations. When in doubt, KEEP.\n\
\nOutput ONLY lines of the form `-R<n>` (or `OK` if all listed relations should be kept). No prose.\n".to_string()
}

/// Laser-focused `SUBSIDIARY_OF`-only precision critic for `Independent` mode.
/// Drops ONLY co-equal coalition partners and merger predecessors while preserving
/// genuine sub-units, divisions, and constituent members of umbrella organizations/coalitions.
pub fn subsidiary_critic_system_prompt() -> String {
    "You are a precision auditor checking ONLY `SUBSIDIARY_OF(OrgA -> OrgB)` relations in independent standalone sentences.\n\
Output `-R<n>` ONLY when a `SUBSIDIARY_OF(A -> B)` relation is clearly WRONG because:\n\
1. A and B are CO-EQUAL partner parties/groups that 'ran in a coalition with', 'allied with', or 'cooperated with' each other (neither is a subsidiary or member of the other).\n\
2. A 'merged with' other parties 'to form B' (a predecessor party that dissolved/merged into a newly formed successor party B is NOT a subsidiary of B).\n\
3. The direction is reversed (B is actually a sub-unit of A), or A and B have no part-of/membership relation.\n\
\nKEEP `SUBSIDIARY_OF(A -> B)` when A is a sub-unit, wing, division, chapter, or constituent member/party INSIDE a named parent organization, umbrella coalition, or joint electoral list B.\n\
\nOutput ONLY lines of the form `-R<n>` (or `OK` if all listed relations should be kept). No prose.\n".to_string()
}

/// Focused drop-only same-sentence relation precision critic for `Independent` mode.
/// Audits existing relations R1..Rr without adding new candidates.
pub fn independent_critic_system_prompt(schema: &OntologySchema) -> String {
    let mut s = String::with_capacity(1800);
    s.push_str(
        "You are a strict Same-Sentence Relation Precision Auditor for independent standalone sentences.\n\
Each numbered sentence [S1]..[Sn] is independent. You are given extracted entities E1..Ek \
and candidate same-sentence relations R1..Rr.\n\n\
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
        "\nOutput `-R<n>` for EVERY relation that should be DROPPED because it is NOT directly and accurately supported in that sentence:\n\
1. DROP `SUBSIDIARY_OF(A -> B)` if A and B are co-equal partner parties/groups that 'ran in a coalition with', \
'allied with', or 'formed a joint list with' each other (neither is a subsidiary of the other).\n\
2. DROP `SUBSIDIARY_OF(A -> B)` if A 'merged with' other parties 'to form B' (a predecessor that merged into a new party is NOT a subsidiary of B).\n\
3. DROP `LOCATED_IN(Org -> Loc)` if the sentence merely mentions Org and Loc together (e.g. an event/election/visit/award in Loc, or an international org acting in Loc) \
WITHOUT explicitly stating that Org is based, headquartered, or operates as a party/organization of Loc.\n\
4. DROP `WORKS_FOR(Person -> Org)` if Person merely competed against, criticized, performed at, studied at, or was loosely associated with Org.\n\
5. DROP any relation with reversed direction, wrong type, or cross-sentence inference.\n\
\nKEEP relations that ARE explicitly stated in the sentence (e.g. 'In Australia, ... parties such as X' -> `LOCATED_IN`, \
explicit member/leader/employee -> `WORKS_FOR`, explicit sub-unit/wing/member of a named umbrella org -> `SUBSIDIARY_OF`, \
explicit geographic containment -> `WITHIN`).\n\
\nOutput ONLY lines of the form `-R<n>` (or `OK` if all relations should be kept). No prose.\n",
    );
    s
}

#[derive(Debug, Default)]
pub struct ParsedAudit {
    /// 0-based indices into `add_cands` to admit.
    pub admit_cands: HashSet<usize>,
    /// 0-based indices into `existing_rels` to drop.
    pub drop_rels: HashSet<usize>,
    /// 0-based indices into `ir.entities` to drop (used conservatively on `Snippet`).
    pub drop_ents: HashSet<usize>,
}

fn entity_label(ir: &OntologyIR, idx: usize) -> String {
    let e = &ir.entities[idx];
    let name = entity_name(e);
    let aliases: Vec<&str> = e
        .aliases
        .iter()
        .map(String::as_str)
        .filter(|a| norm_name(a) != norm_name(&name))
        .take(2)
        .collect();
    if aliases.is_empty() {
        name
    } else {
        format!("{name} [aka {}]", aliases.join("; "))
    }
}

pub fn system_prompt(schema: &OntologySchema, mode: DiscourseMode) -> String {
    let mut s = String::with_capacity(2400);
    match mode {
        DiscourseMode::Coherent => {
            s.push_str(
                "You are a precision Knowledge Graph Relation Auditor for a coherent encyclopedic document.\n\
You are given numbered sentences [S1]..[Sn], extracted entities E1..Ek, already-extracted relations R1..Rr, \
and UNLINKED candidate pairs C1..Cm (all within a 3-sentence window).\n\n",
            );
        }
        DiscourseMode::Independent => {
            s.push_str(
                "You are a strict Same-Sentence Relation Auditor for a collection of independent standalone sentences.\n\
Each numbered sentence [S1]..[Sn] is independent. You are given extracted entities E1..Ek, \
existing same-sentence relations R1..Rr, and unlinked same-sentence candidate pairs C1..Cm.\n\n",
            );
        }
        DiscourseMode::Snippet => {
            s.push_str(
                "You are a precision Knowledge Graph Auditor for a short encyclopedic lead snippet.\n\
You are given the snippet sentences [S1]..[Sn], extracted entities E1..Ek, existing relations R1..Rr, \
and unlinked candidate pairs C1..Cm.\n\n",
            );
        }
    }

    s.push_str("Schema relation types (source -> target):\n");
    for rt in &schema.relation_types {
        s.push_str(&format!("- {}({} -> {})", rt.name, rt.source, rt.target));
        if let Some(ref d) = rt.description {
            s.push_str(&format!(": {d}"));
        }
        s.push('\n');
    }

    match mode {
        DiscourseMode::Coherent => {
            s.push_str(
                "\nTask 1 — ADMIT clearly true missed relations (`+C<n>`):\n\
Inspect EVERY candidate C1..Cm carefully and emit `+C<n>` when the relation is genuinely true \
given the document text and standard geographic/institutional facts:\n\
- `WITHIN(LocA -> LocB)`: ADMIT if LocA is geographically or administratively inside LocB \
(city/town/county/venue/feature -> state/province/country/continent; state/province/region -> country/demonym). \
NEVER reverse direction; NEVER link sibling/disjoint places.\n\
- `LOCATED_IN(Org -> Loc)`: ADMIT if Org is headquartered, based, or a national/local/regional institution \
of Loc (e.g. a city council in its city/state/country, a national agency/military/university/team/party in its country/city). \
Do NOT admit merely because Org visited, performed, competed, or filmed in Loc.\n\
- `CITIZEN_OF(Person -> Loc)`: ADMIT if Person is a national/citizen of Loc (directly stated, or clearly entailed \
by representing its national team/military/government, or described with that nationality). \
Do NOT admit merely because Person visited, competed, or worked in Loc.\n\
\nTask 2 — DROP clearly wrong existing relations (`-R<n>`):\n\
Emit `-R<n>` ONLY for existing relations that are clearly unsupported, reversed, or speculative:\n\
- `WORKS_FOR` where the person merely competed against, performed at, was nominated by, or is loosely associated with the org.\n\
- `LOCATED_IN` where the org merely filmed, played, operated a branch, or held an event in that place.\n\
- `BORN_IN` / `DIED_IN` / `FOUNDED_BY` / `SUBSIDIARY_OF` not actually stated in the text.\n\
Do NOT drop valid `WITHIN`, `CITIZEN_OF`, or true `LOCATED_IN`.\n\
\nOutput ONLY lines of the form `+C<n>` or `-R<n>` (or `OK` if no changes). No prose, no explanations.\n",
            );
        }
        DiscourseMode::Independent => {
            s.push_str(
                "\nTask 1 — ADMIT explicitly stated same-sentence relations (`+C<n>`):\n\
Emit `+C<n>` ONLY when the SAME sentence directly states the relation:\n\
- `LOCATED_IN(Org -> Loc)`: ADMIT when the sentence explicitly situates Org in Loc \
(e.g. 'In Australia, ... parties such as X', 'In the United States, ... organizations include X', \
'X in/of City/Country', 'X based/headquartered in Loc', 'X stood in Constituency').\n\
- `WORKS_FOR(Person -> Org)`: ADMIT when the sentence explicitly states Person is a member, leader, \
founder/politician, player, researcher, or employee of Org.\n\
- `SUBSIDIARY_OF(OrgA -> OrgB)`: ADMIT ONLY when OrgA is explicitly a sub-unit, wing, division, \
or constituent member INSIDE a named parent organization or umbrella coalition OrgB.\n\
- `WITHIN(LocA -> LocB)`: ADMIT when LocA is explicitly situated inside LocB in the sentence.\n\
\nTask 2 — DROP wrong existing relations (`-R<n>`):\n\
Emit `-R<n>` for EVERY existing relation that violates strict same-sentence semantics:\n\
- DROP `SUBSIDIARY_OF(A -> B)` if A and B are co-equal partner parties that 'ran in a coalition with' \
or 'allied with' each other (neither is a subsidiary of the other!).\n\
- DROP `SUBSIDIARY_OF(A -> B)` if A 'merged with' other parties 'to form B' (a predecessor that merged \
into a new party is NOT a current subsidiary of B).\n\
- DROP any relation with reversed direction, wrong relation type, or mere co-occurrence without an explicit link.\n\
\nOutput ONLY lines of the form `+C<n>` or `-R<n>` (or `OK` if no changes). No prose, no explanations.\n",
            );
        }
        DiscourseMode::Snippet => {
            s.push_str(
                "\nTask 1 — ADMIT directly stated core relations (`+C<n>`):\n\
Emit `+C<n>` ONLY when the snippet directly and unambiguously asserts the relation:\n\
- `WITHIN(LocA -> LocB)`: LocA is explicitly located in LocB (including via a country's nationality adjective when merged, e.g. 'Edmonton (Alberta, Canada)' or 'X in Y, Z').\n\
- `LOCATED_IN(Org -> Loc)`: Org is explicitly described as a <nationality> company/org or headquartered/based in Loc.\n\
- `CITIZEN_OF(Person -> Loc)`: Person is explicitly described as a <nationality> person/singer/politician/etc.\n\
- `SUBSIDIARY_OF(OrgA -> OrgB)`: OrgA is explicitly owned by or a subsidiary/division of OrgB.\n\
\nTask 2 — DROP noisy or incorrect existing relations (`-R<n>`):\n\
Emit `-R<n>` if an existing relation is:\n\
- A merger into a new municipality/org ('A merged with B to form C' is NOT `WITHIN(A -> C)` or `SUBSIDIARY_OF(A -> C)`).\n\
- A speculative co-occurrence, reversed direction, or wrong type.\n\
- An indirect multi-hop jump when both intermediate steps are already separate or peripheral background.\n\
\nOutput ONLY lines of the form `+C<n>` or `-R<n>` (or `OK` if no changes). No prose, no explanations.\n",
            );
        }
    }
    s
}

pub fn user_prompt(
    raw_sents: &[String],
    ir: &OntologyIR,
    existing_rels: &[(usize, &Relation)],
    add_cands: &[PairCandidate],
) -> String {
    let mut u = String::with_capacity(2048);
    u.push_str("Sentences:\n");
    for (i, s) in raw_sents.iter().enumerate() {
        u.push_str(&format!("[S{}] {}\n", i + 1, s));
    }

    u.push_str("\nEntities:\n");
    let id_to_idx: HashMap<&str, usize> = ir
        .entities
        .iter()
        .enumerate()
        .map(|(i, e)| (e.id.as_str(), i))
        .collect();
    for (i, e) in ir.entities.iter().enumerate() {
        u.push_str(&format!(
            "E{}|{}|{}\n",
            i + 1,
            e.entity_type,
            entity_label(ir, i)
        ));
    }

    u.push_str("\nExisting relations (candidate for -R<n>):\n");
    if existing_rels.is_empty() {
        u.push_str("(none)\n");
    } else {
        for (k, (_, r)) in existing_rels.iter().enumerate() {
            let sn = id_to_idx
                .get(r.source_id.as_str())
                .map(|&i| entity_label(ir, i))
                .unwrap_or_else(|| r.source_id.clone());
            let tn = id_to_idx
                .get(r.target_id.as_str())
                .map(|&i| entity_label(ir, i))
                .unwrap_or_else(|| r.target_id.clone());
            u.push_str(&format!(
                "R{}|{}|{} -> {}\n",
                k + 1,
                r.relation_type,
                sn,
                tn
            ));
        }
    }

    u.push_str("\nUnlinked candidate pairs (candidate for +C<n>):\n");
    if add_cands.is_empty() {
        u.push_str("(none)\n");
    } else {
        for (k, c) in add_cands.iter().enumerate() {
            u.push_str(&format!(
                "C{}|{}|{} -> {} (S{})\n",
                k + 1,
                c.rel_type,
                entity_label(ir, c.src),
                entity_label(ir, c.dst),
                c.sent + 1
            ));
        }
    }
    u
}

pub fn parse_audit(raw: &str) -> ParsedAudit {
    let mut out = ParsedAudit::default();
    for line in raw.lines() {
        let l = line.trim().trim_start_matches(['*', '`', ' ']).trim();
        if l.is_empty()
            || l.starts_with("```")
            || l.eq_ignore_ascii_case("OK")
            || l.eq_ignore_ascii_case("NONE")
        {
            continue;
        }
        // Accept `+C12`, `+C|C12`, `+C|12`, `-R3`, `-R|R3`, `-R|3`, `-E4`, `-E|E4`
        let compact = l.replace('|', " ");
        let first = compact.split_whitespace().next().unwrap_or("");
        let rest = compact.split_whitespace().nth(1).unwrap_or("");
        if let Some(num) = first
            .strip_prefix("+C")
            .or_else(|| first.strip_prefix("+c"))
        {
            let num_s = if num.is_empty() {
                rest.trim_start_matches(['C', 'c'])
            } else {
                num
            };
            if let Ok(n) = num_s
                .trim_end_matches(|c: char| !c.is_ascii_digit())
                .parse::<usize>()
            {
                if n > 0 {
                    out.admit_cands.insert(n - 1);
                }
            }
        } else if let Some(num) = first
            .strip_prefix("-R")
            .or_else(|| first.strip_prefix("-r"))
        {
            let num_s = if num.is_empty() {
                rest.trim_start_matches(['R', 'r'])
            } else {
                num
            };
            if let Ok(n) = num_s
                .trim_end_matches(|c: char| !c.is_ascii_digit())
                .parse::<usize>()
            {
                if n > 0 {
                    out.drop_rels.insert(n - 1);
                }
            }
        } else if let Some(num) = first
            .strip_prefix("-E")
            .or_else(|| first.strip_prefix("-e"))
        {
            let num_s = if num.is_empty() {
                rest.trim_start_matches(['E', 'e'])
            } else {
                num
            };
            if let Ok(n) = num_s
                .trim_end_matches(|c: char| !c.is_ascii_digit())
                .parse::<usize>()
            {
                if n > 0 {
                    out.drop_ents.insert(n - 1);
                }
            }
        }
    }
    out
}

/// Apply parsed audit decisions to `ir`. Returns `(added_rels, dropped_rels)`.
pub fn apply_audit(
    ir: &mut OntologyIR,
    raw_sents: &[String],
    existing_rel_indices: &[usize],
    add_cands: &[PairCandidate],
    parsed: &ParsedAudit,
) -> (usize, usize) {
    let drop_indices: HashSet<usize> = parsed
        .drop_rels
        .iter()
        .filter_map(|&k| existing_rel_indices.get(k).copied())
        .collect();

    let mut dropped = 0usize;
    if !drop_indices.is_empty() {
        let mut keep = Vec::with_capacity(ir.relations.len());
        for (ri, r) in ir.relations.drain(..).enumerate() {
            if drop_indices.contains(&ri) {
                ir.held.push(HeldFact {
                    ends: Default::default(),
                    detail: None,
                    kind: "relation".to_string(),
                    fact_type: r.relation_type.clone(),
                    name: format!("{} -> {}", r.source_id, r.target_id),
                    reason: HeldReason::LowAgreement,
                    confidence: Some(0.1),
                    provenance: r.provenance.first().cloned(),
                });
                dropped += 1;
            } else {
                keep.push(r);
            }
        }
        ir.relations = keep;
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

    let mut added = 0usize;
    let mut next = ir.relations.len() + 1;
    let mut admitted: Vec<usize> = parsed.admit_cands.iter().copied().collect();
    admitted.sort_unstable();
    for k in admitted {
        let Some(c) = add_cands.get(k) else { continue };
        let src_id = ir.entities[c.src].id.clone();
        let dst_id = ir.entities[c.dst].id.clone();
        if src_id == dst_id || !seen.insert((c.rel_type.clone(), src_id.clone(), dst_id.clone())) {
            continue;
        }
        let mut id = format!("rel_v15a_{next}");
        while ir.relations.iter().any(|r| r.id == id) {
            next += 1;
            id = format!("rel_v15a_{next}");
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
            source_id: src_id,
            target_id: dst_id,
            properties: BTreeMap::new(),
            confidence: Some(0.85),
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
    fn parses_audit_lines() {
        let raw = "\
+C1
+C|C4
-R2
-R|R7
OK
";
        let p = parse_audit(raw);
        assert!(p.admit_cands.contains(&0));
        assert!(p.admit_cands.contains(&3));
        assert!(p.drop_rels.contains(&1));
        assert!(p.drop_rels.contains(&6));
    }
}
