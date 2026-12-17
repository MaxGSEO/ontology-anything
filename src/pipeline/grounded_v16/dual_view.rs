//! Dual-View Diverse Extraction (View B: Few-Shot CoT) + Disagreement-Driven Jev Fusion
//! for `grounded_v16`.
//!
//! Strictly uses fixed `google/gemini-3-flash-preview` + TypeSafe `Jev` (`typesafe/jev-1.14`).
//! View A is `grounded_v15`'s direct extraction; View B is an independent Few-Shot CoT view
//! tailored to each discourse mode. Consensus facts ($A \cap B$) are kept directly while
//! disagreement facts ($A \triangle B$) are adjudicated by TypeSafe Jev with calibrated
//! per-mode thresholds.

use std::collections::{BTreeMap, HashMap, HashSet};

use crate::ir::{Entity, Modality, OntologyIR, Provenance, Relation};
use crate::pipeline::grounded_v14::decision::{
    is_grounded_name, norm_name, share_sentence_window, DiscourseMode,
};
use crate::pipeline::grounded_v7::glean::{entity_name, MAX_SENTENCE_GAP};
use crate::schema::OntologySchema;

pub const PROMPT_VERSION_VB_COHERENT: &str = "grounded-v16.4-vb-coherent-cot";
pub const PROMPT_VERSION_VB_IND_EN: &str = "grounded-v16.4-vb-ind-en-cot";
pub const PROMPT_VERSION_VB_IND_KO: &str = "grounded-v16.4-vb-ind-ko-cot";
pub const PROMPT_VERSION_VB_SNIPPET: &str = "grounded-v16.4-vb-snippet-cot";
pub const PROMPT_VERSION_COH_GEO_V16_5: &str = "grounded-v16.5-coh-geo-cot";
pub const PROMPT_VERSION_COH_BIO_V16_5: &str = "grounded-v16.5-coh-bio-cot";
pub const PROMPT_VERSION_JUDGE_V16_5: &str = "grounded-v16.5-disagreement-judge";
pub const PROMPT_VERSION_VC_COHERENT: &str = "grounded-v16.6-vc-coherent-sent";
pub const PROMPT_VERSION_VC_IND_EN: &str = "grounded-v16.6-vc-ind-en-prec";
pub const PROMPT_VERSION_VC_IND_KO: &str = "grounded-v16.6-vc-ind-ko-doc";
pub const PROMPT_VERSION_VC_SNIPPET: &str = "grounded-v16.6-vc-snippet-wd";
pub const PROMPT_VERSION_COH_COREF_V16_8: &str = "grounded-v16.8-coh-coref";
pub const PROMPT_VERSION_VB_IND_KO_NATIVE: &str = "grounded-v16.8-vb-ind-ko-native";
pub const PROMPT_VERSION_IND_REL_JUDGE_V16_8: &str = "grounded-v16.8-ind-sent-rel-judge";
pub const PROMPT_VERSION_EN_GLOSS_V16_9: &str = "grounded-v16.9-en-gloss";

/// Faithful English gloss translator for non-English snippets so TypeSafe Jev (`typesafe/jev-1.14`)
/// scores multilingual entities and relations with English-level calibration.
pub fn en_gloss_system_prompt() -> String {
    "Translate the given short encyclopedic snippet into faithful, literal English.\n\
Keep every original proper name in parentheses right after its English translation \
(e.g. `Spijkenisse (斯派克尼瑟) is a town in South Holland (南荷兰省), Netherlands (荷兰)`).\n\
Do NOT add outside facts or omit any entity. Output ONLY the English translation.\n"
        .to_string()
}

/// Coherent Pronoun & Coreference Resolver: rewrites the document replacing ambiguous
/// third-person pronouns (`he`, `she`, `his`, `her`, `it`, `its`, `they`, `their`) with
/// their explicit antecedent entity names so downstream extraction & Jev scoring see
/// unambiguous mentions in every sentence.
pub fn coh_coref_system_prompt() -> String {
    "You are a precision Coreference Resolution Rewriter.\n\
Given numbered sentences [S1]..[Sn] of an encyclopedic article, rewrite each sentence [S1]..[Sn] \
replacing ONLY third-person pronouns (`he`, `she`, `him`, `her`, `his`, `hers`, `it`, `its`, `they`, `them`, `their`) \
and generic definite anaphors (`the company`, `the city`, `the university`, `the party`, `the band`) \
with the exact verbatim proper name of their antecedent from the article.\n\
Keep every other word, fact, and proper name IDENTICAL. Do NOT add new facts or drop sentences.\n\
Output ONLY the rewritten numbered sentences `[S1] ...` through `[Sn] ...`.\n".to_string()
}

/// Native Korean Few-Shot CoT NER prompt for `KLUE-NER` (written in Korean for sharper
/// Korean morphological boundaries and country-as-Organization vs Location disambiguation).
pub fn view_b_independent_ko_native_system_prompt() -> String {
    "당신은 한국어 개체명 인식(KLUE-NER) 정밀 분석가입니다.\n\
주어진 단일 한국어 문장에서 다음 3가지 타입의 개체명만 원문 표기 그대로(VERBATIM) 추출하세요. 관계(R)는 추출하지 마세요.\n\
- Person: 실존/등장 인물 이름, 성씨 단독 지칭(`박`, `김`, `이`, `장`), 익명 이니셜(`A`, `B`, `K`), 외래어 인명(`클래퍼`, `두우항`, `마니`, `바나`).\n\
  * 필수: 이름 뒤에 붙은 호칭·직함·신분(`씨`, `군`, `양`, `국장`, `대위`, `총리`, `차관`, `감독`, `선수`, `회장`, `대표`, `의원`, `장관`, `대통령`, `교수`, `기자`, `박사`, `전`, `현`)은 반드시 제거하세요.\n\
- Organization: 기업, 정당, 언론사, 스포츠 팀, 학교, 위원회(`국회 개헌특위`), 정부/공공기관(`외교부`, `의경`, `검찰`, `법원`, `정부`), 그리고 **스포츠 대표팀이나 외교·정부 행위자로 쓰인 국가명**(`한국팀은 이탈리아를 꺾고` → `Organization|이탈리아`).\n\
  * 주의: `<국가> 일간/신문 <언론사>` 형태는 국가(`Location`)와 언론사(`Organization`)로 분리하세요.\n\
  * 주의: 특정 기관명이 아닌 일반 보통명사(예: 비특정 `보호관찰소`)는 제외하세요.\n\
- Location: 국가, 도시, 지역, 지명, 경기장/공항/역, 도로명(`자유로`), 연속된 주소 표현.\n\
- 제외: 드라마·영화·책·노래 제목(작품명), 상·행사명, 날짜, 숫자, 일반 명사.\n\
\n합성 예시 1:\n\
문장: 한국팀은 김민수 선수의 골로 스페인을 꺾고 결승에 올랐다.\n\
Reasoning: '김민수'에서 '선수' 제거; '한국팀'은 팀(Organization); '스페인'은 경기 상대팀이므로 Organization.\n\
Output:\n\
E|Organization|한국팀\n\
E|Person|김민수\n\
E|Organization|스페인\n\
\n합성 예시 2:\n\
문장: 영국 일간 가디언은 클라크 국장이 서울에서 박씨와 회동했다고 보도했다.\n\
Reasoning: '영국'(Location)과 '가디언'(Organization) 분리; '클라크 국장'→'클라크'; '박씨'→'박'; '서울'(Location).\n\
Output:\n\
E|Location|영국\n\
E|Organization|가디언\n\
E|Person|클라크\n\
E|Location|서울\n\
E|Person|박\n\
\n반드시 1줄의 `Reasoning:` 뒤에 `Output:`을 쓰고 `E|<Type>|<원문 표기>` 형식(없으면 `NONE`)만 출력하세요.\n".to_string()
}

/// Single-sentence Contrastive Relation Judge for disputed `CrossRE` relations (`DR1..DRk`).
pub fn sent_rel_judge_system_prompt() -> String {
    "You are a precision Same-Sentence Relation Adjudicator.\n\
You are given ONE standalone sentence and ONLY the disputed candidate relations DR1..DRk.\n\
For EACH DR<n>, decide `KEEP` or `DROP` based strictly on whether THIS SINGLE SENTENCE explicitly states that exact directed relation:\n\
- `WORKS_FOR(Person -> Org)`: Person is explicitly a member, leader, politician, researcher, player, artist, or employee of Org (including possessives like `X's Lab`). DROP if Person merely competed against, criticized, or was loosely associated with Org.\n\
- `SUBSIDIARY_OF(OrgA -> OrgB)`: OrgA is explicitly a sub-unit, wing, division, constituent party of a named joint list/coalition (`A, B: C`), or constituent party merging into a unified successor party (`A and B merged to form C`). DROP co-equal partner parties (`A allied with B`) and DROP acronym-to-full-name pairs.\n\
- `LOCATED_IN(Org -> Loc)`: Org is explicitly situated, based, headquartered, or operating/standing in Loc. DROP if Loc is merely an election/event location (`2009 election in Italy`) or appears only inside Org's own name.\n\
- `WITHIN(LocA -> LocB)`: LocA is explicitly situated inside larger LocB in this sentence. DROP reversed direction or mere co-mention.\n\
\nOutput ONLY one line per item:\n\
KEEP|DR<n>|<brief 1-clause reason>\n\
DROP|DR<n>|<brief 1-clause reason>\n".to_string()
}

/// View C (`Coherent`): Entity-Anchored Document Extraction focusing on complete entity
/// coverage (including standalone countries & demonyms) and direct + transitive relations.
pub fn view_c_coherent_system_prompt(schema: &OntologySchema) -> String {
    let mut s = String::with_capacity(2800);
    s.push_str(
        "You are a precision Wikipedia Knowledge Graph Extractor (Re-DocRED style).\n\
Read the article carefully and extract ALL named Person, Organization, and Location entities (including standalone countries AND nationality/demonym adjectives as separate Location entities when verbatim in text), and ALL true schema relations among them whose endpoints appear within 3 sentences.\n\n",
    );
    append_schema_block(&mut s, schema);
    s.push_str(
        "\nChecklist:\n\
1. Copy every entity name VERBATIM. Merge coreferent surface forms of the same entity as aliases (`E|Type|Name|alias1; alias2`), EXCEPT keep a country and its demonym (`Canada` vs `Canadian`) as separate Location entities if both appear verbatim.\n\
2. Check EVERY Location against larger Locations within 3 sentences (`WITHIN`: city->state, city->country/demonym, state->country/demonym, region->continent).\n\
3. Check EVERY Organization against Locations within 3 sentences (`LOCATED_IN`: org->city, org->state, org->country/demonym) and parent Orgs (`SUBSIDIARY_OF`).\n\
4. Check EVERY Person against countries/demonyms (`CITIZEN_OF`), orgs (`WORKS_FOR`, `EDUCATED_AT`, `FOUNDED_BY`), and birth/death places (`BORN_IN`, `DIED_IN`), resolving pronouns (`he`, `she`, `his`, `her`).\n\
5. Skip creative works (books, films, albums, songs), awards, events, dates, numbers, and generic phrases.\n\
\nOutput ONLY verbatim `E|` and `R|` lines (no prose, no markdown):\n\
E|<EntityType>|<exact verbatim name>[|<alias1>; <alias2>]\n\
R|<RelationType>|<source name>|<target name>\n",
    );
    s
}

/// View C (`Independent` EN): Precision-focused single-sentence extractor with explicit
/// negative constraints against common false positives.
pub fn view_c_independent_en_system_prompt(schema: &OntologySchema) -> String {
    let mut s = String::with_capacity(2400);
    s.push_str(
        "You are a high-precision Wikipedia Sentence Knowledge Graph Extractor.\n\
Extract ONLY clearly named entities and EXPLICITLY stated same-sentence relations from this single sentence.\n\n",
    );
    append_schema_block(&mut s, schema);
    s.push_str(
        "\nStrict precision checklist:\n\
1. Entities: copy VERBATIM. Strip titles (`Bishop`, `Dr.`, `President`, `Senator`) from Persons. Extract parenthetical org acronyms (`SDI`, `ADQ`, `NDP`) as their OWN `Organization` lines. Keep compound place/constituency names (`A and B`) intact. Skip standalone nationality adjectives (`Italian`, `Canadian`, `French`), generic party plurals (`Liberals`, `Democrats`), creative works, awards, events, and dates.\n\
2. Relations (ONLY `WORKS_FOR`, `SUBSIDIARY_OF`, `LOCATED_IN`, `WITHIN` — explicitly stated in this sentence):\n\
   - `WORKS_FOR(Person -> Org)`: explicit member, leader, politician, researcher, player, artist, or employee (including possessives like `X's Lab`).\n\
   - `SUBSIDIARY_OF(OrgA -> OrgB)`: sub-unit, constituent member of a named joint list/coalition, or constituent party that merged to form unified party OrgB. NEVER co-equal partners (`allied with`) and NEVER acronym->full name.\n\
   - `LOCATED_IN(Org -> Loc)`: org situated/based/operating/standing in Loc. NEVER from an event/election location (`election in Italy`) and NEVER merely because Loc is in Org's name.\n\
   - `WITHIN(LocA -> LocB)`: LocA explicitly inside larger LocB.\n\
\nOutput ONLY lines `E|...` and `R|...` (or `NONE`). No prose.\n",
    );
    s
}

/// View C (`Independent` KO): 5-sentence batch Korean NER (KLUE-NER) extractor.
pub fn view_c_independent_ko_system_prompt(schema: &OntologySchema) -> String {
    let mut s = String::with_capacity(2200);
    s.push_str(
        "You are an expert Korean Named Entity Recognition (KLUE-NER) annotator.\n\
Process each numbered Korean sentence [S1]..[Sn] independently and extract ONLY named entities (NO relations).\n\n",
    );
    append_schema_block(&mut s, schema);
    s.push_str(
        "\nKLUE-NER exact annotation guidelines:\n\
1. Copy every entity span VERBATIM from its sentence.\n\
2. `Person`: real or fictional named individuals, bare surnames before `씨`/title (`박`, `김`, `이`, `장`), anonymized initials (`A`, `K`), and foreign/transliterated names (`두우항`, `바나`, `마니`, `클래퍼`). ALWAYS strip trailing honorifics/titles/roles (`씨`, `군`, `양`, `국장`, `대위`, `총리`, `차관`, `감독`, `선수`, `회장`, `대표`, `의원`, `장관`, `대통령`, `교수`, `기자`, `박사`).\n\
3. `Organization`: companies, political parties, media outlets, sports teams, schools, committees, ministries, AND a country/city acting as a sports team or national government/diplomatic actor (`이탈리아를 꺾고` -> `Organization|이탈리아`). Split `<Country> <media modifier> <Media>` into `Location` + `Organization`. Do NOT extract unnamed generic common nouns (`보호관찰소`).\n\
4. `Location`: countries, cities, regions, landmarks, venues, roads, and contiguous address phrases.\n\
5. Do NOT extract creative works (dramas, films, songs, books), awards, events, dates, or numbers.\n\
\nOutput ONLY lines `E|<EntityType>|<exact verbatim span>` (or `NONE`). No prose.\n",
    );
    s
}

/// View C (`Snippet`): Wikidata-Core Multilingual Lead Extractor (`RED-FM`).
pub fn view_c_snippet_system_prompt(schema: &OntologySchema) -> String {
    let mut s = String::with_capacity(2400);
    s.push_str(
        "You are a precision Multilingual Wikidata Knowledge Graph Extractor for a Wikipedia lead paragraph (de, es, fr, it, zh, en).\n\
Extract ONLY the core encyclopedic entities (those that would have primary Wikidata links) and the direct Wikidata triples asserted between them.\n\n",
    );
    append_schema_block(&mut s, schema);
    s.push_str(
        "\nWikidata-core rules:\n\
1. Copy names VERBATIM. Merge bilingual parentheticals (`A（B）` / `A (B)`), legal suffixes (`X` / `X Group` / `X S.A.`), and country+demonym pairs (`Canada` / `canadien`) into ONE entity with aliases.\n\
2. Exclude: minor parenthetical birth/death places (`(* 1868 in X; † 1920 in Y)`), standalone adjectival demonyms (`spanischer`, `asturischen`, `US-amerikanische`, `anglaise`, `allemand`) unless target of `CITIZEN_OF`/`LOCATED_IN`, celestial bodies (`Lune`, `Terre`, `Tierra`), fictional characters, creative works, awards, and dates.\n\
3. Relations: emit ONLY core Wikidata triples (`WITHIN`, `CITIZEN_OF`, `LOCATED_IN`, `SUBSIDIARY_OF`, `FOUNDED_BY`) directly supported by the paragraph. Include direct `City -> Province -> Country` containment. Do NOT emit `WORKS_FOR`, parenthetical `BORN_IN`/`DIED_IN`/`WITHIN`, or merger-into `WITHIN`/`SUBSIDIARY_OF`.\n\
\nOutput ONLY lines `E|<Type>|<Name>[|<alias>]` and `R|<RelType>|<Src>|<Dst>` (or `NONE`). No prose.\n",
    );
    s
}

/// 3-View Condorcet Majority-Vote + Jev Calibration thresholds.
#[derive(Debug, Clone)]
pub struct TriViewThresholds {
    /// Entities: vote==3 always kept; vote==2 kept if P_own >= ent_v2 && P_none < ent_none_v2;
    /// vote==1 kept if P_own >= ent_v1 && P_none < ent_none_v1.
    pub ent_v2: f64,
    pub ent_none_v2: f64,
    pub ent_v1_a: f64,
    pub ent_v1_bc: f64,
    pub ent_none_v1: f64,
    /// Relations: vote==3 kept if P >= rel_v3; vote==2 kept if P >= rel_v2;
    /// vote==1 (in A) kept if P >= rel_v1_a; vote==1 (only B or C) kept if P >= rel_v1_bc.
    pub rel_v3: f64,
    pub rel_v2: f64,
    pub rel_v1_a: f64,
    pub rel_v1_bc: f64,
}

impl TriViewThresholds {
    pub fn for_mode(mode: DiscourseMode, has_hangul: bool) -> Self {
        match mode {
            DiscourseMode::Coherent => Self {
                ent_v2: 0.15,
                ent_none_v2: 0.85,
                ent_v1_a: 0.55,
                ent_v1_bc: 0.90,
                ent_none_v1: 0.25,
                rel_v3: 0.02,
                rel_v2: 0.20,
                rel_v1_a: 0.55,
                rel_v1_bc: 0.85,
            },
            DiscourseMode::Independent if has_hangul => Self {
                ent_v2: 0.15,
                ent_none_v2: 0.85,
                ent_v1_a: 0.60,
                ent_v1_bc: 0.88,
                ent_none_v1: 0.25,
                rel_v3: 0.0,
                rel_v2: 0.50,
                rel_v1_a: 0.90,
                rel_v1_bc: 0.95,
            },
            DiscourseMode::Independent => Self {
                ent_v2: 0.20,
                ent_none_v2: 0.75,
                ent_v1_a: 0.75,
                ent_v1_bc: 0.92,
                ent_none_v1: 0.20,
                rel_v3: 0.0,
                rel_v2: 0.02,
                rel_v1_a: 0.45,
                rel_v1_bc: 0.60,
            },
            DiscourseMode::Snippet => Self {
                ent_v2: 0.25,
                ent_none_v2: 0.70,
                ent_v1_a: 0.80,
                ent_v1_bc: 0.92,
                ent_none_v1: 0.20,
                rel_v3: 0.02,
                rel_v2: 0.25,
                rel_v1_a: 0.85,
                rel_v1_bc: 0.92,
            },
        }
    }
}

/// Cluster entities across 3 views (A, B, C) by `(entity_type, overlapping norm_name/alias)`.
/// Returns a list of `(representative_entity, in_a, in_b, in_c)`.
pub fn cluster_tri_entities(
    ir_a: &OntologyIR,
    ir_b: &OntologyIR,
    ir_c: &OntologyIR,
    norm_sents: &[Vec<char>],
) -> Vec<(Entity, bool, bool, bool)> {
    let mut clusters: Vec<(Entity, HashSet<String>, bool, bool, bool)> = Vec::new();
    let views: [(&OntologyIR, usize); 3] = [(ir_a, 0), (ir_b, 1), (ir_c, 2)];

    for (ir, vid) in views {
        for e in &ir.entities {
            let names = entity_norm_names(e);
            if names.is_empty() {
                continue;
            }
            let hit = clusters.iter_mut().find(|(ce, cnames, _, _, _)| {
                ce.entity_type == e.entity_type && !cnames.is_disjoint(&names)
            });
            if let Some((ce, cnames, fa, fb, fc)) = hit {
                match vid {
                    0 => *fa = true,
                    1 => *fb = true,
                    _ => *fc = true,
                }
                let own = norm_name(&entity_name(ce));
                for n in std::iter::once(entity_name(e)).chain(e.aliases.iter().cloned()) {
                    let nn = norm_name(&n);
                    if !nn.is_empty()
                        && nn != own
                        && !ce.aliases.iter().any(|a| norm_name(a) == nn)
                        && is_grounded_name(norm_sents, &n).is_some()
                    {
                        ce.aliases.push(n);
                    }
                    if !nn.is_empty() {
                        cnames.insert(nn);
                    }
                }
            } else {
                let mut cloned = e.clone();
                if cloned.id.is_empty() || vid != 0 {
                    cloned.id = format!("ent_v16t_{}", clusters.len() + 1);
                }
                clusters.push((cloned, names, vid == 0, vid == 1, vid == 2));
            }
        }
    }
    clusters
        .into_iter()
        .map(|(e, _, fa, fb, fc)| (e, fa, fb, fc))
        .collect()
}

/// Focused Coherent Pass B1: exhaustively extract `WITHIN` and `LOCATED_IN` among `E1..Ek`.
pub fn coh_geo_system_prompt() -> String {
    "You are a precision Geographic & Organizational Location Relation Extractor for a coherent encyclopedic article.\n\
Given numbered sentences [S1]..[Sn] and verified entities E1..Ek, extract ALL true `WITHIN` and `LOCATED_IN` relations among E1..Ek whose endpoints appear within 3 sentences of each other:\n\
- `WITHIN(Location -> Location)`: city/town/county/venue/landmark/feature inside a state/province/region/country/demonym, OR state/province/region inside a country/demonym/continent.\n\
  CRITICAL: If a nationality/demonym adjective (e.g. `Canadian`, `American`, `Russian`, `British`, `Cuban`, `German`) is listed as a `Location` entity in E1..Ek, treat it as representing that country (e.g. `Ontario -> Canadian`, `Vancouver -> Canadian`, `British Columbia -> Canadian`).\n\
  NEVER reverse direction (larger -> smaller is WRONG). NEVER link unrelated places.\n\
- `LOCATED_IN(Organization -> Location)`: organization, company, university, school, government council, military unit, band, or venue headquartered, based, situated, or a national/regional/municipal institution of that city/state/country/demonym (e.g. `University of Alberta -> Alberta`, `University of Alberta -> Canadian`, `Calgary City Council -> Calgary`, `Calgary City Council -> Alberta`, `Calgary City Council -> Canadian`).\n\
  NEVER emit merely because the organization visited, played, competed, or held an event there.\n\
\nFirst write 2-4 concise bullets of `Reasoning:` checking every Location and Organization systematically, then write `Output:` followed ONLY by lines:\n\
R|WITHIN|E<src>|E<dst>\n\
R|LOCATED_IN|E<src>|E<dst>\n\
(Use exact entity IDs `E<n>` from E1..Ek. Output `NONE` if none.)\n".to_string()
}

/// Focused Coherent Pass B2: exhaustively extract `CITIZEN_OF`, `WORKS_FOR`, `BORN_IN`, `DIED_IN`,
/// `EDUCATED_AT`, `SUBSIDIARY_OF`, `FOUNDED_BY` among `E1..Ek`.
pub fn coh_bio_system_prompt() -> String {
    "You are a precision Biographical & Organizational Relation Extractor for a coherent encyclopedic article.\n\
Given numbered sentences [S1]..[Sn] and verified entities E1..Ek, resolve pronouns (`he`, `she`, `his`, `her`, `they`) carefully and extract ALL true relations among E1..Ek (endpoints within 3 sentences) from these 7 types:\n\
- `CITIZEN_OF(Person -> Location)`: person who is a citizen/national of that country or demonym entity (stated directly, or entailed by serving as its politician/mayor/official, representing its national team/military, or described with that nationality). NEVER emit merely from visiting or competing there.\n\
- `WORKS_FOR(Person -> Organization)`: person explicitly employed by, leader/member/politician/player/coach/artist of Org (including political parties). NEVER emit if Person merely competed against, performed at, or was loosely associated with Org.\n\
- `BORN_IN(Person -> Location)` / `DIED_IN(Person -> Location)`: ONLY when birth or death place (city, state/province, or country) is explicitly stated (including via pronoun `Born in X, he...`).\n\
- `EDUCATED_AT(Person -> Organization)`: person explicitly studied at or graduated from Org.\n\
- `SUBSIDIARY_OF(Organization -> Organization)`: OrgA is a division, subsidiary, chamber, or constituent part of OrgB.\n\
- `FOUNDED_BY(Organization -> Person)`: Org was explicitly founded/created by Person.\n\
\nFirst write 2-4 concise bullets of `Reasoning:` checking every Person and Organization systematically, then write `Output:` followed ONLY by lines:\n\
R|<RelType>|E<src>|E<dst>\n\
(Use exact entity IDs `E<n>` from E1..Ek. Output `NONE` if none.)\n".to_string()
}

/// Parse `R|<RelType>|E<src>|E<dst>` into 0-based `(rel_type, src_idx, dst_idx)`.
pub fn parse_indexed_e_rels(raw: &str, schema: &OntologySchema) -> Vec<(String, usize, usize)> {
    let valid: HashSet<&str> = schema
        .relation_types
        .iter()
        .map(|r| r.name.as_str())
        .collect();
    let mut out = Vec::new();
    for line in strip_reasoning(raw).lines() {
        let l = line.trim().trim_start_matches(['-', '*', '`', ' ']).trim();
        if l.is_empty() || l.eq_ignore_ascii_case("NONE") || l.eq_ignore_ascii_case("OK") {
            continue;
        }
        let parts: Vec<&str> = l.split('|').map(str::trim).collect();
        if parts.len() >= 4 && (parts[0] == "R" || parts[0] == "+R") {
            let rt = parts[1];
            if !valid.contains(rt) {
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

/// Contrastive Disagreement Judge prompt: adjudicates ONLY disputed entities (`DE1..`) and
/// disputed relations (`DR1..`) where View A and View B disagreed!
pub fn disagreement_judge_system_prompt(
    schema: &OntologySchema,
    mode: DiscourseMode,
    has_hangul: bool,
) -> String {
    let mut s = String::with_capacity(2800);
    s.push_str(
        "You are an impartial, high-precision Knowledge Graph Adjudicator.\n\
Two independent extractors DISAGREED on the specific disputed entities (`DE1..`) and/or disputed relations (`DR1..`) listed below.\n\
Judge EACH disputed item independently against the source text and schema, outputting `KEEP|<id>|<brief 1-clause reason>` or `DROP|<id>|<brief 1-clause reason>`.\n\n",
    );
    append_schema_block(&mut s, schema);
    match mode {
        DiscourseMode::Coherent => {
            s.push_str(
                "\nCoherent encyclopedic document rules:\n\
- Entities: KEEP genuine named Person/Organization/Location (including standalone countries and nationality/demonym Locations like `Canadian`/`Russian`/`Cuban`). DROP creative works, events, awards, informal phrases (`Canadian skeleton team`, `Cuban government`), or duplicates.\n\
- Relations: KEEP true `WITHIN`/`LOCATED_IN`/`CITIZEN_OF` (including to country/demonym Locations) and explicitly supported `WORKS_FOR`/`BORN_IN`/`DIED_IN`/`EDUCATED_AT`/`SUBSIDIARY_OF`/`FOUNDED_BY`. DROP reversed directions, event/visit co-occurrences, and speculative links.\n",
            );
        }
        DiscourseMode::Independent if has_hangul => {
            s.push_str(
                "\nKorean NER (KLUE-NER) rules:\n\
- KEEP verbatim Korean Person (with honorifics/titles stripped; keep bare surnames & foreign transliterated names), Organization (companies, parties, media, committees, AND countries acting as sports teams/governments like `이탈리아를 꺾고`), and Location (places, venues, roads).\n\
- DROP entities with attached titles (`클래퍼 국장`), creative works, unnamed generic common nouns (`보호관찰소`), or wrong type (e.g. country-as-sports-team tagged as Location).\n",
            );
        }
        DiscourseMode::Independent => {
            s.push_str(
                "\nIndependent standalone sentences rules (STRICT SAME-SENTENCE ONLY):\n\
- Entities: KEEP genuine verbatim named entities (including parenthetical org acronyms and compound constituencies like `Oxford West and Abingdon`). DROP nationality adjectives (`Italian`, `Canadian`), generic plural labels (`Democrats`, `Liberals`), titles attached to names, creative works, events, and dates.\n\
- Relations: KEEP ONLY relations explicitly stated within a single sentence (`WORKS_FOR`, `SUBSIDIARY_OF` including joint-list/merger constituent parties into a named umbrella/unified party, `LOCATED_IN` for org base/constituency, `WITHIN`). DROP co-equal coalition partners (`A allied with B`), acronym-to-full-name `SUBSIDIARY_OF`, election/event `LOCATED_IN` (`2009 election in Italy`), and speculative links.\n",
            );
        }
        DiscourseMode::Snippet => {
            s.push_str(
                "\nMultilingual encyclopedic lead snippet rules (HIGH PRECISION):\n\
- Entities: KEEP core named people, organizations, countries, cities, and regions. DROP standalone adjectival demonyms (`spanischer`, `asturischen`, `US-amerikanische`, `anglaise`) unless linked by `CITIZEN_OF`/`LOCATED_IN`, parenthetical life-date birth/death towns (`(* 1868 in X; † 1920 in Y)`), celestial bodies (`Lune`, `Terre`), fictional characters, and creative works.\n\
- Relations: KEEP ONLY core, directly asserted `WITHIN`, `CITIZEN_OF`, `LOCATED_IN`, `SUBSIDIARY_OF`, `FOUNDED_BY`. DROP `WORKS_FOR`, parenthetical life-date links, adjectival-target `WITHIN` (`Oviedo -> asturischen`), and merger-into `WITHIN`/`SUBSIDIARY_OF`.\n",
            );
        }
    }
    s.push_str(
        "\nOutput ONLY one line per disputed item:\n\
KEEP|DE<n>|<brief reason>\n\
DROP|DE<n>|<brief reason>\n\
KEEP|DR<n>|<brief reason>\n\
DROP|DR<n>|<brief reason>\n",
    );
    s
}

/// Parse judge verdicts into `(ent_keep_map, rel_keep_map)` mapping 0-based index -> `bool` (true=KEEP, false=DROP).
pub fn parse_judge_verdicts(raw: &str) -> (HashMap<usize, bool>, HashMap<usize, bool>) {
    let mut ent = HashMap::new();
    let mut rel = HashMap::new();
    for line in raw.lines() {
        let l = line.trim().trim_start_matches(['-', '*', '`', ' ']).trim();
        let parts: Vec<&str> = l.split('|').map(str::trim).collect();
        if parts.len() < 2 {
            continue;
        }
        let keep = if parts[0].eq_ignore_ascii_case("KEEP") {
            true
        } else if parts[0].eq_ignore_ascii_case("DROP") {
            false
        } else {
            continue;
        };
        let id = parts[1].to_uppercase();
        if let Some(rest) = id.strip_prefix("DE") {
            if let Ok(n) = rest.parse::<usize>() {
                if n > 0 {
                    ent.insert(n - 1, keep);
                }
            }
        } else if let Some(rest) = id.strip_prefix("DR") {
            if let Ok(n) = rest.parse::<usize>() {
                if n > 0 {
                    rel.insert(n - 1, keep);
                }
            }
        }
    }
    (ent, rel)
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

/// View B (Few-Shot CoT) prompt for `Coherent` documents (`Re-DocRED`).
pub fn view_b_coherent_system_prompt(schema: &OntologySchema) -> String {
    let mut s = String::with_capacity(3500);
    s.push_str(
        "You are an expert Knowledge Graph Extractor for a coherent multi-sentence encyclopedic article.\n\
First think briefly in 3-5 concise bullet points (`Reasoning:`), resolving pronouns, coreference, and geographic/nationality entailments. \
Then output `Output:` followed ONLY by verbatim `E|` and `R|` lines.\n\n",
    );
    append_schema_block(&mut s, schema);
    s.push_str(
        "\nKey principles:\n\
1. Copy every entity name VERBATIM from the text. Merge coreferent mentions of the SAME entity as aliases (`E|Type|Name|alias1; alias2`).\n\
2. Keep standalone countries AND nationality/demonym adjectives as SEPARATE `Location` entities if both appear verbatim (e.g. `Canada` and `Canadian`), and link cities/provinces/orgs/people to whichever country/demonym entities appear within 3 sentences.\n\
3. Resolve pronouns across sentences (`Born in X, he studied at Y` -> `BORN_IN`, `EDUCATED_AT`, `CITIZEN_OF`).\n\
4. Systematically check all geographic containment (`WITHIN`: city->state, city->country/demonym, state->country/demonym), organization locations (`LOCATED_IN`: org->city, org->state, org->country/demonym), and nationalities (`CITIZEN_OF`: person->country/demonym).\n\
5. Do NOT extract creative works (books, songs, albums, films), awards, events, dates, numbers, or informal non-entity phrases.\n\
\nSynthetic example:\n\
Input:\n\
[S1] Elena Vance (1930–2005) was a politician in the Canadian province of Ontario, serving as mayor of Ottawa.\n\
[S2] Born in Kingston, she studied at Queen's University before joining the Liberal Party.\n\
Reasoning:\n\
- Entities: Elena Vance (Person), Canadian (Location/demonym), Ontario (Location), Ottawa (Location), Kingston (Location), Queen's University (Organization), Liberal Party (Organization).\n\
- Pronoun 'she' in S2 refers to Elena Vance -> BORN_IN(Kingston), EDUCATED_AT(Queen's University), WORKS_FOR(Liberal Party), CITIZEN_OF(Canadian).\n\
- Geo/Org containment: Ontario WITHIN Canadian; Ottawa WITHIN Ontario & Canadian; Kingston WITHIN Ontario & Canadian; Queen's University LOCATED_IN Canadian.\n\
Output:\n\
E|Person|Elena Vance\n\
E|Location|Canadian\n\
E|Location|Ontario\n\
E|Location|Ottawa\n\
E|Location|Kingston\n\
E|Organization|Queen's University\n\
E|Organization|Liberal Party\n\
R|WITHIN|Ontario|Canadian\n\
R|WITHIN|Ottawa|Ontario\n\
R|WITHIN|Ottawa|Canadian\n\
R|WITHIN|Kingston|Ontario\n\
R|WITHIN|Kingston|Canadian\n\
R|CITIZEN_OF|Elena Vance|Canadian\n\
R|BORN_IN|Elena Vance|Kingston\n\
R|EDUCATED_AT|Elena Vance|Queen's University\n\
R|WORKS_FOR|Elena Vance|Liberal Party\n\
R|LOCATED_IN|Queen's University|Canadian\n",
    );
    s
}

/// View B (Few-Shot CoT) prompt for non-Hangul `Independent` single sentences (`CrossRE`).
pub fn view_b_independent_en_system_prompt(schema: &OntologySchema) -> String {
    let mut s = String::with_capacity(3200);
    s.push_str(
        "You are a precision Named Entity & Same-Sentence Relation Extractor for ONE standalone English Wikipedia sentence.\n\
First write 1-2 short lines of `Reasoning:` checking exact entity boundaries and explicit relations, then `Output:` with `E|` and `R|` lines.\n\n",
    );
    append_schema_block(&mut s, schema);
    s.push_str(
        "\nEntity rules:\n\
- Copy VERBATIM. Strip honorifics/titles (`Bishop`, `Dr.`, `Senator`) from Person names.\n\
- Keep compound place/constituency names (`North West and Central`) as ONE Location; do NOT split on `and`.\n\
- Extract parenthetical organization acronyms (`ABC`, `XYZ`) as their OWN `Organization` lines.\n\
- Do NOT extract standalone nationality/ethnic adjectives (`Italian`, `French`, `Canadian`), generic plural political labels (`Democrats`, `Liberals`), creative works, awards, events, or dates.\n\
\nRelation rules (EXPLICIT IN THIS SENTENCE ONLY — ONLY `WORKS_FOR`, `SUBSIDIARY_OF`, `LOCATED_IN`, `WITHIN`):\n\
- `WORKS_FOR(Person -> Org)`: explicit member, leader, politician, player, researcher, artist, or employee (including possessives like `Jane Doe's Lab`).\n\
- `SUBSIDIARY_OF(OrgA -> OrgB)`: sub-unit/division, constituent party of a named joint list/umbrella coalition (`A and B formed the list C`), or constituent party merging into a unified party (`A and B merged to form C`). NEVER between co-equal partner parties (`A allied with B`) and NEVER between an org and its own acronym.\n\
- `LOCATED_IN(Org -> Loc)`: org explicitly based/situated/operating/standing in Loc. NEVER from an event/election location (`2012 election in France`) and NEVER merely because Loc is inside Org's own name.\n\
- `WITHIN(LocA -> LocB)`: LocA explicitly situated inside larger LocB.\n\
\nSynthetic examples:\n\
Sentence: For the 2012 election in France, the Green Union (GU) and Civic Front formed the joint list Eco Alliance.\n\
Reasoning: France is only an election event location (no LOCATED_IN). GU is parenthetical acronym (separate Org, no SUBSIDIARY_OF to Green Union). Green Union and Civic Front are constituent members of Eco Alliance.\n\
Output:\n\
E|Location|France\n\
E|Organization|Green Union\n\
E|Organization|GU\n\
E|Organization|Civic Front\n\
E|Organization|Eco Alliance\n\
R|SUBSIDIARY_OF|Green Union|Eco Alliance\n\
R|SUBSIDIARY_OF|Civic Front|Eco Alliance\n\
\nSentence: Marcus Bell worked at Anna Kovacs's Optics Lab in Munich, Germany.\n\
Reasoning: Marcus Bell works for Anna Kovacs's Optics Lab; Optics Lab is located in Munich; Munich is within Germany.\n\
Output:\n\
E|Person|Marcus Bell\n\
E|Organization|Anna Kovacs's Optics Lab\n\
E|Location|Munich\n\
E|Location|Germany\n\
R|WORKS_FOR|Marcus Bell|Anna Kovacs's Optics Lab\n\
R|LOCATED_IN|Anna Kovacs's Optics Lab|Munich\n\
R|WITHIN|Munich|Germany\n",
    );
    s
}

/// View B (Few-Shot CoT) prompt for Hangul `Independent` single sentences (`KLUE-NER`).
pub fn view_b_independent_ko_system_prompt(schema: &OntologySchema) -> String {
    let mut s = String::with_capacity(2800);
    s.push_str(
        "You are a precision Korean Named Entity Recognition (KLUE-NER) extractor for ONE standalone Korean sentence.\n\
First write 1 short line of `Reasoning:` checking Korean entity boundaries and Location-vs-Organization distinctions, then `Output:` with `E|` lines ONLY (no relations).\n\n",
    );
    append_schema_block(&mut s, schema);
    s.push_str(
        "\nKorean NER rules:\n\
1. Copy every entity VERBATIM from the sentence.\n\
2. `Person`: strip ALL trailing honorifics, titles, or roles (`씨`, `군`, `양`, `국장`, `대위`, `총리`, `차관`, `감독`, `선수`, `회장`, `대표`, `의원`, `장관`, `대통령`, `교수`, `기자`, `박사`). Keep bare surnames (`김`, `박`, `이`), anonymized initials (`A`, `K`), and foreign/transliterated names (`클래퍼`, `마니`, `두우항`).\n\
3. `Organization`: companies, parties, media outlets, sports teams, schools, committees, AND a country/city when used as a **sports team or national government/diplomatic actor** (e.g. `한국팀은 이탈리아를 꺾고` -> `Organization|이탈리아`). Do NOT merge a country modifier with a newspaper (`영국 일간 가디언` -> `Location|영국` and `Organization|가디언`). Skip unnamed generic nouns (`보호관찰소`).\n\
4. `Location`: countries, cities, regions, landmarks, venues, roads, and contiguous address phrases.\n\
5. Do NOT extract creative works (dramas, movies, books, songs), awards, events, dates, or numbers.\n\
\nSynthetic examples:\n\
Sentence: 한국팀은 김민수 선수의 골로 스페인을 꺾고 결승에 올랐다.\n\
Reasoning: '김민수' strips '선수'; '한국팀' is team Org; '스페인' is the opposing sports team -> Organization.\n\
Output:\n\
E|Organization|한국팀\n\
E|Person|김민수\n\
E|Organization|스페인\n\
\nSentence: 영국 일간 가디언은 클라크 국장이 서울에서 박씨와 만났다고 보도했다.\n\
Reasoning: split '영국'(Location) and '가디언'(Organization); strip '국장' from '클라크'; strip '씨' from '박'; '서울' is Location.\n\
Output:\n\
E|Location|영국\n\
E|Organization|가디언\n\
E|Person|클라크\n\
E|Location|서울\n\
E|Person|박\n",
    );
    s
}

/// View B (Few-Shot CoT) prompt for `Snippet` multilingual leads (`RED-FM`).
pub fn view_b_snippet_system_prompt(schema: &OntologySchema) -> String {
    let mut s = String::with_capacity(3200);
    s.push_str(
        "You are a precision-first Multilingual Knowledge Graph Extractor for a short encyclopedic lead snippet (de, es, fr, it, zh, en).\n\
First write 2-3 short lines of `Reasoning:` identifying core entities, merging bilingual/legal aliases, and filtering parenthetical/adjectival noise. \
Then write `Output:` followed ONLY by verbatim `E|` and `R|` lines.\n\n",
    );
    append_schema_block(&mut s, schema);
    s.push_str(
        "\nPrecision rules:\n\
1. Copy every entity VERBATIM in the snippet's original script. Merge bilingual parentheticals (`A（B）` / `A (B)`) and corporate/legal variants (`Acme` / `Acme Group` / `Acme S.A.`) into ONE entity with aliases (`E|Type|short name|other form`).\n\
2. Merge a country and its nationality adjective (`Canada` / `canadien`) into ONE Location entity with aliases when both appear. Do NOT extract standalone nationality/regional adjectives (`spanischer`, `asturischen`, `US-amerikanische`, `anglaise`) unless they are the direct target of a core `CITIZEN_OF`/`LOCATED_IN` relation.\n\
3. Skip minor parenthetical life-date places (`(* 1868 in TownA; † 1920 in TownB)`), celestial bodies (`Lune`, `Terre`, `Tierra`), fictional characters, creative works, awards, events, and dates.\n\
4. Extract ONLY core, directly stated encyclopedic relations (`WITHIN`, `CITIZEN_OF`, `LOCATED_IN`, `SUBSIDIARY_OF`, `FOUNDED_BY`). Include direct geographic containment (`City -> Province -> Country`). Do NOT emit `WORKS_FOR`, parenthetical `BORN_IN`/`DIED_IN`/`WITHIN`, or merger-into `WITHIN`/`SUBSIDIARY_OF` (`A merged with B to form C`).\n\
\nSynthetic examples:\n\
Snippet: Hans Weber (* 1870 in Kleindorf, Bayern; † 1935 in Altstadt, Bayern) war ein deutscher Politiker in Deutschland.\n\
Reasoning: Skip parenthetical birth/death towns Kleindorf and Altstadt; merge deutscher with Deutschland; keep Hans Weber, Bayern, Deutschland. Core relations: Bayern WITHIN Deutschland, Hans Weber CITIZEN_OF Deutschland.\n\
Output:\n\
E|Person|Hans Weber\n\
E|Location|Bayern\n\
E|Location|Deutschland|deutscher\n\
R|WITHIN|Bayern|Deutschland\n\
R|CITIZEN_OF|Hans Weber|Deutschland\n\
\nSnippet: 蒙特雷（Monterrey）是墨西哥新莱昂州的首府。\n\
Reasoning: Merge bilingual 蒙特雷 and Monterrey; core geographic containment to 新莱昂州 and 墨西哥.\n\
Output:\n\
E|Location|蒙特雷|Monterrey\n\
E|Location|新莱昂州\n\
E|Location|墨西哥\n\
R|WITHIN|蒙特雷|新莱昂州\n\
R|WITHIN|蒙特雷|墨西哥\n\
R|WITHIN|新莱昂州|墨西哥\n",
    );
    s
}

/// Extract ONLY the section after `Output:` (if present) so `Reasoning:` bullets are never parsed as facts.
pub fn strip_reasoning(raw: &str) -> &str {
    if let Some(idx) = raw.rfind("Output:") {
        &raw[idx + "Output:".len()..]
    } else if let Some(idx) = raw.rfind("OUTPUT:") {
        &raw[idx + "OUTPUT:".len()..]
    } else {
        raw
    }
}

/// Collect normalized name set (canonical + aliases) for an entity.
pub fn entity_norm_names(e: &Entity) -> HashSet<String> {
    let mut s = HashSet::new();
    let n = norm_name(&entity_name(e));
    if !n.is_empty() {
        s.insert(n);
    }
    for a in &e.aliases {
        let na = norm_name(a);
        if !na.is_empty() {
            s.insert(na);
        }
    }
    s
}

/// Partition entities of View A (`ir_a`) and View B (`ir_b`) into:
/// - `consensus`: indices `(ai, bi)` where A and B match by same `entity_type` and overlapping normalized name/alias.
/// - `only_a`: indices `ai` in `ir_a` not matched in `ir_b`.
/// - `only_b`: indices `bi` in `ir_b` not matched in `ir_a`.
pub fn partition_entities(
    ir_a: &OntologyIR,
    ir_b: &OntologyIR,
) -> (Vec<(usize, usize)>, Vec<usize>, Vec<usize>) {
    let a_names: Vec<HashSet<String>> = ir_a.entities.iter().map(entity_norm_names).collect();
    let b_names: Vec<HashSet<String>> = ir_b.entities.iter().map(entity_norm_names).collect();
    let mut b_used = vec![false; ir_b.entities.len()];
    let mut consensus = Vec::new();
    let mut only_a = Vec::new();

    for (ai, ea) in ir_a.entities.iter().enumerate() {
        let matched = ir_b.entities.iter().enumerate().find(|(bi, eb)| {
            !b_used[*bi]
                && ea.entity_type == eb.entity_type
                && !a_names[ai].is_disjoint(&b_names[*bi])
        });
        if let Some((bi, _)) = matched {
            b_used[bi] = true;
            consensus.push((ai, bi));
        } else {
            only_a.push(ai);
        }
    }
    let only_b: Vec<usize> = (0..ir_b.entities.len()).filter(|&bi| !b_used[bi]).collect();
    (consensus, only_a, only_b)
}

/// Map a relation from `src_ir` onto entity indices in `fused_entities` by `(entity_type, norm_name)`.
pub fn map_relation_to_fused(
    rel: &Relation,
    src_ir: &OntologyIR,
    fused_entities: &[Entity],
    fused_names: &[HashSet<String>],
) -> Option<(String, usize, usize)> {
    let s_ent = src_ir.entities.iter().find(|e| e.id == rel.source_id)?;
    let t_ent = src_ir.entities.iter().find(|e| e.id == rel.target_id)?;
    let sn = entity_norm_names(s_ent);
    let tn = entity_norm_names(t_ent);
    let si = fused_entities
        .iter()
        .enumerate()
        .find(|(i, e)| e.entity_type == s_ent.entity_type && !fused_names[*i].is_disjoint(&sn))?
        .0;
    let ti = fused_entities
        .iter()
        .enumerate()
        .find(|(i, e)| e.entity_type == t_ent.entity_type && !fused_names[*i].is_disjoint(&tn))?
        .0;
    if si == ti {
        return None;
    }
    Some((rel.relation_type.clone(), si, ti))
}

#[derive(Debug, Clone)]
pub struct DualViewThresholds {
    /// Keep `only_a` entity if `P_jev(e.type) >= keep_ent_a` (and `P_jev(None) < drop_none_a`).
    pub keep_ent_a: f64,
    pub drop_none_a: f64,
    /// Admit `only_b` entity if `P_jev(e.type) >= admit_ent_b`.
    pub admit_ent_b: f64,
    /// Keep `both` relation unless `P_jev < veto_rel_both`.
    pub veto_rel_both: f64,
    /// Keep `only_a` relation if `P_jev >= keep_rel_a`.
    pub keep_rel_a: f64,
    /// Admit `only_b` relation if `P_jev >= admit_rel_b`.
    pub admit_rel_b: f64,
}

impl DualViewThresholds {
    pub fn for_mode(mode: DiscourseMode, has_hangul: bool) -> Self {
        match mode {
            DiscourseMode::Coherent => Self {
                keep_ent_a: 0.30,
                drop_none_a: 0.85,
                admit_ent_b: 0.85,
                veto_rel_both: 0.03,
                keep_rel_a: 0.45,
                admit_rel_b: 0.65,
            },
            DiscourseMode::Independent if has_hangul => Self {
                keep_ent_a: 0.30,
                drop_none_a: 0.85,
                admit_ent_b: 0.82,
                veto_rel_both: 0.0,
                keep_rel_a: 0.50,
                admit_rel_b: 0.80,
            },
            DiscourseMode::Independent => Self {
                keep_ent_a: 0.35,
                drop_none_a: 0.70,
                admit_ent_b: 0.80,
                veto_rel_both: 0.005,
                keep_rel_a: 0.15,
                admit_rel_b: 0.25,
            },
            DiscourseMode::Snippet => Self {
                keep_ent_a: 0.45,
                drop_none_a: 0.65,
                admit_ent_b: 0.82,
                veto_rel_both: 0.05,
                keep_rel_a: 0.45,
                admit_rel_b: 0.72,
            },
        }
    }
}

/// Build fused entity list from consensus `(ai, bi)` + Jev-adjudicated `only_a` and `only_b`.
pub fn build_fused_entities(
    ir_a: &OntologyIR,
    ir_b: &OntologyIR,
    consensus: &[(usize, usize)],
    only_a: &[usize],
    only_b: &[usize],
    jev_a: &HashMap<usize, (String, f64, f64)>, // ai -> (best, p_own_type, p_none)
    jev_b: &HashMap<usize, (String, f64, f64)>, // bi -> (best, p_own_type, p_none)
    norm_sents: &[Vec<char>],
    t: &DualViewThresholds,
) -> Vec<Entity> {
    let mut out: Vec<Entity> = Vec::new();
    let mut taken: HashSet<(String, String)> = HashSet::new();

    // 1. Consensus: merge aliases from B into A
    for &(ai, bi) in consensus {
        let mut e = ir_a.entities[ai].clone();
        let own = norm_name(&entity_name(&e));
        for n in std::iter::once(entity_name(&ir_b.entities[bi]))
            .chain(ir_b.entities[bi].aliases.iter().cloned())
        {
            let nn = norm_name(&n);
            if !nn.is_empty()
                && nn != own
                && !e.aliases.iter().any(|a| norm_name(a) == nn)
                && is_grounded_name(norm_sents, &n).is_some()
            {
                e.aliases.push(n);
            }
        }
        taken.insert((e.entity_type.clone(), own));
        out.push(e);
    }

    // 2. Only A: keep if Jev approves
    for &ai in only_a {
        let e = &ir_a.entities[ai];
        let keep = match jev_a.get(&ai) {
            Some((_, p_own, p_none)) => *p_own >= t.keep_ent_a && *p_none < t.drop_none_a,
            None => true,
        };
        if !keep {
            continue;
        }
        let key = (e.entity_type.clone(), norm_name(&entity_name(e)));
        if taken.insert(key) {
            out.push(e.clone());
        }
    }

    // 3. Only B: admit if Jev confirms above high bar and verbatim-grounded
    let mut next_id = out.len() + 1;
    for &bi in only_b {
        let e = &ir_b.entities[bi];
        let admit = match jev_b.get(&bi) {
            Some((best, p_own, p_none)) => {
                best == &e.entity_type && *p_own >= t.admit_ent_b && *p_none < 0.15
            }
            None => false,
        };
        if !admit {
            continue;
        }
        let nm = entity_name(e);
        if is_grounded_name(norm_sents, &nm).is_none() {
            continue;
        }
        let key = (e.entity_type.clone(), norm_name(&nm));
        if !taken.insert(key) {
            continue;
        }
        let mut cloned = e.clone();
        let mut id = format!("ent_v16b_{next_id}");
        while out.iter().any(|x| x.id == id) {
            next_id += 1;
            id = format!("ent_v16b_{next_id}");
        }
        next_id += 1;
        cloned.id = id;
        out.push(cloned);
    }
    out
}

/// Build fused relation list from mapped View A + View B relations adjudicated by Jev.
pub fn build_fused_relations(
    fused_entities: &[Entity],
    rels_a: &HashSet<(String, usize, usize)>,
    rels_b: &HashSet<(String, usize, usize)>,
    jev_probs: &HashMap<(String, usize, usize), f64>,
    schema: &OntologySchema,
    raw_sents: &[String],
    norm_sents: &[Vec<char>],
    mode: DiscourseMode,
    t: &DualViewThresholds,
) -> Vec<Relation> {
    let max_gap = if mode == DiscourseMode::Independent {
        0
    } else {
        MAX_SENTENCE_GAP
    };
    let all_keys: HashSet<(String, usize, usize)> = rels_a.union(rels_b).cloned().collect();
    let mut out = Vec::new();
    let mut next_id = 1usize;

    for key in all_keys {
        let (rt, si, ti) = &key;
        let in_a = rels_a.contains(&key);
        let in_b = rels_b.contains(&key);
        let p = jev_probs.get(&key).copied().unwrap_or(0.5);
        let admit = if in_a && in_b {
            p >= t.veto_rel_both
        } else if in_a {
            p >= t.keep_rel_a
        } else {
            p >= t.admit_rel_b
        };
        if !admit {
            continue;
        }
        let src = &fused_entities[*si];
        let dst = &fused_entities[*ti];
        let schema_ok = schema
            .relation_types
            .iter()
            .any(|r| r.name == *rt && r.source == src.entity_type && r.target == dst.entity_type);
        if !schema_ok {
            continue;
        }
        let Some(sidx) = share_sentence_window(norm_sents, src, dst, max_gap) else {
            continue;
        };
        let mut prov = Provenance::empty(Modality::Text);
        prov.chunk_id = Some(0);
        prov.evidence = raw_sents.get(sidx).cloned();
        out.push(Relation {
            roles: Default::default(),
            lineage: Default::default(),
            status: None,
            retracted_reason: None,
            id: format!("rel_v16dv_{next_id}"),
            relation_type: rt.clone(),
            source_id: src.id.clone(),
            target_id: dst.id.clone(),
            properties: BTreeMap::new(),
            confidence: Some(p as f32),
            provenance: vec![prov],
        });
        next_id += 1;
    }
    out
}
