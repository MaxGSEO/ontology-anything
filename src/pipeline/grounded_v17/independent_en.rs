//! Non-Hangul Independent-mode (`CrossRE`) algorithm for `grounded_v17`.
//!
//! Strictly uses fixed `google/gemini-3-flash-preview` + TypeSafe `Jev` (`typesafe/jev-1.14`):
//! 1. **Sentence-Local Entity Fusion (View A + View B + Sentence-Local Jev `Choice`)**:
//!    Prunes noisy entity FPs from View A when View B disagrees and Jev confirms `None` or low
//!    type probability, while admitting high-confidence View B entities.
//! 2. **Entity-First Contrastive Relation Extraction (View C)**:
//!    Given ONE sentence and its fused grounded entities `E1..Ek`, runs a domain-general
//!    contrastive Few-Shot CoT classifier covering politics, science, music, literature, and AI.
//! 3. **3-View + Sentence-Local Jev Calibrated Fusion**:
//!    Combines View A (direct), View B (Few-Shot CoT), and View C (Entity-First Contrastive)
//!    with Sentence-Local TypeSafe Jev `Noul` probabilities.

use std::collections::{BTreeMap, HashSet};

use crate::ir::Entity;
use crate::pipeline::grounded_v14::decision::{
    is_grounded_name, share_sentence_window, JEV_BATCH_SIZE,
};
use crate::pipeline::grounded_v16::independent as ind_v16;
use crate::pipeline::grounded_v7::glean::entity_name;
use crate::provider::{StructuredDecisionQuestion, StructuredDecisionRequest};
use crate::schema::OntologySchema;

pub const PROMPT_VERSION_IND_EN_ENTFIRST_V17: &str = "grounded-v17.1-ind-en-entfirst-cot";
pub const PROMPT_VERSION_IND_EN_MATRIX_V17: &str = "grounded-v17.3-ind-en-pair-matrix";

/// Exhaustive Same-Sentence Pair Matrix Classifier prompt for `CrossRE` (5 domains).
/// Given ONE sentence and numbered candidate pairs `P1..Pm`, outputs ONLY `YES|P<n>` for
/// explicitly stated same-sentence directed relations.
pub fn sent_pair_matrix_system_prompt() -> String {
    "You are a precision Same-Sentence Pair Matrix Classifier for standalone English sentences (politics, science, music, literature, AI).\n\
You are given ONE sentence and numbered candidate directed pairs P1..Pm.\n\
Output `YES|P<n>` ONLY if THIS SINGLE SENTENCE explicitly states that exact directed relation:\n\
- `WORKS_FOR(Person -> Org)`: explicit member, leader, politician/MP, researcher/professor, player, band member, conductor, author/editor, or possessive (`Gustav Hertz's Institute G`). NO for critics, competitors, or loose associations.\n\
- `SUBSIDIARY_OF(OrgA -> OrgB)`: explicit sub-unit, wing, department, research group/project under parent OrgB, constituent party of a named joint electoral list/umbrella coalition (`RI`, `Forza Europa` -> `More Europe`), OR constituent party that merged to form unified party OrgB (`Wildrose Party` -> `United Conservative Party`). NO for co-equal coalition partners (`A allied with B`) and NO for acronym<->full name.\n\
- `LOCATED_IN(Org -> Loc)`: org/base/university/institute/band/party explicitly situated, based, headquartered, or operating as a local/national institution/party of Loc (`Edwards Air Force Base -> California`, `Green party -> Oxford West and Abingdon`). NO for event/election locations (`2009 election in Italy`) and NO if Loc only appears inside Org's own name.\n\
- `WITHIN(LocA -> LocB)`: LocA explicitly situated inside larger LocB. NO for reversed direction or mere co-mention.\n\
\nOutput ONLY lines `YES|P<n>|<brief 1-clause reason>` for true pairs (or `NONE` if none hold). Be strict on precision.\n".to_string()
}

pub fn parse_pair_matrix_yes(raw: &str, max_n: usize) -> HashSet<usize> {
    let mut yes = HashSet::new();
    for line in raw.lines() {
        let l = line.trim().trim_start_matches(['*', '`', '-', ' ']).trim();
        if l.is_empty() || l.eq_ignore_ascii_case("NONE") || l.eq_ignore_ascii_case("OK") {
            continue;
        }
        let parts: Vec<&str> = l.split('|').map(str::trim).collect();
        if parts.len() >= 2 && parts[0].eq_ignore_ascii_case("YES") {
            if let Some(rest) = parts[1]
                .strip_prefix('P')
                .or_else(|| parts[1].strip_prefix('p'))
            {
                if let Ok(n) = rest.parse::<usize>() {
                    if n > 0 && n <= max_n {
                        yes.insert(n - 1);
                    }
                }
            }
        }
    }
    yes
}

pub fn enumerate_sent_pairs(
    ir: &crate::ir::OntologyIR,
    schema: &OntologySchema,
    sent: &str,
    local_ents: &[usize],
) -> Vec<ind_v16::SentPair> {
    ind_v16::enumerate_sentence_pairs(ir, schema, sent, local_ents)
}

/// Sentence-Local TypeSafe Jev `Score` rubric (0..3) for CrossRE entity validity.
pub fn sent_entity_score_requests(
    model: &str,
    raw_sents: &[String],
    norm_sents: &[Vec<char>],
    cands: &[(usize, String, String)],
) -> Vec<(Vec<usize>, StructuredDecisionRequest)> {
    let mut by_sent: BTreeMap<usize, Vec<(usize, String, String)>> = BTreeMap::new();
    for (idx, ty, nm) in cands {
        let si = is_grounded_name(norm_sents, nm).unwrap_or(0);
        by_sent
            .entry(si)
            .or_default()
            .push((*idx, ty.clone(), nm.clone()));
    }
    let criteria = vec![
        "Not a valid named entity: a generic political plural (e.g. Liberals, Democrats, Conservatives), standalone nationality adjective, creative work/award/event, partial split of a compound name, or generic common phrase.".to_string(),
        "Borderline or dubious mention (e.g. a country/place mentioned only as an adjective or inside an organization's own name).".to_string(),
        "Valid standalone named entity of the specified type in this sentence.".to_string(),
        "Clear, canonical named entity of the specified type directly named in this sentence.".to_string(),
    ];
    let mut out = Vec::new();
    for (si, group) in by_sent {
        let Some(sent) = raw_sents.get(si) else {
            continue;
        };
        for chunk in group.chunks(JEV_BATCH_SIZE) {
            let mut questions = BTreeMap::new();
            let mut ids = Vec::with_capacity(chunk.len());
            for (j, (orig_idx, ty, nm)) in chunk.iter().enumerate() {
                ids.push(*orig_idx);
                questions.insert(
                    format!("es_{j}"),
                    StructuredDecisionQuestion::Score {
                        instructions: format!(
                            "Rate how clearly '{nm}' is a valid standalone {ty} named entity in this English sentence."
                        ),
                        criteria: criteria.clone(),
                    },
                );
            }
            out.push((
                ids,
                StructuredDecisionRequest {
                    model: model.to_string(),
                    state: sent.clone(),
                    questions,
                },
            ));
        }
    }
    out
}

/// Sentence-Local TypeSafe Jev `Score` rubric (0..3) for CrossRE same-sentence relation explicitness.
pub fn sent_rel_score_requests(
    model: &str,
    raw_sents: &[String],
    norm_sents: &[Vec<char>],
    schema: &OntologySchema,
    entities: &[Entity],
    rel_keys: &[(String, usize, usize)],
) -> Vec<(Vec<usize>, StructuredDecisionRequest)> {
    let desc: std::collections::HashMap<&str, &str> = schema
        .relation_types
        .iter()
        .map(|r| (r.name.as_str(), r.description.as_deref().unwrap_or("")))
        .collect();
    let mut by_sent: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for (k, (_, si, ti)) in rel_keys.iter().enumerate() {
        let sidx =
            share_sentence_window(norm_sents, &entities[*si], &entities[*ti], 0).unwrap_or(0);
        by_sent.entry(sidx).or_default().push(k);
    }
    let criteria = vec![
        "Not explicitly stated in this sentence, reversed direction, event/election location rather than org location, co-equal coalition partners rather than subsidiary, or acronym-to-full-name pair.".to_string(),
        "Weakly implied, speculative, or indirect association in this sentence.".to_string(),
        "Explicitly stated directed relation in this sentence.".to_string(),
        "Unambiguously and directly asserted relation in this sentence with exact direction.".to_string(),
    ];
    let mut out = Vec::new();
    for (si, group) in by_sent {
        let Some(sent) = raw_sents.get(si) else {
            continue;
        };
        for chunk in group.chunks(JEV_BATCH_SIZE) {
            let mut questions = BTreeMap::new();
            let mut ids = Vec::with_capacity(chunk.len());
            for (j, &rk_idx) in chunk.iter().enumerate() {
                ids.push(rk_idx);
                let (rt, s_i, t_i) = &rel_keys[rk_idx];
                let d = desc.get(rt.as_str()).copied().unwrap_or("");
                let sn = entity_name(&entities[*s_i]);
                let tn = entity_name(&entities[*t_i]);
                questions.insert(
                    format!("rs_{j}"),
                    StructuredDecisionQuestion::Score {
                        instructions: format!(
                            "Relation {rt} means: {d}. Rate how explicitly THIS SINGLE SENTENCE states {rt} from '{sn}' to '{tn}'."
                        ),
                        criteria: criteria.clone(),
                    },
                );
            }
            out.push((
                ids,
                StructuredDecisionRequest {
                    model: model.to_string(),
                    state: sent.clone(),
                    questions,
                },
            ));
        }
    }
    out
}

/// Entity-First 2-Stage Same-Sentence Relation Classifier prompt covering all 5 CrossRE domains
/// (politics, science, music, literature, AI) with contrastive examples.
pub fn entity_first_rel_system_prompt(schema: &OntologySchema) -> String {
    let mut s = String::with_capacity(3200);
    s.push_str(
        "You are a precision Same-Sentence Relation Extractor for a single standalone English sentence.\n\
You are given ONE sentence and its grounded entities E1..Ek.\n\
Extract ONLY relations that are EXPLICITLY stated in THIS SINGLE SENTENCE between pairs of E1..Ek.\n\n\
Allowed relation types (source -> target):\n",
    );
    for rt in &schema.relation_types {
        if matches!(
            rt.name.as_str(),
            "WORKS_FOR" | "SUBSIDIARY_OF" | "LOCATED_IN" | "WITHIN"
        ) {
            s.push_str(&format!("- {}({} -> {})", rt.name, rt.source, rt.target));
            if let Some(ref d) = rt.description {
                s.push_str(&format!(": {d}"));
            }
            s.push('\n');
        }
    }
    s.push_str(
        "\nContrastive rules across domains (politics, science, music, literature, AI):\n\
1. `WORKS_FOR(Person -> Organization)`:\n\
   - YES: explicit member, leader, politician/MP of a party, researcher/professor/student at a university or lab (including possessives like `Gustav Hertz's Institute G`), band member, conductor, author/editor for a publisher.\n\
   - NO: someone who merely criticized, competed against, collaborated briefly with, or was interviewed by an organization.\n\
2. `SUBSIDIARY_OF(Organization -> Organization)`:\n\
   - YES: sub-unit, wing, department, research group/project under a parent org, constituent party of a named joint electoral list/umbrella coalition (`More Europe` formed by `RI`, `Forza Europa`), OR constituent parties that merged into a unified successor party (`A and B merged to form C` -> `A -> C`, `B -> C`).\n\
   - NO: co-equal coalition partners (`A allied with B`), an acronym and its full name (`ADQ` vs `Action démocratique du Québec`), or rival/successor parties that did not merge.\n\
3. `LOCATED_IN(Organization -> Location)`:\n\
   - YES: org/base/university/institute/band/party explicitly situated, headquartered, based, or operating as a party/institution of that city, state, constituency, or country (e.g., `Edwards Air Force Base in California`, `Green party in Oxford West and Abingdon`, `Flemish Community of Belgium`).\n\
   - NO: a place where an election/conference/concert merely occurred (`the 2009 election in Italy`), or a country mentioned only as an adjective inside another phrase.\n\
4. `WITHIN(Location -> Location)`:\n\
   - YES: LocA explicitly situated inside larger LocB (`Agudseri in Abkhazia`, `French Community in Belgium`).\n\
   - NO: reversed direction, or an Organization (like an air force base or university) mistakenly treated as a Location.\n\
\nContrastive Example 1 (politics — merger vs co-equal):\n\
Sentence: The Wildrose Party and Progressive Conservative Association merged to form the United Conservative Party in Alberta.\n\
Entities: E1|Organization|Wildrose Party; E2|Organization|Progressive Conservative Association; E3|Organization|United Conservative Party; E4|Location|Alberta\n\
Reasoning: Wildrose Party and PCA merged into UCP (SUBSIDIARY_OF); UCP operates in Alberta (LOCATED_IN).\n\
Output:\n\
R|SUBSIDIARY_OF|E1|E3\n\
R|SUBSIDIARY_OF|E2|E3\n\
R|LOCATED_IN|E3|E4\n\
\nContrastive Example 2 (science/AI — possessive lab & base location):\n\
Sentence: Heinz Barwich worked at Gustav Hertz's Institute G in Agudseri, while tests ran at Edwards Air Force Base in California.\n\
Entities: E1|Person|Heinz Barwich; E2|Organization|Gustav Hertz's Institute G; E3|Location|Agudseri; E4|Organization|Edwards Air Force Base; E5|Location|California\n\
Reasoning: Barwich worked at Institute G (WORKS_FOR); Institute G is in Agudseri (LOCATED_IN); Edwards Air Force Base is an Org in California (LOCATED_IN).\n\
Output:\n\
R|WORKS_FOR|E1|E2\n\
R|LOCATED_IN|E2|E3\n\
R|LOCATED_IN|E4|E5\n\
\nContrastive Example 3 (negative — event location, NOT LOCATED_IN):\n\
Sentence: In the 2019 European election in Italy, the Democratic Party won 19 seats.\n\
Entities: E1|Location|Italy; E2|Organization|Democratic Party\n\
Reasoning: Italy is the location of the election event, not explicitly stated as the headquarters of Democratic Party.\n\
Output:\n\
NONE\n\
\nWrite 1 short line `Reasoning: ...`, then `Output:` followed ONLY by `R|<RelType>|E<src>|E<dst>` lines (or `NONE`).\n",
    );
    s
}

/// Group fused entities by the sentence(s) they appear in (for sentence-atomic View C).
pub fn entities_by_sentence(
    entities: &[Entity],
    raw_sents: &[String],
    norm_sents: &[Vec<char>],
) -> BTreeMap<usize, Vec<usize>> {
    let mut by_sent: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for (ei, e) in entities.iter().enumerate() {
        let mut placed = false;
        let nm = entity_name(e);
        for (si, _) in raw_sents.iter().enumerate() {
            if is_grounded_name(&norm_sents[si..=si], &nm).is_some()
                || e.aliases
                    .iter()
                    .any(|a| is_grounded_name(&norm_sents[si..=si], a).is_some())
            {
                by_sent.entry(si).or_default().push(ei);
                placed = true;
            }
        }
        if !placed {
            if let Some(si) = is_grounded_name(norm_sents, &nm) {
                by_sent.entry(si).or_default().push(ei);
            }
        }
    }
    by_sent
}

/// Parse `R|<RelType>|E<src>|E<dst>` lines from Entity-First View C, mapping local 1-based E indices
/// back to global `entities` indices via `local_to_global`.
pub fn parse_entity_first_rels(
    raw: &str,
    local_to_global: &[usize],
    schema: &OntologySchema,
) -> Vec<(String, usize, usize)> {
    let valid_rels: HashSet<&str> = schema
        .relation_types
        .iter()
        .map(|r| r.name.as_str())
        .collect();
    let body = if let Some(pos) = raw.find("Output:") {
        &raw[pos + "Output:".len()..]
    } else {
        raw
    };
    let mut out = Vec::new();
    let mut seen = HashSet::new();
    for line in body.lines() {
        let l = line.trim().trim_start_matches(['*', '`', '-', ' ']).trim();
        if l.is_empty() || l.eq_ignore_ascii_case("NONE") {
            continue;
        }
        let parts: Vec<&str> = l.split('|').map(str::trim).collect();
        if parts.len() >= 4 && parts[0] == "R" && valid_rels.contains(parts[1]) {
            let parse_e = |tok: &str| -> Option<usize> {
                let n: usize = tok.trim_start_matches(['E', 'e']).parse().ok()?;
                if n > 0 && n <= local_to_global.len() {
                    Some(local_to_global[n - 1])
                } else {
                    None
                }
            };
            if let (Some(si), Some(ti)) = (parse_e(parts[2]), parse_e(parts[3])) {
                if si != ti && seen.insert((parts[1].to_string(), si, ti)) {
                    out.push((parts[1].to_string(), si, ti));
                }
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::schema::RelationTypeDef;

    #[test]
    fn parses_entity_first_output() {
        let mut schema = OntologySchema::default();
        schema.relation_types.push(RelationTypeDef {
            aliases: Vec::new(),
            roles: Default::default(),
            iri: None,
            iri_source: None,
            same_as: Vec::new(),
            subclass_of: None,
            disjoint_with: Vec::new(),
            name: "WORKS_FOR".to_string(),
            source: "Person".to_string(),
            target: "Organization".to_string(),
            description: None,
            properties: BTreeMap::new(),
            cardinality: None,
            key_columns: Vec::new(),
            key_name: None,
            label: None,
            separator: None,
        });
        let raw = "Reasoning: E1 works for E2.\nOutput:\nR|WORKS_FOR|E1|E2\n";
        let rels = parse_entity_first_rels(raw, &[10, 20], &schema);
        assert_eq!(rels, vec![("WORKS_FOR".to_string(), 10, 20)]);
    }
}
