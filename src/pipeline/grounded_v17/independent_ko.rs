//! Hangul Independent-mode (`KLUE-NER`) algorithm for `grounded_v17`.
//!
//! Strictly uses fixed `google/gemini-3-flash-preview` + TypeSafe `Jev` (`typesafe/jev-1.14`):
//! 1. **Zero-Call Korean Boundary Normalization**: strips trailing job/role titles (`국장`, `대위`,
//!    `감독`, `선수`, etc.) AND trailing Korean case particles (`의`, `은`, `는`, `이`, `가`, `을`,
//!    `를`, `에서`, `에`) mistakenly attached to entity spans (`미국의` -> `미국`).
//! 2. **Native Korean Few-Shot CoT (View B)**: sentence-atomic Korean NER extraction focusing on
//!    foreign/transliterated Person recall (`바나`, `마니`, `클래퍼`, `알리`), bare surnames (`박`),
//!    and country-as-Organization (sports team / government) disambiguation.
//! 3. **Sentence-Local Jev `Choice` Fusion & Country->Org Adjudication**:
//!    - Disputed entities (`A Δ B`) scored with Sentence-Local Jev `Choice`.
//!    - Same-span `Location` vs `Organization` conflicts (e.g. `이탈리아`, `미국`) resolved by a
//!      targeted Sentence-Local Jev `Choice` question distinguishing geographic place vs
//!      national sports team / government actor.

use std::collections::{BTreeMap, HashMap};

use crate::ir::{Entity, OntologyIR};
use crate::pipeline::grounded_v14::decision::{is_grounded_name, norm_name, JEV_BATCH_SIZE};
use crate::pipeline::grounded_v16::independent as ind_v16;
use crate::pipeline::grounded_v7::glean::entity_name;
use crate::provider::{StructuredDecisionQuestion, StructuredDecisionRequest};

/// Zero-call Korean trailing case-particle & title cleanup + parenthetical Latin alias split
/// (`이투데이(etoday)` -> `이투데이` + `etoday`).
pub fn normalize_korean_entities(ir: &mut OntologyIR, norm_sents: &[Vec<char>]) -> usize {
    let mut fixed = ind_v16::strip_korean_person_titles(ir, norm_sents);

    // Split `Hangul(Latin)` parentheticals into separate verbatim-grounded entities when both appear.
    let mut extras: Vec<Entity> = Vec::new();
    let mut next_id = ir.entities.len() + 1;
    for e in &mut ir.entities {
        let nm = entity_name(e);
        if let (Some(open), Some(close)) = (nm.find('('), nm.rfind(')')) {
            if open > 0 && close > open + 2 && close + 1 == nm.len() {
                let left = nm[..open].trim();
                let right = nm[open + 1..close].trim();
                let left_hangul = left.chars().any(|c| ('\u{AC00}'..='\u{D7A3}').contains(&c));
                let right_ascii = right
                    .chars()
                    .all(|c| c.is_ascii_alphanumeric() || c == ' ' || c == '.');
                if left_hangul
                    && right_ascii
                    && right.len() >= 2
                    && is_grounded_name(norm_sents, left).is_some()
                    && is_grounded_name(norm_sents, right).is_some()
                {
                    e.properties.insert(
                        "name".to_string(),
                        serde_json::Value::String(left.to_string()),
                    );
                    let mut extra = e.clone();
                    extra.id = format!("ent_v17k_par_{next_id}");
                    next_id += 1;
                    extra.properties.insert(
                        "name".to_string(),
                        serde_json::Value::String(right.to_string()),
                    );
                    extra.aliases.clear();
                    extras.push(extra);
                    fixed += 1;
                }
            }
        }
    }
    ir.entities.extend(extras);

    // Strip trailing Korean genitive/case particles accidentally glued onto Location/Organization.
    const PARTICLES: &[&str] = &["에서", "으로", "까지", "부터", "의", "은", "는", "을", "를"];
    for e in &mut ir.entities {
        if e.entity_type != "Location" && e.entity_type != "Organization" {
            continue;
        }
        let nm = entity_name(e);
        // Only strip if the name has >= 3 chars so we never corrupt 2-char names like `정의` or `의경`.
        if nm.chars().count() < 3 {
            continue;
        }
        for p in PARTICLES {
            if let Some(stem) = nm.strip_suffix(p) {
                let stem = stem.trim();
                if stem.chars().count() >= 2 && is_grounded_name(norm_sents, stem).is_some() {
                    // Only strip `의` / `에서` / `으로` etc. when it's clearly a particle suffix
                    // (for `의`, `미국의` -> `미국`, avoid words ending in `회의`/`의회`/`주의`).
                    if *p == "의"
                        && (nm.ends_with("회의")
                            || nm.ends_with("의회")
                            || nm.ends_with("주의")
                            || nm.ends_with("협의")
                            || nm.ends_with("대의"))
                    {
                        continue;
                    }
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

/// Indices of country/nation `Location` entities in `ir` that should be checked by Sentence-Local
/// Jev `Choice` for sports-team / government `Organization` reclassification.
pub fn country_location_indices(ir: &OntologyIR) -> Vec<usize> {
    const COUNTRIES: &[&str] = &[
        "한국",
        "대한민국",
        "미국",
        "일본",
        "중국",
        "이탈리아",
        "프랑스",
        "독일",
        "영국",
        "러시아",
        "스페인",
        "북한",
        "호주",
        "캐나다",
        "브라질",
        "네덜란드",
        "스위스",
        "스웨덴",
        "벨기에",
        "포르투갈",
        "멕시코",
        "아르헨티나",
        "인도",
        "베트남",
        "태국",
        "말레이시아",
        "싱가포르",
        "인도네시아",
        "필리핀",
        "터키",
        "그리스",
        "폴란드",
    ];
    ir.entities
        .iter()
        .enumerate()
        .filter(|(_, e)| {
            e.entity_type == "Location" && COUNTRIES.contains(&entity_name(e).as_str())
        })
        .map(|(i, _)| i)
        .collect()
}

/// Find same-name entities where View A and View B disagree specifically between
/// `Location` and `Organization` (e.g., country name acting as a sports team or government).
pub fn find_loc_org_conflicts(ir_a: &OntologyIR, ir_b: &OntologyIR) -> Vec<(usize, usize)> {
    let mut b_by_norm: HashMap<String, usize> = HashMap::new();
    for (bi, eb) in ir_b.entities.iter().enumerate() {
        b_by_norm.insert(norm_name(&entity_name(eb)), bi);
    }
    let mut conflicts = Vec::new();
    for (ai, ea) in ir_a.entities.iter().enumerate() {
        let key = norm_name(&entity_name(ea));
        if let Some(&bi) = b_by_norm.get(&key) {
            let eb = &ir_b.entities[bi];
            let is_loc_org = (ea.entity_type == "Location" && eb.entity_type == "Organization")
                || (ea.entity_type == "Organization" && eb.entity_type == "Location");
            if is_loc_org {
                conflicts.push((ai, bi));
            }
        }
    }
    conflicts
}

/// Build Sentence-Local Jev `Choice` requests specifically for `Location` vs `Organization`
/// country/city disambiguation in Korean sentences.
pub fn loc_org_conflict_jev_requests(
    model: &str,
    raw_sents: &[String],
    norm_sents: &[Vec<char>],
    entities: &[Entity],
    conflict_indices: &[usize],
) -> Vec<(usize, StructuredDecisionRequest)> {
    let mut by_sent: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for &idx in conflict_indices {
        let nm = entity_name(&entities[idx]);
        let si = is_grounded_name(norm_sents, &nm).unwrap_or(0);
        by_sent.entry(si).or_default().push(idx);
    }

    let mut criteria = BTreeMap::new();
    criteria.insert(
        "Organization".to_string(),
        "In this Korean sentence, this country/city/entity acts as an institutional actor: a national sports team (e.g. winning/losing a match), a national government/administration/diplomatic actor, or an official organization.".to_string(),
    );
    criteria.insert(
        "Location".to_string(),
        "In this Korean sentence, this entity refers strictly to a geographic place, territory, city, or country as a location (e.g. traveling to, located in, residing in).".to_string(),
    );

    let mut reqs = Vec::new();
    for (si, group) in by_sent {
        let Some(sent) = raw_sents.get(si) else {
            continue;
        };
        for chunk in group.chunks(JEV_BATCH_SIZE) {
            let mut questions = BTreeMap::new();
            for &idx in chunk {
                let nm = entity_name(&entities[idx]);
                questions.insert(
                    format!("lo_{idx}"),
                    StructuredDecisionQuestion::Choice {
                        instructions: format!(
                            "In this Korean sentence, should '{nm}' be classified as Organization (sports team / government / institutional actor) or Location (geographic place)?"
                        ),
                        criteria: criteria.clone(),
                    },
                );
            }
            reqs.push((
                si,
                StructuredDecisionRequest {
                    model: model.to_string(),
                    state: sent.clone(),
                    questions,
                },
            ));
        }
    }
    reqs
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::{ExtractionMeta, Modality, ProposedExtensions, SourceMetadata};
    use crate::pipeline::grounded_v7::glean;
    use crate::schema::{OntologySchema, SchemaMode};

    #[test]
    fn strips_korean_genitive_particle_safely() {
        let text = "미국의 클래퍼 국장은 국회 회의에서 발언했다.";
        let (_, norm_sents) = glean::sentences(text);
        let mk = |id: &str, ty: &str, name: &str| {
            let mut props = BTreeMap::new();
            props.insert(
                "name".to_string(),
                serde_json::Value::String(name.to_string()),
            );
            Entity {
                typed_by_source: false,
                lineage: Default::default(),
                status: None,
                retracted_reason: None,
                id: id.to_string(),
                entity_type: ty.to_string(),
                properties: props,
                aliases: vec![],
                confidence: None,
                provenance: vec![],
            }
        };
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
            entities: vec![
                mk("e1", "Location", "미국의"),
                mk("e2", "Person", "클래퍼 국장"),
            ],
            relations: vec![],
            held: vec![],
            passages: vec![],
            glossary: vec![],
            proposed_extensions: ProposedExtensions::default(),
        };
        let n = normalize_korean_entities(&mut ir, &norm_sents);
        assert_eq!(n, 2);
        assert_eq!(entity_name(&ir.entities[0]), "미국");
        assert_eq!(entity_name(&ir.entities[1]), "클래퍼");
    }
}
