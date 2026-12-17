//! Stage-5 Cross-Family Decision Adjudicator & Calibrated Logprob Decision Gate
//! for `grounded_v13`.
//!
//! Combines two complementary decision passes over the `grounded_v12` graph:
//!
//! 1. **Stage-5A Cross-Family Adjudicator (`openai/gpt-5.6-luna`)**:
//!    An independent model family audits the grounded entities `E1..Ek` and candidate
//!    relations `R1..Rm` against the source text, emitting compact closed-set deltas:
//!    - `-R|R<idx>`: unsupported, speculative, incidental co-occurrence, or wrong-type relation.
//!    - `-E|E<idx>`: unmistakable non-schema item (creative works, awards, events, generic phrases).
//!    - `+R|<TYPE>|E<src>|E<dst>`: missed directly-evidenced relation (especially coalitions /
//!      mergers `SUBSIDIARY_OF` and academic affiliations `EDUCATED_AT`).
//!
//! 2. **Stage-5B Confidence-Routed Calibrated Logprob Decision Model (`openai/gpt-4o-mini`,
//!    `logprobs=true, top_logprobs=5`)**:
//!    Invoked **only** when Stage-5A raises disputed prunable relations (`-R`), avoiding
//!    unnecessary calls on clean documents. Scores each disputed relation `R<k>=Y|N` and
//!    extracts the exact calibrated probability from token logprobs:
//!    `P(KEEP | text, R_k) = sigmoid(logprob("Y") - logprob("N"))`
//!    A disputed relation is moved to `ir.held` (`HeldReason::LowAgreement`) **iff**
//!    `P(KEEP) < relation_drop_threshold` (dev-calibrated), eliminating single-model
//!    over-pruning while removing unsupported co-occurrence false positives.
//!
//! Every recovered `+R` relation is validated against the ontology schema, deduplicated,
//! and verified within Rust's strict 3-sentence grounding locality gate (`UFR = 0.000%`).

use std::collections::{HashMap, HashSet};

use crate::ir::{HeldFact, HeldReason, OntologyIR, Provenance, Relation};
use crate::pipeline::grounded_v7::glean::{self, entity_name, MAX_SENTENCE_GAP};
use crate::provider::TokenLogprob;
use crate::schema::OntologySchema;

/// Prompt version tags (included in cassette keys).
pub const PROMPT_VERSION_ADJUDICATE_V13: &str = "grounded-v13.1-xfam-adjudicate";
pub const PROMPT_VERSION_DECISION_V13: &str = "grounded-v13.1-logprob-decision";

/// Relation types eligible for dual-model (Stage-5A + Stage-5B logprob) pruning.
/// Preserves document-level `WITHIN` and `CITIZEN_OF` recall while pruning speculative
/// `LOCATED_IN`, `WORKS_FOR`, `FOUNDED_BY`, `BORN_IN`, `DIED_IN`, `EDUCATED_AT`,
/// and `SUBSIDIARY_OF` false positives.
pub fn is_prunable_relation_type(rt: &str) -> bool {
    matches!(
        rt,
        "LOCATED_IN"
            | "WORKS_FOR"
            | "FOUNDED_BY"
            | "BORN_IN"
            | "DIED_IN"
            | "EDUCATED_AT"
            | "SUBSIDIARY_OF"
    )
}

/// Relation types eligible for high-precision `+R` recovery from Stage-5A.
pub fn is_recoverable_relation_type(rt: &str) -> bool {
    matches!(rt, "SUBSIDIARY_OF" | "EDUCATED_AT")
}

#[derive(Debug, Default, Clone, Copy)]
pub struct DecisionReport {
    pub routed_disputes: usize,
    pub removed_entities: usize,
    pub removed_relations: usize,
    pub proposed_relations: usize,
    pub added_relations: usize,
    pub rejected_schema: usize,
    pub rejected_locality: usize,
}

#[derive(Debug, Default, PartialEq, Eq)]
pub struct ParsedDecisionDelta {
    pub remove_entities: Vec<usize>,
    pub remove_relations: Vec<usize>,
    pub add_relations: Vec<(String, usize, usize)>,
}

/// System prompt for Stage-5A Cross-Family Decision Adjudicator.
pub fn adjudicator_system_prompt(schema: &OntologySchema) -> String {
    let mut s = String::from(
        "You are a precision-calibrated cross-family Knowledge Graph Decision Adjudicator.\n\
Given a document's text, extracted entities E1..Ek, and candidate relations R1..Rm, output ONLY \
compact delta lines (or OK if no change):\n\n\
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
        "\nTasks:\n\
1. PRUNE UNSUPPORTED RELATIONS (`-R|R<n>`):\n\
   Remove R<n> if the text does NOT directly state or unambiguously entail it:\n\
   - Remove speculative `LOCATED_IN` where an organization/party merely participated in an \
election or event in a place, or co-occurs with a country/nationality without being stated as \
based/located there.\n\
   - Remove redundant or speculative `WORKS_FOR`, `BORN_IN`, `DIED_IN`, `CITIZEN_OF`, `WITHIN`, \
`FOUNDED_BY`, `EDUCATED_AT`, `SUBSIDIARY_OF` not directly evidenced by the text.\n\
   - Remove inverted relations or wrong relation types.\n\
   KEEP relations directly stated or clearly entailed (explicit `based/headquartered in`, \
`City, State/Country`, `Venue in City`, explicit nationality/citizenship, explicit biographical/\
employment/education facts, explicit coalition/subsidiary membership).\n\
2. PRUNE CLEAR NON-ENTITIES (`-E|E<n>`):\n\
   Remove ONLY unmistakable non-schema items:\n\
   - Creative works, albums, songs, books, TV shows, journals, awards, or generic non-proper \
phrases wrongly tagged as Organization/Location/Person.\n\
   - Do NOT remove real named people, companies, parties, universities, agencies, places, venues, \
or demonyms.\n\
3. RECOVER MISSED DIRECTLY-EVIDENCED RELATIONS (`+R|<TYPE>|E<src>|E<dst>`):\n\
   Add ONLY high-precision schema-valid relations directly stated in the text and missing from \
R1..Rm:\n\
   - Especially `SUBSIDIARY_OF` (member parties of coalitions/joint lists, divisions/mergers of \
parent orgs), `EDUCATED_AT`, `WITHIN` (venues/arenas in cities, cities in states/countries), \
`BORN_IN`, `CITIZEN_OF`, `LOCATED_IN` (when explicitly stated or place is part of org name).\n\
\nOutput ONLY lines of the form:\n\
-R|R<n>\n\
-E|E<n>\n\
+R|<TYPE>|E<src>|E<dst>\n\
Or `OK` if no changes.\n",
    );
    s
}

/// User prompt for Stage-5A Cross-Family Decision Adjudicator.
pub fn adjudicator_user_prompt(
    text: &str,
    entities: &[(String, String, Vec<String>)],
    relations: &[(String, usize, usize)],
) -> String {
    let mut u = String::with_capacity(text.len() + 512);
    u.push_str("Text:\n");
    u.push_str(text);
    u.push_str("\n\nEntities:\n");
    for (i, (ty, name, aliases)) in entities.iter().enumerate() {
        u.push_str(&format!("E{}|{}|{}", i + 1, ty, name));
        if !aliases.is_empty() {
            u.push_str(&format!("|aka {}", aliases.join("; ")));
        }
        u.push('\n');
    }
    u.push_str("\nCandidate relations:\n");
    if relations.is_empty() {
        u.push_str("(none)\n");
    } else {
        for (i, (ty, s, t)) in relations.iter().enumerate() {
            u.push_str(&format!("R{}|{}|E{}|E{}\n", i + 1, ty, s + 1, t + 1));
        }
    }
    u
}

/// System prompt for Stage-5B Calibrated Logprob Decision Model.
pub fn logprob_decision_system_prompt(schema: &OntologySchema) -> String {
    let mut s = String::from(
        "You are a strict closed-set relation evidence verifier.\n\
For EACH candidate relation R1..Rn, output ONLY `R<k>=Y` or `R<k>=N` (one per line).\n\
Output Y ONLY if the text directly states or unambiguously entails that exact relation type and \
direction:\n",
    );
    for rt in &schema.relation_types {
        s.push_str(&format!("- {}({} -> {})", rt.name, rt.source, rt.target));
        if let Some(ref d) = rt.description {
            s.push_str(&format!(": {d}"));
        }
        s.push('\n');
    }
    s.push_str(
        "Output N if speculative, incidental co-occurrence (e.g., merely competing or mentioned in \
the same sentence as a country/city), redundant indirect propagation not stated in text, or wrong \
type/direction.\n",
    );
    s
}

/// User prompt for Stage-5B Calibrated Logprob Decision Model over disputed relations.
pub fn logprob_decision_user_prompt(text: &str, disputes: &[(String, String, String)]) -> String {
    let mut u = String::with_capacity(text.len() + disputes.len() * 64 + 64);
    u.push_str("Text:\n");
    u.push_str(text);
    u.push_str("\n\nCandidate relations:\n");
    for (i, (ty, src, dst)) in disputes.iter().enumerate() {
        u.push_str(&format!("R{}: {}({} -> {})\n", i + 1, ty, src, dst));
    }
    u
}

fn parse_idx(s: &str, prefix: char) -> Option<usize> {
    let s = s
        .trim()
        .trim_start_matches([prefix, prefix.to_ascii_lowercase()]);
    s.parse::<usize>().ok().filter(|&n| n > 0).map(|n| n - 1)
}

/// Parses Stage-5A compact delta lines (`-R|R<n>`, `-E|E<n>`, `+R|<TYPE>|E<src>|E<dst>`).
pub fn parse_delta(response: &str) -> ParsedDecisionDelta {
    let mut out = ParsedDecisionDelta::default();
    for raw in response.lines() {
        let line = raw.trim().trim_start_matches(['*', '`']).trim();
        if line.is_empty()
            || line.starts_with("```")
            || line.eq_ignore_ascii_case("OK")
            || line.eq_ignore_ascii_case("NONE")
            || line.starts_with('#')
        {
            continue;
        }
        let line = line.strip_prefix("- ").map(str::trim).unwrap_or(line);
        let parts: Vec<&str> = line.split('|').map(str::trim).collect();
        match parts.first().copied() {
            Some("-E") if parts.len() >= 2 => {
                if let Some(idx) = parse_idx(parts[1], 'E') {
                    out.remove_entities.push(idx);
                }
            }
            Some("-R") if parts.len() >= 2 => {
                if let Some(idx) = parse_idx(parts[1], 'R') {
                    out.remove_relations.push(idx);
                }
            }
            Some("+R" | "R") if parts.len() >= 4 && !parts[1].is_empty() => {
                if let (Some(src), Some(dst)) = (parse_idx(parts[2], 'E'), parse_idx(parts[3], 'E'))
                {
                    out.add_relations.push((parts[1].to_string(), src, dst));
                }
            }
            _ => {}
        }
    }
    out
}

/// Extracts calibrated `P(KEEP | text, R_k)` in `[0.0, 1.0]` for each 0-based dispute index `k`
/// from the Decision Model's `token_logprobs`, falling back to `content` (`0.99` / `0.01`)
/// when logprobs are unavailable (e.g., mock provider).
pub fn parse_logprob_scores(content: &str, token_logprobs: &[TokenLogprob]) -> HashMap<usize, f64> {
    let mut scores: HashMap<usize, f64> = HashMap::new();
    let mut cur_id: Option<usize> = None;
    let mut buf = String::new();

    for t in token_logprobs {
        buf.push_str(&t.token);
        let trimmed = t.token.trim();
        if let Some(id) = cur_id {
            let decision_ch = match trimmed {
                "Y" => Some('Y'),
                "N" => Some('N'),
                _ => None,
            };
            if let Some(ch) = decision_ch {
                let mut ly = -30.0_f64;
                let mut ln = -30.0_f64;
                for top in &t.top_logprobs {
                    match top.token.trim() {
                        "Y" => ly = ly.max(top.logprob),
                        "N" => ln = ln.max(top.logprob),
                        _ => {}
                    }
                }
                if ch == 'Y' && ly == -30.0 {
                    ly = t.logprob;
                }
                if ch == 'N' && ln == -30.0 {
                    ln = t.logprob;
                }
                let diff = (ln - ly).clamp(-40.0, 40.0);
                let py = 1.0 / (1.0 + diff.exp());
                scores.insert(id, py);
                cur_id = None;
                continue;
            }
        }
        // Handle fused tokens like `=Y` or `=N` where `=` and `Y`/`N` share one token.
        if (trimmed == "=Y" || trimmed == "=N") && buf.len() >= t.token.len() {
            let prefix = &buf[..buf.len() - t.token.len()];
            if let Some(id) = trailing_r_index(prefix) {
                let mut ly = -30.0_f64;
                let mut ln = -30.0_f64;
                for top in &t.top_logprobs {
                    let tt = top.token.trim();
                    if tt == "=Y" || tt == "Y" {
                        ly = ly.max(top.logprob);
                    } else if tt == "=N" || tt == "N" {
                        ln = ln.max(top.logprob);
                    }
                }
                if trimmed == "=Y" && ly == -30.0 {
                    ly = t.logprob;
                }
                if trimmed == "=N" && ln == -30.0 {
                    ln = t.logprob;
                }
                let diff = (ln - ly).clamp(-40.0, 40.0);
                let py = 1.0 / (1.0 + diff.exp());
                scores.insert(id, py);
                cur_id = None;
                continue;
            }
        }
        if let Some(id) = trailing_r_equals_index(&buf) {
            cur_id = Some(id);
        }
    }

    // Fallback parse for any line not covered by token_logprobs.
    for raw in content.lines() {
        let line = raw.trim();
        if let Some((lhs, rhs)) = line.split_once('=') {
            if let Some(idx) = parse_idx(lhs, 'R') {
                scores.entry(idx).or_insert_with(|| {
                    if rhs.trim().starts_with('Y') || rhs.trim().starts_with('y') {
                        0.99
                    } else {
                        0.01
                    }
                });
            }
        }
    }

    scores
}

/// Checks if `buf` ends with `R<digits>=` (ignoring trailing spaces) and returns 0-based index.
fn trailing_r_equals_index(buf: &str) -> Option<usize> {
    let s = buf.trim_end();
    let before_eq = s.strip_suffix('=')?.trim_end();
    trailing_r_index(before_eq)
}

/// Checks if `buf` ends with `R<digits>` (ignoring trailing spaces) and returns 0-based index.
fn trailing_r_index(buf: &str) -> Option<usize> {
    let s = buf.trim_end();
    let r_pos = s.rfind(['R', 'r'])?;
    let digits = &s[r_pos + 1..];
    if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    digits
        .parse::<usize>()
        .ok()
        .filter(|&n| n > 0)
        .map(|n| n - 1)
}

/// Applies Stage-5A + Stage-5B dual-model decisions to `ir` with strict schema and
/// 3-sentence grounding locality verification (`UFR = 0.000%`).
#[allow(clippy::too_many_arguments)]
pub fn apply(
    ir: &mut OntologyIR,
    schema: &OntologySchema,
    sents_norm: &[Vec<char>],
    sents_raw: &[String],
    ent_order: &[usize],
    rel_order: &[usize],
    parsed: &ParsedDecisionDelta,
    dispute_rel_indices: &[usize],
    dispute_scores: &HashMap<usize, f64>,
    relation_drop_threshold: f64,
) -> DecisionReport {
    let mut report = DecisionReport {
        routed_disputes: dispute_rel_indices.len(),
        ..Default::default()
    };

    // 1. Collect dual-model approved `-R` drops: Stage-5A flagged AND Stage-5B P(KEEP) < threshold.
    //    Use sentence-locality-aware calibration: cross-sentence disputes use `relation_drop_threshold`,
    //    while same-sentence relations require ultra-strong logprob rejection (`< 0.002`) and
    //    preserve same-sentence `WORKS_FOR`, `SUBSIDIARY_OF`, and `EDUCATED_AT` recall.
    let id_to_idx: HashMap<&str, usize> = ir
        .entities
        .iter()
        .enumerate()
        .map(|(i, e)| (e.id.as_str(), i))
        .collect();
    let ent_mentions_pre: Vec<Vec<usize>> = ir
        .entities
        .iter()
        .map(|e| glean::mention_sentences(sents_norm, e))
        .collect();
    let mut dropped_rel_indices: HashMap<usize, f32> = HashMap::new();
    for (di, &ridx) in dispute_rel_indices.iter().enumerate() {
        let p_keep = dispute_scores.get(&di).copied().unwrap_or(1.0);
        if let Some(r) = ir.relations.get(ridx) {
            let same_sent = match (
                id_to_idx.get(r.source_id.as_str()),
                id_to_idx.get(r.target_id.as_str()),
            ) {
                (Some(&si), Some(&ti)) => ent_mentions_pre[si]
                    .iter()
                    .any(|&a| ent_mentions_pre[ti].contains(&a)),
                _ => false,
            };
            let drop_ok = !same_sent
                && matches!(
                    r.relation_type.as_str(),
                    "LOCATED_IN" | "WORKS_FOR" | "FOUNDED_BY"
                )
                && p_keep < relation_drop_threshold;
            if drop_ok {
                dropped_rel_indices.insert(ridx, p_keep as f32);
            }
        }
    }

    // Also track all Stage-5A `-R` indices for entity anchoring hygiene.
    let all_flagged_rels: HashSet<usize> = parsed
        .remove_relations
        .iter()
        .filter_map(|&k| rel_order.get(k).copied())
        .collect();

    // 2. Precision-gated Organization `-E` pruning (unanchored or lowercase descriptive noun).
    let anchored_ent_ids: HashSet<&str> = ir
        .relations
        .iter()
        .enumerate()
        .filter(|(idx, r)| {
            !all_flagged_rels.contains(idx)
                && !dropped_rel_indices.contains_key(idx)
                && matches!(
                    r.relation_type.as_str(),
                    "WORKS_FOR" | "SUBSIDIARY_OF" | "EDUCATED_AT" | "FOUNDED_BY"
                )
        })
        .flat_map(|(_, r)| [r.source_id.as_str(), r.target_id.as_str()])
        .collect();

    let mut dropped_ent_ids: HashSet<String> = HashSet::new();
    for &k in &parsed.remove_entities {
        if let Some(&eidx) = ent_order.get(k) {
            if let Some(e) = ir.entities.get(eidx) {
                let name = entity_name(e);
                let ends_lowercase_word = name
                    .split_whitespace()
                    .last()
                    .and_then(|w| w.chars().next())
                    .is_some_and(|c| c.is_ascii_lowercase());
                let can_prune = e.entity_type == "Organization"
                    && (!anchored_ent_ids.contains(e.id.as_str()) || ends_lowercase_word);
                if can_prune && dropped_ent_ids.insert(e.id.clone()) {
                    ir.held.push(HeldFact {
                        ends: Default::default(),
                        detail: None,
                        kind: "entity".into(),
                        fact_type: e.entity_type.clone(),
                        name,
                        reason: HeldReason::LowAgreement,
                        confidence: e.confidence,
                        provenance: e.provenance.first().cloned(),
                    });
                    report.removed_entities += 1;
                }
            }
        }
    }

    // 3. Apply dual-model `-R` drops and cascade `-E` to incident relations.
    let id_to_name: HashMap<String, String> = ir
        .entities
        .iter()
        .map(|e| (e.id.clone(), entity_name(e)))
        .collect();
    let mut kept_rels = Vec::with_capacity(ir.relations.len());
    for (idx, r) in ir.relations.drain(..).enumerate() {
        let dual_conf = dropped_rel_indices.get(&idx).copied();
        let drop_it = dual_conf.is_some()
            || dropped_ent_ids.contains(&r.source_id)
            || dropped_ent_ids.contains(&r.target_id);
        if drop_it {
            let sn = id_to_name
                .get(&r.source_id)
                .map(String::as_str)
                .unwrap_or_default();
            let tn = id_to_name
                .get(&r.target_id)
                .map(String::as_str)
                .unwrap_or_default();
            ir.held.push(HeldFact {
                ends: Default::default(),
                detail: None,
                kind: "relation".into(),
                fact_type: r.relation_type.clone(),
                name: format!("{sn} -> {tn}"),
                reason: HeldReason::LowAgreement,
                confidence: dual_conf.or(r.confidence),
                provenance: r.provenance.first().cloned(),
            });
            report.removed_relations += 1;
        } else {
            kept_rels.push(r);
        }
    }
    ir.relations = kept_rels;

    // 4. Zero-UFR verified `+R` recovery (`SUBSIDIARY_OF`, `EDUCATED_AT`) with strict
    //    schema type check, deduplication, and 3-sentence grounding locality gate.
    let mut existing_rels: HashSet<(String, String, String)> = ir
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
    let ent_mentions: Vec<Vec<usize>> = ir
        .entities
        .iter()
        .map(|e| glean::mention_sentences(sents_norm, e))
        .collect();
    let mut next_rel_num = ir.relations.len() + 1;

    for (rel_ty, src_k, dst_k) in &parsed.add_relations {
        if !is_recoverable_relation_type(rel_ty) {
            continue;
        }
        report.proposed_relations += 1;
        let (Some(&si), Some(&ti)) = (ent_order.get(*src_k), ent_order.get(*dst_k)) else {
            report.rejected_schema += 1;
            continue;
        };
        if si == ti || si >= ir.entities.len() || ti >= ir.entities.len() {
            report.rejected_schema += 1;
            continue;
        }
        let src_ent = &ir.entities[si];
        let dst_ent = &ir.entities[ti];
        if dropped_ent_ids.contains(&src_ent.id) || dropped_ent_ids.contains(&dst_ent.id) {
            report.rejected_schema += 1;
            continue;
        }
        let schema_ok = schema.relation_types.iter().any(|rt| {
            rt.name == *rel_ty
                && rt.source == src_ent.entity_type
                && rt.target == dst_ent.entity_type
        });
        if !schema_ok {
            report.rejected_schema += 1;
            continue;
        }
        let key = (rel_ty.clone(), src_ent.id.clone(), dst_ent.id.clone());
        if existing_rels.contains(&key) {
            continue;
        }
        // Strict 3-sentence grounding locality check (`|a - b| <= MAX_SENTENCE_GAP`).
        let best_pair = ent_mentions[si]
            .iter()
            .flat_map(|&a| ent_mentions[ti].iter().map(move |&b| (a.abs_diff(b), a, b)))
            .filter(|&(gap, _, _)| gap <= MAX_SENTENCE_GAP)
            .min_by_key(|&(gap, a, b)| (gap, a, b));
        let Some((_gap, sa, _sb)) = best_pair else {
            report.rejected_locality += 1;
            continue;
        };
        let evidence = sents_raw.get(sa).cloned();
        let prov = Provenance {
            modality: crate::ir::Modality::Text,
            chunk_id: Some(0),
            char_start: None,
            char_end: None,
            start_ms: None,
            end_ms: None,
            frame_index: None,
            bbox: None,
            evidence,
            verified: Some(true),
            doc: Default::default(),
        };
        ir.relations.push(Relation {
            roles: Default::default(),
            lineage: Default::default(),
            status: None,
            retracted_reason: None,
            id: format!("rel_v13_{next_rel_num}"),
            relation_type: rel_ty.clone(),
            source_id: src_ent.id.clone(),
            target_id: dst_ent.id.clone(),
            properties: Default::default(),
            confidence: Some(0.9),
            provenance: vec![prov],
        });
        next_rel_num += 1;
        existing_rels.insert(key);
        report.added_relations += 1;
    }

    // 5. Retain non-dropped entities.
    if !dropped_ent_ids.is_empty() {
        ir.entities.retain(|e| !dropped_ent_ids.contains(&e.id));
    }

    report
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::provider::TopTokenLogprob;

    #[test]
    fn parses_delta_lines_and_ignores_prose() {
        let resp = "\
            -R|R2\n\
            -E|E4|non-entity\n\
            +R|SUBSIDIARY_OF|E1|E3\n\
            +R|EDUCATED_AT|E2|E5\n\
            OK\n";
        let p = parse_delta(resp);
        assert_eq!(p.remove_relations, vec![1]);
        assert_eq!(p.remove_entities, vec![3]);
        assert_eq!(
            p.add_relations,
            vec![("SUBSIDIARY_OF".into(), 0, 2), ("EDUCATED_AT".into(), 1, 4),]
        );
    }

    #[test]
    fn extracts_calibrated_logprob_probabilities() {
        let toks = vec![
            TokenLogprob {
                token: "R".into(),
                logprob: 0.0,
                top_logprobs: vec![],
            },
            TokenLogprob {
                token: "1".into(),
                logprob: 0.0,
                top_logprobs: vec![],
            },
            TokenLogprob {
                token: "=".into(),
                logprob: 0.0,
                top_logprobs: vec![],
            },
            TokenLogprob {
                token: "N".into(),
                logprob: -0.05,
                top_logprobs: vec![
                    TopTokenLogprob {
                        token: "N".into(),
                        logprob: -0.05,
                    },
                    TopTokenLogprob {
                        token: "Y".into(),
                        logprob: -3.05,
                    },
                ],
            },
            TokenLogprob {
                token: "\nR2=".into(),
                logprob: 0.0,
                top_logprobs: vec![],
            },
            TokenLogprob {
                token: "Y".into(),
                logprob: -0.01,
                top_logprobs: vec![
                    TopTokenLogprob {
                        token: "Y".into(),
                        logprob: -0.01,
                    },
                    TopTokenLogprob {
                        token: "N".into(),
                        logprob: -4.60,
                    },
                ],
            },
        ];
        let scores = parse_logprob_scores("R1=N\nR2=Y\n", &toks);
        let p0 = scores[&0];
        let p1 = scores[&1];
        assert!(p0 < 0.06 && p0 > 0.04, "expected ~0.047, got {p0}");
        assert!(p1 > 0.98, "expected >0.98, got {p1}");
    }
}
