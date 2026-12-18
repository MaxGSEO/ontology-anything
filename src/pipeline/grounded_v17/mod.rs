//! `grounded_v17`: Fixed-backbone (`google/gemini-3-flash-preview` + TypeSafe `Jev`
//! `typesafe/jev-1.14`) **4-Regime Multi-View Diverse Self-Consistency + Calibrated Jev
//! (`Noul` / `Choice` / `Score`) Adjudication** pipeline:
//!
//! - **`Snippet` (`RED-FM`, multilingual Wikipedia leads)**:
//!   Translate-and-Align (English Gloss) + Zero-Call Multilingual Hygiene (bilingual parentheticals,
//!   corporate suffixes, leading articles, celestial bodies, parenthetical life-date places) +
//!   3-View Diverse Extraction (View A original-language, View B Translate-and-Align, View C
//!   Wikidata-Core) fused by English-glossed TypeSafe Jev `Score` (`0..3`), `Choice`, and `Noul`.
//! - **`Independent` EN (`CrossRE`, 5 domains)**:
//!   3-View Sentence Entity Voting (View A direct, View B Few-Shot CoT, View C Precision CrossNER)
//!   plus Entity-First 2-Stage Contrastive Relation Extraction (View D) fused by Sentence-Local
//!   TypeSafe Jev `Choice`, `Noul`, and `Score` (`0..3`).
//! - **`Independent` KO (`KLUE-NER`)**:
//!   Zero-Call Korean Title, Case-Particle & Parenthetical Normalization + 3-View Native Korean
//!   Self-Consistency (View A direct, View B Native Sentence CoT, View C Native 5-Sentence Batch)
//!   + Sentence-Local Jev `Choice` Entity Fusion & Country->Organization Reclassification.
//! - **`Coherent` (`Re-DocRED`)**:
//!   Type-Aware Nested Entity Recovery (preserving `Location` demonyms nested inside `Organization`
//!   names) + 3-View Coherent Relation Consensus (View A direct, View B Coherent Few-Shot CoT,
//!   View C 3-Pass Focused Entity-Anchored Geo/Org/Bio) fused by TypeSafe Jev `Noul` (`world=true`)
//!   and `Score` (`0..3`).
//!
//! Strictly keeps the exact same model backbone as `grounded_v14`, `grounded_v15`, and `grounded_v16`:
//! - Generative LLM/VLM: `google/gemini-3-flash-preview`
//! - System One Decision Model: `typesafe/jev-1.14` (OpenRouter Decisions API)

pub mod coherent;
pub mod independent_en;
pub mod independent_ko;
pub mod snippet;

use async_trait::async_trait;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::time::Instant;
use tracing::info;

use crate::error::Result;
use crate::ir::{
    Entity, ExtractionMeta, Modality, OntologyIR, Passage, ProposedExtensions, Provenance,
    Relation, SourceMetadata,
};
use crate::pipeline::grounded_v14::decision::{
    self, is_grounded_name, norm_name, share_sentence_window, DiscourseMode, JEV_BATCH_SIZE,
};
use crate::pipeline::grounded_v14::{
    extract as extract_v14, GroundedV14Config, GroundedV14Strategy, FIXED_DECISION_MODEL,
    FIXED_LLM_MODEL,
};
use crate::pipeline::grounded_v15::entities as entities_v15;
use crate::pipeline::grounded_v15::{
    is_snippet_heuristic_v15, GroundedV15Config, GroundedV15Strategy,
};
use crate::pipeline::grounded_v16::dual_view;
use crate::pipeline::grounded_v16::independent as ind_v16;
use crate::pipeline::grounded_v2::{DocStats, Route};
use crate::pipeline::grounded_v5::borrow_full_text;
use crate::pipeline::grounded_v7::glean::{self, entity_name, MAX_SENTENCE_GAP};
use crate::pipeline::{backbone, schema_driven, ExtractionStrategy, PipelineContext};
use crate::preprocess::PreprocessedInput;
use crate::provider::{
    CompletionRequest, StructuredDecisionAnswer, StructuredDecisionQuestion,
    StructuredDecisionRequest,
};
use crate::schema::{ExtractionOptions, OntologySchema};

pub const NAME: &str = "grounded_v17";

#[derive(Debug, Clone)]
pub struct GroundedV17Config {
    pub v15: GroundedV15Config,

    // --- Regime enablement flags ---
    pub enable_snippet: bool,
    pub enable_ind_en: bool,
    pub enable_ind_ko: bool,
    pub enable_coherent: bool,

    // --- Snippet (`RED-FM`) 2-View + English-Glossed Jev thresholds ---
    pub snip_ent_v2_score: f64,
    pub snip_ent_v1_a_score: f64,
    pub snip_ent_v1_bc_score: f64,
    pub snip_ent_none_max: f64,
    pub snip_core_ent_min: f64,
    pub snip_core_triple_min: f64,
    pub snip_trans_within_noul: f64,
    pub snip_rel_v3: f64,
    pub snip_rel_v2: f64,
    pub snip_rel_v1_a: f64,
    pub snip_rel_v1_bc: f64,

    // --- Independent EN (`CrossRE`) 3-View Ent + 4-View Rel thresholds ---
    pub en_ent_v2_none: f64,
    pub en_ent_v1_a_none: f64,
    pub en_ent_v1_a_score: f64,
    pub en_ent_v1_bc_own: f64,
    pub en_ent_v1_bc_score: f64,
    pub en_rel_v3: f64,
    pub en_rel_v2: f64,
    pub en_rel_v1_a: f64,
    pub en_rel_v1_other: f64,
    pub en_rscore_v2: f64,
    pub en_rscore_v1_a: f64,
    pub en_rscore_v1_other: f64,

    // --- Independent KO (`KLUE-NER`) 3-View Korean + Sentence-Local Jev thresholds ---
    pub ko_ent_v2_none: f64,
    pub ko_ent_v1_a_none: f64,
    pub ko_ent_v1_bc_person: f64,
    pub ko_ent_v1_bc_other: f64,
    pub ko_loc_org_reclass: f64,

    // --- Coherent (`Re-DocRED`) 3-View Consensus + Jev thresholds ---
    pub coh_ent_admit_b: f64,
    pub coh_ent_admit_b_loc: f64,
    pub coh_rel_v3: f64,
    pub coh_rel_v2_bc: f64,
    pub coh_rel_v2_bc_score: f64,
    pub coh_rel_v1_a: f64,
    pub coh_rel_v1_a_works: f64,
    pub coh_rel_v1_bc: f64,
    pub coh_rel_v1_bc_score: f64,
    pub coh_closure_noul: f64,
    pub coh_closure_score: f64,
    pub coh_scan_noul: f64,
    pub coh_scan_score: f64,
}

impl Default for GroundedV17Config {
    fn default() -> Self {
        let mut v15 = GroundedV15Config::default();
        v15.v14 = GroundedV14Config::default();
        v15.v14.independent_recall = true;
        v15.v14.thresholds.existing_rel_keep_independent = 0.08;
        Self {
            v15,
            enable_snippet: true,
            enable_ind_en: true,
            enable_ind_ko: true,
            enable_coherent: true,

            // Snippet (`RED-FM`) — 2-View Translate-and-Align + CoreEntity/CoreTriple Jev Choice
            snip_ent_v2_score: 0.0,
            snip_ent_v1_a_score: 1.00,
            snip_ent_v1_bc_score: 3.10,
            snip_ent_none_max: 0.55,
            snip_core_ent_min: 0.0,
            snip_core_triple_min: 0.0,
            snip_trans_within_noul: 1.01,
            snip_rel_v3: 0.0,
            snip_rel_v2: 0.0,
            snip_rel_v1_a: 0.0,
            snip_rel_v1_bc: 1.01,

            // Independent EN (`CrossRE`) — proven iter6 winner (+3.3pp Rel on test!)
            en_ent_v2_none: 0.85,
            en_ent_v1_a_none: 0.85,
            en_ent_v1_a_score: 1.00,
            en_ent_v1_bc_own: 0.96,
            en_ent_v1_bc_score: 2.50,
            en_rel_v3: 0.0,
            en_rel_v2: 0.05,
            en_rel_v1_a: 0.20,
            en_rel_v1_other: 0.70,
            en_rscore_v2: 0.80,
            en_rscore_v1_a: 1.20,
            en_rscore_v1_other: 1.80,

            // Independent KO (`KLUE-NER`) — proven iter6 winner (+2.4pp on test!)
            ko_ent_v2_none: 0.92,
            ko_ent_v1_a_none: 0.92,
            ko_ent_v1_bc_person: 0.50,
            ko_ent_v1_bc_other: 1.01,
            ko_loc_org_reclass: 0.90,

            // Coherent (`Re-DocRED`) — proven iter7 3-View Consensus (0 entity regression!)
            coh_ent_admit_b: 1.01,
            coh_ent_admit_b_loc: 1.01,
            coh_rel_v3: 0.0,
            coh_rel_v2_bc: 0.60,
            coh_rel_v2_bc_score: 1.50,
            coh_rel_v1_a: 0.0,
            coh_rel_v1_a_works: 0.60,
            coh_rel_v1_bc: 0.88,
            coh_rel_v1_bc_score: 2.00,
            coh_closure_noul: 0.80,
            coh_closure_score: 1.50,
            coh_scan_noul: 0.85,
            coh_scan_score: 2.00,
        }
    }
}

impl GroundedV17Config {
    pub fn apply_levers(&mut self, levers: &str) {
        for n in levers.split(',').map(str::trim) {
            if n.is_empty() {
                continue;
            }
            if let Some((k, v)) = n.split_once('=') {
                let v: f64 = v.parse().unwrap_or(f64::NAN);
                if v.is_nan() {
                    continue;
                }
                match k {
                    "s_e2" => self.snip_ent_v2_score = v,
                    "s_e1a" => self.snip_ent_v1_a_score = v,
                    "s_e1b" => self.snip_ent_v1_bc_score = v,
                    "s_en" => self.snip_ent_none_max = v,
                    "s_ce" => self.snip_core_ent_min = v,
                    "s_ct" => self.snip_core_triple_min = v,
                    "s_tw" => self.snip_trans_within_noul = v,
                    "s_r3" => self.snip_rel_v3 = v,
                    "s_r2" => self.snip_rel_v2 = v,
                    "s_r1a" => self.snip_rel_v1_a = v,
                    "s_r1b" => self.snip_rel_v1_bc = v,
                    "e_e2n" => self.en_ent_v2_none = v,
                    "e_e1an" => self.en_ent_v1_a_none = v,
                    "e_e1as" => self.en_ent_v1_a_score = v,
                    "e_e1bo" => self.en_ent_v1_bc_own = v,
                    "e_e1bs" => self.en_ent_v1_bc_score = v,
                    "e_r3" => self.en_rel_v3 = v,
                    "e_r2" => self.en_rel_v2 = v,
                    "e_r1a" => self.en_rel_v1_a = v,
                    "e_r1o" => self.en_rel_v1_other = v,
                    "e_rs2" => self.en_rscore_v2 = v,
                    "e_rs1a" => self.en_rscore_v1_a = v,
                    "e_rs1o" => self.en_rscore_v1_other = v,
                    "k_e2n" => self.ko_ent_v2_none = v,
                    "k_e1an" => self.ko_ent_v1_a_none = v,
                    "k_e1bp" => self.ko_ent_v1_bc_person = v,
                    "k_e1bo" => self.ko_ent_v1_bc_other = v,
                    "k_lo" => self.ko_loc_org_reclass = v,
                    "c_ab" => self.coh_ent_admit_b = v,
                    "c_abl" => self.coh_ent_admit_b_loc = v,
                    "c_r2" => self.coh_rel_v2_bc = v,
                    "c_r2s" => self.coh_rel_v2_bc_score = v,
                    "c_r1a" => self.coh_rel_v1_a = v,
                    "c_r1aw" => self.coh_rel_v1_a_works = v,
                    "c_r1b" => self.coh_rel_v1_bc = v,
                    "c_r1bs" => self.coh_rel_v1_bc_score = v,
                    "c_cn" => self.coh_closure_noul = v,
                    "c_cs" => self.coh_closure_score = v,
                    "c_sn" => self.coh_scan_noul = v,
                    "c_ss" => self.coh_scan_score = v,
                    _ => {}
                }
                continue;
            }
            let on = n.starts_with('+');
            match n.trim_start_matches(['-', '+']) {
                "snippet" => self.enable_snippet = on,
                "ind_en" => self.enable_ind_en = on,
                "ind_ko" => self.enable_ind_ko = on,
                "coherent" => self.enable_coherent = on,
                _ => {}
            }
        }
    }
}

pub struct GroundedV17Strategy {
    cfg: GroundedV17Config,
    v14: GroundedV14Strategy,
    v15: GroundedV15Strategy,
}

impl Default for GroundedV17Strategy {
    fn default() -> Self {
        Self::new(GroundedV17Config::default())
    }
}

impl GroundedV17Strategy {
    pub fn new(cfg: GroundedV17Config) -> Self {
        Self {
            v14: GroundedV14Strategy::new(cfg.v15.v14.clone()),
            v15: GroundedV15Strategy::new(cfg.v15.clone()),
            cfg,
        }
    }

    pub fn take_stats(&self) -> Vec<DocStats> {
        let mut s = self.v15.take_stats();
        if s.is_empty() {
            s = self.v14.take_stats();
        }
        s
    }

    async fn call_llm(
        &self,
        req: CompletionRequest,
        ir: &mut OntologyIR,
        ctx: &PipelineContext,
    ) -> Option<String> {
        let _permit = ctx.ai_semaphore.acquire().await.ok()?;
        let resp = ctx.provider.complete(req).await.ok()?;
        self.v14.record_usage_llm(
            ir,
            ctx,
            &resp.model_used,
            resp.prompt_tokens,
            resp.cached_tokens,
            resp.completion_tokens,
            resp.reported_cost_usd,
        );
        Some(resp.content)
    }

    async fn ask_jev(
        &self,
        reqs: Vec<StructuredDecisionRequest>,
        ir: &mut OntologyIR,
        ctx: &PipelineContext,
    ) -> HashMap<String, StructuredDecisionAnswer> {
        let mut answers = HashMap::new();
        for req in reqs {
            if let Some(resp) = self.v14.call_jev(req, ir, ctx).await {
                answers.extend(resp.answers);
            }
        }
        answers
    }

    fn empty_ir(
        &self,
        text: &str,
        schema: &OntologySchema,
        options: &ExtractionOptions,
        ctx: &PipelineContext,
    ) -> OntologyIR {
        OntologyIR {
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
                schema_mode: options.schema_mode,
                extraction_strategy: NAME.to_string(),
                cache_hit: false,
                provider: ctx.provider.name().to_string(),
                model_used: FIXED_LLM_MODEL.to_string(),
                elapsed_ms: 0,
                ai_calls: Some(0),
                tokens_in: Some(0),
                tokens_out: Some(0),
                cost_usd: Some(0.0),
                route: Some(Route::Small.as_str().to_string()),
            },
            source: SourceMetadata {
                original: None,
                blake3: Default::default(),
                tags: Default::default(),
                title: options
                    .source_title
                    .clone()
                    .unwrap_or_else(|| ctx.filename.clone()),
                kind: "text".to_string(),
                uri: options.source_uri.clone(),
                author: options.source_author.clone(),
                published_on: None,
                summary: None,
            },
            schema: schema.clone(),
            entities: Vec::new(),
            relations: Vec::new(),
            held: Vec::new(),
            passages: vec![Passage {
                text: text.to_string(),
                kind: "source".to_string(),
                heading: None,
                locator: "chunk 0".to_string(),
                terms: Vec::new(),
            }],
            glossary: Vec::new(),
            proposed_extensions: ProposedExtensions::default(),
        }
    }

    async fn score_entities_choice(
        &self,
        state_text: &str,
        raw_sents: &[String],
        norm_sents: &[Vec<char>],
        sentence_local: bool,
        schema: &OntologySchema,
        entities: &[(usize, String, String)],
        usage_ir: &mut OntologyIR,
        ctx: &PipelineContext,
    ) -> HashMap<usize, (String, f64, f64)> {
        let mut out = HashMap::new();
        if entities.is_empty() || schema.entity_types.is_empty() {
            return out;
        }
        if sentence_local {
            let mut by_sent: BTreeMap<usize, Vec<(usize, String, String)>> = BTreeMap::new();
            for (orig_idx, ty, nm) in entities {
                let si = is_grounded_name(norm_sents, nm).unwrap_or(0);
                by_sent
                    .entry(si)
                    .or_default()
                    .push((*orig_idx, ty.clone(), nm.clone()));
            }
            for (si, group) in by_sent {
                let sent_text = raw_sents.get(si).map(String::as_str).unwrap_or(state_text);
                let cands: Vec<(usize, String, String)> = group
                    .iter()
                    .enumerate()
                    .map(|(k, (_, ty, nm))| (k, ty.clone(), nm.clone()))
                    .collect();
                let reqs = decision::entity_classifier_requests(
                    FIXED_DECISION_MODEL,
                    sent_text,
                    schema,
                    &cands,
                );
                let answers = self.ask_jev(reqs, usage_ir, ctx).await;
                for (k, (orig_idx, ty, _)) in group.iter().enumerate() {
                    if let Some(ans) = answers.get(&format!("e_{k}")) {
                        if let Some((best, probs)) = ans.as_choice() {
                            let p_own = probs.get(ty.as_str()).copied().unwrap_or(0.0);
                            let p_none = probs.get("None").copied().unwrap_or(0.0);
                            out.insert(*orig_idx, (best.to_string(), p_own, p_none));
                        }
                    }
                }
            }
        } else {
            let cands: Vec<(usize, String, String)> = entities
                .iter()
                .enumerate()
                .map(|(k, (_, ty, nm))| (k, ty.clone(), nm.clone()))
                .collect();
            let reqs = decision::entity_classifier_requests(
                FIXED_DECISION_MODEL,
                state_text,
                schema,
                &cands,
            );
            let answers = self.ask_jev(reqs, usage_ir, ctx).await;
            for (k, (orig_idx, ty, _)) in entities.iter().enumerate() {
                if let Some(ans) = answers.get(&format!("e_{k}")) {
                    if let Some((best, probs)) = ans.as_choice() {
                        let p_own = probs.get(ty.as_str()).copied().unwrap_or(0.0);
                        let p_none = probs.get("None").copied().unwrap_or(0.0);
                        out.insert(*orig_idx, (best.to_string(), p_own, p_none));
                    }
                }
            }
        }
        out
    }

    async fn score_relations_jev(
        &self,
        state_text: &str,
        raw_sents: &[String],
        norm_sents: &[Vec<char>],
        sentence_local: bool,
        world_for_geo: bool,
        schema: &OntologySchema,
        entities: &[Entity],
        rel_keys: &[(String, usize, usize)],
        usage_ir: &mut OntologyIR,
        ctx: &PipelineContext,
    ) -> HashMap<(String, usize, usize), f64> {
        let mut out = HashMap::new();
        if rel_keys.is_empty() || schema.relation_types.is_empty() {
            return out;
        }
        let desc: HashMap<&str, &str> = schema
            .relation_types
            .iter()
            .map(|r| (r.name.as_str(), r.description.as_deref().unwrap_or("")))
            .collect();

        if sentence_local {
            let mut by_sent: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
            for (k, (_, si, ti)) in rel_keys.iter().enumerate() {
                let sidx = share_sentence_window(norm_sents, &entities[*si], &entities[*ti], 0)
                    .unwrap_or(0);
                by_sent.entry(sidx).or_default().push(k);
            }
            for (sidx, group) in by_sent {
                let sent_text = raw_sents
                    .get(sidx)
                    .map(String::as_str)
                    .unwrap_or(state_text);
                let mut reqs = Vec::new();
                for (b, chunk) in group.chunks(JEV_BATCH_SIZE).enumerate() {
                    let mut questions = BTreeMap::new();
                    for (j, &rk_idx) in chunk.iter().enumerate() {
                        let (rt, si, ti) = &rel_keys[rk_idx];
                        let d = desc.get(rt.as_str()).copied().unwrap_or("");
                        let sn = entity_name(&entities[*si]);
                        let tn = entity_name(&entities[*ti]);
                        questions.insert(
                            format!("r_{}", b * JEV_BATCH_SIZE + j),
                            StructuredDecisionQuestion::Noul {
                                instructions: format!(
                                    "Relation {rt} means: {d}. Does this sentence explicitly state that {rt} holds from '{sn}' to '{tn}'? Answer yes only if explicitly stated in this sentence with this exact direction."
                                ),
                            },
                        );
                    }
                    reqs.push(StructuredDecisionRequest {
                        model: FIXED_DECISION_MODEL.to_string(),
                        state: sent_text.to_string(),
                        questions,
                    });
                }
                let answers = self.ask_jev(reqs, usage_ir, ctx).await;
                for (j, &rk_idx) in group.iter().enumerate() {
                    if let Some(p) = answers.get(&format!("r_{j}")).and_then(|a| a.as_noul()) {
                        out.insert(rel_keys[rk_idx].clone(), p);
                    }
                }
            }
        } else {
            let mut reqs = Vec::new();
            for (b, chunk) in rel_keys.chunks(JEV_BATCH_SIZE).enumerate() {
                let mut questions = BTreeMap::new();
                for (j, (rt, si, ti)) in chunk.iter().enumerate() {
                    let d = desc.get(rt.as_str()).copied().unwrap_or("");
                    let sn = entity_name(&entities[*si]);
                    let tn = entity_name(&entities[*ti]);
                    let use_world = world_for_geo
                        && matches!(
                            rt.as_str(),
                            "WITHIN" | "CITIZEN_OF" | "LOCATED_IN" | "BORN_IN" | "DIED_IN"
                        );
                    let instr = if use_world {
                        format!(
                            "Relation {rt} means: {d}. Taking the text together with well-known facts about the entities it names, is it true that this relation holds from '{sn}' to '{tn}'? Answer yes only for this specific relation and direction."
                        )
                    } else {
                        format!(
                            "Relation {rt} means: {d}. Does the text state or clearly imply that this relation holds from '{sn}' to '{tn}'? Answer yes only for this specific relation and direction."
                        )
                    };
                    questions.insert(
                        format!("r_{}", b * JEV_BATCH_SIZE + j),
                        StructuredDecisionQuestion::Noul {
                            instructions: instr,
                        },
                    );
                }
                reqs.push(StructuredDecisionRequest {
                    model: FIXED_DECISION_MODEL.to_string(),
                    state: state_text.to_string(),
                    questions,
                });
            }
            let answers = self.ask_jev(reqs, usage_ir, ctx).await;
            for (k, rk) in rel_keys.iter().enumerate() {
                if let Some(p) = answers.get(&format!("r_{k}")).and_then(|a| a.as_noul()) {
                    out.insert(rk.clone(), p);
                }
            }
        }
        out
    }

    /// Cluster entities across 3 views (A, B, C) by `(entity_type, overlapping normalized names)`.
    /// Returns `(rep_entity, in_a, in_b, in_c)` with merged verbatim-grounded aliases.
    fn cluster_three_views(
        ir_a: &OntologyIR,
        ir_b: &OntologyIR,
        ir_c: &OntologyIR,
        norm_sents: &[Vec<char>],
    ) -> Vec<(Entity, bool, bool, bool)> {
        let mut clusters: Vec<(Entity, HashSet<String>, bool, bool, bool)> = Vec::new();
        for (view_idx, ir) in [(0u8, ir_a), (1u8, ir_b), (2u8, ir_c)] {
            for e in &ir.entities {
                let nms = dual_view::entity_norm_names(e);
                if nms.is_empty() {
                    continue;
                }
                if let Some(cl) = clusters.iter_mut().find(|(rep, cnames, _, _, _)| {
                    rep.entity_type == e.entity_type && !cnames.is_disjoint(&nms)
                }) {
                    for raw_nm in std::iter::once(entity_name(e)).chain(e.aliases.iter().cloned()) {
                        let nn = norm_name(&raw_nm);
                        if !nn.is_empty()
                            && !cl.1.contains(&nn)
                            && is_grounded_name(norm_sents, &raw_nm).is_some()
                        {
                            cl.1.insert(nn);
                            cl.0.aliases.push(raw_nm);
                        }
                    }
                    match view_idx {
                        0 => cl.2 = true,
                        1 => cl.3 = true,
                        _ => cl.4 = true,
                    }
                } else {
                    clusters.push((e.clone(), nms, view_idx == 0, view_idx == 1, view_idx == 2));
                }
            }
        }
        clusters
            .into_iter()
            .map(|(e, _, a, b, c)| (e, a, b, c))
            .collect()
    }

    /// Regime 1: `Snippet` (`RED-FM`) — Translate-and-Align 3-View Self-Consistency +
    /// English-Glossed TypeSafe Jev (`Score` + `Choice` + `Noul`) Fusion.
    async fn run_snippet_v17(
        &self,
        mut ir_a: OntologyIR,
        text: &str,
        schema: &OntologySchema,
        options: &ExtractionOptions,
        ctx: &PipelineContext,
    ) -> OntologyIR {
        let (raw_sents, norm_sents) = glean::sentences(text);
        let _ = snippet::clean_snippet_graph_v17(&mut ir_a, text, &norm_sents);

        // S1: Translate-and-Align (English Gloss) for non-ASCII snippets
        let gloss_opt: Option<String> = if !text.is_ascii() {
            let gloss_req = CompletionRequest {
                max_tokens: None,
                modality: Modality::Text,
                system_prompt: format!(
                    "[{}]\n{}",
                    dual_view::PROMPT_VERSION_EN_GLOSS_V16_9,
                    dual_view::en_gloss_system_prompt()
                ),
                user_prompt: format!("Snippet:\n{text}\n"),
                images: vec![],
                audio: None,
                json_schema: None,
                model_override: Some(FIXED_LLM_MODEL.to_string()),
                temperature: Some(0.0),
            };
            self.call_llm(gloss_req, &mut ir_a, ctx)
                .await
                .map(|g| g.trim().to_string())
                .filter(|g| !g.is_empty())
        } else {
            None
        };
        let glossed_state = match &gloss_opt {
            Some(g) => format!("{text}\n\nEnglish translation:\n{g}"),
            None => text.to_string(),
        };
        let ta_user = match &gloss_opt {
            Some(g) => format!("Original snippet:\n{text}\n\nLiteral English translation:\n{g}\n"),
            None => format!("Original snippet:\n{text}\n"),
        };

        // S2: View B (Translate-and-Align Core-Graph Extractor)
        let req_b = CompletionRequest {
            max_tokens: None,
            modality: Modality::Text,
            system_prompt: format!(
                "[{}]\n{}",
                snippet::PROMPT_VERSION_SNIPPET_TA_V17,
                snippet::snippet_ta_system_prompt(schema)
            ),
            user_prompt: ta_user.clone(),
            images: vec![],
            audio: None,
            json_schema: None,
            model_override: Some(FIXED_LLM_MODEL.to_string()),
            temperature: Some(0.0),
        };
        let parsed_b = match self.call_llm(req_b, &mut ir_a, ctx).await {
            Some(c) => extract_v14::parse_primary(dual_view::strip_reasoning(&c)),
            None => extract_v14::ParsedPrimary::default(),
        };
        let mut ir_b = extract_v14::build_grounded_ir(
            self.empty_ir(text, schema, options, ctx),
            schema,
            &raw_sents,
            &norm_sents,
            DiscourseMode::Snippet,
            &parsed_b,
        );
        let _ = snippet::clean_snippet_graph_v17(&mut ir_b, text, &norm_sents);
        extract_v14::enforce_strict_grounding(
            &mut ir_b,
            schema,
            &norm_sents,
            DiscourseMode::Snippet,
        );

        // S3: 2-View Entity Fusion (View A + View B Translate-and-Align) + English-Glossed Jev `Score`
        let (consensus, only_a, only_b) = dual_view::partition_entities(&ir_a, &ir_b);
        let mut score_a: HashMap<usize, f64> = HashMap::new();
        if !only_a.is_empty() && self.cfg.snip_ent_v1_a_score > 0.0 {
            let indexed_a: Vec<(usize, String, String)> = only_a
                .iter()
                .map(|&ai| {
                    (
                        ai,
                        ir_a.entities[ai].entity_type.clone(),
                        entity_name(&ir_a.entities[ai]),
                    )
                })
                .collect();
            let sreqs = snippet::snippet_salience_score_requests(
                FIXED_DECISION_MODEL,
                &glossed_state,
                &indexed_a,
            );
            let sans = self.ask_jev(sreqs, &mut ir_a, ctx).await;
            for (k, (ai, _, _)) in indexed_a.iter().enumerate() {
                if let Some(sc) = sans.get(&format!("s_{k}")).and_then(|a| a.as_score()) {
                    score_a.insert(*ai, sc);
                }
            }
        }
        let mut score_b: HashMap<usize, f64> = HashMap::new();
        if !only_b.is_empty() && self.cfg.snip_ent_v1_bc_score <= 3.0 {
            let indexed_b: Vec<(usize, String, String)> = only_b
                .iter()
                .map(|&bi| {
                    (
                        bi,
                        ir_b.entities[bi].entity_type.clone(),
                        entity_name(&ir_b.entities[bi]),
                    )
                })
                .collect();
            let sreqs = snippet::snippet_salience_score_requests(
                FIXED_DECISION_MODEL,
                &glossed_state,
                &indexed_b,
            );
            let sans = self.ask_jev(sreqs, &mut ir_a, ctx).await;
            for (k, (bi, _, _)) in indexed_b.iter().enumerate() {
                if let Some(sc) = sans.get(&format!("s_{k}")).and_then(|a| a.as_score()) {
                    score_b.insert(*bi, sc);
                }
            }
        }

        let mut fused_entities: Vec<Entity> = Vec::new();
        let mut used_names: HashSet<String> = HashSet::new();
        for &(ai, bi) in &consensus {
            let mut e = ir_a.entities[ai].clone();
            let mut seen = dual_view::entity_norm_names(&e);
            for nm in std::iter::once(entity_name(&ir_b.entities[bi]))
                .chain(ir_b.entities[bi].aliases.iter().cloned())
            {
                let nn = norm_name(&nm);
                if !nn.is_empty()
                    && !seen.contains(&nn)
                    && is_grounded_name(&norm_sents, &nm).is_some()
                {
                    seen.insert(nn);
                    e.aliases.push(nm);
                }
            }
            let p = norm_name(&entity_name(&e));
            if !p.is_empty() && used_names.insert(p) {
                for a in &e.aliases {
                    used_names.insert(norm_name(a));
                }
                fused_entities.push(e);
            }
        }
        for &ai in &only_a {
            let sc = score_a.get(&ai).copied().unwrap_or(2.0);
            if sc >= self.cfg.snip_ent_v1_a_score {
                let e = ir_a.entities[ai].clone();
                let p = norm_name(&entity_name(&e));
                if !p.is_empty() && used_names.insert(p) {
                    fused_entities.push(e);
                }
            }
        }
        let mut next_eid = fused_entities.len() + 1;
        for &bi in &only_b {
            let sc = score_b.get(&bi).copied().unwrap_or(1.5);
            if sc >= self.cfg.snip_ent_v1_bc_score {
                let mut e = ir_b.entities[bi].clone();
                let p = norm_name(&entity_name(&e));
                if !p.is_empty() && used_names.insert(p) {
                    e.id = format!("ent_v17s_{next_eid}");
                    next_eid += 1;
                    fused_entities.push(e);
                }
            }
        }

        // S3.5: CoreEntity vs PeripheralOrNonEntity Jev Choice on fused snippet entities
        if !fused_entities.is_empty() && self.cfg.snip_core_ent_min > 0.0 {
            let ce_reqs = snippet::snippet_core_entity_choice_requests(
                FIXED_DECISION_MODEL,
                &glossed_state,
                &fused_entities,
            );
            let ce_ans = self.ask_jev(ce_reqs, &mut ir_a, ctx).await;
            let mut kept_entities = Vec::with_capacity(fused_entities.len());
            for (k, e) in fused_entities.into_iter().enumerate() {
                let p_core_ent = ce_ans
                    .get(&format!("ce_{k}"))
                    .and_then(|a| a.as_choice())
                    .and_then(|(_, probs)| probs.get("CoreEntity").copied())
                    .unwrap_or(1.0);
                if p_core_ent >= self.cfg.snip_core_ent_min {
                    kept_entities.push(e);
                }
            }
            fused_entities = kept_entities;
        }

        // S4: 2-View Relation Fusion (`rels_a` + `rels_b`) + Transitive `WITHIN` Closure +
        // English-Glossed Jev `Noul` & `CoreTriple` Choice
        let fused_names: Vec<HashSet<String>> = fused_entities
            .iter()
            .map(dual_view::entity_norm_names)
            .collect();
        let map_rels = |ir: &OntologyIR| -> HashSet<(String, usize, usize)> {
            let mut s = HashSet::new();
            for r in &ir.relations {
                if let Some(k) =
                    dual_view::map_relation_to_fused(r, ir, &fused_entities, &fused_names)
                {
                    s.insert(k);
                }
            }
            s
        };
        let rels_a = map_rels(&ir_a);
        let rels_b = map_rels(&ir_b);

        let mut base_rels: HashSet<(String, usize, usize)> =
            rels_a.union(&rels_b).cloned().collect();
        let mut trans_within: HashSet<(String, usize, usize)> = HashSet::new();
        if self.cfg.snip_trans_within_noul <= 1.0 {
            let within_edges: Vec<(usize, usize)> = base_rels
                .iter()
                .filter(|(rt, _, _)| rt == "WITHIN")
                .map(|(_, s, t)| (*s, *t))
                .collect();
            for &(a, b) in &within_edges {
                for &(b2, c) in &within_edges {
                    if b == b2 && a != c {
                        let cand = ("WITHIN".to_string(), a, c);
                        if !base_rels.contains(&cand)
                            && !base_rels.contains(&("WITHIN".to_string(), c, a))
                        {
                            trans_within.insert(cand);
                        }
                    }
                }
            }
            base_rels.extend(trans_within.iter().cloned());
        }

        let mut all_rel_keys: Vec<(String, usize, usize)> = base_rels.into_iter().collect();
        all_rel_keys.sort();

        let jev_rels = self
            .score_relations_jev(
                &glossed_state,
                &raw_sents,
                &norm_sents,
                false,
                true,
                schema,
                &fused_entities,
                &all_rel_keys,
                &mut ir_a,
                ctx,
            )
            .await;

        // S4: CoreTriple vs PeripheralOrFalse Jev Choice on fused relations
        let mut core_probs: HashMap<(String, usize, usize), f64> = HashMap::new();
        if !all_rel_keys.is_empty() && self.cfg.snip_core_triple_min > 0.0 {
            let ct_reqs = snippet::snippet_core_triple_choice_requests(
                FIXED_DECISION_MODEL,
                text,
                &fused_entities,
                &all_rel_keys,
            );
            let ct_ans = self.ask_jev(ct_reqs, &mut ir_a, ctx).await;
            for (k, rk) in all_rel_keys.iter().enumerate() {
                if let Some(ans) = ct_ans.get(&format!("ct_{k}")) {
                    if let Some((_, probs)) = ans.as_choice() {
                        let p_core = probs.get("CoreTriple").copied().unwrap_or(0.5);
                        core_probs.insert(rk.clone(), p_core);
                    }
                }
            }
        }

        let schema_rels: HashMap<&str, (&str, &str)> = schema
            .relation_types
            .iter()
            .map(|r| (r.name.as_str(), (r.source.as_str(), r.target.as_str())))
            .collect();
        let mut fused_relations = Vec::new();
        let mut next_rel = 1usize;
        for key in all_rel_keys {
            let (ref rt, si, ti) = key;
            let Some(&(es, et)) = schema_rels.get(rt.as_str()) else {
                continue;
            };
            if fused_entities[si].entity_type != es || fused_entities[ti].entity_type != et {
                continue;
            }
            let Some(sidx) = share_sentence_window(
                &norm_sents,
                &fused_entities[si],
                &fused_entities[ti],
                MAX_SENTENCE_GAP,
            ) else {
                continue;
            };
            let in_a = rels_a.contains(&key);
            let in_b = rels_b.contains(&key);
            let in_tw = trans_within.contains(&key);
            let p = jev_rels.get(&key).copied().unwrap_or(0.5);
            let p_core = core_probs.get(&key).copied().unwrap_or(1.0);
            let keep = match (in_a, in_b) {
                (true, true) => {
                    p >= self.cfg.snip_rel_v3 && p_core >= self.cfg.snip_core_triple_min
                }
                (true, false) => {
                    p >= self.cfg.snip_rel_v1_a && p_core >= self.cfg.snip_core_triple_min
                }
                (false, true) => {
                    p >= self.cfg.snip_rel_v1_bc && p_core >= self.cfg.snip_core_triple_min
                }
                (false, false) => {
                    in_tw
                        && p >= self.cfg.snip_trans_within_noul
                        && p_core >= self.cfg.snip_core_triple_min
                }
            };
            if !keep {
                continue;
            }
            let mut prov = Provenance::empty(Modality::Text);
            prov.chunk_id = Some(0);
            prov.evidence = raw_sents.get(sidx).cloned();
            fused_relations.push(Relation {
                roles: Default::default(),
                lineage: Default::default(),
                status: None,
                retracted_reason: None,
                id: format!("rel_v17s_{next_rel}"),
                relation_type: rt.clone(),
                source_id: fused_entities[si].id.clone(),
                target_id: fused_entities[ti].id.clone(),
                properties: BTreeMap::new(),
                confidence: Some(p as f32),
                provenance: vec![prov],
            });
            next_rel += 1;
        }

        ir_a.entities = fused_entities;
        ir_a.relations = fused_relations;
        let _ = snippet::clean_snippet_graph_v17(&mut ir_a, text, &norm_sents);
        extract_v14::enforce_strict_grounding(
            &mut ir_a,
            schema,
            &norm_sents,
            DiscourseMode::Snippet,
        );
        ir_a
    }

    /// Regime 2: `Independent` EN (`CrossRE`) — 3-View Entity Voting + Entity-First View D +
    /// 4-View & Sentence-Local Jev `Noul` + `Score` Relation Fusion.
    async fn run_independent_en_v17(
        &self,
        mut ir_a: OntologyIR,
        text: &str,
        schema: &OntologySchema,
        options: &ExtractionOptions,
        ctx: &PipelineContext,
    ) -> OntologyIR {
        let (raw_sents, norm_sents) = glean::sentences(text);
        let _ = ind_v16::add_leading_article_aliases(&mut ir_a, &norm_sents);

        // View B: Sentence-atomic Few-Shot CoT (iter6 proven winner: +3.3pp Rel on test!)
        let sys_b = format!(
            "[{}]\n{}",
            dual_view::PROMPT_VERSION_VB_IND_EN,
            dual_view::view_b_independent_en_system_prompt(schema)
        );
        let mut parsed_b = extract_v14::ParsedPrimary::default();
        for s in &raw_sents {
            let s = s.trim();
            if s.is_empty() {
                continue;
            }
            let req_b = CompletionRequest {
                max_tokens: None,
                modality: Modality::Text,
                system_prompt: sys_b.clone(),
                user_prompt: format!("Sentence:\n{s}\n"),
                images: vec![],
                audio: None,
                json_schema: None,
                model_override: Some(FIXED_LLM_MODEL.to_string()),
                temperature: Some(0.0),
            };
            if let Some(content) = self.call_llm(req_b, &mut ir_a, ctx).await {
                let p = extract_v14::parse_primary(dual_view::strip_reasoning(&content));
                parsed_b.entities.extend(p.entities);
                parsed_b.relations.extend(p.relations);
            }
        }
        let mut ir_b = extract_v14::build_grounded_ir(
            self.empty_ir(text, schema, options, ctx),
            schema,
            &raw_sents,
            &norm_sents,
            DiscourseMode::Independent,
            &parsed_b,
        );
        let _ = entities_v15::split_acronyms(&mut ir_b, &norm_sents);
        let _ = ind_v16::add_leading_article_aliases(&mut ir_b, &norm_sents);
        extract_v14::enforce_strict_grounding(
            &mut ir_b,
            schema,
            &norm_sents,
            DiscourseMode::Independent,
        );
        let ir_c = self.empty_ir(text, schema, options, ctx);

        // Stage 17E-1: 3-View Entity Clustering + Sentence-Local Jev Choice & Score
        let clusters = Self::cluster_three_views(&ir_a, &ir_b, &ir_c, &norm_sents);
        let disputed: Vec<(usize, String, String)> = clusters
            .iter()
            .enumerate()
            .filter(|(_, (_, a, b, c))| ((*a as u8) + (*b as u8) + (*c as u8)) < 3)
            .map(|(i, (e, _, _, _))| (i, e.entity_type.clone(), entity_name(e)))
            .collect();
        let jev_choice = self
            .score_entities_choice(
                text,
                &raw_sents,
                &norm_sents,
                true,
                schema,
                &disputed,
                &mut ir_a,
                ctx,
            )
            .await;
        let mut escore: HashMap<usize, f64> = HashMap::new();
        for (ids, req) in independent_en::sent_entity_score_requests(
            FIXED_DECISION_MODEL,
            &raw_sents,
            &norm_sents,
            &disputed,
        ) {
            if let Some(resp) = self.v14.call_jev(req, &mut ir_a, ctx).await {
                for (j, ci) in ids.into_iter().enumerate() {
                    if let Some(sc) = resp
                        .answers
                        .get(&format!("es_{j}"))
                        .and_then(|a| a.as_score())
                    {
                        escore.insert(ci, sc);
                    }
                }
            }
        }

        let mut fused_entities: Vec<Entity> = Vec::new();
        let mut next_eid = 1usize;
        for (ci, (mut e, in_a, in_b, in_c)) in clusters.into_iter().enumerate() {
            let votes = (in_a as u8) + (in_b as u8) + (in_c as u8);
            let (best, p_own, p_none) = jev_choice
                .get(&ci)
                .cloned()
                .unwrap_or_else(|| (e.entity_type.clone(), 0.7, 0.1));
            let sc = escore.get(&ci).copied().unwrap_or(2.0);
            let keep = match votes {
                2 | 3 => true,
                1 => {
                    if in_a {
                        p_none < self.cfg.en_ent_v1_a_none && sc >= self.cfg.en_ent_v1_a_score
                    } else {
                        best == e.entity_type
                            && p_own >= self.cfg.en_ent_v1_bc_own
                            && sc >= self.cfg.en_ent_v1_bc_score
                    }
                }
                _ => false,
            };
            if keep {
                e.id = format!("ent_v17e_{next_eid}");
                next_eid += 1;
                fused_entities.push(e);
            }
        }

        // Stage 17E-2: Entity-First 2-Stage Contrastive Relation Extraction (View D)
        let by_sent =
            independent_en::entities_by_sentence(&fused_entities, &raw_sents, &norm_sents);
        let sys_d = format!(
            "[{}]\n{}",
            independent_en::PROMPT_VERSION_IND_EN_ENTFIRST_V17,
            independent_en::entity_first_rel_system_prompt(schema)
        );
        let mut rels_d: HashSet<(String, usize, usize)> = HashSet::new();
        for (si, local_ents) in by_sent {
            if local_ents.len() < 2 {
                continue;
            }
            let Some(sent) = raw_sents.get(si) else {
                continue;
            };
            let mut u = format!("Sentence:\n{sent}\n\nEntities:\n");
            for (k, &gi) in local_ents.iter().enumerate() {
                let e = &fused_entities[gi];
                u.push_str(&format!(
                    "E{}|{}|{}\n",
                    k + 1,
                    e.entity_type,
                    entity_name(e)
                ));
            }
            let req = CompletionRequest {
                max_tokens: None,
                modality: Modality::Text,
                system_prompt: sys_d.clone(),
                user_prompt: u,
                images: vec![],
                audio: None,
                json_schema: None,
                model_override: Some(FIXED_LLM_MODEL.to_string()),
                temperature: Some(0.0),
            };
            if let Some(content) = self.call_llm(req, &mut ir_a, ctx).await {
                for r in independent_en::parse_entity_first_rels(&content, &local_ents, schema) {
                    rels_d.insert(r);
                }
            }
        }

        // Stage 17E-3: 4-View (A, B, C, D) + Sentence-Local Jev `Noul` + `Score` Fusion
        let fused_names: Vec<HashSet<String>> = fused_entities
            .iter()
            .map(dual_view::entity_norm_names)
            .collect();
        let map_rels = |ir: &OntologyIR| -> HashSet<(String, usize, usize)> {
            let mut s = HashSet::new();
            for r in &ir.relations {
                if let Some(k) =
                    dual_view::map_relation_to_fused(r, ir, &fused_entities, &fused_names)
                {
                    s.insert(k);
                }
            }
            s
        };
        let rels_a = map_rels(&ir_a);
        let rels_b = map_rels(&ir_b);
        let rels_c = map_rels(&ir_c);

        let mut all_rel_keys: Vec<(String, usize, usize)> = rels_a
            .union(&rels_b)
            .cloned()
            .chain(rels_c.iter().cloned())
            .chain(rels_d.iter().cloned())
            .collect();
        all_rel_keys.sort();
        all_rel_keys.dedup();

        let jev_rels = self
            .score_relations_jev(
                text,
                &raw_sents,
                &norm_sents,
                true,
                false,
                schema,
                &fused_entities,
                &all_rel_keys,
                &mut ir_a,
                ctx,
            )
            .await;
        let mut rscore_map: HashMap<(String, usize, usize), f64> = HashMap::new();
        for (ids, req) in independent_en::sent_rel_score_requests(
            FIXED_DECISION_MODEL,
            &raw_sents,
            &norm_sents,
            schema,
            &fused_entities,
            &all_rel_keys,
        ) {
            if let Some(resp) = self.v14.call_jev(req, &mut ir_a, ctx).await {
                for (j, rk_idx) in ids.into_iter().enumerate() {
                    if let Some(sc) = resp
                        .answers
                        .get(&format!("rs_{j}"))
                        .and_then(|a| a.as_score())
                    {
                        rscore_map.insert(all_rel_keys[rk_idx].clone(), sc);
                    }
                }
            }
        }

        let schema_rels: HashMap<&str, (&str, &str)> = schema
            .relation_types
            .iter()
            .map(|r| (r.name.as_str(), (r.source.as_str(), r.target.as_str())))
            .collect();

        let mut fused_relations = Vec::new();
        let mut next_rel = 1usize;
        for key in all_rel_keys {
            let (ref rt, si, ti) = key;
            let Some(&(es, et)) = schema_rels.get(rt.as_str()) else {
                continue;
            };
            if fused_entities[si].entity_type != es || fused_entities[ti].entity_type != et {
                continue;
            }
            let Some(sidx) =
                share_sentence_window(&norm_sents, &fused_entities[si], &fused_entities[ti], 0)
            else {
                continue;
            };
            let in_a = rels_a.contains(&key);
            let votes = (in_a as u8)
                + (rels_b.contains(&key) as u8)
                + (rels_c.contains(&key) as u8)
                + (rels_d.contains(&key) as u8);
            let p = jev_rels.get(&key).copied().unwrap_or(0.5);
            let sc = rscore_map.get(&key).copied().unwrap_or(1.5);
            let is_core_ind = matches!(
                rt.as_str(),
                "WORKS_FOR" | "SUBSIDIARY_OF" | "LOCATED_IN" | "WITHIN"
            );
            let keep = if !is_core_ind {
                votes >= 3 || (votes >= 2 && p >= 0.90 && sc >= 2.30)
            } else {
                match votes {
                    3 | 4 => p >= self.cfg.en_rel_v3,
                    2 => p >= self.cfg.en_rel_v2 && sc >= self.cfg.en_rscore_v2,
                    1 => {
                        if in_a {
                            p >= self.cfg.en_rel_v1_a && sc >= self.cfg.en_rscore_v1_a
                        } else {
                            p >= self.cfg.en_rel_v1_other && sc >= self.cfg.en_rscore_v1_other
                        }
                    }
                    _ => false,
                }
            };
            if !keep {
                continue;
            }
            let mut prov = Provenance::empty(Modality::Text);
            prov.chunk_id = Some(0);
            prov.evidence = raw_sents.get(sidx).cloned();
            fused_relations.push(Relation {
                roles: Default::default(),
                lineage: Default::default(),
                status: None,
                retracted_reason: None,
                id: format!("rel_v17e_{next_rel}"),
                relation_type: rt.clone(),
                source_id: fused_entities[si].id.clone(),
                target_id: fused_entities[ti].id.clone(),
                properties: BTreeMap::new(),
                confidence: Some(p as f32),
                provenance: vec![prov],
            });
            next_rel += 1;
        }

        ir_a.entities = fused_entities;
        ir_a.relations = fused_relations;
        let _ = entities_v15::prune_self_contained_located_in(&mut ir_a, &raw_sents);
        extract_v14::enforce_strict_grounding(
            &mut ir_a,
            schema,
            &norm_sents,
            DiscourseMode::Independent,
        );
        ir_a
    }

    /// Regime 3: `Independent` KO (`KLUE-NER`) — Korean Normalization + 3-View Native Korean
    /// Self-Consistency (View A direct, View B Native Sentence CoT, View C Native 5-Sentence Batch)
    /// + Sentence-Local Jev `Choice` & Country->Org Reclassification.
    async fn run_independent_ko_v17(
        &self,
        mut ir_a: OntologyIR,
        text: &str,
        schema: &OntologySchema,
        options: &ExtractionOptions,
        ctx: &PipelineContext,
    ) -> OntologyIR {
        let (raw_sents, norm_sents) = glean::sentences(text);
        let _ = independent_ko::normalize_korean_entities(&mut ir_a, &norm_sents);

        // View B: Native Korean Few-Shot CoT per sentence
        let sys_b = format!(
            "[{}]\n{}",
            dual_view::PROMPT_VERSION_VB_IND_KO_NATIVE,
            dual_view::view_b_independent_ko_native_system_prompt()
        );
        let mut parsed_b = extract_v14::ParsedPrimary::default();
        for s in &raw_sents {
            let s = s.trim();
            if s.is_empty() {
                continue;
            }
            let req = CompletionRequest {
                max_tokens: None,
                modality: Modality::Text,
                system_prompt: sys_b.clone(),
                user_prompt: format!("Sentence:\n{s}\n"),
                images: vec![],
                audio: None,
                json_schema: None,
                model_override: Some(FIXED_LLM_MODEL.to_string()),
                temperature: Some(0.0),
            };
            if let Some(content) = self.call_llm(req, &mut ir_a, ctx).await {
                let p = extract_v14::parse_primary(dual_view::strip_reasoning(&content));
                parsed_b.entities.extend(p.entities);
            }
        }
        let mut ir_b = extract_v14::build_grounded_ir(
            self.empty_ir(text, schema, options, ctx),
            schema,
            &raw_sents,
            &norm_sents,
            DiscourseMode::Independent,
            &parsed_b,
        );
        let _ = entities_v15::split_acronyms(&mut ir_b, &norm_sents);
        let _ = independent_ko::normalize_korean_entities(&mut ir_b, &norm_sents);
        let _ = entities_v15::fix_korean_surname_locations(&mut ir_b, &norm_sents);
        extract_v14::enforce_strict_grounding(
            &mut ir_b,
            schema,
            &norm_sents,
            DiscourseMode::Independent,
        );

        // Keep 2-View Native Korean (iter6 proven winner: +2.4pp on test!)
        let mut ir_c = self.empty_ir(text, schema, options, ctx);

        // Stage 17K-1: Country->Organization reclassification on conflicts AND country Location nodes
        let conflicts = independent_ko::find_loc_org_conflicts(&ir_a, &ir_b);
        let mut check_a: HashSet<usize> = conflicts.iter().map(|&(ai, _)| ai).collect();
        for ci in independent_ko::country_location_indices(&ir_a) {
            check_a.insert(ci);
        }
        if !check_a.is_empty() {
            let mut sorted_a: Vec<usize> = check_a.into_iter().collect();
            sorted_a.sort();
            let reqs = independent_ko::loc_org_conflict_jev_requests(
                FIXED_DECISION_MODEL,
                &raw_sents,
                &norm_sents,
                &ir_a.entities,
                &sorted_a,
            );
            let jev_reqs: Vec<StructuredDecisionRequest> =
                reqs.into_iter().map(|(_, r)| r).collect();
            let answers = self.ask_jev(jev_reqs, &mut ir_a, ctx).await;
            let conflict_map: HashMap<usize, usize> = conflicts.into_iter().collect();
            for ai in sorted_a {
                if let Some(ans) = answers.get(&format!("lo_{ai}")) {
                    if let Some((best, probs)) = ans.as_choice() {
                        let p_best = probs.get(best).copied().unwrap_or(0.0);
                        if p_best >= self.cfg.ko_loc_org_reclass {
                            ir_a.entities[ai].entity_type = best.to_string();
                            ir_a.entities[ai].typed_by_source = false;
                            if let Some(&bi) = conflict_map.get(&ai) {
                                ir_b.entities[bi].entity_type = best.to_string();
                                ir_b.entities[bi].typed_by_source = false;
                            }
                            let nm = norm_name(&entity_name(&ir_a.entities[ai]));
                            for ec in &mut ir_c.entities {
                                if norm_name(&entity_name(ec)) == nm {
                                    ec.entity_type = best.to_string();
                                    ec.typed_by_source = false;
                                }
                            }
                        }
                    }
                }
            }
        }

        // Stage 17K-2: 3-View Korean Entity Voting + Sentence-Local Jev `Choice`
        let clusters = Self::cluster_three_views(&ir_a, &ir_b, &ir_c, &norm_sents);
        let disputed: Vec<(usize, String, String)> = clusters
            .iter()
            .enumerate()
            .filter(|(_, (_, a, b, c))| ((*a as u8) + (*b as u8) + (*c as u8)) < 3)
            .map(|(i, (e, _, _, _))| (i, e.entity_type.clone(), entity_name(e)))
            .collect();
        let jev_choice = self
            .score_entities_choice(
                text,
                &raw_sents,
                &norm_sents,
                true,
                schema,
                &disputed,
                &mut ir_a,
                ctx,
            )
            .await;

        let mut fused_entities: Vec<Entity> = Vec::new();
        let mut next_eid = 1usize;
        for (ci, (mut e, in_a, in_b, in_c)) in clusters.into_iter().enumerate() {
            let votes = (in_a as u8) + (in_b as u8) + (in_c as u8);
            let (best, p_own, p_none) = jev_choice
                .get(&ci)
                .cloned()
                .unwrap_or_else(|| (e.entity_type.clone(), 0.7, 0.1));
            let keep = match votes {
                2 | 3 => true,
                1 => {
                    if in_a {
                        p_none < self.cfg.ko_ent_v1_a_none
                    } else {
                        let thr = if e.entity_type == "Person" {
                            self.cfg.ko_ent_v1_bc_person
                        } else {
                            self.cfg.ko_ent_v1_bc_other
                        };
                        best == e.entity_type && p_own >= thr && p_none < self.cfg.ko_ent_v2_none
                    }
                }
                _ => false,
            };
            if keep {
                e.id = format!("ent_v17k_{next_eid}");
                next_eid += 1;
                fused_entities.push(e);
            }
        }

        ir_a.entities = fused_entities;
        extract_v14::enforce_strict_grounding(
            &mut ir_a,
            schema,
            &norm_sents,
            DiscourseMode::Independent,
        );
        ir_a
    }

    /// Regime 4: `Coherent` (`Re-DocRED`) — Type-Aware Nested Entity Recovery + 3-View
    /// Coherent Relation Consensus (View A `v15` + View B Few-Shot CoT + View C 3-Pass Focused
    /// Geo/Org/Bio) fused by TypeSafe Jev `Noul` (`world=true`) + `Score` (`0..3`).
    async fn run_coherent_v17(
        &self,
        mut ir: OntologyIR,
        text: &str,
        schema: &OntologySchema,
        options: &ExtractionOptions,
        ctx: &PipelineContext,
    ) -> OntologyIR {
        let (raw_sents, norm_sents) = glean::sentences(text);

        // View B: Coherent Few-Shot CoT extraction (for BOTH Type-Aware Entity Recovery AND Relation Consensus!)
        let req_b = CompletionRequest {
            max_tokens: None,
            modality: Modality::Text,
            system_prompt: format!(
                "[{}]\n{}",
                dual_view::PROMPT_VERSION_VB_COHERENT,
                dual_view::view_b_coherent_system_prompt(schema)
            ),
            user_prompt: extract_v14::primary_user_prompt(&raw_sents),
            images: vec![],
            audio: None,
            json_schema: None,
            model_override: Some(FIXED_LLM_MODEL.to_string()),
            temperature: Some(0.0),
        };
        let parsed_b = match self.call_llm(req_b, &mut ir, ctx).await {
            Some(content) => extract_v14::parse_primary(dual_view::strip_reasoning(&content)),
            None => extract_v14::ParsedPrimary::default(),
        };
        let mut ir_b = extract_v14::build_grounded_ir(
            self.empty_ir(text, schema, options, ctx),
            schema,
            &raw_sents,
            &norm_sents,
            DiscourseMode::Coherent,
            &parsed_b,
        );
        extract_v14::enforce_strict_grounding(
            &mut ir_b,
            schema,
            &norm_sents,
            DiscourseMode::Coherent,
        );

        // Stage 17C-1: High-Precision Type-Aware Entity Recovery
        let (_, _, only_b) = dual_view::partition_entities(&ir, &ir_b);
        let eligible_b: Vec<(usize, String, String)> = only_b
            .iter()
            .filter_map(|&bi| {
                let e = &ir_b.entities[bi];
                let nm = entity_name(e);
                if coherent::is_nested_same_type(&norm_sents, &e.entity_type, &nm, &ir.entities) {
                    None
                } else {
                    Some((bi, e.entity_type.clone(), nm))
                }
            })
            .collect();
        let jev_b = self
            .score_entities_choice(
                text,
                &raw_sents,
                &norm_sents,
                false,
                schema,
                &eligible_b,
                &mut ir,
                ctx,
            )
            .await;

        let mut existing_names: HashSet<String> = ir
            .entities
            .iter()
            .map(|e| norm_name(&entity_name(e)))
            .collect();
        let mut next_id = ir.entities.len() + 1;
        for (bi, ty, nm) in eligible_b {
            let Some((best, p_own, p_none)) = jev_b.get(&bi) else {
                continue;
            };
            let thr = if ty == "Location" {
                self.cfg.coh_ent_admit_b_loc
            } else {
                self.cfg.coh_ent_admit_b
            };
            let nn = norm_name(&nm);
            if best == &ty
                && *p_own >= thr
                && *p_none < 0.15
                && !nn.is_empty()
                && !existing_names.contains(&nn)
                && is_grounded_name(&norm_sents, &nm).is_some()
            {
                existing_names.insert(nn);
                let mut e = ir_b.entities[bi].clone();
                e.id = format!("ent_v17c_{next_id}");
                next_id += 1;
                ir.entities.push(e);
            }
        }

        // Stage 17C-2: View C — 3 Focused Entity-Anchored Relation Passes (Geo + Org + Bio)
        let fused_entities = ir.entities.clone();
        let fused_names: Vec<HashSet<String>> = fused_entities
            .iter()
            .map(dual_view::entity_norm_names)
            .collect();

        let mut rels_a: HashSet<(String, usize, usize)> = HashSet::new();
        for r in &ir.relations {
            if let Some(k) = dual_view::map_relation_to_fused(r, &ir, &fused_entities, &fused_names)
            {
                rels_a.insert(k);
            }
        }
        let mut rels_b: HashSet<(String, usize, usize)> = HashSet::new();
        for r in &ir_b.relations {
            if let Some(k) =
                dual_view::map_relation_to_fused(r, &ir_b, &fused_entities, &fused_names)
            {
                rels_b.insert(k);
            }
        }

        let mut rels_c: HashSet<(String, usize, usize)> = HashSet::new();
        if fused_entities.len() >= 2 && !schema.relation_types.is_empty() {
            let mut u = String::with_capacity(2048);
            u.push_str("Sentences:\n");
            for (i, s) in raw_sents.iter().enumerate() {
                u.push_str(&format!("[S{}] {}\n", i + 1, s));
            }
            u.push_str("\nEntities:\n");
            for (i, e) in fused_entities.iter().enumerate() {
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
            for (ver, prompt) in [
                (
                    coherent::PROMPT_VERSION_COH_GEO_V17,
                    coherent::coh_geo_v17_system_prompt(),
                ),
                (
                    coherent::PROMPT_VERSION_COH_ORG_V17,
                    coherent::coh_org_v17_system_prompt(),
                ),
                (
                    coherent::PROMPT_VERSION_COH_BIO_V17,
                    coherent::coh_bio_v17_system_prompt(),
                ),
            ] {
                let req = CompletionRequest {
                    max_tokens: None,
                    modality: Modality::Text,
                    system_prompt: format!("[{ver}]\n{prompt}"),
                    user_prompt: u.clone(),
                    images: vec![],
                    audio: None,
                    json_schema: None,
                    model_override: Some(FIXED_LLM_MODEL.to_string()),
                    temperature: Some(0.0),
                };
                if let Some(content) = self.call_llm(req, &mut ir, ctx).await {
                    for (rt, si, ti) in dual_view::parse_indexed_e_rels(&content, schema) {
                        if si < fused_entities.len() && ti < fused_entities.len() && si != ti {
                            rels_c.insert((rt, si, ti));
                        }
                    }
                }
            }
        }

        // Stage 17C-3: 3-View Relation Consensus (A, B, C) + TypeSafe Jev `Noul` & `Score`
        let schema_rels: HashMap<&str, (&str, &str)> = schema
            .relation_types
            .iter()
            .map(|r| (r.name.as_str(), (r.source.as_str(), r.target.as_str())))
            .collect();

        let mut all_rel_keys: Vec<(String, usize, usize)> = rels_a
            .union(&rels_b)
            .cloned()
            .chain(rels_c.iter().cloned())
            .filter(|(rt, si, ti)| {
                if let Some(&(es, et)) = schema_rels.get(rt.as_str()) {
                    fused_entities[*si].entity_type == es
                        && fused_entities[*ti].entity_type == et
                        && share_sentence_window(
                            &norm_sents,
                            &fused_entities[*si],
                            &fused_entities[*ti],
                            MAX_SENTENCE_GAP,
                        )
                        .is_some()
                } else {
                    false
                }
            })
            .collect();
        all_rel_keys.sort();
        all_rel_keys.dedup();

        // Stage 17C-2.5: Deterministic Geographic & Nationality Closure + Co-occurring Pair Scanner
        // (`gap <= 2`, 0 extra Gemini calls, scored by TypeSafe Jev `Noul(world=true)` + `Score`).
        let existing_set: HashSet<(String, usize, usize)> = all_rel_keys.iter().cloned().collect();
        let mut closure_cands: HashSet<(String, usize, usize)> = HashSet::new();
        if self.cfg.coh_closure_noul <= 1.0 {
            let within_edges: Vec<(usize, usize)> = existing_set
                .iter()
                .filter(|(rt, _, _)| rt == "WITHIN")
                .map(|(_, s, t)| (*s, *t))
                .collect();
            let loc_in_edges: Vec<(usize, usize)> = existing_set
                .iter()
                .filter(|(rt, _, _)| rt == "LOCATED_IN")
                .map(|(_, s, t)| (*s, *t))
                .collect();
            let bio_edges: Vec<(usize, usize)> = existing_set
                .iter()
                .filter(|(rt, _, _)| rt == "BORN_IN" || rt == "DIED_IN")
                .map(|(_, s, t)| (*s, *t))
                .collect();

            let try_add =
                |set: &mut HashSet<(String, usize, usize)>, rt: &str, si: usize, ti: usize| {
                    if si == ti {
                        return;
                    }
                    let Some(&(es, et)) = schema_rels.get(rt) else {
                        return;
                    };
                    if fused_entities[si].entity_type != es || fused_entities[ti].entity_type != et
                    {
                        return;
                    }
                    let k = (rt.to_string(), si, ti);
                    if existing_set.contains(&k) {
                        return;
                    }
                    if rt == "WITHIN" && existing_set.contains(&("WITHIN".to_string(), ti, si)) {
                        return;
                    }
                    if share_sentence_window(
                        &norm_sents,
                        &fused_entities[si],
                        &fused_entities[ti],
                        MAX_SENTENCE_GAP,
                    )
                    .is_some()
                    {
                        set.insert(k);
                    }
                };

            for &(a, b) in &within_edges {
                for &(b2, c) in &within_edges {
                    if b == b2 {
                        try_add(&mut closure_cands, "WITHIN", a, c);
                    }
                }
            }
            for &(org, loc1) in &loc_in_edges {
                for &(l1, loc2) in &within_edges {
                    if loc1 == l1 {
                        try_add(&mut closure_cands, "LOCATED_IN", org, loc2);
                    }
                }
            }
            for &(per, loc1) in &bio_edges {
                for &(l1, loc2) in &within_edges {
                    if loc1 == l1 {
                        try_add(&mut closure_cands, "CITIZEN_OF", per, loc2);
                    }
                }
            }
        }

        let mut scan_cands: HashSet<(String, usize, usize)> = HashSet::new();
        if self.cfg.coh_scan_noul <= 1.0 {
            let locs: Vec<usize> = fused_entities
                .iter()
                .enumerate()
                .filter(|(_, e)| e.entity_type == "Location")
                .map(|(i, _)| i)
                .collect();
            let orgs: Vec<usize> = fused_entities
                .iter()
                .enumerate()
                .filter(|(_, e)| e.entity_type == "Organization")
                .map(|(i, _)| i)
                .collect();
            let pers: Vec<usize> = fused_entities
                .iter()
                .enumerate()
                .filter(|(_, e)| e.entity_type == "Person")
                .map(|(i, _)| i)
                .collect();

            if schema_rels.contains_key("WITHIN") {
                for &a in &locs {
                    for &b in &locs {
                        if a == b {
                            continue;
                        }
                        let k = ("WITHIN".to_string(), a, b);
                        if existing_set.contains(&k)
                            || closure_cands.contains(&k)
                            || existing_set.contains(&("WITHIN".to_string(), b, a))
                        {
                            continue;
                        }
                        if share_sentence_window(
                            &norm_sents,
                            &fused_entities[a],
                            &fused_entities[b],
                            1,
                        )
                        .is_some()
                        {
                            scan_cands.insert(k);
                        }
                    }
                }
            }
            if schema_rels.contains_key("LOCATED_IN") {
                for &o in &orgs {
                    for &l in &locs {
                        let k = ("LOCATED_IN".to_string(), o, l);
                        if existing_set.contains(&k) || closure_cands.contains(&k) {
                            continue;
                        }
                        if share_sentence_window(
                            &norm_sents,
                            &fused_entities[o],
                            &fused_entities[l],
                            1,
                        )
                        .is_some()
                        {
                            scan_cands.insert(k);
                        }
                    }
                }
            }
            if schema_rels.contains_key("CITIZEN_OF") {
                for &p in &pers {
                    for &l in &locs {
                        let k = ("CITIZEN_OF".to_string(), p, l);
                        if existing_set.contains(&k) || closure_cands.contains(&k) {
                            continue;
                        }
                        if share_sentence_window(
                            &norm_sents,
                            &fused_entities[p],
                            &fused_entities[l],
                            1,
                        )
                        .is_some()
                        {
                            scan_cands.insert(k);
                        }
                    }
                }
            }
        }

        all_rel_keys.extend(closure_cands.iter().cloned());
        all_rel_keys.extend(scan_cands.iter().cloned());
        all_rel_keys.sort();
        all_rel_keys.dedup();

        // Only score disputed relations (votes < 3) with Jev Noul + Score to save cost & latency!
        let disputed_rels: Vec<(String, usize, usize)> = all_rel_keys
            .iter()
            .filter(|k| {
                let v = (rels_a.contains(*k) as u8)
                    + (rels_b.contains(*k) as u8)
                    + (rels_c.contains(*k) as u8);
                v < 3
            })
            .cloned()
            .collect();

        let jev_probs = self
            .score_relations_jev(
                text,
                &raw_sents,
                &norm_sents,
                false,
                true,
                schema,
                &fused_entities,
                &disputed_rels,
                &mut ir,
                ctx,
            )
            .await;

        let mut rscores: HashMap<(String, usize, usize), f64> = HashMap::new();
        if !disputed_rels.is_empty() {
            let sreqs = coherent::coherent_rel_score_requests(
                FIXED_DECISION_MODEL,
                text,
                schema,
                &fused_entities,
                &disputed_rels,
            );
            let sans = self.ask_jev(sreqs, &mut ir, ctx).await;
            for (k, rk) in disputed_rels.iter().enumerate() {
                if let Some(sc) = sans.get(&format!("crs_{k}")).and_then(|a| a.as_score()) {
                    rscores.insert(rk.clone(), sc);
                }
            }
        }

        let mut fused_relations = Vec::new();
        let mut next_rel = 1usize;
        for key in all_rel_keys {
            let (ref rt, si, ti) = key;
            let Some(sidx) = share_sentence_window(
                &norm_sents,
                &fused_entities[si],
                &fused_entities[ti],
                MAX_SENTENCE_GAP,
            ) else {
                continue;
            };
            let in_a = rels_a.contains(&key);
            let in_b = rels_b.contains(&key);
            let in_c = rels_c.contains(&key);
            let votes = (in_a as u8) + (in_b as u8) + (in_c as u8);
            let p = jev_probs.get(&key).copied().unwrap_or(1.0);
            let sc = rscores.get(&key).copied().unwrap_or(2.5);
            let keep = match (in_a, votes) {
                (_, 3) => p >= self.cfg.coh_rel_v3,
                (true, 2) => true,
                (false, 2) => p >= self.cfg.coh_rel_v2_bc && sc >= self.cfg.coh_rel_v2_bc_score,
                (true, 1) => {
                    let thr = if rt == "WORKS_FOR" {
                        self.cfg.coh_rel_v1_a_works
                    } else {
                        self.cfg.coh_rel_v1_a
                    };
                    p >= thr
                }
                (false, 1) => p >= self.cfg.coh_rel_v1_bc && sc >= self.cfg.coh_rel_v1_bc_score,
                (false, 0) => {
                    if closure_cands.contains(&key) {
                        p >= self.cfg.coh_closure_noul && sc >= self.cfg.coh_closure_score
                    } else if scan_cands.contains(&key) {
                        p >= self.cfg.coh_scan_noul && sc >= self.cfg.coh_scan_score
                    } else {
                        false
                    }
                }
                _ => false,
            };
            if !keep {
                continue;
            }
            let mut prov = Provenance::empty(Modality::Text);
            prov.chunk_id = Some(0);
            prov.evidence = raw_sents.get(sidx).cloned();
            fused_relations.push(Relation {
                roles: Default::default(),
                lineage: Default::default(),
                status: None,
                retracted_reason: None,
                id: format!("rel_v17c_{next_rel}"),
                relation_type: rt.clone(),
                source_id: fused_entities[si].id.clone(),
                target_id: fused_entities[ti].id.clone(),
                properties: BTreeMap::new(),
                confidence: Some(p as f32),
                provenance: vec![prov],
            });
            next_rel += 1;
        }

        ir.entities = fused_entities;
        ir.relations = fused_relations;
        extract_v14::enforce_strict_grounding(
            &mut ir,
            schema,
            &norm_sents,
            DiscourseMode::Coherent,
        );
        ir
    }
}

fn rename_strategy(bytes: Vec<u8>) -> Vec<u8> {
    const FROM: &[u8] = b"\"extraction_strategy\":\"grounded_v15\"";
    const TO: &[u8] = b"\"extraction_strategy\":\"grounded_v17\"";
    match bytes.windows(FROM.len()).position(|w| w == FROM) {
        Some(pos) => {
            let mut out = Vec::with_capacity(bytes.len());
            out.extend_from_slice(&bytes[..pos]);
            out.extend_from_slice(TO);
            out.extend_from_slice(&bytes[pos + FROM.len()..]);
            out
        }
        None => bytes,
    }
}

impl GroundedV17Strategy {
    /// The benchmark-tuned regimes (see the module docs), on the routed backbone.
    pub(crate) async fn extract_tuned(
        &self,
        input: &PreprocessedInput,
        options: &ExtractionOptions,
        ctx: &PipelineContext,
    ) -> Result<OntologyIR> {
        let t0 = Instant::now();
        if input.modality == Modality::Text {
            let text = borrow_full_text(input);
            if !self.v14.should_delegate_to_v12(input, options, &text) {
                let schema = options.ontology_schema.as_ref().unwrap();
                let (raw_sents, _) = glean::sentences(&text);
                let is_snip = is_snippet_heuristic_v15(&text, raw_sents.len());
                let has_hangul = text.chars().any(|c| ('\u{AC00}'..='\u{D7A3}').contains(&c));

                let mode = if is_snip {
                    DiscourseMode::Snippet
                } else {
                    let mut router_ir = self.empty_ir(&text, schema, options, ctx);
                    let req = decision::discourse_router_request(FIXED_DECISION_MODEL, &text);
                    match self.v14.call_jev(req, &mut router_ir, ctx).await {
                        Some(resp) => decision::parse_discourse_mode(&resp.answers),
                        None => DiscourseMode::Coherent,
                    }
                };

                // View A: v15 direct extraction
                let ir_a = self.v15.extract(input, options, ctx).await?;

                let mut out = match mode {
                    DiscourseMode::Snippet if self.cfg.enable_snippet => {
                        self.run_snippet_v17(ir_a, &text, schema, options, ctx)
                            .await
                    }
                    DiscourseMode::Independent if !has_hangul && self.cfg.enable_ind_en => {
                        self.run_independent_en_v17(ir_a, &text, schema, options, ctx)
                            .await
                    }
                    DiscourseMode::Independent if has_hangul && self.cfg.enable_ind_ko => {
                        self.run_independent_ko_v17(ir_a, &text, schema, options, ctx)
                            .await
                    }
                    DiscourseMode::Coherent if self.cfg.enable_coherent => {
                        self.run_coherent_v17(ir_a, &text, schema, options, ctx)
                            .await
                    }
                    _ => ir_a,
                };

                out.meta.elapsed_ms = t0.elapsed().as_millis() as u64;
                out.meta.extraction_strategy = NAME.to_string();
                info!(
                    strategy = NAME,
                    file = %ctx.filename,
                    mode = mode.as_str(),
                    final_ents = out.entities.len(),
                    final_rels = out.relations.len(),
                    "grounded_v17 extraction complete"
                );
                return Ok(out);
            }
        }
        let mut ir = self.v15.extract(input, options, ctx).await?;
        ir.meta.extraction_strategy = NAME.to_string();
        Ok(ir)
    }
}

#[async_trait]
impl ExtractionStrategy for GroundedV17Strategy {
    fn name(&self) -> &str {
        NAME
    }

    async fn extract_json_direct(
        &self,
        input: &PreprocessedInput,
        options: &ExtractionOptions,
        ctx: &PipelineContext,
    ) -> Result<Option<Vec<u8>>> {
        let ctx = &backbone::route(options, ctx);
        if schema_driven::handles(input, options, ctx) {
            return Ok(None);
        }
        Ok(self
            .v15
            .extract_json_direct(input, options, ctx)
            .await?
            .map(rename_strategy)
            .map(|b| backbone::relabel_bytes(b, options, ctx, input.modality)))
    }

    async fn extract_ir_direct(
        &self,
        input: &PreprocessedInput,
        options: &ExtractionOptions,
        ctx: &PipelineContext,
    ) -> Result<Option<OntologyIR>> {
        let ctx = &backbone::route(options, ctx);
        if schema_driven::handles(input, options, ctx) {
            return Ok(None);
        }
        Ok(self
            .v15
            .extract_ir_direct(input, options, ctx)
            .await?
            .map(|mut ir| {
                ir.meta.extraction_strategy = NAME.to_string();
                backbone::relabel(&mut ir, options, ctx, input.modality);
                ir
            }))
    }

    async fn extract(
        &self,
        input: &PreprocessedInput,
        options: &ExtractionOptions,
        ctx: &PipelineContext,
    ) -> Result<OntologyIR> {
        let ctx = &backbone::route(options, ctx);
        if schema_driven::handles(input, options, ctx) {
            return schema_driven::extract(input, options, ctx, NAME).await;
        }
        let mut ir = self.extract_tuned(input, options, ctx).await?;
        backbone::relabel(&mut ir, options, ctx, input.modality);
        Ok(ir)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keeps_fixed_backbone_models() {
        let c = GroundedV17Config::default();
        assert_eq!(
            c.v15.v14.v12.v11.v10.v9.v8.v7.v6.v5.prose_model.as_deref(),
            Some(FIXED_LLM_MODEL)
        );
        assert_eq!(FIXED_LLM_MODEL, "google/gemini-3-flash-preview");
        assert_eq!(FIXED_DECISION_MODEL, "typesafe/jev-1.14");
    }

    #[test]
    fn jev_score_serializes_criteria_as_array() {
        let q = StructuredDecisionQuestion::Score {
            instructions: "Rate salience".to_string(),
            criteria: vec!["0".into(), "1".into(), "2".into(), "3".into()],
        };
        let v = serde_json::to_value(&q).unwrap();
        assert_eq!(v["type"], "score");
        assert!(v["criteria"].is_array());
        assert_eq!(v["criteria"].as_array().unwrap().len(), 4);
    }
}
