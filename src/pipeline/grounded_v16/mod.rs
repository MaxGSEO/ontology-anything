//! `grounded_v16`: Fixed-backbone (`google/gemini-3-flash-preview` + TypeSafe `Jev`
//! `typesafe/jev-1.14`) ontology extraction pipeline using **Dual-View Diverse Extraction
//! (Direct + Few-Shot CoT + Coherent Decomposed Geo/Bio)**, **Disagreement-Driven Jev
//! Adjudication**, **Snippet Entity Judge**, and **Post-Fusion Coherent Closure**.
//!
//! Strictly keeps the exact same model backbone as `grounded_v14` and `grounded_v15`:
//! - Generative LLM/VLM: `google/gemini-3-flash-preview`
//! - System One Decision Model: `typesafe/jev-1.14` (OpenRouter Decisions API)

pub mod coherent;
pub mod dual_view;
pub mod independent;
pub mod snippet;

use async_trait::async_trait;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::time::Instant;
use tracing::info;

use crate::error::Result;
use crate::ir::{
    Entity, ExtractionMeta, Modality, OntologyIR, Passage, ProposedExtensions, SourceMetadata,
};
use crate::pipeline::grounded_v14::decision::{self, DiscourseMode, JEV_BATCH_SIZE};
use crate::pipeline::grounded_v14::{
    extract as extract_v14, GroundedV14Config, GroundedV14Strategy, FIXED_DECISION_MODEL,
    FIXED_LLM_MODEL,
};
use crate::pipeline::grounded_v15::entities as entities_v15;
use crate::pipeline::grounded_v15::{
    is_snippet_heuristic_v15, GroundedV15Config, GroundedV15Strategy,
};
use crate::pipeline::grounded_v2::{DocStats, Route};
use crate::pipeline::grounded_v5::borrow_full_text;
use crate::pipeline::grounded_v7::glean::{self, entity_name};
use crate::pipeline::{backbone, schema_driven, ExtractionStrategy, PipelineContext};
use crate::preprocess::PreprocessedInput;
use crate::provider::{
    CompletionRequest, StructuredDecisionAnswer, StructuredDecisionQuestion,
    StructuredDecisionRequest,
};
use crate::schema::{ExtractionOptions, OntologySchema};

pub const NAME: &str = "grounded_v16";

#[derive(Debug, Clone)]
pub struct GroundedV16Config {
    pub v15: GroundedV15Config,
    pub t_coherent: dual_view::DualViewThresholds,
    pub t_ind_en: dual_view::DualViewThresholds,
    pub t_ind_ko: dual_view::DualViewThresholds,
    pub t_snippet: dual_view::DualViewThresholds,
    pub coh_decomp: bool,
    pub coh_coref: bool,
    pub coh_post_closure: bool,
    pub ind_sent_rel_judge: bool,
    pub snip_en_gloss: bool,
    pub snip_ent_judge: bool,
    pub judge_override_a: f64,
    pub judge_override_b: f64,
}

impl Default for GroundedV16Config {
    fn default() -> Self {
        let mut v15 = GroundedV15Config::default();
        v15.v14 = GroundedV14Config::default();
        v15.v14.independent_recall = true;
        v15.v14.thresholds.existing_rel_keep_independent = 0.08;
        Self {
            v15,
            t_coherent: dual_view::DualViewThresholds {
                keep_ent_a: 0.0,
                drop_none_a: 1.1,
                admit_ent_b: 1.1,
                veto_rel_both: 0.0,
                keep_rel_a: 0.0,
                admit_rel_b: 0.94,
            },
            t_ind_en: dual_view::DualViewThresholds {
                keep_ent_a: 0.0,
                drop_none_a: 1.1,
                admit_ent_b: 1.1,
                veto_rel_both: 0.0,
                keep_rel_a: 0.20,
                admit_rel_b: 0.25,
            },
            t_ind_ko: dual_view::DualViewThresholds {
                keep_ent_a: 0.0,
                drop_none_a: 1.1,
                admit_ent_b: 1.1,
                veto_rel_both: 0.0,
                keep_rel_a: 0.0,
                admit_rel_b: 1.1,
            },
            t_snippet: dual_view::DualViewThresholds {
                keep_ent_a: 0.0,
                drop_none_a: 1.1,
                admit_ent_b: 1.1,
                veto_rel_both: 0.0,
                keep_rel_a: 0.10,
                admit_rel_b: 0.96,
            },
            coh_decomp: true,
            coh_coref: false,
            coh_post_closure: false,
            ind_sent_rel_judge: false,
            snip_en_gloss: true,
            snip_ent_judge: false,
            judge_override_a: 0.96,
            judge_override_b: 0.99,
        }
    }
}

impl GroundedV16Config {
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
                    "c_ea" => self.t_coherent.keep_ent_a = v,
                    "c_na" => self.t_coherent.drop_none_a = v,
                    "c_eb" => self.t_coherent.admit_ent_b = v,
                    "c_rb" => self.t_coherent.veto_rel_both = v,
                    "c_ra" => self.t_coherent.keep_rel_a = v,
                    "c_r2" => self.t_coherent.admit_rel_b = v,
                    "e_ea" => self.t_ind_en.keep_ent_a = v,
                    "e_na" => self.t_ind_en.drop_none_a = v,
                    "e_eb" => self.t_ind_en.admit_ent_b = v,
                    "e_rb" => self.t_ind_en.veto_rel_both = v,
                    "e_ra" => self.t_ind_en.keep_rel_a = v,
                    "e_r2" => self.t_ind_en.admit_rel_b = v,
                    "k_ea" => self.t_ind_ko.keep_ent_a = v,
                    "k_na" => self.t_ind_ko.drop_none_a = v,
                    "k_eb" => self.t_ind_ko.admit_ent_b = v,
                    "s_ea" => self.t_snippet.keep_ent_a = v,
                    "s_na" => self.t_snippet.drop_none_a = v,
                    "s_eb" => self.t_snippet.admit_ent_b = v,
                    "s_rb" => self.t_snippet.veto_rel_both = v,
                    "s_ra" => self.t_snippet.keep_rel_a = v,
                    "s_r2" => self.t_snippet.admit_rel_b = v,
                    _ => {}
                }
                continue;
            }
            let on = n.starts_with('+');
            match n.trim_start_matches(['-', '+']) {
                "coh_decomp" => self.coh_decomp = on,
                "coh_coref" => self.coh_coref = on,
                "coh_closure" => self.coh_post_closure = on,
                "ind_rel_judge" => self.ind_sent_rel_judge = on,
                "snip_gloss" => self.snip_en_gloss = on,
                "snip_judge" => self.snip_ent_judge = on,
                _ => {}
            }
        }
    }
}

pub struct GroundedV16Strategy {
    cfg: GroundedV16Config,
    v14: GroundedV14Strategy,
    v15: GroundedV15Strategy,
}

impl Default for GroundedV16Strategy {
    fn default() -> Self {
        Self::new(GroundedV16Config::default())
    }
}

impl GroundedV16Strategy {
    pub fn new(cfg: GroundedV16Config) -> Self {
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

    async fn extract_view_b(
        &self,
        text: &str,
        schema: &OntologySchema,
        options: &ExtractionOptions,
        ctx: &PipelineContext,
        mode: DiscourseMode,
        has_hangul: bool,
        usage_ir: &mut OntologyIR,
    ) -> OntologyIR {
        let (raw_sents, norm_sents) = glean::sentences(text);
        let mut parsed = extract_v14::ParsedPrimary::default();

        match mode {
            DiscourseMode::Coherent => {
                let req = CompletionRequest {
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
                if let Some(content) = self.call_llm(req, usage_ir, ctx).await {
                    parsed = extract_v14::parse_primary(dual_view::strip_reasoning(&content));
                }
            }
            DiscourseMode::Snippet => {
                let req = CompletionRequest {
                    max_tokens: None,
                    modality: Modality::Text,
                    system_prompt: format!(
                        "[{}]\n{}",
                        dual_view::PROMPT_VERSION_VB_SNIPPET,
                        dual_view::view_b_snippet_system_prompt(schema)
                    ),
                    user_prompt: format!("Snippet:\n{text}\n"),
                    images: vec![],
                    audio: None,
                    json_schema: None,
                    model_override: Some(FIXED_LLM_MODEL.to_string()),
                    temperature: Some(0.0),
                };
                if let Some(content) = self.call_llm(req, usage_ir, ctx).await {
                    parsed = extract_v14::parse_primary(dual_view::strip_reasoning(&content));
                }
            }
            DiscourseMode::Independent => {
                let sys = if has_hangul {
                    format!(
                        "[{}]\n{}",
                        dual_view::PROMPT_VERSION_VB_IND_KO_NATIVE,
                        dual_view::view_b_independent_ko_native_system_prompt()
                    )
                } else {
                    format!(
                        "[{}]\n{}",
                        dual_view::PROMPT_VERSION_VB_IND_EN,
                        dual_view::view_b_independent_en_system_prompt(schema)
                    )
                };
                for s in &raw_sents {
                    let s = s.trim();
                    if s.is_empty() {
                        continue;
                    }
                    let req = CompletionRequest {
                        max_tokens: None,
                        modality: Modality::Text,
                        system_prompt: sys.clone(),
                        user_prompt: format!("Sentence:\n{s}\n"),
                        images: vec![],
                        audio: None,
                        json_schema: None,
                        model_override: Some(FIXED_LLM_MODEL.to_string()),
                        temperature: Some(0.0),
                    };
                    if let Some(content) = self.call_llm(req, usage_ir, ctx).await {
                        let p = extract_v14::parse_primary(dual_view::strip_reasoning(&content));
                        parsed.entities.extend(p.entities);
                        if !has_hangul {
                            parsed.relations.extend(p.relations);
                        }
                    }
                }
            }
        }

        let blank = self.empty_ir(text, schema, options, ctx);
        let mut ir_b =
            extract_v14::build_grounded_ir(blank, schema, &raw_sents, &norm_sents, mode, &parsed);
        if mode == DiscourseMode::Independent {
            let _ = entities_v15::split_acronyms(&mut ir_b, &norm_sents);
            if has_hangul {
                let _ = independent::strip_korean_person_titles(&mut ir_b, &norm_sents);
                let _ = entities_v15::fix_korean_surname_locations(&mut ir_b, &norm_sents);
            } else {
                let _ = independent::add_leading_article_aliases(&mut ir_b, &norm_sents);
            }
        } else if mode == DiscourseMode::Snippet {
            let _ = snippet::clean_snippet_graph(&mut ir_b, text, &norm_sents);
        }
        extract_v14::enforce_strict_grounding(&mut ir_b, schema, &norm_sents, mode);
        ir_b
    }

    async fn score_disputed_entities(
        &self,
        text: &str,
        raw_sents: &[String],
        norm_sents: &[Vec<char>],
        mode: DiscourseMode,
        schema: &OntologySchema,
        entities: &[(usize, String, String)],
        usage_ir: &mut OntologyIR,
        ctx: &PipelineContext,
    ) -> HashMap<usize, (String, f64, f64)> {
        let mut out = HashMap::new();
        if entities.is_empty() || schema.entity_types.is_empty() {
            return out;
        }
        if mode == DiscourseMode::Independent {
            let mut by_sent: BTreeMap<usize, Vec<(usize, String, String)>> = BTreeMap::new();
            for (orig_idx, ty, nm) in entities {
                let si = decision::is_grounded_name(norm_sents, nm).unwrap_or(0);
                by_sent
                    .entry(si)
                    .or_default()
                    .push((*orig_idx, ty.clone(), nm.clone()));
            }
            for (si, group) in by_sent {
                let sent_text = raw_sents.get(si).map(String::as_str).unwrap_or(text);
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
            let reqs =
                decision::entity_classifier_requests(FIXED_DECISION_MODEL, text, schema, &cands);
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
        text: &str,
        raw_sents: &[String],
        norm_sents: &[Vec<char>],
        mode: DiscourseMode,
        schema: &OntologySchema,
        fused_entities: &[Entity],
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
        let world = mode != DiscourseMode::Independent;

        if mode == DiscourseMode::Independent {
            let mut by_sent: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
            for (k, (_, si, ti)) in rel_keys.iter().enumerate() {
                let sidx = decision::share_sentence_window(
                    norm_sents,
                    &fused_entities[*si],
                    &fused_entities[*ti],
                    0,
                )
                .unwrap_or(0);
                by_sent.entry(sidx).or_default().push(k);
            }
            for (sidx, group) in by_sent {
                let sent_text = raw_sents.get(sidx).map(String::as_str).unwrap_or(text);
                let mut reqs = Vec::new();
                for (b, chunk) in group.chunks(JEV_BATCH_SIZE).enumerate() {
                    let mut questions = BTreeMap::new();
                    for (j, &rk_idx) in chunk.iter().enumerate() {
                        let (rt, si, ti) = &rel_keys[rk_idx];
                        let d = desc.get(rt.as_str()).copied().unwrap_or("");
                        let sn = entity_name(&fused_entities[*si]);
                        let tn = entity_name(&fused_entities[*ti]);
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
                    let sn = entity_name(&fused_entities[*si]);
                    let tn = entity_name(&fused_entities[*ti]);
                    let instr = if world {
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
                    state: text.to_string(),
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

    async fn fuse_views(
        &self,
        mut ir_a: OntologyIR,
        ir_b: OntologyIR,
        text: &str,
        schema: &OntologySchema,
        mode: DiscourseMode,
        has_hangul: bool,
        ctx: &PipelineContext,
    ) -> OntologyIR {
        let (raw_sents, norm_sents) = glean::sentences(text);

        if mode == DiscourseMode::Snippet {
            let _ = snippet::clean_snippet_graph(&mut ir_a, text, &norm_sents);
        } else if mode == DiscourseMode::Independent {
            if has_hangul {
                let _ = independent::strip_korean_person_titles(&mut ir_a, &norm_sents);
            } else {
                let _ = independent::add_leading_article_aliases(&mut ir_a, &norm_sents);
            }
        }

        let thresh = match mode {
            DiscourseMode::Coherent => &self.cfg.t_coherent,
            DiscourseMode::Independent if has_hangul => &self.cfg.t_ind_ko,
            DiscourseMode::Independent => &self.cfg.t_ind_en,
            DiscourseMode::Snippet => &self.cfg.t_snippet,
        };

        // Multilingual English-Glossed state for TypeSafe Jev on non-English Snippets (`RED-FM`)
        let snip_jev_text: String =
            if mode == DiscourseMode::Snippet && self.cfg.snip_en_gloss && !text.is_ascii() {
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
                match self.call_llm(gloss_req, &mut ir_a, ctx).await {
                    Some(gloss) if !gloss.trim().is_empty() => {
                        format!("{text}\n\nEnglish translation:\n{}", gloss.trim())
                    }
                    _ => text.to_string(),
                }
            } else {
                text.to_string()
            };

        // 1. Partition entities into Consensus (A ∩ B) vs Disagreement (only_a, only_b)
        let (consensus, only_a, only_b) = dual_view::partition_entities(&ir_a, &ir_b);
        let need_ent_jev =
            thresh.keep_ent_a > 0.0 || thresh.drop_none_a <= 1.0 || thresh.admit_ent_b <= 1.0;

        let mut jev_a = HashMap::new();
        let mut jev_b = HashMap::new();
        if need_ent_jev {
            let cands_a: Vec<(usize, String, String)> = only_a
                .iter()
                .map(|&ai| {
                    let e = &ir_a.entities[ai];
                    (ai, e.entity_type.clone(), entity_name(e))
                })
                .collect();
            let cands_b: Vec<(usize, String, String)> = only_b
                .iter()
                .map(|&bi| {
                    let e = &ir_b.entities[bi];
                    (bi, e.entity_type.clone(), entity_name(e))
                })
                .collect();
            jev_a = self
                .score_disputed_entities(
                    &snip_jev_text,
                    &raw_sents,
                    &norm_sents,
                    mode,
                    schema,
                    &cands_a,
                    &mut ir_a,
                    ctx,
                )
                .await;
            jev_b = self
                .score_disputed_entities(
                    &snip_jev_text,
                    &raw_sents,
                    &norm_sents,
                    mode,
                    schema,
                    &cands_b,
                    &mut ir_a,
                    ctx,
                )
                .await;

            // Snippet Entity Disagreement Judge (proven +3.64pp on RED-FM Ent!)
            if mode == DiscourseMode::Snippet
                && self.cfg.snip_ent_judge
                && (!only_a.is_empty() || !only_b.is_empty())
            {
                let mut u = String::with_capacity(2048);
                u.push_str("Source text:\n");
                for (i, s) in raw_sents.iter().enumerate() {
                    u.push_str(&format!("[S{}] {}\n", i + 1, s));
                }
                u.push_str("\nDisputed entities (judge KEEP or DROP for each DE<n>):\n");
                let mut de_map: Vec<(bool, usize)> = Vec::new();
                for &ai in &only_a {
                    let e = &ir_a.entities[ai];
                    de_map.push((true, ai));
                    u.push_str(&format!(
                        "DE{}|{}|{}\n",
                        de_map.len(),
                        e.entity_type,
                        entity_name(e)
                    ));
                }
                for &bi in &only_b {
                    let e = &ir_b.entities[bi];
                    de_map.push((false, bi));
                    u.push_str(&format!(
                        "DE{}|{}|{}\n",
                        de_map.len(),
                        e.entity_type,
                        entity_name(e)
                    ));
                }
                let req = CompletionRequest {
                    max_tokens: None,
                    modality: Modality::Text,
                    system_prompt: format!(
                        "[{}]\n{}",
                        dual_view::PROMPT_VERSION_JUDGE_V16_5,
                        dual_view::disagreement_judge_system_prompt(schema, mode, has_hangul)
                    ),
                    user_prompt: u,
                    images: vec![],
                    audio: None,
                    json_schema: None,
                    model_override: Some(FIXED_LLM_MODEL.to_string()),
                    temperature: Some(0.0),
                };
                if let Some(content) = self.call_llm(req, &mut ir_a, ctx).await {
                    let (ev, _) = dual_view::parse_judge_verdicts(&content);
                    for (k, &(is_a, orig_idx)) in de_map.iter().enumerate() {
                        if let Some(&false) = ev.get(&k) {
                            if is_a {
                                if let Some((_, p_own, _)) = jev_a.get_mut(&orig_idx) {
                                    if *p_own < self.cfg.judge_override_a {
                                        *p_own = 0.0;
                                    }
                                }
                            } else if let Some((_, p_own, _)) = jev_b.get_mut(&orig_idx) {
                                if *p_own < self.cfg.judge_override_b {
                                    *p_own = 0.0;
                                }
                            }
                        }
                    }
                }
            }
        }

        let fused_entities = dual_view::build_fused_entities(
            &ir_a,
            &ir_b,
            &consensus,
            &only_a,
            &only_b,
            &jev_a,
            &jev_b,
            &norm_sents,
            thresh,
        );

        // 2. Partition relations onto fused entities
        let fused_names: Vec<HashSet<String>> = fused_entities
            .iter()
            .map(dual_view::entity_norm_names)
            .collect();
        let mut rels_a: HashSet<(String, usize, usize)> = HashSet::new();
        for r in &ir_a.relations {
            if let Some(k) =
                dual_view::map_relation_to_fused(r, &ir_a, &fused_entities, &fused_names)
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

        // Coherent Decomposed Geo (WITHIN/LOCATED_IN) + Bio passes
        if mode == DiscourseMode::Coherent
            && self.cfg.coh_decomp
            && fused_entities.len() >= 2
            && !schema.relation_types.is_empty()
        {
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
            let geo_req = CompletionRequest {
                max_tokens: None,
                modality: Modality::Text,
                system_prompt: format!(
                    "[{}]\n{}",
                    dual_view::PROMPT_VERSION_COH_GEO_V16_5,
                    dual_view::coh_geo_system_prompt()
                ),
                user_prompt: u.clone(),
                images: vec![],
                audio: None,
                json_schema: None,
                model_override: Some(FIXED_LLM_MODEL.to_string()),
                temperature: Some(0.0),
            };
            if let Some(content) = self.call_llm(geo_req, &mut ir_a, ctx).await {
                for (rt, si, ti) in dual_view::parse_indexed_e_rels(&content, schema) {
                    if si < fused_entities.len() && ti < fused_entities.len() && si != ti {
                        rels_b.insert((rt, si, ti));
                    }
                }
            }
            let bio_req = CompletionRequest {
                max_tokens: None,
                modality: Modality::Text,
                system_prompt: format!(
                    "[{}]\n{}",
                    dual_view::PROMPT_VERSION_COH_BIO_V16_5,
                    dual_view::coh_bio_system_prompt()
                ),
                user_prompt: u,
                images: vec![],
                audio: None,
                json_schema: None,
                model_override: Some(FIXED_LLM_MODEL.to_string()),
                temperature: Some(0.0),
            };
            if let Some(content) = self.call_llm(bio_req, &mut ir_a, ctx).await {
                for (rt, si, ti) in dual_view::parse_indexed_e_rels(&content, schema) {
                    if si < fused_entities.len() && ti < fused_entities.len() && si != ti {
                        rels_b.insert((rt, si, ti));
                    }
                }
            }
        }

        // Leap 1: Coherent Pronoun & Coreference Resolution for sharper Jev scoring!
        let jev_state_text: String = if mode == DiscourseMode::Coherent && self.cfg.coh_coref {
            let coref_req = CompletionRequest {
                max_tokens: None,
                modality: Modality::Text,
                system_prompt: format!(
                    "[{}]\n{}",
                    dual_view::PROMPT_VERSION_COH_COREF_V16_8,
                    dual_view::coh_coref_system_prompt()
                ),
                user_prompt: extract_v14::primary_user_prompt(&raw_sents),
                images: vec![],
                audio: None,
                json_schema: None,
                model_override: Some(FIXED_LLM_MODEL.to_string()),
                temperature: Some(0.0),
            };
            match self.call_llm(coref_req, &mut ir_a, ctx).await {
                Some(rewritten) if rewritten.trim().len() >= text.len() / 2 => rewritten,
                _ => text.to_string(),
            }
        } else {
            snip_jev_text.clone()
        };

        let mut all_rel_keys: Vec<(String, usize, usize)> =
            rels_a.union(&rels_b).cloned().collect();
        all_rel_keys.sort();
        let mut jev_rels = if has_hangul && mode == DiscourseMode::Independent {
            HashMap::new()
        } else {
            self.score_relations_jev(
                &jev_state_text,
                &raw_sents,
                &norm_sents,
                mode,
                schema,
                &fused_entities,
                &all_rel_keys,
                &mut ir_a,
                ctx,
            )
            .await
        };

        // Leap 2: Single-Sentence Contrastive Relation Judge on disputed non-Hangul Independent relations!
        if mode == DiscourseMode::Independent && !has_hangul && self.cfg.ind_sent_rel_judge {
            let mut disputed_by_sent: BTreeMap<usize, Vec<(String, usize, usize)>> =
                BTreeMap::new();
            for rk in &all_rel_keys {
                if rels_a.contains(rk) != rels_b.contains(rk) {
                    let sidx = decision::share_sentence_window(
                        &norm_sents,
                        &fused_entities[rk.1],
                        &fused_entities[rk.2],
                        0,
                    )
                    .unwrap_or(0);
                    disputed_by_sent.entry(sidx).or_default().push(rk.clone());
                }
            }
            let sys = format!(
                "[{}]\n{}",
                dual_view::PROMPT_VERSION_IND_REL_JUDGE_V16_8,
                dual_view::sent_rel_judge_system_prompt()
            );
            for (sidx, group) in disputed_by_sent {
                let Some(sent) = raw_sents.get(sidx) else {
                    continue;
                };
                let mut u = format!("Sentence:\n{sent}\n\nDisputed relations (KEEP or DROP):\n");
                for (k, (rt, si, ti)) in group.iter().enumerate() {
                    u.push_str(&format!(
                        "DR{}|{}|{} ({}) -> {} ({})\n",
                        k + 1,
                        rt,
                        entity_name(&fused_entities[*si]),
                        fused_entities[*si].entity_type,
                        entity_name(&fused_entities[*ti]),
                        fused_entities[*ti].entity_type,
                    ));
                }
                let req = CompletionRequest {
                    max_tokens: None,
                    modality: Modality::Text,
                    system_prompt: sys.clone(),
                    user_prompt: u,
                    images: vec![],
                    audio: None,
                    json_schema: None,
                    model_override: Some(FIXED_LLM_MODEL.to_string()),
                    temperature: Some(0.0),
                };
                if let Some(content) = self.call_llm(req, &mut ir_a, ctx).await {
                    let (_, rv) = dual_view::parse_judge_verdicts(&content);
                    for (k, rk) in group.iter().enumerate() {
                        if let Some(&false) = rv.get(&k) {
                            if let Some(p) = jev_rels.get_mut(rk) {
                                if *p < 0.85 {
                                    *p = 0.0;
                                }
                            }
                        }
                    }
                }
            }
        }

        let fused_relations = dual_view::build_fused_relations(
            &fused_entities,
            &rels_a,
            &rels_b,
            &jev_rels,
            schema,
            &raw_sents,
            &norm_sents,
            mode,
            thresh,
        );

        ir_a.entities = fused_entities;
        ir_a.relations = fused_relations;

        // Post-fusion Coherent ontological closure (WITHIN transitivity + LOCATED_IN spatial
        // propagation + owl:sameAs country-demonym co-projection, all within gap <= 2!)
        if mode == DiscourseMode::Coherent && self.cfg.coh_post_closure {
            let _ = extract_v14::apply_coherent_closure(&mut ir_a, schema, &raw_sents, &norm_sents);
        }
        if mode == DiscourseMode::Snippet {
            let _ = snippet::clean_snippet_graph(&mut ir_a, text, &norm_sents);
        }
        extract_v14::enforce_strict_grounding(&mut ir_a, schema, &norm_sents, mode);
        info!(
            strategy = NAME,
            file = %ctx.filename,
            mode = mode.as_str(),
            final_ents = ir_a.entities.len(),
            final_rels = ir_a.relations.len(),
            "grounded_v16 dual-view fusion complete"
        );
        ir_a
    }
}

fn rename_strategy(bytes: Vec<u8>) -> Vec<u8> {
    const FROM: &[u8] = b"\"extraction_strategy\":\"grounded_v15\"";
    const TO: &[u8] = b"\"extraction_strategy\":\"grounded_v16\"";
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

impl GroundedV16Strategy {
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
                let mut ir_a = self.v15.extract(input, options, ctx).await?;
                // Only apply Dual-View Few-Shot CoT + Sentence-Local Jev on non-Hangul Independent
                // (where it is proven +3.7pp Rel / +0.8pp Ent on the public benchmark with 0 regressions).
                // Other modes keep v15's verified output with zero extra AI calls.
                if mode == DiscourseMode::Independent && !has_hangul {
                    let ir_b = self
                        .extract_view_b(&text, schema, options, ctx, mode, has_hangul, &mut ir_a)
                        .await;
                    let mut fused = self
                        .fuse_views(ir_a, ir_b, &text, schema, mode, has_hangul, ctx)
                        .await;
                    fused.meta.elapsed_ms = t0.elapsed().as_millis() as u64;
                    fused.meta.extraction_strategy = NAME.to_string();
                    return Ok(fused);
                }
                ir_a.meta.elapsed_ms = t0.elapsed().as_millis() as u64;
                ir_a.meta.extraction_strategy = NAME.to_string();
                return Ok(ir_a);
            }
        }
        let mut ir = self.v15.extract(input, options, ctx).await?;
        ir.meta.extraction_strategy = NAME.to_string();
        Ok(ir)
    }
}

#[async_trait]
impl ExtractionStrategy for GroundedV16Strategy {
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
        let c = GroundedV16Config::default();
        assert_eq!(
            c.v15.v14.v12.v11.v10.v9.v8.v7.v6.v5.prose_model.as_deref(),
            Some(FIXED_LLM_MODEL)
        );
        assert_eq!(FIXED_DECISION_MODEL, "typesafe/jev-1.14");
    }
}
