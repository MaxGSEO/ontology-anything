//! `grounded_v14`: Fixed-model (`google/gemini-3-flash-preview` + TypeSafe `Jev`)
//! discourse-routed hybrid ontology extraction pipeline.
//!
//! Calibrated on `google/gemini-3-flash-preview` for generative LLM/VLM/audio extraction
//! and TypeSafe `Jev` (`typesafe/jev-1.14` via OpenRouter `POST /api/alpha/decisions`) for
//! System One decisions. Those names are kept only on pinned runs
//! (`ExtractionOptions::pin_models`, set by `ontology_bench`); every other run maps them to
//! the request's or configured models through `pipeline::backbone`, and schemas other than
//! the benchmark one go to `pipeline::schema_driven` instead of these tuned stages.
//!
//! Architecture on residual prose (non-text modalities, structured tables, and 100%-symbolic
//! prose use zero-LLM / VLM fast paths inherited from `grounded_v12` with all models pinned
//! to `google/gemini-3-flash-preview`):
//! 1. **Stage 1 — Jev Discourse Mode Router (`typesafe/jev-1.14`, `choice`)** *before* extraction:
//!    Separates short single-paragraph `Snippet`s (zero-call heuristic), `Independent`
//!    standalone sentence collections, and `Coherent` multi-sentence narratives.
//! 2. **Stage 2 — Mode-Adaptive Extraction & Recall Audit (`google/gemini-3-flash-preview`)**:
//!    - `Coherent`: document-level verbatim entity/relation extraction + exhaustive missed
//!      entity (`+E`) and missed relation (`+R`) recall audit.
//!    - `Independent`: strictly per-sentence entity & same-sentence relation extraction +
//!      per-sentence missed entity (`+E`) audit (never links across sentences).
//!    - `Snippet`: precision-first single-pass extraction (no recall pass, no transitive blowup).
//! 3. **Stage 3A — Jev Calibrated Entity Classifier (`typesafe/jev-1.14`, `choice` batch)**:
//!    Scores existing and newly proposed entities over `[schema entity types..., None]`,
//!    pruning high-confidence non-entities, fixing schema type confusions (e.g., empires,
//!    kingdoms, venues, libraries, museums as `Location`), and admitting verified `+E`.
//! 4. **Stage 3B — Discourse-Aware Deterministic Closure (`closure_v5`, `Coherent` only)**:
//!    Runs transitive containment (`WITHIN`), compositional spatial propagation (`LOCATED_IN`,
//!    `BORN_IN`, `DIED_IN`), and demonym-country co-projection ONLY on `Coherent` narratives,
//!    avoiding transitive FP blowup on `Independent` and `Snippet` documents.
//! 5. **Stage 3C — Jev Calibrated Relation Verifier (`typesafe/jev-1.14`, `noul` batch)**:
//!    Verifies candidate relations (extracted, closure-inferred, and `+R`) against the source
//!    text with mode-calibrated thresholds, pruning speculative co-occurrences.
//! 6. **Stage 4 — Zero-UFR Grounding & Alias Hygiene Gate**:
//!    Applies `review_v11::apply` and strict verbatim/locality enforcement (`UFR = 0.000%`).

pub mod decision;
pub mod extract;

use async_trait::async_trait;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::Mutex;
use std::time::Instant;
use tracing::{info, warn};

use crate::bench::prices::PriceTable;
use crate::error::{EngineError, Result};
use crate::ir::{
    ExtractionMeta, Modality, OntologyIR, Passage, ProposedExtensions, SourceMetadata,
};
use crate::pipeline::grounded_v10::review as review_v10;
use crate::pipeline::grounded_v11::review as review_v11;
use crate::pipeline::grounded_v12::{GroundedV12Config, GroundedV12Strategy};
use crate::pipeline::grounded_v2::{DocStats, Route};
use crate::pipeline::grounded_v3::{
    structured_ext,
    symbolic::{self, SentenceOutcome},
};
use crate::pipeline::grounded_v5::borrow_full_text;
use crate::pipeline::grounded_v6::hygiene as hygiene_v6;
use crate::pipeline::grounded_v7::glean;
use crate::pipeline::grounded_v8::boundary as boundary_v8;
use crate::pipeline::grounded_v9::prune as prune_v9;
use crate::pipeline::{backbone, schema_driven, ExtractionStrategy, PipelineContext};
use crate::preprocess::PreprocessedInput;
use crate::provider::{
    CompletionRequest, StructuredDecisionAnswer, StructuredDecisionRequest,
    StructuredDecisionResponse,
};
use crate::schema::{ExtractionOptions, OntologySchema, SchemaMode};

pub const NAME: &str = "grounded_v14";

/// Benchmark LLM/VLM/audio model the tuned stages were calibrated on (kept on pinned runs).
pub const FIXED_LLM_MODEL: &str = "google/gemini-3-flash-preview";

/// Benchmark System One Decision Model (TypeSafe Jev via OpenRouter Decisions API, kept on pinned runs).
pub const FIXED_DECISION_MODEL: &str = "typesafe/jev-1.14";

#[derive(Debug, Clone)]
pub struct GroundedV14Config {
    pub v12: GroundedV12Config,
    pub enable_jev_pipeline: bool,
    pub max_chars: usize,
    pub max_entities: usize,
    pub thresholds: decision::DecisionThresholds,
    /// Stage 2B recall audit on `Independent` collections (`grounded_v14` keeps it on).
    pub independent_recall: bool,
}

impl Default for GroundedV14Config {
    fn default() -> Self {
        let mut v12 = GroundedV12Config::default();
        // Strictly pin every generative model slot in v12 to google/gemini-3-flash-preview.
        v12.v11.v10.v9.v8.v7.v6.v5.prose_model = Some(FIXED_LLM_MODEL.to_string());
        v12.v11.v10.v9.v8.v7.v6.v5.critic_model = Some(FIXED_LLM_MODEL.to_string());
        v12.v11.v10.v9.v8.v7.v6.v5.small_model = Some(FIXED_LLM_MODEL.to_string());
        v12.v11.v10.v9.v8.v7.v6.v5.audio_model = Some(FIXED_LLM_MODEL.to_string());
        v12.v11.v10.v9.v8.v7.v6.v5.tie_break_model = Some(FIXED_LLM_MODEL.to_string());
        let max_chars = v12.adjudicate_max_chars;
        Self {
            v12,
            enable_jev_pipeline: true,
            max_chars,
            max_entities: 80,
            thresholds: decision::DecisionThresholds::default(),
            independent_recall: true,
        }
    }
}

pub struct GroundedV14Strategy {
    cfg: GroundedV14Config,
    v12: GroundedV12Strategy,
    prices: PriceTable,
    stats: Mutex<Vec<DocStats>>,
}

impl Default for GroundedV14Strategy {
    fn default() -> Self {
        Self::new(GroundedV14Config::default())
    }
}

impl GroundedV14Strategy {
    pub fn new(cfg: GroundedV14Config) -> Self {
        Self {
            v12: GroundedV12Strategy::new(cfg.v12.clone()),
            prices: PriceTable::frozen(),
            cfg,
            stats: Mutex::new(Vec::new()),
        }
    }

    pub fn take_stats(&self) -> Vec<DocStats> {
        let mut out = self.v12.take_stats();
        if let Ok(mut s) = self.stats.lock() {
            out.extend(s.drain(..));
        }
        out
    }

    pub fn config(&self) -> &GroundedV14Config {
        &self.cfg
    }

    /// Returns true if this input should take the inherited `grounded_v12` fast/multimodal path
    /// (images, audio, video, non-strict/auto schema, long docs, structured tables, or 100%-symbolic).
    pub(crate) fn should_delegate_to_v12(
        &self,
        input: &PreprocessedInput,
        options: &ExtractionOptions,
        text: &str,
    ) -> bool {
        if input.modality != Modality::Text || !self.cfg.enable_jev_pipeline {
            return true;
        }
        if input.chunks.len() > 1
            || input
                .chunks
                .iter()
                .any(|c| !c.images.is_empty() || c.audio.is_some() || !c.provenance.doc.is_empty())
        {
            return true;
        }
        if options.schema_mode != SchemaMode::Strict {
            return true;
        }
        let Some(ref schema) = options.ontology_schema else {
            return true;
        };
        if text.trim().is_empty() || text.chars().count() > self.cfg.max_chars {
            return true;
        }
        if structured_ext::detect_and_parse_extended(text, &input.detected_mime).is_some() {
            return true;
        }
        let (raw_sents, _) = glean::sentences(text);
        if raw_sents.is_empty() {
            return true;
        }
        let sents: Vec<(&str, usize)> = raw_sents
            .iter()
            .filter_map(|s| {
                let t = s.trim();
                (!t.is_empty()).then_some((t, 0usize))
            })
            .collect();
        !sents.is_empty()
            && symbolic::extract_sentences(&sents, schema)
                .outcomes
                .iter()
                .all(|o| *o != SentenceOutcome::Residual)
    }

    pub(crate) fn record_usage_llm(
        &self,
        ir: &mut OntologyIR,
        ctx: &PipelineContext,
        model_used: &str,
        prompt_tokens: u64,
        cached_tokens: u64,
        completion_tokens: u64,
        reported_cost_usd: Option<f64>,
    ) {
        ctx.metrics
            .record_ai_call(prompt_tokens, completion_tokens, true);
        let cost = self
            .prices
            .cost(model_used, prompt_tokens, cached_tokens, completion_tokens)
            .or(reported_cost_usd)
            .unwrap_or(0.0);
        ctx.metrics.record_route(Route::Small.as_str());
        ctx.metrics.record_cost(cost);
        let m = &mut ir.meta;
        m.ai_calls = Some(m.ai_calls.unwrap_or(0) + 1);
        m.tokens_in = Some(m.tokens_in.unwrap_or(0) + prompt_tokens);
        m.tokens_out = Some(m.tokens_out.unwrap_or(0) + completion_tokens);
        m.cost_usd = Some(m.cost_usd.unwrap_or(0.0) + cost);
    }

    pub(crate) async fn call_jev(
        &self,
        req: StructuredDecisionRequest,
        ir: &mut OntologyIR,
        ctx: &PipelineContext,
    ) -> Option<StructuredDecisionResponse> {
        if ctx.provider.routes_backbone() && ctx.provider.decision_model().is_none() {
            // No Decisions API for this request: the calibrated stage is skipped and the
            // caller keeps its LLM-only result.
            return None;
        }
        let resp = {
            let _permit = match ctx.ai_semaphore.acquire().await {
                Ok(p) => p,
                Err(_) => return None,
            };
            ctx.provider.decide_structured(req).await
        };
        match resp {
            Ok(r) => {
                self.record_usage_llm(
                    ir,
                    ctx,
                    &r.model_used,
                    r.prompt_tokens,
                    r.cached_tokens,
                    r.completion_tokens,
                    r.reported_cost_usd,
                );
                Some(r)
            }
            Err(e) => {
                ctx.metrics.record_ai_call(0, 0, false);
                warn!(
                    strategy = NAME,
                    file = %ctx.filename,
                    error = %e,
                    "grounded_v14 Jev Decisions API call failed; continuing conservatively"
                );
                None
            }
        }
    }

    async fn extract_prose_v14(
        &self,
        input: &PreprocessedInput,
        text: &str,
        schema: &OntologySchema,
        options: &ExtractionOptions,
        ctx: &PipelineContext,
    ) -> Result<OntologyIR> {
        self.extract_prose_moded(input, text, schema, options, ctx)
            .await
            .map(|(ir, _)| ir)
    }

    /// The residual-prose pipeline, also returning the discourse mode Stage 1 chose so a
    /// later strategy can build on the same graph without paying for the router again.
    pub(crate) async fn extract_prose_moded(
        &self,
        input: &PreprocessedInput,
        text: &str,
        schema: &OntologySchema,
        options: &ExtractionOptions,
        ctx: &PipelineContext,
    ) -> Result<(OntologyIR, decision::DiscourseMode)> {
        let t0 = Instant::now();
        let (raw_sents, norm_sents) = glean::sentences(text);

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
        };

        let mut report = decision::V14StageReport::default();

        // Stage 1: Jev Discourse Mode Router (BEFORE extraction!)
        let mode = if decision::is_snippet_heuristic(text, raw_sents.len()) {
            decision::DiscourseMode::Snippet
        } else {
            let req = decision::discourse_router_request(FIXED_DECISION_MODEL, text);
            match self.call_jev(req, &mut ir, ctx).await {
                Some(resp) => decision::parse_discourse_mode(&resp.answers),
                None => decision::DiscourseMode::Coherent,
            }
        };
        report.mode = Some(mode);

        // Stage 2A: Mode-Adaptive Primary Extraction (google/gemini-3-flash-preview)
        // - Coherent: uses the full document-level v12 extractor (strictly pinned to
        //   google/gemini-3-flash-preview: structured extraction + closure_v5 + adjudicate).
        // - Independent / Snippet: uses our mode-specific prompt directly (no cross-sentence
        //   blowup or transitive closure explosion).
        if mode == decision::DiscourseMode::Coherent {
            let jev_calls = ir.meta.ai_calls.unwrap_or(0);
            let jev_in = ir.meta.tokens_in.unwrap_or(0);
            let jev_out = ir.meta.tokens_out.unwrap_or(0);
            let jev_cost = ir.meta.cost_usd.unwrap_or(0.0);
            let mut v12_ir = self.v12.extract(input, options, ctx).await?;
            v12_ir.meta.extraction_strategy = NAME.to_string();
            v12_ir.meta.ai_calls = Some(v12_ir.meta.ai_calls.unwrap_or(0) + jev_calls);
            v12_ir.meta.tokens_in = Some(v12_ir.meta.tokens_in.unwrap_or(0) + jev_in);
            v12_ir.meta.tokens_out = Some(v12_ir.meta.tokens_out.unwrap_or(0) + jev_out);
            v12_ir.meta.cost_usd = Some(v12_ir.meta.cost_usd.unwrap_or(0.0) + jev_cost);
            ir = v12_ir;
        } else {
            let primary_ver = match mode {
                decision::DiscourseMode::Independent => {
                    extract::PROMPT_VERSION_EXTRACT_INDEPENDENT_V14
                }
                decision::DiscourseMode::Snippet => extract::PROMPT_VERSION_EXTRACT_SNIPPET_V14,
                decision::DiscourseMode::Coherent => unreachable!(),
            };
            let primary_req = CompletionRequest {
                max_tokens: None,
                modality: Modality::Text,
                system_prompt: format!(
                    "[{primary_ver}]\n{}",
                    extract::primary_system_prompt(schema, mode)
                ),
                user_prompt: extract::primary_user_prompt(&raw_sents),
                images: vec![],
                audio: None,
                json_schema: None,
                model_override: Some(FIXED_LLM_MODEL.to_string()),
                temperature: Some(0.0),
            };
            let primary_resp = {
                let _permit = ctx
                    .ai_semaphore
                    .acquire()
                    .await
                    .map_err(|_| EngineError::Internal("AI semaphore closed".to_string()))?;
                ctx.provider.complete(primary_req).await
            };
            let parsed_primary = match primary_resp {
                Ok(r) => {
                    self.record_usage_llm(
                        &mut ir,
                        ctx,
                        &r.model_used,
                        r.prompt_tokens,
                        r.cached_tokens,
                        r.completion_tokens,
                        r.reported_cost_usd,
                    );
                    extract::parse_primary(&r.content)
                }
                Err(e) => {
                    ctx.metrics.record_ai_call(0, 0, false);
                    return Err(e);
                }
            };

            if parsed_primary.entities.is_empty() && ctx.provider.name() != "openrouter" {
                let mut v12_ir = self.v12.extract(input, options, ctx).await?;
                v12_ir.meta.extraction_strategy = NAME.to_string();
                return Ok((v12_ir, mode));
            }

            ir = extract::build_grounded_ir(
                ir,
                schema,
                &raw_sents,
                &norm_sents,
                mode,
                &parsed_primary,
            );
        }

        // Stage 2B: Mode-Adaptive Recall & Relation Audit (google/gemini-3-flash-preview)
        let mut recall_delta = decision::ParsedRecallDelta::default();
        if mode == decision::DiscourseMode::Coherent
            || (mode == decision::DiscourseMode::Independent && self.cfg.independent_recall)
        {
            let mut order: Vec<(usize, usize)> = ir
                .entities
                .iter()
                .enumerate()
                .filter_map(|(i, e)| {
                    glean::mention_sentences(&norm_sents, e)
                        .first()
                        .map(|&first| (first, i))
                })
                .collect();
            order.sort_unstable();
            order.truncate(self.cfg.max_entities);
            let ent_order: Vec<usize> = order.into_iter().map(|(_, i)| i).collect();
            let pos: HashMap<&str, usize> = ent_order
                .iter()
                .enumerate()
                .map(|(k, &i)| (ir.entities[i].id.as_str(), k))
                .collect();
            let listed_ents: Vec<(String, String, Vec<String>)> = ent_order
                .iter()
                .map(|&i| {
                    let e = &ir.entities[i];
                    (
                        e.entity_type.clone(),
                        glean::entity_name(e),
                        e.aliases.clone(),
                    )
                })
                .collect();
            let mut listed_rels: Vec<(String, usize, usize)> = Vec::new();
            for r in &ir.relations {
                if let (Some(&si), Some(&ti)) =
                    (pos.get(r.source_id.as_str()), pos.get(r.target_id.as_str()))
                {
                    listed_rels.push((r.relation_type.clone(), si, ti));
                }
            }

            let include_rels =
                mode == decision::DiscourseMode::Coherent && !schema.relation_types.is_empty();
            let (prompt_ver, sys_prompt) = if mode == decision::DiscourseMode::Coherent {
                (
                    decision::PROMPT_VERSION_RECALL_COHERENT_V14,
                    decision::coherent_recall_system_prompt(schema),
                )
            } else {
                (
                    decision::PROMPT_VERSION_RECALL_INDEPENDENT_V14,
                    decision::independent_recall_system_prompt(schema),
                )
            };
            let recall_req = CompletionRequest {
                max_tokens: None,
                modality: Modality::Text,
                system_prompt: format!("[{prompt_ver}]\n{sys_prompt}"),
                user_prompt: decision::recall_user_prompt(
                    &raw_sents,
                    &listed_ents,
                    &listed_rels,
                    include_rels,
                ),
                images: vec![],
                audio: None,
                json_schema: None,
                model_override: Some(FIXED_LLM_MODEL.to_string()),
                temperature: Some(0.0),
            };
            let recall_resp = {
                let _permit = ctx
                    .ai_semaphore
                    .acquire()
                    .await
                    .map_err(|_| EngineError::Internal("AI semaphore closed".to_string()))?;
                ctx.provider.complete(recall_req).await
            };
            match recall_resp {
                Ok(r) => {
                    self.record_usage_llm(
                        &mut ir,
                        ctx,
                        &r.model_used,
                        r.prompt_tokens,
                        r.cached_tokens,
                        r.completion_tokens,
                        r.reported_cost_usd,
                    );
                    recall_delta = decision::parse_recall_delta(&r.content);
                }
                Err(e) => {
                    ctx.metrics.record_ai_call(0, 0, false);
                    warn!(
                        strategy = NAME,
                        file = %ctx.filename,
                        error = %e,
                        "grounded_v14 recall pass failed; continuing with primary entities"
                    );
                }
            }
        }

        // Filter newly proposed +E to verbatim grounded, non-duplicate candidates.
        let mut known_names: HashSet<String> = HashSet::new();
        for e in &ir.entities {
            known_names.insert(decision::norm_name(&glean::entity_name(e)));
            for a in &e.aliases {
                known_names.insert(decision::norm_name(a));
            }
        }
        let mut new_ent_candidates: Vec<(String, String)> = Vec::new();
        for (ty, name) in recall_delta.add_entities {
            let nn = decision::norm_name(&name);
            if nn.is_empty() || known_names.contains(&nn) {
                continue;
            }
            if decision::is_grounded_name(&norm_sents, &name).is_some() {
                known_names.insert(nn);
                new_ent_candidates.push((ty, name));
            }
        }

        // Stage 3A: Jev Calibrated Entity Classifier (existing + new candidates)
        let existing_ent_indices: Vec<usize> =
            (0..ir.entities.len().min(self.cfg.max_entities)).collect();
        let mut ent_candidates: Vec<(usize, String, String)> = Vec::new();
        for (k, &eidx) in existing_ent_indices.iter().enumerate() {
            let e = &ir.entities[eidx];
            ent_candidates.push((k, e.entity_type.clone(), glean::entity_name(e)));
        }
        for (j, (ty, name)) in new_ent_candidates.iter().enumerate() {
            ent_candidates.push((existing_ent_indices.len() + j, ty.clone(), name.clone()));
        }

        if !ent_candidates.is_empty() && !schema.entity_types.is_empty() {
            let reqs = decision::entity_classifier_requests(
                FIXED_DECISION_MODEL,
                text,
                schema,
                &ent_candidates,
            );
            let mut all_ent_answers: BTreeMap<String, StructuredDecisionAnswer> = BTreeMap::new();
            for req in reqs {
                if let Some(resp) = self.call_jev(req, &mut ir, ctx).await {
                    all_ent_answers.extend(resp.answers);
                }
            }
            if !all_ent_answers.is_empty() {
                decision::apply_entity_decisions(
                    &mut ir,
                    schema,
                    &norm_sents,
                    &raw_sents,
                    mode,
                    &existing_ent_indices,
                    &new_ent_candidates,
                    &all_ent_answers,
                    &self.cfg.thresholds,
                    &mut report,
                );
            }
        }

        // Clean up any relation invalidated by entity retyping before closure & relation verification.
        extract::enforce_strict_grounding(&mut ir, schema, &norm_sents, mode);

        // Stage 3B: Discourse-Aware Deterministic Closure (Coherent mode ONLY)
        let closure_added = if mode == decision::DiscourseMode::Coherent {
            extract::apply_coherent_closure(&mut ir, schema, &raw_sents, &norm_sents)
        } else {
            0
        };

        // Stage 3C: Jev Calibrated Relation Verifier
        if !schema.relation_types.is_empty() {
            if mode == decision::DiscourseMode::Independent {
                decision::prune_cross_sentence_relations(&mut ir, &norm_sents, &mut report);
            }

            let proposed_resolved = if mode == decision::DiscourseMode::Coherent {
                decision::resolve_proposed_relations(
                    &ir,
                    schema,
                    &norm_sents,
                    &recall_delta.add_relations,
                )
            } else {
                Vec::new()
            };

            let id_to_name: HashMap<&str, String> = ir
                .entities
                .iter()
                .map(|e| (e.id.as_str(), glean::entity_name(e)))
                .collect();
            let existing_rel_count = ir.relations.len();
            let mut rel_candidates: Vec<(usize, String, String, String)> = Vec::new();
            for (k, r) in ir.relations.iter().enumerate() {
                let sn = id_to_name
                    .get(r.source_id.as_str())
                    .cloned()
                    .unwrap_or_default();
                let tn = id_to_name
                    .get(r.target_id.as_str())
                    .cloned()
                    .unwrap_or_default();
                rel_candidates.push((k, r.relation_type.clone(), sn, tn));
            }
            for (j, (rt, _sid, _tid, sn, tn, _sidx)) in proposed_resolved.iter().enumerate() {
                rel_candidates.push((existing_rel_count + j, rt.clone(), sn.clone(), tn.clone()));
            }

            let mut jev_rel_prob_by_key: HashMap<(String, String, String), f64> = HashMap::new();
            if !rel_candidates.is_empty() {
                let reqs = decision::relation_verifier_requests(
                    FIXED_DECISION_MODEL,
                    text,
                    schema,
                    &rel_candidates,
                );
                let mut all_rel_answers: BTreeMap<String, StructuredDecisionAnswer> =
                    BTreeMap::new();
                for req in reqs {
                    if let Some(resp) = self.call_jev(req, &mut ir, ctx).await {
                        all_rel_answers.extend(resp.answers);
                    }
                }
                for (k, r) in ir.relations.iter().enumerate() {
                    if let Some(p) = all_rel_answers
                        .get(&format!("r_{k}"))
                        .and_then(|a| a.as_noul())
                    {
                        jev_rel_prob_by_key.insert(
                            (
                                r.relation_type.clone(),
                                r.source_id.clone(),
                                r.target_id.clone(),
                            ),
                            p,
                        );
                    }
                }
                if !all_rel_answers.is_empty() {
                    decision::apply_relation_decisions(
                        &mut ir,
                        &raw_sents,
                        mode,
                        existing_rel_count,
                        &proposed_resolved,
                        &all_rel_answers,
                        &self.cfg.thresholds,
                        &mut report,
                    );
                }
            }

            // Re-run Coherent closure after +R additions so newly recovered direct links
            // propagate cleanly within the 3-sentence grounding window.
            if mode == decision::DiscourseMode::Coherent && report.added_relations > 0 {
                let _ = extract::apply_coherent_closure(&mut ir, schema, &raw_sents, &norm_sents);
            }

            // Stage 3D: Same-Sentence Relation Precision Critic (google/gemini-3-flash-preview)
            // on Snippet mode to prune speculative/indirect relations.
            if mode == decision::DiscourseMode::Snippet && !ir.relations.is_empty() {
                let pos: HashMap<&str, usize> = ir
                    .entities
                    .iter()
                    .enumerate()
                    .map(|(k, e)| (e.id.as_str(), k))
                    .collect();
                let listed_ents: Vec<(String, String, Vec<String>)> = ir
                    .entities
                    .iter()
                    .map(|e| {
                        (
                            e.entity_type.clone(),
                            glean::entity_name(e),
                            e.aliases.clone(),
                        )
                    })
                    .collect();
                let mut rel_map: Vec<usize> = Vec::new();
                let mut listed_rels: Vec<(String, usize, usize)> = Vec::new();
                for (ri, r) in ir.relations.iter().enumerate() {
                    if let (Some(&si), Some(&ti)) =
                        (pos.get(r.source_id.as_str()), pos.get(r.target_id.as_str()))
                    {
                        rel_map.push(ri);
                        listed_rels.push((r.relation_type.clone(), si, ti));
                    }
                }
                if !listed_rels.is_empty() {
                    let critic_req = CompletionRequest {
                        max_tokens: None,
                        modality: Modality::Text,
                        system_prompt: format!(
                            "[{}]\n{}",
                            decision::PROMPT_VERSION_REL_CRITIC_V14,
                            decision::relation_critic_system_prompt(schema, mode)
                        ),
                        user_prompt: decision::recall_user_prompt(
                            &raw_sents,
                            &listed_ents,
                            &listed_rels,
                            true,
                        ),
                        images: vec![],
                        audio: None,
                        json_schema: None,
                        model_override: Some(FIXED_LLM_MODEL.to_string()),
                        temperature: Some(0.0),
                    };
                    let critic_resp = {
                        let _permit = ctx.ai_semaphore.acquire().await.map_err(|_| {
                            EngineError::Internal("AI semaphore closed".to_string())
                        })?;
                        ctx.provider.complete(critic_req).await
                    };
                    if let Ok(r) = critic_resp {
                        self.record_usage_llm(
                            &mut ir,
                            ctx,
                            &r.model_used,
                            r.prompt_tokens,
                            r.cached_tokens,
                            r.completion_tokens,
                            r.reported_cost_usd,
                        );
                        let flagged = decision::parse_critic_removals(&r.content);
                        if !flagged.is_empty() {
                            let drop_indices: HashSet<usize> = flagged
                                .into_iter()
                                .filter_map(|k| rel_map.get(k).copied())
                                .collect();
                            let mut keep = Vec::with_capacity(ir.relations.len());
                            for (ri, rel) in ir.relations.drain(..).enumerate() {
                                let p_jev = jev_rel_prob_by_key
                                    .get(&(
                                        rel.relation_type.clone(),
                                        rel.source_id.clone(),
                                        rel.target_id.clone(),
                                    ))
                                    .copied()
                                    .unwrap_or(0.0);
                                if drop_indices.contains(&ri) {
                                    ir.held.push(crate::ir::HeldFact {
                                        ends: Default::default(),
                                        detail: None,
                                        kind: "relation".to_string(),
                                        fact_type: rel.relation_type.clone(),
                                        name: format!("{} -> {}", rel.source_id, rel.target_id),
                                        reason: crate::ir::HeldReason::LowAgreement,
                                        confidence: Some(p_jev as f32),
                                        provenance: rel.provenance.first().cloned(),
                                    });
                                    report.jev_pruned_relations += 1;
                                } else {
                                    keep.push(rel);
                                }
                            }
                            ir.relations = keep;
                        }
                    }
                }
                // 1-hop transitive WITHIN on Snippet (e.g. City -> State -> Country
                // explicitly stated in the snippet) without compositional blowup.
                let _ = extract::apply_snippet_within_transitivity(
                    &mut ir,
                    schema,
                    &raw_sents,
                    &norm_sents,
                );
            }
        }

        // Stage 4: Deterministic Graph Hygiene & Zero-UFR Grounding Gate
        if mode != decision::DiscourseMode::Coherent {
            if mode == decision::DiscourseMode::Independent {
                let _ = extract::coalesce_contiguous_locations(&mut ir, text);
            }
            let _ = hygiene_v6::apply(&mut ir);
            let _ = boundary_v8::apply(&mut ir, text);
            let _ = prune_v9::apply(&mut ir, text);
            let _ = review_v10::apply(&mut ir, text);
        }
        let _ = review_v11::apply(&mut ir, text, &norm_sents);
        extract::enforce_strict_grounding(&mut ir, schema, &norm_sents, mode);

        ir.meta.elapsed_ms = t0.elapsed().as_millis() as u64;
        if let Ok(mut s) = self.stats.lock() {
            s.push(DocStats {
                candidates: ir.entities.len() + ir.relations.len(),
                ..DocStats::default()
            });
        }

        info!(
            strategy = NAME,
            file = %ctx.filename,
            mode = mode.as_str(),
            entities = ir.entities.len(),
            relations = ir.relations.len(),
            closure_added,
            added_entities = report.added_entities,
            pruned_entities = report.pruned_entities,
            retyped_entities = report.retyped_entities,
            cross_sent_pruned = report.cross_sent_pruned_relations,
            jev_pruned_rels = report.jev_pruned_relations,
            added_relations = report.added_relations,
            elapsed_ms = ir.meta.elapsed_ms,
            "grounded_v14 fixed-model (gemini-3-flash-preview + Jev) pipeline complete"
        );
        Ok((ir, mode))
    }
}

fn rename_strategy(bytes: Vec<u8>) -> Vec<u8> {
    const FROM: &[u8] = b"\"extraction_strategy\":\"grounded_v12\"";
    const TO: &[u8] = b"\"extraction_strategy\":\"grounded_v14\"";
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

impl GroundedV14Strategy {
    /// The benchmark-tuned regimes (see the module docs), on the routed backbone.
    pub(crate) async fn extract_tuned(
        &self,
        input: &PreprocessedInput,
        options: &ExtractionOptions,
        ctx: &PipelineContext,
    ) -> Result<OntologyIR> {
        if input.modality == Modality::Text {
            let text = borrow_full_text(input);
            if !self.should_delegate_to_v12(input, options, &text) {
                let schema = options.ontology_schema.as_ref().unwrap();
                return self
                    .extract_prose_v14(input, &text, schema, options, ctx)
                    .await;
            }
        }
        let mut ir = self.v12.extract(input, options, ctx).await?;
        ir.meta.extraction_strategy = NAME.to_string();
        Ok(ir)
    }
}

#[async_trait]
impl ExtractionStrategy for GroundedV14Strategy {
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
            .v12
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
            .v12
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
    fn pins_all_models_to_fixed_gemini_and_jev() {
        let cfg = GroundedV14Config::default();
        assert_eq!(
            cfg.v12.v11.v10.v9.v8.v7.v6.v5.prose_model.as_deref(),
            Some(FIXED_LLM_MODEL)
        );
        assert_eq!(
            cfg.v12.v11.v10.v9.v8.v7.v6.v5.critic_model.as_deref(),
            Some(FIXED_LLM_MODEL)
        );
        assert_eq!(
            cfg.v12.v11.v10.v9.v8.v7.v6.v5.small_model.as_deref(),
            Some(FIXED_LLM_MODEL)
        );
        assert_eq!(
            cfg.v12.v11.v10.v9.v8.v7.v6.v5.audio_model.as_deref(),
            Some(FIXED_LLM_MODEL)
        );
        assert_eq!(
            cfg.v12.v11.v10.v9.v8.v7.v6.v5.tie_break_model.as_deref(),
            Some(FIXED_LLM_MODEL)
        );
        assert_eq!(FIXED_LLM_MODEL, "google/gemini-3-flash-preview");
        assert!(FIXED_DECISION_MODEL.starts_with("typesafe/jev"));
    }
}
