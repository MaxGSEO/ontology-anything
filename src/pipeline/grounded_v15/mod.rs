//! `grounded_v15`: Fixed-backbone (`google/gemini-3-flash-preview` + TypeSafe `Jev`
//! `typesafe/jev-1.14`) hybrid ontology extraction pipeline with mode-adaptive Gemini
//! candidate-pair recall & relation precision auditing.
//!
//! Keeps the exact same model backbone as `grounded_v14` (`google/gemini-3-flash-preview`
//! for all generative stages, `typesafe/jev-1.14` for all System One decisions) and adds:
//! 1. **Single-line snippet routing fix**: prevents single-paragraph snippets containing
//!    ordinal dates or abbreviations (e.g. `7. November`, `u. a.`) from misrouting to
//!    `Coherent` mode.
//! 2. **Stage 5B — Acronym & foreign-script parenthetical split (`Independent`)**:
//!    splits parenthetical acronyms (`SDI`, `ADQ`, `NDP`) and Hangul/Hanja parentheticals
//!    into standalone entities.
//! 3. **Stage 5C — Location sense & legal-suffix refinement**:
//!    - `Independent`: Jev demonym drop (`P(demonym) >= 0.92`).
//!    - `Snippet`: Jev same-place merge (`P >= 0.90`) + zero-call legal-suffix alias
//!      enrichment (`Alibaba Group Holding Limited` -> alias `Alibaba Group`).
//! 4. **Stage 5D — Mode-adaptive Gemini candidate-pair recall & relation precision audit**:
//!    enumerates unlinked in-window schema-compatible pairs (`+C<n>`) and existing relations
//!    (`-R<n>`) in one `google/gemini-3-flash-preview` call per mode, followed by coherent
//!    closure propagation (`Coherent`) and Stage 6 zero-UFR grounding enforcement.
//!
//! Non-prose inputs (structured tables, media, symbolic-only text) take v14's path unchanged.

pub mod audit;
pub mod entities;
pub mod pair_recall;
pub mod prompts;

use async_trait::async_trait;
use std::collections::{BTreeMap, HashMap};
use std::io::Write;
use std::path::PathBuf;
use std::time::Instant;
use tracing::{info, warn};

use crate::error::{EngineError, Result};
use crate::ir::{
    ExtractionMeta, Modality, OntologyIR, Passage, ProposedExtensions, SourceMetadata,
};
use crate::pipeline::grounded_v10::review as review_v10;
use crate::pipeline::grounded_v11::review as review_v11;
use crate::pipeline::grounded_v14::decision::{self, DiscourseMode};
use crate::pipeline::grounded_v14::{
    extract as extract_v14, GroundedV14Config, GroundedV14Strategy, FIXED_DECISION_MODEL,
    FIXED_LLM_MODEL,
};
use crate::pipeline::grounded_v2::{DocStats, Route};
use crate::pipeline::grounded_v5::borrow_full_text;
use crate::pipeline::grounded_v6::hygiene as hygiene_v6;
use crate::pipeline::grounded_v7::glean::{self, entity_name};
use crate::pipeline::grounded_v8::boundary as boundary_v8;
use crate::pipeline::grounded_v9::prune as prune_v9;
use crate::pipeline::{backbone, schema_driven, ExtractionStrategy, PipelineContext};
use crate::preprocess::PreprocessedInput;
use crate::provider::{CompletionRequest, StructuredDecisionAnswer};
use crate::schema::{ExtractionOptions, OntologySchema};

pub const NAME: &str = "grounded_v15";

#[derive(Debug, Clone)]
pub struct GroundedV15Config {
    pub v14: GroundedV14Config,
    /// Use dual-prompt `Coherent` ensemble (v14 Coherent + native Coherent) on the same backbone.
    pub coherent_ensemble: bool,
    /// Use v15's refined `Independent` Stage 2A primary prompt.
    pub v15_independent_prompt: bool,
    /// Extract each sentence of an `Independent` document in its own focused call.
    pub per_sentence_independent: bool,
    /// Use v15's refined `Snippet` Stage 2A primary prompt (without post-critic transitivity blowup).
    pub v15_snippet_prompt: bool,
    /// Stage 5B: split acronym & CJK parenthetical aliases into own entities (`Independent`).
    pub acronym_split: bool,
    /// Stage 5C: drop Locations Jev reads as demonyms (`Independent`).
    pub demonym_drop: bool,
    pub demonym_drop_min: f64,
    /// Stage 5C: drop degree-0 Locations Jev reads as demonyms (`Snippet`).
    pub snippet_demonym_drop: bool,
    /// Stage 5C: merge Location pairs Jev reads as one place (`Snippet`).
    pub same_place_merge: bool,
    pub same_place_min: f64,
    pub same_place_max_pairs: usize,
    /// Stage 5C: add verbatim legal-suffix stem aliases (`Snippet`).
    pub legal_suffix_aliases: bool,
    /// Stage 5D: Gemini candidate-pair recall + relation precision audit.
    pub gemini_audit_coherent: bool,
    pub gemini_audit_independent: bool,
    pub gemini_audit_snippet: bool,
    /// When true, Stage 5D only applies `-R` drops (no `+C` additions) for that mode.
    pub audit_drop_only_coherent: bool,
    pub audit_drop_only_independent: bool,
    pub audit_drop_only_snippet: bool,
    pub audit_max_cands_coherent: usize,
    pub audit_max_cands_independent: usize,
    pub audit_max_cands_snippet: usize,
    /// Stage 5E: Korean NER boundary & type refiner (`Independent` + Hangul only).
    pub ko_boundary_refine: bool,
    /// Stage 5F: Evidence-grounded CoT relation recovery + Jev consensus (`Coherent` only).
    pub coherent_cot_recall: bool,
    /// Stage 5G: Entity-conditioned per-sentence relation extractor (`Independent` non-Hangul).
    pub sent_rel_ind: bool,
    /// Stage 5H: Entity-conditioned core relation extractor (`Snippet`).
    pub snippet_rel_ext: bool,
    /// Legacy Stage 5A Jev pair recall (off by default in v15; kept for ablation).
    pub pair_recall: bool,
    pub pair_types_coherent: Vec<String>,
    pub pair_types_independent: Vec<String>,
    pub pair_types_snippet: Vec<String>,
    pub pair_max: usize,
    pub pair_threshold: HashMap<String, f64>,
    pub verify_types: HashMap<String, Vec<String>>,
    pub keep_threshold: HashMap<String, f64>,
    pub pair_world: HashMap<String, bool>,
    pub dump: Option<PathBuf>,
}

fn strings(v: &[&str]) -> Vec<String> {
    v.iter().map(|s| s.to_string()).collect()
}

impl Default for GroundedV15Config {
    fn default() -> Self {
        let mut v14 = GroundedV14Config::default();
        // Keep v14's Independent Gemini recall audit ON (KLUE-NER depends on it).
        v14.independent_recall = true;
        // Fix v14's overly strict 0.92 Independent keep threshold (which dropped all LOCATED_IN).
        // Keep v14's Snippet entity drop threshold (0.20) to preserve Snippet entity recall.
        v14.thresholds.existing_rel_keep_independent = 0.08;
        let mut pair_threshold = HashMap::new();
        pair_threshold.insert("coherent:WITHIN".to_string(), 0.80);
        let mut pair_world = HashMap::new();
        pair_world.insert("coherent".to_string(), true);
        Self {
            v14,
            coherent_ensemble: false,
            v15_independent_prompt: false,
            per_sentence_independent: true,
            v15_snippet_prompt: false,
            acronym_split: true,
            demonym_drop: true,
            demonym_drop_min: 0.92,
            snippet_demonym_drop: false,
            same_place_merge: true,
            same_place_min: 0.90,
            same_place_max_pairs: 40,
            legal_suffix_aliases: true,
            gemini_audit_coherent: true,
            gemini_audit_independent: true,
            gemini_audit_snippet: true,
            audit_drop_only_coherent: true,
            audit_drop_only_independent: true,
            audit_drop_only_snippet: true,
            audit_max_cands_coherent: 50,
            audit_max_cands_independent: 40,
            audit_max_cands_snippet: 30,
            ko_boundary_refine: false,
            coherent_cot_recall: true,
            sent_rel_ind: true,
            snippet_rel_ext: false,
            pair_recall: true,
            pair_types_coherent: strings(&["WITHIN"]),
            pair_types_independent: Vec::new(),
            pair_types_snippet: Vec::new(),
            pair_max: 80,
            pair_threshold,
            verify_types: HashMap::new(),
            keep_threshold: HashMap::new(),
            pair_world,
            dump: None,
        }
    }
}

impl GroundedV15Config {
    fn pair_types(&self, mode: DiscourseMode) -> Vec<&str> {
        let v = match mode {
            DiscourseMode::Coherent => &self.pair_types_coherent,
            DiscourseMode::Independent => &self.pair_types_independent,
            DiscourseMode::Snippet => &self.pair_types_snippet,
        };
        v.iter().map(String::as_str).collect()
    }

    fn verify_types(&self, mode: DiscourseMode) -> Vec<&str> {
        self.verify_types
            .get(mode.as_str())
            .map(|v| v.iter().map(String::as_str).collect())
            .unwrap_or_default()
    }

    fn keep(&self, mode: DiscourseMode, rel: &str) -> f64 {
        self.keep_threshold
            .get(&format!("{}:{rel}", mode.as_str()))
            .or_else(|| self.keep_threshold.get(mode.as_str()))
            .copied()
            .unwrap_or(0.0)
    }

    fn threshold(&self, mode: DiscourseMode, rel: &str) -> f64 {
        self.pair_threshold
            .get(&format!("{}:{rel}", mode.as_str()))
            .or_else(|| self.pair_threshold.get(mode.as_str()))
            .copied()
            .unwrap_or(1.1)
    }

    /// Dev ablations: `-<stage>` turns a stage off, `+<lever>` turns a lever on.
    pub fn apply_levers(&mut self, levers: &str) {
        for n in levers.split(',').map(str::trim) {
            if let Some((k, v)) = n.split_once('=') {
                let v: f64 = v.parse().unwrap_or(f64::NAN);
                match k {
                    "t_demonym" => self.demonym_drop_min = v,
                    "t_merge" => self.same_place_min = v,
                    "t_rel_ind" => self.v14.thresholds.existing_rel_keep_independent = v,
                    "t_rel_snip" => self.v14.thresholds.existing_rel_keep_snippet = v,
                    "t_rel_coh" => self.v14.thresholds.existing_rel_keep_coherent = v,
                    "t_ent_snip" => self.v14.thresholds.existing_entity_drop_snippet = v,
                    "t_ent_ind" => self.v14.thresholds.existing_entity_drop_independent = v,
                    "t_ent_coh" => self.v14.thresholds.existing_entity_drop_coherent = v,
                    _ => {}
                }
                continue;
            }
            let on = n.starts_with('+');
            match n.trim_start_matches(['-', '+']) {
                "coherent_ensemble" => self.coherent_ensemble = on,
                "v15_ind_prompt" => self.v15_independent_prompt = on,
                "per_sent_ind" => self.per_sentence_independent = on,
                "v15_snip_prompt" => self.v15_snippet_prompt = on,
                "acronym_split" => self.acronym_split = on,
                "independent_recall" => self.v14.independent_recall = on,
                "demonym_drop" => self.demonym_drop = on,
                "snippet_demonym_drop" => self.snippet_demonym_drop = on,
                "same_place_merge" => self.same_place_merge = on,
                "legal_suffix_aliases" => self.legal_suffix_aliases = on,
                "audit_coherent" => self.gemini_audit_coherent = on,
                "audit_independent" => self.gemini_audit_independent = on,
                "audit_snippet" => self.gemini_audit_snippet = on,
                "drop_only_coherent" => self.audit_drop_only_coherent = on,
                "drop_only_independent" => self.audit_drop_only_independent = on,
                "drop_only_snippet" => self.audit_drop_only_snippet = on,
                "ko_boundary" => self.ko_boundary_refine = on,
                "coherent_cot" => self.coherent_cot_recall = on,
                "sent_rel_ind" => self.sent_rel_ind = on,
                "snippet_rel_ext" => self.snippet_rel_ext = on,
                "pair_recall" => self.pair_recall = on,
                _ => {}
            }
        }
    }
}

/// Fixed snippet heuristic: a single-paragraph text (1 non-empty line, <= 1600 chars)
/// is always a `Snippet`, even if ordinal dates/abbreviations create >6 naive period splits.
pub fn is_snippet_heuristic_v15(text: &str, sentence_count: usize) -> bool {
    if sentence_count <= 2 {
        return true;
    }
    let non_empty_lines = text.lines().filter(|l| !l.trim().is_empty()).count();
    non_empty_lines <= 1 && text.chars().count() <= 1600
}

pub struct GroundedV15Strategy {
    cfg: GroundedV15Config,
    v14: GroundedV14Strategy,
}

impl Default for GroundedV15Strategy {
    fn default() -> Self {
        Self::new(GroundedV15Config::default())
    }
}

impl GroundedV15Strategy {
    pub fn new(cfg: GroundedV15Config) -> Self {
        Self {
            v14: GroundedV14Strategy::new(cfg.v14.clone()),
            cfg,
        }
    }

    pub fn take_stats(&self) -> Vec<DocStats> {
        self.v14.take_stats()
    }

    pub fn config(&self) -> &GroundedV15Config {
        &self.cfg
    }

    /// Run `Snippet` extraction directly when v15's fixed snippet heuristic catches a
    /// single-line snippet that v14's `sentence_count <= 6` check would have misrouted.
    async fn extract_snippet_direct(
        &self,
        text: &str,
        schema: &OntologySchema,
        options: &ExtractionOptions,
        ctx: &PipelineContext,
    ) -> Result<OntologyIR> {
        let t0 = Instant::now();
        let (raw_sents, norm_sents) = glean::sentences(text);
        let mode = DiscourseMode::Snippet;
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

        let (primary_ver, primary_sys) = if self.cfg.v15_snippet_prompt {
            (
                prompts::PROMPT_VERSION_EXTRACT_SNIPPET_V15,
                prompts::snippet_primary_system_prompt(schema),
            )
        } else {
            (
                extract_v14::PROMPT_VERSION_EXTRACT_SNIPPET_V14,
                extract_v14::primary_system_prompt(schema, mode),
            )
        };
        let primary_req = CompletionRequest {
            max_tokens: None,
            modality: Modality::Text,
            system_prompt: format!("[{primary_ver}]\n{primary_sys}"),
            user_prompt: extract_v14::primary_user_prompt(&raw_sents),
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
        }?;
        self.v14.record_usage_llm(
            &mut ir,
            ctx,
            &primary_resp.model_used,
            primary_resp.prompt_tokens,
            primary_resp.cached_tokens,
            primary_resp.completion_tokens,
            primary_resp.reported_cost_usd,
        );
        let parsed = extract_v14::parse_primary(&primary_resp.content);
        ir = extract_v14::build_grounded_ir(ir, schema, &raw_sents, &norm_sents, mode, &parsed);

        let mut report = decision::V14StageReport::default();
        let existing_ent_indices: Vec<usize> =
            (0..ir.entities.len().min(self.cfg.v14.max_entities)).collect();
        let ent_candidates: Vec<(usize, String, String)> = existing_ent_indices
            .iter()
            .enumerate()
            .map(|(k, &eidx)| {
                let e = &ir.entities[eidx];
                (k, e.entity_type.clone(), entity_name(e))
            })
            .collect();
        if !ent_candidates.is_empty() && !schema.entity_types.is_empty() {
            let reqs = decision::entity_classifier_requests(
                FIXED_DECISION_MODEL,
                text,
                schema,
                &ent_candidates,
            );
            let answers = self.ask_jev(reqs, &mut ir, ctx).await;
            if !answers.is_empty() {
                decision::apply_entity_decisions(
                    &mut ir,
                    schema,
                    &norm_sents,
                    &raw_sents,
                    mode,
                    &existing_ent_indices,
                    &[],
                    &answers,
                    &self.cfg.v14.thresholds,
                    &mut report,
                );
            }
        }
        extract_v14::enforce_strict_grounding(&mut ir, schema, &norm_sents, mode);

        if !schema.relation_types.is_empty() && !ir.relations.is_empty() {
            let id_to_name: HashMap<&str, String> = ir
                .entities
                .iter()
                .map(|e| (e.id.as_str(), entity_name(e)))
                .collect();
            let rel_candidates: Vec<(usize, String, String, String)> = ir
                .relations
                .iter()
                .enumerate()
                .map(|(k, r)| {
                    (
                        k,
                        r.relation_type.clone(),
                        id_to_name
                            .get(r.source_id.as_str())
                            .cloned()
                            .unwrap_or_default(),
                        id_to_name
                            .get(r.target_id.as_str())
                            .cloned()
                            .unwrap_or_default(),
                    )
                })
                .collect();
            let reqs = decision::relation_verifier_requests(
                FIXED_DECISION_MODEL,
                text,
                schema,
                &rel_candidates,
            );
            let answers = self.ask_jev(reqs, &mut ir, ctx).await;
            if !answers.is_empty() {
                let rel_count = ir.relations.len();
                decision::apply_relation_decisions(
                    &mut ir,
                    &raw_sents,
                    mode,
                    rel_count,
                    &[],
                    &answers,
                    &self.cfg.v14.thresholds,
                    &mut report,
                );
            }
        }

        // Stage 3D: Same-Sentence Relation Precision Critic on Snippet
        if !schema.relation_types.is_empty() && !ir.relations.is_empty() {
            let pos: HashMap<&str, usize> = ir
                .entities
                .iter()
                .enumerate()
                .map(|(k, e)| (e.id.as_str(), k))
                .collect();
            let listed_ents: Vec<(String, String, Vec<String>)> = ir
                .entities
                .iter()
                .map(|e| (e.entity_type.clone(), entity_name(e), e.aliases.clone()))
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
                    let _permit =
                        ctx.ai_semaphore.acquire().await.map_err(|_| {
                            EngineError::Internal("AI semaphore closed".to_string())
                        })?;
                    ctx.provider.complete(critic_req).await
                };
                if let Ok(r) = critic_resp {
                    self.v14.record_usage_llm(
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
                        let drop_indices: std::collections::HashSet<usize> = flagged
                            .into_iter()
                            .filter_map(|k| rel_map.get(k).copied())
                            .collect();
                        let mut keep = Vec::with_capacity(ir.relations.len());
                        for (ri, rel) in ir.relations.drain(..).enumerate() {
                            if !drop_indices.contains(&ri) {
                                keep.push(rel);
                            }
                        }
                        ir.relations = keep;
                    }
                }
            }
        }

        let _ = hygiene_v6::apply(&mut ir);
        let _ = boundary_v8::apply(&mut ir, text);
        let _ = prune_v9::apply(&mut ir, text);
        let _ = review_v10::apply(&mut ir, text);
        let _ = review_v11::apply(&mut ir, text, &norm_sents);
        extract_v14::enforce_strict_grounding(&mut ir, schema, &norm_sents, mode);
        ir.meta.elapsed_ms = t0.elapsed().as_millis() as u64;
        Ok(ir)
    }

    /// Refined `Independent` extraction pipeline using v15's sharper prompt (fixes `SUBSIDIARY_OF`
    /// coalition/merger FPs, `LOCATED_IN` recall, and Korean boundary rules at the source).
    async fn extract_independent_v15(
        &self,
        text: &str,
        schema: &OntologySchema,
        options: &ExtractionOptions,
        ctx: &PipelineContext,
        router_ir: OntologyIR,
    ) -> Result<OntologyIR> {
        let t0 = Instant::now();
        let (raw_sents, norm_sents) = glean::sentences(text);
        let mode = DiscourseMode::Independent;
        let mut ir = router_ir;
        let mut report = decision::V14StageReport::default();
        report.mode = Some(mode);

        let parsed =
            if self.cfg.per_sentence_independent {
                let has_hangul = text.chars().any(|c| ('\u{AC00}'..='\u{D7A3}').contains(&c));
                let sys = format!(
                    "[{}]\n{}",
                    prompts::PROMPT_VERSION_SENT_INDEPENDENT_V15,
                    prompts::sent_independent_system_prompt(schema, has_hangul)
                );
                let mut merged = extract_v14::ParsedPrimary::default();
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
                    let resp = {
                        let _permit = ctx.ai_semaphore.acquire().await.map_err(|_| {
                            EngineError::Internal("AI semaphore closed".to_string())
                        })?;
                        ctx.provider.complete(req).await
                    }?;
                    self.v14.record_usage_llm(
                        &mut ir,
                        ctx,
                        &resp.model_used,
                        resp.prompt_tokens,
                        resp.cached_tokens,
                        resp.completion_tokens,
                        resp.reported_cost_usd,
                    );
                    let p = extract_v14::parse_primary(&resp.content);
                    merged.entities.extend(p.entities);
                    merged.relations.extend(p.relations);
                }
                merged
            } else {
                let primary_req = CompletionRequest {
                    max_tokens: None,
                    modality: Modality::Text,
                    system_prompt: format!(
                        "[{}]\n{}",
                        prompts::PROMPT_VERSION_EXTRACT_INDEPENDENT_V15,
                        prompts::independent_primary_system_prompt(schema)
                    ),
                    user_prompt: extract_v14::primary_user_prompt(&raw_sents),
                    images: vec![],
                    audio: None,
                    json_schema: None,
                    model_override: Some(FIXED_LLM_MODEL.to_string()),
                    temperature: Some(0.0),
                };
                let primary_resp = {
                    let _permit =
                        ctx.ai_semaphore.acquire().await.map_err(|_| {
                            EngineError::Internal("AI semaphore closed".to_string())
                        })?;
                    ctx.provider.complete(primary_req).await
                }?;
                self.v14.record_usage_llm(
                    &mut ir,
                    ctx,
                    &primary_resp.model_used,
                    primary_resp.prompt_tokens,
                    primary_resp.cached_tokens,
                    primary_resp.completion_tokens,
                    primary_resp.reported_cost_usd,
                );
                extract_v14::parse_primary(&primary_resp.content)
            };
        ir = extract_v14::build_grounded_ir(ir, schema, &raw_sents, &norm_sents, mode, &parsed);

        // Stage 2B: Independent per-sentence recall audit (+E)
        let mut recall_delta = decision::ParsedRecallDelta::default();
        if self.cfg.v14.independent_recall {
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
            order.truncate(self.cfg.v14.max_entities);
            let listed_ents: Vec<(String, String, Vec<String>)> = order
                .into_iter()
                .map(|(_, i)| {
                    let e = &ir.entities[i];
                    (e.entity_type.clone(), entity_name(e), e.aliases.clone())
                })
                .collect();
            let recall_req = CompletionRequest {
                max_tokens: None,
                modality: Modality::Text,
                system_prompt: format!(
                    "[{}]\n{}",
                    decision::PROMPT_VERSION_RECALL_INDEPENDENT_V14,
                    decision::independent_recall_system_prompt(schema)
                ),
                user_prompt: decision::recall_user_prompt(&raw_sents, &listed_ents, &[], false),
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
            if let Ok(r) = recall_resp {
                self.v14.record_usage_llm(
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
        }

        let mut known_names: std::collections::HashSet<String> = std::collections::HashSet::new();
        for e in &ir.entities {
            known_names.insert(decision::norm_name(&entity_name(e)));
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

        // Stage 3A: Jev Entity Classifier
        let existing_ent_indices: Vec<usize> =
            (0..ir.entities.len().min(self.cfg.v14.max_entities)).collect();
        let mut ent_candidates: Vec<(usize, String, String)> = Vec::new();
        for (k, &eidx) in existing_ent_indices.iter().enumerate() {
            let e = &ir.entities[eidx];
            ent_candidates.push((k, e.entity_type.clone(), entity_name(e)));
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
            let answers = self.ask_jev(reqs, &mut ir, ctx).await;
            if !answers.is_empty() {
                decision::apply_entity_decisions(
                    &mut ir,
                    schema,
                    &norm_sents,
                    &raw_sents,
                    mode,
                    &existing_ent_indices,
                    &new_ent_candidates,
                    &answers,
                    &self.cfg.v14.thresholds,
                    &mut report,
                );
            }
        }
        extract_v14::enforce_strict_grounding(&mut ir, schema, &norm_sents, mode);

        // Stage 3C: Same-sentence filter + Jev Relation Verifier
        if !schema.relation_types.is_empty() {
            decision::prune_cross_sentence_relations(&mut ir, &norm_sents, &mut report);
            if !ir.relations.is_empty() {
                let id_to_name: HashMap<&str, String> = ir
                    .entities
                    .iter()
                    .map(|e| (e.id.as_str(), entity_name(e)))
                    .collect();
                let rel_candidates: Vec<(usize, String, String, String)> = ir
                    .relations
                    .iter()
                    .enumerate()
                    .map(|(k, r)| {
                        (
                            k,
                            r.relation_type.clone(),
                            id_to_name
                                .get(r.source_id.as_str())
                                .cloned()
                                .unwrap_or_default(),
                            id_to_name
                                .get(r.target_id.as_str())
                                .cloned()
                                .unwrap_or_default(),
                        )
                    })
                    .collect();
                let reqs = decision::relation_verifier_requests(
                    FIXED_DECISION_MODEL,
                    text,
                    schema,
                    &rel_candidates,
                );
                let answers = self.ask_jev(reqs, &mut ir, ctx).await;
                if !answers.is_empty() {
                    let rel_count = ir.relations.len();
                    decision::apply_relation_decisions(
                        &mut ir,
                        &raw_sents,
                        mode,
                        rel_count,
                        &[],
                        &answers,
                        &self.cfg.v14.thresholds,
                        &mut report,
                    );
                }
            }
        }

        let _ = extract_v14::coalesce_contiguous_locations(&mut ir, text);
        let _ = hygiene_v6::apply(&mut ir);
        let _ = boundary_v8::apply(&mut ir, text);
        let _ = prune_v9::apply(&mut ir, text);
        let _ = review_v10::apply(&mut ir, text);
        let _ = review_v11::apply(&mut ir, text, &norm_sents);
        extract_v14::enforce_strict_grounding(&mut ir, schema, &norm_sents, mode);
        let _ = options;
        ir.meta.elapsed_ms = t0.elapsed().as_millis() as u64;
        Ok(ir)
    }

    /// Native `Coherent` pipeline: replaces legacy v12's 4-call chain with a clean 2-pass
    /// Gemini 3 Flash extraction + recall, Jev entity/relation calibration, coherent closure,
    /// and deterministic graph hygiene.
    async fn extract_coherent_native(
        &self,
        text: &str,
        schema: &OntologySchema,
        options: &ExtractionOptions,
        ctx: &PipelineContext,
        router_ir: OntologyIR,
    ) -> Result<OntologyIR> {
        let t0 = Instant::now();
        let (raw_sents, norm_sents) = glean::sentences(text);
        let mode = DiscourseMode::Coherent;
        let mut ir = router_ir;
        let mut report = decision::V14StageReport::default();
        report.mode = Some(mode);

        // Stage 2A: Native Coherent primary extraction (google/gemini-3-flash-preview)
        let primary_req = CompletionRequest {
            max_tokens: None,
            modality: Modality::Text,
            system_prompt: format!(
                "[{}]\n{}",
                extract_v14::PROMPT_VERSION_EXTRACT_COHERENT_V14,
                extract_v14::primary_system_prompt(schema, mode)
            ),
            user_prompt: extract_v14::primary_user_prompt(&raw_sents),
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
        }?;
        self.v14.record_usage_llm(
            &mut ir,
            ctx,
            &primary_resp.model_used,
            primary_resp.prompt_tokens,
            primary_resp.cached_tokens,
            primary_resp.completion_tokens,
            primary_resp.reported_cost_usd,
        );
        let parsed_primary = extract_v14::parse_primary(&primary_resp.content);
        ir = extract_v14::build_grounded_ir(
            ir,
            schema,
            &raw_sents,
            &norm_sents,
            mode,
            &parsed_primary,
        );

        // Stage 2B: Coherent exhaustive recall audit (+E / +R)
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
        order.truncate(self.cfg.v14.max_entities);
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
                (e.entity_type.clone(), entity_name(e), e.aliases.clone())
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
        let recall_req = CompletionRequest {
            max_tokens: None,
            modality: Modality::Text,
            system_prompt: format!(
                "[{}]\n{}",
                decision::PROMPT_VERSION_RECALL_COHERENT_V14,
                decision::coherent_recall_system_prompt(schema)
            ),
            user_prompt: decision::recall_user_prompt(
                &raw_sents,
                &listed_ents,
                &listed_rels,
                !schema.relation_types.is_empty(),
            ),
            images: vec![],
            audio: None,
            json_schema: None,
            model_override: Some(FIXED_LLM_MODEL.to_string()),
            temperature: Some(0.0),
        };
        let recall_delta = {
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
                    self.v14.record_usage_llm(
                        &mut ir,
                        ctx,
                        &r.model_used,
                        r.prompt_tokens,
                        r.cached_tokens,
                        r.completion_tokens,
                        r.reported_cost_usd,
                    );
                    decision::parse_recall_delta(&r.content)
                }
                Err(e) => {
                    ctx.metrics.record_ai_call(0, 0, false);
                    warn!(strategy = NAME, file = %ctx.filename, error = %e, "native coherent recall failed");
                    decision::ParsedRecallDelta::default()
                }
            }
        };

        // Filter newly proposed +E to verbatim grounded, non-duplicate candidates.
        let mut known_names: std::collections::HashSet<String> = std::collections::HashSet::new();
        for e in &ir.entities {
            known_names.insert(decision::norm_name(&entity_name(e)));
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

        // Stage 3A: Jev Calibrated Entity Classifier
        let existing_ent_indices: Vec<usize> =
            (0..ir.entities.len().min(self.cfg.v14.max_entities)).collect();
        let mut ent_candidates: Vec<(usize, String, String)> = Vec::new();
        for (k, &eidx) in existing_ent_indices.iter().enumerate() {
            let e = &ir.entities[eidx];
            ent_candidates.push((k, e.entity_type.clone(), entity_name(e)));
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
            let answers = self.ask_jev(reqs, &mut ir, ctx).await;
            if !answers.is_empty() {
                decision::apply_entity_decisions(
                    &mut ir,
                    schema,
                    &norm_sents,
                    &raw_sents,
                    mode,
                    &existing_ent_indices,
                    &new_ent_candidates,
                    &answers,
                    &self.cfg.v14.thresholds,
                    &mut report,
                );
            }
        }
        extract_v14::enforce_strict_grounding(&mut ir, schema, &norm_sents, mode);

        // Stage 3B: Coherent closure
        let _ = extract_v14::apply_coherent_closure(&mut ir, schema, &raw_sents, &norm_sents);

        // Stage 3C: Jev Calibrated Relation Verifier
        if !schema.relation_types.is_empty() {
            let proposed_resolved = decision::resolve_proposed_relations(
                &ir,
                schema,
                &norm_sents,
                &recall_delta.add_relations,
            );
            let id_to_name: HashMap<&str, String> = ir
                .entities
                .iter()
                .map(|e| (e.id.as_str(), entity_name(e)))
                .collect();
            let existing_rel_count = ir.relations.len();
            let mut rel_candidates: Vec<(usize, String, String, String)> = Vec::new();
            for (k, r) in ir.relations.iter().enumerate() {
                rel_candidates.push((
                    k,
                    r.relation_type.clone(),
                    id_to_name
                        .get(r.source_id.as_str())
                        .cloned()
                        .unwrap_or_default(),
                    id_to_name
                        .get(r.target_id.as_str())
                        .cloned()
                        .unwrap_or_default(),
                ));
            }
            for (j, (rt, _, _, sn, tn, _)) in proposed_resolved.iter().enumerate() {
                rel_candidates.push((existing_rel_count + j, rt.clone(), sn.clone(), tn.clone()));
            }
            if !rel_candidates.is_empty() {
                let reqs = decision::relation_verifier_requests(
                    FIXED_DECISION_MODEL,
                    text,
                    schema,
                    &rel_candidates,
                );
                let answers = self.ask_jev(reqs, &mut ir, ctx).await;
                if !answers.is_empty() {
                    decision::apply_relation_decisions(
                        &mut ir,
                        &raw_sents,
                        mode,
                        existing_rel_count,
                        &proposed_resolved,
                        &answers,
                        &self.cfg.v14.thresholds,
                        &mut report,
                    );
                }
            }
            if report.added_relations > 0 {
                let _ =
                    extract_v14::apply_coherent_closure(&mut ir, schema, &raw_sents, &norm_sents);
            }
        }

        // Stage 4: Graph Hygiene & Zero-UFR Grounding Gate
        let _ = hygiene_v6::apply(&mut ir);
        let _ = boundary_v8::apply(&mut ir, text);
        let _ = prune_v9::apply(&mut ir, text);
        let _ = review_v10::apply(&mut ir, text);
        let _ = review_v11::apply(&mut ir, text, &norm_sents);
        extract_v14::enforce_strict_grounding(&mut ir, schema, &norm_sents, mode);
        let _ = options;
        ir.meta.elapsed_ms = t0.elapsed().as_millis() as u64;
        Ok(ir)
    }

    async fn ask_jev(
        &self,
        reqs: Vec<crate::provider::StructuredDecisionRequest>,
        ir: &mut OntologyIR,
        ctx: &PipelineContext,
    ) -> BTreeMap<String, StructuredDecisionAnswer> {
        let mut all = BTreeMap::new();
        for req in reqs {
            if let Some(resp) = self.v14.call_jev(req, ir, ctx).await {
                all.extend(resp.answers);
            }
        }
        all
    }

    fn dump_line(&self, line: serde_json::Value) {
        if let Some(path) = &self.cfg.dump {
            if let Ok(mut f) = std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(path)
            {
                let _ = writeln!(f, "{line}");
            }
        }
    }

    async fn drop_demonyms(
        &self,
        ir: &mut OntologyIR,
        text: &str,
        ctx: &PipelineContext,
        degree_zero_only: bool,
    ) -> usize {
        let linked_ids: std::collections::HashSet<String> = if degree_zero_only {
            ir.relations
                .iter()
                .flat_map(|r| [r.source_id.clone(), r.target_id.clone()])
                .collect()
        } else {
            std::collections::HashSet::new()
        };
        let (locs, reqs) = entities::demonym_requests(FIXED_DECISION_MODEL, text, ir);
        if locs.is_empty() {
            return 0;
        }
        let answers = self.ask_jev(reqs, ir, ctx).await;
        let mut drop = std::collections::HashSet::new();
        for (k, &i) in locs.iter().enumerate() {
            if degree_zero_only && linked_ids.contains(ir.entities[i].id.as_str()) {
                continue;
            }
            let p = answers
                .get(&format!("l_{k}"))
                .and_then(|a| a.as_choice())
                .and_then(|(_, probs)| probs.get("demonym").copied());
            self.dump_line(serde_json::json!({"kind": "demonym", "doc": ctx.filename,
                "name": entity_name(&ir.entities[i]), "p": p}));
            if p.is_some_and(|p| p >= self.cfg.demonym_drop_min) {
                drop.insert(i);
            }
        }
        entities::drop_entities(ir, &drop)
    }

    async fn merge_same_places(
        &self,
        ir: &mut OntologyIR,
        text: &str,
        ctx: &PipelineContext,
    ) -> usize {
        let (pairs, reqs) = entities::same_place_requests(
            FIXED_DECISION_MODEL,
            text,
            ir,
            self.cfg.same_place_max_pairs,
        );
        if pairs.is_empty() {
            return 0;
        }
        let answers = self.ask_jev(reqs, ir, ctx).await;
        let mut accept = Vec::new();
        for (k, &(a, b)) in pairs.iter().enumerate() {
            let p = answers.get(&format!("m_{k}")).and_then(|x| x.as_noul());
            self.dump_line(serde_json::json!({"kind": "merge", "doc": ctx.filename,
                "a": entity_name(&ir.entities[a]), "b": entity_name(&ir.entities[b]), "p": p}));
            if p.is_some_and(|p| p >= self.cfg.same_place_min) {
                accept.push((a, b));
            }
        }
        entities::merge_pairs(ir, &accept)
    }

    async fn gemini_audit(
        &self,
        ir: &mut OntologyIR,
        mode: DiscourseMode,
        schema: &OntologySchema,
        raw_sents: &[String],
        norm_sents: &[Vec<char>],
        ctx: &PipelineContext,
    ) -> (usize, usize) {
        let (enabled, cand_types, max_cands, ver): (bool, &[&str], usize, &str) = match mode {
            DiscourseMode::Coherent => (
                self.cfg.gemini_audit_coherent,
                &["WITHIN", "LOCATED_IN", "CITIZEN_OF"],
                self.cfg.audit_max_cands_coherent,
                audit::PROMPT_VERSION_AUDIT_COHERENT_V15,
            ),
            DiscourseMode::Independent => (
                self.cfg.gemini_audit_independent,
                &["LOCATED_IN", "WORKS_FOR", "SUBSIDIARY_OF", "WITHIN"],
                self.cfg.audit_max_cands_independent,
                audit::PROMPT_VERSION_AUDIT_INDEPENDENT_V15,
            ),
            DiscourseMode::Snippet => (
                self.cfg.gemini_audit_snippet,
                &["WITHIN", "LOCATED_IN", "CITIZEN_OF", "SUBSIDIARY_OF"],
                self.cfg.audit_max_cands_snippet,
                audit::PROMPT_VERSION_AUDIT_SNIPPET_V15,
            ),
        };
        if !enabled || schema.relation_types.is_empty() {
            return (0, 0);
        }

        let drop_only = match mode {
            DiscourseMode::Coherent => self.cfg.audit_drop_only_coherent,
            DiscourseMode::Independent => self.cfg.audit_drop_only_independent,
            DiscourseMode::Snippet => self.cfg.audit_drop_only_snippet,
        };
        let add_cands = if drop_only {
            Vec::new()
        } else {
            pair_recall::candidates(ir, schema, norm_sents, mode, cand_types, &[], max_cands)
        };
        let existing_rel_indices: Vec<usize> = if mode == DiscourseMode::Independent && drop_only {
            // Laser-focused SUBSIDIARY_OF-only critic on Independent mode.
            ir.relations
                .iter()
                .enumerate()
                .filter(|(_, r)| r.relation_type == "SUBSIDIARY_OF")
                .map(|(i, _)| i)
                .collect()
        } else if mode == DiscourseMode::Coherent && drop_only {
            // Laser-focused biographical/org critic on Coherent mode.
            ir.relations
                .iter()
                .enumerate()
                .filter(|(_, r)| {
                    matches!(
                        r.relation_type.as_str(),
                        "WORKS_FOR" | "SUBSIDIARY_OF" | "BORN_IN" | "DIED_IN" | "FOUNDED_BY"
                    )
                })
                .map(|(i, _)| i)
                .collect()
        } else {
            (0..ir.relations.len()).collect()
        };
        if add_cands.is_empty() && existing_rel_indices.is_empty() {
            return (0, 0);
        }

        let existing_refs: Vec<(usize, &crate::ir::Relation)> = existing_rel_indices
            .iter()
            .map(|&i| (i, &ir.relations[i]))
            .collect();
        let (eff_ver, sys_prompt) = if mode == DiscourseMode::Independent && drop_only {
            (
                audit::PROMPT_VERSION_CRITIC_SUBSIDIARY_V15,
                audit::subsidiary_critic_system_prompt(),
            )
        } else if mode == DiscourseMode::Coherent && drop_only {
            (
                audit::PROMPT_VERSION_CRITIC_COHERENT_V15,
                audit::coherent_biographical_critic_system_prompt(),
            )
        } else if mode == DiscourseMode::Snippet && drop_only {
            (
                audit::PROMPT_VERSION_CRITIC_SNIPPET_V15,
                audit::snippet_precision_critic_system_prompt(),
            )
        } else {
            (ver, audit::system_prompt(schema, mode))
        };
        let req = CompletionRequest {
            max_tokens: None,
            modality: Modality::Text,
            system_prompt: format!("[{eff_ver}]\n{sys_prompt}"),
            user_prompt: audit::user_prompt(raw_sents, ir, &existing_refs, &add_cands),
            images: vec![],
            audio: None,
            json_schema: None,
            model_override: Some(FIXED_LLM_MODEL.to_string()),
            temperature: Some(0.0),
        };
        let resp = {
            let Ok(_permit) = ctx.ai_semaphore.acquire().await else {
                return (0, 0);
            };
            ctx.provider.complete(req).await
        };
        let mut parsed = match resp {
            Ok(r) => {
                self.v14.record_usage_llm(
                    ir,
                    ctx,
                    &r.model_used,
                    r.prompt_tokens,
                    r.cached_tokens,
                    r.completion_tokens,
                    r.reported_cost_usd,
                );
                audit::parse_audit(&r.content)
            }
            Err(e) => {
                ctx.metrics.record_ai_call(0, 0, false);
                warn!(
                    strategy = NAME,
                    file = %ctx.filename,
                    error = %e,
                    "grounded_v15 stage 5D Gemini audit failed; continuing conservatively"
                );
                return (0, 0);
            }
        };

        if drop_only {
            parsed.admit_cands.clear();
        } else if mode == DiscourseMode::Coherent && !parsed.admit_cands.is_empty() {
            // Dual-model consensus: verify Gemini's `+C<n>` proposals with TypeSafe Jev (`noul`,
            // `world = true`) and keep only pairs where BOTH models agree.
            let mut proposed_indices: Vec<usize> = parsed.admit_cands.iter().copied().collect();
            proposed_indices.sort_unstable();
            let proposed_cands: Vec<pair_recall::PairCandidate> = proposed_indices
                .iter()
                .filter_map(|&k| add_cands.get(k).cloned())
                .collect();
            let full_text = raw_sents.join("\n");
            let mut jev_probs: HashMap<usize, f64> = HashMap::new();
            for jreq in pair_recall::requests(
                true,
                FIXED_DECISION_MODEL,
                &full_text,
                schema,
                ir,
                &proposed_cands,
            ) {
                if let Some(jresp) = self.v14.call_jev(jreq, ir, ctx).await {
                    for (k, a) in &jresp.answers {
                        if let (Some(i), Some(p)) = (
                            k.strip_prefix("p_").and_then(|n| n.parse::<usize>().ok()),
                            a.as_noul(),
                        ) {
                            jev_probs.insert(i, p);
                        }
                    }
                }
            }
            let mut verified = std::collections::HashSet::new();
            for (j, &orig_k) in proposed_indices.iter().enumerate() {
                let Some(c) = add_cands.get(orig_k) else {
                    continue;
                };
                let thresh = match c.rel_type.as_str() {
                    "WITHIN" => 0.55,
                    "LOCATED_IN" => 0.70,
                    "CITIZEN_OF" => 0.70,
                    _ => 0.80,
                };
                if jev_probs.get(&j).is_some_and(|&p| p >= thresh) {
                    verified.insert(orig_k);
                }
            }
            parsed.admit_cands = verified;
        }
        let (added, dropped) =
            audit::apply_audit(ir, raw_sents, &existing_rel_indices, &add_cands, &parsed);
        (added, dropped)
    }

    async fn pair_recall(
        &self,
        ir: &mut OntologyIR,
        mode: DiscourseMode,
        text: &str,
        schema: &OntologySchema,
        raw_sents: &[String],
        norm_sents: &[Vec<char>],
        ctx: &PipelineContext,
    ) -> usize {
        let types = self.cfg.pair_types(mode);
        let verify = self.cfg.verify_types(mode);
        let cands = pair_recall::candidates(
            ir,
            schema,
            norm_sents,
            mode,
            &types,
            &verify,
            self.cfg.pair_max,
        );
        if cands.is_empty() {
            return 0;
        }
        let mut probs: HashMap<usize, f64> = HashMap::new();
        let world = self
            .cfg
            .pair_world
            .get(mode.as_str())
            .copied()
            .unwrap_or(false);
        for req in pair_recall::requests(world, FIXED_DECISION_MODEL, text, schema, ir, &cands) {
            if let Some(resp) = self.v14.call_jev(req, ir, ctx).await {
                for (k, a) in &resp.answers {
                    if let (Some(i), Some(p)) = (
                        k.strip_prefix("p_").and_then(|n| n.parse::<usize>().ok()),
                        a.as_noul(),
                    ) {
                        probs.insert(i, p);
                    }
                }
            }
        }
        let (added, _dropped) = pair_recall::apply(
            ir,
            raw_sents,
            &cands,
            &probs,
            |rel| self.cfg.keep(mode, rel),
            |rel| self.cfg.threshold(mode, rel),
        );
        added
    }

    async fn ko_boundary_refine(
        &self,
        ir: &mut OntologyIR,
        schema: &OntologySchema,
        raw_sents: &[String],
        norm_sents: &[Vec<char>],
        ctx: &PipelineContext,
    ) -> usize {
        if ir.entities.is_empty() {
            return 0;
        }
        let valid_types: std::collections::HashSet<&str> = schema
            .entity_types
            .iter()
            .map(|e| e.name.as_str())
            .collect();
        let req = CompletionRequest {
            max_tokens: None,
            modality: Modality::Text,
            system_prompt: format!(
                "[{}]\n{}",
                audit::PROMPT_VERSION_KO_BOUNDARY_V15,
                audit::ko_boundary_system_prompt()
            ),
            user_prompt: audit::user_prompt(raw_sents, ir, &[], &[]),
            images: vec![],
            audio: None,
            json_schema: None,
            model_override: Some(FIXED_LLM_MODEL.to_string()),
            temperature: Some(0.0),
        };
        let resp = {
            let Ok(_permit) = ctx.ai_semaphore.acquire().await else {
                return 0;
            };
            ctx.provider.complete(req).await
        };
        let parsed = match resp {
            Ok(r) => {
                self.v14.record_usage_llm(
                    ir,
                    ctx,
                    &r.model_used,
                    r.prompt_tokens,
                    r.cached_tokens,
                    r.completion_tokens,
                    r.reported_cost_usd,
                );
                audit::parse_ko_boundary(&r.content)
            }
            Err(_) => return 0,
        };
        let mut changed = 0usize;
        for (idx, ty, span) in parsed.fixes {
            if idx < ir.entities.len()
                && valid_types.contains(ty.as_str())
                && decision::is_grounded_name(norm_sents, &span).is_some()
            {
                ir.entities[idx].entity_type = ty;
                ir.entities[idx].typed_by_source = false;
                ir.entities[idx]
                    .properties
                    .insert("name".to_string(), serde_json::Value::String(span));
                changed += 1;
            }
        }
        let mut next_ent = ir.entities.len() + 1;
        for (idx, ty1, s1, ty2, s2) in parsed.splits {
            if idx < ir.entities.len()
                && valid_types.contains(ty1.as_str())
                && valid_types.contains(ty2.as_str())
                && decision::is_grounded_name(norm_sents, &s1).is_some()
                && decision::is_grounded_name(norm_sents, &s2).is_some()
            {
                ir.entities[idx].entity_type = ty1;
                ir.entities[idx].typed_by_source = false;
                ir.entities[idx]
                    .properties
                    .insert("name".to_string(), serde_json::Value::String(s1));
                let mut id = format!("ent_v15k_{next_ent}");
                while ir.entities.iter().any(|x| x.id == id) {
                    next_ent += 1;
                    id = format!("ent_v15k_{next_ent}");
                }
                next_ent += 1;
                let mut props = BTreeMap::new();
                props.insert("name".to_string(), serde_json::Value::String(s2));
                ir.entities.push(crate::ir::Entity {
                    typed_by_source: false,
                    lineage: Default::default(),
                    status: None,
                    retracted_reason: None,
                    id,
                    entity_type: ty2,
                    properties: props,
                    aliases: Vec::new(),
                    confidence: ir.entities[idx].confidence,
                    provenance: ir.entities[idx].provenance.clone(),
                });
                changed += 1;
            }
        }
        // FIX and SPLIT only (no `+E` additions, which hurt precision).
        let _ = parsed.adds;
        changed
    }

    async fn coherent_cot_recall(
        &self,
        ir: &mut OntologyIR,
        text: &str,
        schema: &OntologySchema,
        raw_sents: &[String],
        norm_sents: &[Vec<char>],
        ctx: &PipelineContext,
    ) -> usize {
        if ir.entities.len() < 2 || schema.relation_types.is_empty() {
            return 0;
        }
        let existing_refs: Vec<(usize, &crate::ir::Relation)> =
            ir.relations.iter().enumerate().collect();
        let req = CompletionRequest {
            max_tokens: None,
            modality: Modality::Text,
            system_prompt: format!(
                "[{}]\n{}",
                audit::PROMPT_VERSION_COHERENT_COT_V15,
                audit::coherent_cot_system_prompt()
            ),
            user_prompt: audit::user_prompt(raw_sents, ir, &existing_refs, &[]),
            images: vec![],
            audio: None,
            json_schema: None,
            model_override: Some(FIXED_LLM_MODEL.to_string()),
            temperature: Some(0.0),
        };
        let resp = {
            let Ok(_permit) = ctx.ai_semaphore.acquire().await else {
                return 0;
            };
            ctx.provider.complete(req).await
        };
        let proposals = match resp {
            Ok(r) => {
                self.v14.record_usage_llm(
                    ir,
                    ctx,
                    &r.model_used,
                    r.prompt_tokens,
                    r.cached_tokens,
                    r.completion_tokens,
                    r.reported_cost_usd,
                );
                audit::parse_coherent_cot(&r.content)
            }
            Err(_) => return 0,
        };
        if proposals.is_empty() {
            return 0;
        }
        let existing_set: std::collections::HashSet<(String, String, String)> = ir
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
        let mut cands: Vec<pair_recall::PairCandidate> = Vec::new();
        let mut seen_cand: std::collections::HashSet<(String, usize, usize)> =
            std::collections::HashSet::new();
        for (rt, si, ti) in proposals {
            if si >= ir.entities.len() || ti >= ir.entities.len() || si == ti {
                continue;
            }
            let src = &ir.entities[si];
            let dst = &ir.entities[ti];
            let schema_ok = schema.relation_types.iter().any(|r| {
                r.name == rt && r.source == src.entity_type && r.target == dst.entity_type
            });
            if !schema_ok {
                continue;
            }
            if existing_set.contains(&(rt.clone(), src.id.clone(), dst.id.clone()))
                || !seen_cand.insert((rt.clone(), si, ti))
            {
                continue;
            }
            let Some(sent) =
                decision::share_sentence_window(norm_sents, src, dst, glean::MAX_SENTENCE_GAP)
            else {
                continue;
            };
            cands.push(pair_recall::PairCandidate {
                rel_type: rt,
                src: si,
                dst: ti,
                gap: 0,
                sent,
                existing: None,
            });
        }
        if cands.is_empty() {
            return 0;
        }
        // Dual-model consensus: verify Gemini's evidence-grounded proposals with TypeSafe Jev.
        let mut probs: HashMap<usize, f64> = HashMap::new();
        for jreq in pair_recall::requests(true, FIXED_DECISION_MODEL, text, schema, ir, &cands) {
            if let Some(jresp) = self.v14.call_jev(jreq, ir, ctx).await {
                for (k, a) in &jresp.answers {
                    if let (Some(i), Some(p)) = (
                        k.strip_prefix("p_").and_then(|n| n.parse::<usize>().ok()),
                        a.as_noul(),
                    ) {
                        probs.insert(i, p);
                    }
                }
            }
        }
        let (added, _) = pair_recall::apply(
            ir,
            raw_sents,
            &cands,
            &probs,
            |_| 0.0,
            |rel| match rel {
                "WITHIN" => 0.25,
                "LOCATED_IN" => 0.30,
                "CITIZEN_OF" => 0.30,
                _ => 0.50,
            },
        );
        added
    }

    /// Stage 5G: Entity-conditioned per-sentence relation extraction for non-Hangul `Independent`.
    /// Runs AFTER `acronym_split` and `demonym_drop`, focusing Gemini on ONE sentence and ONLY
    /// the entities present in that sentence.
    async fn extract_sent_rels_independent(
        &self,
        ir: &mut OntologyIR,
        schema: &OntologySchema,
        raw_sents: &[String],
        norm_sents: &[Vec<char>],
        ctx: &PipelineContext,
    ) -> usize {
        if ir.entities.len() < 2 || schema.relation_types.is_empty() {
            return 0;
        }
        let ent_sents: Vec<Vec<usize>> = ir
            .entities
            .iter()
            .map(|e| glean::mention_sentences(norm_sents, e))
            .collect();
        let sys = format!(
            "[{}]\n{}",
            audit::PROMPT_VERSION_SENT_REL_V15,
            audit::sent_rel_extract_system_prompt()
        );
        let mut new_rels: Vec<crate::ir::Relation> = Vec::new();
        let mut seen: std::collections::HashSet<(String, String, String)> =
            std::collections::HashSet::new();
        let mut next_rel = 1usize;

        for (sidx, sent) in raw_sents.iter().enumerate() {
            let local_ents: Vec<usize> = (0..ir.entities.len())
                .filter(|&ei| ent_sents[ei].contains(&sidx))
                .collect();
            if local_ents.len() < 2 {
                continue;
            }
            // Check if at least one schema-valid pair of (WORKS_FOR, SUBSIDIARY_OF, LOCATED_IN, WITHIN) exists.
            let has_pair = local_ents.iter().any(|&a| {
                local_ents.iter().any(|&b| {
                    a != b
                        && matches!(
                            (
                                ir.entities[a].entity_type.as_str(),
                                ir.entities[b].entity_type.as_str()
                            ),
                            ("Person", "Organization")
                                | ("Organization", "Organization")
                                | ("Organization", "Location")
                                | ("Location", "Location")
                        )
                })
            });
            if !has_pair {
                continue;
            }
            let mut u = format!("Sentence:\n{sent}\n\nEntities in this sentence:\n");
            for (k, &ei) in local_ents.iter().enumerate() {
                let e = &ir.entities[ei];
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
                system_prompt: sys.clone(),
                user_prompt: u,
                images: vec![],
                audio: None,
                json_schema: None,
                model_override: Some(FIXED_LLM_MODEL.to_string()),
                temperature: Some(0.0),
            };
            let resp = {
                let Ok(_permit) = ctx.ai_semaphore.acquire().await else {
                    continue;
                };
                ctx.provider.complete(req).await
            };
            let proposals = match resp {
                Ok(r) => {
                    self.v14.record_usage_llm(
                        ir,
                        ctx,
                        &r.model_used,
                        r.prompt_tokens,
                        r.cached_tokens,
                        r.completion_tokens,
                        r.reported_cost_usd,
                    );
                    audit::parse_indexed_rels(&r.content)
                }
                Err(_) => continue,
            };
            for (rt, lsi, lti) in proposals {
                if !matches!(
                    rt.as_str(),
                    "WORKS_FOR" | "SUBSIDIARY_OF" | "LOCATED_IN" | "WITHIN"
                ) {
                    continue;
                }
                let (Some(&si), Some(&ti)) = (local_ents.get(lsi), local_ents.get(lti)) else {
                    continue;
                };
                if si == ti {
                    continue;
                }
                let src = &ir.entities[si];
                let dst = &ir.entities[ti];
                let schema_ok = schema.relation_types.iter().any(|r| {
                    r.name == rt && r.source == src.entity_type && r.target == dst.entity_type
                });
                if !schema_ok {
                    continue;
                }
                if !seen.insert((rt.clone(), src.id.clone(), dst.id.clone())) {
                    continue;
                }
                let mut prov = crate::ir::Provenance::empty(Modality::Text);
                prov.chunk_id = Some(0);
                prov.evidence = Some(sent.clone());
                new_rels.push(crate::ir::Relation {
                    roles: Default::default(),
                    lineage: Default::default(),
                    status: None,
                    retracted_reason: None,
                    id: format!("rel_v15s_{next_rel}"),
                    relation_type: rt,
                    source_id: src.id.clone(),
                    target_id: dst.id.clone(),
                    properties: BTreeMap::new(),
                    confidence: Some(0.85),
                    provenance: vec![prov],
                });
                next_rel += 1;
            }
        }
        // Dual-pass self-consistency intersection: keep existing relations confirmed by
        // the independent entity-conditioned single-sentence extractor.
        let confirm: std::collections::HashSet<(String, String, String)> = new_rels
            .into_iter()
            .map(|r| (r.relation_type, r.source_id, r.target_id))
            .collect();
        let before = ir.relations.len();
        ir.relations.retain(|r| {
            confirm.contains(&(
                r.relation_type.clone(),
                r.source_id.clone(),
                r.target_id.clone(),
            ))
        });
        before.saturating_sub(ir.relations.len())
    }

    /// Stage 5H: Entity-conditioned core relation extraction for `Snippet` mode.
    async fn extract_snippet_rels(
        &self,
        ir: &mut OntologyIR,
        text: &str,
        schema: &OntologySchema,
        raw_sents: &[String],
        norm_sents: &[Vec<char>],
        ctx: &PipelineContext,
    ) -> usize {
        if ir.entities.len() < 2 || schema.relation_types.is_empty() {
            return 0;
        }
        let mut u = format!("Snippet:\n{text}\n\nEntities:\n");
        for (k, e) in ir.entities.iter().enumerate() {
            let nm = entity_name(e);
            if e.aliases.is_empty() {
                u.push_str(&format!("E{}|{}|{}\n", k + 1, e.entity_type, nm));
            } else {
                u.push_str(&format!(
                    "E{}|{}|{} [aka {}]\n",
                    k + 1,
                    e.entity_type,
                    nm,
                    e.aliases.join("; ")
                ));
            }
        }
        let req = CompletionRequest {
            max_tokens: None,
            modality: Modality::Text,
            system_prompt: format!(
                "[{}]\n{}",
                audit::PROMPT_VERSION_SNIPPET_REL_V15,
                audit::snippet_rel_extract_system_prompt(schema)
            ),
            user_prompt: u,
            images: vec![],
            audio: None,
            json_schema: None,
            model_override: Some(FIXED_LLM_MODEL.to_string()),
            temperature: Some(0.0),
        };
        let resp = {
            let Ok(_permit) = ctx.ai_semaphore.acquire().await else {
                return 0;
            };
            ctx.provider.complete(req).await
        };
        let proposals = match resp {
            Ok(r) => {
                self.v14.record_usage_llm(
                    ir,
                    ctx,
                    &r.model_used,
                    r.prompt_tokens,
                    r.cached_tokens,
                    r.completion_tokens,
                    r.reported_cost_usd,
                );
                audit::parse_indexed_rels(&r.content)
            }
            Err(_) => return 0,
        };
        let mut new_rels: Vec<crate::ir::Relation> = Vec::new();
        let mut seen: std::collections::HashSet<(String, String, String)> =
            std::collections::HashSet::new();
        let mut next_rel = 1usize;
        for (rt, si, ti) in proposals {
            if si >= ir.entities.len() || ti >= ir.entities.len() || si == ti {
                continue;
            }
            let src = &ir.entities[si];
            let dst = &ir.entities[ti];
            let schema_ok = schema.relation_types.iter().any(|r| {
                r.name == rt && r.source == src.entity_type && r.target == dst.entity_type
            });
            if !schema_ok {
                continue;
            }
            let Some(sidx) =
                decision::share_sentence_window(norm_sents, src, dst, glean::MAX_SENTENCE_GAP)
            else {
                continue;
            };
            if !seen.insert((rt.clone(), src.id.clone(), dst.id.clone())) {
                continue;
            }
            let mut prov = crate::ir::Provenance::empty(Modality::Text);
            prov.chunk_id = Some(0);
            prov.evidence = raw_sents.get(sidx).cloned();
            new_rels.push(crate::ir::Relation {
                roles: Default::default(),
                lineage: Default::default(),
                status: None,
                retracted_reason: None,
                id: format!("rel_v15sn_{next_rel}"),
                relation_type: rt,
                source_id: src.id.clone(),
                target_id: dst.id.clone(),
                properties: BTreeMap::new(),
                confidence: Some(0.85),
                provenance: vec![prov],
            });
            next_rel += 1;
        }
        // Dual-pass self-consistency intersection: keep existing relations confirmed by
        // the independent entity-conditioned single-sentence extractor.
        let confirm: std::collections::HashSet<(String, String, String)> = new_rels
            .into_iter()
            .map(|r| (r.relation_type, r.source_id, r.target_id))
            .collect();
        let before = ir.relations.len();
        ir.relations.retain(|r| {
            confirm.contains(&(
                r.relation_type.clone(),
                r.source_id.clone(),
                r.target_id.clone(),
            ))
        });
        before.saturating_sub(ir.relations.len())
    }

    async fn post_stages(
        &self,
        ir: &mut OntologyIR,
        mode: DiscourseMode,
        text: &str,
        schema: &OntologySchema,
        ctx: &PipelineContext,
    ) {
        let (raw_sents, norm_sents) = glean::sentences(text);
        let mut acronyms = 0;
        if self.cfg.acronym_split && mode == DiscourseMode::Independent {
            acronyms = entities::split_acronyms(ir, &norm_sents);
        }
        let (mut demonyms, mut merged, mut legal_aliases) = (0, 0, 0);
        let has_hangul = text.chars().any(|c| ('\u{AC00}'..='\u{D7A3}').contains(&c));
        if mode == DiscourseMode::Independent {
            if has_hangul {
                let _ = entities::fix_korean_surname_locations(ir, &norm_sents);
                if self.cfg.ko_boundary_refine {
                    let _ = self
                        .ko_boundary_refine(ir, schema, &raw_sents, &norm_sents, ctx)
                        .await;
                }
            } else if self.cfg.demonym_drop {
                demonyms = self.drop_demonyms(ir, text, ctx, false).await;
            }
            if !has_hangul && self.cfg.sent_rel_ind {
                let _ = self
                    .extract_sent_rels_independent(ir, schema, &raw_sents, &norm_sents, ctx)
                    .await;
            }
            let _ = entities::prune_self_contained_located_in(ir, &raw_sents);
            // Independent standalone sentences rarely express biographical CITIZEN_OF/BORN_IN/DIED_IN
            // without explicit narrative context; keep high precision.
            ir.relations.retain(|r| {
                !matches!(
                    r.relation_type.as_str(),
                    "CITIZEN_OF" | "BORN_IN" | "DIED_IN" | "EDUCATED_AT" | "FOUNDED_BY"
                )
            });
        }
        if self.cfg.same_place_merge && mode == DiscourseMode::Snippet {
            merged = self.merge_same_places(ir, text, ctx).await;
        }
        if self.cfg.snippet_demonym_drop && mode == DiscourseMode::Snippet {
            demonyms += self.drop_demonyms(ir, text, ctx, true).await;
        }
        if self.cfg.legal_suffix_aliases && mode == DiscourseMode::Snippet {
            legal_aliases = entities::add_legal_suffix_aliases(ir, &norm_sents);
        }
        if mode == DiscourseMode::Snippet && self.cfg.snippet_rel_ext {
            let _ = self
                .extract_snippet_rels(ir, text, schema, &raw_sents, &norm_sents, ctx)
                .await;
        }
        let (audit_added, audit_dropped) = self
            .gemini_audit(ir, mode, schema, &raw_sents, &norm_sents, ctx)
            .await;
        let mut cot_added = 0;
        if self.cfg.coherent_cot_recall && mode == DiscourseMode::Coherent {
            cot_added = self
                .coherent_cot_recall(ir, text, schema, &raw_sents, &norm_sents, ctx)
                .await;
        }
        let mut pair_added = 0;
        if self.cfg.pair_recall && !schema.relation_types.is_empty() {
            pair_added = self
                .pair_recall(ir, mode, text, schema, &raw_sents, &norm_sents, ctx)
                .await;
        }
        let _ = cot_added;
        // Stage 6: strict zero-UFR grounding gate over the final graph.
        extract_v14::enforce_strict_grounding(ir, schema, &norm_sents, mode);
        info!(
            strategy = NAME,
            file = %ctx.filename,
            mode = mode.as_str(),
            entities = ir.entities.len(),
            relations = ir.relations.len(),
            acronyms,
            demonyms,
            merged,
            legal_aliases,
            audit_added,
            audit_dropped,
            pair_added,
            "grounded_v15 post-stages complete"
        );
    }
}

fn rename_strategy(bytes: Vec<u8>) -> Vec<u8> {
    const FROM: &[u8] = b"\"extraction_strategy\":\"grounded_v14\"";
    const TO: &[u8] = b"\"extraction_strategy\":\"grounded_v15\"";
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

impl GroundedV15Strategy {
    /// The benchmark-tuned regimes (see the module docs), on the routed backbone.
    pub(crate) async fn extract_tuned(
        &self,
        input: &PreprocessedInput,
        options: &ExtractionOptions,
        ctx: &PipelineContext,
    ) -> Result<OntologyIR> {
        if input.modality == Modality::Text {
            let text = borrow_full_text(input);
            if !self.v14.should_delegate_to_v12(input, options, &text) {
                let schema = options.ontology_schema.as_ref().unwrap();
                let (raw_sents, _) = glean::sentences(&text);
                let is_snip_v15 = is_snippet_heuristic_v15(&text, raw_sents.len());
                let (mut ir, mode) = if is_snip_v15
                    && (self.cfg.v15_snippet_prompt
                        || !decision::is_snippet_heuristic(&text, raw_sents.len()))
                {
                    let ir = self
                        .extract_snippet_direct(&text, schema, options, ctx)
                        .await?;
                    (ir, DiscourseMode::Snippet)
                } else {
                    // Check discourse mode first if v15_independent_prompt is on (reuses v14 router cassette).
                    let mut routed_ind: Option<OntologyIR> = None;
                    let has_hangul = text.chars().any(|c| ('\u{AC00}'..='\u{D7A3}').contains(&c));
                    if !is_snip_v15
                        && (self.cfg.v15_independent_prompt
                            || (self.cfg.per_sentence_independent && has_hangul))
                    {
                        let mut router_ir = OntologyIR {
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
                        let req = decision::discourse_router_request(FIXED_DECISION_MODEL, &text);
                        let m = match self.v14.call_jev(req, &mut router_ir, ctx).await {
                            Some(resp) => decision::parse_discourse_mode(&resp.answers),
                            None => DiscourseMode::Coherent,
                        };
                        if m == DiscourseMode::Independent {
                            routed_ind = Some(
                                self.extract_independent_v15(
                                    &text, schema, options, ctx, router_ir,
                                )
                                .await?,
                            );
                        }
                    }

                    if let Some(ind_ir) = routed_ind {
                        (ind_ir, DiscourseMode::Independent)
                    } else {
                        let (mut base_ir, mode) = self
                            .v14
                            .extract_prose_moded(input, &text, schema, options, ctx)
                            .await?;
                        if mode == DiscourseMode::Coherent && self.cfg.coherent_ensemble {
                            let empty_ir = OntologyIR {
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
                                source: base_ir.source.clone(),
                                schema: schema.clone(),
                                entities: Vec::new(),
                                relations: Vec::new(),
                                held: Vec::new(),
                                passages: base_ir.passages.clone(),
                                glossary: Vec::new(),
                                proposed_extensions: ProposedExtensions::default(),
                            };
                            if let Ok(sec_ir) = self
                                .extract_coherent_native(&text, schema, options, ctx, empty_ir)
                                .await
                            {
                                base_ir.meta.ai_calls = Some(
                                    base_ir.meta.ai_calls.unwrap_or(0)
                                        + sec_ir.meta.ai_calls.unwrap_or(0),
                                );
                                base_ir.meta.tokens_in = Some(
                                    base_ir.meta.tokens_in.unwrap_or(0)
                                        + sec_ir.meta.tokens_in.unwrap_or(0),
                                );
                                base_ir.meta.tokens_out = Some(
                                    base_ir.meta.tokens_out.unwrap_or(0)
                                        + sec_ir.meta.tokens_out.unwrap_or(0),
                                );
                                base_ir.meta.cost_usd = Some(
                                    base_ir.meta.cost_usd.unwrap_or(0.0)
                                        + sec_ir.meta.cost_usd.unwrap_or(0.0),
                                );
                                let (raw_s, norm_s) = glean::sentences(&text);
                                let (ae, ar) = entities::merge_coherent_ensemble(
                                    &mut base_ir,
                                    &sec_ir,
                                    &norm_s,
                                    &["WITHIN", "CITIZEN_OF"],
                                );
                                let _ = hygiene_v6::apply(&mut base_ir);
                                if ae > 0 || ar > 0 {
                                    let _ = extract_v14::apply_coherent_closure(
                                        &mut base_ir,
                                        schema,
                                        &raw_s,
                                        &norm_s,
                                    );
                                }
                            }
                        }
                        (base_ir, mode)
                    }
                };
                self.post_stages(&mut ir, mode, &text, schema, ctx).await;
                ir.meta.extraction_strategy = NAME.to_string();
                return Ok(ir);
            }
        }
        let mut ir = self.v14.extract(input, options, ctx).await?;
        ir.meta.extraction_strategy = NAME.to_string();
        Ok(ir)
    }
}

#[async_trait]
impl ExtractionStrategy for GroundedV15Strategy {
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
            .v14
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
            .v14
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
    fn keeps_v14_fixed_models() {
        let c = GroundedV15Config::default();
        assert_eq!(
            c.v14.v12.v11.v10.v9.v8.v7.v6.v5.prose_model.as_deref(),
            Some(FIXED_LLM_MODEL)
        );
        assert_eq!(FIXED_DECISION_MODEL, "typesafe/jev-1.14");
    }

    #[test]
    fn snippet_heuristic_handles_ordinal_dates() {
        let german = "Delfim Moreira (* 7. November 1868 in Cristina; † 1. Juli 1920 in Santa Rita) war ein Politiker vom 15. November 1918 bis 28. Juli 1919.";
        assert!(is_snippet_heuristic_v15(german, 9));
        assert!(!is_snippet_heuristic_v15("A.\nB.\nC.\nD.\nE.", 5));
    }
}
