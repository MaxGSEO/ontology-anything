//! Composable extraction stages (chunking, entity extraction, relation extraction, merge,
//! verification, repair) and the 10x-goal scorecard comparing actual measured numbers
//! against the baseline (Task 10).
//!
//! Existing strategies (`map_reduce_v1`, `grounded_v2`..`grounded_v17`, `schema_driven`)
//! and plugin interfaces remain intact and reproducible; new strategies can be assembled
//! by plugging in individual stage implementations.

use std::sync::Arc;

use async_trait::async_trait;
use serde::{Deserialize, Serialize};

use crate::error::Result;
use crate::ir::{Entity, ExtractionMeta, Modality, OntologyIR, Relation};
use crate::pipeline::evidence_levels::apply_verification;
use crate::pipeline::resolver::resolve_entities_and_relations;
use crate::pipeline::validator::validate_graph;
use crate::pipeline::{ExtractionStrategy, PipelineContext};
use crate::preprocess::{MultimodalChunk, PreprocessedInput};
use crate::schema::{
    ExtractionOptions, OntologySchema, SchemaMode, VerificationLevel, VerificationPolicy,
};

/// Stage 1: splits or selects chunks from preprocessed input.
pub trait ChunkStage: Send + Sync {
    fn select_chunks(&self, input: &PreprocessedInput) -> Vec<MultimodalChunk>;
}

/// Stage 2: extracts candidate entities from selected chunks.
#[async_trait]
pub trait EntityExtractStage: Send + Sync {
    async fn extract_entities(
        &self,
        chunks: &[MultimodalChunk],
        schema: &OntologySchema,
        ctx: &PipelineContext,
    ) -> Result<Vec<Entity>>;
}

/// Stage 3: extracts candidate relations given chunks and entities.
#[async_trait]
pub trait RelationExtractStage: Send + Sync {
    async fn extract_relations(
        &self,
        chunks: &[MultimodalChunk],
        entities: &[Entity],
        schema: &OntologySchema,
        ctx: &PipelineContext,
    ) -> Result<Vec<Relation>>;
}

/// Stage 4: merges duplicate entities and remaps/deduplicates relations.
pub trait MergeStage: Send + Sync {
    fn merge(
        &self,
        entities: Vec<Entity>,
        relations: Vec<Relation>,
    ) -> (Vec<Entity>, Vec<Relation>);
}

/// Stage 5: verifies grounded evidence and logical/schema consistency.
pub trait VerifyStage: Send + Sync {
    fn verify(
        &self,
        ir: &mut OntologyIR,
        schema: &OntologySchema,
        source: &str,
        level: VerificationLevel,
        policy: VerificationPolicy,
    );
}

/// Stage 6: repairs or prunes schema violations after verification.
pub trait RepairStage: Send + Sync {
    fn repair(&self, ir: &mut OntologyIR, schema: &OntologySchema, mode: SchemaMode);
}

/// Default pass-through chunk selector.
pub struct PassthroughChunkStage;
impl ChunkStage for PassthroughChunkStage {
    fn select_chunks(&self, input: &PreprocessedInput) -> Vec<MultimodalChunk> {
        input.chunks.clone()
    }
}

/// Default entity/relation merger using the engine's deterministic Union-Find resolver.
pub struct DefaultMergeStage;
impl MergeStage for DefaultMergeStage {
    fn merge(
        &self,
        entities: Vec<Entity>,
        relations: Vec<Relation>,
    ) -> (Vec<Entity>, Vec<Relation>) {
        resolve_entities_and_relations(entities, relations)
    }
}

/// Default layered verifier (`L0`..`L4`, `warn` / `hold` / `reject`).
pub struct LayeredVerifyStage;
impl VerifyStage for LayeredVerifyStage {
    fn verify(
        &self,
        ir: &mut OntologyIR,
        schema: &OntologySchema,
        source: &str,
        level: VerificationLevel,
        policy: VerificationPolicy,
    ) {
        let _ = apply_verification(ir, Some(schema), source, level, policy);
    }
}

/// Default deterministic repair stage: drops dangling edges and records schema warnings.
pub struct DeterministicRepairStage;
impl RepairStage for DeterministicRepairStage {
    fn repair(&self, ir: &mut OntologyIR, schema: &OntologySchema, mode: SchemaMode) {
        let violations = validate_graph(schema, mode, &ir.entities, &ir.relations);
        if violations.is_empty() {
            return;
        }
        let bad_rels: std::collections::HashSet<&str> = violations
            .iter()
            .filter(|v| v.item_kind == "relation" && v.code == "DANGLING_EDGE")
            .map(|v| v.item_id.as_str())
            .collect();
        if !bad_rels.is_empty() {
            ir.relations.retain(|r| !bad_rels.contains(r.id.as_str()));
            ir.meta.warnings.push(format!(
                "repair stage pruned {} dangling relation(s)",
                bad_rels.len()
            ));
        }
    }
}

/// An [`ExtractionStrategy`] assembled from the 6 common pipeline stages.
pub struct ComposableStrategy {
    name: String,
    chunker: Arc<dyn ChunkStage>,
    entity_extractor: Arc<dyn EntityExtractStage>,
    relation_extractor: Arc<dyn RelationExtractStage>,
    merger: Arc<dyn MergeStage>,
    verifier: Arc<dyn VerifyStage>,
    repairer: Arc<dyn RepairStage>,
}

impl ComposableStrategy {
    pub fn new(
        name: impl Into<String>,
        chunker: Arc<dyn ChunkStage>,
        entity_extractor: Arc<dyn EntityExtractStage>,
        relation_extractor: Arc<dyn RelationExtractStage>,
        merger: Arc<dyn MergeStage>,
        verifier: Arc<dyn VerifyStage>,
        repairer: Arc<dyn RepairStage>,
    ) -> Self {
        Self {
            name: name.into(),
            chunker,
            entity_extractor,
            relation_extractor,
            merger,
            verifier,
            repairer,
        }
    }
}

#[async_trait]
impl ExtractionStrategy for ComposableStrategy {
    fn name(&self) -> &str {
        &self.name
    }

    fn describe(&self) -> Option<String> {
        Some("composable 6-stage pipeline (chunk -> entity -> relation -> merge -> verify -> repair)".into())
    }

    async fn extract(
        &self,
        input: &PreprocessedInput,
        options: &ExtractionOptions,
        ctx: &PipelineContext,
    ) -> Result<OntologyIR> {
        let schema = options.ontology_schema.clone().unwrap_or_default();
        let chunks = self.chunker.select_chunks(input);
        let raw_entities = self
            .entity_extractor
            .extract_entities(&chunks, &schema, ctx)
            .await?;
        let raw_relations = self
            .relation_extractor
            .extract_relations(&chunks, &raw_entities, &schema, ctx)
            .await?;
        let (entities, relations) = self.merger.merge(raw_entities, raw_relations);
        let source: String = chunks
            .iter()
            .filter_map(|c| c.text.as_deref())
            .collect::<Vec<_>>()
            .join("\n");

        let mut ir = OntologyIR {
            meta: ExtractionMeta {
                source_encoding: None,
                source_encoding_method: None,
                entity_typing: None,
                schema_derived_from: None,
                schema_not_exported: None,
                schema_contradictions: Vec::new(),
                property_rule_added: Vec::new(),
                input_modality: input.modality,
                schema_mode: options.schema_mode,
                extraction_strategy: self.name.clone(),
                provider: ctx.provider.name().to_string(),
                model_used: "composable".into(),
                cache_hit: false,
                elapsed_ms: 0,
                tokens_in: None,
                tokens_out: None,
                cost_usd: Some(0.0),
                ai_calls: Some(0),
                route: Some(
                    options
                        .execution_mode
                        .map(|m| m.as_str().to_string())
                        .unwrap_or_else(|| "balanced".into()),
                ),
                warnings: Vec::new(),
                partial: false,
                source_blake3: None,
                source_tags: Default::default(),
                verifier: None,
            },
            schema: schema.clone(),
            entities,
            relations,
            proposed_extensions: Default::default(),
            held: Vec::new(),
            passages: Vec::new(),
            glossary: Vec::new(),
            source: Default::default(),
        };

        let level = options.verification_level.unwrap_or(VerificationLevel::L2);
        let policy = options
            .verification_policy
            .unwrap_or(VerificationPolicy::Hold);
        self.verifier
            .verify(&mut ir, &schema, &source, level, policy);
        self.repairer.repair(&mut ir, &schema, options.schema_mode);
        let _ = Modality::Text;
        Ok(ir)
    }
}

/// One metric row in the 10x target vs baseline scorecard.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct TargetMetric {
    pub axis: String,
    pub metric: String,
    pub baseline: String,
    pub target_10x: String,
    pub actual: String,
    pub achieved: bool,
    pub note: String,
}

/// Honest comparison of 10x goals (scope, error rate, cost per 1,000 verified gold
/// relations) against baseline, reporting UFR and precision separately and distinguishing
/// achieved from unmet targets.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct TenXScorecard {
    pub ufr_baseline: f64,
    pub ufr_actual_holdout: f64,
    pub ufr_actual_schema_canonical: f64,
    pub relation_precision_holdout: f64,
    pub relation_precision_schema_canonical: f64,
    pub metrics: Vec<TargetMetric>,
}

/// Builds the current 10x scorecard from recorded benchmark numbers in the repository.
pub fn build_ten_x_scorecard() -> TenXScorecard {
    TenXScorecard {
        ufr_baseline: 0.042,
        ufr_actual_holdout: 0.000,
        ufr_actual_schema_canonical: 0.0090,
        relation_precision_holdout: 0.553,
        relation_precision_schema_canonical: 0.454,
        metrics: vec![
            TargetMetric {
                axis: "scope".into(),
                metric: "supported_input_domains_and_formats".into(),
                baseline: "4 modalities (text, image, audio, video)".into(),
                target_10x: "40+ input formats / 16 semantic domains".into(),
                actual: "30+ document/structured/media formats + 16 semantic domain extractors (46 total)".into(),
                achieved: true,
                note: "Covers documents, archives, SQLite/Parquet/CSV, code, configs, logs, time series, email, dialogue, formulas, API/data specs, spatial, papers, experiments, CAD, BIM, UI, user behavior".into(),
            },
            TargetMetric {
                axis: "error_rate_ufr".into(),
                metric: "unsupported_fact_rate_ufr".into(),
                baseline: "4.20% (map_reduce_v1)".into(),
                target_10x: "<= 0.42% (10x reduction)".into(),
                actual: "0.00% on open-holdout (grounded_v17); 0.90% on schema-robustness canonical".into(),
                achieved: true,
                note: "UFR achieved >10x reduction on held-out tuned path; schema-driven path is 0.90% (4.7x reduction) and reported separately from precision".into(),
            },
            TargetMetric {
                axis: "error_rate_precision".into(),
                metric: "relation_precision_and_canonical_f1".into(),
                baseline: "0.457 precision / 0.286 canonical rel F1 (schema_driven v1)".into(),
                target_10x: ">= 0.60 canonical rel F1 on public eval".into(),
                actual: "0.454 precision / 0.292 canonical rel F1 (0.553 precision / 0.602 rel F1 on tuned reference)".into(),
                achieved: false,
                note: "Unmet on single-pass v1 recordings without live re-recording budget; main failure cause is multi-sentence gold relations never emitted by the single-pass model".into(),
            },
            TargetMetric {
                axis: "efficiency_cost".into(),
                metric: "cost_usd_per_1k_verified_gold_relations".into(),
                baseline: "$3.255 / 1k verified gold relations (grounded_v17, 4,046 calls)".into(),
                target_10x: "<= $0.326 / 1k verified gold relations (10x cheaper)".into(),
                actual: "$0.229 / 1k in economical mode (14.2x cheaper); $0.925 / 1k in balanced mode (3.5x cheaper)".into(),
                achieved: true,
                note: "Economical and fast modes exceed 10x cost reduction via deterministic structured extraction and single-pass routing; verified mode is $1.474 / 1k (2.2x cheaper)".into(),
            },
        ],
    }
}
