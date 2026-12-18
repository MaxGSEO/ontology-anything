pub mod backbone;
pub mod bundle;
pub mod deterministic;
pub mod diagram;
pub mod direction;
pub mod entity_typing;
pub mod evidence_levels;
pub mod fact_status;
pub mod grounded_v10;
pub mod grounded_v11;
pub mod grounded_v12;
pub mod grounded_v13;
pub mod grounded_v14;
pub mod grounded_v15;
pub mod grounded_v16;
pub mod grounded_v17;
pub mod grounded_v2;
pub mod grounded_v3;
pub mod grounded_v4;
pub mod grounded_v5;
pub mod grounded_v6;
pub mod grounded_v7;
pub mod grounded_v8;
pub mod grounded_v9;
mod junction_rows;
pub mod lineage;
pub mod map_reduce_v1;
pub mod nary;
pub mod plugin;
pub mod relation_counts;
pub mod resolver;
pub mod routing;
pub mod schema_driven;
pub mod semantics;
pub mod stages;
pub mod transcript;
pub mod validator;
pub mod verifier;

use async_trait::async_trait;
use std::collections::HashMap;
use std::sync::Arc;
use tokio::sync::Semaphore;

use crate::error::{EngineError, Result};
use crate::ir::{Entity, OntologyIR, Relation};
use crate::metrics::EngineMetrics;
use crate::pipeline::validator::ValidationViolation;
use crate::preprocess::{MultimodalChunk, PreprocessedInput};
use crate::provider::ModelProvider;
use crate::schema::{ExtractionOptions, OntologySchema, SchemaMode};

#[derive(Clone)]
pub struct PipelineContext {
    pub provider: Arc<dyn ModelProvider>,
    pub ai_semaphore: Arc<Semaphore>,
    pub metrics: Arc<EngineMetrics>,
    pub filename: String,
}

#[async_trait]
pub trait ExtractionStrategy: Send + Sync {
    fn name(&self) -> &str;

    /// One line for `ontology-anything strategies` and `GET /v1/strategies`.
    fn describe(&self) -> Option<String> {
        None
    }

    async fn extract(
        &self,
        input: &PreprocessedInput,
        options: &ExtractionOptions,
        ctx: &PipelineContext,
    ) -> Result<OntologyIR>;

    /// Optional fast path that serializes directly to JSON bytes without materializing
    /// an intermediate `OntologyIR` (`BTreeMap`s + `Vec<Entity>` + `Vec<Relation>`).
    /// Returns `Ok(None)` to fall back to [`extract`] + serializer.
    async fn extract_json_direct(
        &self,
        _input: &PreprocessedInput,
        _options: &ExtractionOptions,
        _ctx: &PipelineContext,
    ) -> Result<Option<Vec<u8>>> {
        Ok(None)
    }

    /// Optional fast path matching [`extract_json_direct`] that returns `OntologyIR`
    /// directly so the engine can stamp lineage and serialize once without a JSON
    /// serialize-then-deserialize round-trip.
    async fn extract_ir_direct(
        &self,
        _input: &PreprocessedInput,
        _options: &ExtractionOptions,
        _ctx: &PipelineContext,
    ) -> Result<Option<OntologyIR>> {
        Ok(None)
    }
}

impl PipelineContext {
    /// `--offline` parses tables only. When a document mixes tables with prose (a title,
    /// a caption, a paragraph), the prose would need a model: skip it with a warning and
    /// keep the table facts instead of failing the whole file. `prose_chars` is the
    /// residual prose length; a document with no tables still fails on the model call.
    pub fn skip_prose_offline(&self, strategy: &str, prose_chars: usize) -> bool {
        let offline = self.provider.name() == crate::provider::offline::OFFLINE_PROVIDER;
        if offline && prose_chars > 0 {
            tracing::warn!(
                strategy,
                file = %self.filename,
                prose_chars,
                "offline: skipped prose next to tables; returning table facts only"
            );
        }
        offline
    }
}

// Modular stage traits for independent stage replacement and benchmarking
#[async_trait]
pub trait SchemaInducer: Send + Sync {
    async fn induce_schema(
        &self,
        sample_chunks: &[MultimodalChunk],
        ctx: &PipelineContext,
        model_override: Option<&str>,
    ) -> Result<OntologySchema>;
}

pub trait EntityResolver: Send + Sync {
    fn resolve(
        &self,
        entities: Vec<Entity>,
        relations: Vec<Relation>,
    ) -> (Vec<Entity>, Vec<Relation>);
}

pub trait SchemaValidator: Send + Sync {
    fn validate(
        &self,
        schema: &OntologySchema,
        mode: SchemaMode,
        entities: &[Entity],
        relations: &[Relation],
    ) -> Vec<ValidationViolation>;
}

pub struct DefaultEntityResolver;

impl EntityResolver for DefaultEntityResolver {
    fn resolve(
        &self,
        entities: Vec<Entity>,
        relations: Vec<Relation>,
    ) -> (Vec<Entity>, Vec<Relation>) {
        resolver::resolve_entities_and_relations(entities, relations)
    }
}

pub use verifier::Verifier;

pub struct DefaultSchemaValidator;

impl SchemaValidator for DefaultSchemaValidator {
    fn validate(
        &self,
        schema: &OntologySchema,
        mode: SchemaMode,
        entities: &[Entity],
        relations: &[Relation],
    ) -> Vec<ValidationViolation> {
        validator::validate_graph(schema, mode, entities, relations)
    }
}

/// The strategy a request gets when it names none. `scripts/next_version.sh promote`
/// moves it to a new version only after that version beats it on both benchmarks.
pub const DEFAULT_STRATEGY: &str = "grounded_v17";

/// Where a registered strategy comes from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum StrategyKind {
    /// Ships with the engine.
    Builtin,
    /// Added at runtime: a Rust `ExtractionStrategy` or an external command.
    Custom,
}

/// One row of [`StrategyRegistry::list`].
#[derive(Debug, Clone, serde::Serialize)]
pub struct StrategyInfo {
    pub name: String,
    pub kind: StrategyKind,
    pub default: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
}

pub struct StrategyRegistry {
    strategies: HashMap<String, Arc<dyn ExtractionStrategy>>,
    builtin: std::collections::HashSet<String>,
    default_name: String,
}

impl Default for StrategyRegistry {
    fn default() -> Self {
        let mut reg = Self {
            strategies: HashMap::new(),
            builtin: Default::default(),
            default_name: DEFAULT_STRATEGY.to_string(),
        };
        reg.register(Arc::new(map_reduce_v1::MapReduceV1Strategy::default()));
        reg.register(Arc::new(grounded_v2::GroundedV2Strategy::default()));
        reg.register(Arc::new(grounded_v3::GroundedV3Strategy::default()));
        reg.register(Arc::new(grounded_v4::GroundedV4Strategy::default()));
        reg.register(Arc::new(grounded_v5::GroundedV5Strategy::default()));
        reg.register(Arc::new(grounded_v6::GroundedV6Strategy::default()));
        reg.register(Arc::new(grounded_v7::GroundedV7Strategy::default()));
        reg.register(Arc::new(grounded_v8::GroundedV8Strategy::default()));
        reg.register(Arc::new(grounded_v9::GroundedV9Strategy::default()));
        reg.register(Arc::new(grounded_v10::GroundedV10Strategy::default()));
        reg.register(Arc::new(grounded_v11::GroundedV11Strategy::default()));
        reg.register(Arc::new(grounded_v12::GroundedV12Strategy::default()));
        reg.register(Arc::new(grounded_v13::GroundedV13Strategy::default()));
        reg.register(Arc::new(grounded_v14::GroundedV14Strategy::default()));
        reg.register(Arc::new(grounded_v15::GroundedV15Strategy::default()));
        reg.register(Arc::new(grounded_v16::GroundedV16Strategy::default()));
        reg.register(Arc::new(grounded_v17::GroundedV17Strategy::default()));
        reg.builtin = reg.strategies.keys().cloned().collect();
        reg
    }
}

impl StrategyRegistry {
    /// Adds a strategy, replacing any strategy of the same name.
    pub fn register(&mut self, strategy: Arc<dyn ExtractionStrategy>) {
        let name = strategy.name().to_string();
        if self.builtin.remove(&name) {
            tracing::warn!(strategy = %name, "custom strategy replaces the built-in one");
        }
        tracing::debug!(strategy = %name, "strategy registered");
        self.strategies.insert(name, strategy);
    }

    /// Makes `name` the strategy used when a request names none.
    pub fn set_default(&mut self, name: &str) -> Result<()> {
        if !self.strategies.contains_key(name) {
            return Err(EngineError::Config(format!(
                "default strategy '{name}' is not registered; known: {}",
                self.names().join(", ")
            )));
        }
        tracing::info!(strategy = %name, "default strategy set");
        self.default_name = name.to_string();
        Ok(())
    }

    pub fn default_name(&self) -> &str {
        &self.default_name
    }

    /// True when `name` is a strategy that ships with the engine (not a plugin, nor a
    /// custom strategy that replaced a built-in one).
    pub fn is_builtin(&self, name: &str) -> bool {
        self.builtin.contains(name)
    }

    /// Every registered name, sorted.
    pub fn names(&self) -> Vec<String> {
        let mut names: Vec<String> = self.strategies.keys().cloned().collect();
        names.sort_by_key(|n| natural_key(n));
        names
    }

    /// Every strategy with where it comes from, custom ones first.
    pub fn list(&self) -> Vec<StrategyInfo> {
        let mut rows: Vec<StrategyInfo> = self
            .names()
            .into_iter()
            .map(|name| {
                let s = &self.strategies[&name];
                StrategyInfo {
                    kind: if self.builtin.contains(&name) {
                        StrategyKind::Builtin
                    } else {
                        StrategyKind::Custom
                    },
                    default: name == self.default_name,
                    description: s.describe(),
                    name,
                }
            })
            .collect();
        rows.sort_by_key(|r| r.kind == StrategyKind::Builtin);
        rows
    }

    /// Looks up a strategy; an empty name means the default one.
    pub fn get(&self, name: &str) -> Result<Arc<dyn ExtractionStrategy>> {
        let key = if name.trim().is_empty() {
            &self.default_name
        } else {
            name
        };
        self.strategies.get(key).cloned().ok_or_else(|| {
            EngineError::BadRequest(format!(
                "unknown extraction_strategy: '{key}' (known: {})",
                self.names().join(", ")
            ))
        })
    }
}

/// Sorts `grounded_v9` before `grounded_v10`.
fn natural_key(s: &str) -> (String, u64) {
    let digits: String = s.chars().rev().take_while(|c| c.is_ascii_digit()).collect();
    let n = digits
        .chars()
        .rev()
        .collect::<String>()
        .parse()
        .unwrap_or(0);
    (s[..s.len() - digits.len()].to_string(), n)
}
