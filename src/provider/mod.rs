pub mod cassette;
pub mod mock;
pub mod offline;
pub mod ollama;
pub mod openai_compatible;
pub(crate) mod openai_wire;
pub mod openrouter;

use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

use crate::error::{EngineError, Result};
use crate::ir::Modality;
use crate::preprocess::{AudioPayload, ImagePayload};

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct ProviderCapabilities {
    pub vision: bool,
    pub audio: bool,
    pub structured_output: bool,
}

impl Default for ProviderCapabilities {
    fn default() -> Self {
        Self {
            vision: true,
            audio: true,
            structured_output: true,
        }
    }
}

#[derive(Debug, Clone)]
pub struct CompletionRequest {
    pub modality: Modality,
    pub system_prompt: String,
    pub user_prompt: String,
    pub images: Vec<ImagePayload>,
    pub audio: Option<AudioPayload>,
    pub json_schema: Option<Value>,
    pub model_override: Option<String>,
    pub temperature: Option<f32>,
    /// Output token limit for this call. `None` keeps the provider's legacy limit, so
    /// requests of the benchmark-tuned regimes stay byte-identical.
    pub max_tokens: Option<u32>,
}

#[derive(Debug, Clone)]
pub struct CompletionResponse {
    pub content: String,
    pub model_used: String,
    pub prompt_tokens: u64,
    pub completion_tokens: u64,
    /// Prompt tokens served from the provider's prompt cache (billed at the cached rate).
    pub cached_tokens: u64,
    /// Cost reported by the provider itself, kept for auditing the frozen price table.
    pub reported_cost_usd: Option<f64>,
    /// The reply stopped at the output token limit (`finish_reason: length`), so its
    /// JSON is likely cut off.
    pub truncated: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct TopTokenLogprob {
    pub token: String,
    pub logprob: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct TokenLogprob {
    pub token: String,
    pub logprob: f64,
    #[serde(default)]
    pub top_logprobs: Vec<TopTokenLogprob>,
}

#[derive(Debug, Clone)]
pub struct DecisionRequest {
    pub system_prompt: String,
    pub user_prompt: String,
    pub model: String,
    pub max_tokens: u32,
    pub logprobs: bool,
    pub top_logprobs: Option<u8>,
    pub temperature: Option<f32>,
}

#[derive(Debug, Clone)]
pub struct DecisionResponse {
    pub content: String,
    pub model_used: String,
    pub token_logprobs: Vec<TokenLogprob>,
    pub prompt_tokens: u64,
    pub completion_tokens: u64,
    pub cached_tokens: u64,
    pub reported_cost_usd: Option<f64>,
}

/// Typed question for System One / Decisions API models (e.g. TypeSafe Jev via
/// OpenRouter `POST /api/alpha/decisions`).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(tag = "type", rename_all = "lowercase")]
pub enum StructuredDecisionQuestion {
    /// Yes/no predicate check returning a calibrated probability in `[0.0, 1.0]`.
    Noul { instructions: String },
    /// Mutually exclusive label selection with per-option criteria and probability distribution.
    Choice {
        instructions: String,
        criteria: BTreeMap<String, String>,
    },
    /// Ordered rubric rating with scale criteria (0..k-1) and expected score.
    Score {
        instructions: String,
        criteria: Vec<String>,
    },
}

/// Request payload for System One / Decisions API (`state` + typed `questions`).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct StructuredDecisionRequest {
    pub model: String,
    pub state: String,
    pub questions: BTreeMap<String, StructuredDecisionQuestion>,
}

/// Typed answer returned by a System One / Decisions API model for one question key.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(tag = "type", rename_all = "lowercase")]
pub enum StructuredDecisionAnswer {
    Noul {
        noul: f64,
    },
    Choice {
        choice: String,
        #[serde(default)]
        probabilities: BTreeMap<String, f64>,
        #[serde(default)]
        confidence: Option<f64>,
    },
    Score {
        score: f64,
        #[serde(default)]
        probabilities: BTreeMap<String, f64>,
    },
}

impl StructuredDecisionAnswer {
    pub fn as_noul(&self) -> Option<f64> {
        match self {
            Self::Noul { noul } => Some(*noul),
            _ => None,
        }
    }

    pub fn as_choice(&self) -> Option<(&str, &BTreeMap<String, f64>)> {
        match self {
            Self::Choice {
                choice,
                probabilities,
                ..
            } => Some((choice.as_str(), probabilities)),
            _ => None,
        }
    }

    pub fn as_score(&self) -> Option<f64> {
        match self {
            Self::Score { score, .. } => Some(*score),
            _ => None,
        }
    }
}

/// Response from a System One / Decisions API call.
#[derive(Debug, Clone)]
pub struct StructuredDecisionResponse {
    pub model_used: String,
    pub answers: BTreeMap<String, StructuredDecisionAnswer>,
    pub prompt_tokens: u64,
    pub completion_tokens: u64,
    pub cached_tokens: u64,
    pub reported_cost_usd: Option<f64>,
}

/// Model ids the built-in strategies and defaults name on OpenRouter. A provider that
/// serves its own models (an OpenAI-compatible server) swaps them for its configured model
/// instead of sending a cloud id the server does not have.
pub const BUILTIN_CLOUD_MODELS: &[&str] = &[
    "google/gemini-3-flash-preview",
    "google/gemini-3.5-flash",
    "google/gemini-2.5-flash",
    "google/gemini-2.5-flash-001",
    "google/gemini-2.5-flash-lite",
    "openai/gpt-4o-mini",
    "openai/gpt-5.6-luna",
    "typesafe/jev",
    "typesafe/jev-1.14",
    "typesafe/jev-1.14-20261014",
];

/// Output token limit a request gets when it names none (`max_tokens: None`). The
/// benchmark-tuned regimes were recorded with it, so it stays.
pub const LEGACY_MAX_TOKENS: u32 = 2048;
/// Default output token limit for schema-driven extraction calls.
pub const DEFAULT_MAX_OUTPUT_TOKENS: u32 = 16_384;

#[async_trait]
pub trait ModelProvider: Send + Sync {
    fn name(&self) -> &str;

    fn capabilities(&self, _model: Option<&str>) -> ProviderCapabilities {
        ProviderCapabilities::default()
    }

    fn default_model_for(&self, modality: Modality) -> String;

    /// Base URL the provider sends requests to, when it has one. It is part of the result
    /// cache key, so two servers behind one provider name never share results.
    fn endpoint(&self) -> Option<String> {
        None
    }

    /// Model this provider sends Decisions API calls to (`decide_structured`), or `None`
    /// when it has no Decisions API or it is turned off. Strategies skip the calibrated
    /// decision stages and keep their LLM-only path when this is `None`.
    fn decision_model(&self) -> Option<String> {
        None
    }

    /// Whether a pinned run (`pin_models`) may use this provider. `false` for a provider
    /// that would replace the benchmark models with its own, so that run fails with a
    /// clear error instead of silently running on other models.
    fn serves_pinned_models(&self) -> bool {
        true
    }

    /// Output token limit for schema-driven extraction calls (`[provider.openrouter]
    /// max_output_tokens`, env `OPENROUTER_MAX_OUTPUT_TOKENS`).
    fn max_output_tokens(&self) -> u32 {
        DEFAULT_MAX_OUTPUT_TOKENS
    }

    /// True for the per-request backbone router (`pipeline::backbone`), so it is not
    /// wrapped twice when one strategy delegates to another.
    fn routes_backbone(&self) -> bool {
        false
    }

    async fn complete(&self, request: CompletionRequest) -> Result<CompletionResponse>;

    /// Closed-set decision / verification / calibrated logprob scoring call.
    /// Providers that natively support token logprobs (e.g. OpenRouter, Cassette)
    /// override this to populate `token_logprobs`.
    async fn decide(&self, request: DecisionRequest) -> Result<DecisionResponse> {
        let resp = self
            .complete(CompletionRequest {
                max_tokens: None,
                modality: Modality::Text,
                system_prompt: request.system_prompt,
                user_prompt: request.user_prompt,
                images: vec![],
                audio: None,
                json_schema: None,
                model_override: Some(request.model),
                temperature: request.temperature,
            })
            .await?;
        Ok(DecisionResponse {
            content: resp.content,
            model_used: resp.model_used,
            token_logprobs: Vec::new(),
            prompt_tokens: resp.prompt_tokens,
            completion_tokens: resp.completion_tokens,
            cached_tokens: resp.cached_tokens,
            reported_cost_usd: resp.reported_cost_usd,
        })
    }

    /// System One / Decisions API call (`state` + typed `questions` -> calibrated typed
    /// probabilities/choices, e.g. TypeSafe Jev on OpenRouter `/api/alpha/decisions`).
    async fn decide_structured(
        &self,
        _request: StructuredDecisionRequest,
    ) -> Result<StructuredDecisionResponse> {
        Err(EngineError::Provider(format!(
            "provider '{}' does not support structured Decisions API calls",
            self.name()
        )))
    }
}

#[derive(Default)]
pub struct ProviderRegistry {
    providers: HashMap<String, Arc<dyn ModelProvider>>,
    default_name: String,
}

impl ProviderRegistry {
    pub fn new(default_name: impl Into<String>) -> Self {
        Self {
            providers: HashMap::new(),
            default_name: default_name.into(),
        }
    }

    pub fn register(&mut self, provider: Arc<dyn ModelProvider>) {
        self.providers.insert(provider.name().to_string(), provider);
    }

    pub fn contains(&self, name: &str) -> bool {
        self.providers.contains_key(name)
    }

    /// Names of every registered provider, sorted.
    pub fn names(&self) -> Vec<String> {
        let mut names: Vec<String> = self.providers.keys().cloned().collect();
        names.sort();
        names
    }

    pub fn set_default(&mut self, name: impl Into<String>) {
        self.default_name = name.into();
    }

    pub fn get(&self, name: Option<&str>) -> Result<Arc<dyn ModelProvider>> {
        let key = name.unwrap_or(&self.default_name);
        self.providers.get(key).cloned().ok_or_else(|| {
            EngineError::BadRequest(format!(
                "unknown model provider: '{key}' (registered: {})",
                self.names().join(", ")
            ))
        })
    }

    pub fn default_name(&self) -> &str {
        &self.default_name
    }
}

/// Counts replies cut off at the output token limit for callers that do not handle it
/// themselves (requests with `max_tokens: None`; schema-driven extraction sets a limit and
/// splits its chunk instead). The engine turns a non-zero count into `meta.partial` and a
/// warning, so a cut-off reply never passes for a complete result.
pub struct TruncationWatch {
    inner: Arc<dyn ModelProvider>,
    cut: std::sync::atomic::AtomicUsize,
    /// Models that answered since the last [`Self::take_models`], in first-use order,
    /// and whether a decision model was asked: the lineage of the facts made meanwhile.
    used: std::sync::Mutex<(Vec<String>, bool)>,
}

impl TruncationWatch {
    pub fn new(inner: Arc<dyn ModelProvider>) -> Self {
        Self {
            inner,
            cut: std::sync::atomic::AtomicUsize::new(0),
            used: std::sync::Mutex::new((Vec::new(), false)),
        }
    }

    fn note_model(&self, model: &str, decision: bool) {
        let mut used = self.used.lock().unwrap();
        if !model.is_empty() && !used.0.iter().any(|m| m == model) {
            used.0.push(model.to_string());
        }
        used.1 |= decision;
    }

    /// Models used since the last call, and whether a decision model was among them.
    pub fn take_models(&self) -> (Vec<String>, bool) {
        std::mem::take(&mut *self.used.lock().unwrap())
    }

    /// Replies cut off so far.
    pub fn cut_off(&self) -> usize {
        self.cut.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// The warning for `n` cut-off replies.
    pub fn warning(n: usize) -> String {
        format!(
            "{n} model repl{} hit the output token limit and were cut off; facts from the cut-off part are missing",
            if n == 1 { "y" } else { "ies" }
        )
    }
}

#[async_trait]
impl ModelProvider for TruncationWatch {
    fn name(&self) -> &str {
        self.inner.name()
    }
    fn capabilities(&self, model: Option<&str>) -> ProviderCapabilities {
        self.inner.capabilities(model)
    }
    fn default_model_for(&self, modality: Modality) -> String {
        self.inner.default_model_for(modality)
    }
    fn endpoint(&self) -> Option<String> {
        self.inner.endpoint()
    }
    fn decision_model(&self) -> Option<String> {
        self.inner.decision_model()
    }
    fn serves_pinned_models(&self) -> bool {
        self.inner.serves_pinned_models()
    }
    fn max_output_tokens(&self) -> u32 {
        self.inner.max_output_tokens()
    }
    fn routes_backbone(&self) -> bool {
        self.inner.routes_backbone()
    }
    async fn complete(&self, request: CompletionRequest) -> Result<CompletionResponse> {
        let handled = request.max_tokens.is_some();
        let resp = self.inner.complete(request).await?;
        self.note_model(&resp.model_used, false);
        if resp.truncated && !handled {
            self.cut.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            tracing::warn!(provider = %self.inner.name(), model = %resp.model_used, "reply cut off at the output token limit; result marked partial");
        }
        Ok(resp)
    }
    async fn decide(&self, request: DecisionRequest) -> Result<DecisionResponse> {
        let resp = self.inner.decide(request).await?;
        self.note_model(&resp.model_used, true);
        Ok(resp)
    }
    async fn decide_structured(
        &self,
        request: StructuredDecisionRequest,
    ) -> Result<StructuredDecisionResponse> {
        let resp = self.inner.decide_structured(request).await?;
        self.note_model(&resp.model_used, true);
        Ok(resp)
    }
}
