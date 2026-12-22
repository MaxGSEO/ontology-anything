//! Per-request model backbone for the grounded strategies.
//!
//! The benchmark-tuned stages of `grounded_v14`..`grounded_v17` name the models they were
//! calibrated on (`FIXED_LLM_MODEL`, `FIXED_DECISION_MODEL`). Those names are only kept
//! when a run pins them (`ExtractionOptions::pin_models`, set by `ontology_bench`). In
//! every other run the [`BackboneRouter`] rewrites them on the way to the provider:
//!
//! - generative calls use the request's `options.provider.model`, else the provider's
//!   configured model for the modality (`provider.openrouter.text_model` and friends);
//! - Decisions API calls use the provider's configured decision model, and fail fast
//!   (without a network call) when the provider has none, so every caller keeps its
//!   LLM-only fallback.

use async_trait::async_trait;
use std::sync::Arc;
use tracing::debug;

use crate::error::{EngineError, Result};
use crate::ir::{Modality, OntologyIR};
use crate::pipeline::grounded_v14::{FIXED_DECISION_MODEL, FIXED_LLM_MODEL};
use crate::pipeline::PipelineContext;
use crate::provider::{
    CompletionRequest, CompletionResponse, DecisionRequest, DecisionResponse, ModelProvider,
    ProviderCapabilities, StructuredDecisionRequest, StructuredDecisionResponse,
};
use crate::schema::ExtractionOptions;

/// Models one request runs on.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Backbone {
    pub pinned: bool,
    /// Explicit generative model; `None` means the provider's configured model.
    pub llm: Option<String>,
    /// Decisions API model; `None` means no Decisions API for this request.
    pub decision: Option<String>,
}

impl Backbone {
    pub fn resolve(options: &ExtractionOptions, provider: &dyn ModelProvider) -> Self {
        if options.pin_models {
            return Self {
                pinned: true,
                llm: Some(FIXED_LLM_MODEL.to_string()),
                decision: Some(FIXED_DECISION_MODEL.to_string()),
            };
        }
        Self {
            pinned: false,
            llm: options
                .provider
                .as_ref()
                .and_then(|p| p.model.clone())
                .filter(|m| !m.trim().is_empty()),
            decision: provider.decision_model(),
        }
    }

    /// The generative model a call on `modality` ends up with.
    pub fn llm_for(&self, provider: &dyn ModelProvider, modality: Modality) -> String {
        self.llm
            .clone()
            .unwrap_or_else(|| provider.default_model_for(modality))
    }
}

/// Wraps the request's provider and maps the benchmark model names to the resolved backbone.
pub struct BackboneRouter {
    inner: Arc<dyn ModelProvider>,
    backbone: Backbone,
}

impl BackboneRouter {
    pub fn new(inner: Arc<dyn ModelProvider>, backbone: Backbone) -> Self {
        Self { inner, backbone }
    }

    fn map_llm(&self, requested: Option<String>, modality: Modality) -> Option<String> {
        if self.backbone.pinned {
            return requested;
        }
        match requested {
            // The tuned stages ask for the benchmark model by name: give them the user's.
            Some(m) if m == FIXED_LLM_MODEL => Some(self.backbone.llm_for(&*self.inner, modality)),
            Some(m) => Some(m),
            None => self.backbone.llm.clone(),
        }
    }
}

#[async_trait]
impl ModelProvider for BackboneRouter {
    fn name(&self) -> &str {
        self.inner.name()
    }

    fn capabilities(&self, model: Option<&str>) -> ProviderCapabilities {
        let mapped = self.map_llm(model.map(str::to_string), Modality::Text);
        self.inner.capabilities(mapped.as_deref())
    }

    fn default_model_for(&self, modality: Modality) -> String {
        if self.backbone.pinned {
            return FIXED_LLM_MODEL.to_string();
        }
        self.backbone.llm_for(&*self.inner, modality)
    }

    fn decision_model(&self) -> Option<String> {
        self.backbone.decision.clone()
    }

    fn endpoint(&self) -> Option<String> {
        self.inner.endpoint()
    }

    fn serves_pinned_models(&self) -> bool {
        self.inner.serves_pinned_models()
    }

    fn max_output_tokens(&self) -> u32 {
        self.inner.max_output_tokens()
    }

    fn routes_backbone(&self) -> bool {
        true
    }

    async fn complete(&self, mut request: CompletionRequest) -> Result<CompletionResponse> {
        request.model_override = self.map_llm(request.model_override.take(), request.modality);
        self.inner.complete(request).await
    }

    async fn decide(&self, mut request: DecisionRequest) -> Result<DecisionResponse> {
        if !self.backbone.pinned {
            if request.model == FIXED_DECISION_MODEL {
                request.model = match self.backbone.decision.clone() {
                    Some(m) => m,
                    None => self.backbone.llm_for(&*self.inner, Modality::Text),
                };
            } else if request.model == FIXED_LLM_MODEL {
                request.model = self.backbone.llm_for(&*self.inner, Modality::Text);
            }
        }
        self.inner.decide(request).await
    }

    async fn decide_structured(
        &self,
        mut request: StructuredDecisionRequest,
    ) -> Result<StructuredDecisionResponse> {
        if !self.backbone.pinned {
            let Some(model) = self.backbone.decision.clone() else {
                return Err(EngineError::Provider(format!(
                    "provider '{}' has no Decisions API for this request; using the LLM-only path",
                    self.inner.name()
                )));
            };
            request.model = model;
        }
        self.inner.decide_structured(request).await
    }
}

/// A context whose provider follows the request's backbone. Wrapping is idempotent.
pub fn route(options: &ExtractionOptions, ctx: &PipelineContext) -> PipelineContext {
    if ctx.provider.routes_backbone() {
        return ctx.clone();
    }
    let backbone = Backbone::resolve(options, &*ctx.provider);
    debug!(
        file = %ctx.filename,
        pinned = backbone.pinned,
        llm = backbone.llm.as_deref().unwrap_or("provider default"),
        decision = backbone.decision.as_deref().unwrap_or("none"),
        "backbone resolved"
    );
    PipelineContext {
        provider: Arc::new(BackboneRouter::new(ctx.provider.clone(), backbone)),
        ai_semaphore: ctx.ai_semaphore.clone(),
        metrics: ctx.metrics.clone(),
        filename: ctx.filename.clone(),
    }
}

/// `meta.model_used` for a run: the pinned model, else the model the backbone resolved to.
pub fn model_label(
    options: &ExtractionOptions,
    ctx: &PipelineContext,
    modality: Modality,
) -> String {
    Backbone::resolve(options, &*ctx.provider).llm_for(&*ctx.provider, modality)
}

/// Unpinned runs report the model they really used, not the benchmark model name.
pub fn relabel(
    ir: &mut OntologyIR,
    options: &ExtractionOptions,
    ctx: &PipelineContext,
    modality: Modality,
) {
    if !options.pin_models && ir.meta.model_used == FIXED_LLM_MODEL {
        ir.meta.model_used = model_label(options, ctx, modality);
    }
}

/// [`relabel`] for a direct-JSON result.
pub fn relabel_bytes(
    bytes: Vec<u8>,
    options: &ExtractionOptions,
    ctx: &PipelineContext,
    modality: Modality,
) -> Vec<u8> {
    if options.pin_models {
        return bytes;
    }
    let label = model_label(options, ctx, modality);
    if label == FIXED_LLM_MODEL {
        return bytes;
    }
    let from = format!("\"model_used\":\"{FIXED_LLM_MODEL}\"");
    let Some(pos) = bytes.windows(from.len()).position(|w| w == from.as_bytes()) else {
        return bytes;
    };
    let to = serde_json::to_string(&label).unwrap_or_default();
    let mut out = Vec::with_capacity(bytes.len() + to.len());
    out.extend_from_slice(&bytes[..pos]);
    out.extend_from_slice(b"\"model_used\":");
    out.extend_from_slice(to.as_bytes());
    out.extend_from_slice(&bytes[pos + from.len()..]);
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::provider::mock::MockModelProvider;
    use crate::schema::ProviderOptions;
    use std::sync::Mutex;

    struct Spy {
        seen: Mutex<Vec<String>>,
        decision: Option<String>,
    }

    #[async_trait]
    impl ModelProvider for Spy {
        fn name(&self) -> &str {
            "spy"
        }
        fn default_model_for(&self, m: Modality) -> String {
            format!("config/{}", m.as_str())
        }
        fn decision_model(&self) -> Option<String> {
            self.decision.clone()
        }
        async fn complete(&self, r: CompletionRequest) -> Result<CompletionResponse> {
            let m = r
                .model_override
                .clone()
                .unwrap_or_else(|| "<default>".into());
            self.seen.lock().unwrap().push(m.clone());
            Ok(CompletionResponse {
                truncated: false,
                content: String::new(),
                model_used: m,
                prompt_tokens: 0,
                completion_tokens: 0,
                cached_tokens: 0,
                reported_cost_usd: None,
            })
        }
        async fn decide_structured(
            &self,
            r: StructuredDecisionRequest,
        ) -> Result<StructuredDecisionResponse> {
            self.seen
                .lock()
                .unwrap()
                .push(format!("decide:{}", r.model));
            Ok(StructuredDecisionResponse {
                model_used: r.model,
                answers: Default::default(),
                prompt_tokens: 0,
                completion_tokens: 0,
                cached_tokens: 0,
                reported_cost_usd: None,
            })
        }
    }

    fn req(model: Option<&str>, modality: Modality) -> CompletionRequest {
        CompletionRequest {
            max_tokens: None,
            modality,
            system_prompt: String::new(),
            user_prompt: String::new(),
            images: vec![],
            audio: None,
            json_schema: None,
            model_override: model.map(str::to_string),
            temperature: None,
        }
    }

    fn sreq() -> StructuredDecisionRequest {
        StructuredDecisionRequest {
            model: FIXED_DECISION_MODEL.into(),
            state: String::new(),
            questions: Default::default(),
        }
    }

    #[tokio::test]
    async fn request_model_replaces_the_benchmark_model() {
        let spy = Arc::new(Spy {
            seen: Mutex::default(),
            decision: Some("acme/judge".into()),
        });
        let opts = ExtractionOptions {
            provider: Some(ProviderOptions {
                name: None,
                model: Some("acme/big".into()),
            }),
            ..Default::default()
        };
        let r = BackboneRouter::new(spy.clone(), Backbone::resolve(&opts, &*spy));
        r.complete(req(Some(FIXED_LLM_MODEL), Modality::Text))
            .await
            .unwrap();
        r.complete(req(None, Modality::Text)).await.unwrap();
        r.decide_structured(sreq()).await.unwrap();
        assert_eq!(
            *spy.seen.lock().unwrap(),
            vec!["acme/big", "acme/big", "decide:acme/judge"]
        );
    }

    #[tokio::test]
    async fn config_model_is_used_without_a_request_model() {
        let spy = Arc::new(Spy {
            seen: Mutex::default(),
            decision: None,
        });
        let opts = ExtractionOptions::default();
        let r = BackboneRouter::new(spy.clone(), Backbone::resolve(&opts, &*spy));
        r.complete(req(Some(FIXED_LLM_MODEL), Modality::Image))
            .await
            .unwrap();
        r.complete(req(Some("explicit/x"), Modality::Text))
            .await
            .unwrap();
        // No Decisions API: fails fast, without reaching the provider.
        assert!(r.decide_structured(sreq()).await.is_err());
        assert_eq!(
            *spy.seen.lock().unwrap(),
            vec!["config/image", "explicit/x"]
        );
        assert_eq!(r.decision_model(), None);
    }

    #[tokio::test]
    async fn pinned_runs_keep_the_benchmark_backbone() {
        let spy = Arc::new(Spy {
            seen: Mutex::default(),
            decision: None,
        });
        let opts = ExtractionOptions {
            pin_models: true,
            provider: Some(ProviderOptions {
                name: None,
                model: Some("acme/big".into()),
            }),
            ..Default::default()
        };
        let r = BackboneRouter::new(spy.clone(), Backbone::resolve(&opts, &*spy));
        r.complete(req(Some(FIXED_LLM_MODEL), Modality::Text))
            .await
            .unwrap();
        r.decide_structured(sreq()).await.unwrap();
        assert_eq!(
            *spy.seen.lock().unwrap(),
            vec![
                FIXED_LLM_MODEL.to_string(),
                format!("decide:{FIXED_DECISION_MODEL}")
            ]
        );
    }

    #[test]
    fn routing_is_idempotent() {
        let ctx = PipelineContext {
            provider: Arc::new(MockModelProvider::new("m")),
            ai_semaphore: Arc::new(tokio::sync::Semaphore::new(1)),
            metrics: Arc::new(crate::metrics::EngineMetrics::default()),
            filename: "f".into(),
        };
        let once = route(&ExtractionOptions::default(), &ctx);
        assert!(once.provider.routes_backbone());
        let twice = route(&ExtractionOptions::default(), &once);
        assert!(Arc::ptr_eq(&once.provider, &twice.provider));
    }
}
