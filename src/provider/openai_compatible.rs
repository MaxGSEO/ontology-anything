//! A model server that speaks the OpenAI chat-completions API: Ollama, vLLM, LM Studio,
//! llama.cpp, a corporate gateway. No key is needed; nothing OpenRouter-specific is sent.

use async_trait::async_trait;
use reqwest::{Client, StatusCode};
use serde_json::Value;
use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};
use std::time::Duration;
use tracing::{info, warn};

use crate::config::ProviderEntry;
use crate::error::{EngineError, Result};
use crate::ir::Modality;
use crate::provider::openai_wire::{self as wire, CallFailure, RetryPolicy};
use crate::provider::{
    CompletionRequest, CompletionResponse, DecisionRequest, DecisionResponse, ModelProvider,
    ProviderCapabilities, BUILTIN_CLOUD_MODELS,
};

/// How structured output is asked for. A server that rejects one step gets the next.
const FORMAT_JSON_SCHEMA: u8 = 0;
const FORMAT_JSON_OBJECT: u8 = 1;
const FORMAT_NONE: u8 = 2;

fn format_name(step: u8) -> &'static str {
    match step {
        FORMAT_JSON_SCHEMA => "json_schema",
        FORMAT_JSON_OBJECT => "json_object",
        _ => "none",
    }
}

pub struct OpenAICompatibleProvider {
    config: ProviderEntry,
    client: Client,
    /// The `response_format` this server accepts, learned from its first rejection.
    format_step: AtomicU8,
    /// Set after the server rejects `logprobs` on a decision call.
    no_logprobs: AtomicBool,
}

impl OpenAICompatibleProvider {
    pub fn new(config: ProviderEntry) -> Result<Self> {
        config.validate()?;
        let mut config = config;
        config.base_url = config.server_url();
        let client = Client::builder()
            .timeout(Duration::from_secs(config.timeout_secs.max(1)))
            .build()
            .map_err(|e| EngineError::Config(format!("failed to build HTTP client: {e}")))?;
        info!(
            provider = %config.name,
            base_url = %config.base_url,
            text_model = %config.text_model,
            authorized = config.resolve_api_key().is_some(),
            "OpenAI-compatible provider registered"
        );
        Ok(Self {
            config,
            client,
            format_step: AtomicU8::new(FORMAT_JSON_SCHEMA),
            no_logprobs: AtomicBool::new(false),
        })
    }

    fn label(&self) -> &str {
        &self.config.name
    }

    fn policy(&self) -> RetryPolicy {
        RetryPolicy::new(self.config.max_retries, self.config.base_backoff_ms)
    }

    fn url(&self) -> String {
        wire::endpoint_url(&self.config.base_url, "chat/completions")
    }

    /// A model this server serves: a built-in OpenRouter id becomes the configured model.
    fn local_model(&self, requested: Option<String>, modality: Modality) -> String {
        match requested {
            Some(m) if BUILTIN_CLOUD_MODELS.contains(&m.as_str()) && !self.serves(&m) => {
                let local = self.default_model_for(modality);
                tracing::debug!(provider = %self.config.name, requested = %m, model = %local, "built-in cloud model id swapped for the server's model");
                local
            }
            Some(m) => m,
            None => self.default_model_for(modality),
        }
    }

    fn serves(&self, model: &str) -> bool {
        self.config.text_model == model
            || self.config.vision_model.as_deref() == Some(model)
            || self.config.audio_model.as_deref() == Some(model)
            || self.config.fallback_models.iter().any(|m| m == model)
    }

    /// The chosen model, then this provider's own fallbacks: never another server's ids.
    fn candidate_models(&self, req: &CompletionRequest) -> Vec<String> {
        let primary = self.local_model(req.model_override.clone(), req.modality);
        let mut models = vec![primary];
        for fb in &self.config.fallback_models {
            if !models.contains(fb) {
                models.push(fb.clone());
            }
        }
        models
    }

    fn build_payload(&self, model: &str, req: &CompletionRequest, step: u8) -> Value {
        let mut body = wire::chat_body(model, req);
        if let Some(ref schema) = req.json_schema {
            match step {
                FORMAT_JSON_SCHEMA => body["response_format"] = wire::json_schema_format(schema),
                FORMAT_JSON_OBJECT => {
                    body["response_format"] = serde_json::json!({ "type": "json_object" })
                }
                _ => {}
            }
        }
        body
    }

    /// Moves to the next structured-output step after the server rejected `from`.
    fn step_down(&self, from: u8, status: StatusCode, text: &str) {
        let to = from + 1;
        if self
            .format_step
            .compare_exchange(from, to, Ordering::AcqRel, Ordering::Acquire)
            .is_ok()
        {
            warn!(
                provider = %self.config.name,
                status = status.as_u16(),
                from = format_name(from),
                to = format_name(to),
                reply = %wire::truncate(text, 200),
                "server rejected response_format; this and later calls use the next format"
            );
        }
    }

    async fn call_once(
        &self,
        model: &str,
        api_key: Option<&str>,
        req: &CompletionRequest,
    ) -> std::result::Result<CompletionResponse, CallFailure> {
        let url = self.url();
        loop {
            let step = self.format_step.load(Ordering::Acquire);
            let payload = self.build_payload(model, req, step);
            let (status, text) =
                wire::post_json(&self.client, &url, api_key, &[], &payload).await?;
            if req.json_schema.is_some()
                && step < FORMAT_NONE
                && matches!(status.as_u16(), 400 | 422)
            {
                self.step_down(step, status, &text);
                continue;
            }
            wire::check_status(self.label(), status, &text, &format!("model '{model}'"))?;
            return wire::parse_completion(&text, model, self.label());
        }
    }

    async fn decide_once(
        &self,
        model: &str,
        api_key: Option<&str>,
        req: &DecisionRequest,
    ) -> std::result::Result<DecisionResponse, CallFailure> {
        let url = self.url();
        loop {
            let logprobs = req.logprobs && !self.no_logprobs.load(Ordering::Acquire);
            let payload = wire::decision_body(model, req, logprobs);
            let (status, text) =
                wire::post_json(&self.client, &url, api_key, &[], &payload).await?;
            if logprobs && matches!(status.as_u16(), 400 | 422) {
                if !self.no_logprobs.swap(true, Ordering::AcqRel) {
                    warn!(provider = %self.config.name, status = status.as_u16(), "server rejected logprobs; decision calls go on without them");
                }
                continue;
            }
            wire::check_status(
                self.label(),
                status,
                &text,
                &format!("decision model '{model}'"),
            )?;
            return wire::parse_decision(&text, model, self.label());
        }
    }
}

#[async_trait]
impl ModelProvider for OpenAICompatibleProvider {
    fn name(&self) -> &str {
        &self.config.name
    }

    fn capabilities(&self, _model: Option<&str>) -> ProviderCapabilities {
        // Which local model reads pictures or sound is the user's call; a model that
        // cannot answers with an error the user sees.
        ProviderCapabilities {
            structured_output: self.format_step.load(Ordering::Relaxed) < FORMAT_NONE,
            ..ProviderCapabilities::default()
        }
    }

    fn default_model_for(&self, modality: Modality) -> String {
        let pick = match modality {
            Modality::Text => None,
            Modality::Image | Modality::Video => self.config.vision_model.as_ref(),
            Modality::Audio => self.config.audio_model.as_ref(),
        };
        pick.unwrap_or(&self.config.text_model).clone()
    }

    fn endpoint(&self) -> Option<String> {
        Some(self.config.base_url.trim_end_matches('/').to_string())
    }

    fn max_output_tokens(&self) -> u32 {
        self.config.max_output_tokens.max(256)
    }

    async fn complete(&self, request: CompletionRequest) -> Result<CompletionResponse> {
        let api_key = self.config.resolve_api_key();
        let models = self.candidate_models(&request);
        wire::complete_with_fallback(self.label(), &models, self.policy(), |model| {
            let (api_key, request) = (api_key.as_deref(), &request);
            async move { self.call_once(&model, api_key, request).await }
        })
        .await
    }

    async fn decide(&self, request: DecisionRequest) -> Result<DecisionResponse> {
        let api_key = self.config.resolve_api_key();
        let model = self.local_model(Some(request.model.clone()), Modality::Text);
        wire::retry_call(self.label(), &model, self.policy(), || {
            self.decide_once(&model, api_key.as_deref(), &request)
        })
        .await
        .map_err(|f| {
            EngineError::Provider(format!(
                "{} decision model '{model}' failed: {}",
                self.config.name,
                f.message()
            ))
        })
    }
}

/// Model ids an OpenAI-compatible server lists at `GET {base_url}/models`.
pub async fn list_models(
    base_url: &str,
    api_key: Option<&str>,
    timeout: Duration,
) -> Result<Vec<String>> {
    let url = wire::endpoint_url(base_url, "models");
    let client = Client::builder()
        .timeout(timeout)
        .build()
        .map_err(|e| EngineError::Config(format!("failed to build HTTP client: {e}")))?;
    let mut rb = client.get(&url);
    if let Some(key) = api_key {
        rb = rb.bearer_auth(key);
    }
    let resp = rb
        .send()
        .await
        .map_err(|e| EngineError::Provider(format!("cannot reach {url}: {e}")))?;
    let status = resp.status();
    let text = resp
        .text()
        .await
        .map_err(|e| EngineError::Provider(format!("failed reading {url}: {e}")))?;
    if !status.is_success() {
        return Err(EngineError::Provider(format!(
            "{url} answered HTTP {}: {}",
            status.as_u16(),
            wire::truncate(&text, 200)
        )));
    }
    let parsed: Value = serde_json::from_str(&text)
        .map_err(|e| EngineError::Provider(format!("{url} did not answer JSON: {e}")))?;
    let models: Vec<String> = parsed["data"]
        .as_array()
        .or_else(|| parsed["models"].as_array())
        .map(|arr| {
            arr.iter()
                .filter_map(|m| m["id"].as_str().or_else(|| m["name"].as_str()))
                .map(str::to_string)
                .collect()
        })
        .unwrap_or_default();
    tracing::debug!(url = %url, models = models.len(), "server models listed");
    Ok(models)
}
