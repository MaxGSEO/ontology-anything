//! Local Ollama backend over Ollama's native chat API (`POST {base_url}/api/chat`).
//!
//! - JSON-schema output goes through `format`, images through `images[]` (base64),
//!   usage comes from `prompt_eval_count` / `eval_count`.
//! - No audio. An API key is optional (`api_key_env`, for a gateway in front of Ollama).
//!   There is no fallback to OpenRouter or any other provider: when the Ollama server or
//!   model fails, the call fails with an error that says why.
//! - Configured as a `[[providers]]` entry with `kind = "ollama"`; `num_ctx`, `keep_alive`,
//!   `think` and `decision_model` are its extra keys. Built-in OpenRouter model ids are
//!   swapped for the configured model, as for an OpenAI-compatible server.
//! - Prompts and document text are never logged or put into error messages, and neither
//!   is the server's own error text, which can quote them: errors name the HTTP status
//!   and the kind of failure only.
//! - Redirects are not followed, so a request never leaves the configured `base_url`.
//! - Optional structured decisions (`decide_structured`) go to Ollama's System One endpoint
//!   (`POST {base_url}/v1/systemone`) and a local decision model such as `d3` or
//!   `nimble`, which takes the same `state` + typed `questions` as the OpenRouter
//!   Decisions API. Every answer is validated against the request. The scores come from
//!   the local model and are not TypeSafe Jev's calibration.

use async_trait::async_trait;
use base64::Engine as _;
use rand::Rng;
use reqwest::{Client, StatusCode};
use serde_json::{json, Map, Value};
use std::collections::BTreeMap;
use std::time::Duration;
use tracing::{debug, warn};

use crate::config::{ProviderEntry, DEFAULT_OLLAMA_NUM_CTX};
use crate::error::{EngineError, Result};
use crate::ir::Modality;
use crate::preprocess::ImagePayload;
use crate::provider::{
    CompletionRequest, CompletionResponse, ModelProvider, ProviderCapabilities,
    StructuredDecisionAnswer, StructuredDecisionQuestion, StructuredDecisionRequest,
    StructuredDecisionResponse, BUILTIN_CLOUD_MODELS, LEGACY_MAX_TOKENS,
};

/// How far a returned probability distribution may sum away from 1 before the answer is
/// rejected. Within it, the distribution is rescaled to sum to 1.
const PROBABILITY_SUM_TOLERANCE: f64 = 0.05;

pub struct OllamaProvider {
    config: ProviderEntry,
    client: Client,
}

enum CallFailure {
    Retryable(String),
    Fatal(String),
}

impl OllamaProvider {
    pub fn new(config: ProviderEntry) -> Result<Self> {
        config.validate()?;
        let mut config = config;
        // One normalized address for requests, the cache key (`endpoint()`) and logs.
        config.base_url = config.server_url();
        let client = http_client(Duration::from_secs(config.timeout_secs.max(1)))?;
        Ok(Self { config, client })
    }

    fn base_url(&self) -> &str {
        &self.config.base_url
    }

    fn label(&self) -> &str {
        &self.config.name
    }

    fn vision_model(&self) -> Option<&str> {
        self.config
            .vision_model
            .as_deref()
            .map(str::trim)
            .filter(|m| !m.is_empty())
    }

    /// Only the configured `vision_model` gets images.
    fn is_vision_model(&self, model: &str) -> bool {
        self.vision_model() == Some(model.trim())
    }

    /// The local decision model, when one is configured.
    fn configured_decision_model(&self) -> Option<String> {
        self.config
            .decision_model
            .as_deref()
            .map(str::trim)
            .filter(|m| !m.is_empty())
            .map(str::to_string)
    }

    /// A model this server serves: a built-in OpenRouter id becomes the configured model
    /// for the modality, so a strategy's cloud default never reaches Ollama as a
    /// `ollama pull google/...` 404.
    fn local_model(&self, requested: Option<&str>, modality: Modality) -> String {
        match requested.map(str::trim).filter(|m| !m.is_empty()) {
            Some(m) if BUILTIN_CLOUD_MODELS.contains(&m) && !self.serves(m) => {
                let local = self.default_model_for(modality);
                debug!(provider = %self.config.name, requested = %m, model = %local, "built-in cloud model id swapped for the server's model");
                local
            }
            Some(m) => m.to_string(),
            None => self.default_model_for(modality),
        }
    }

    fn serves(&self, model: &str) -> bool {
        self.config.text_model == model
            || self.vision_model() == Some(model)
            || self.configured_decision_model().as_deref() == Some(model)
    }

    #[allow(clippy::too_many_arguments)]
    fn build_payload(
        &self,
        model: &str,
        system_prompt: &str,
        user_prompt: &str,
        images: &[ImagePayload],
        format: Option<&Value>,
        temperature: Option<f32>,
        max_tokens: u32,
    ) -> Value {
        let mut user = json!({ "role": "user", "content": user_prompt });
        if !images.is_empty() {
            user["images"] = Value::Array(
                images
                    .iter()
                    .map(|img| {
                        Value::String(base64::engine::general_purpose::STANDARD.encode(&img.bytes))
                    })
                    .collect(),
            );
        }
        let mut options = json!({
            "temperature": temperature.unwrap_or(0.0),
            "num_predict": max_tokens
        });
        options["num_ctx"] = json!(self.config.num_ctx.unwrap_or(DEFAULT_OLLAMA_NUM_CTX));
        let mut body = json!({
            "model": model,
            "stream": false,
            "messages": [
                { "role": "system", "content": system_prompt },
                user
            ],
            "options": options
        });
        if let Some(schema) = format {
            body["format"] = schema.clone();
        }
        if let Some(ref keep_alive) = self.config.keep_alive {
            body["keep_alive"] = json!(keep_alive);
        }
        if let Some(think) = self.config.think {
            body["think"] = json!(think);
        }
        body
    }

    /// One POST to `{base_url}{path}`, returning the parsed JSON body.
    async fn post_once(
        &self,
        path: &str,
        model: &str,
        payload: &Value,
    ) -> std::result::Result<Value, CallFailure> {
        let url = format!("{}{path}", self.base_url());
        let mut request = self.client.post(&url).json(payload);
        if let Some(key) = self.config.resolve_api_key() {
            request = request.bearer_auth(key);
        }
        let resp = match request.send().await {
            Ok(resp) => resp,
            Err(e) if e.is_timeout() => {
                return Err(CallFailure::Retryable(format!(
                    "Ollama at {} did not answer within {}s for model '{model}'; raise timeout_secs of [[providers]] '{}' for slow local models",
                    self.base_url(),
                    self.config.timeout_secs.max(1),
                    self.label()
                )))
            }
            Err(e) if e.is_connect() => {
                return Err(CallFailure::Fatal(format!(
                    "cannot reach Ollama at {}: is `ollama serve` running? ({e})",
                    self.base_url()
                )))
            }
            Err(e) => {
                return Err(CallFailure::Retryable(format!(
                    "network error talking to Ollama at {}: {e}",
                    self.base_url()
                )))
            }
        };

        // The body of a failed call is never read into the error: a gateway or model
        // server can quote the document in it. Only the status and its category are named.
        let status = resp.status();
        if status.is_redirection() {
            return Err(CallFailure::Fatal(format!(
                "Ollama at {} answered {} with a redirect for model '{model}'; redirects are not followed, so documents stay on the configured server: set base_url of [[providers]] '{}' to the server's own address",
                self.base_url(),
                status_label(status),
                self.label()
            )));
        }
        if status == StatusCode::NOT_FOUND {
            return Err(CallFailure::Fatal(format!(
                "Ollama model '{model}' is not available at {} ({}): run `ollama pull {model}`, or check base_url of [[providers]] '{}'",
                self.base_url(),
                status_label(status),
                self.label()
            )));
        }
        if status == StatusCode::TOO_MANY_REQUESTS || status.is_server_error() {
            return Err(CallFailure::Retryable(format!(
                "Ollama answered {} for model '{model}' ({})",
                status_label(status),
                if status.is_server_error() {
                    "server error"
                } else {
                    "rate limited"
                }
            )));
        }
        if !status.is_success() {
            return Err(CallFailure::Fatal(format!(
                "Ollama answered {} for model '{model}' (request rejected)",
                status_label(status)
            )));
        }

        let text = resp
            .text()
            .await
            .map_err(|e| CallFailure::Retryable(format!("failed reading Ollama response: {e}")))?;
        let parsed: Value = serde_json::from_str(&text).map_err(|e| {
            CallFailure::Fatal(format!(
                "Ollama answered invalid JSON for model '{model}' (at line {}, column {})",
                e.line(),
                e.column()
            ))
        })?;
        if parsed.get("error").is_some_and(|e| !e.is_null()) {
            return Err(CallFailure::Fatal(format!(
                "Ollama answered {} with an error for model '{model}'; its text is not shown because it can quote the document",
                status_label(status)
            )));
        }
        Ok(parsed)
    }

    /// A POST with retries on timeouts, 429 and 5xx. Never switches model or provider.
    async fn post(&self, path: &str, model: &str, payload: &Value) -> Result<Value> {
        let max_retries = self.config.max_retries.max(1);
        let base_ms = self.config.base_backoff_ms.max(10);
        let mut attempt = 0usize;
        loop {
            debug!(model = %model, path, attempt = attempt + 1, "calling Ollama");
            match self.post_once(path, model, payload).await {
                Ok(value) => return Ok(value),
                Err(CallFailure::Fatal(msg)) => {
                    warn!(model = %model, path, error = %msg, "Ollama call failed");
                    return Err(EngineError::Provider(msg));
                }
                Err(CallFailure::Retryable(msg)) => {
                    attempt += 1;
                    warn!(model = %model, path, attempt, error = %msg, "retryable Ollama error");
                    if attempt >= max_retries {
                        return Err(EngineError::Provider(format!(
                            "Ollama model '{model}' failed after {attempt} attempt(s): {msg}"
                        )));
                    }
                    let exp = base_ms.saturating_mul(1u64 << (attempt - 1).min(6));
                    let jitter = rand::thread_rng().gen_range(0..=(base_ms / 2).max(1));
                    tokio::time::sleep(Duration::from_millis(exp + jitter)).await;
                }
            }
        }
    }

    /// One chat call (`/api/chat`).
    async fn chat(&self, model: &str, payload: &Value) -> Result<CompletionResponse> {
        let parsed = self.post("/api/chat", model, payload).await?;
        let content = match &parsed["message"]["content"] {
            Value::String(s) => s.clone(),
            _ => {
                return Err(EngineError::Provider(format!(
                    "Ollama response for model '{model}' has no message.content"
                )))
            }
        };
        let prompt_tokens = parsed["prompt_eval_count"].as_u64().unwrap_or(0);
        let completion_tokens = parsed["eval_count"].as_u64().unwrap_or(0);
        let model_used = parsed["model"]
            .as_str()
            .filter(|m| !m.is_empty())
            .unwrap_or(model)
            .to_string();
        let truncated = parsed["done_reason"].as_str() == Some("length");
        if truncated {
            warn!(model = %model_used, completion_tokens, "Ollama reply stopped at the output token limit");
        }
        Ok(CompletionResponse {
            content,
            model_used,
            prompt_tokens,
            completion_tokens,
            cached_tokens: 0,
            reported_cost_usd: None,
            truncated,
        })
    }
}

/// Model names an Ollama server lists at `GET {base_url}/api/tags`.
pub async fn list_models(
    base_url: &str,
    api_key: Option<&str>,
    timeout: Duration,
) -> Result<Vec<String>> {
    let url = format!("{}/api/tags", base_url.trim().trim_end_matches('/'));
    let client = http_client(timeout)?;
    let mut rb = client.get(&url);
    if let Some(key) = api_key {
        rb = rb.bearer_auth(key);
    }
    let resp = rb.send().await.map_err(|e| {
        EngineError::Provider(format!(
            "cannot reach {url}: is `ollama serve` running? ({e})"
        ))
    })?;
    let status = resp.status();
    if !status.is_success() {
        let hint = if status.is_redirection() {
            " (a redirect; redirects are not followed)"
        } else {
            ""
        };
        return Err(EngineError::Provider(format!(
            "{url} answered {}{hint}",
            status_label(status)
        )));
    }
    let text = resp
        .text()
        .await
        .map_err(|e| EngineError::Provider(format!("failed reading {url}: {e}")))?;
    let parsed: Value = serde_json::from_str(&text).map_err(|e| {
        EngineError::Provider(format!(
            "{url} did not answer JSON (at line {}, column {})",
            e.line(),
            e.column()
        ))
    })?;
    Ok(parsed["models"]
        .as_array()
        .map(|arr| {
            arr.iter()
                .filter_map(|m| m["name"].as_str().or_else(|| m["model"].as_str()))
                .map(str::to_string)
                .collect()
        })
        .unwrap_or_default())
}

/// Whether the server lists `wanted`: `llama3.1` matches `llama3.1:latest`.
pub fn lists_model(models: &[String], wanted: &str) -> bool {
    models.iter().any(|m| {
        m == wanted || (!wanted.contains(':') && m.strip_suffix(":latest") == Some(wanted))
    })
}

/// The HTTP client for every call to the server. It follows no redirect, so a document
/// payload never goes to another origin than the configured `base_url`.
fn http_client(timeout: Duration) -> Result<Client> {
    Client::builder()
        .timeout(timeout)
        .redirect(reqwest::redirect::Policy::none())
        .build()
        .map_err(|e| EngineError::Config(format!("failed to build HTTP client: {e}")))
}

/// `HTTP 503 Service Unavailable`: the status and its standard reason phrase, never the
/// server's own text.
fn status_label(status: StatusCode) -> String {
    match status.canonical_reason() {
        Some(reason) => format!("HTTP {} {reason}", status.as_u16()),
        None => format!("HTTP {}", status.as_u16()),
    }
}

#[async_trait]
impl ModelProvider for OllamaProvider {
    fn name(&self) -> &str {
        &self.config.name
    }

    fn endpoint(&self) -> Option<String> {
        Some(self.base_url().to_string())
    }

    /// Built-in cloud model ids become local models here, so a pinned benchmark run would
    /// silently run on other models.
    fn serves_pinned_models(&self) -> bool {
        false
    }

    fn capabilities(&self, model: Option<&str>) -> ProviderCapabilities {
        let vision = match model {
            Some(m) => self.is_vision_model(&self.local_model(Some(m), Modality::Image)),
            None => self.vision_model().is_some(),
        };
        ProviderCapabilities {
            vision,
            audio: false,
            structured_output: true,
        }
    }

    fn default_model_for(&self, modality: Modality) -> String {
        match (modality, self.vision_model()) {
            (Modality::Image | Modality::Video, Some(vision)) => vision.to_string(),
            _ => self.config.text_model.trim().to_string(),
        }
    }

    /// `None` unless `decision_model` of the entry names a local System One decision
    /// model: strategies then skip the decision stages and keep their LLM-only path.
    /// Never falls back to Jev/OpenRouter.
    fn decision_model(&self) -> Option<String> {
        self.configured_decision_model()
    }

    fn max_output_tokens(&self) -> u32 {
        self.config.max_output_tokens.max(256)
    }

    async fn complete(&self, request: CompletionRequest) -> Result<CompletionResponse> {
        if request.audio.is_some() {
            return Err(EngineError::Provider(
                "the Ollama provider has no audio input, and audio is not sent to any other provider; choose a provider with audio support explicitly".to_string(),
            ));
        }
        let model = self.local_model(request.model_override.as_deref(), request.modality);
        if !request.images.is_empty() && !self.is_vision_model(&model) {
            return Err(EngineError::Provider(format!(
                "Ollama model '{model}' is not configured for images; set vision_model of [[providers]] '{}' to a vision-capable model",
                self.label()
            )));
        }
        let payload = self.build_payload(
            &model,
            &request.system_prompt,
            &request.user_prompt,
            &request.images,
            request.json_schema.as_ref(),
            request.temperature,
            request.max_tokens.unwrap_or(LEGACY_MAX_TOKENS),
        );
        let resp = self.chat(&model, &payload).await?;
        if request.json_schema.is_some()
            && !resp.truncated
            && serde_json::from_str::<Value>(&resp.content).is_err()
        {
            return Err(EngineError::Provider(format!(
                "Ollama model '{model}' did not return JSON for a schema-constrained request"
            )));
        }
        Ok(resp)
    }

    /// Sends the questions to Ollama's System One endpoint (`/v1/systemone`), which a
    /// local decision model (`d3`, `nimble`, ...) answers in the same shape as the
    /// OpenRouter Decisions API. The reply is validated against the request: an
    /// incomplete or out-of-range answer is an error, so callers take their fallback
    /// instead of trusting part of it.
    async fn decide_structured(
        &self,
        request: StructuredDecisionRequest,
    ) -> Result<StructuredDecisionResponse> {
        let Some(configured) = self.configured_decision_model() else {
            return Err(EngineError::Provider(
                "no local decision model is configured for Ollama (decision_model of the [[providers]] entry); continuing without decisions".to_string(),
            ));
        };
        let model = match request.model.trim() {
            "" => configured,
            // A built-in Jev id is not a local model: ask the configured decision model.
            m if BUILTIN_CLOUD_MODELS.contains(&m) && m != configured => configured,
            m => m.to_string(),
        };
        if request.questions.is_empty() {
            return Ok(StructuredDecisionResponse {
                model_used: model,
                answers: BTreeMap::new(),
                prompt_tokens: 0,
                completion_tokens: 0,
                cached_tokens: 0,
                reported_cost_usd: None,
            });
        }
        let mut payload = json!({
            "model": model,
            "state": request.state,
            "questions": request.questions
        });
        if let Some(ref keep_alive) = self.config.keep_alive {
            payload["keep_alive"] = json!(keep_alive);
        }
        debug!(model = %model, questions = request.questions.len(), "calling Ollama System One");
        let parsed = self.post("/v1/systemone", &model, &payload).await?;
        let answers =
            parse_decision_answers(&request.questions, &parsed["answers"]).map_err(|e| {
                EngineError::Provider(format!(
                    "Ollama decision model '{model}' returned an invalid answer: {e}"
                ))
            })?;
        Ok(StructuredDecisionResponse {
            model_used: parsed["model"]
                .as_str()
                .filter(|m| !m.is_empty())
                .unwrap_or(&model)
                .to_string(),
            answers,
            prompt_tokens: parsed["usage"]["input_tokens"].as_u64().unwrap_or(0),
            completion_tokens: parsed["usage"]["output_tokens"].as_u64().unwrap_or(0),
            cached_tokens: parsed["prompt_eval_cached_count"].as_u64().unwrap_or(0),
            reported_cost_usd: None,
        })
    }
}

/// Checks a decision reply against the questions it answers: every key present, `noul`
/// and probabilities in `[0, 1]`, `choice` among the requested options, `score` on the
/// requested scale, distributions only over known keys and summing to about 1 (then
/// rescaled to exactly 1). Any violation is an error naming the question.
pub fn parse_decision_answers(
    questions: &BTreeMap<String, StructuredDecisionQuestion>,
    value: &Value,
) -> std::result::Result<BTreeMap<String, StructuredDecisionAnswer>, String> {
    let reply = value
        .as_object()
        .ok_or_else(|| "reply is not a JSON object".to_string())?;
    let mut answers = BTreeMap::new();
    for (key, question) in questions {
        let answer = reply
            .get(key)
            .ok_or_else(|| format!("no answer for question '{key}'"))?
            .as_object()
            .ok_or_else(|| format!("answer to '{key}' is not an object"))?;
        let parsed = match question {
            StructuredDecisionQuestion::Noul { .. } => StructuredDecisionAnswer::Noul {
                noul: probability_field(answer, "noul", key)?,
            },
            StructuredDecisionQuestion::Choice { criteria, .. } => {
                let choice = answer
                    .get("choice")
                    .and_then(Value::as_str)
                    .ok_or_else(|| format!("answer to '{key}' has no string 'choice'"))?;
                if !criteria.contains_key(choice) {
                    // The chosen text is the model's, so it is not quoted back.
                    return Err(format!(
                        "answer to '{key}' chose an option that was not requested"
                    ));
                }
                let options: Vec<String> = criteria.keys().cloned().collect();
                let probabilities = distribution_field(answer, key, &options)?;
                let confidence = match answer.get("confidence") {
                    None | Some(Value::Null) => None,
                    Some(_) => Some(probability_field(answer, "confidence", key)?),
                };
                StructuredDecisionAnswer::Choice {
                    choice: choice.to_string(),
                    probabilities,
                    confidence,
                }
            }
            StructuredDecisionQuestion::Score { criteria, .. } => {
                if criteria.is_empty() {
                    return Err(format!("question '{key}' has an empty scale"));
                }
                let max = (criteria.len() - 1) as f64;
                let score = answer
                    .get("score")
                    .and_then(Value::as_f64)
                    .filter(|s| s.is_finite())
                    .ok_or_else(|| format!("answer to '{key}' has no numeric 'score'"))?;
                if !(0.0..=max).contains(&score) {
                    return Err(format!(
                        "answer to '{key}' has score {score}, outside the scale 0 to {max}"
                    ));
                }
                let steps: Vec<String> = (0..criteria.len()).map(|i| i.to_string()).collect();
                let probabilities = distribution_field(answer, key, &steps)?;
                StructuredDecisionAnswer::Score {
                    score,
                    probabilities,
                }
            }
        };
        answers.insert(key.clone(), parsed);
    }
    Ok(answers)
}

fn check_probability(p: f64) -> std::result::Result<f64, String> {
    if p.is_finite() && (0.0..=1.0).contains(&p) {
        Ok(p)
    } else {
        Err(format!("{p} is not a probability in [0, 1]"))
    }
}

fn probability_field(
    answer: &Map<String, Value>,
    field: &str,
    key: &str,
) -> std::result::Result<f64, String> {
    let p = answer
        .get(field)
        .and_then(Value::as_f64)
        .ok_or_else(|| format!("answer to '{key}' has no numeric '{field}'"))?;
    check_probability(p).map_err(|e| format!("answer to '{key}': '{field}' {e}"))
}

/// An optional `probabilities` object: absent means none; present, it may only name
/// `allowed` keys, each a probability, summing to 1 within the tolerance.
fn distribution_field(
    answer: &Map<String, Value>,
    key: &str,
    allowed: &[String],
) -> std::result::Result<BTreeMap<String, f64>, String> {
    let raw = match answer.get("probabilities") {
        None | Some(Value::Null) => return Ok(BTreeMap::new()),
        Some(v) => v
            .as_object()
            .ok_or_else(|| format!("answer to '{key}': 'probabilities' is not an object"))?,
    };
    let mut out = BTreeMap::new();
    for (name, v) in raw {
        if !allowed.iter().any(|a| a == name) {
            return Err(format!(
                "answer to '{key}' gives a probability for an option that was not requested"
            ));
        }
        let p = v
            .as_f64()
            .ok_or_else(|| format!("answer to '{key}': probability of '{name}' is not a number"))?;
        let p = check_probability(p)
            .map_err(|e| format!("answer to '{key}': probability of '{name}' {e}"))?;
        out.insert(name.clone(), p);
    }
    if out.is_empty() {
        return Ok(out);
    }
    let sum: f64 = out.values().sum();
    if (sum - 1.0).abs() > PROBABILITY_SUM_TOLERANCE {
        return Err(format!(
            "answer to '{key}' has probabilities summing to {sum:.3}, not 1"
        ));
    }
    for p in out.values_mut() {
        *p /= sum;
    }
    Ok(out)
}
