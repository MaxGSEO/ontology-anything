//! Replay cassettes: real model responses recorded once, keyed by a BLAKE3 hash of the
//! full request, and replayed offline so benchmarks are deterministic and free.
//!
//! * `Replay` never touches the network. A request without a recorded response fails
//!   with an explicit "cassette miss" error; it never falls back to a mock answer.
//! * `Record` replays what exists and calls the wrapped live provider for the rest,
//!   refusing new calls once the USD budget is spent.

use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tracing::{info, warn};

use crate::bench::prices::PriceTable;
use crate::error::{EngineError, Result};
use crate::ir::Modality;
use crate::provider::{
    CompletionRequest, CompletionResponse, DecisionRequest, DecisionResponse, ModelProvider,
    ProviderCapabilities, StructuredDecisionAnswer, StructuredDecisionRequest,
    StructuredDecisionResponse, TokenLogprob,
};

/// Bump when the hashing scheme changes; old cassettes then miss loudly.
const KEY_VERSION: &str = "cassette-v1";
const DECISION_KEY_VERSION: &str = "decision-v1";
const STRUCTURED_DECISION_KEY_VERSION: &str = "sdecision-v1";
/// How many more fingerprint bits the runner-up must differ by for an alias to match.
const MIN_FINGERPRINT_MARGIN: usize = 6;
/// Audio clips whose lengths differ by more than this are different recordings.
const AUDIO_MS_SLACK: u64 = 150;
/// Set to write `<media-free key>.alias` files for every media request replayed.
pub const WRITE_ALIASES_ENV: &str = "ONTOLOGY_CASSETTE_WRITE_ALIASES";

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum CassetteMode {
    Replay,
    Record { budget_usd: f64 },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Cassette {
    pub key: String,
    pub model_requested: String,
    pub model_used: String,
    /// BLAKE3 of system + user prompt, to tell a prompt change from a model change.
    pub prompt_hash: String,
    pub content: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub token_logprobs: Vec<TokenLogprob>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub structured_answers: BTreeMap<String, StructuredDecisionAnswer>,
    pub prompt_tokens: u64,
    #[serde(default)]
    pub cached_tokens: u64,
    pub completion_tokens: u64,
    pub latency_ms: u64,
    #[serde(default)]
    pub reported_cost_usd: Option<f64>,
    pub recorded_at: String,
}

/// Token and cost totals since the last `take_usage`.
#[derive(Debug, Clone, Default, Serialize)]
pub struct UsageLedger {
    pub calls: u64,
    pub prompt_tokens: u64,
    pub cached_tokens: u64,
    pub completion_tokens: u64,
    pub cost_usd: f64,
    /// Sum of recorded provider latencies of the calls (not wall time).
    pub provider_latency_ms: u64,
    pub unpriced_models: BTreeSet<String>,
    pub misses: Vec<String>,
}

pub struct CassetteProvider {
    name: String,
    dir: PathBuf,
    mode: CassetteMode,
    /// Supplies default models and capabilities; called only in `Record` mode.
    inner: Arc<dyn ModelProvider>,
    simulate_latency: bool,
    prices: PriceTable,
    usage: Mutex<UsageLedger>,
    live_spent_usd: Mutex<f64>,
}

impl CassetteProvider {
    pub fn new(dir: impl Into<PathBuf>, mode: CassetteMode, inner: Arc<dyn ModelProvider>) -> Self {
        Self {
            name: inner.name().to_string(),
            dir: dir.into(),
            mode,
            inner,
            simulate_latency: true,
            prices: PriceTable::frozen(),
            usage: Mutex::new(UsageLedger::default()),
            live_spent_usd: Mutex::new(0.0),
        }
    }

    /// When true (default) a replayed call waits for its recorded latency, so cold-path
    /// latency measured on replay matches what the live provider took.
    pub fn with_simulated_latency(mut self, on: bool) -> Self {
        self.simulate_latency = on;
        self
    }

    pub fn take_usage(&self) -> UsageLedger {
        std::mem::take(&mut *self.usage.lock().unwrap())
    }

    pub fn live_spent_usd(&self) -> f64 {
        *self.live_spent_usd.lock().unwrap()
    }

    pub fn resolve_model(&self, req: &CompletionRequest) -> String {
        req.model_override
            .clone()
            .unwrap_or_else(|| self.inner.default_model_for(req.modality))
    }

    pub fn request_key(model: &str, req: &CompletionRequest) -> String {
        let mut h = blake3::Hasher::new();
        let mut field = |bytes: &[u8]| {
            h.update(&(bytes.len() as u64).to_le_bytes());
            h.update(bytes);
        };
        field(KEY_VERSION.as_bytes());
        field(model.as_bytes());
        field(req.modality.as_str().as_bytes());
        field(format!("{:?}", req.temperature).as_bytes());
        field(req.system_prompt.as_bytes());
        field(req.user_prompt.as_bytes());
        let schema = req
            .json_schema
            .as_ref()
            .map(|s| s.to_string())
            .unwrap_or_default();
        field(schema.as_bytes());
        for img in &req.images {
            field(img.mime_type.as_bytes());
            field(blake3::hash(&img.bytes).as_bytes());
        }
        if let Some(ref a) = req.audio {
            field(a.mime_type.as_bytes());
            field(blake3::hash(&a.bytes).as_bytes());
        }
        h.finalize().to_hex().to_string()
    }

    /// The key a `map_reduce_v1` extraction request had when the public benchmark's baseline was
    /// recorded, before every entity was also asked for a top-level `name` (OA-127). Replay
    /// falls back to it, so the baseline the README compares with still replays from
    /// `datasets/open/cassettes` while live requests keep asking for the name.
    fn before_name_key(model: &str, req: &CompletionRequest) -> Option<String> {
        if !req.system_prompt.starts_with("CHUNK_EXTRACTION: ") {
            return None;
        }
        let mut old = req.clone();
        let item = old
            .json_schema
            .as_mut()?
            .pointer_mut("/properties/entities/items")?;
        item["properties"].as_object_mut()?.remove("name")?;
        item["required"].as_array_mut()?.retain(|f| f != "name");
        Some(Self::request_key(model, &old))
    }

    /// Key of a request with media, made without the media bytes (their types and count
    /// stay in). Audio resampled or video frames grabbed by another ffmpeg build differ
    /// byte for byte from the recording; this key finds the recording anyway through a
    /// `<key>.alias` file that names the recorded key. `None` for requests without media.
    pub fn media_free_key(model: &str, req: &CompletionRequest) -> Option<String> {
        if req.images.is_empty() && req.audio.is_none() {
            return None;
        }
        let mut h = blake3::Hasher::new();
        let mut field = |bytes: &[u8]| {
            h.update(&(bytes.len() as u64).to_le_bytes());
            h.update(bytes);
        };
        field(b"cassette-media-free-v1");
        field(model.as_bytes());
        field(req.modality.as_str().as_bytes());
        field(format!("{:?}", req.temperature).as_bytes());
        field(req.system_prompt.as_bytes());
        field(req.user_prompt.as_bytes());
        let schema = req
            .json_schema
            .as_ref()
            .map(|s| s.to_string())
            .unwrap_or_default();
        field(schema.as_bytes());
        for img in &req.images {
            field(img.mime_type.as_bytes());
        }
        if let Some(ref a) = req.audio {
            field(a.mime_type.as_bytes());
        }
        Some(h.finalize().to_hex().to_string())
    }

    /// The recorded key for a request found by its media-free key: the alias line whose
    /// media fingerprint is nearest to this request's, when it is clearly the nearest.
    fn alias_target(&self, alt: &str, req: &CompletionRequest) -> Option<String> {
        let raw = std::fs::read_to_string(self.dir.join(format!("{alt}.alias"))).ok()?;
        // `<fingerprint> <key> <audio ms or -> <decoded content hash or ->`
        let lines: Vec<(Vec<bool>, &str, Option<u64>, &str)> = raw
            .lines()
            .filter_map(|l| {
                let mut f = l.split_whitespace();
                let fp = bits_from_hex(f.next()?)?;
                let key = f.next()?;
                let ms = f.next().and_then(|d| d.parse().ok());
                Some((fp, key, ms, f.next().unwrap_or("-")))
            })
            .collect();
        // Same decoded pixels and samples, other encoder: the recording itself.
        let content = decoded_media_hash(req);
        if content != "-" {
            let same: Vec<&str> = lines
                .iter()
                .filter(|l| l.3 == content)
                .map(|l| l.1)
                .collect();
            if let [k] = same.as_slice() {
                return Some(k.to_string());
            }
        }
        let fp = media_fingerprint(req);
        let ms = req.audio.as_ref().map(|a| a.duration_ms);
        let mut scored: Vec<(usize, &str)> = lines
            .iter()
            .filter(|(f, ..)| f.len() == fp.len())
            // Clips of another length are other recordings.
            .filter(|(_, _, d, _)| match (d, ms) {
                (Some(d), Some(m)) => d.abs_diff(m) <= AUDIO_MS_SLACK,
                _ => true,
            })
            .map(|(f, k, ..)| (f.iter().zip(&fp).filter(|(a, b)| a != b).count(), *k))
            .collect();
        scored.sort();
        let pick = match scored.as_slice() {
            [] => None,
            [(d, k)] => (*d * 4 <= fp.len()).then_some(*k),
            [(d, k), (d2, _), ..] => {
                // Sparse multi-frame slide videos (mostly white with small dark text)
                // can differ by as few as 6 bits out of 2,048, so requiring a fixed
                // fraction of `fp.len()` rejects even an exact fingerprint match.
                // Accept when the best match is clearly closer than the runner-up:
                // either by the full scaled margin or as a near-exact match that is
                // at least 2x closer and at least 4 bits ahead of the runner-up.
                let clear_margin = *d2 - *d >= MIN_FINGERPRINT_MARGIN.max(fp.len() / 64)
                    || (*d2 >= *d * 2 && *d2 - *d >= 4);
                (*d * 4 <= fp.len() && clear_margin).then_some(*k)
            }
        };
        if pick.is_none() {
            warn!(alias = %alt, candidates = scored.len(), best = ?scored.first().map(|s| s.0), "media-free key has no clear match");
        }
        pick.map(str::to_string)
    }

    /// Adds `<fingerprint> <key>` to `<alt>.alias`, once per key.
    fn write_alias(&self, alt: &str, key: &str, req: &CompletionRequest) {
        let path = self.dir.join(format!("{alt}.alias"));
        let old = std::fs::read_to_string(&path).unwrap_or_default();
        if old
            .lines()
            .any(|l| l.split_whitespace().nth(1) == Some(key))
        {
            return;
        }
        let ms = req
            .audio
            .as_ref()
            .map_or("-".to_string(), |a| a.duration_ms.to_string());
        let line = format!(
            "{} {key} {ms} {}\n",
            bits_to_hex(&media_fingerprint(req)),
            decoded_media_hash(req)
        );
        if let Err(e) = std::fs::write(&path, format!("{old}{line}")) {
            warn!(alias = %alt, error = %e, "cassette alias not written");
        }
    }

    fn prompt_hash(req: &CompletionRequest) -> String {
        let mut h = blake3::Hasher::new();
        h.update(req.system_prompt.as_bytes());
        h.update(&[0]);
        h.update(req.user_prompt.as_bytes());
        h.finalize().to_hex().to_string()
    }

    pub fn decision_request_key(req: &DecisionRequest) -> String {
        let mut h = blake3::Hasher::new();
        let mut field = |bytes: &[u8]| {
            h.update(&(bytes.len() as u64).to_le_bytes());
            h.update(bytes);
        };
        field(DECISION_KEY_VERSION.as_bytes());
        field(req.model.as_bytes());
        field(&req.max_tokens.to_le_bytes());
        field(&[u8::from(req.logprobs)]);
        field(format!("{:?}", req.top_logprobs).as_bytes());
        field(format!("{:?}", req.temperature).as_bytes());
        field(req.system_prompt.as_bytes());
        field(req.user_prompt.as_bytes());
        h.finalize().to_hex().to_string()
    }

    fn decision_prompt_hash(req: &DecisionRequest) -> String {
        let mut h = blake3::Hasher::new();
        h.update(req.system_prompt.as_bytes());
        h.update(&[0]);
        h.update(req.user_prompt.as_bytes());
        h.finalize().to_hex().to_string()
    }

    pub fn structured_decision_request_key(req: &StructuredDecisionRequest) -> String {
        let mut h = blake3::Hasher::new();
        let mut field = |bytes: &[u8]| {
            h.update(&(bytes.len() as u64).to_le_bytes());
            h.update(bytes);
        };
        field(STRUCTURED_DECISION_KEY_VERSION.as_bytes());
        field(req.model.as_bytes());
        field(req.state.as_bytes());
        let questions_json = serde_json::to_string(&req.questions).unwrap_or_default();
        field(questions_json.as_bytes());
        h.finalize().to_hex().to_string()
    }

    fn structured_decision_prompt_hash(req: &StructuredDecisionRequest) -> String {
        let mut h = blake3::Hasher::new();
        h.update(req.state.as_bytes());
        h.update(&[0]);
        let questions_json = serde_json::to_string(&req.questions).unwrap_or_default();
        h.update(questions_json.as_bytes());
        h.finalize().to_hex().to_string()
    }

    fn path_for(&self, key: &str) -> PathBuf {
        self.dir.join(format!("{key}.json"))
    }

    pub fn load(dir: &Path, key: &str) -> Option<Cassette> {
        let raw = std::fs::read(dir.join(format!("{key}.json"))).ok()?;
        serde_json::from_slice(&raw).ok()
    }

    fn account(&self, model_used: &str, c: &Cassette) -> f64 {
        let cost = self.prices.cost(
            model_used,
            c.prompt_tokens,
            c.cached_tokens,
            c.completion_tokens,
        );
        let mut u = self.usage.lock().unwrap();
        u.calls += 1;
        u.prompt_tokens += c.prompt_tokens;
        u.cached_tokens += c.cached_tokens;
        u.completion_tokens += c.completion_tokens;
        u.provider_latency_ms += c.latency_ms;
        match cost {
            Some(v) => {
                u.cost_usd += v;
                v
            }
            None => {
                u.unpriced_models.insert(model_used.to_string());
                0.0
            }
        }
    }

    fn write_cassette(&self, c: &Cassette) -> Result<()> {
        std::fs::create_dir_all(&self.dir)
            .map_err(|e| EngineError::Internal(format!("create cassette dir failed: {e}")))?;
        let body = serde_json::to_vec_pretty(c)
            .map_err(|e| EngineError::Internal(format!("serialize cassette failed: {e}")))?;
        let tmp = self.dir.join(format!(".{}.tmp", c.key));
        std::fs::write(&tmp, body)
            .and_then(|_| std::fs::rename(&tmp, self.path_for(&c.key)))
            .map_err(|e| EngineError::Internal(format!("write cassette failed: {e}")))
    }
}

#[async_trait]
impl ModelProvider for CassetteProvider {
    fn name(&self) -> &str {
        &self.name
    }

    fn capabilities(&self, model: Option<&str>) -> ProviderCapabilities {
        self.inner.capabilities(model)
    }

    fn default_model_for(&self, modality: Modality) -> String {
        self.inner.default_model_for(modality)
    }

    fn max_output_tokens(&self) -> u32 {
        self.inner.max_output_tokens()
    }

    fn decision_model(&self) -> Option<String> {
        self.inner.decision_model()
    }

    async fn complete(&self, request: CompletionRequest) -> Result<CompletionResponse> {
        let model = self.resolve_model(&request);
        let key = Self::request_key(&model, &request);
        let alt = Self::media_free_key(&model, &request);

        let mut found = Self::load(&self.dir, &key);
        if found.is_some() {
            if let Some(alt) = alt.as_deref() {
                if std::env::var_os(WRITE_ALIASES_ENV).is_some() {
                    self.write_alias(alt, &key, &request);
                }
            }
        } else if let Some(target) = alt.as_deref().and_then(|a| self.alias_target(a, &request)) {
            found = Self::load(&self.dir, &target);
            if found.is_some() {
                info!(cassette = %target, request = %key, "cassette replay hit by media-free key (media bytes differ from the recording)");
            }
        }
        if found.is_none() && matches!(self.mode, CassetteMode::Replay) {
            if let Some(old) = Self::before_name_key(&model, &request) {
                found = Self::load(&self.dir, &old);
                if found.is_some() {
                    info!(cassette = %old, request = %key, "cassette replay hit by the key from before entities were asked for a name");
                }
            }
        }
        if let Some(c) = found {
            self.account(&c.model_used, &c);
            info!(cassette = %key, model = %c.model_used, "cassette replay hit");
            if self.simulate_latency && c.latency_ms > 0 {
                tokio::time::sleep(Duration::from_millis(c.latency_ms)).await;
            }
            return Ok(CompletionResponse {
                truncated: false,
                content: c.content,
                model_used: c.model_used,
                prompt_tokens: c.prompt_tokens,
                completion_tokens: c.completion_tokens,
                cached_tokens: c.cached_tokens,
                reported_cost_usd: c.reported_cost_usd,
            });
        }

        let budget = match self.mode {
            CassetteMode::Replay => {
                self.usage.lock().unwrap().misses.push(key.clone());
                warn!(cassette = %key, model = %model, "cassette miss in replay mode");
                return Err(EngineError::Provider(format!(
                    "cassette miss: no recorded response for request {key} (model {model}, prompt {}); \
                     re-record with `ontology_bench --live --budget-usd 5`",
                    &Self::prompt_hash(&request)[..16]
                )));
            }
            CassetteMode::Record { budget_usd } => budget_usd,
        };

        let spent = self.live_spent_usd();
        if spent >= budget {
            return Err(EngineError::Provider(format!(
                "live recording budget exhausted: spent ${spent:.4} of ${budget:.2}"
            )));
        }

        let prompt_hash = Self::prompt_hash(&request);
        let started = Instant::now();
        let for_alias = alt.as_ref().map(|_| CompletionRequest {
            images: request.images.clone(),
            audio: request.audio.clone(),
            system_prompt: String::new(),
            user_prompt: String::new(),
            json_schema: None,
            ..request.clone()
        });
        let resp = self.inner.complete(request).await?;
        let latency_ms = started.elapsed().as_millis() as u64;

        let cassette = Cassette {
            key: key.clone(),
            model_requested: model,
            model_used: resp.model_used.clone(),
            prompt_hash,
            content: resp.content.clone(),
            token_logprobs: Vec::new(),
            structured_answers: BTreeMap::new(),
            prompt_tokens: resp.prompt_tokens,
            cached_tokens: resp.cached_tokens,
            completion_tokens: resp.completion_tokens,
            latency_ms,
            reported_cost_usd: resp.reported_cost_usd,
            recorded_at: chrono::Utc::now().to_rfc3339(),
        };
        self.write_cassette(&cassette)?;
        if let (Some(alt), Some(r)) = (alt.as_deref(), for_alias.as_ref()) {
            self.write_alias(alt, &key, r);
        }
        let table_cost = self.account(&cassette.model_used, &cassette);
        let charged = resp.reported_cost_usd.unwrap_or(0.0).max(table_cost);
        *self.live_spent_usd.lock().unwrap() += charged;
        info!(
            cassette = %key,
            model = %cassette.model_used,
            latency_ms,
            cost_usd = charged,
            "cassette recorded from live provider"
        );
        Ok(resp)
    }

    async fn decide(&self, request: DecisionRequest) -> Result<DecisionResponse> {
        let key = Self::decision_request_key(&request);

        if let Some(c) = Self::load(&self.dir, &key) {
            self.account(&c.model_used, &c);
            info!(cassette = %key, model = %c.model_used, "decision cassette replay hit");
            if self.simulate_latency && c.latency_ms > 0 {
                tokio::time::sleep(Duration::from_millis(c.latency_ms)).await;
            }
            return Ok(DecisionResponse {
                content: c.content,
                model_used: c.model_used,
                token_logprobs: c.token_logprobs,
                prompt_tokens: c.prompt_tokens,
                completion_tokens: c.completion_tokens,
                cached_tokens: c.cached_tokens,
                reported_cost_usd: c.reported_cost_usd,
            });
        }

        let budget = match self.mode {
            CassetteMode::Replay => {
                self.usage.lock().unwrap().misses.push(key.clone());
                warn!(cassette = %key, model = %request.model, "decision cassette miss in replay mode");
                return Err(EngineError::Provider(format!(
                    "cassette miss: no recorded decision response for request {key} (model {}, prompt {}); \
                     re-record with `ontology_bench --live --budget-usd 5`",
                    request.model,
                    &Self::decision_prompt_hash(&request)[..16]
                )));
            }
            CassetteMode::Record { budget_usd } => budget_usd,
        };

        let spent = self.live_spent_usd();
        if spent >= budget {
            return Err(EngineError::Provider(format!(
                "live recording budget exhausted: spent ${spent:.4} of ${budget:.2}"
            )));
        }

        let prompt_hash = Self::decision_prompt_hash(&request);
        let model_requested = request.model.clone();
        let started = Instant::now();
        let resp = self.inner.decide(request).await?;
        let latency_ms = started.elapsed().as_millis() as u64;

        let cassette = Cassette {
            key: key.clone(),
            model_requested,
            model_used: resp.model_used.clone(),
            prompt_hash,
            content: resp.content.clone(),
            token_logprobs: resp.token_logprobs.clone(),
            structured_answers: BTreeMap::new(),
            prompt_tokens: resp.prompt_tokens,
            cached_tokens: resp.cached_tokens,
            completion_tokens: resp.completion_tokens,
            latency_ms,
            reported_cost_usd: resp.reported_cost_usd,
            recorded_at: chrono::Utc::now().to_rfc3339(),
        };
        self.write_cassette(&cassette)?;
        let table_cost = self.account(&cassette.model_used, &cassette);
        let charged = resp.reported_cost_usd.unwrap_or(0.0).max(table_cost);
        *self.live_spent_usd.lock().unwrap() += charged;
        info!(
            cassette = %key,
            model = %cassette.model_used,
            latency_ms,
            cost_usd = charged,
            logprobs = cassette.token_logprobs.len(),
            "decision cassette recorded from live provider"
        );
        Ok(resp)
    }

    async fn decide_structured(
        &self,
        request: StructuredDecisionRequest,
    ) -> Result<StructuredDecisionResponse> {
        let key = Self::structured_decision_request_key(&request);

        if let Some(c) = Self::load(&self.dir, &key) {
            self.account(&c.model_used, &c);
            info!(cassette = %key, model = %c.model_used, "structured decision cassette replay hit");
            if self.simulate_latency && c.latency_ms > 0 {
                tokio::time::sleep(Duration::from_millis(c.latency_ms)).await;
            }
            return Ok(StructuredDecisionResponse {
                model_used: c.model_used,
                answers: c.structured_answers,
                prompt_tokens: c.prompt_tokens,
                completion_tokens: c.completion_tokens,
                cached_tokens: c.cached_tokens,
                reported_cost_usd: c.reported_cost_usd,
            });
        }

        let budget = match self.mode {
            CassetteMode::Replay => {
                self.usage.lock().unwrap().misses.push(key.clone());
                warn!(cassette = %key, model = %request.model, "structured decision cassette miss in replay mode");
                return Err(EngineError::Provider(format!(
                    "cassette miss: no recorded structured decision response for request {key} (model {}, prompt {}); \
                     re-record with `ontology_bench --live --budget-usd 5`",
                    request.model,
                    &Self::structured_decision_prompt_hash(&request)[..16]
                )));
            }
            CassetteMode::Record { budget_usd } => budget_usd,
        };

        let spent = self.live_spent_usd();
        if spent >= budget {
            return Err(EngineError::Provider(format!(
                "live recording budget exhausted: spent ${spent:.4} of ${budget:.2}"
            )));
        }

        let prompt_hash = Self::structured_decision_prompt_hash(&request);
        let model_requested = request.model.clone();
        let started = Instant::now();
        let resp = self.inner.decide_structured(request).await?;
        let latency_ms = started.elapsed().as_millis() as u64;

        let cassette = Cassette {
            key: key.clone(),
            model_requested,
            model_used: resp.model_used.clone(),
            prompt_hash,
            content: String::new(),
            token_logprobs: Vec::new(),
            structured_answers: resp.answers.clone(),
            prompt_tokens: resp.prompt_tokens,
            cached_tokens: resp.cached_tokens,
            completion_tokens: resp.completion_tokens,
            latency_ms,
            reported_cost_usd: resp.reported_cost_usd,
            recorded_at: chrono::Utc::now().to_rfc3339(),
        };
        self.write_cassette(&cassette)?;
        let table_cost = self.account(&cassette.model_used, &cassette);
        let charged = resp.reported_cost_usd.unwrap_or(0.0).max(table_cost);
        *self.live_spent_usd.lock().unwrap() += charged;
        info!(
            cassette = %key,
            model = %cassette.model_used,
            latency_ms,
            cost_usd = charged,
            answers = cassette.structured_answers.len(),
            "structured decision cassette recorded from live provider"
        );
        Ok(resp)
    }
}

/// Side of the gray thumbnail an image is hashed from (32x32: slides of text that look
/// alike at 8x8 still differ).
const HASH_SIDE: u32 = 32;

/// A coarse fingerprint of a request's media that survives re-encoding: a 1,024-bit average
/// hash per image (32x32 gray, above or below the mean) and a 64-bit energy envelope per WAV
/// clip (each 1/64 of the clip louder than the median or not). Compressed audio adds
/// nothing.
fn media_fingerprint(req: &CompletionRequest) -> Vec<bool> {
    let mut bits = Vec::new();
    for img in &req.images {
        if let Ok(im) = image::load_from_memory(&img.bytes) {
            let g = image::imageops::resize(
                &im.to_luma8(),
                HASH_SIDE,
                HASH_SIDE,
                image::imageops::FilterType::Triangle,
            );
            let px: Vec<u32> = g.pixels().map(|p| u32::from(p.0[0])).collect();
            let mean = px.iter().sum::<u32>() / px.len().max(1) as u32;
            bits.extend(px.iter().map(|&p| p > mean));
        }
    }
    if let Some(a) = &req.audio {
        if let Some(env) = wav_envelope(&a.bytes) {
            bits.extend(env);
        }
    }
    bits
}

/// BLAKE3 of the decoded media (RGB pixels of each image, PCM samples of a WAV clip), so a
/// frame or clip written by another encoder still matches; `-` when nothing decodes.
fn decoded_media_hash(req: &CompletionRequest) -> String {
    let mut h = blake3::Hasher::new();
    let mut any = false;
    for img in &req.images {
        if let Ok(im) = image::load_from_memory(&img.bytes) {
            let rgb = im.to_rgb8();
            h.update(&rgb.width().to_le_bytes());
            h.update(&rgb.height().to_le_bytes());
            h.update(rgb.as_raw());
            any = true;
        }
    }
    if let Some(pcm) = req.audio.as_ref().and_then(|a| wav_data(&a.bytes)) {
        h.update(pcm);
        any = true;
    }
    if any {
        h.finalize().to_hex()[..32].to_string()
    } else {
        "-".into()
    }
}

/// The `data` chunk of a RIFF/WAVE file.
fn wav_data(wav: &[u8]) -> Option<&[u8]> {
    if wav.len() < 12 || &wav[..4] != b"RIFF" || &wav[8..12] != b"WAVE" {
        return None;
    }
    let mut at = 12;
    while at + 8 <= wav.len() {
        let len = u32::from_le_bytes(wav[at + 4..at + 8].try_into().ok()?) as usize;
        if &wav[at..at + 4] == b"data" {
            return Some(&wav[at + 8..(at + 8 + len).min(wav.len())]);
        }
        at += 8 + len + (len & 1);
    }
    None
}

/// 64 bits: which of 64 equal slices of a 16-bit PCM WAV are louder than the median.
/// Reads the samples in place: a copy of them as `f64` took 8 bytes a sample (2 MB for a
/// 15-second clip), the largest allocation of a replayed audio request.
fn wav_envelope(wav: &[u8]) -> Option<Vec<bool>> {
    let samples = wav_data(wav)?.as_chunks::<2>().0;
    if samples.len() < 64 {
        return None;
    }
    let n = samples.len() / 64;
    let rms: Vec<f64> = samples
        .chunks_exact(n)
        .take(64)
        .map(|s| {
            let sum: f64 = s
                .iter()
                .map(|c| f64::from(i16::from_le_bytes(*c)))
                .map(|x| x * x)
                .sum();
            (sum / n as f64).sqrt()
        })
        .collect();
    let mut sorted = rms.clone();
    sorted.sort_by(f64::total_cmp);
    let median = sorted[32];
    Some(rms.iter().map(|&r| r > median).collect())
}

fn bits_to_hex(bits: &[bool]) -> String {
    if bits.is_empty() {
        return "-".into();
    }
    bits.chunks(4)
        .map(|c| {
            let v = c
                .iter()
                .enumerate()
                .fold(0u8, |acc, (i, &b)| acc | (u8::from(b) << (3 - i)));
            char::from_digit(u32::from(v), 16).unwrap_or('0')
        })
        .collect()
}

fn bits_from_hex(hex: &str) -> Option<Vec<bool>> {
    if hex == "-" {
        return Some(Vec::new());
    }
    let mut out = Vec::with_capacity(hex.len() * 4);
    for c in hex.chars() {
        let v = c.to_digit(16)?;
        out.extend((0..4).map(|i| v & (1 << (3 - i)) != 0));
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::preprocess::{AudioPayload, ImagePayload};
    use crate::provider::mock::MockModelProvider;
    use image::codecs::png::{CompressionType, FilterType, PngEncoder};
    use image::ImageEncoder;

    /// The README's baseline was recorded before entities were asked for a `name`. Replay must
    /// still find those answers; a live run must ask again, with the name.
    #[tokio::test]
    async fn baseline_recorded_before_the_name_field_still_replays() {
        let req = |fields: serde_json::Value, required: serde_json::Value, system: &str| {
            let mut r = request(Vec::new(), None);
            r.system_prompt = system.into();
            r.json_schema = Some(serde_json::json!({"properties": {"entities": {"items":
                {"required": required, "properties": fields}}}}));
            r
        };
        let v1 = "CHUNK_EXTRACTION: extract";
        let old = req(serde_json::json!({"id": {}}), serde_json::json!(["id"]), v1);
        let now = |system| {
            req(
                serde_json::json!({"id": {}, "name": {}}),
                serde_json::json!(["id", "name"]),
                system,
            )
        };
        let dir = tempfile::tempdir().unwrap();
        let model = Arc::new(MockModelProvider::new("rec").with_handler(|_, _| Ok("{}".into())));
        let provider = |mode| CassetteProvider::new(dir.path(), mode, model.clone());
        let record = CassetteMode::Record { budget_usd: 1.0 };
        provider(record).complete(old).await.unwrap();

        let replay = provider(CassetteMode::Replay);
        replay
            .complete(now(v1))
            .await
            .expect("found by the old key");
        assert!(replay.complete(now("another prompt")).await.is_err());
        provider(record).complete(now(v1)).await.unwrap();
        assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 2);
    }

    /// A slide: white with a dark bar at `bar` (rows), as PNG at the given compression.
    fn slide(bar: u32, fast: bool) -> Vec<u8> {
        let img = image::RgbImage::from_fn(64, 48, |_, y| {
            if (bar..bar + 6).contains(&y) {
                image::Rgb([20, 20, 20])
            } else {
                image::Rgb([250, 250, 250])
            }
        });
        let mut out = Vec::new();
        let (c, f) = if fast {
            (CompressionType::Fast, FilterType::NoFilter)
        } else {
            (CompressionType::Best, FilterType::Adaptive)
        };
        PngEncoder::new_with_quality(&mut out, c, f)
            .write_image(img.as_raw(), 64, 48, image::ExtendedColorType::Rgb8)
            .unwrap();
        out
    }

    fn wav(extra_chunk: bool) -> Vec<u8> {
        let samples: Vec<u8> = (0..8000i32)
            .flat_map(|i| (((i * 37) % 2000 - 1000) as i16).to_le_bytes())
            .collect();
        let mut chunks = Vec::new();
        chunks.extend_from_slice(b"fmt ");
        chunks.extend_from_slice(&16u32.to_le_bytes());
        chunks.extend_from_slice(&[1, 0, 1, 0]);
        chunks.extend_from_slice(&16000u32.to_le_bytes());
        chunks.extend_from_slice(&32000u32.to_le_bytes());
        chunks.extend_from_slice(&[2, 0, 16, 0]);
        if extra_chunk {
            // What another ffmpeg build writes: an encoder tag.
            chunks.extend_from_slice(b"LIST");
            chunks.extend_from_slice(&10u32.to_le_bytes());
            chunks.extend_from_slice(b"INFOLavf61");
        }
        chunks.extend_from_slice(b"data");
        chunks.extend_from_slice(&(samples.len() as u32).to_le_bytes());
        chunks.extend_from_slice(&samples);
        let mut out = b"RIFF".to_vec();
        out.extend_from_slice(&(4 + chunks.len() as u32).to_le_bytes());
        out.extend_from_slice(b"WAVE");
        out.extend_from_slice(&chunks);
        out
    }

    fn request(images: Vec<Vec<u8>>, audio: Option<Vec<u8>>) -> CompletionRequest {
        CompletionRequest {
            max_tokens: None,
            modality: if audio.is_some() {
                Modality::Audio
            } else {
                Modality::Video
            },
            system_prompt: "Read the media.".into(),
            user_prompt: "Same prompt for every clip.".into(),
            images: images
                .into_iter()
                .enumerate()
                .map(|(i, b)| ImagePayload {
                    mime_type: "image/png".into(),
                    bytes: b.into(),
                    width: 64,
                    height: 48,
                    frame_index: i,
                })
                .collect(),
            audio: audio.map(|b| AudioPayload {
                mime_type: "audio/wav".into(),
                bytes: b.into(),
                duration_ms: 250,
            }),
            json_schema: None,
            model_override: Some("m".into()),
            temperature: None,
        }
    }

    #[tokio::test]
    async fn media_written_by_another_encoder_replays_its_own_recording() {
        let dir = tempfile::tempdir().unwrap();
        // The model answers with the bar position it was shown.
        let inner = Arc::new(MockModelProvider::new("rec").with_handler(|req, _| {
            Ok(format!(
                "{} images, audio {}",
                req.images.len(),
                req.audio.is_some()
            ))
        }));
        let rec = CassetteProvider::new(
            dir.path(),
            CassetteMode::Record { budget_usd: 1.0 },
            inner.clone(),
        )
        .with_simulated_latency(false);
        // Two recordings that share every prompt and differ only in their frames.
        rec.complete(request(vec![slide(10, false)], None))
            .await
            .unwrap();
        let other = request(vec![slide(30, false)], None);
        let other_key = CassetteProvider::request_key("m", &other);
        rec.complete(other).await.unwrap();
        rec.complete(request(vec![], Some(wav(false))))
            .await
            .unwrap();

        let play = CassetteProvider::new(dir.path(), CassetteMode::Replay, inner)
            .with_simulated_latency(false);
        // Same pixels, other PNG encoder settings: different bytes, same recording.
        let again = request(vec![slide(30, true)], None);
        assert_ne!(CassetteProvider::request_key("m", &again), other_key);
        play.complete(again)
            .await
            .expect("re-encoded frame replays");
        // A WAV with an encoder tag chunk replays the clip recorded without it.
        play.complete(request(vec![], Some(wav(true))))
            .await
            .expect("re-encoded clip replays");
        // Frames never recorded do not borrow another recording.
        let unseen = request(vec![slide(20, true)], None);
        assert!(play.complete(unseen).await.is_err());
        assert_eq!(play.take_usage().misses.len(), 1);
    }

    #[tokio::test]
    async fn sparse_multiframe_slide_videos_replay_across_encoders() {
        let dir = tempfile::tempdir().unwrap();
        let inner = Arc::new(
            MockModelProvider::new("rec")
                .with_handler(|req, _| Ok(format!("frames={}", req.images.len()))),
        );
        let rec = CassetteProvider::new(
            dir.path(),
            CassetteMode::Record { budget_usd: 1.0 },
            inner.clone(),
        )
        .with_simulated_latency(false);

        // Two sparse two-frame slide videos whose 2,048-bit fingerprints differ by fewer
        // than `2048 / 64 = 32` bits (mirroring `datasets/gold/cassettes/*.alias`).
        let sparse_slide = |x0: u32, fast: bool| -> Vec<u8> {
            let img = image::RgbImage::from_fn(64, 48, |x, y| {
                if (x0..x0 + 12).contains(&x) && (20..24).contains(&y) {
                    image::Rgb([20, 20, 20])
                } else {
                    image::Rgb([250, 250, 250])
                }
            });
            let mut out = Vec::new();
            let (c, f) = if fast {
                (CompressionType::Fast, FilterType::NoFilter)
            } else {
                (CompressionType::Best, FilterType::Adaptive)
            };
            PngEncoder::new_with_quality(&mut out, c, f)
                .write_image(img.as_raw(), 64, 48, image::ExtendedColorType::Rgb8)
                .unwrap();
            out
        };
        let v1 = request(vec![slide(10, false), sparse_slide(8, false)], None);
        let v2 = request(vec![slide(10, false), sparse_slide(12, false)], None);
        let d_between = media_fingerprint(&v1)
            .iter()
            .zip(media_fingerprint(&v2))
            .filter(|(a, b)| *a != b)
            .count();
        assert!(
            (4..32).contains(&d_between),
            "expected sparse slide distance in 4..32, got {d_between}"
        );
        rec.complete(v1).await.unwrap();
        rec.complete(v2).await.unwrap();

        let play = CassetteProvider::new(dir.path(), CassetteMode::Replay, inner)
            .with_simulated_latency(false);
        // Re-encoded frames with slightly different pixel bytes (so decoded_media_hash
        // misses) still replay via their unique nearest fingerprint.
        let mut drifted = image::load_from_memory(&sparse_slide(8, true))
            .unwrap()
            .to_rgb8();
        drifted.put_pixel(0, 0, image::Rgb([249, 249, 249]));
        let mut drifted_png = Vec::new();
        PngEncoder::new_with_quality(
            &mut drifted_png,
            CompressionType::Fast,
            FilterType::NoFilter,
        )
        .write_image(
            drifted.as_raw(),
            drifted.width(),
            drifted.height(),
            image::ExtendedColorType::Rgb8,
        )
        .unwrap();
        let replayed = request(vec![slide(10, true), drifted_png], None);
        play.complete(replayed)
            .await
            .expect("sparse two-frame slide replays via alias");
    }
}
