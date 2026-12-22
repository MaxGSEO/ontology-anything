use serde::{Deserialize, Serialize};
use std::path::Path;

use crate::error::{EngineError, Result};

/// True when the path ends in `.yaml` or `.yml`, in any letter case.
pub fn is_yaml_path(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("yaml") || e.eq_ignore_ascii_case("yml"))
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct EngineConfig {
    pub server: ServerConfig,
    pub limits: LimitsConfig,
    pub cache: CacheConfig,
    pub preprocessing: PreprocessingConfig,
    pub provider: ProviderConfig,
    /// More model providers (`[[providers]]`), such as a local Ollama, vLLM or LM Studio
    /// server, chosen by name with `provider.name`, `--provider` or `default_provider`.
    pub providers: Vec<ProviderEntry>,
    pub pipeline: PipelineConfig,
    /// Your own algorithms, run as external commands (`[[strategies]]`).
    pub strategies: Vec<crate::pipeline::plugin::PluginStrategyConfig>,
    /// Your own evidence verifiers, run as external commands (`[[verifiers]]`).
    pub verifiers: Vec<crate::pipeline::plugin::PluginStrategyConfig>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct PipelineConfig {
    /// Strategy used when a request names none. Built-in or from `[[strategies]]`.
    pub default_strategy: Option<String>,
}

impl EngineConfig {
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self> {
        let content = std::fs::read_to_string(path.as_ref())
            .map_err(|e| EngineError::Config(format!("failed to read config file: {e}")))?;
        let yaml = is_yaml_path(path.as_ref());
        tracing::debug!(path = %path.as_ref().display(), format = if yaml { "yaml" } else { "toml" }, "config file read");
        let mut cfg: Self = if yaml {
            serde_yaml::from_str(&content)
                .map_err(|e| EngineError::Config(format!("invalid YAML config: {e}")))?
        } else {
            toml::from_str(&content)
                .map_err(|e| EngineError::Config(format!("invalid TOML config: {e}")))?
        };
        // Plugin commands resolve against the config file's folder, not the caller's.
        let base = path
            .as_ref()
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .map(Path::to_path_buf)
            .unwrap_or_else(|| std::path::PathBuf::from("."));
        let base = std::fs::canonicalize(&base).unwrap_or(base);
        for s in &mut cfg.strategies {
            s.resolve_paths(&base);
        }
        for s in &mut cfg.verifiers {
            s.resolve_paths(&base);
        }
        Ok(cfg)
    }

    pub fn from_env_or_file() -> Result<Self> {
        let mut cfg = if let Ok(path) = std::env::var("ONTOLOGY_CONFIG") {
            Self::from_file(path)?
        } else {
            Self::default()
        };

        if let Ok(v) = std::env::var("ONTOLOGY_DEFAULT_STRATEGY") {
            if !v.trim().is_empty() {
                cfg.pipeline.default_strategy = Some(v.trim().to_string());
            }
        }
        if let Ok(v) = std::env::var("ONTOLOGY_HTTP_ADDR") {
            cfg.server.http_addr = v;
        }
        if let Ok(v) = std::env::var("ONTOLOGY_GRPC_ADDR") {
            cfg.server.grpc_addr = v;
        }
        if let Ok(v) = std::env::var("OPENROUTER_BASE_URL") {
            cfg.provider.openrouter.base_url = v;
        }
        if let Ok(v) = std::env::var("OPENROUTER_TEXT_MODEL") {
            cfg.provider.openrouter.text_model = v;
        }
        if let Ok(v) = std::env::var("OPENROUTER_VISION_MODEL") {
            cfg.provider.openrouter.vision_model = v;
        }
        if let Ok(v) = std::env::var("OPENROUTER_AUDIO_MODEL") {
            cfg.provider.openrouter.audio_model = v;
        }
        if let Ok(v) = std::env::var("OPENROUTER_DECISION_MODEL") {
            if v.trim().is_empty()
                || v.eq_ignore_ascii_case("off")
                || v.eq_ignore_ascii_case("none")
            {
                cfg.provider.openrouter.decisions_enabled = false;
            } else {
                cfg.provider.openrouter.decision_model = v;
            }
        }
        if let Ok(v) = std::env::var("OPENROUTER_MAX_OUTPUT_TOKENS") {
            match v.trim().parse::<u32>() {
                Ok(n) if n >= 256 => cfg.provider.openrouter.max_output_tokens = n,
                _ => {
                    tracing::warn!(value = %v, "OPENROUTER_MAX_OUTPUT_TOKENS is not a number >= 256; ignored")
                }
            }
        }
        tracing::debug!(
            text_model = %cfg.provider.openrouter.text_model,
            decision_model = %cfg.provider.openrouter.decision_model,
            decisions_enabled = cfg.provider.openrouter.decisions_enabled,
            "provider models resolved"
        );

        Ok(cfg)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct ServerConfig {
    pub http_addr: String,
    pub grpc_addr: String,
}

impl Default for ServerConfig {
    fn default() -> Self {
        Self {
            http_addr: "0.0.0.0:8080".to_string(),
            grpc_addr: "0.0.0.0:50051".to_string(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct LimitsConfig {
    pub sync_max_bytes: usize,
    pub async_max_bytes: usize,
    pub sync_max_media_secs: u64,
    pub max_concurrent_requests: usize,
    pub max_concurrent_ai_calls: usize,
    pub max_concurrent_jobs: usize,
    pub max_queued_jobs: usize,
    pub job_ttl_secs: u64,
}

impl Default for LimitsConfig {
    fn default() -> Self {
        Self {
            sync_max_bytes: 20 * 1024 * 1024,
            async_max_bytes: 512 * 1024 * 1024,
            sync_max_media_secs: 60,
            max_concurrent_requests: 16,
            max_concurrent_ai_calls: 8,
            max_concurrent_jobs: 8,
            max_queued_jobs: 64,
            job_ttl_secs: 3600,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct CacheConfig {
    pub max_entries: usize,
}

impl Default for CacheConfig {
    fn default() -> Self {
        Self { max_entries: 1024 }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct PreprocessingConfig {
    pub text_chunk_chars: usize,
    pub text_overlap_ratio: f32,
    pub image_max_dimension: u32,
    pub audio_window_secs: u64,
    pub audio_overlap_secs: u64,
    pub video_keyframe_interval_secs: u64,
    /// Read pictures, audio and video for their embedded metadata only, without decoding
    /// pixels or sound (offline: no model could read them). Set per run, never from a file.
    #[serde(skip)]
    pub media_metadata_only: bool,
    /// Leave GPS positions and place names out of media metadata (`no_location`). Set per
    /// request, never from a file.
    #[serde(skip)]
    pub no_location: bool,
    /// Refuse a file cut short (a ZIP without its central directory, a compressed stream
    /// without its end) instead of reading its complete part with a warning. Set per
    /// request (`reject_damaged`), never from a file.
    #[serde(skip)]
    pub reject_damaged: bool,
    /// The Obsidian vault a Markdown input sits in (see [`VaultContext`]). Set per
    /// request, never from a file.
    #[serde(skip)]
    pub vault: Option<std::sync::Arc<VaultContext>>,
    /// The encoding every text input is read with, whatever its bytes or declarations
    /// say (`--encoding`, `options.encoding`). Set per request, never from a file.
    #[serde(skip)]
    pub encoding: Option<&'static oa_charset::Encoding>,
    /// `auto_ontology_mcp` only: notes that share a file name are named apart
    /// (`Meeting` and `Archive/Meeting`). Other formats keep the file stem. Set per
    /// request, never from a file.
    #[serde(skip)]
    pub aom_note_names: bool,
}

/// Where a Markdown note sits in an Obsidian vault (or a folder of notes read one by
/// one): its links resolve against `notes`, and `path` names it.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct VaultContext {
    /// Every note path of the vault, relative to it, POSIX: what links resolve to.
    /// `None` when the notes are not known (a request naming only the vault).
    pub notes: Option<Vec<String>>,
    /// The input's path relative to the vault, POSIX.
    pub path: Option<String>,
    /// `path` is relative to the user's Obsidian vault, so it is the source's
    /// `original` (auto-ontology-mcp then sees the note as already modeled).
    pub original: bool,
}

impl VaultContext {
    /// A short stable digest for cache keys.
    pub fn digest(&self) -> String {
        let mut h = blake3::Hasher::new();
        h.update(self.path.as_deref().unwrap_or("").as_bytes());
        h.update(&[u8::from(self.original), 0]);
        for n in self.notes.iter().flatten() {
            h.update(n.as_bytes());
            h.update(&[0]);
        }
        h.finalize().to_hex()[..16].to_string()
    }
}

impl Default for PreprocessingConfig {
    fn default() -> Self {
        Self {
            text_chunk_chars: 3000,
            text_overlap_ratio: 0.12,
            image_max_dimension: 1280,
            audio_window_secs: 30,
            audio_overlap_secs: 3,
            video_keyframe_interval_secs: 5,
            media_metadata_only: false,
            no_location: false,
            reject_damaged: false,
            vault: None,
            encoding: None,
            aom_note_names: false,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct ProviderConfig {
    pub default_provider: String,
    pub openrouter: OpenRouterConfig,
}

impl Default for ProviderConfig {
    fn default() -> Self {
        Self {
            default_provider: "openrouter".to_string(),
            openrouter: OpenRouterConfig::default(),
        }
    }
}

/// `[[providers]]` kind: a server that speaks the OpenAI chat-completions API.
pub const OPENAI_COMPATIBLE: &str = "openai_compatible";
/// `[[providers]]` kind: an Ollama server over its native `/api/chat`.
pub const OLLAMA: &str = "ollama";
/// Context window (`num_ctx`) a `kind = "ollama"` entry sends when it sets none: Ollama's
/// own default is small enough to cut extraction prompts silently.
pub const DEFAULT_OLLAMA_NUM_CTX: u32 = 16_384;

/// One `[[providers]]` entry: a model server, either OpenAI-compatible or a native Ollama.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ProviderEntry {
    pub name: String,
    pub kind: String,
    /// Address up to the API version, e.g. `http://localhost:11434/v1`. For `kind =
    /// "ollama"` the server root without `/v1`, e.g. `http://localhost:11434`.
    pub base_url: String,
    /// Env var holding the API key. Left out or empty, no `Authorization` header is sent.
    pub api_key_env: Option<String>,
    pub text_model: String,
    /// Model for pictures and video frames; left out, `text_model` is used.
    pub vision_model: Option<String>,
    /// Model for audio; left out, `text_model` is used.
    pub audio_model: Option<String>,
    /// Models tried in order when the chosen one fails, all on this same server.
    pub fallback_models: Vec<String>,
    pub timeout_secs: u64,
    pub max_output_tokens: u32,
    pub max_retries: usize,
    pub base_backoff_ms: u64,
    /// `kind = "ollama"` only: context window sent as `options.num_ctx`. Left out:
    /// [`DEFAULT_OLLAMA_NUM_CTX`].
    pub num_ctx: Option<u32>,
    /// `kind = "ollama"` only: how long Ollama keeps the model loaded (`"10m"`). Left
    /// out: Ollama's default.
    pub keep_alive: Option<String>,
    /// `kind = "ollama"` only: sent as `think` on chat calls. Left out: the model's default.
    pub think: Option<bool>,
    /// `kind = "ollama"` only: a local System One decision model (`d3`, `nimble`, ...)
    /// for `noul` / `choice` / `score` questions over `/v1/systemone`. Left out: LLM-only.
    pub decision_model: Option<String>,
}

impl Default for ProviderEntry {
    fn default() -> Self {
        Self {
            name: String::new(),
            kind: OPENAI_COMPATIBLE.to_string(),
            base_url: String::new(),
            api_key_env: None,
            text_model: String::new(),
            vision_model: None,
            audio_model: None,
            fallback_models: Vec::new(),
            // Local models on a laptop are slower than a cloud gateway.
            timeout_secs: 300,
            max_output_tokens: crate::provider::DEFAULT_MAX_OUTPUT_TOKENS,
            max_retries: 2,
            base_backoff_ms: 200,
            num_ctx: None,
            keep_alive: None,
            think: None,
            decision_model: None,
        }
    }
}

impl ProviderEntry {
    /// A native Ollama server at `base_url` (no `/v1`) serving `model`, named `name`.
    pub fn ollama(name: &str, base_url: &str, model: &str) -> Self {
        Self {
            name: name.to_string(),
            kind: OLLAMA.to_string(),
            base_url: base_url.to_string(),
            text_model: model.to_string(),
            ..Self::default()
        }
    }

    /// An OpenAI-compatible server at `base_url` serving `model`, named `name`.
    pub fn openai_compatible(name: &str, base_url: &str, model: &str) -> Self {
        Self {
            name: name.to_string(),
            base_url: base_url.to_string(),
            text_model: model.to_string(),
            ..Self::default()
        }
    }

    /// The API key from `api_key_env`, when that names a set, non-empty variable.
    pub fn resolve_api_key(&self) -> Option<String> {
        let env = self.api_key_env.as_deref()?.trim();
        if env.is_empty() {
            return None;
        }
        std::env::var(env).ok().filter(|k| !k.trim().is_empty())
    }

    /// `base_url` without surrounding whitespace or trailing slashes: the one address that
    /// requests, the result cache key and `doctor` use, and the one `validate` checks.
    pub fn server_url(&self) -> String {
        self.base_url.trim().trim_end_matches('/').to_string()
    }

    /// Rejects an entry the engine cannot start with.
    pub fn validate(&self) -> Result<()> {
        let url = self.server_url();
        let name = self.name.trim();
        if name.is_empty() {
            return Err(EngineError::Config(
                "[[providers]] entry needs a name".to_string(),
            ));
        }
        if self.kind != OPENAI_COMPATIBLE && self.kind != OLLAMA {
            return Err(EngineError::Config(format!(
                "[[providers]] '{name}': unknown kind '{}' (supported: {OPENAI_COMPATIBLE}, {OLLAMA})",
                self.kind
            )));
        }
        let native_keys = [
            ("num_ctx", self.num_ctx.is_some()),
            ("keep_alive", self.keep_alive.is_some()),
            ("think", self.think.is_some()),
            ("decision_model", self.decision_model.is_some()),
        ];
        if self.kind == OPENAI_COMPATIBLE {
            if let Some((key, _)) = native_keys.iter().find(|(_, set)| *set) {
                return Err(EngineError::Config(format!(
                    "[[providers]] '{name}': {key} only applies to kind = \"{OLLAMA}\""
                )));
            }
        } else {
            if self.audio_model.is_some() {
                return Err(EngineError::Config(format!(
                    "[[providers]] '{name}': kind = \"{OLLAMA}\" has no audio input; remove audio_model"
                )));
            }
            if !self.fallback_models.is_empty() {
                return Err(EngineError::Config(format!(
                    "[[providers]] '{name}': kind = \"{OLLAMA}\" has no fallback_models"
                )));
            }
            if url.ends_with("/v1") {
                return Err(EngineError::Config(format!(
                    "[[providers]] '{name}': kind = \"{OLLAMA}\" talks to Ollama's native API, so base_url has no /v1 (http://localhost:11434); for the /v1 endpoint use kind = \"{OPENAI_COMPATIBLE}\""
                )));
            }
        }
        if !(url.starts_with("http://") || url.starts_with("https://")) {
            return Err(EngineError::Config(format!(
                "[[providers]] '{name}': base_url must start with http:// or https://, got '{url}'"
            )));
        }
        match reqwest::Url::parse(&url) {
            Ok(parsed) if parsed.host_str().is_some_and(|h| !h.is_empty()) => {}
            _ => {
                return Err(EngineError::Config(format!(
                "[[providers]] '{name}': base_url '{url}' is not a valid http(s) URL with a host"
            )))
            }
        }
        if self.text_model.trim().is_empty() {
            return Err(EngineError::Config(format!(
                "[[providers]] '{name}': text_model is required (the model id the server serves)"
            )));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct OpenRouterConfig {
    pub base_url: String,
    pub api_key: Option<String>,
    pub api_key_env: String,
    pub text_model: String,
    pub vision_model: String,
    pub audio_model: String,
    pub fallback_models: Vec<String>,
    /// System One model for the Decisions API (`/api/alpha/decisions`).
    pub decision_model: String,
    /// Set to `false` when the account or gateway has no Decisions API; extraction then
    /// runs LLM-only instead of failing.
    pub decisions_enabled: bool,
    pub timeout_secs: u64,
    pub max_retries: usize,
    pub base_backoff_ms: u64,
    /// Output token limit of schema-driven extraction calls. A chunk whose reply still
    /// hits it is split in half and extracted again.
    pub max_output_tokens: u32,
}

impl Default for OpenRouterConfig {
    fn default() -> Self {
        Self {
            base_url: "https://openrouter.ai/api/v1".to_string(),
            api_key: None,
            api_key_env: "OPENROUTER_API_KEY".to_string(),
            text_model: "google/gemini-3-flash-preview".to_string(),
            vision_model: "google/gemini-3-flash-preview".to_string(),
            audio_model: "google/gemini-3-flash-preview".to_string(),
            fallback_models: vec![
                "openai/gpt-4o-mini".to_string(),
                "google/gemini-2.5-flash-lite".to_string(),
            ],
            decision_model: "typesafe/jev-1.14".to_string(),
            decisions_enabled: true,
            timeout_secs: 60,
            max_retries: 3,
            base_backoff_ms: 200,
            max_output_tokens: crate::provider::DEFAULT_MAX_OUTPUT_TOKENS,
        }
    }
}

impl OpenRouterConfig {
    pub fn resolve_api_key(&self) -> Option<String> {
        if let Some(ref k) = self.api_key {
            if !k.trim().is_empty() {
                return Some(k.clone());
            }
        }
        std::env::var(&self.api_key_env)
            .ok()
            .filter(|k| !k.trim().is_empty())
    }
}
