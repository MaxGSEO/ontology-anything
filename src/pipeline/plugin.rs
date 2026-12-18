//! Bring-your-own-algorithm strategies.
//!
//! A [`CommandStrategy`] runs any program (Python, Node, a compiled binary...) as an
//! extraction strategy. The engine writes one JSON request to the program's stdin and
//! reads one JSON graph from its stdout (protocol `1`, see `examples/plugins/README.md`).
//! The engine still owns everything around the algorithm: preprocessing, caching,
//! provenance checks, schema validation and output formats. A fact whose evidence quote
//! is not in the source, or that breaks a `strict` schema, lands in `held` with a reason.

use async_trait::async_trait;
use base64::Engine as _;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::time::{Duration, Instant};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tracing::{info, warn};

use crate::error::{EngineError, Result};
use crate::ir::{
    Entity, ExtractionMeta, GlossaryItem, HeldEnds, HeldFact, HeldReason, Modality, OntologyIR,
    Passage, ProposedExtensions, Provenance, Relation, SourceMetadata,
};
use crate::pipeline::{ExtractionStrategy, PipelineContext};
use crate::preprocess::PreprocessedInput;
use crate::schema::{
    EntityTypeDef, ExtractionOptions, OntologySchema, RelationTypeDef, SchemaMode,
};

/// Version of the stdin/stdout JSON contract. Sent as `protocol` and `OA_STRATEGY_PROTOCOL`.
pub const PROTOCOL_VERSION: u32 = 1;
/// Default wall-clock limit for one plugin run.
pub const DEFAULT_TIMEOUT_SECS: u64 = 300;
/// The most stdout a plugin may print before the run is rejected.
const MAX_OUTPUT_BYTES: u64 = 64 * 1024 * 1024;
/// Provider name recorded in `meta.provider` for plugin results.
pub const PLUGIN_PROVIDER: &str = "plugin";

/// A user strategy as written in the config file (`[[strategies]]`).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct PluginStrategyConfig {
    /// Name used by `--strategy`, `extraction_strategy` and `[pipeline] default_strategy`.
    pub name: String,
    /// Program and arguments, e.g. `["python3", "plugins/my_algo.py"]`.
    pub command: Vec<String>,
    /// Wall-clock limit for one run.
    #[serde(default = "default_timeout")]
    pub timeout_secs: u64,
    /// One line shown by `ontology-anything strategies`.
    #[serde(default)]
    pub description: Option<String>,
    /// Extra environment variables for the program.
    #[serde(default)]
    pub env: BTreeMap<String, String>,
    /// Working directory; relative paths in `command` resolve against it.
    /// Defaults to the config file's folder (or the current folder).
    #[serde(default)]
    pub cwd: Option<PathBuf>,
}

fn default_timeout() -> u64 {
    DEFAULT_TIMEOUT_SECS
}

/// True when `name` is safe to use as a strategy name.
pub fn valid_name(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= 64
        && name
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '.'))
}

/// True when a `--strategy` value names a file rather than a registered strategy.
pub fn looks_like_path(value: &str) -> bool {
    value.contains('/') || value.contains('\\') || Path::new(value).is_file()
}

/// The interpreter a script needs, picked from its extension. `None` runs it directly.
fn interpreter_for(path: &Path) -> Option<&'static str> {
    let ext = path.extension()?.to_str()?.to_ascii_lowercase();
    Some(match ext.as_str() {
        "py" => {
            if cfg!(windows) {
                "python"
            } else {
                "python3"
            }
        }
        "js" | "mjs" | "cjs" => "node",
        "rb" => "ruby",
        "pl" => "perl",
        "php" => "php",
        "sh" => "sh",
        "ps1" => "pwsh",
        _ => return None,
    })
}

impl PluginStrategyConfig {
    /// A strategy from a script or executable path: the name is the file stem and the
    /// interpreter comes from the extension (`.py`, `.js`, `.rb`, `.sh`...).
    pub fn from_path(path: &Path) -> Result<Self> {
        if !path.is_file() {
            return Err(EngineError::BadRequest(format!(
                "strategy script not found: {}",
                path.display()
            )));
        }
        let abs = std::fs::canonicalize(path).map_err(|e| {
            EngineError::BadRequest(format!("cannot open strategy {}: {e}", path.display()))
        })?;
        let stem = path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("plugin");
        let name: String = stem
            .chars()
            .map(|c| if valid_name(&c.to_string()) { c } else { '_' })
            .take(64)
            .collect();
        let script = abs.to_string_lossy().into_owned();
        let command = match interpreter_for(&abs) {
            Some(interp) => vec![interp.to_string(), script],
            None => vec![script],
        };
        Ok(Self {
            name,
            command,
            timeout_secs: DEFAULT_TIMEOUT_SECS,
            description: Some(format!("script {}", path.display())),
            env: BTreeMap::new(),
            cwd: None,
        })
    }

    pub fn validate(&self) -> Result<()> {
        if !valid_name(&self.name) {
            return Err(EngineError::Config(format!(
                "strategy name '{}' must be 1-64 letters, digits, '_', '-' or '.'",
                self.name
            )));
        }
        if self.command.first().is_none_or(|p| p.trim().is_empty()) {
            return Err(EngineError::Config(format!(
                "strategy '{}' needs a non-empty command",
                self.name
            )));
        }
        if self.timeout_secs == 0 {
            return Err(EngineError::Config(format!(
                "strategy '{}': timeout_secs must be above 0",
                self.name
            )));
        }
        Ok(())
    }

    /// Resolves relative paths against `base` (the config file's folder) once, so the
    /// command works the same from any current folder.
    pub fn resolve_paths(&mut self, base: &Path) {
        let cwd = match &self.cwd {
            Some(c) if c.is_relative() => base.join(c),
            Some(c) => c.clone(),
            None => base.to_path_buf(),
        };
        if let Some(program) = self.command.first_mut() {
            let p = Path::new(program.as_str());
            if p.is_relative() && (program.contains('/') || program.contains('\\')) {
                *program = cwd.join(p).to_string_lossy().into_owned();
            }
        }
        self.cwd = Some(cwd);
    }
}

/// Runs an external program as an [`ExtractionStrategy`].
pub struct CommandStrategy {
    config: PluginStrategyConfig,
}

impl CommandStrategy {
    pub fn new(config: PluginStrategyConfig) -> Result<Self> {
        config.validate()?;
        Ok(Self { config })
    }

    pub fn config(&self) -> &PluginStrategyConfig {
        &self.config
    }

    async fn run(&self, request: Vec<u8>) -> Result<Vec<u8>> {
        let env = [
            ("OA_STRATEGY_PROTOCOL", PROTOCOL_VERSION.to_string()),
            ("OA_STRATEGY_NAME", self.config.name.clone()),
        ];
        run_command(&self.config, "strategy", &env, request).await
    }
}

/// Runs a plugin program once: `request` on stdin, its stdout back. `role` names it in
/// errors (`strategy` or `verifier`); `env` adds the protocol variables.
pub(crate) async fn run_command(
    cfg: &PluginStrategyConfig,
    role: &str,
    env: &[(&str, String)],
    request: Vec<u8>,
) -> Result<Vec<u8>> {
    let mut cmd = tokio::process::Command::new(&cfg.command[0]);
    cmd.args(&cfg.command[1..])
        .envs(&cfg.env)
        .envs(env.iter().map(|(k, v)| (*k, v.as_str())))
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true);
    if let Some(dir) = &cfg.cwd {
        cmd.current_dir(dir);
    }
    let mut child = cmd.spawn().map_err(|e| {
        EngineError::Internal(format!(
            "{role} '{}': cannot start `{}`: {e}",
            cfg.name,
            cfg.command.join(" ")
        ))
    })?;

    let mut stdin = child.stdin.take().expect("piped stdin");
    let mut stdout = child.stdout.take().expect("piped stdout");
    let mut stderr = child.stderr.take().expect("piped stderr");
    // Write and read at once so a large request cannot deadlock on full pipes.
    let writer = async move {
        // A plugin may exit without reading its input; that is not an error here.
        let _ = stdin.write_all(&request).await;
        drop(stdin);
    };
    let read_out = async move {
        let mut buf = Vec::new();
        (&mut stdout)
            .take(MAX_OUTPUT_BYTES + 1)
            .read_to_end(&mut buf)
            .await
            .map(|_| buf)
    };
    let read_err = async move {
        let mut buf = Vec::new();
        let _ = (&mut stderr).take(64 * 1024).read_to_end(&mut buf).await;
        buf
    };
    let all = async {
        let (_, out, err) = tokio::join!(writer, read_out, read_err);
        let status = child.wait().await;
        (out, err, status)
    };
    let (out, err, status) = match tokio::time::timeout(Duration::from_secs(cfg.timeout_secs), all)
        .await
    {
        Ok(r) => r,
        Err(_) => {
            warn!(role, plugin = %cfg.name, timeout_secs = cfg.timeout_secs, "plugin timed out; killed");
            return Err(EngineError::Internal(format!(
                "{role} '{}' timed out after {}s",
                cfg.name, cfg.timeout_secs
            )));
        }
    };
    let stderr_tail = tail(&String::from_utf8_lossy(&err), 800);
    if !stderr_tail.is_empty() {
        info!(role, plugin = %cfg.name, stderr = %stderr_tail, "plugin stderr");
    }
    let status = status
        .map_err(|e| EngineError::Internal(format!("{role} '{}': wait failed: {e}", cfg.name)))?;
    if !status.success() {
        return Err(EngineError::Internal(format!(
            "{role} '{}' exited with {status}{}",
            cfg.name,
            if stderr_tail.is_empty() {
                String::new()
            } else {
                format!(": {stderr_tail}")
            }
        )));
    }
    let out = out.map_err(|e| {
        EngineError::Internal(format!("{role} '{}': cannot read stdout: {e}", cfg.name))
    })?;
    if out.len() as u64 > MAX_OUTPUT_BYTES {
        return Err(EngineError::Internal(format!(
            "{role} '{}' printed more than {} MB",
            cfg.name,
            MAX_OUTPUT_BYTES / (1024 * 1024)
        )));
    }
    Ok(out)
}

fn tail(s: &str, max_chars: usize) -> String {
    let s = s.trim();
    let n = s.chars().count();
    if n <= max_chars {
        s.to_string()
    } else {
        s.chars().skip(n - max_chars).collect()
    }
}

/// The JSON request written to the plugin's stdin.
pub fn build_request(
    strategy: &str,
    input: &PreprocessedInput,
    options: &ExtractionOptions,
    filename: &str,
) -> Value {
    let b64 = base64::engine::general_purpose::STANDARD;
    let chunks: Vec<Value> = input
        .chunks
        .iter()
        .map(|c| {
            let images: Vec<Value> = c
                .images
                .iter()
                .map(|img| {
                    json!({
                        "mime_type": img.mime_type,
                        "width": img.width,
                        "height": img.height,
                        "frame_index": img.frame_index,
                        "data_base64": b64.encode(&img.bytes),
                    })
                })
                .collect();
            let audio = c.audio.as_ref().map(|a| {
                json!({
                    "mime_type": a.mime_type,
                    "duration_ms": a.duration_ms,
                    "data_base64": b64.encode(&a.bytes),
                })
            });
            json!({
                "chunk_id": c.chunk_id,
                "modality": c.modality,
                "text": c.text,
                "images": images,
                "audio": audio,
                "provenance": c.provenance,
            })
        })
        .collect();
    json!({
        "protocol": PROTOCOL_VERSION,
        "strategy": strategy,
        "filename": filename,
        "modality": input.modality,
        "mime_type": input.detected_mime,
        "duration_ms": input.duration_ms,
        "schema_mode": options.schema_mode,
        "schema": options.ontology_schema,
        "source_title": options.source_title,
        "source_author": options.source_author,
        "chunks": chunks,
    })
}

#[derive(Debug, Deserialize, Default)]
#[serde(default)]
struct PluginMeta {
    model_used: Option<String>,
    cost_usd: Option<f64>,
    tokens_in: Option<u64>,
    tokens_out: Option<u64>,
    ai_calls: Option<u64>,
}

#[derive(Debug, Deserialize)]
struct PluginResponse {
    #[serde(default)]
    entities: Vec<Value>,
    #[serde(default)]
    relations: Vec<Value>,
    #[serde(default)]
    schema: Option<OntologySchema>,
    #[serde(default)]
    held: Vec<HeldFact>,
    #[serde(default)]
    proposed_extensions: ProposedExtensions,
    #[serde(default)]
    source: Option<SourceMetadata>,
    #[serde(default)]
    passages: Vec<Passage>,
    #[serde(default)]
    glossary: Vec<GlossaryItem>,
    #[serde(default)]
    meta: PluginMeta,
}

/// Fills fields a hand-written plugin is likely to leave out: provenance `modality`,
/// relation `id`s, and a bare `evidence` string on the fact.
fn normalize_fact(v: &mut Value, modality: Modality, fallback_id: String) {
    let Some(obj) = v.as_object_mut() else { return };
    if !obj.contains_key("id") {
        obj.insert("id".into(), Value::String(fallback_id));
    }
    let evidence = obj.remove("evidence");
    let chunk_id = obj.remove("chunk_id");
    let prov = obj.entry("provenance").or_insert_with(|| json!([]));
    if prov.is_object() {
        *prov = Value::Array(vec![prov.take()]);
    }
    if let Some(list) = prov.as_array_mut() {
        if list.is_empty() && (evidence.is_some() || chunk_id.is_some()) {
            list.push(json!({}));
        }
        for p in list.iter_mut().filter_map(|p| p.as_object_mut()) {
            p.entry("modality").or_insert_with(|| json!(modality));
            if let Some(e) = &evidence {
                p.entry("evidence").or_insert_with(|| e.clone());
            }
            if let Some(c) = &chunk_id {
                p.entry("chunk_id").or_insert_with(|| c.clone());
            }
        }
    }
}

fn parse_entity(v: Value) -> std::result::Result<Entity, String> {
    serde_json::from_value(v).map_err(|e| e.to_string())
}

fn parse_relation(v: Value) -> std::result::Result<Relation, String> {
    serde_json::from_value(v).map_err(|e| e.to_string())
}

/// Checks every evidence quote against the source text. Returns false when a quote
/// is missing from the chunk it cites (or from every chunk when none is cited).
fn verify_provenance(prov: &mut [Provenance], chunks: &HashMap<usize, &str>, all: &[&str]) -> bool {
    let mut ok = true;
    for p in prov.iter_mut() {
        let Some(ev) = p
            .evidence
            .as_deref()
            .map(str::trim)
            .filter(|e| !e.is_empty())
        else {
            continue;
        };
        let found = match p.chunk_id.and_then(|id| chunks.get(&id)) {
            Some(text) => text.contains(ev),
            None => all.iter().any(|t| t.contains(ev)),
        };
        p.verified = Some(found);
        ok &= found;
    }
    ok
}

fn held_entity(e: &Entity, reason: HeldReason) -> HeldFact {
    HeldFact {
        ends: Default::default(),
        detail: None,
        kind: "entity".into(),
        fact_type: e.entity_type.clone(),
        name: e.display_name().unwrap_or_else(|| e.id.clone()),
        reason,
        confidence: e.confidence,
        provenance: e.provenance.first().cloned(),
    }
}

/// A relation moved to `held`, with both ends typed and named from `names` (every
/// entity the plugin returned, id to `(name, type)`).
fn held_relation(
    r: &Relation,
    names: &HashMap<String, (String, String)>,
    reason: HeldReason,
) -> HeldFact {
    let name_of = |id: &str| {
        names
            .get(id)
            .map(|(n, _)| n.clone())
            .unwrap_or_else(|| id.to_string())
    };
    let type_of = |id: &str| names.get(id).map(|(_, t)| t.clone());
    HeldFact {
        ends: HeldEnds {
            source_id: Some(r.source_id.clone()),
            target_id: Some(r.target_id.clone()),
            source_type: type_of(&r.source_id),
            target_type: type_of(&r.target_id),
            source_name: Some(name_of(&r.source_id)),
            target_name: Some(name_of(&r.target_id)),
        },
        detail: None,
        kind: "relation".into(),
        fact_type: r.relation_type.clone(),
        name: format!("{} -> {}", name_of(&r.source_id), name_of(&r.target_id)),
        reason,
        confidence: r.confidence,
        provenance: r.provenance.first().cloned(),
    }
}

/// A schema made of the types the plugin actually used (for `auto` runs without one).
fn observed_schema(entities: &[Entity], relations: &[Relation]) -> OntologySchema {
    let mut schema = OntologySchema::default();
    let mut seen = HashSet::new();
    let mut type_of = HashMap::new();
    for e in entities {
        type_of.insert(e.id.as_str(), e.entity_type.as_str());
        if seen.insert(e.entity_type.clone()) {
            schema.entity_types.push(EntityTypeDef {
                iri: None,
                iri_source: None,
                same_as: Vec::new(),
                subclass_of: None,
                name: e.entity_type.clone(),
                description: None,
                properties: BTreeMap::new(),
                keys: Vec::new(),
                synonyms: Vec::new(),
                disjoint_with: Vec::new(),
                partition_key: Vec::new(),
                implied_name: false,
                related_synonyms: Vec::new(),
                broad_synonyms: Vec::new(),
                narrow_synonyms: Vec::new(),
                label: None,
            });
        }
    }
    let mut seen_rel = HashSet::new();
    for r in relations {
        let (Some(s), Some(t)) = (
            type_of.get(r.source_id.as_str()),
            type_of.get(r.target_id.as_str()),
        ) else {
            continue;
        };
        if seen_rel.insert((r.relation_type.clone(), *s, *t)) {
            schema.relation_types.push(RelationTypeDef {
                aliases: Vec::new(),
                roles: Default::default(),
                iri: None,
                iri_source: None,
                same_as: Vec::new(),
                subclass_of: None,
                disjoint_with: Vec::new(),
                name: r.relation_type.clone(),
                description: None,
                source: s.to_string(),
                target: t.to_string(),
                properties: BTreeMap::new(),
                cardinality: None,
                key_columns: Vec::new(),
                key_name: None,
                label: None,
                separator: None,
            });
        }
    }
    schema
}

/// Turns the plugin's stdout into a checked [`OntologyIR`].
pub fn finish_response(
    strategy: &str,
    stdout: &[u8],
    input: &PreprocessedInput,
    options: &ExtractionOptions,
    elapsed_ms: u64,
) -> Result<OntologyIR> {
    let resp: PluginResponse = serde_json::from_slice(stdout).map_err(|e| {
        let preview = tail(
            &String::from_utf8_lossy(&stdout[..stdout.len().min(300)]),
            300,
        );
        EngineError::Internal(format!(
            "strategy '{strategy}' printed invalid JSON on stdout ({e}); got: {preview:?}"
        ))
    })?;

    let mut held = resp.held;
    let mut entities = Vec::with_capacity(resp.entities.len());
    for (i, mut v) in resp.entities.into_iter().enumerate() {
        normalize_fact(&mut v, input.modality, format!("e{i}"));
        entities.push(parse_entity(v).map_err(|e| {
            EngineError::Internal(format!(
                "strategy '{strategy}': entity #{i} is invalid: {e}"
            ))
        })?);
    }
    let mut relations = Vec::with_capacity(resp.relations.len());
    for (i, mut v) in resp.relations.into_iter().enumerate() {
        normalize_fact(&mut v, input.modality, format!("r{i}"));
        relations.push(parse_relation(v).map_err(|e| {
            EngineError::Internal(format!(
                "strategy '{strategy}': relation #{i} is invalid: {e}"
            ))
        })?);
    }
    let (n_entities, n_relations) = (entities.len(), relations.len());

    // 1. Evidence: a quote must be in the source.
    let by_id: HashMap<usize, &str> = input
        .chunks
        .iter()
        .filter_map(|c| c.text.as_deref().map(|t| (c.chunk_id, t)))
        .collect();
    let all: Vec<&str> = by_id.values().copied().collect();
    let names: HashMap<String, (String, String)> = entities
        .iter()
        .map(|e| {
            (
                e.id.clone(),
                (
                    e.display_name().unwrap_or_else(|| e.id.clone()),
                    e.entity_type.clone(),
                ),
            )
        })
        .collect();
    let mut seen_ids = HashSet::new();
    entities.retain_mut(|e| {
        if !seen_ids.insert(e.id.clone()) {
            warn!(strategy, id = %e.id, "plugin entity id repeated; kept the first");
            return false;
        }
        if verify_provenance(&mut e.provenance, &by_id, &all) {
            true
        } else {
            held.push(held_entity(e, HeldReason::EvidenceNotFound));
            false
        }
    });
    relations.retain_mut(|r| {
        if verify_provenance(&mut r.provenance, &by_id, &all) {
            true
        } else {
            held.push(held_relation(r, &names, HeldReason::EvidenceNotFound));
            false
        }
    });

    // 2. Schema: strict holds anything that breaks the user's schema.
    let schema = resp
        .schema
        .or_else(|| options.ontology_schema.clone())
        .unwrap_or_else(|| observed_schema(&entities, &relations));
    if options.schema_mode == SchemaMode::Strict {
        let violations =
            super::validator::validate_graph(&schema, SchemaMode::Strict, &entities, &relations);
        let bad_entities: HashSet<&str> = violations
            .iter()
            .filter(|v| v.item_kind == "entity")
            .map(|v| v.item_id.as_str())
            .collect();
        let bad_relations: HashSet<&str> = violations
            .iter()
            .filter(|v| v.item_kind == "relation")
            .map(|v| v.item_id.as_str())
            .collect();
        for v in &violations {
            info!(strategy, kind = %v.item_kind, id = %v.item_id, code = %v.code, "plugin fact held: {}", v.message);
        }
        let (keep, drop): (Vec<_>, Vec<_>) = entities
            .into_iter()
            .partition(|e| !bad_entities.contains(e.id.as_str()));
        held.extend(
            drop.iter()
                .map(|e| held_entity(e, HeldReason::SchemaViolation)),
        );
        entities = keep;
        let (keep, drop): (Vec<_>, Vec<_>) = relations
            .into_iter()
            .partition(|r| !bad_relations.contains(r.id.as_str()));
        held.extend(
            drop.iter()
                .map(|r| held_relation(r, &names, HeldReason::SchemaViolation)),
        );
        relations = keep;
    }

    // 3. Graph: an edge needs both ends.
    let ids: HashSet<&str> = entities.iter().map(|e| e.id.as_str()).collect();
    let (keep, dangling): (Vec<_>, Vec<_>) = relations
        .into_iter()
        .partition(|r| ids.contains(r.source_id.as_str()) && ids.contains(r.target_id.as_str()));
    held.extend(
        dangling
            .iter()
            .map(|r| held_relation(r, &names, HeldReason::SchemaViolation)),
    );
    let relations = keep;

    info!(
        strategy,
        entities_in = n_entities,
        relations_in = n_relations,
        entities_out = entities.len(),
        relations_out = relations.len(),
        held = held.len(),
        elapsed_ms,
        "plugin result checked"
    );

    let source = resp.source.unwrap_or_else(|| SourceMetadata {
        original: None,
        blake3: Default::default(),
        tags: Default::default(),
        title: options.source_title.clone().unwrap_or_default(),
        kind: input.modality.as_str().to_string(),
        uri: options.source_uri.clone(),
        author: options.source_author.clone(),
        published_on: None,
        summary: None,
    });
    Ok(OntologyIR {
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
            input_modality: input.modality,
            schema_mode: options.schema_mode,
            extraction_strategy: strategy.to_string(),
            cache_hit: false,
            provider: PLUGIN_PROVIDER.to_string(),
            model_used: resp.meta.model_used.unwrap_or_else(|| strategy.to_string()),
            elapsed_ms,
            cost_usd: resp.meta.cost_usd,
            tokens_in: resp.meta.tokens_in,
            tokens_out: resp.meta.tokens_out,
            ai_calls: resp.meta.ai_calls,
            route: None,
        },
        schema,
        entities,
        relations,
        proposed_extensions: resp.proposed_extensions,
        source,
        passages: resp.passages,
        glossary: resp.glossary,
        held,
    })
}

#[async_trait]
impl ExtractionStrategy for CommandStrategy {
    fn name(&self) -> &str {
        &self.config.name
    }

    fn describe(&self) -> Option<String> {
        Some(
            self.config
                .description
                .clone()
                .unwrap_or_else(|| self.config.command.join(" ")),
        )
    }

    async fn extract(
        &self,
        input: &PreprocessedInput,
        options: &ExtractionOptions,
        ctx: &PipelineContext,
    ) -> Result<OntologyIR> {
        let started = Instant::now();
        let request = build_request(&self.config.name, input, options, &ctx.filename);
        let request = serde_json::to_vec(&request)
            .map_err(|e| EngineError::Internal(format!("plugin request: {e}")))?;
        info!(
            strategy = %self.config.name,
            file = %ctx.filename,
            chunks = input.chunks.len(),
            request_bytes = request.len(),
            "plugin started"
        );
        let out = self.run(request).await?;
        let elapsed_ms = started.elapsed().as_millis() as u64;
        finish_response(&self.config.name, &out, input, options, elapsed_ms)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_and_paths() {
        assert!(valid_name("my_algo-2.1"));
        assert!(!valid_name("my algo"));
        assert!(!valid_name(""));
        assert!(looks_like_path("./x.py"));
        assert!(looks_like_path("plugins\\x.py"));
        assert!(!looks_like_path("grounded_v17"));
    }

    #[test]
    fn relative_program_resolves_against_the_config_folder() {
        let mut c = PluginStrategyConfig {
            name: "a".into(),
            command: vec!["./bin/algo".into(), "x.json".into()],
            timeout_secs: 1,
            description: None,
            env: BTreeMap::new(),
            cwd: None,
        };
        c.resolve_paths(Path::new("/etc/oa"));
        assert_eq!(c.command[0], "/etc/oa/./bin/algo");
        assert_eq!(c.command[1], "x.json");
        assert_eq!(c.cwd.as_deref(), Some(Path::new("/etc/oa")));
    }
}
