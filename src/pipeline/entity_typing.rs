//! Entity typing: put a given list of things (`{"entities":[{key, name, description}]}`,
//! a JSON array or JSON Lines of those objects) into the classes of a schema, as Meta
//! Ontology Lean's `bench/realdata/assign.py` (MOL-118, c0fdada9) did by hand.
//!
//! Each batch goes to the model with the schema's classes (name, parent, comment), its
//! properties (domain -> range) and its disjoint pairs. Answers are checked by rule: a
//! class the schema does not have, or two classes that are disjoint directly or through
//! their parents ([`find_disjoint_conflicts`]), sends that thing back to the model once,
//! in one repair request holding only the offending things. What is still wrong after
//! that is dropped and counted in `meta.entity_typing`.
//!
//! The result has one entity per (key, class) with `properties.key` and
//! `properties.name`, and every entity type declares `keys: ["key"]`, so Meta Ontology
//! Lean's property_graph reader makes one case per row.

use async_trait::async_trait;
use serde_json::{json, Value};
use std::collections::{BTreeMap, HashMap, HashSet};
use tracing::{info, warn};

use crate::error::{EngineError, Result};
use crate::ir::{Entity, EntityTypingStats, ExtractionMeta, Modality, OntologyIR, Provenance};
use crate::pipeline::validator::find_disjoint_conflicts;
use crate::pipeline::{ExtractionStrategy, PipelineContext};
use crate::preprocess::PreprocessedInput;
use crate::provider::CompletionRequest;
use crate::schema::{ExtractionOptions, OntologySchema, PropertyDef, SchemaMode};

/// Strategy name written to `meta.extraction_strategy` and each fact's lineage.
pub const STRATEGY: &str = "entity_typing";
/// Version of the prompts below; part of the result cache key.
pub const PROMPT_VERSION: &str = "entity-typing-v1";
/// Things per model request, as `assign.py` sends them.
pub const DEFAULT_BATCH_SIZE: usize = 45;

const SYSTEM_PROMPT: &str = "You type things into the classes of one ontology.\n\
For every thing, list every class of the ontology that applies to it, preferring the most specific class.\n\
Rules:\n\
- Use only class names exactly as the ontology lists them.\n\
- Use only what the thing's name and description state; never guess.\n\
- Never give one thing two classes that are disjoint, directly or through their parents.\n\
- An empty list is allowed when no class applies.\n\
Answer with JSON only: {\"things\":[{\"key\":\"<key>\",\"classes\":[\"<Class>\"]}]}, one item per thing, its key copied exactly.";

/// One thing to type, with where its name (or description) sits in the input file.
#[derive(Debug, Clone)]
pub struct Thing {
    pub key: String,
    pub name: String,
    pub description: String,
    /// Char span and text of the evidence in the input: the name, else the description.
    span: Option<(usize, usize)>,
}

impl Thing {
    fn evidence(&self) -> &str {
        if self.name.trim().is_empty() {
            &self.description
        } else {
            &self.name
        }
    }

    fn prompt_line(&self) -> String {
        json!({"key": self.key, "name": self.name, "description": self.description}).to_string()
    }
}

/// Reads the things of an entity list: MOL's `{"entities": [...]}`, a bare JSON array,
/// or JSON Lines, each object with `key` and optional `name` and `description`. A
/// repeated key keeps its first object.
pub fn parse_things(text: &str) -> Result<Vec<Thing>> {
    let t = text.trim_start_matches('\u{feff}').trim();
    let items: Vec<Value> = match serde_json::from_str::<Value>(t) {
        Ok(Value::Object(mut m)) if m.contains_key("entities") => match m.remove("entities") {
            Some(Value::Array(a)) => a,
            _ => return Err(bad("`entities` is not an array")),
        },
        Ok(Value::Array(a)) => a,
        Ok(v @ Value::Object(_)) => vec![v],
        Ok(_) => {
            return Err(bad(
                "expected an object with `entities`, an array or JSON Lines",
            ))
        }
        Err(_) => t
            .lines()
            .map(str::trim)
            .filter(|l| !l.is_empty())
            .enumerate()
            .map(|(i, l)| {
                serde_json::from_str(l)
                    .map_err(|e| bad(&format!("line {} is not JSON: {e}", i + 1)))
            })
            .collect::<Result<_>>()?,
    };
    let mut seen = HashSet::new();
    let mut things = Vec::with_capacity(items.len());
    for (i, v) in items.iter().enumerate() {
        let text_of = |k: &str| match v.get(k) {
            Some(Value::String(s)) => s.trim().to_string(),
            Some(Value::Number(n)) => n.to_string(),
            _ => String::new(),
        };
        let key = text_of("key");
        if key.is_empty() {
            return Err(bad(&format!("entity {} has no `key`", i + 1)));
        }
        if !seen.insert(key.clone()) {
            warn!(key = %key, "entity typing: repeated key skipped");
            continue;
        }
        things.push(Thing {
            key,
            name: text_of("name"),
            description: text_of("description"),
            span: None,
        });
    }
    locate(text, &mut things);
    Ok(things)
}

fn bad(msg: &str) -> EngineError {
    EngineError::BadRequest(format!("entity list: {msg}"))
}

/// Finds each thing's evidence in the file, in file order: its JSON string after its key.
/// A name written with escapes the encoder would not use gets no span.
fn locate(text: &str, things: &mut [Thing]) {
    let mut byte = 0;
    let mut chars = 0;
    for th in things.iter_mut() {
        let Ok(key) = serde_json::to_string(&th.key) else {
            continue;
        };
        let Some(k) = text[byte..].find(&key) else {
            continue;
        };
        let ev = th.evidence().to_string();
        if ev.is_empty() {
            continue;
        }
        let Ok(quoted) = serde_json::to_string(&ev) else {
            continue;
        };
        let from = byte + k + key.len();
        let Some(at) = text[from..].find(&quoted[1..quoted.len() - 1]) else {
            continue;
        };
        let start_byte = from + at;
        chars += text[byte..start_byte].chars().count();
        byte = start_byte;
        let len = ev.chars().count();
        // Only a span whose text is the evidence itself (no escapes in between).
        if text[start_byte..].starts_with(&ev) {
            th.span = Some((chars, chars + len));
        }
    }
}

/// Class names the model may answer with, resolved to the schema's names: exact first,
/// then the name, label or a synonym compared without case, spaces or punctuation.
struct Classes<'a> {
    schema: &'a OntologySchema,
    exact: HashSet<&'a str>,
    loose: HashMap<String, Option<&'a str>>,
}

fn loose_key(s: &str) -> String {
    s.chars()
        .filter(|c| c.is_alphanumeric())
        .flat_map(char::to_lowercase)
        .collect()
}

impl<'a> Classes<'a> {
    fn new(schema: &'a OntologySchema) -> Self {
        let mut loose: HashMap<String, Option<&'a str>> = HashMap::new();
        for et in &schema.entity_types {
            let names = std::iter::once(&et.name)
                .chain(et.label.iter())
                .chain(et.synonyms.iter());
            for n in names {
                let k = loose_key(n);
                if k.is_empty() {
                    continue;
                }
                // Two classes under one loose name: neither is picked.
                loose
                    .entry(k)
                    .and_modify(|v| {
                        if *v != Some(et.name.as_str()) {
                            *v = None
                        }
                    })
                    .or_insert(Some(et.name.as_str()));
            }
        }
        Self {
            schema,
            exact: schema
                .entity_types
                .iter()
                .map(|e| e.name.as_str())
                .collect(),
            loose,
        }
    }

    fn resolve(&self, name: &str) -> Option<&'a str> {
        let n = name.trim();
        if let Some(e) = self.exact.get(n) {
            return Some(e);
        }
        self.loose.get(&loose_key(n)).copied().flatten()
    }

    /// The answer's classes resolved and deduplicated, or the problem to send back.
    fn check(&self, key: &str, answer: &[String]) -> std::result::Result<Vec<&'a str>, String> {
        let mut problems = Vec::new();
        let mut out: Vec<&'a str> = Vec::new();
        for a in answer {
            match self.resolve(a) {
                Some(c) if !out.contains(&c) => out.push(c),
                Some(_) => {}
                None => problems.push(format!("'{a}' is not a class of the ontology")),
            }
        }
        if out.len() > 1 {
            let ents: Vec<Entity> = out
                .iter()
                .enumerate()
                .map(|(i, c)| probe(i, c, key))
                .collect();
            for c in find_disjoint_conflicts(self.schema, &ents) {
                let ty = ents
                    .iter()
                    .find(|e| e.id == c.entity_id)
                    .map_or("", |e| e.entity_type.as_str());
                problems.push(format!(
                    "'{}' and '{ty}' are disjoint, so no thing is both",
                    c.conflicts_with_type
                ));
            }
        }
        if problems.is_empty() {
            Ok(out)
        } else {
            Err(problems.join("; "))
        }
    }
}

/// A stand-in entity of class `ty` for the disjointness check: all of one thing's
/// stand-ins share its key as their name, so they are compared with each other only.
fn probe(i: usize, ty: &str, key: &str) -> Entity {
    Entity {
        typed_by_source: false,
        id: format!("c{i}"),
        entity_type: ty.to_string(),
        properties: BTreeMap::from([("name".to_string(), Value::String(key.to_string()))]),
        aliases: Vec::new(),
        provenance: Vec::new(),
        confidence: None,
        lineage: None,
        status: None,
        retracted_reason: None,
    }
}

/// The ontology part of the prompt: classes with parent and comment, properties with
/// domain and range, and disjoint pairs.
fn ontology_prompt(schema: &OntologySchema) -> String {
    let mut s = String::from("Classes (name, parent: comment):\n");
    for et in &schema.entity_types {
        s.push_str("- ");
        s.push_str(&et.name);
        if let Some(p) = &et.subclass_of {
            s.push_str(" (parent: ");
            s.push_str(p);
            s.push(')');
        }
        if let Some(d) = et.description.as_deref().filter(|d| !d.trim().is_empty()) {
            s.push_str(": ");
            s.push_str(&d.split_whitespace().collect::<Vec<_>>().join(" "));
        }
        s.push('\n');
    }
    if !schema.relation_types.is_empty() {
        s.push_str("\nProperties (name: domain -> range):\n");
        for r in &schema.relation_types {
            s.push_str(&format!("- {}: {} -> {}\n", r.name, r.source, r.target));
        }
    }
    let mut pairs: Vec<(&str, &str)> = Vec::new();
    for et in &schema.entity_types {
        for d in &et.disjoint_with {
            let p = if et.name.as_str() <= d.as_str() {
                (et.name.as_str(), d.as_str())
            } else {
                (d.as_str(), et.name.as_str())
            };
            if !pairs.contains(&p) {
                pairs.push(p);
            }
        }
    }
    if !pairs.is_empty() {
        s.push_str("\nDisjoint classes (no thing is both, nor any of their subclasses):\n");
        for (a, b) in pairs {
            s.push_str(&format!("- {a} / {b}\n"));
        }
    }
    s
}

/// The `{key: classes}` of a reply; keys the reply leaves out are not in the map.
fn parse_reply(content: &str) -> HashMap<String, Vec<String>> {
    let body = match (content.find(['{', '[']), content.rfind(['}', ']'])) {
        (Some(a), Some(b)) if b > a => &content[a..=b],
        _ => "",
    };
    let v: Value = serde_json::from_str(body).unwrap_or(Value::Null);
    let items = match &v {
        Value::Object(m) => m
            .get("things")
            .or_else(|| m.get("entities"))
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default(),
        Value::Array(a) => a.clone(),
        _ => Vec::new(),
    };
    let mut out = HashMap::new();
    for it in items {
        let Some(key) = it.get("key").and_then(|k| match k {
            Value::String(s) => Some(s.trim().to_string()),
            Value::Number(n) => Some(n.to_string()),
            _ => None,
        }) else {
            continue;
        };
        let classes = it
            .get("classes")
            .or_else(|| it.get("types"))
            .and_then(Value::as_array)
            .map(|a| {
                a.iter()
                    .filter_map(Value::as_str)
                    .map(str::to_string)
                    .collect()
            })
            .unwrap_or_default();
        out.entry(key).or_insert(classes);
    }
    out
}

/// Token and call counts of the model requests of one run.
#[derive(Default)]
struct Usage {
    calls: u64,
    /// Replies cut off at the output token limit.
    cut_off: u64,
    tokens_in: u64,
    tokens_out: u64,
    model: Option<String>,
}

async fn ask(
    ctx: &PipelineContext,
    model: &str,
    user_prompt: String,
    usage: &tokio::sync::Mutex<Usage>,
) -> Result<HashMap<String, Vec<String>>> {
    let _permit = ctx
        .ai_semaphore
        .acquire()
        .await
        .map_err(|e| EngineError::Internal(format!("model semaphore closed: {e}")))?;
    let resp = ctx
        .provider
        .complete(CompletionRequest {
            modality: Modality::Text,
            system_prompt: SYSTEM_PROMPT.to_string(),
            user_prompt,
            images: Vec::new(),
            audio: None,
            json_schema: None,
            model_override: Some(model.to_string()),
            temperature: Some(0.0),
            max_tokens: Some(ctx.provider.max_output_tokens()),
        })
        .await?;
    let mut u = usage.lock().await;
    u.calls += 1;
    u.tokens_in += resp.prompt_tokens;
    u.tokens_out += resp.completion_tokens;
    u.model.get_or_insert(resp.model_used.clone());
    if resp.truncated {
        u.cut_off += 1;
        warn!(model = %resp.model_used, "entity typing: reply cut off at the output token limit; unanswered things count as empty");
    }
    Ok(parse_reply(&resp.content))
}

/// What [`type_things`] found: the classes of each typed thing (by its index in the
/// list, in list order), the run's counts, and the model usage.
struct Typed {
    rows: Vec<(usize, Vec<String>)>,
    stats: EntityTypingStats,
    usage: Usage,
}

/// Types `things` into `schema`'s classes with `ctx.provider`, one request per
/// `batch_size` things plus at most one repair round.
async fn type_things(
    things: &[Thing],
    schema: &OntologySchema,
    model: &str,
    batch_size: usize,
    ctx: &PipelineContext,
) -> Result<Typed> {
    let batch_size = if batch_size == 0 {
        DEFAULT_BATCH_SIZE
    } else {
        batch_size
    };
    let classes = Classes::new(schema);
    let onto = ontology_prompt(schema);
    let usage = tokio::sync::Mutex::new(Usage::default());
    let batches = things.chunks(batch_size).map(|b| {
        let lines: Vec<String> = b.iter().map(Thing::prompt_line).collect();
        let prompt = format!(
            "{onto}\nThings (one JSON object per line):\n{}\n",
            lines.join("\n")
        );
        ask(ctx, model, prompt, &usage)
    });
    let mut answers: HashMap<String, Vec<String>> = HashMap::new();
    for reply in futures::future::try_join_all(batches).await? {
        for (k, v) in reply {
            answers.entry(k).or_insert(v);
        }
    }
    let mut stats = EntityTypingStats {
        sent: things.len(),
        batch_size,
        ..Default::default()
    };
    let mut typed: Vec<(usize, Vec<String>)> = Vec::new();
    let mut wrong: Vec<(usize, String)> = Vec::new();
    for (i, th) in things.iter().enumerate() {
        let answer = answers.remove(&th.key).unwrap_or_default();
        match classes.check(&th.key, &answer) {
            Ok(c) => typed.push((i, c.into_iter().map(str::to_string).collect())),
            Err(problem) => wrong.push((i, problem)),
        }
    }
    stats.sent_back = wrong.len();
    if !wrong.is_empty() {
        info!(
            things = wrong.len(),
            "entity typing: answers sent back once for repair"
        );
        let lines: Vec<String> = wrong
            .iter()
            .map(|(i, p)| {
                let th = &things[*i];
                json!({"key": th.key, "name": th.name, "description": th.description, "problem": p})
                    .to_string()
            })
            .collect();
        let prompt = format!(
            "{onto}\nYour previous answer for these things broke the rules; each line states the problem. \
             Answer again for these things only (one JSON object per line):\n{}\n",
            lines.join("\n")
        );
        let mut repaired = ask(ctx, model, prompt, &usage).await?;
        for (i, problem) in wrong {
            let th = &things[i];
            let answer = repaired.remove(&th.key).unwrap_or_default();
            match classes.check(&th.key, &answer) {
                Ok(c) => typed.push((i, c.into_iter().map(str::to_string).collect())),
                Err(still) => {
                    warn!(key = %th.key, first = %problem, repair = %still, "entity typing: answer still wrong after repair; dropped");
                    stats.dropped += 1;
                }
            }
        }
    }
    typed.sort_by_key(|(i, _)| *i);
    stats.empty = typed.iter().filter(|(_, c)| c.is_empty()).count();
    typed.retain(|(_, c)| !c.is_empty());
    stats.typed = typed.len();
    let usage = usage.into_inner();
    stats.model = usage.model.clone().unwrap_or_else(|| model.to_string());
    Ok(Typed {
        rows: typed,
        stats,
        usage,
    })
}

/// The schema written with the result: every class keyed by `key`, with `key` and
/// `name` declared, so each row is one case for Meta Ontology Lean.
fn output_schema(schema: &OntologySchema) -> OntologySchema {
    let mut s = schema.clone();
    let text = |required| PropertyDef {
        prop_type: "string".to_string(),
        required,
        description: None,
        enum_values: None,
        unit: None,
        aliases: Vec::new(),
    };
    for et in &mut s.entity_types {
        et.keys = vec!["key".to_string()];
        et.properties.insert("key".to_string(), text(true));
        et.properties
            .entry("name".to_string())
            .or_insert_with(|| text(false));
        et.implied_name = false;
    }
    s
}

/// The entity list as one part holding its text unread, for [`EntityTypingStrategy`].
pub fn raw_part(data: &[u8]) -> Result<crate::preprocess::LocatedInput> {
    let text = std::str::from_utf8(data)
        .map_err(|e| bad(&format!("not UTF-8 text: {e}")))?
        .to_string();
    let input = PreprocessedInput {
        columns: None,
        table_name: None,
        modality: Modality::Text,
        detected_mime: "application/json".to_string(),
        duration_ms: None,
        chunks: vec![crate::preprocess::MultimodalChunk {
            chunk_id: 0,
            modality: Modality::Text,
            text: Some(text),
            images: Vec::new(),
            audio: None,
            provenance: Provenance::empty(Modality::Text),
        }],
    };
    Ok(crate::preprocess::LocatedInput::new(input, None))
}

/// The entity-typing path as a strategy: the engine hands it the entity list's text
/// unread, as one chunk.
pub struct EntityTypingStrategy;

#[async_trait]
impl ExtractionStrategy for EntityTypingStrategy {
    fn name(&self) -> &str {
        STRATEGY
    }

    fn describe(&self) -> Option<String> {
        Some(
            "Types a given entity list into the schema's classes (one row per key and class)"
                .into(),
        )
    }

    async fn extract(
        &self,
        input: &PreprocessedInput,
        options: &ExtractionOptions,
        ctx: &PipelineContext,
    ) -> Result<OntologyIR> {
        let schema = options.ontology_schema.as_ref().ok_or_else(|| {
            EngineError::BadRequest(
                "entity_typing needs ontology_schema: the classes to type into".into(),
            )
        })?;
        let text = input
            .chunks
            .first()
            .and_then(|c| c.text.as_deref())
            .unwrap_or_default();
        let things = parse_things(text)?;
        let model = options
            .provider
            .as_ref()
            .and_then(|p| p.model.clone())
            .unwrap_or_else(|| ctx.provider.default_model_for(Modality::Text));
        let batch_size = options
            .entity_typing
            .as_ref()
            .and_then(|t| t.batch_size)
            .unwrap_or(DEFAULT_BATCH_SIZE);
        let Typed {
            rows: typed,
            stats,
            usage,
        } = type_things(&things, schema, &model, batch_size, ctx).await?;
        info!(
            file = %ctx.filename,
            sent = stats.sent,
            typed = stats.typed,
            empty = stats.empty,
            sent_back = stats.sent_back,
            dropped = stats.dropped,
            model = %stats.model,
            batch_size = stats.batch_size,
            calls = usage.calls,
            "entity typing finished"
        );
        let mut entities = Vec::new();
        for (i, classes) in typed {
            let th = &things[i];
            let ev = th.evidence();
            let prov = Provenance {
                char_start: th.span.map(|s| s.0),
                char_end: th.span.map(|s| s.1),
                evidence: (!ev.is_empty()).then(|| ev.to_string()),
                verified: th.span.map(|_| true),
                ..Provenance::empty(Modality::Text)
            };
            for c in classes {
                let mut props =
                    BTreeMap::from([("key".to_string(), Value::String(th.key.clone()))]);
                if !th.name.is_empty() {
                    props.insert("name".to_string(), Value::String(th.name.clone()));
                }
                entities.push(Entity {
                    typed_by_source: false,
                    id: format!("ent_{}", entities.len() + 1),
                    entity_type: c,
                    properties: props,
                    aliases: Vec::new(),
                    provenance: vec![prov.clone()],
                    confidence: None,
                    lineage: None,
                    status: None,
                    retracted_reason: None,
                });
            }
        }
        let mut warnings = Vec::new();
        if stats.dropped > 0 {
            warnings.push(format!(
                "entity typing: {} of {} things dropped: their answer named an unknown class or two disjoint classes, also after one repair",
                stats.dropped, stats.sent
            ));
        }
        if usage.cut_off > 0 {
            warnings.push(format!(
                "entity typing: {} model repl{} hit the output token limit; things missing from a cut-off reply count as empty (try a smaller --batch-size)",
                usage.cut_off,
                if usage.cut_off == 1 { "y" } else { "ies" }
            ));
        }
        Ok(OntologyIR {
            meta: ExtractionMeta {
                input_modality: Modality::Text,
                // Only the schema's classes are kept: strict by construction.
                schema_mode: SchemaMode::Strict,
                extraction_strategy: STRATEGY.to_string(),
                cache_hit: false,
                provider: ctx.provider.name().to_string(),
                model_used: stats.model.clone(),
                elapsed_ms: 0,
                cost_usd: None,
                tokens_in: Some(usage.tokens_in),
                tokens_out: Some(usage.tokens_out),
                ai_calls: Some(usage.calls),
                route: None,
                warnings,
                partial: usage.cut_off > 0,
                source_blake3: None,
                source_tags: Default::default(),
                verifier: None,
                schema_derived_from: None,
                schema_not_exported: None,
                schema_contradictions: Vec::new(),
                property_rule_added: Vec::new(),
                source_encoding: None,
                source_encoding_method: None,
                entity_typing: Some(stats),
            },
            schema: output_schema(schema),
            entities,
            relations: Vec::new(),
            proposed_extensions: Default::default(),
            source: crate::ir::SourceMetadata {
                title: options
                    .source_title
                    .clone()
                    .unwrap_or_else(|| ctx.filename.clone()),
                kind: "structured".to_string(),
                ..Default::default()
            },
            passages: Vec::new(),
            glossary: Vec::new(),
            held: Vec::new(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_all_three_list_shapes() {
        let mol =
            r#"{"entities":[{"key":"a","name":"Ann","description":"x"},{"key":"b","name":"Bo"}]}"#;
        let arr = r#"[{"key":"a","name":"Ann","description":"x"},{"key":"b","name":"Bo"}]"#;
        let jsonl = "{\"key\":\"a\",\"name\":\"Ann\",\"description\":\"x\"}\n{\"key\":\"b\",\"name\":\"Bo\"}\n";
        for text in [mol, arr, jsonl] {
            let t = parse_things(text).unwrap();
            assert_eq!(t.len(), 2);
            assert_eq!((t[0].key.as_str(), t[0].name.as_str()), ("a", "Ann"));
            let (s, e) = t[1].span.unwrap();
            let got: String = text.chars().skip(s).take(e - s).collect();
            assert_eq!(got, "Bo");
        }
        assert!(parse_things(r#"[{"name":"no key"}]"#).is_err());
    }

    #[test]
    fn reply_reads_fenced_json() {
        let r =
            parse_reply("```json\n{\"things\":[{\"key\":\"a\",\"classes\":[\"Person\"]}]}\n```");
        assert_eq!(r["a"], vec!["Person".to_string()]);
    }
}
