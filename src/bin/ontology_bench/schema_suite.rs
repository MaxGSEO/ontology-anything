//! Schema robustness suite (`ontology_bench --schema-robustness`).
//!
//! The public benchmark scores one schema. Users bring their own, so this suite asks a
//! different question: does the score hold when the same facts are requested in other
//! words? One fixed set of public benchmark documents is extracted under several schemas
//! that differ only in how they are written (renamed types, Korean labels, YAML and
//! snake_case, no descriptions, extra distractor types, relations in the opposite
//! direction). Each output is mapped back to the benchmark labels and scored against the
//! same human gold, so any gap between rows comes from the schema's wording alone.
//!
//! Every variant runs the schema-driven path, the one the default strategy takes for any
//! schema that is not the benchmark's own. The benchmark-tuned regime on its own schema is
//! shown as a reference row. Real responses are recorded once (`--live`) into
//! `datasets/schema-robustness/cassettes` and replayed offline after that; `--check` fails
//! on a cassette miss, an extraction error, an output that breaks its own schema, a
//! score that drifts from `docs/schema-robustness.json`, or a spread above the limits.

use async_trait::async_trait;
use futures::stream::{self, StreamExt};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use ontology_engine::api::OntologyEngine;
use ontology_engine::bench::accuracy::{score, DocOutput, OutEntity, OutRelation, Prf};
use ontology_engine::bench::gold::{GoldDoc, LoadedSplit, SplitPurpose};
use ontology_engine::config::EngineConfig;
use ontology_engine::error::Result as EngineResult;
use ontology_engine::ir::OntologyIR;
use ontology_engine::pipeline::{schema_driven, ExtractionStrategy, PipelineContext};
use ontology_engine::preprocess::PreprocessedInput;
use ontology_engine::provider::cassette::{CassetteMode, CassetteProvider};
use ontology_engine::provider::openrouter::OpenRouterProvider;
use ontology_engine::provider::ModelProvider;
use ontology_engine::schema::{
    ExtractionOptions, OntologySchema, OutputFormat, ProviderOptions, SchemaMode,
};

const DEFAULT_MANIFEST: &str = "datasets/schema-robustness/manifest.json";
const RESULTS_PATH: &str = "docs/schema-robustness.json";
/// Documents extracted at once per variant (the engine admits 8 requests at a time).
/// Documents recorded at once with `--live`: enough that one slow call does not stall the run.
const LIVE_PARALLEL_DOCS: usize = 12;
/// Per-call timeout while recording; a timed-out call is retried by the provider.
const LIVE_TIMEOUT_SECS: u64 = 60;
const PARALLEL_DOCS: usize = 6;
/// Largest allowed gap between the best and the worst variant, in F1 points.
const MAX_ENTITY_SPREAD: f64 = 0.05;
const MAX_RELATION_SPREAD: f64 = 0.10;
/// Every variant must keep at least this share of the `canonical` variant's F1.
const MIN_SHARE_OF_CANONICAL: f64 = 0.90;
/// Absolute quality floors so relative ratios cannot pass by degrading `canonical`.
const MIN_CANONICAL_ENTITY_F1: f64 = 0.72;
const MIN_CANONICAL_RELATION_F1: f64 = 0.28;
const MIN_VARIANT_ENTITY_F1: f64 = 0.70;
const MIN_VARIANT_RELATION_F1: f64 = 0.25;
const PROBE: &str = "schema_driven";

pub fn is_invocation(args: &[String]) -> bool {
    args.iter().any(|a| a == "--schema-robustness")
}

#[derive(Debug, Clone)]
struct Args {
    manifest: PathBuf,
    live: bool,
    budget_usd: f64,
    check: bool,
    write: bool,
    repro_check: bool,
}

fn parse(raw: &[String]) -> Args {
    let mut a = Args {
        manifest: PathBuf::from(DEFAULT_MANIFEST),
        live: false,
        budget_usd: 2.0,
        check: false,
        write: false,
        repro_check: false,
    };
    let mut it = raw.iter();
    while let Some(f) = it.next() {
        match f.as_str() {
            "--schema-robustness" => {}
            "--manifest" => {
                a.manifest =
                    PathBuf::from(it.next().map(String::as_str).unwrap_or(DEFAULT_MANIFEST))
            }
            "--live" => a.live = true,
            "--budget-usd" => {
                a.budget_usd = it
                    .next()
                    .and_then(|v| v.parse().ok())
                    .unwrap_or(a.budget_usd)
            }
            "--check" => a.check = true,
            "--write-results" => a.write = true,
            "--repro-check" => a.repro_check = true,
            "-h" | "--help" => {
                println!(
                    "Usage: ontology_bench --schema-robustness [--check] [--write-results] [--live --budget-usd N] [--manifest PATH]\n\
                     \t--check           fail on cassette misses, errors, schema breaks, drift from {RESULTS_PATH} or a spread above the limits\n\
                     \t--write-results   store this run in {RESULTS_PATH}\n\
                     \t--live            record missing responses from OpenRouter (needs OPENROUTER_API_KEY)"
                );
                std::process::exit(0);
            }
            other => die(&format!("unknown --schema-robustness argument: {other}")),
        }
    }
    a
}

fn die(msg: &str) -> ! {
    eprintln!("error: {msg}");
    std::process::exit(2);
}

#[derive(Debug, Deserialize)]
struct Manifest {
    gold: String,
    split: String,
    docs_per_source: usize,
    model: String,
    reference: ReferenceSpec,
    cassettes: String,
    variants: Vec<Variant>,
}

#[derive(Debug, Deserialize)]
struct ReferenceSpec {
    id: String,
    cassettes: String,
    strategy: String,
}

#[derive(Debug, Deserialize)]
struct Variant {
    id: String,
    schema: String,
    rewrite: String,
    /// Variant entity type -> benchmark entity type. Unlisted types are not scored.
    entity_map: BTreeMap<String, String>,
    /// Variant relation type -> benchmark relation type (and whether it points the other way).
    relation_map: BTreeMap<String, RelTarget>,
}

#[derive(Debug, Deserialize)]
struct RelTarget {
    to: String,
    #[serde(default)]
    inverse: bool,
}

/// Runs only the schema-driven path, so the benchmark schema itself (the `canonical`
/// variant) is measured on the same code every other schema takes.
struct SchemaDrivenProbe;

#[async_trait]
impl ExtractionStrategy for SchemaDrivenProbe {
    fn name(&self) -> &str {
        PROBE
    }

    async fn extract(
        &self,
        input: &PreprocessedInput,
        options: &ExtractionOptions,
        ctx: &PipelineContext,
    ) -> EngineResult<OntologyIR> {
        schema_driven::extract(input, options, ctx, PROBE).await
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub struct Row {
    pub id: String,
    pub rewrite: String,
    pub path: String,
    pub entities: Prf,
    pub relations: Prf,
    pub output_facts: usize,
    pub unsupported: usize,
    pub ufr: f64,
    /// Output facts whose type, or relation endpoints, are not in the requested schema.
    pub schema_violations: usize,
    pub ai_calls: u64,
    pub cost_usd: f64,
    #[serde(skip)]
    pub cassette_misses: usize,
    #[serde(skip)]
    pub errors: Vec<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub struct Spread {
    pub mean: f64,
    pub min: f64,
    pub max: f64,
    pub spread: f64,
    pub worst_share_of_canonical: f64,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub struct Report {
    pub dataset: String,
    pub split: String,
    pub docs: Vec<String>,
    pub gold_entities: usize,
    pub gold_relations: usize,
    pub model: String,
    pub reference: Row,
    pub variants: Vec<Row>,
    pub entity_f1: Spread,
    pub relation_f1: Spread,
}

fn round6(v: f64) -> f64 {
    (v * 1e6).round() / 1e6
}

fn round_prf(p: Prf) -> Prf {
    Prf {
        precision: round6(p.precision),
        recall: round6(p.recall),
        f1: round6(p.f1),
        ..p
    }
}

fn load_schema(path: &Path) -> OntologySchema {
    let raw = std::fs::read_to_string(path)
        .unwrap_or_else(|e| die(&format!("read schema {}: {e}", path.display())));
    let yaml = matches!(
        path.extension().and_then(|e| e.to_str()),
        Some("yaml" | "yml")
    );
    let s: OntologySchema = if yaml {
        serde_yaml::from_str(&raw).unwrap_or_else(|e| die(&format!("{}: {e}", path.display())))
    } else {
        serde_json::from_str(&raw).unwrap_or_else(|e| die(&format!("{}: {e}", path.display())))
    };
    s.validate()
        .unwrap_or_else(|e| die(&format!("{}: {e}", path.display())));
    s
}

/// The first `per_source` documents of each source, in file order.
fn pick_docs(split: &LoadedSplit, per_source: usize) -> Vec<GoldDoc> {
    let mut taken: HashMap<&str, usize> = HashMap::new();
    split
        .split
        .docs
        .iter()
        .filter(|d| {
            let n = taken.entry(d.category.as_str()).or_default();
            *n += 1;
            *n <= per_source
        })
        .cloned()
        .collect()
}

/// Counts output facts that break the requested schema: unknown entity types, unknown
/// relation types, or relation endpoints of the wrong types.
fn schema_violations(v: &Value, schema: &OntologySchema) -> usize {
    let types: BTreeSet<&str> = schema
        .entity_types
        .iter()
        .map(|e| e.name.as_str())
        .collect();
    let rels: HashMap<&str, (&str, &str)> = schema
        .relation_types
        .iter()
        .map(|r| (r.name.as_str(), (r.source.as_str(), r.target.as_str())))
        .collect();
    let mut type_of: HashMap<&str, &str> = HashMap::new();
    let mut bad = 0;
    for e in v["entities"].as_array().into_iter().flatten() {
        let ty = e["type"].as_str().unwrap_or_default();
        if !types.contains(ty) {
            bad += 1;
        }
        if let Some(id) = e["id"].as_str() {
            type_of.insert(id, ty);
        }
    }
    for r in v["relations"].as_array().into_iter().flatten() {
        let ok = rels
            .get(r["type"].as_str().unwrap_or_default())
            .map(|(s, t)| {
                type_of.get(r["source_id"].as_str().unwrap_or_default()) == Some(s)
                    && type_of.get(r["target_id"].as_str().unwrap_or_default()) == Some(t)
            })
            .unwrap_or(false);
        if !ok {
            bad += 1;
        }
    }
    bad
}

/// Turns a variant's output into benchmark labels: entity types through `entity_map`,
/// relation types through `relation_map` (flipping inverse relations). Facts of types the
/// benchmark does not ask for (distractor types) are left out of the score.
fn to_benchmark_labels(
    id: &str,
    v: &Value,
    entity_map: &BTreeMap<String, String>,
    relation_map: &BTreeMap<String, RelTarget>,
) -> DocOutput {
    let mut by_id: HashMap<&str, OutEntity> = HashMap::new();
    let mut entities = Vec::new();
    for e in v["entities"].as_array().into_iter().flatten() {
        let Some(ty) = entity_map.get(e["type"].as_str().unwrap_or_default()) else {
            continue;
        };
        let oe = OutEntity {
            ty: ty.clone(),
            name: e["properties"]["name"]
                .as_str()
                .map(str::to_string)
                .unwrap_or_else(|| e["id"].as_str().unwrap_or_default().to_string()),
            aliases: e["aliases"]
                .as_array()
                .into_iter()
                .flatten()
                .filter_map(|a| a.as_str().map(str::to_string))
                .collect(),
            confidence: e["confidence"].as_f64().map(|c| c as f32),
        };
        if let Some(i) = e["id"].as_str() {
            by_id.insert(i, oe.clone());
        }
        entities.push(oe);
    }
    let relations = v["relations"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|r| {
            let target = relation_map.get(r["type"].as_str()?)?;
            let mut s = by_id.get(r["source_id"].as_str()?)?.clone();
            let mut t = by_id.get(r["target_id"].as_str()?)?.clone();
            if target.inverse {
                std::mem::swap(&mut s, &mut t);
            }
            Some(OutRelation {
                ty: target.to.clone(),
                source: s,
                target: t,
                confidence: r["confidence"].as_f64().map(|c| c as f32),
            })
        })
        .collect();
    DocOutput {
        doc_id: id.to_string(),
        entities,
        relations,
    }
}

struct Run {
    raw: Vec<(String, Result<Value, String>)>,
    ai_calls: u64,
    cost_usd: f64,
    misses: usize,
}

async fn run_docs(
    split: &LoadedSplit,
    docs: &[GoldDoc],
    cassettes: &Path,
    mode: CassetteMode,
    opts: ExtractionOptions,
    label: &str,
) -> Run {
    let mut cfg = EngineConfig::default();
    cfg.cache.max_entries = 0;
    let live = matches!(mode, CassetteMode::Record { .. });
    // A stalled live call is retried sooner than it would finish; replay never waits.
    cfg.provider.openrouter.timeout_secs = if live { LIVE_TIMEOUT_SECS } else { 180 };
    let inner: Arc<dyn ModelProvider> = Arc::new(
        OpenRouterProvider::new(cfg.provider.openrouter.clone())
            .unwrap_or_else(|e| die(&e.to_string())),
    );
    let provider =
        Arc::new(CassetteProvider::new(cassettes, mode, inner).with_simulated_latency(false));
    let engine = Arc::new(OntologyEngine::new(cfg).unwrap_or_else(|e| die(&e.to_string())));
    engine.register_provider(provider.clone(), true);
    engine.register_strategy(Arc::new(SchemaDrivenProbe));

    let started = Instant::now();
    let raw: Vec<(String, Result<Value, String>)> = stream::iter(docs.iter())
        .map(|d| {
            let engine = engine.clone();
            let opts = opts.clone();
            async move {
                let bytes = std::fs::read(split.doc_path(d))
                    .unwrap_or_else(|e| die(&format!("read {}: {e}", d.id)));
                let name = Path::new(&d.file)
                    .file_name()
                    .and_then(|s| s.to_str())
                    .unwrap_or("doc")
                    .to_string();
                let res = engine
                    .extract_sync_json(&bytes, name, Some(d.content_type.clone()), opts)
                    .await
                    .map_err(|e| e.to_string())
                    .and_then(|b| serde_json::from_slice::<Value>(&b).map_err(|e| e.to_string()));
                if let Err(e) = &res {
                    eprintln!(
                        "  [{label}] {}: ERROR {}",
                        d.id,
                        e.lines().next().unwrap_or("")
                    );
                }
                (d.id.clone(), res)
            }
        })
        .buffered(if live {
            LIVE_PARALLEL_DOCS
        } else {
            PARALLEL_DOCS
        })
        .collect()
        .await;
    let usage = provider.take_usage();
    eprintln!(
        "  [{label}] {} docs in {:.1}s, {} calls, ${:.4}{}",
        docs.len(),
        started.elapsed().as_secs_f64(),
        usage.calls,
        usage.cost_usd,
        if usage.misses.is_empty() {
            String::new()
        } else {
            format!(", {} cassette misses", usage.misses.len())
        }
    );
    Run {
        raw,
        ai_calls: usage.calls,
        cost_usd: usage.cost_usd,
        misses: usage.misses.len(),
    }
}

/// Scores entities on every document and relations on the sources that annotate them.
fn score_row(
    split: &LoadedSplit,
    docs: &[GoldDoc],
    rel_sources: &BTreeSet<String>,
    outs: &[DocOutput],
) -> (Prf, Prf, usize, usize, f64) {
    let refs: Vec<String> = docs
        .iter()
        .map(|d| {
            split
                .reference_text(d)
                .unwrap_or_else(|e| die(&format!("reference {}: {e}", d.id)))
        })
        .collect();
    let all = score(docs, &refs, outs);
    let (rd, rr): (Vec<GoldDoc>, Vec<String>) = docs
        .iter()
        .zip(refs.iter())
        .filter(|(d, _)| rel_sources.contains(&d.category))
        .map(|(d, r)| (d.clone(), r.clone()))
        .unzip();
    let rel = score(&rd, &rr, outs);
    (
        round_prf(all.entities),
        round_prf(rel.relations),
        all.output_facts,
        all.unsupported,
        round6(all.ufr),
    )
}

fn spread(rows: &[Row], f: impl Fn(&Row) -> f64) -> Spread {
    let v: Vec<f64> = rows.iter().map(&f).collect();
    let min = v.iter().cloned().fold(f64::INFINITY, f64::min);
    let max = v.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let canon = rows
        .iter()
        .find(|r| r.id == "canonical")
        .map(&f)
        .unwrap_or(max);
    Spread {
        mean: round6(v.iter().sum::<f64>() / v.len().max(1) as f64),
        min: round6(min),
        max: round6(max),
        spread: round6(max - min),
        worst_share_of_canonical: round6(if canon > 0.0 { min / canon } else { 0.0 }),
    }
}

pub async fn run(raw: &[String]) {
    let a = parse(raw);
    if std::env::var_os("RUST_LOG").is_some() {
        let _ = tracing_subscriber::fmt()
            .with_env_filter(tracing_subscriber::EnvFilter::from_default_env())
            .with_writer(std::io::stderr)
            .with_ansi(false)
            .try_init();
    }
    let base = a.manifest.parent().unwrap_or(Path::new(".")).to_path_buf();
    let m: Manifest = serde_json::from_str(
        &std::fs::read_to_string(&a.manifest)
            .unwrap_or_else(|e| die(&format!("read {}: {e}", a.manifest.display()))),
    )
    .unwrap_or_else(|e| die(&format!("{}: {e}", a.manifest.display())));
    let split = LoadedSplit::load(&base.join(&m.gold), &m.split, SplitPurpose::Verdict)
        .unwrap_or_else(|e| die(&e.to_string()));
    let docs = pick_docs(&split, m.docs_per_source);
    let rel_sources: BTreeSet<String> = split
        .split
        .docs
        .iter()
        .filter(|d| !d.relations.is_empty())
        .map(|d| d.category.clone())
        .collect();
    let gold_entities = docs.iter().map(|d| d.entities.len()).sum();
    let gold_relations = docs
        .iter()
        .filter(|d| rel_sources.contains(&d.category))
        .map(|d| d.relations.len())
        .sum();
    println!(
        "=== Schema robustness: {} docs ({} per source) from {} / {} split, {} gold entities, {} gold relations ===",
        docs.len(),
        m.docs_per_source,
        split.manifest.dataset_name,
        m.split,
        gold_entities,
        gold_relations
    );

    let mode = if a.live {
        if std::env::var_os("OPENROUTER_API_KEY").is_none() {
            die("--live needs OPENROUTER_API_KEY");
        }
        CassetteMode::Record {
            budget_usd: a.budget_usd,
        }
    } else {
        CassetteMode::Replay
    };
    let mut failures: Vec<String> = Vec::new();

    // Reference: the benchmark-tuned regime on its own schema, replayed from the public
    // benchmark's cassettes (the same run the public table of docs/benchmarks.md reports).
    let reference = {
        let opts = ExtractionOptions {
            source_tags: Default::default(),
            verifier: Default::default(),
            base_iri: None,
            schema_mode: SchemaMode::Strict,
            output_format: OutputFormat::PropertyGraph,
            extraction_strategy: m.reference.strategy.clone(),
            provider: None,
            ontology_schema: Some(split.schema.clone()),
            source_title: None,
            source_author: None,
            pin_models: true,
            known_entities: Vec::new(),
            schema_warnings: Vec::new(),
            check_direction: false,
            ..Default::default()
        };
        let run = run_docs(
            &split,
            &docs,
            &base.join(&m.reference.cassettes),
            CassetteMode::Replay,
            opts,
            &m.reference.id,
        )
        .await;
        let identity_e: BTreeMap<String, String> = split
            .schema
            .entity_types
            .iter()
            .map(|e| (e.name.clone(), e.name.clone()))
            .collect();
        let identity_r: BTreeMap<String, RelTarget> = split
            .schema
            .relation_types
            .iter()
            .map(|r| {
                (
                    r.name.clone(),
                    RelTarget {
                        to: r.name.clone(),
                        inverse: false,
                    },
                )
            })
            .collect();
        build_row(
            &m.reference.id,
            "The benchmark schema on the benchmark-tuned regime (reference)",
            &m.reference.strategy,
            &split,
            &docs,
            &rel_sources,
            &split.schema,
            &identity_e,
            &identity_r,
            run,
        )
    };

    let mut rows = Vec::new();
    for v in &m.variants {
        let schema = load_schema(&base.join(&v.schema));
        let opts = ExtractionOptions {
            source_tags: Default::default(),
            verifier: Default::default(),
            base_iri: None,
            schema_mode: SchemaMode::Strict,
            output_format: OutputFormat::PropertyGraph,
            extraction_strategy: PROBE.to_string(),
            provider: Some(ProviderOptions {
                name: None,
                model: Some(m.model.clone()),
            }),
            ontology_schema: Some(schema.clone()),
            source_title: None,
            source_author: None,
            pin_models: false,
            known_entities: Vec::new(),
            schema_warnings: Vec::new(),
            check_direction: false,
            prompt_version: Some("v1".to_string()),
            ..Default::default()
        };
        let run = run_docs(&split, &docs, &base.join(&m.cassettes), mode, opts, &v.id).await;
        rows.push(build_row(
            &v.id,
            &v.rewrite,
            PROBE,
            &split,
            &docs,
            &rel_sources,
            &schema,
            &v.entity_map,
            &v.relation_map,
            run,
        ));
    }

    let report = Report {
        dataset: split.manifest.dataset_name.clone(),
        split: m.split.clone(),
        docs: docs.iter().map(|d| d.id.clone()).collect(),
        gold_entities,
        gold_relations,
        model: m.model.clone(),
        entity_f1: spread(&rows, |r| r.entities.f1),
        relation_f1: spread(&rows, |r| r.relations.f1),
        reference,
        variants: rows,
    };
    print_report(&report);

    for r in std::iter::once(&report.reference).chain(report.variants.iter()) {
        if r.cassette_misses > 0 {
            failures.push(format!(
                "{}: {} cassette misses (record with --schema-robustness --live)",
                r.id, r.cassette_misses
            ));
        }
        for e in r.errors.iter().take(3) {
            failures.push(format!("{}: extraction error: {e}", r.id));
        }
    }
    for r in &report.variants {
        if r.schema_violations > 0 {
            failures.push(format!(
                "{}: {} output facts break the requested schema",
                r.id, r.schema_violations
            ));
        }
    }

    if a.check {
        let (e, rl) = (&report.entity_f1, &report.relation_f1);
        if e.spread > MAX_ENTITY_SPREAD {
            failures.push(format!(
                "entity F1 spread {:.4} > {MAX_ENTITY_SPREAD}",
                e.spread
            ));
        }
        if rl.spread > MAX_RELATION_SPREAD {
            failures.push(format!(
                "relation F1 spread {:.4} > {MAX_RELATION_SPREAD}",
                rl.spread
            ));
        }
        if e.worst_share_of_canonical < MIN_SHARE_OF_CANONICAL {
            failures.push(format!(
                "worst entity F1 is {:.1}% of canonical (< {:.0}%)",
                e.worst_share_of_canonical * 100.0,
                MIN_SHARE_OF_CANONICAL * 100.0
            ));
        }
        if rl.worst_share_of_canonical < MIN_SHARE_OF_CANONICAL {
            failures.push(format!(
                "worst relation F1 is {:.1}% of canonical (< {:.0}%)",
                rl.worst_share_of_canonical * 100.0,
                MIN_SHARE_OF_CANONICAL * 100.0
            ));
        }
        if let Some(canon) = report.variants.iter().find(|r| r.id == "canonical") {
            if canon.entities.f1 < MIN_CANONICAL_ENTITY_F1 {
                failures.push(format!(
                    "canonical entity F1 {:.4} < absolute floor {MIN_CANONICAL_ENTITY_F1:.4}",
                    canon.entities.f1
                ));
            }
            if canon.relations.f1 < MIN_CANONICAL_RELATION_F1 {
                failures.push(format!(
                    "canonical relation F1 {:.4} < absolute floor {MIN_CANONICAL_RELATION_F1:.4}",
                    canon.relations.f1
                ));
            }
        }
        if e.min < MIN_VARIANT_ENTITY_F1 {
            failures.push(format!(
                "min variant entity F1 {:.4} < absolute floor {MIN_VARIANT_ENTITY_F1:.4}",
                e.min
            ));
        }
        if rl.min < MIN_VARIANT_RELATION_F1 {
            failures.push(format!(
                "min variant relation F1 {:.4} < absolute floor {MIN_VARIANT_RELATION_F1:.4}",
                rl.min
            ));
        }
        if a.repro_check && !a.live {
            let mut rows2 = Vec::new();
            for v in &m.variants {
                let schema = load_schema(&base.join(&v.schema));
                let opts = ExtractionOptions {
                    source_tags: Default::default(),
                    verifier: Default::default(),
                    base_iri: None,
                    schema_mode: SchemaMode::Strict,
                    output_format: OutputFormat::PropertyGraph,
                    extraction_strategy: PROBE.to_string(),
                    provider: Some(ProviderOptions {
                        name: None,
                        model: Some(m.model.clone()),
                    }),
                    ontology_schema: Some(schema.clone()),
                    source_title: None,
                    source_author: None,
                    pin_models: false,
                    known_entities: Vec::new(),
                    schema_warnings: Vec::new(),
                    check_direction: false,
                    prompt_version: Some("v1".to_string()),
                    ..Default::default()
                };
                let run2 =
                    run_docs(&split, &docs, &base.join(&m.cassettes), mode, opts, &v.id).await;
                rows2.push(build_row(
                    &v.id,
                    &v.rewrite,
                    PROBE,
                    &split,
                    &docs,
                    &rel_sources,
                    &schema,
                    &v.entity_map,
                    &v.relation_map,
                    run2,
                ));
            }
            if rows2 != report.variants {
                failures.push(
                    "reproducibility check failed: second offline replay diverged from first run"
                        .to_string(),
                );
            } else {
                println!(
                    "reproducibility check passed: two consecutive offline replays matched exactly"
                );
            }
        }
        if !a.write {
            match std::fs::read_to_string(RESULTS_PATH)
                .ok()
                .and_then(|s| serde_json::from_str::<Report>(&s).ok())
            {
                Some(stored) if stored == report => {}
                Some(_) => failures.push(format!(
                    "results drift from {RESULTS_PATH}; rerun with --write-results if the change is intended"
                )),
                None => failures.push(format!("{RESULTS_PATH} is missing or unreadable")),
            }
        }
    }

    if a.write {
        if failures
            .iter()
            .any(|f| f.contains("cassette misses") || f.contains("error"))
        {
            die(&format!(
                "not writing {RESULTS_PATH}: {}",
                failures.join("; ")
            ));
        }
        let body = serde_json::to_string_pretty(&report).expect("serialize report") + "\n";
        std::fs::write(RESULTS_PATH, body)
            .unwrap_or_else(|e| die(&format!("write {RESULTS_PATH}: {e}")));
        println!("wrote {RESULTS_PATH}");
    }

    if !failures.is_empty() {
        for f in &failures {
            eprintln!("FAIL: {f}");
        }
        std::process::exit(1);
    }
    if a.check {
        println!("schema robustness check passed");
    }
}

#[allow(clippy::too_many_arguments)]
fn build_row(
    id: &str,
    rewrite: &str,
    path: &str,
    split: &LoadedSplit,
    docs: &[GoldDoc],
    rel_sources: &BTreeSet<String>,
    schema: &OntologySchema,
    entity_map: &BTreeMap<String, String>,
    relation_map: &BTreeMap<String, RelTarget>,
    run: Run,
) -> Row {
    let mut outs = Vec::new();
    let mut violations = 0;
    let mut errors = Vec::new();
    for (doc_id, res) in &run.raw {
        match res {
            Ok(v) => {
                violations += schema_violations(v, schema);
                outs.push(to_benchmark_labels(doc_id, v, entity_map, relation_map));
            }
            Err(e) => errors.push(format!("{doc_id}: {}", e.lines().next().unwrap_or(""))),
        }
    }
    let (entities, relations, output_facts, unsupported, ufr) =
        score_row(split, docs, rel_sources, &outs);
    Row {
        id: id.to_string(),
        rewrite: rewrite.to_string(),
        path: path.to_string(),
        entities,
        relations,
        output_facts,
        unsupported,
        ufr,
        schema_violations: violations,
        ai_calls: run.ai_calls,
        cost_usd: round6(run.cost_usd),
        cassette_misses: run.misses,
        errors,
    }
}

fn print_report(r: &Report) {
    println!(
        "\n{:<18} {:>8} {:>8} {:>8}   {:>8} {:>8} {:>8}   {:>7} {:>6} {:>6}",
        "Schema", "Ent P", "Ent R", "Ent F1", "Rel P", "Rel R", "Rel F1", "UFR", "Breaks", "Calls"
    );
    let line = |row: &Row| {
        println!(
            "{:<18} {:>8.3} {:>8.3} {:>8.3}   {:>8.3} {:>8.3} {:>8.3}   {:>6.2}% {:>6} {:>6}",
            row.id,
            row.entities.precision,
            row.entities.recall,
            row.entities.f1,
            row.relations.precision,
            row.relations.recall,
            row.relations.f1,
            row.ufr * 100.0,
            row.schema_violations,
            row.ai_calls
        )
    };
    line(&r.reference);
    println!("{}", "-".repeat(104));
    for row in &r.variants {
        line(row);
    }
    println!(
        "\nEntity F1   mean {:.3}  range {:.3}-{:.3}  spread {:.3}  worst = {:.1}% of canonical",
        r.entity_f1.mean,
        r.entity_f1.min,
        r.entity_f1.max,
        r.entity_f1.spread,
        r.entity_f1.worst_share_of_canonical * 100.0
    );
    println!(
        "Relation F1 mean {:.3}  range {:.3}-{:.3}  spread {:.3}  worst = {:.1}% of canonical",
        r.relation_f1.mean,
        r.relation_f1.min,
        r.relation_f1.max,
        r.relation_f1.spread,
        r.relation_f1.worst_share_of_canonical * 100.0
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn maps_renamed_and_inverse_relations_back_to_benchmark_labels() {
        let v = json!({
            "entities": [
                {"id": "a", "type": "Institution", "properties": {"name": "Acme"}},
                {"id": "b", "type": "Human", "properties": {"name": "Ann"}},
                {"id": "c", "type": "Product", "properties": {"name": "Widget"}}
            ],
            "relations": [
                {"type": "EMPLOYS", "source_id": "a", "target_id": "b"},
                {"type": "MAKES", "source_id": "a", "target_id": "c"}
            ]
        });
        let em: BTreeMap<String, String> = [("Institution", "Organization"), ("Human", "Person")]
            .into_iter()
            .map(|(a, b)| (a.to_string(), b.to_string()))
            .collect();
        let rm: BTreeMap<String, RelTarget> = [(
            "EMPLOYS".to_string(),
            RelTarget {
                to: "WORKS_FOR".into(),
                inverse: true,
            },
        )]
        .into_iter()
        .collect();
        let out = to_benchmark_labels("d", &v, &em, &rm);
        assert_eq!(out.entities.len(), 2, "distractor type is not scored");
        assert_eq!(out.relations.len(), 1);
        let r = &out.relations[0];
        assert_eq!(
            (
                r.ty.as_str(),
                r.source.name.as_str(),
                r.target.name.as_str()
            ),
            ("WORKS_FOR", "Ann", "Acme")
        );
    }

    #[test]
    fn counts_facts_outside_the_requested_schema() {
        let s: OntologySchema = serde_json::from_value(json!({
            "entity_types": [{"name": "Person"}, {"name": "Organization"}],
            "relation_types": [{"name": "WORKS_FOR", "source": "Person", "target": "Organization"}]
        }))
        .unwrap();
        let v = json!({
            "entities": [
                {"id": "p", "type": "Person"}, {"id": "o", "type": "Organization"}, {"id": "x", "type": "Planet"}
            ],
            "relations": [
                {"type": "WORKS_FOR", "source_id": "p", "target_id": "o"},
                {"type": "WORKS_FOR", "source_id": "o", "target_id": "p"},
                {"type": "ORBITS", "source_id": "p", "target_id": "x"}
            ]
        });
        assert_eq!(schema_violations(&v, &s), 3);
    }

    #[test]
    fn every_variant_schema_loads_and_maps_onto_the_benchmark_schema() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("datasets/schema-robustness");
        let m: Manifest =
            serde_json::from_str(&std::fs::read_to_string(dir.join("manifest.json")).unwrap())
                .unwrap();
        let bench = load_schema(&dir.join("../open/schema.json"));
        let bench_e: BTreeSet<&str> = bench.entity_types.iter().map(|e| e.name.as_str()).collect();
        let bench_r: BTreeSet<&str> = bench
            .relation_types
            .iter()
            .map(|r| r.name.as_str())
            .collect();
        assert!(m.variants.len() >= 6);
        for v in &m.variants {
            let s = load_schema(&dir.join(&v.schema));
            let names: BTreeSet<&str> = s.entity_types.iter().map(|e| e.name.as_str()).collect();
            let rels: BTreeSet<&str> = s.relation_types.iter().map(|r| r.name.as_str()).collect();
            for (from, to) in &v.entity_map {
                assert!(
                    names.contains(from.as_str()),
                    "{}: {from} not in schema",
                    v.id
                );
                assert!(
                    bench_e.contains(to.as_str()),
                    "{}: {to} not a benchmark type",
                    v.id
                );
            }
            for (from, t) in &v.relation_map {
                assert!(
                    rels.contains(from.as_str()),
                    "{}: {from} not in schema",
                    v.id
                );
                assert!(
                    bench_r.contains(t.to.as_str()),
                    "{}: {} not a benchmark relation",
                    v.id,
                    t.to
                );
            }
            let mapped: BTreeSet<&str> = v.entity_map.values().map(String::as_str).collect();
            assert_eq!(
                mapped, bench_e,
                "{}: every benchmark type is asked for",
                v.id
            );
            let mapped: BTreeSet<&str> = v.relation_map.values().map(|t| t.to.as_str()).collect();
            assert_eq!(
                mapped, bench_r,
                "{}: every benchmark relation is asked for",
                v.id
            );
        }
    }
}
