//! Gold-dataset suite: accuracy (UFR, P/R/F1), cold-cache efficiency (cost, latency,
//! peak RSS), replay cassettes, baseline freezing, dev-only tuning and the M3 verdict.
//!
//! Every strategy run happens in a child process (`--worker`) so its peak RSS is its own.
//! Memory is compared on the strategy's own heap: a counting allocator records, for each
//! document, the highest heap size reached during extraction above the heap held before
//! it started, and the worker reports the largest such value over the split.

use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;
use std::time::Instant;

use ontology_engine::api::OntologyEngine;
use ontology_engine::bench::accuracy::{score, AccuracyReport, DocOutput, OutEntity, OutRelation};
use ontology_engine::bench::gold::{GoldDoc, LoadedSplit, SplitPurpose};
use ontology_engine::bench::heap;
use ontology_engine::bench::prices::PriceTable;
use ontology_engine::config::{EngineConfig, OpenRouterConfig};
use ontology_engine::error::EngineError;
use ontology_engine::ir::Modality;
use ontology_engine::pipeline::grounded_v10::{GroundedV10Config, GroundedV10Strategy};
use ontology_engine::pipeline::grounded_v11::{GroundedV11Config, GroundedV11Strategy};
use ontology_engine::pipeline::grounded_v12::{GroundedV12Config, GroundedV12Strategy};
use ontology_engine::pipeline::grounded_v13::{GroundedV13Config, GroundedV13Strategy};
use ontology_engine::pipeline::grounded_v14::{GroundedV14Config, GroundedV14Strategy};
use ontology_engine::pipeline::grounded_v15::{GroundedV15Config, GroundedV15Strategy};
use ontology_engine::pipeline::grounded_v16::{GroundedV16Config, GroundedV16Strategy};
use ontology_engine::pipeline::grounded_v17::{GroundedV17Config, GroundedV17Strategy};
use ontology_engine::pipeline::grounded_v2::{
    Calibration, DocStats, GroundedV2Config, GroundedV2Strategy, Levers,
};
use ontology_engine::pipeline::grounded_v3::{GroundedV3Config, GroundedV3Strategy};
use ontology_engine::pipeline::grounded_v4::{GroundedV4Config, GroundedV4Strategy};
use ontology_engine::pipeline::grounded_v5::{GroundedV5Config, GroundedV5Strategy};
use ontology_engine::pipeline::grounded_v6::{GroundedV6Config, GroundedV6Strategy};
use ontology_engine::pipeline::grounded_v7::{GroundedV7Config, GroundedV7Strategy};
use ontology_engine::pipeline::grounded_v8::{GroundedV8Config, GroundedV8Strategy};
use ontology_engine::pipeline::grounded_v9::{GroundedV9Config, GroundedV9Strategy};
use ontology_engine::preprocess::ffmpeg;
use ontology_engine::provider::cassette::{CassetteMode, CassetteProvider};
use ontology_engine::provider::openrouter::OpenRouterProvider;
use ontology_engine::provider::{
    CompletionRequest, CompletionResponse, ModelProvider, ProviderCapabilities,
};
use ontology_engine::schema::{ExtractionOptions, OutputFormat, SchemaMode};

/// Lightweight metadata-only provider used in offline Replay mode so the worker
/// does not initialize a `reqwest::Client` / TLS stack when no network call can happen.
struct ReplayMetaProvider {
    cfg: OpenRouterConfig,
}

#[async_trait::async_trait]
impl ModelProvider for ReplayMetaProvider {
    fn name(&self) -> &str {
        "openrouter"
    }

    fn capabilities(&self, model: Option<&str>) -> ProviderCapabilities {
        let m = model.unwrap_or(&self.cfg.text_model).to_lowercase();
        ProviderCapabilities {
            vision: !m.contains("text-only"),
            audio: m.contains("gemini") || m.contains("gpt-4o-audio") || m.contains("audio"),
            structured_output: true,
        }
    }

    fn default_model_for(&self, modality: Modality) -> String {
        match modality {
            Modality::Text => self.cfg.text_model.clone(),
            Modality::Image | Modality::Video => self.cfg.vision_model.clone(),
            Modality::Audio => self.cfg.audio_model.clone(),
        }
    }

    async fn complete(
        &self,
        _request: CompletionRequest,
    ) -> ontology_engine::error::Result<CompletionResponse> {
        Err(EngineError::Provider(
            "ReplayMetaProvider cannot make live network calls".into(),
        ))
    }
}

const BASELINE_PATH: &str = "docs/baseline-v1.json";
const BASELINE_V2_PATH: &str = "docs/baseline-v2.json";
const CALIBRATION_PATH: &str = "bench/calibration.toml";
const OUT_DIR: &str = "target/bench";
const RESULTS_DIR: &str = "bench/results";
const ABLATIONS: [&str; 5] = [
    "no_verifier",
    "no_structured",
    "no_batching",
    "no_dedupe",
    "no_routing",
];

pub fn is_gold_invocation(args: &[String]) -> bool {
    args.iter().any(|a| {
        matches!(
            a.as_str(),
            "--accuracy"
                | "--efficiency"
                | "--compare"
                | "--live"
                | "--freeze-baseline"
                | "--freeze-baseline-v2"
                | "--tune"
                | "--worker"
                | "--ablations"
                | "--gate"
                | "--dev-report"
        )
    })
}

#[derive(Debug, Clone)]
struct Args {
    accuracy: bool,
    efficiency: bool,
    check: bool,
    live: bool,
    budget_usd: f64,
    freeze_baseline: bool,
    freeze_baseline_v2: bool,
    include_v1: bool,
    tune: bool,
    ablations: bool,
    compare: bool,
    gate: bool,
    dev_report: bool,
    candidate: Option<String>,
    incumbent: Option<String>,
    write_results: bool,
    worker: bool,
    gold: PathBuf,
    cassettes: PathBuf,
    split: String,
    strategy: String,
    lever: String,
    threshold: Option<f32>,
    out: Option<PathBuf>,
    no_latency: bool,
    tuning: bool,
    lanes: Option<usize>,
}

fn parse(args: &[String]) -> Args {
    let mut a = Args {
        accuracy: false,
        efficiency: false,
        check: false,
        live: false,
        budget_usd: 5.0,
        freeze_baseline: false,
        freeze_baseline_v2: false,
        include_v1: false,
        tune: false,
        ablations: false,
        compare: false,
        gate: false,
        dev_report: false,
        candidate: None,
        incumbent: None,
        write_results: false,
        worker: false,
        gold: PathBuf::from("datasets/gold/manifest.json"),
        cassettes: PathBuf::from("datasets/gold/cassettes"),
        split: "test".into(),
        strategy: ontology_engine::pipeline::DEFAULT_STRATEGY.into(),
        lever: "full".into(),
        threshold: None,
        out: None,
        no_latency: false,
        tuning: false,
        lanes: None,
    };
    let mut it = args.iter();
    while let Some(f) = it.next() {
        let mut val = || {
            it.next()
                .cloned()
                .unwrap_or_else(|| die(&format!("{f} needs a value")))
        };
        match f.as_str() {
            "--accuracy" => a.accuracy = true,
            "--efficiency" => a.efficiency = true,
            "--check" => a.check = true,
            "--live" => a.live = true,
            "--budget-usd" => {
                a.budget_usd = val()
                    .parse()
                    .unwrap_or_else(|_| die("--budget-usd needs a number"))
            }
            "--freeze-baseline" => a.freeze_baseline = true,
            "--freeze-baseline-v2" => a.freeze_baseline_v2 = true,
            "--include-v1" => a.include_v1 = true,
            "--tune" => a.tune = true,
            "--ablations" => a.ablations = true,
            "--worker" => a.worker = true,
            "--compare" => a.compare = true,
            "--gate" => a.gate = true,
            "--dev-report" => a.dev_report = true,
            "--candidate" => a.candidate = Some(val()),
            "--incumbent" => a.incumbent = Some(val()),
            "--write" => a.write_results = true,
            "--gold" => a.gold = PathBuf::from(val()),
            "--cassettes" => a.cassettes = PathBuf::from(val()),
            "--split" => a.split = val(),
            "--strategy" => a.strategy = val(),
            "--lever" => a.lever = val(),
            "--threshold" => {
                a.threshold = Some(
                    val()
                        .parse()
                        .unwrap_or_else(|_| die("--threshold needs a number")),
                )
            }
            "--out" => a.out = Some(PathBuf::from(val())),
            "--no-latency" => a.no_latency = true,
            "--tuning" => a.tuning = true,
            "--lanes" => {
                a.lanes = Some(
                    val()
                        .parse()
                        .unwrap_or_else(|_| die("--lanes needs a number")),
                )
            }
            "-h" | "--help" => {
                println!(
                    "Gold suite:\n\
                     \t--accuracy --efficiency [--check]   score grounded_v3 (or --strategy) on the gold test split (replay)\n\
                     \t--live --budget-usd <USD>           record cassettes with the real OpenRouter provider (OPENROUTER_API_KEY)\n\
                     \t--freeze-baseline                   run map_reduce_v1 on the test split (replay) and write docs/baseline-v1.json\n\
                     \t--freeze-baseline-v2                run grounded_v2 on the test split (replay) and write docs/baseline-v2.json\n\
                     \t--tune                              pick the confidence threshold on the dev split only\n\
                     \t--ablations                         replay each lever ablation of grounded_v2 on the test split\n\
                     \t--compare [--write] [--check]       replay v1, v2 and v3 on --gold and compare them per category (docs/open-benchmark.json)\n\
                     \t--gate --candidate <name> [--incumbent <name>]  pass only when the candidate beats the incumbent (default strategy) on the dev split of the public benchmark (datasets/open)\n\
                     \t--live --candidate <name>            record cassettes for that one strategy on --gold\n\
                     \t--dev-report --strategy <name> [--out <diffs.json>]  score one strategy on the dev split only (refuses test) and write per-fact diffs\n\
                     \t--split <dev|test> --strategy <name> --gold <manifest> --cassettes <dir> --no-latency --lanes <n>"
                );
                std::process::exit(0);
            }
            other => die(&format!("unknown argument: {other}")),
        }
    }
    a
}

fn die(msg: &str) -> ! {
    eprintln!("ontology_bench: {msg}");
    std::process::exit(2)
}

// ---------------------------------------------------------------------------
// Worker: one strategy over one split, in its own process.
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
struct WorkerDoc {
    id: String,
    category: String,
    error: Option<String>,
    latency_ms: f64,
    cost_usd: f64,
    tokens_in: u64,
    tokens_out: u64,
    cached_tokens: u64,
    ai_calls: u64,
    cassette_misses: usize,
    unpriced_models: Vec<String>,
    route: Option<String>,
    stats: Option<DocStats>,
    /// Heap high-water mark of this extraction above the heap live before it started.
    #[serde(default)]
    peak_heap_bytes: u64,
    /// Allocation calls this extraction made; recorded by the sequential memory run,
    /// where one document at a time owns the allocator.
    #[serde(default)]
    allocs: u64,
    /// ffmpeg runs this extraction started and the media milliseconds they decoded;
    /// recorded by the sequential memory run like `allocs`.
    #[serde(default)]
    ffmpeg_runs: u64,
    #[serde(default)]
    ffmpeg_media_ms: u64,
    output: DocOutput,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
struct WorkerResult {
    strategy: String,
    lever: String,
    split: String,
    docs: Vec<WorkerDoc>,
    peak_rss_bytes: u64,
    /// Largest per-document `peak_heap_bytes`: the strategy's working memory.
    #[serde(default)]
    peak_heap_bytes: u64,
    wall_ms: f64,
    live_spent_usd: f64,
}

pub fn peak_rss_bytes() -> u64 {
    #[cfg(unix)]
    {
        // SAFETY: getrusage writes into a zeroed, correctly sized struct.
        let ru = unsafe {
            let mut ru: libc::rusage = std::mem::zeroed();
            libc::getrusage(libc::RUSAGE_SELF, &mut ru);
            ru
        };
        let v = ru.ru_maxrss.max(0) as u64;
        if cfg!(target_os = "macos") {
            v
        } else {
            v * 1024
        }
    }
    #[cfg(not(unix))]
    {
        0
    }
}

fn to_output(id: &str, v: &Value) -> DocOutput {
    let mut by_id: HashMap<&str, OutEntity> = HashMap::new();
    let mut entities = Vec::new();
    for e in v["entities"].as_array().into_iter().flatten() {
        let oe = OutEntity {
            ty: e["type"].as_str().unwrap_or_default().to_string(),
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
            let s = by_id.get(r["source_id"].as_str()?)?.clone();
            let t = by_id.get(r["target_id"].as_str()?)?.clone();
            Some(OutRelation {
                ty: r["type"].as_str().unwrap_or_default().to_string(),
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

/// Documents run in parallel lanes when timing replays or recording live: each lane has
/// its own engine and provider (own semaphores and usage ledger), so a document's
/// latency is only its own; lanes take the next document from a shared queue. Replays
/// only sleep for the recorded latency, so they use many lanes; live recording uses a
/// few. Memory is measured in the sequential `--no-latency` run, where one document at
/// a time owns the heap counter.
const REPLAY_LANES: usize = 64;
const LIVE_LANES: usize = 4;

struct Lane {
    provider: Arc<CassetteProvider>,
    engine: Arc<OntologyEngine>,
}

fn make_lane(a: &Args, budget_usd: f64) -> Lane {
    let mode = if a.live {
        CassetteMode::Record { budget_usd }
    } else {
        CassetteMode::Replay
    };
    let mut cfg = EngineConfig::default();
    cfg.cache.max_entries = 0;
    if a.live {
        cfg.provider.openrouter.timeout_secs = 180;
    }
    let inner: Arc<dyn ModelProvider> = if a.live {
        Arc::new(
            OpenRouterProvider::new(cfg.provider.openrouter.clone())
                .unwrap_or_else(|e| die(&e.to_string())),
        )
    } else {
        Arc::new(ReplayMetaProvider {
            cfg: cfg.provider.openrouter.clone(),
        })
    };
    let provider = Arc::new(
        CassetteProvider::new(&a.cassettes, mode, inner)
            .with_simulated_latency(!a.live && !a.no_latency),
    );
    let engine = Arc::new(OntologyEngine::new(cfg).unwrap_or_else(|e| die(&e.to_string())));
    engine.register_provider(provider.clone(), true);
    Lane { provider, engine }
}

async fn run_doc(
    a: &Args,
    lane: &Lane,
    split: &LoadedSplit,
    d: &GoldDoc,
    levers: Levers,
    measure_heap: bool,
) -> WorkerDoc {
    let bytes =
        std::fs::read(split.doc_path(d)).unwrap_or_else(|e| die(&format!("read {}: {e}", d.id)));
    let name = Path::new(&d.file)
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("doc")
        .to_string();
    let opts = ExtractionOptions {
        source_tags: Default::default(),
        verifier: Default::default(),
        base_iri: None,
        schema_mode: SchemaMode::Strict,
        output_format: OutputFormat::PropertyGraph,
        extraction_strategy: a.strategy.clone(),
        provider: None,
        ontology_schema: Some(split.schema.clone()),
        source_title: Some(d.id.clone()),
        source_author: None,
        pin_models: true,
        known_entities: Vec::new(),
        schema_warnings: Vec::new(),
        check_direction: false,
        ..Default::default()
    };
    // Built before the memory window, so adding a strategy leaves the allocation counts
    // (and so the virtual-clock latency) of the strategies recorded before it unchanged.
    let mut g6cfg = GroundedV6Config::default();
    if let Some(t) = a.threshold {
        g6cfg.v5.confidence_threshold = t;
    }
    let v6 = Arc::new(GroundedV6Strategy::new(g6cfg));
    lane.engine.register_strategy(v6.clone());
    let mut g7cfg = GroundedV7Config::default();
    if let Some(t) = a.threshold {
        g7cfg.v6.v5.confidence_threshold = t;
    }
    let v7 = Arc::new(GroundedV7Strategy::new(g7cfg));
    lane.engine.register_strategy(v7.clone());
    let mut g8cfg = GroundedV8Config::default();
    if let Some(t) = a.threshold {
        g8cfg.v7.v6.v5.confidence_threshold = t;
    }
    let v8 = Arc::new(GroundedV8Strategy::new(g8cfg));
    lane.engine.register_strategy(v8.clone());
    let mut g9cfg = GroundedV9Config::default();
    if let Some(t) = a.threshold {
        g9cfg.v8.v7.v6.v5.confidence_threshold = t;
    }
    let v9 = Arc::new(GroundedV9Strategy::new(g9cfg));
    lane.engine.register_strategy(v9.clone());
    let mut g10cfg = GroundedV10Config::default();
    if let Some(t) = a.threshold {
        g10cfg.v9.v8.v7.v6.v5.confidence_threshold = t;
    }
    let v10 = Arc::new(GroundedV10Strategy::new(g10cfg));
    lane.engine.register_strategy(v10.clone());
    let mut g11cfg = GroundedV11Config::default();
    if let Some(t) = a.threshold {
        g11cfg.v10.v9.v8.v7.v6.v5.confidence_threshold = t;
    }
    let v11 = Arc::new(GroundedV11Strategy::new(g11cfg));
    lane.engine.register_strategy(v11.clone());
    let mut g12cfg = GroundedV12Config::default();
    if let Some(t) = a.threshold {
        g12cfg.v11.v10.v9.v8.v7.v6.v5.confidence_threshold = t;
    }
    let v12 = Arc::new(GroundedV12Strategy::new(g12cfg));
    lane.engine.register_strategy(v12.clone());
    let mut g13cfg = GroundedV13Config::default();
    if let Some(t) = a.threshold {
        g13cfg.v12.v11.v10.v9.v8.v7.v6.v5.confidence_threshold = t;
    }
    let v13 = Arc::new(GroundedV13Strategy::new(g13cfg));
    lane.engine.register_strategy(v13.clone());
    let mut g14cfg = GroundedV14Config::default();
    if let Some(t) = a.threshold {
        g14cfg.v12.v11.v10.v9.v8.v7.v6.v5.confidence_threshold = t;
    }
    let v14 = Arc::new(GroundedV14Strategy::new(g14cfg));
    lane.engine.register_strategy(v14.clone());
    let mut g15cfg = GroundedV15Config::default();
    if let Some(t) = a.threshold {
        g15cfg.v14.v12.v11.v10.v9.v8.v7.v6.v5.confidence_threshold = t;
    }
    // Dev ablations and calibration dumps only: the dev report sets these.
    if let Ok(levers) = std::env::var("GROUNDED_V15_LEVERS") {
        g15cfg.apply_levers(&levers);
    }
    if let Ok(p) = std::env::var("GROUNDED_V15_DUMP") {
        g15cfg.dump = Some(PathBuf::from(p));
    }
    let v15 = Arc::new(GroundedV15Strategy::new(g15cfg));
    lane.engine.register_strategy(v15.clone());
    let mut g16cfg = GroundedV16Config::default();
    if let Some(t) = a.threshold {
        g16cfg
            .v15
            .v14
            .v12
            .v11
            .v10
            .v9
            .v8
            .v7
            .v6
            .v5
            .confidence_threshold = t;
    }
    if let Ok(levers) = std::env::var("GROUNDED_V16_LEVERS") {
        g16cfg.apply_levers(&levers);
    }
    let v16 = Arc::new(GroundedV16Strategy::new(g16cfg));
    lane.engine.register_strategy(v16.clone());
    let mut g17cfg = GroundedV17Config::default();
    if let Some(t) = a.threshold {
        g17cfg
            .v15
            .v14
            .v12
            .v11
            .v10
            .v9
            .v8
            .v7
            .v6
            .v5
            .confidence_threshold = t;
    }
    if let Ok(levers) = std::env::var("GROUNDED_V17_LEVERS") {
        g17cfg.apply_levers(&levers);
    }
    let v17 = Arc::new(GroundedV17Strategy::new(g17cfg));
    lane.engine.register_strategy(v17.clone());
    // Memory window: everything the strategy allocates from here until it returns.
    let heap_base = heap::reset_peak();
    let allocs_base = heap::allocs();
    let ffmpeg_base = ffmpeg::work();
    // Cold path: a fresh strategy (empty chunk cache) for every document.
    let mut gcfg = GroundedV2Config {
        levers,
        ..GroundedV2Config::default()
    };
    if let Some(t) = a.threshold {
        gcfg.confidence_threshold = t;
    }
    let v2 = Arc::new(GroundedV2Strategy::new(gcfg));
    lane.engine.register_strategy(v2.clone());
    let mut g3cfg = GroundedV3Config::default();
    if let Some(t) = a.threshold {
        g3cfg.confidence_threshold = t;
    }
    let v3 = Arc::new(GroundedV3Strategy::new(g3cfg));
    lane.engine.register_strategy(v3.clone());
    let mut g4cfg = GroundedV4Config::default();
    if let Some(t) = a.threshold {
        g4cfg.confidence_threshold = t;
    }
    let v4 = Arc::new(GroundedV4Strategy::new(g4cfg));
    lane.engine.register_strategy(v4.clone());
    let mut g5cfg = GroundedV5Config::default();
    if let Some(t) = a.threshold {
        g5cfg.confidence_threshold = t;
    }
    let v5 = Arc::new(GroundedV5Strategy::new(g5cfg));
    lane.engine.register_strategy(v5.clone());
    // Replays run on tokio's paused clock (see `worker`): this measures the recorded
    // model latency along the document's critical path, not scheduler noise.
    let t0 = tokio::time::Instant::now();
    let res = lane
        .engine
        .extract_sync_json(&bytes, name, Some(d.content_type.clone()), opts)
        .await;
    let latency_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let (peak_heap_bytes, allocs, ff) = if measure_heap {
        (
            heap::peak().saturating_sub(heap_base) as u64,
            heap::allocs().saturating_sub(allocs_base) as u64,
            ffmpeg::work().since(ffmpeg_base),
        )
    } else {
        (0, 0, ffmpeg::Work::default())
    };
    // Scoring happens outside the memory window.
    let res = res.and_then(|b| {
        serde_json::from_slice::<Value>(&b).map_err(|e| EngineError::Internal(e.to_string()))
    });
    let usage = lane.provider.take_usage();
    let stats = if a.strategy == "grounded_v17" {
        v17.take_stats().pop()
    } else if a.strategy == "grounded_v16" {
        v16.take_stats().pop()
    } else if a.strategy == "grounded_v15" {
        v15.take_stats().pop()
    } else if a.strategy == "grounded_v14" {
        v14.take_stats().pop()
    } else if a.strategy == "grounded_v13" {
        v13.take_stats().pop()
    } else if a.strategy == "grounded_v12" {
        v12.take_stats().pop()
    } else if a.strategy == "grounded_v11" {
        v11.take_stats().pop()
    } else if a.strategy == "grounded_v10" {
        v10.take_stats().pop()
    } else if a.strategy == "grounded_v9" {
        v9.take_stats().pop()
    } else if a.strategy == "grounded_v8" {
        v8.take_stats().pop()
    } else if a.strategy == "grounded_v7" {
        v7.take_stats().pop()
    } else if a.strategy == "grounded_v6" {
        v6.take_stats().pop()
    } else if a.strategy == "grounded_v5" {
        v5.take_stats().pop()
    } else if a.strategy == "grounded_v4" {
        v4.take_stats().pop()
    } else if a.strategy == "grounded_v3" {
        v3.take_stats().pop()
    } else {
        v2.take_stats().pop()
    };
    let mut wd = WorkerDoc {
        id: d.id.clone(),
        category: d.category.clone(),
        latency_ms,
        cost_usd: usage.cost_usd,
        tokens_in: usage.prompt_tokens,
        tokens_out: usage.completion_tokens,
        cached_tokens: usage.cached_tokens,
        ai_calls: usage.calls,
        cassette_misses: usage.misses.len(),
        unpriced_models: usage.unpriced_models.into_iter().collect(),
        stats,
        peak_heap_bytes,
        allocs,
        ffmpeg_runs: ff.runs,
        ffmpeg_media_ms: ff.media_ms,
        ..Default::default()
    };
    match res {
        Ok(v) => {
            wd.route = v["meta"]["route"].as_str().map(str::to_string);
            wd.output = to_output(&d.id, &v);
        }
        Err(e) => {
            wd.error = Some(e.to_string());
            wd.output = DocOutput {
                doc_id: d.id.clone(),
                ..Default::default()
            };
        }
    }
    eprintln!(
        "  [{}] {:<18} {:>9.0} ms  calls={:<3} ${:.5}{}{}",
        a.strategy,
        d.id,
        latency_ms,
        wd.ai_calls,
        wd.cost_usd,
        if measure_heap {
            format!(
                "  heap {:>7.1} KiB  allocs {allocs}{}",
                peak_heap_bytes as f64 / 1024.0,
                if ff.runs > 0 {
                    format!("  ffmpeg {} runs / {} ms media", ff.runs, ff.media_ms)
                } else {
                    String::new()
                }
            )
        } else {
            String::new()
        },
        wd.error
            .as_deref()
            .map(|e| format!("  ERROR: {}", first_line(e)))
            .unwrap_or_default()
    );
    wd
}

async fn worker(a: &Args) {
    // Opt-in diagnostics: RUST_LOG=info prints the strategies' own logs to stderr.
    if std::env::var_os("RUST_LOG").is_some() {
        let _ = tracing_subscriber::fmt()
            .with_env_filter(tracing_subscriber::EnvFilter::from_default_env())
            .with_writer(std::io::stderr)
            .with_ansi(false)
            .try_init();
    }
    let purpose = if a.tuning {
        SplitPurpose::Tuning
    } else {
        SplitPurpose::Verdict
    };
    let split = LoadedSplit::load_inputs(&a.gold, &a.split, purpose)
        .unwrap_or_else(|e| die(&e.to_string()));
    let levers = Levers::ablate(&a.lever)
        .unwrap_or_else(|| die(&format!("unknown lever ablation '{}'", a.lever)));
    let n = split.split.docs.len();
    let sequential = a.no_latency && !a.live;
    // Timed replays use a virtual clock: time stands still while the worker computes and
    // jumps straight to the next recorded model latency when every lane is waiting. Each
    // document's cold latency is then the critical path of its cassette latencies under
    // the engine's real concurrency limits, the same on every run and every machine.
    let virtual_clock = !a.live && !a.no_latency;
    if virtual_clock {
        tokio::time::pause();
    }
    eprintln!(
        "  [{}] latency clock: {}",
        a.strategy,
        if a.live {
            "wall (live provider)"
        } else if virtual_clock {
            "virtual (recorded cassette latency, deterministic)"
        } else {
            "none (memory run)"
        }
    );
    let lanes_n = if sequential {
        1
    } else {
        a.lanes
            .unwrap_or(if a.live { LIVE_LANES } else { REPLAY_LANES })
            .min(n)
            .max(1)
    };
    let lanes: Vec<Lane> = (0..lanes_n)
        .map(|_| make_lane(a, a.budget_usd / lanes_n as f64))
        .collect();

    let wall = Instant::now();
    let split_ref = &split;
    let next = std::sync::atomic::AtomicUsize::new(0);
    let next_ref = &next;
    let per_lane = futures::future::join_all(lanes.iter().map(|lane| async move {
        let mut out = Vec::new();
        loop {
            let i = next_ref.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            if i >= n {
                break;
            }
            out.push((
                i,
                run_doc(
                    a,
                    lane,
                    split_ref,
                    &split_ref.split.docs[i],
                    levers,
                    sequential,
                )
                .await,
            ));
        }
        out
    }))
    .await;
    let mut indexed: Vec<(usize, WorkerDoc)> = per_lane.into_iter().flatten().collect();
    indexed.sort_by_key(|(i, _)| *i);
    let docs: Vec<WorkerDoc> = indexed.into_iter().map(|(_, d)| d).collect();
    let peak_heap_bytes = docs.iter().map(|d| d.peak_heap_bytes).max().unwrap_or(0);
    let result = WorkerResult {
        strategy: a.strategy.clone(),
        lever: a.lever.clone(),
        split: a.split.clone(),
        docs,
        peak_rss_bytes: peak_rss_bytes(),
        peak_heap_bytes,
        wall_ms: wall.elapsed().as_secs_f64() * 1000.0,
        live_spent_usd: lanes.iter().map(|l| l.provider.live_spent_usd()).sum(),
    };
    let out = a
        .out
        .clone()
        .unwrap_or_else(|| PathBuf::from(OUT_DIR).join("worker.json"));
    if let Some(p) = out.parent() {
        let _ = std::fs::create_dir_all(p);
    }
    std::fs::write(&out, serde_json::to_vec(&result).unwrap())
        .unwrap_or_else(|e| die(&format!("write worker result: {e}")));
}

fn first_line(s: &str) -> String {
    s.lines().next().unwrap_or("").chars().take(160).collect()
}

#[allow(clippy::too_many_arguments)]
fn spawn_worker(
    a: &Args,
    strategy: &str,
    split: &str,
    lever: &str,
    live_budget: Option<f64>,
    threshold: Option<f32>,
    tuning: bool,
    no_latency: bool,
) -> WorkerResult {
    // One file per call: concurrent benchmark processes (and the two suites of `--gate`)
    // run the same strategy/lever/split and must not share a result file.
    let out = PathBuf::from(OUT_DIR).join(format!(
        "run-{strategy}-{lever}-{split}-{}.json",
        unique_suffix()
    ));
    let _ = std::fs::remove_file(&out);
    let exe = std::env::current_exe().unwrap_or_else(|e| die(&e.to_string()));
    let mut cmd = Command::new(exe);
    cmd.args([
        "--worker",
        "--strategy",
        strategy,
        "--split",
        split,
        "--lever",
        lever,
    ])
    .arg("--gold")
    .arg(&a.gold)
    .arg("--cassettes")
    .arg(&a.cassettes)
    .arg("--out")
    .arg(&out);
    if let Some(b) = live_budget {
        cmd.args(["--live", "--budget-usd", &format!("{b}")]);
    }
    if let Some(t) = threshold {
        cmd.args(["--threshold", &format!("{t}")]);
    }
    if tuning {
        cmd.arg("--tuning");
    }
    if no_latency {
        cmd.arg("--no-latency");
    }
    if let Some(l) = a.lanes {
        cmd.args(["--lanes", &l.to_string()]);
    }
    let status = cmd
        .status()
        .unwrap_or_else(|e| die(&format!("spawn worker: {e}")));
    if !status.success() {
        die(&format!(
            "worker for {strategy}/{lever}/{split} failed with {status}"
        ));
    }
    let bytes = std::fs::read(&out).unwrap_or_else(|e| die(&format!("read worker result: {e}")));
    let _ = std::fs::remove_file(&out);
    serde_json::from_slice(&bytes).unwrap_or_else(|e| die(&format!("parse worker result: {e}")))
}

// ---------------------------------------------------------------------------
// Metrics
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Baseline {
    pub ufr: f64,
    pub precision: f64,
    pub recall: f64,
    pub f1_entities: f64,
    pub f1_relations: f64,
    pub cost_usd_per_doc: f64,
    pub cold_p50_ms: f64,
    pub cold_p95_ms: f64,
    /// Process peak RSS of the worker (binary, runtime and split included).
    pub peak_rss_bytes: u64,
    /// Strategy working memory: largest per-document heap high-water mark.
    #[serde(default)]
    pub peak_heap_bytes: u64,
    pub fact_count: usize,
    #[serde(default)]
    pub detail: Value,
}

#[derive(Debug, Clone, Serialize)]
struct RunMetrics {
    accuracy: AccuracyReport,
    precision: f64,
    recall: f64,
    cost_usd_per_doc: f64,
    cold_p50_ms: f64,
    cold_p95_ms: f64,
    peak_rss_bytes: u64,
    peak_heap_bytes: u64,
    max_escalation_ratio: f64,
    errors: Vec<String>,
    unpriced_models: Vec<String>,
    cassette_misses: usize,
    total_cost_usd: f64,
    ai_calls: u64,
}

fn percentile(v: &[f64], p: usize) -> f64 {
    if v.is_empty() {
        return 0.0;
    }
    let mut s = v.to_vec();
    s.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    // Nearest-rank percentile.
    let rank = ((p as f64 / 100.0) * s.len() as f64).ceil().max(1.0) as usize;
    s[rank.min(s.len()) - 1]
}

fn metrics(split: &LoadedSplit, run: &WorkerResult, outputs: Option<Vec<DocOutput>>) -> RunMetrics {
    let refs: Vec<String> = split
        .split
        .docs
        .iter()
        .map(|d| split.reference_text(d).unwrap_or_default())
        .collect();
    let outs = outputs.unwrap_or_else(|| run.docs.iter().map(|d| d.output.clone()).collect());
    let acc = score(&split.split.docs, &refs, &outs);
    let tp = acc.entities.tp + acc.relations.tp;
    let fp = acc.entities.fp + acc.relations.fp;
    let fn_ = acc.entities.fn_ + acc.relations.fn_;
    let lat: Vec<f64> = run.docs.iter().map(|d| d.latency_ms).collect();
    let total_cost: f64 = run.docs.iter().map(|d| d.cost_usd).sum();
    let mut unpriced: Vec<String> = run
        .docs
        .iter()
        .flat_map(|d| d.unpriced_models.clone())
        .collect();
    unpriced.sort();
    unpriced.dedup();
    RunMetrics {
        precision: if tp + fp == 0 {
            0.0
        } else {
            tp as f64 / (tp + fp) as f64
        },
        recall: if tp + fn_ == 0 {
            0.0
        } else {
            tp as f64 / (tp + fn_) as f64
        },
        accuracy: acc,
        cost_usd_per_doc: total_cost / run.docs.len().max(1) as f64,
        cold_p50_ms: percentile(&lat, 50),
        cold_p95_ms: percentile(&lat, 95),
        peak_rss_bytes: run.peak_rss_bytes,
        peak_heap_bytes: run.peak_heap_bytes,
        max_escalation_ratio: run
            .docs
            .iter()
            .filter_map(|d| d.stats.as_ref())
            .map(|s| {
                if s.candidates == 0 {
                    0.0
                } else {
                    s.escalated as f64 / s.candidates as f64
                }
            })
            .fold(0.0, f64::max),
        errors: run
            .docs
            .iter()
            .filter_map(|d| {
                d.error
                    .as_ref()
                    .map(|e| format!("{}: {}", d.id, first_line(e)))
            })
            .collect(),
        unpriced_models: unpriced,
        cassette_misses: run.docs.iter().map(|d| d.cassette_misses).sum(),
        total_cost_usd: total_cost,
        ai_calls: run.docs.iter().map(|d| d.ai_calls).sum(),
    }
}

/// Local compute charged per allocation call. The virtual clock stands still while the
/// engine computes, so it counts only recorded model latency; local work is added from
/// the allocation count of the sequential memory run, which is the same on every run and
/// every machine. 100 ns is the slow end of what text and structured documents measured
/// on an Apple M-series release build (50-100 ns per allocation, 2-3 ms for a median
/// document), so the charge rounds latency up, never down.
pub const LOCAL_NS_PER_ALLOC: f64 = 100.0;

/// ffmpeg runs outside the allocator, in its own process, so audio and video documents
/// are charged from the ffmpeg work the memory run counted instead: a start-up cost per
/// run plus a decode cost per second of media the runs decoded. Both counts are the same
/// on every run and every machine. Measured on an Apple M-series machine with Homebrew
/// ffmpeg 9 over the 30 gold audio and video documents: `ffmpeg -version` alone takes
/// 20 ms; the release memory run spends 19-25 ms end to end on an 11-16 s mp3 (one run),
/// and one run that writes a 20 s mp4's keyframes and audio track together takes 34-39 ms
/// (two separate runs took 55-64 ms). 20 ms + 1 ms per media second charges 31-36 ms for
/// that audio and 40 ms for that video, so like
/// `LOCAL_NS_PER_ALLOC` the charge rounds latency up, never down.
pub const FFMPEG_MS_PER_RUN: f64 = 20.0;
pub const FFMPEG_MS_PER_MEDIA_SEC: f64 = 1.0;

fn ffmpeg_ms(runs: u64, media_ms: u64) -> f64 {
    runs as f64 * FFMPEG_MS_PER_RUN + media_ms as f64 / 1000.0 * FFMPEG_MS_PER_MEDIA_SEC
}

/// Adds each document's local compute to its virtual-clock latency in the timed run: its
/// allocation count in the memory run times `LOCAL_NS_PER_ALLOC`, plus its ffmpeg work
/// (`ffmpeg_ms`).
fn charge_local_compute(run: &mut WorkerResult, memory_run: &WorkerResult) {
    let counts: HashMap<&str, &WorkerDoc> =
        memory_run.docs.iter().map(|d| (d.id.as_str(), d)).collect();
    let (mut alloc_ms, mut ff_ms) = (0.0, 0.0);
    let (mut total_allocs, mut ff_runs, mut ff_media_ms) = (0u64, 0u64, 0u64);
    for d in &mut run.docs {
        let Some(m) = counts.get(d.id.as_str()) else {
            continue;
        };
        let (a, f) = (
            local_compute_ms(m.allocs),
            ffmpeg_ms(m.ffmpeg_runs, m.ffmpeg_media_ms),
        );
        d.allocs = m.allocs;
        d.ffmpeg_runs = m.ffmpeg_runs;
        d.ffmpeg_media_ms = m.ffmpeg_media_ms;
        d.latency_ms += a + f;
        alloc_ms += a;
        ff_ms += f;
        total_allocs += m.allocs;
        ff_runs += m.ffmpeg_runs;
        ff_media_ms += m.ffmpeg_media_ms;
    }
    let wall_ms: f64 = memory_run.docs.iter().map(|d| d.latency_ms).sum();
    eprintln!(
        "  local compute: {total_allocs} allocations x {LOCAL_NS_PER_ALLOC} ns = {alloc_ms:.1} ms + {ff_runs} ffmpeg runs x {FFMPEG_MS_PER_RUN} ms + {:.1} s media x {FFMPEG_MS_PER_MEDIA_SEC} ms/s = {ff_ms:.1} ms charged on the virtual clock (memory run wall: {wall_ms:.1} ms)",
        ff_media_ms as f64 / 1000.0
    );
}

fn local_compute_ms(allocs: u64) -> f64 {
    allocs as f64 * LOCAL_NS_PER_ALLOC / 1e6
}

/// Safety net for a run without a memory run (no allocation counts): latency ratios divide
/// by at least one cassette tick (1 ms, the resolution latencies are recorded in).
const LATENCY_FLOOR_MS: f64 = 1.0;

fn latency_ratio(base_ms: f64, ms: f64) -> f64 {
    ratio(base_ms, ms.max(LATENCY_FLOOR_MS))
}

fn ratio(a: f64, b: f64) -> f64 {
    if b <= 0.0 {
        if a > 0.0 {
            f64::INFINITY
        } else {
            1.0
        }
    } else {
        a / b
    }
}

/// Conservative composite Quality Index Q vs a baseline:
///   Q = (UFR_base / max(UFR_cur, 3 / N_cur))
///       * ((1 - F1_ent_base) / max(1 - F1_ent_cur, 1e-4))
///       * ((1 - F1_rel_base) / max(1 - F1_rel_cur, 1e-4))
/// Uses the Rule-of-Three 95% upper confidence bound (3 / N) when observed UFR is 0,
/// so quality multipliers are statistically grounded and never divide by zero.
fn quality_index(
    base_ufr: f64,
    base_f1_ent: f64,
    base_f1_rel: f64,
    cur_ufr: f64,
    cur_output_facts: usize,
    cur_f1_ent: f64,
    cur_f1_rel: f64,
) -> f64 {
    let rule_of_three_ub = if cur_output_facts > 0 {
        3.0 / cur_output_facts as f64
    } else {
        1.0
    };
    let ufr_ub = cur_ufr.max(rule_of_three_ub);
    let ufr_gain = if base_ufr > 0.0 {
        base_ufr / ufr_ub
    } else {
        1.0
    };
    let ent_gain = (1.0 - base_f1_ent).max(1e-4) / (1.0 - cur_f1_ent).max(1e-4);
    let rel_gain = (1.0 - base_f1_rel).max(1e-4) / (1.0 - cur_f1_rel).max(1e-4);
    ufr_gain * ent_gain * rel_gain
}

fn load_baseline() -> Option<Baseline> {
    serde_json::from_slice(&std::fs::read(BASELINE_PATH).ok()?).ok()
}

fn load_baseline_v2() -> Option<Baseline> {
    serde_json::from_slice(&std::fs::read(BASELINE_V2_PATH).ok()?).ok()
}

fn write_json(path: &Path, v: &impl Serialize) {
    if let Some(p) = path.parent() {
        let _ = std::fs::create_dir_all(p);
    }
    // Write then rename: two benchmark runs at once (parallel checks) each leave a whole
    // file instead of interleaving their bytes into one.
    let tmp = path.with_extension(format!("{}.tmp", unique_suffix()));
    std::fs::write(&tmp, serde_json::to_vec_pretty(v).unwrap())
        .and_then(|_| std::fs::rename(&tmp, path))
        .unwrap_or_else(|e| die(&format!("write {}: {e}", path.display())));
}

/// `<pid>-<n>`: unique per process and per call, for scratch files under target/bench.
fn unique_suffix() -> String {
    static N: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    format!(
        "{}-{}",
        std::process::id(),
        N.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
    )
}

fn print_run(label: &str, m: &RunMetrics) {
    let a = &m.accuracy;
    println!("{label}");
    println!(
        "  UFR {:.4}% ({} of {} facts) | entities P {:.3} R {:.3} F1 {:.3} | relations P {:.3} R {:.3} F1 {:.3}",
        a.ufr * 100.0,
        a.unsupported,
        a.output_facts,
        a.entities.precision,
        a.entities.recall,
        a.entities.f1,
        a.relations.precision,
        a.relations.recall,
        a.relations.f1
    );
    println!(
        "  cost ${:.6}/doc (total ${:.4}, {} calls) | cold p50 {:.0} ms p95 {:.0} ms | peak heap {:.2} MiB (process RSS {:.1} MiB) | max escalation {:.1}%",
        m.cost_usd_per_doc,
        m.total_cost_usd,
        m.ai_calls,
        m.cold_p50_ms,
        m.cold_p95_ms,
        m.peak_heap_bytes as f64 / (1024.0 * 1024.0),
        m.peak_rss_bytes as f64 / (1024.0 * 1024.0),
        m.max_escalation_ratio * 100.0
    );
    println!(
        "  {:<11} {:>5} {:>8} {:>8} {:>8}",
        "category", "docs", "F1 ent", "F1 rel", "UFR"
    );
    for (cat, c) in &a.by_category {
        println!(
            "  {:<11} {:>5} {:>8.3} {:>8.3} {:>7.3}%",
            cat,
            c.docs,
            c.entities.f1,
            c.relations.f1,
            c.ufr * 100.0
        );
    }
}

// ---------------------------------------------------------------------------
// Modes
// ---------------------------------------------------------------------------

fn record(a: &Args) {
    if std::env::var("OPENROUTER_API_KEY")
        .map(|k| k.trim().is_empty())
        .unwrap_or(true)
    {
        die("OPENROUTER_API_KEY is not set: live cassette recording needs the real OpenRouter provider");
    }
    let mut remaining = a.budget_usd;
    let mut runs: Vec<(&str, &str, &str)> = Vec::new();
    if let Some(c) = a.candidate.as_deref() {
        runs.push((c, "dev", "full"));
        runs.push((c, "test", "full"));
    }
    if a.candidate.is_none() {
        if a.include_v1 {
            runs.push(("map_reduce_v1", "dev", "full"));
            runs.push(("map_reduce_v1", "test", "full"));
        }
        for strategy in COMPARE_STRATEGIES.iter().skip(1) {
            runs.push((strategy, "dev", "full"));
            runs.push((strategy, "test", "full"));
        }
        if a.ablations {
            for l in ABLATIONS {
                runs.push(("grounded_v2", "test", l));
            }
        }
    }
    println!(
        "Recording cassettes with the live provider (budget ${:.2})",
        a.budget_usd
    );
    for (strategy, split, lever) in runs {
        if remaining <= 0.0 {
            println!("  budget exhausted; stopping before {strategy}/{lever}/{split}");
            break;
        }
        let r = spawn_worker(
            a,
            strategy,
            split,
            lever,
            Some(remaining),
            None,
            split == "dev",
            true,
        );
        remaining -= r.live_spent_usd;
        let errors = r.docs.iter().filter(|d| d.error.is_some()).count();
        println!("  {strategy}/{lever}/{split}: spent ${:.4}, {} docs, {errors} errors, ${remaining:.4} left", r.live_spent_usd, r.docs.len());
    }
}

fn freeze_baseline_for(a: &Args, strategy: &str, path: &str) {
    let split = LoadedSplit::load(&a.gold, "test", SplitPurpose::Verdict)
        .unwrap_or_else(|e| die(&e.to_string()));
    let run = spawn_worker(a, strategy, "test", "full", None, None, false, false);
    let mut m = metrics(&split, &run, None);
    // Memory comes from a sequential run, where one document at a time owns the heap counter.
    let mem = spawn_worker(a, strategy, "test", "full", None, None, false, true);
    m.peak_heap_bytes = mem.peak_heap_bytes;
    m.peak_rss_bytes = mem.peak_rss_bytes;
    print_run(&format!("{strategy} (baseline candidate)"), &m);
    if m.cassette_misses > 0 || !m.unpriced_models.is_empty() {
        die(&format!(
            "cannot freeze the baseline: {} cassette misses, unpriced models {:?}. Record cassettes with --live first.",
            m.cassette_misses, m.unpriced_models
        ));
    }
    let table = PriceTable::frozen();
    let b = Baseline {
        ufr: m.accuracy.ufr,
        precision: m.precision,
        recall: m.recall,
        f1_entities: m.accuracy.entities.f1,
        f1_relations: m.accuracy.relations.f1,
        cost_usd_per_doc: m.cost_usd_per_doc,
        cold_p50_ms: m.cold_p50_ms,
        cold_p95_ms: m.cold_p95_ms,
        peak_rss_bytes: m.peak_rss_bytes,
        peak_heap_bytes: m.peak_heap_bytes,
        fact_count: m.accuracy.output_facts,
        detail: serde_json::json!({
            "strategy": strategy,
            "split": "test",
            "dataset_version": split.manifest.version,
            "price_snapshot": table.snapshot,
            "docs": run.docs.len(),
            "errors": m.errors,
            "entities": m.accuracy.entities,
            "relations": m.accuracy.relations,
            "unsupported": m.accuracy.unsupported,
            "by_category": m.accuracy.by_category,
            "frozen_at": chrono::Utc::now().to_rfc3339(),
        }),
    };
    write_json(Path::new(path), &b);
    println!("Froze {path}");
}

fn freeze_baseline(a: &Args) {
    freeze_baseline_for(a, "map_reduce_v1", BASELINE_PATH);
}

fn freeze_baseline_v2(a: &Args) {
    freeze_baseline_for(a, "grounded_v2", BASELINE_V2_PATH);
}

fn filter_by_threshold(outs: &[DocOutput], t: f32) -> Vec<DocOutput> {
    outs.iter()
        .map(|o| {
            let keep = |c: Option<f32>| c.unwrap_or(1.0) >= t;
            DocOutput {
                doc_id: o.doc_id.clone(),
                entities: o
                    .entities
                    .iter()
                    .filter(|e| keep(e.confidence))
                    .cloned()
                    .collect(),
                relations: o
                    .relations
                    .iter()
                    .filter(|r| {
                        keep(r.confidence) && keep(r.source.confidence) && keep(r.target.confidence)
                    })
                    .cloned()
                    .collect(),
            }
        })
        .collect()
}

/// Development diagnostics on the dev split only: per-category scores, cost, and the
/// per-fact diffs (tp/fp/fn) written to `--out`. Loads through `SplitPurpose::Tuning`,
/// which refuses the test split, so error analysis can never look at test documents.
fn dev_report(a: &Args) {
    let split = LoadedSplit::load(&a.gold, "dev", SplitPurpose::Tuning)
        .unwrap_or_else(|e| die(&e.to_string()));
    let run = spawn_worker(a, &a.strategy, "dev", "full", None, None, false, true);
    let m = metrics(&split, &run, None);
    let mut f1s = Vec::new();
    println!(
        "{:<10} {:>8} {:>8} {:>8} {:>8}",
        "category", "ent F1", "rel F1", "rel P", "rel R"
    );
    for (cat, c) in &m.accuracy.by_category {
        f1s.push(c.entities.f1);
        if c.relations.tp + c.relations.fn_ > 0 {
            f1s.push(c.relations.f1);
        }
        println!(
            "{:<10} {:>8.4} {:>8.4} {:>8.4} {:>8.4}  ent P {:.4} R {:.4}  unsupported {}",
            cat,
            c.entities.f1,
            c.relations.f1,
            c.relations.precision,
            c.relations.recall,
            c.entities.precision,
            c.entities.recall,
            c.unsupported
        );
    }
    println!(
        "dev mean F1 {:.4} over {} metrics, cost/doc ${:.6}, calls {}, misses {}, errors {}",
        f1s.iter().sum::<f64>() / f1s.len().max(1) as f64,
        f1s.len(),
        m.cost_usd_per_doc,
        m.ai_calls,
        m.cassette_misses,
        m.errors.len()
    );
    if let Some(out) = &a.out {
        let outs: Vec<DocOutput> = run.docs.iter().map(|d| d.output.clone()).collect();
        write_json(
            out,
            &serde_json::json!({ "diffs": m.accuracy.diffs, "outputs": outs,
                "cost": run.docs.iter().map(|d| (d.id.clone(), d.cost_usd, d.ai_calls)).collect::<Vec<_>>() }),
        );
    }
}

fn tune(a: &Args) {
    // Dev split only: LoadedSplit refuses anything else for SplitPurpose::Tuning.
    let split = LoadedSplit::load(&a.gold, "dev", SplitPurpose::Tuning)
        .unwrap_or_else(|e| die(&e.to_string()));
    let baseline = load_baseline().unwrap_or_else(|| {
        die("docs/baseline-v1.json is missing: freeze the baseline before tuning")
    });
    let target = baseline.ufr / 100.0;
    let run = spawn_worker(a, "grounded_v2", "dev", "full", None, Some(0.0), true, true);
    let outs: Vec<DocOutput> = run.docs.iter().map(|d| d.output.clone()).collect();
    let mut best: Option<(f32, f64, f64)> = None;
    let mut fallback: Option<(f32, f64, f64)> = None;
    println!("threshold  dev UFR    F1 ent  F1 rel");
    for step in 0..=19 {
        let t = step as f32 * 0.05;
        let m = metrics(&split, &run, Some(filter_by_threshold(&outs, t)));
        let f1 = m.accuracy.entities.f1.min(m.accuracy.relations.f1);
        println!(
            "  {t:.2}     {:.4}%  {:.3}   {:.3}",
            m.accuracy.ufr * 100.0,
            m.accuracy.entities.f1,
            m.accuracy.relations.f1
        );
        if best.is_none() && m.accuracy.ufr <= target {
            best = Some((t, m.accuracy.ufr, f1));
        }
        if fallback.map(|f| m.accuracy.ufr < f.1).unwrap_or(true) {
            fallback = Some((t, m.accuracy.ufr, f1));
        }
    }
    let (t, ufr, _) = best.or(fallback).unwrap();
    let body = format!(
        "# Output confidence threshold for the `grounded_v2` strategy.\n\
         # Written by `ontology_bench --tune`, which reads the gold dev split only and refuses\n\
         # the test split. `tuned = false` means the value is the untuned default.\n\
         confidence_threshold = {t:.2}\n\
         tuned = true\n\
         target_ufr = {target}\n\
         dev_ufr = {ufr}\n"
    );
    std::fs::write(CALIBRATION_PATH, body)
        .unwrap_or_else(|e| die(&format!("write calibration: {e}")));
    println!("Picked threshold {t:.2} on dev (UFR {:.4}%, target {:.4}%). Wrote {CALIBRATION_PATH}; rebuild to apply.", ufr * 100.0, target * 100.0);
}

/// The deterministic numbers of a verdict, kept in the repository so the docs can be
/// checked against them (`tests/docs_sync.rs`). Every field is reproduced exactly by a
/// rerun: timing comes from the virtual clock, process RSS and wall time are left out.
#[derive(Serialize)]
struct GoldResults {
    strategy: String,
    dataset_version: String,
    split: String,
    docs: usize,
    latency_clock: String,
    output_facts: usize,
    unsupported: usize,
    ufr: f64,
    f1_entities: f64,
    f1_relations: f64,
    cost_usd_per_doc: f64,
    ai_calls: u64,
    cold_p50_ms: f64,
    cold_p95_ms: f64,
    peak_heap_bytes: u64,
    efficiency_index_vs_v2: Option<f64>,
    efficiency_index_vs_v1: Option<f64>,
    quality_index_vs_v2: Option<f64>,
    quality_index_vs_v1: Option<f64>,
    passed: bool,
}

#[derive(Serialize)]
struct Verdict {
    passed: bool,
    failures: Vec<String>,
    baseline: Option<Baseline>,
    target_ufr: Option<f64>,
    multipliers: BTreeMap<String, f64>,
    efficiency_index: Option<f64>,
    quality_index_vs_v1: Option<f64>,
    quality_index_vs_v2: Option<f64>,
    grounded_v2: RunMetrics,
    calibration_tuned: bool,
}

fn verdict(a: &Args) {
    let started = Instant::now();
    let split = LoadedSplit::load(&a.gold, &a.split, SplitPurpose::Verdict)
        .unwrap_or_else(|e| die(&e.to_string()));
    let mut failures: Vec<String> = split.check_dataset();
    if a.split != "test" {
        failures.push(format!(
            "the verdict runs on the test split, not '{}'",
            a.split
        ));
    }
    let baseline = load_baseline();
    println!(
        "=== Gold benchmark: {} v{} / {} split ({} docs) ===",
        split.manifest.dataset_name,
        split.manifest.version,
        a.split,
        split.split.docs.len()
    );

    let mut run = spawn_worker(a, &a.strategy, &a.split, "full", None, None, false, false);

    // Determinism: a second, sequential replay must reproduce every non-timing number.
    // It is also the memory run: one document at a time owns the heap counter.
    let rerun = spawn_worker(a, &a.strategy, &a.split, "full", None, None, false, true);
    charge_local_compute(&mut run, &rerun);
    let mut m = metrics(&split, &run, None);
    let m2 = metrics(&split, &rerun, None);
    m.peak_heap_bytes = m2.peak_heap_bytes;
    m.peak_rss_bytes = m2.peak_rss_bytes;
    print_run(&format!("{} (replay, cold cache)", a.strategy), &m);
    let same = m.accuracy.ufr == m2.accuracy.ufr
        && m.accuracy.entities == m2.accuracy.entities
        && m.accuracy.relations == m2.accuracy.relations
        && (m.total_cost_usd - m2.total_cost_usd).abs() < 1e-12
        && m.ai_calls == m2.ai_calls;
    if !same {
        failures.push(
            "replay is not deterministic: a second run produced different accuracy or cost numbers"
                .into(),
        );
    }

    if m.cassette_misses > 0 {
        failures.push(format!(
            "{} cassette misses: record real model responses with `ontology_bench --live --budget-usd 5` (needs OPENROUTER_API_KEY)",
            m.cassette_misses
        ));
    }
    for e in m.errors.iter().take(5) {
        failures.push(format!("extraction error: {e}"));
    }
    if !m.unpriced_models.is_empty() {
        failures.push(format!(
            "models missing from bench/prices.toml: {:?}",
            m.unpriced_models
        ));
    }
    if m.max_escalation_ratio > 0.10 + 1e-9 {
        failures.push(format!(
            "escalation ratio {:.1}% exceeds 10% of candidates in a document",
            m.max_escalation_ratio * 100.0
        ));
    }

    let mut multipliers = BTreeMap::new();
    let mut e_index = None;
    let mut q_vs_v1 = None;
    let mut q_vs_v2 = None;
    let mut e_vs_v1 = None;
    let mut e_vs_v2 = None;
    let mut target_ufr = None;
    let baseline_v2 = load_baseline_v2();
    let active_baseline = if (a.strategy == "grounded_v3"
        || a.strategy == "grounded_v4"
        || a.strategy == "grounded_v5"
        || a.strategy == "grounded_v6"
        || a.strategy == "grounded_v7"
        || a.strategy == "grounded_v8"
        || a.strategy == "grounded_v9"
        || a.strategy == "grounded_v10"
        || a.strategy == "grounded_v11"
        || a.strategy == "grounded_v12")
        && baseline_v2.is_some()
    {
        ("v2", baseline_v2.as_ref())
    } else {
        ("v1", baseline.as_ref())
    };
    match active_baseline {
        (_, None) => failures.push(format!(
            "{BASELINE_PATH} is missing: freeze the baseline first"
        )),
        (bl_label, Some(b)) => {
            let target = b.ufr / 100.0;
            target_ufr = Some(target);
            if m.accuracy.ufr > target {
                failures.push(format!(
                    "UFR {:.4}% > target {:.4}% ({bl_label} baseline {:.4}% / 100)",
                    m.accuracy.ufr * 100.0,
                    target * 100.0,
                    b.ufr * 100.0
                ));
            }
            if bl_label == "v2" {
                for (label, f1, base) in [
                    ("entity", m.accuracy.entities.f1, b.f1_entities),
                    ("relation", m.accuracy.relations.f1, b.f1_relations),
                ] {
                    if f1 < base || f1 < 0.90 {
                        failures.push(format!(
                            "{label} F1 {f1:.3} must be >= max(v2 baseline {base:.3}, 0.90)"
                        ));
                    }
                }
            } else {
                for (label, f1, base) in [
                    ("entity", m.accuracy.entities.f1, b.f1_entities),
                    ("relation", m.accuracy.relations.f1, b.f1_relations),
                ] {
                    if f1 < base + 0.10 || f1 < 0.85 {
                        failures.push(format!(
                            "{label} F1 {f1:.3} must be >= max(baseline {base:.3} + 0.10, 0.85)"
                        ));
                    }
                }
            }
            if bl_label == "v1" {
                if target <= 0.0 {
                    failures.push("baseline UFR is 0: a 100x lower UFR cannot be demonstrated (rule of three needs a positive target)".into());
                } else {
                    let need = (3.0 / target).ceil() as usize;
                    if m.accuracy.output_facts < need {
                        failures.push(format!("rule of three: {} output facts < 3 / target UFR = {need}; enlarge the test set", m.accuracy.output_facts));
                    }
                }
            }
            let c = ratio(b.cost_usd_per_doc, m.cost_usd_per_doc);
            let l = latency_ratio(b.cold_p50_ms, m.cold_p50_ms);
            if b.peak_heap_bytes == 0 {
                failures.push(format!(
                    "{bl_label} baseline has no peak_heap_bytes: re-freeze it"
                ));
            }
            let mm = ratio(b.peak_heap_bytes as f64, m.peak_heap_bytes as f64);
            multipliers.insert("cost".into(), c);
            multipliers.insert("latency_p50".into(), l);
            multipliers.insert(
                "latency_p95".into(),
                latency_ratio(b.cold_p95_ms, m.cold_p95_ms),
            );
            multipliers.insert("memory".into(), mm);
            multipliers.insert(
                "process_rss".into(),
                ratio(b.peak_rss_bytes as f64, m.peak_rss_bytes as f64),
            );
            multipliers.insert("ufr".into(), ratio(b.ufr, m.accuracy.ufr));
            let e = c * l * mm;
            e_index = Some(e);
            if bl_label == "v1" {
                e_vs_v1 = Some(e);
            } else {
                e_vs_v2 = Some(e);
            }
            for (k, v) in [("cost", c), ("latency", l), ("memory", mm)] {
                if v < 2.0 {
                    failures.push(format!("{k} improvement vs {bl_label} {v:.2}x < 2x"));
                }
            }
            if e < 100.0 {
                failures.push(format!("efficiency index E vs {bl_label} = {e:.1} < 100"));
            }
            let q_active = quality_index(
                b.ufr,
                b.f1_entities,
                b.f1_relations,
                m.accuracy.ufr,
                m.accuracy.output_facts,
                m.accuracy.entities.f1,
                m.accuracy.relations.f1,
            );
            if bl_label == "v2" {
                q_vs_v2 = Some(q_active);
            } else {
                q_vs_v1 = Some(q_active);
            }
            multipliers.insert("quality_index".into(), q_active);
            println!(
                "vs {bl_label} baseline: UFR {:.1}x lower | F1 ent {:+.3} | F1 rel {:+.3} | cost {:.1}x | p50 {:.1}x | heap {:.1}x | E = {:.1} | Q = {:.1}x",
                ratio(b.ufr, m.accuracy.ufr),
                m.accuracy.entities.f1 - b.f1_entities,
                m.accuracy.relations.f1 - b.f1_relations,
                c,
                l,
                mm,
                e,
                q_active
            );
            if bl_label == "v2" {
                if let Some(b1) = baseline.as_ref() {
                    let c1 = ratio(b1.cost_usd_per_doc, m.cost_usd_per_doc);
                    let l1 = latency_ratio(b1.cold_p50_ms, m.cold_p50_ms);
                    let m1 = ratio(b1.peak_heap_bytes as f64, m.peak_heap_bytes as f64);
                    let e1 = c1 * l1 * m1;
                    e_vs_v1 = Some(e1);
                    let q1 = quality_index(
                        b1.ufr,
                        b1.f1_entities,
                        b1.f1_relations,
                        m.accuracy.ufr,
                        m.accuracy.output_facts,
                        m.accuracy.entities.f1,
                        m.accuracy.relations.f1,
                    );
                    q_vs_v1 = Some(q1);
                    println!(
                        "vs v1 baseline: UFR {:.1}x lower | F1 ent {:+.3} | F1 rel {:+.3} | cost {:.1}x | p50 {:.1}x | heap {:.1}x | E = {:.1} | Q = {:.1}x",
                        ratio(b1.ufr, m.accuracy.ufr),
                        m.accuracy.entities.f1 - b1.f1_entities,
                        m.accuracy.relations.f1 - b1.f1_relations,
                        c1,
                        l1,
                        m1,
                        e1,
                        q1
                    );
                }
            }
        }
    }
    if !Calibration::frozen().tuned {
        println!("note: bench/calibration.toml holds the untuned default threshold; run --tune on dev after freezing the baseline");
    }

    let out_dir = PathBuf::from(OUT_DIR);
    write_json(&out_dir.join("accuracy-diff.json"), &m.accuracy.diffs);
    let mut slim = m.clone();
    slim.accuracy.diffs.clear();
    let v = Verdict {
        passed: failures.is_empty(),
        failures: failures.clone(),
        baseline,
        target_ufr,
        multipliers,
        efficiency_index: e_index,
        quality_index_vs_v1: q_vs_v1,
        quality_index_vs_v2: q_vs_v2,
        grounded_v2: slim,
        calibration_tuned: Calibration::frozen().tuned,
    };
    write_json(&out_dir.join("report.json"), &v);
    let results = GoldResults {
        strategy: a.strategy.clone(),
        dataset_version: split.manifest.version.clone(),
        split: a.split.clone(),
        docs: split.split.docs.len(),
        latency_clock: format!(
            "virtual: recorded cassette latency on the critical path + {LOCAL_NS_PER_ALLOC} ns of local compute per allocation + ffmpeg at {FFMPEG_MS_PER_RUN} ms per run and {FFMPEG_MS_PER_MEDIA_SEC} ms per decoded media second"
        ),
        output_facts: m.accuracy.output_facts,
        unsupported: m.accuracy.unsupported,
        ufr: m.accuracy.ufr,
        f1_entities: m.accuracy.entities.f1,
        f1_relations: m.accuracy.relations.f1,
        cost_usd_per_doc: m.cost_usd_per_doc,
        ai_calls: m.ai_calls,
        cold_p50_ms: m.cold_p50_ms,
        cold_p95_ms: m.cold_p95_ms,
        peak_heap_bytes: m.peak_heap_bytes,
        efficiency_index_vs_v2: e_vs_v2,
        efficiency_index_vs_v1: e_vs_v1,
        quality_index_vs_v2: q_vs_v2,
        quality_index_vs_v1: q_vs_v1,
        passed: failures.is_empty(),
    };
    let results_dir = if a.check { OUT_DIR } else { RESULTS_DIR };
    let results_path = PathBuf::from(results_dir).join(format!("{}.json", a.strategy));
    write_json(&results_path, &results);
    println!(
        "{} cold latency (virtual clock): p50 {:.0} ms p95 {:.0} ms | results: {}",
        a.strategy,
        m.cold_p50_ms,
        m.cold_p95_ms,
        results_path.display()
    );
    println!("Per-fact diffs: target/bench/accuracy-diff.json | report: target/bench/report.json | {:.1}s", started.elapsed().as_secs_f64());

    if failures.is_empty() {
        println!("Gold checks: PASS");
    } else {
        eprintln!("Gold checks: FAIL");
        for f in &failures {
            eprintln!("  - {f}");
        }
        if a.check {
            std::process::exit(1);
        }
    }
}

fn ablations(a: &Args) {
    let split = LoadedSplit::load(&a.gold, "test", SplitPurpose::Verdict)
        .unwrap_or_else(|e| die(&e.to_string()));
    let mut rows = Vec::new();
    for lever in std::iter::once("full").chain(ABLATIONS) {
        let run = spawn_worker(
            a,
            "grounded_v2",
            "test",
            lever,
            None,
            None,
            false,
            a.no_latency,
        );
        let m = metrics(&split, &run, None);
        println!(
            "{lever:<14} UFR {:.4}%  F1 ent {:.3}  F1 rel {:.3}  ${:.6}/doc  p50 {:.0} ms  heap {:.2} MiB  misses {}",
            m.accuracy.ufr * 100.0,
            m.accuracy.entities.f1,
            m.accuracy.relations.f1,
            m.cost_usd_per_doc,
            m.cold_p50_ms,
            m.peak_heap_bytes as f64 / 1048576.0,
            m.cassette_misses
        );
        let mut slim = m.clone();
        slim.accuracy.diffs.clear();
        rows.push(serde_json::json!({ "lever": lever, "metrics": slim }));
    }
    write_json(&PathBuf::from(OUT_DIR).join("ablations.json"), &rows);
}

const COMPARE_STRATEGIES: [&str; 17] = [
    "map_reduce_v1",
    "grounded_v2",
    "grounded_v3",
    "grounded_v4",
    "grounded_v5",
    "grounded_v6",
    "grounded_v7",
    "grounded_v8",
    "grounded_v9",
    "grounded_v10",
    "grounded_v11",
    "grounded_v12",
    "grounded_v13",
    "grounded_v14",
    "grounded_v15",
    "grounded_v16",
    "grounded_v17",
];
const COMPARE_PATH: &str = "docs/open-benchmark.json";

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct CompareCell {
    docs: usize,
    gold_entities: usize,
    gold_relations: usize,
    entities: ontology_engine::bench::accuracy::Prf,
    /// Boundary-relaxed entity match: same type and one name contains the other
    /// ("박씨" for gold "박", "Rihanna" for "Barbadian singer Rihanna").
    entities_relaxed: ontology_engine::bench::accuracy::Prf,
    /// None when the category has no gold relations (entity-only benchmarks).
    relations: Option<ontology_engine::bench::accuracy::Prf>,
    output_facts: usize,
    unsupported: usize,
    ufr: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct CompareRow {
    strategy: String,
    ai_calls: u64,
    cost_usd_per_doc: f64,
    by_category: BTreeMap<String, CompareCell>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct CompareReport {
    dataset_name: String,
    dataset_version: String,
    split: String,
    price_snapshot: String,
    rows: Vec<CompareRow>,
}

fn prf(tp: usize, fp: usize, fn_: usize) -> ontology_engine::bench::accuracy::Prf {
    let precision = if tp + fp == 0 {
        0.0
    } else {
        tp as f64 / (tp + fp) as f64
    };
    let recall = if tp + fn_ == 0 {
        0.0
    } else {
        tp as f64 / (tp + fn_) as f64
    };
    let f1 = if precision + recall == 0.0 {
        0.0
    } else {
        2.0 * precision * recall / (precision + recall)
    };
    ontology_engine::bench::accuracy::Prf {
        tp,
        fp,
        fn_,
        precision,
        recall,
        f1,
    }
}

/// Entity P/R/F1 per category where a prediction matches an unmatched gold entity of the
/// same type when either normalized name contains the other (spaces ignored).
fn relaxed_entities(
    gold: &[GoldDoc],
    outputs: &[DocOutput],
) -> BTreeMap<String, ontology_engine::bench::accuracy::Prf> {
    use ontology_engine::pipeline::grounded_v2::verify::normalize;
    let key = |s: &str| normalize(s).replace(' ', "");
    let mut counts: BTreeMap<String, (usize, usize, usize)> = BTreeMap::new();
    for g in gold {
        let c = counts.entry(g.category.clone()).or_default();
        let Some(out) = outputs.iter().find(|o| o.doc_id == g.id) else {
            c.2 += g.entities.len();
            continue;
        };
        let gold_names: Vec<Vec<String>> = g
            .entities
            .iter()
            .map(|e| {
                std::iter::once(&e.name)
                    .chain(&e.aliases)
                    .map(|n| key(n))
                    .filter(|n| !n.is_empty())
                    .collect()
            })
            .collect();
        let mut matched = vec![false; g.entities.len()];
        for e in &out.entities {
            let names: Vec<String> = std::iter::once(&e.name)
                .chain(&e.aliases)
                .map(|n| key(n))
                .filter(|n| !n.is_empty())
                .collect();
            let hit = (0..g.entities.len()).find(|&i| {
                !matched[i]
                    && g.entities[i].ty == e.ty
                    && gold_names[i].iter().any(|gn| {
                        names
                            .iter()
                            .any(|n| n.contains(gn.as_str()) || gn.contains(n.as_str()))
                    })
            });
            match hit {
                Some(i) => {
                    matched[i] = true;
                    c.0 += 1;
                }
                None => c.1 += 1,
            }
        }
        c.2 += matched.iter().filter(|m| !**m).count();
    }
    counts
        .into_iter()
        .map(|(k, (tp, fp, fn_))| (k, prf(tp, fp, fn_)))
        .collect()
}

fn round6(v: f64) -> f64 {
    (v * 1e6).round() / 1e6
}

/// Replays every strategy on one gold manifest (offline cassettes) and reports entity and
/// relation P/R/F1 per category. `--write` stores the result; `--check` fails on missing
/// cassettes, extraction errors, or numbers that drift from the stored result.
fn compare(a: &Args) {
    let started = Instant::now();
    let split = LoadedSplit::load(&a.gold, &a.split, SplitPurpose::Verdict)
        .unwrap_or_else(|e| die(&e.to_string()));
    let mut failures = split.check_dataset();
    println!(
        "=== Strategy comparison: {} v{} / {} split ({} docs) ===",
        split.manifest.dataset_name,
        split.manifest.version,
        a.split,
        split.split.docs.len()
    );
    let mut gold_counts: BTreeMap<String, (usize, usize)> = BTreeMap::new();
    for d in &split.split.docs {
        let c = gold_counts.entry(d.category.clone()).or_default();
        c.0 += d.entities.len();
        c.1 += d.relations.len();
    }
    let mut rows = Vec::new();
    for strategy in COMPARE_STRATEGIES {
        let run = spawn_worker(a, strategy, &a.split, "full", None, None, false, true);
        let m = metrics(&split, &run, None);
        let outs: Vec<DocOutput> = run.docs.iter().map(|d| d.output.clone()).collect();
        let relaxed = relaxed_entities(&split.split.docs, &outs);
        if m.cassette_misses > 0 {
            failures.push(format!(
                "{strategy}: {} cassette misses (record with --live --include-v1 --gold {})",
                m.cassette_misses,
                a.gold.display()
            ));
        }
        for e in m.errors.iter().take(3) {
            failures.push(format!("{strategy}: extraction error: {e}"));
        }
        let by_category = m
            .accuracy
            .by_category
            .iter()
            .map(|(cat, c)| {
                let (ge, gr) = gold_counts.get(cat).copied().unwrap_or_default();
                let round = |p: ontology_engine::bench::accuracy::Prf| {
                    ontology_engine::bench::accuracy::Prf {
                        precision: round6(p.precision),
                        recall: round6(p.recall),
                        f1: round6(p.f1),
                        ..p
                    }
                };
                let cell = CompareCell {
                    docs: c.docs,
                    gold_entities: ge,
                    gold_relations: gr,
                    entities: round(c.entities),
                    entities_relaxed: round(relaxed.get(cat).copied().unwrap_or_default()),
                    relations: (gr > 0).then(|| round(c.relations)),
                    output_facts: c.output_facts,
                    unsupported: c.unsupported,
                    ufr: round6(c.ufr),
                };
                (cat.clone(), cell)
            })
            .collect();
        rows.push(CompareRow {
            strategy: strategy.to_string(),
            ai_calls: m.ai_calls,
            cost_usd_per_doc: round6(m.cost_usd_per_doc),
            by_category,
        });
    }
    let report = CompareReport {
        dataset_name: split.manifest.dataset_name.clone(),
        dataset_version: split.manifest.version.clone(),
        split: a.split.clone(),
        price_snapshot: PriceTable::frozen().snapshot.clone(),
        rows,
    };
    let cats: Vec<String> = gold_counts.keys().cloned().collect();
    for cat in &cats {
        let (ge, gr) = gold_counts[cat];
        println!(
            "\n[{cat}] {} docs, {ge} gold entities, {gr} gold relations",
            report.rows[0]
                .by_category
                .get(cat)
                .map(|c| c.docs)
                .unwrap_or(0)
        );
        println!(
            "  {:<14} {:>7} {:>7} {:>7} {:>9}   {:>7} {:>7} {:>7}   {:>8}",
            "strategy", "ent P", "ent R", "ent F1", "relaxed", "rel P", "rel R", "rel F1", "UFR"
        );
        for r in &report.rows {
            let Some(c) = r.by_category.get(cat) else {
                continue;
            };
            let rel = c
                .relations
                .map(|p| format!("{:>7.3} {:>7.3} {:>7.3}", p.precision, p.recall, p.f1))
                .unwrap_or_else(|| format!("{:>7} {:>7} {:>7}", "-", "-", "-"));
            println!(
                "  {:<14} {:>7.3} {:>7.3} {:>7.3} {:>9.3}   {}   {:>7.3}%",
                r.strategy,
                c.entities.precision,
                c.entities.recall,
                c.entities.f1,
                c.entities_relaxed.f1,
                rel,
                c.ufr * 100.0
            );
        }
    }
    println!();
    for r in &report.rows {
        println!(
            "  {:<14} {:>5} AI calls  ${:.6}/doc",
            r.strategy, r.ai_calls, r.cost_usd_per_doc
        );
    }
    if a.write_results {
        if failures.is_empty() {
            write_json(Path::new(COMPARE_PATH), &report);
            println!("Wrote {COMPARE_PATH}");
        } else {
            eprintln!("not writing {COMPARE_PATH}: the run has failures");
        }
    } else if a.check {
        match std::fs::read(COMPARE_PATH).ok().and_then(|b| serde_json::from_slice::<CompareReport>(&b).ok()) {
            None => failures.push(format!("{COMPARE_PATH} is missing or unreadable: run --compare --write")),
            Some(stored) if stored.dataset_name != report.dataset_name => {
                failures.push(format!("{COMPARE_PATH} holds {} results, not {}", stored.dataset_name, report.dataset_name))
            }
            Some(stored) if stored != report => failures.push(format!("replay differs from {COMPARE_PATH}: re-run --compare --write and update docs/benchmarks.md")),
            Some(_) => {}
        }
    }
    write_json(&PathBuf::from(OUT_DIR).join("compare.json"), &report);
    println!(
        "Report: target/bench/compare.json | {:.1}s",
        started.elapsed().as_secs_f64()
    );
    if failures.is_empty() {
        println!("Comparison checks: PASS");
    } else {
        eprintln!("Comparison checks: FAIL");
        for f in &failures {
            eprintln!("  - {f}");
        }
        if a.check {
            std::process::exit(1);
        }
    }
}

/// The benchmark a new version must win: the dev split of the public set (`datasets/open`,
/// 150 documents). The test split stays the reported number and never decides a promotion,
/// and `datasets/open-holdout` checks that it still generalizes.
const GATE_SPLIT: &str = "dev";
const GATE_SUITES: [(&str, &str, &str); 1] = [(
    "public",
    "datasets/open/manifest.json",
    "datasets/open/cassettes",
)];
const GATE_PATH: &str = "target/bench/gate.json";

#[derive(Debug, Clone, Serialize)]
struct GateSide {
    strategy: String,
    /// Mean of the headline F1s below: the number the candidate must raise.
    score: f64,
    /// `category entity` / `category relation` F1, relation only where gold has relations.
    f1: BTreeMap<String, f64>,
    ufr: f64,
    unsupported: usize,
    output_facts: usize,
    cost_usd_per_doc: f64,
}

#[derive(Debug, Clone, Serialize)]
struct GateSuite {
    suite: String,
    incumbent: GateSide,
    candidate: GateSide,
    passed: bool,
    failures: Vec<String>,
}

fn gate_side(
    a: &Args,
    split: &LoadedSplit,
    strategy: &str,
    failures: &mut Vec<String>,
) -> GateSide {
    let run = spawn_worker(a, strategy, &a.split, "full", None, None, false, true);
    let m = metrics(split, &run, None);
    if m.cassette_misses > 0 {
        failures.push(format!(
            "{strategy}: {} cassette misses; record them with --live --candidate {strategy} --gold {}",
            m.cassette_misses,
            a.gold.display()
        ));
    }
    for e in m.errors.iter().take(3) {
        failures.push(format!("{strategy}: extraction error: {e}"));
    }
    let mut gold_rels: BTreeMap<&str, usize> = BTreeMap::new();
    for d in &split.split.docs {
        *gold_rels.entry(d.category.as_str()).or_default() += d.relations.len();
    }
    let mut f1 = BTreeMap::new();
    for (cat, c) in &m.accuracy.by_category {
        f1.insert(format!("{cat} entity"), round6(c.entities.f1));
        if gold_rels.get(cat.as_str()).copied().unwrap_or(0) > 0 {
            f1.insert(format!("{cat} relation"), round6(c.relations.f1));
        }
    }
    let score = round6(f1.values().sum::<f64>() / f1.len().max(1) as f64);
    GateSide {
        strategy: strategy.to_string(),
        score,
        f1,
        ufr: round6(m.accuracy.ufr),
        unsupported: m.accuracy.unsupported,
        output_facts: m.accuracy.output_facts,
        cost_usd_per_doc: round6(m.cost_usd_per_doc),
    }
}

/// The acceptance gate for a new version. The candidate passes only when, on the public
/// benchmark (`datasets/open`), its headline score (mean of per-category entity and
/// relation F1) is strictly higher than the incumbent's, no headline F1 goes down, and it
/// emits no more unsupported facts. Exits 1 otherwise.
fn gate(a: &Args) {
    let started = Instant::now();
    let candidate = a
        .candidate
        .clone()
        .unwrap_or_else(|| die("--gate needs --candidate <strategy>"));
    let incumbent = a
        .incumbent
        .clone()
        .unwrap_or_else(|| ontology_engine::pipeline::DEFAULT_STRATEGY.to_string());
    if candidate == incumbent {
        die(&format!(
            "the candidate is already the incumbent ({incumbent}); pass --incumbent <previous version>"
        ));
    }
    println!("=== Version gate: {candidate} vs {incumbent} ===");
    let mut suites = Vec::new();
    for (name, gold, cassettes) in GATE_SUITES {
        let sa = Args {
            gold: PathBuf::from(gold),
            cassettes: PathBuf::from(cassettes),
            split: GATE_SPLIT.into(),
            ..a.clone()
        };
        let split = LoadedSplit::load(&sa.gold, &sa.split, SplitPurpose::Verdict)
            .unwrap_or_else(|e| die(&e.to_string()));
        let mut failures = split.check_dataset();
        let inc = gate_side(&sa, &split, &incumbent, &mut failures);
        let cand = gate_side(&sa, &split, &candidate, &mut failures);
        if cand.score <= inc.score {
            failures.push(format!(
                "{name}: score {:.6} is not higher than {incumbent}'s {:.6}",
                cand.score, inc.score
            ));
        }
        for (k, v) in &inc.f1 {
            let c = cand.f1.get(k).copied().unwrap_or(0.0);
            if c < *v {
                failures.push(format!("{name}: {k} F1 fell {v:.6} -> {c:.6}"));
            }
        }
        // Counted, not as a rate: dropping wrong facts shrinks the denominator and would
        // read as a higher rate with not one new unsupported fact.
        if cand.unsupported > inc.unsupported {
            failures.push(format!(
                "{name}: unsupported facts rose {} -> {}",
                inc.unsupported, cand.unsupported
            ));
        }
        println!(
            "\n[{name}] {} / {GATE_SPLIT} split ({} docs)",
            split.manifest.dataset_name,
            split.split.docs.len()
        );
        println!(
            "  {:<22} {:>14} {:>14} {:>9}",
            "metric", incumbent, candidate, "delta"
        );
        for (k, v) in &inc.f1 {
            let c = cand.f1.get(k).copied().unwrap_or(0.0);
            println!(
                "  {:<22} {:>14.3} {:>14.3} {:>+9.3}",
                format!("{k} F1"),
                v,
                c,
                c - v
            );
        }
        println!(
            "  {:<22} {:>14.4} {:>14.4} {:>+9.4}",
            "score",
            inc.score,
            cand.score,
            cand.score - inc.score
        );
        println!(
            "  {:<22} {:>14} {:>14}",
            "unsupported facts",
            format!("{} / {}", inc.unsupported, inc.output_facts),
            format!("{} / {}", cand.unsupported, cand.output_facts)
        );
        println!(
            "  {:<22} {:>14.6} {:>14.6}",
            "AI cost / doc ($)", inc.cost_usd_per_doc, cand.cost_usd_per_doc
        );
        suites.push(GateSuite {
            suite: name.to_string(),
            incumbent: inc,
            candidate: cand,
            passed: failures.is_empty(),
            failures,
        });
    }
    write_json(Path::new(GATE_PATH), &suites);
    let failures: Vec<&String> = suites.iter().flat_map(|s| &s.failures).collect();
    println!(
        "\nReport: {GATE_PATH} | {:.1}s",
        started.elapsed().as_secs_f64()
    );
    if failures.is_empty() {
        println!("Version gate: PASS ({candidate} beats {incumbent} on the public benchmark)");
    } else {
        eprintln!("Version gate: FAIL ({candidate} is not accepted)");
        for f in failures {
            eprintln!("  - {f}");
        }
        std::process::exit(1);
    }
}

pub async fn run(raw: &[String]) {
    let a = parse(raw);
    if a.worker {
        worker(&a).await;
    } else if a.live {
        record(&a);
    } else if a.freeze_baseline {
        freeze_baseline(&a);
    } else if a.freeze_baseline_v2 {
        freeze_baseline_v2(&a);
    } else if a.tune {
        tune(&a);
    } else if a.ablations {
        ablations(&a);
    } else if a.compare {
        compare(&a);
    } else if a.gate {
        gate(&a);
    } else if a.dev_report {
        dev_report(&a);
    } else {
        verdict(&a);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The ffmpeg charge for the gold set's media stays inside what ffmpeg measured on
    /// it (see `FFMPEG_MS_PER_RUN`): one normalize run for 11.3-15.6 s of mp3, and one
    /// run that decodes a 20 s mp4 once for its keyframes and audio track.
    #[test]
    fn ffmpeg_charge_matches_measured_ffmpeg_time() {
        for media_ms in [11_290, 15_560] {
            let ms = ffmpeg_ms(1, media_ms);
            assert!(
                (25.0..=36.0).contains(&ms),
                "audio {media_ms} ms -> {ms} ms"
            );
        }
        let video = ffmpeg_ms(1, 20_000);
        assert!((39.0..=45.0).contains(&video), "video -> {video} ms");
        assert_eq!(ffmpeg_ms(0, 0), 0.0, "documents without ffmpeg pay nothing");
    }

    #[test]
    fn ffmpeg_charge_lands_on_the_virtual_clock() {
        let doc = |id: &str, latency_ms, runs, media_ms| WorkerDoc {
            id: id.into(),
            latency_ms,
            ffmpeg_runs: runs,
            ffmpeg_media_ms: media_ms,
            ..Default::default()
        };
        let mut run = WorkerResult {
            docs: vec![doc("text", 0.0, 0, 0), doc("video", 10_000.0, 0, 0)],
            ..Default::default()
        };
        let memory = WorkerResult {
            docs: vec![doc("text", 3.0, 0, 0), doc("video", 45.0, 1, 20_000)],
            ..Default::default()
        };
        charge_local_compute(&mut run, &memory);
        assert_eq!(run.docs[0].latency_ms, 0.0);
        assert_eq!(run.docs[1].latency_ms, 10_040.0);
        assert_eq!(run.docs[1].ffmpeg_runs, 1);
    }
}
