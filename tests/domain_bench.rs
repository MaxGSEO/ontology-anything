//! User-schema accuracy on five domains (contracts, orders and products, research papers,
//! medical records, meeting notes), replayed from recorded responses with no network.
//!
//! The current code must beat the frozen baseline (the schema-driven path before it was
//! tuned) on mean relation F1 without a higher unsupported-fact rate, and must reproduce
//! the numbers published in `docs/domain-bench.json` (docs/benchmarks.md quotes them).

use std::path::Path;

use ontology_engine::bench::domains::{self, DEFAULT_MANIFEST, RESULTS_PATH};
use ontology_engine::provider::cassette::CassetteMode;

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn user_schemas_beat_the_frozen_baseline_on_five_domains() {
    std::env::remove_var("OPENROUTER_API_KEY");
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let manifest = root.join(DEFAULT_MANIFEST);
    let report = domains::run(&manifest, CassetteMode::Replay)
        .await
        .expect("domain bench runs");
    println!("{}", domains::render(&report));
    assert_eq!(
        report.cassette_misses, 0,
        "cassette misses: record with `ontology_bench --domains --live`"
    );
    assert!(report.errors.is_empty(), "errors: {:?}", report.errors);
    assert_eq!(report.domains.len(), 5, "five domains");

    let baseline =
        domains::load_report(&domains::baseline_path(&manifest).unwrap()).expect("baseline file");
    println!(
        "baseline ({:?}):\n{}",
        baseline.measured_at,
        domains::render(&baseline)
    );
    assert!(
        report.mean_relation_f1 > baseline.mean_relation_f1,
        "mean relation F1 {:.4} does not beat the baseline {:.4}",
        report.mean_relation_f1,
        baseline.mean_relation_f1
    );
    assert!(
        report.ufr <= baseline.ufr,
        "unsupported-fact rate {:.4} is above the baseline {:.4}",
        report.ufr,
        baseline.ufr
    );

    let published = domains::load_report(&root.join(RESULTS_PATH)).expect("published results");
    assert_eq!(
        published, report,
        "{RESULTS_PATH} drifts from the replayed run; refresh it with `ontology_bench --domains --write-results`"
    );
}
