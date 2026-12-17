//! The figure set and the verifier swap benchmark, replayed with no API key and no
//! network: `ontology_bench --verifiers` must run offline, reproduce the published
//! `docs/verifier-bench.json`, keep the default (`exact`) domain numbers equal to
//! `docs/domain-bench.json`, and find the facts only a chart states.

use std::path::Path;

use ontology_engine::bench::domains::{self, RESULTS_PATH};
use ontology_engine::bench::verifiers::{self, FIGURES_MANIFEST};
use ontology_engine::provider::cassette::CassetteMode;

fn root() -> &'static Path {
    Path::new(env!("CARGO_MANIFEST_DIR"))
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn verifier_swap_runs_offline_and_matches_the_published_table() {
    std::env::remove_var("OPENROUTER_API_KEY");
    let report = verifiers::run(&verifiers::default_manifests(root()), CassetteMode::Replay)
        .await
        .expect("verifier bench runs");
    println!("{}", verifiers::render(&report));
    assert_eq!(report.cassette_misses, 0);
    assert!(report.errors.is_empty(), "{:?}", report.errors);
    assert_eq!(report.rows.len(), 6, "two suites x three verifiers");

    // The default verifier leaves the published domain numbers untouched.
    let published = domains::load_report(&root().join(RESULTS_PATH)).unwrap();
    let exact_domains = report
        .exact
        .iter()
        .find(|r| r.suite == published.suite)
        .unwrap();
    assert_eq!(exact_domains, &published, "exact changed the domain bench");

    let row = |suite: &str, v: &str| {
        report
            .rows
            .iter()
            .find(|r| r.suite == suite && r.verifier == v)
            .unwrap()
            .clone()
    };
    // Turning the check off never lowers the unsupported-fact rate.
    let (exact, off) = (row("domain-bench", "exact"), row("domain-bench", "off"));
    assert!(off.ufr >= exact.ufr, "{off:?} vs {exact:?}");

    let table = verifiers::load_report(&root().join(verifiers::RESULTS_PATH)).unwrap();
    assert_eq!(
        table.rows, report.rows,
        "docs/verifier-bench.json drifts; refresh with `ontology_bench --verifiers --write-results`"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn facts_only_a_chart_states_are_found() {
    std::env::remove_var("OPENROUTER_API_KEY");
    let manifest = root().join(FIGURES_MANIFEST);
    let report = domains::run(&manifest, CassetteMode::Replay).await.unwrap();
    println!("{}", domains::render(&report));
    assert!(report.errors.is_empty(), "{:?}", report.errors);
    assert_eq!(report.cassette_misses, 0);
    let charts = &report.domains[0];
    assert_eq!(charts.docs, 4);
    // 9 of the 16 gold entities and 7 of the 10 gold relations are only in a picture:
    // reading the page text alone caps recall at 7/16 and 3/10, below these bars.
    assert!(charts.entities.recall > 9.0 / 16.0, "{:?}", charts.entities);
    assert!(
        charts.relations.recall > 3.0 / 10.0,
        "{:?}",
        charts.relations
    );
}

#[test]
fn readme_quotes_the_recorded_verifier_table() {
    // The table sits in docs/benchmarks.md, the page the README links for every benchmark.
    let readme = std::fs::read_to_string(root().join("docs/benchmarks.md")).unwrap();
    let table = verifiers::load_report(&root().join(verifiers::RESULTS_PATH)).unwrap();
    for r in &table.rows {
        let v = if r.verifier == "exact" {
            "`exact` (default)".to_string()
        } else {
            format!("`{}`", r.verifier)
        };
        let row = format!(
            "| {v} | {:.3} | {:.3} | {:.2}% |",
            r.mean_entity_f1,
            r.mean_relation_f1,
            r.ufr * 100.0
        );
        assert!(
            readme.contains(&row),
            "docs/benchmarks.md misses {} {row}",
            r.suite
        );
    }
}
