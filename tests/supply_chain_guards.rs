//! Keeps the supply-chain fixes of PRs #1 and #3 from being undone by a stale `Cargo.lock` or a
//! workflow edit. A mission branch cut before those PRs could merge back an older lock file or an
//! unpinned action, and nothing else in the gate would notice: `cargo audit` runs only on GitHub.

use std::path::Path;

fn read(rel: &str) -> String {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join(rel);
    std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()))
}

fn parse_version(v: &str) -> Vec<u64> {
    v.split(['.', '-', '+'])
        .take(3)
        .map(|p| p.parse().unwrap_or(0))
        .collect()
}

/// Every version of `name` that `Cargo.lock` resolves.
fn locked_versions(lock: &str, name: &str) -> Vec<String> {
    let want = format!("name = \"{name}\"");
    let lines: Vec<&str> = lock.lines().collect();
    lines
        .windows(2)
        .filter(|w| w[0].trim() == want)
        .filter_map(|w| w[1].trim().strip_prefix("version = \""))
        .map(|v| v.trim_end_matches('"').to_string())
        .collect()
}

/// The lowest versions past the RustSec advisories PR #1 closed.
const MINIMUMS: &[(&str, &str)] = &[
    ("serde_json", "1.0.157"),
    ("quick-xml", "0.41.0"),
    ("serde", "1.0.230"),
];

#[test]
fn cargo_lock_keeps_the_patched_parser_versions() {
    let lock = read("Cargo.lock");
    for (name, min) in MINIMUMS {
        let found = locked_versions(&lock, name);
        assert!(!found.is_empty(), "{name} is missing from Cargo.lock");
        for v in &found {
            assert!(
                parse_version(v) >= parse_version(min),
                "Cargo.lock resolves {name} {v}, below {min} (RustSec fix from PR #1)"
            );
        }
    }
}

const WORKFLOWS: &[&str] = &[
    ".github/workflows/ci.yml",
    ".github/workflows/audit.yml",
    ".github/workflows/release.yml",
];

#[test]
fn every_workflow_action_is_pinned_to_a_commit_sha() {
    for wf in WORKFLOWS {
        for (i, line) in read(wf).lines().enumerate() {
            let line = line.trim().trim_start_matches("- ");
            let Some(target) = line.strip_prefix("uses:") else {
                continue;
            };
            let target = target.split('#').next().unwrap_or("").trim();
            if target.starts_with("./") {
                continue;
            }
            let sha = target.rsplit_once('@').map(|(_, r)| r).unwrap_or("");
            assert!(
                sha.len() == 40 && sha.bytes().all(|b| b.is_ascii_hexdigit()),
                "{wf}:{}: `{target}` is not pinned to a 40-character commit SHA",
                i + 1
            );
        }
    }
}

#[test]
fn audit_runs_and_releases_carry_signed_provenance() {
    let audit = read(".github/workflows/audit.yml");
    assert!(
        audit.contains("run: cargo audit"),
        "audit.yml no longer runs cargo audit"
    );
    let release = read(".github/workflows/release.yml");
    assert!(
        release.contains("actions/attest-build-provenance@"),
        "release.yml no longer attests build provenance"
    );
    assert!(
        release.contains("id-token: write"),
        "release.yml lost the id-token permission provenance signing needs"
    );
}

#[test]
fn locked_versions_reads_each_package_entry() {
    let lock = "[[package]]\nname = \"a\"\nversion = \"1.2.3\"\n\n[[package]]\nname = \"a\"\nversion = \"0.9.0\"\n";
    assert_eq!(locked_versions(lock, "a"), ["1.2.3", "0.9.0"]);
    assert!(parse_version("0.41.0") > parse_version("0.38.4"));
    assert!(parse_version("1.0.157") > parse_version("1.0.99"));
}
