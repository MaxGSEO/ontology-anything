//! The merge gate and CI run the same checks. Every cargo command a CI job runs is also run
//! by `scripts/check_ci.sh`, which Preconquer runs before a mission merges into the branch
//! pushed to main. Main's CI failed on every push for days while merges only ran rustfmt and
//! clippy; this test fails as soon as CI gains a check the gate does not run.

use std::path::Path;

fn read(rel: &str) -> String {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join(rel);
    std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()))
}

/// Every `cargo ...` command line of the workflow, with any output redirect dropped.
fn ci_cargo_commands(workflow: &str) -> Vec<String> {
    workflow
        .lines()
        .map(|l| l.trim())
        .map(|l| l.strip_prefix("- ").unwrap_or(l))
        .map(|l| l.strip_prefix("run:").map(str::trim).unwrap_or(l))
        .filter(|l| l.starts_with("cargo "))
        .map(|l| l.split(" > ").next().unwrap_or(l).trim().to_string())
        .collect()
}

/// CI commands the gate covers with a broader one, and why.
const COVERED: &[(&str, &str)] = &[
    (
        "cargo build --locked --all-targets",
        "clippy and cargo test build every target",
    ),
    (
        "cargo test --locked --test cli",
        "a subset of cargo test --locked --workspace (Windows runs only it)",
    ),
];

#[test]
fn the_gate_runs_every_cargo_command_ci_runs() {
    let workflow = read(".github/workflows/ci.yml");
    let gate = read("scripts/check_ci.sh");
    let commands = ci_cargo_commands(&workflow);
    assert!(
        commands.len() >= 8,
        "expected the CI cargo commands, found {commands:?}"
    );
    let missing: Vec<&String> = commands
        .iter()
        .filter(|c| !COVERED.iter().any(|(k, _)| k == c))
        .filter(|c| !gate.contains(c.as_str()))
        .collect();
    assert!(
        missing.is_empty(),
        "scripts/check_ci.sh does not run these CI commands, so a change failing them could merge: {missing:?}"
    );
    for (cmd, why) in COVERED {
        assert!(
            commands.iter().any(|c| c == cmd),
            "COVERED names `{cmd}` ({why}) but ci.yml no longer runs it: drop it from the list"
        );
    }
}

#[test]
fn preconquer_runs_the_gate_before_and_after_a_merge() {
    for hook in [".preconquer/merge-check.sh", ".preconquer/merged-check.sh"] {
        let text = read(hook);
        assert!(
            text.contains("exec bash scripts/check_ci.sh"),
            "{hook} must run scripts/check_ci.sh"
        );
    }
    let gate = read("scripts/check_ci.sh");
    assert!(
        gate.contains("set -euo pipefail"),
        "the gate must stop at the first failing check"
    );
}

#[test]
fn ci_runs_on_every_push_to_main() {
    let workflow = read(".github/workflows/ci.yml");
    assert!(
        workflow.contains("push:\n    branches: [main]"),
        "CI must run on pushes to main"
    );
}
