#!/usr/bin/env bash
# The required checks of .github/workflows/ci.yml, run locally: every change runs them before it
# reaches main. Preconquer runs this before it merges a mission (.preconquer/merge-check.sh) and on
# the merged tree (.preconquer/merged-check.sh); the optional pre-push hook runs it too.
# tests/ci_gate.rs fails when ci.yml gains a cargo command this script does not run, so the two
# cannot drift apart again (main failed for days while merges only ran fmt and clippy).
set -euo pipefail

root="$(cd "$(dirname "$0")/.." && pwd)"
cd "$root"

began=$(date +%s)
step() {
  echo "[check_ci] $1 ($(($(date +%s) - began))s)" >&2
}
# A failed step names itself on the last line, the one the merge gate shows its agent.
trap 'rc=$?; [ "$rc" -eq 0 ] || echo "[check_ci] FAILED at: ${current:-setup} (exit $rc, $(($(date +%s) - began))s)"' EXIT

run() {
  current="$*"
  step "$current"
  "$@"
}

run cargo fmt --all --check
run cargo clippy --locked --workspace --all-targets -- -D warnings
run cargo clippy --locked -p ontology-anything --no-default-features --all-targets -- -D warnings
run cargo test --locked --workspace
run cargo check --locked -p ontology-anything --no-default-features

# CLI smoke test, writing its output outside the checkout.
tmp="$(mktemp -d "${TMPDIR:-/tmp}/oa-check-ci.XXXXXX")"
trap 'rc=$?; rm -rf "$tmp"; [ "$rc" -eq 0 ] || echo "[check_ci] FAILED at: ${current:-setup} (exit $rc, $(($(date +%s) - began))s)"' EXIT
run cargo run --locked --quiet -- doctor
current="cargo run --locked --quiet -- extract examples/team.csv --offline --schema examples/team.schema.yaml"
step "$current"
cargo run --locked --quiet -- extract examples/team.csv --offline --schema examples/team.schema.yaml >"$tmp/team.json"
test -s "$tmp/team.json"

# Benchmark gates against recorded model answers: accuracy, efficiency, schema robustness, and the
# public benchmark whose scores the README opens with, its baseline included.
run cargo run --locked --release --bin ontology_bench -- --accuracy --efficiency --check
run cargo run --locked --release --bin ontology_bench -- --schema-robustness --check
run cargo run --locked --release --bin ontology_bench -- --compare --gold datasets/open/manifest.json --cassettes datasets/open/cassettes --check

current=""
step "all CI checks passed"
