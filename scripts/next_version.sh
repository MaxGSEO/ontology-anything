#!/usr/bin/env bash
# Ships the next extraction-strategy version, and only a better one.
#
# A candidate (say grounded_v13) becomes the default only when it beats the current default
# on the dev split of the public benchmarks (datasets/open/dev, 150 documents of Re-DocRED +
# KLUE-NER + CrossRE + RED-FM). The test split is what the README reports and never decides
# a promotion; datasets/open-holdout checks that the test numbers still generalize.
# Winning means a strictly higher mean per-category F1, no category F1 lower, and no more
# unsupported facts. See `gate` in src/bin/ontology_bench/gold_suite.rs.
#
#   scripts/next_version.sh gate <candidate> [incumbent]   exit 0 only when the candidate wins
#   scripts/next_version.sh promote <candidate>            gate, make it the default, rewrite docs/open-benchmark.json
#   scripts/next_version.sh verify [previous]              the default beats the previous version; docs,
#                                                          tables and figure match it
#   scripts/next_version.sh start                          new git worktree for a next-version attempt
#   scripts/next_version.sh finish [--handoff]             verify that worktree; merge it on success
#                                                          (or hand off with --handoff), throw it away otherwise
#   scripts/next_version.sh handoff                        verify that worktree without moving the current
#                                                          branch; keep the verified branch and write
#                                                          .worktrees/next-version.handoff for mission_create
#
# Everything replays recorded model responses offline. Only recording cassettes for a new
# candidate needs OPENROUTER_API_KEY:
#   target/release/ontology_bench --live --candidate grounded_v13 --budget-usd 2 \
#     --gold datasets/open/manifest.json --cassettes datasets/open/cassettes
set -euo pipefail

root="$(cd "$(dirname "$0")/.." && pwd)"
cd "$root"
bench="target/release/ontology_bench"
registry="src/pipeline/mod.rs"
wt_dir=".worktrees/next-version"

log() { echo "next_version: $*" >&2; }
die() { log "$*"; exit 1; }

build() { cargo build --release --quiet --bin ontology_bench >&2; }

default_strategy() {
  sed -n 's/^pub const DEFAULT_STRATEGY: &str = "\(.*\)";/\1/p' "$registry"
}

# grounded_v6 -> grounded_v5
previous_of() {
  local name="$1" n
  n="${name##*_v}"
  [[ "$n" =~ ^[0-9]+$ && "$n" -gt 1 ]] || die "cannot tell the version before $name; pass it explicitly"
  echo "${name%_v*}_v$((n - 1))"
}

open_bench=(--gold datasets/open/manifest.json --cassettes datasets/open/cassettes)

cmd_gate() {
  local candidate="${1:?usage: gate <candidate> [incumbent]}" incumbent="${2:-}"
  build
  local args=(--gate --candidate "$candidate")
  [[ -n "$incumbent" ]] && args+=(--incumbent "$incumbent")
  log "gate: $candidate vs ${incumbent:-$(default_strategy)} on the dev split of the public benchmarks (datasets/open/dev)"
  "$bench" "${args[@]}"
}

cmd_promote() {
  local candidate="${1:?usage: promote <candidate>}" current
  current="$(default_strategy)"
  [[ "$candidate" != "$current" ]] || die "$candidate is already the default"
  grep -q "\"$candidate\"" src/bin/ontology_bench/gold_suite.rs ||
    die "$candidate is not in COMPARE_STRATEGIES (src/bin/ontology_bench/gold_suite.rs)"
  cmd_gate "$candidate" "$current" || die "rejected: $candidate does not beat $current on the dev split of the public benchmarks; the default stays $current"
  log "promote: default $current -> $candidate"
  sed -i.bak "s/^pub const DEFAULT_STRATEGY: &str = \"$current\";/pub const DEFAULT_STRATEGY: \&str = \"$candidate\";/" "$registry"
  rm -f "$registry.bak"
  [[ "$(default_strategy)" == "$candidate" ]] || die "could not rewrite DEFAULT_STRATEGY in $registry"
  build
  "$bench" --compare --write "${open_bench[@]}" >&2
  cat >&2 <<EOF
next_version: $candidate is the default. Bench record rewritten:
  docs/open-benchmark.json
Now update by hand, then run 'scripts/next_version.sh verify':
  - README.md: strategy count in the header table, Swap anything table, the curl example, the scores at the top and Benchmarks summary
  - scripts/render_benchmark_chart.py: redraws the README chart from docs/open-benchmark.json
  - docs/how-it-works.md, docs/benchmarks.md (public benchmark table), examples in docs/
  - docs/benchmark-results.md section 0-open
  - skills/ontology-anything/SKILL.md
  - docs/how-it-works.html, then scripts/render_how_it_works.sh
  - tests/docs_sync.rs: the stages the new default must show
EOF
}

cmd_verify() {
  local current previous
  current="$(default_strategy)"
  previous="${1:-$(previous_of "$current")}"
  log "verify: default $current against $previous"
  cmd_gate "$current" "$previous"
  "$bench" --compare --check "${open_bench[@]}" >/dev/null 2>&1 ||
    die "docs/open-benchmark.json is stale: run 'scripts/next_version.sh promote' or --compare --write"
  python3 scripts/check_open_bench_readme.py >&2
  [[ "$(shasum -a 256 docs/how-it-works.html | cut -d' ' -f1)" == "$(cat docs/assets/how-it-works.sha256 2>/dev/null)" ]] ||
    die "docs/assets/how-it-works-*.png were not rendered from the current docs/how-it-works.html: run scripts/render_how_it_works.sh"
  python3 - <<'PY' >&2 || die "docs/assets/how-it-works-{light,dark}.png failed dimension/theme verification"
import hashlib, struct, sys, zlib

def read_png_info(path):
    data = open(path, "rb").read()
    assert data[:8] == b"\x89PNG\r\n\x1a\n", f"not a PNG: {path}"
    w, h, bit_depth, color_type = struct.unpack(">IIBB", data[16:26])
    idat = bytearray()
    pos = 8
    while pos < len(data):
        length = struct.unpack(">I", data[pos:pos+4])[0]
        ctype = data[pos+4:pos+8]
        if ctype == b"IDAT":
            idat.extend(data[pos+8:pos+8+length])
        pos += 12 + length
    raw = zlib.decompress(bytes(idat))
    bpp = 4 if color_type == 6 else (3 if color_type == 2 else 1)
    r, g, b = (raw[1], raw[2], raw[3]) if bpp >= 3 else (raw[1], raw[1], raw[1])
    lum = 0.299 * r + 0.587 * g + 0.114 * b
    return w, h, lum, hashlib.sha256(data).hexdigest()

lw, lh, llum, lsha = read_png_info("docs/assets/how-it-works-light.png")
dw, dh, dlum, dsha = read_png_info("docs/assets/how-it-works-dark.png")
assert (lw, lh) in ((1600, 1000), (3200, 2000)), f"bad light PNG size: {lw}x{lh}"
assert (dw, dh) in ((1600, 1000), (3200, 2000)), f"bad dark PNG size: {dw}x{dh}"
assert (lw, lh) == (dw, dh), f"light/dark PNG size mismatch: {lw}x{lh} vs {dw}x{dh}"
assert lsha != dsha, "light and dark PNGs are identical (same SHA-256)"
assert llum > 200, f"light PNG top-left pixel not light (lum={llum:.1f})"
assert dlum < 50, f"dark PNG top-left pixel not dark (lum={dlum:.1f})"
PY
  cargo test --quiet --test docs_sync >&2 || die "README, docs, skill, figure or results page does not match $current"
  log "verify: PASS ($current beats $previous; docs, tables and figure match)"
}

cmd_start() {
  local ts branch
  ts="$(date +%Y%m%d-%H%M%S)"
  branch="next-version-$ts"
  if git show-ref --verify --quiet "refs/heads/$branch"; then
    branch="next-version-$ts-$$"
  fi
  if [[ -d "$wt_dir" ]]; then
    git worktree remove --force "$wt_dir"
  fi
  rm -f "$wt_dir.handoff"
  mkdir -p "$(dirname "$wt_dir")"
  git worktree add -q -b "$branch" "$wt_dir" HEAD
  git rev-parse HEAD >"$wt_dir.base"
  log "start: $wt_dir on branch $branch (default is $(default_strategy))"
  echo "$root/$wt_dir"
}

cmd_finish() {
  if [[ "${1:-}" == "--handoff" ]]; then
    shift
    cmd_handoff "$@"
    return
  fi
  [[ -d "$wt_dir" ]] || die "finish: no attempt at $wt_dir; run 'start' first"
  local branch base before after ok=0
  branch="$(git -C "$wt_dir" rev-parse --abbrev-ref HEAD)"
  base="$(cat "$wt_dir.base")"
  before="$(default_strategy)"
  after="$(sed -n 's/^pub const DEFAULT_STRATEGY: &str = "\(.*\)";/\1/p' "$wt_dir/$registry")"
  if [[ "$after" == "$before" ]]; then
    log "finish: the attempt left the default at $before: nothing to accept"
  elif [[ -n "$(git -C "$wt_dir" status --porcelain)" ]]; then
    log "finish: the attempt has uncommitted changes: rejected"
  elif [[ "$(git -C "$wt_dir" rev-parse HEAD)" == "$base" ]]; then
    log "finish: the attempt made no commit: rejected"
  elif (cd "$wt_dir" && scripts/next_version.sh verify "$before"); then
    ok=1
  fi
  if [[ $ok -eq 1 ]]; then
    git merge --no-ff --no-edit -m "Merge $branch: $after becomes the default" "$branch"
    log "finish: accepted $after and merged $branch"
  fi
  git worktree remove --force "$wt_dir"
  rm -f "$wt_dir.base"
  git branch -D "$branch" >/dev/null 2>&1 || true
  [[ $ok -eq 1 ]] || die "finish: rejected; the default stays $before"
}

cmd_handoff() {
  [[ -d "$wt_dir" ]] || die "handoff: no attempt at $wt_dir; run 'start' first"
  local branch commit base before after ok=0
  branch="$(git -C "$wt_dir" rev-parse --abbrev-ref HEAD)"
  commit="$(git -C "$wt_dir" rev-parse HEAD)"
  base="$(cat "$wt_dir.base")"
  before="$(default_strategy)"
  after="$(sed -n 's/^pub const DEFAULT_STRATEGY: &str = "\(.*\)";/\1/p' "$wt_dir/$registry")"
  if [[ "$after" == "$before" ]]; then
    log "handoff: the attempt left the default at $before: nothing to accept"
  elif [[ -n "$(git -C "$wt_dir" status --porcelain)" ]]; then
    log "handoff: the attempt has uncommitted changes: rejected"
  elif [[ "$commit" == "$base" ]]; then
    log "handoff: the attempt made no commit: rejected"
  elif (cd "$wt_dir" && scripts/next_version.sh verify "$before"); then
    ok=1
  fi
  git worktree remove --force "$wt_dir"
  rm -f "$wt_dir.base"
  if [[ $ok -eq 1 ]]; then
    cat >"$wt_dir.handoff" <<EOF
branch=$branch
commit=$commit
base=$base
before=$before
after=$after
EOF
    log "handoff: verified $after on $branch ($commit); ready for mission_create (current branch unchanged)"
    cat "$wt_dir.handoff"
  else
    rm -f "$wt_dir.handoff"
    git branch -D "$branch" >/dev/null 2>&1 || true
    die "handoff: rejected; the default stays $before"
  fi
}

case "${1:-}" in
  gate) shift; cmd_gate "$@" ;;
  promote) shift; cmd_promote "$@" ;;
  verify) shift; cmd_verify "$@" ;;
  start) shift; cmd_start "$@" ;;
  finish) shift; cmd_finish "$@" ;;
  handoff) shift; cmd_handoff "$@" ;;
  *) sed -n '2,23p' "$0" | sed 's/^# \{0,1\}//'; exit 2 ;;
esac
