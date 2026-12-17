#!/bin/sh
# Preconquer runs this before it merges a mission into the branch that is pushed to main: the mission
# merges only when every required check of .github/workflows/ci.yml passes (scripts/check_ci.sh).
# Without this file Preconquer ran each mission's own criteria only, and main's CI failed for days
# while merges kept landing.
set -u
cd "$(dirname "$0")/.." || exit 1
# A git hook or alias exports these; cargo tests that run git in scratch folders must not inherit them.
unset GIT_DIR GIT_WORK_TREE GIT_INDEX_FILE GIT_COMMON_DIR GIT_PREFIX
exec bash scripts/check_ci.sh
