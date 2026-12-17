#!/bin/sh
# Preconquer runs this on the merged tree right after a mission's merge commit lands, before the
# merge is accepted or pushed; a failure rolls the merge back. Two missions that each passed
# .preconquer/merge-check.sh can still break main together, so a merged tree that differs from the
# tree the mission was checked on runs the required CI checks again (scripts/check_ci.sh).
set -u
cd "$(dirname "$0")/.." || exit 1
unset GIT_DIR GIT_WORK_TREE GIT_INDEX_FILE GIT_COMMON_DIR GIT_PREFIX
graded="$(git rev-parse -q --verify HEAD^2 2>/dev/null || true)"
if [ -n "$graded" ] && [ "$(git rev-parse HEAD^{tree})" = "$(git rev-parse "$graded^{tree}")" ]; then
    echo "[merged-check] merged tree equals the checked mission tree ($graded); nothing new to check"
    exit 0
fi
echo "[merged-check] merged tree differs from the checked mission tree; running the CI checks" >&2
exec bash scripts/check_ci.sh
