#!/usr/bin/env bash
# Prepare and tag a semantic-versioned release for ontology-anything.
#
# Usage:
#   scripts/release.sh <version> [--push]
#
# Example:
#   scripts/release.sh 0.1.1
#   scripts/release.sh 0.1.1 --push
set -euo pipefail

usage() {
  echo "Usage: $0 <version> [--push]" >&2
  echo "Example: $0 0.1.1 --push" >&2
  exit 2
}

die() {
  echo "release: $*" >&2
  exit 1
}

[[ $# -ge 1 && $# -le 2 ]] || usage

version="$1"
push=0
if [[ $# -eq 2 ]]; then
  [[ "$2" == "--push" ]] || usage
  push=1
fi

semver_re='^[0-9]+\.[0-9]+\.[0-9]+(-[0-9A-Za-z.-]+)?(\+[0-9A-Za-z.-]+)?$'
[[ "$version" =~ $semver_re ]] || die "invalid SemVer version: '$version' (expected e.g. 0.1.1)"

tag="v${version}"
today="$(date +%Y-%m-%d)"

root="$(cd "$(dirname "$0")/.." && pwd)"
cd "$root"

if [[ -n "$(git status --porcelain)" ]]; then
  die "working tree is not clean; commit or stash changes first"
fi

if git rev-parse -q --verify "refs/tags/${tag}" >/dev/null; then
  die "tag ${tag} already exists"
fi

# Until the release commit exists, a failure puts every edited file back, so a failed
# run never leaves a half-bumped tree behind.
# Every workspace crate under crates/ moves with the release, so a new crate needs no edit here.
crate_manifests=(crates/*/Cargo.toml)
release_files=(Cargo.toml "${crate_manifests[@]}" .claude-plugin/plugin.json Cargo.lock CHANGELOG.md CITATION.cff README.md)
committed=0
restore() {
  local rc=$?
  if [[ "$committed" -eq 0 && "$rc" -ne 0 ]]; then
    echo "release: failed (exit $rc); restoring ${release_files[*]}" >&2
    git checkout -- "${release_files[@]}" 2>/dev/null || true
  fi
}
trap restore EXIT

python3 - "$version" "$today" "${crate_manifests[@]}" <<'PY'
import json
import re
import sys
from pathlib import Path

version, today = sys.argv[1], sys.argv[2]
crate_manifests = sys.argv[3:]
# The requirement on the workspace's own crates (oa-convert, oa-charset, oa-names, ...): `^major.minor`
# for a normal release. Cargo never matches a pre-release (`0.2.0-rc.1`) against `^0.2`,
# so a pre-release pins its full version.
core = version.split("+", 1)[0]
dep_req = core if "-" in core else ".".join(core.split(".")[:2])


def update_cargo_toml(path: Path) -> None:
    text = path.read_text(encoding="utf-8")
    pattern = re.compile(r'(\[package\][^\[]*?^version\s*=\s*")([^"]+)(")', re.MULTILINE | re.DOTALL)
    new_text, count = pattern.subn(rf"\g<1>{version}\g<3>", text, count=1)
    if count != 1:
        raise SystemExit(f"release: failed to update [package].version in {path}")
    # Every path dependency on a workspace crate moves with it.
    dep_pat = re.compile(
        r'^(oa-[a-z0-9-]+\s*=\s*\{\s*path\s*=\s*"[^"]+",\s*version\s*=\s*")([^"]+)(")',
        re.MULTILINE,
    )
    new_text = dep_pat.sub(rf"\g<1>{dep_req}\g<3>", new_text)
    path.write_text(new_text, encoding="utf-8")


for manifest in ["Cargo.toml", *crate_manifests]:
    update_cargo_toml(Path(manifest))

plugin_path = Path(".claude-plugin/plugin.json")
plugin = json.loads(plugin_path.read_text(encoding="utf-8"))
plugin["version"] = version
plugin_path.write_text(json.dumps(plugin, indent=2) + "\n", encoding="utf-8")

changelog_path = Path("CHANGELOG.md")
changelog = changelog_path.read_text(encoding="utf-8")
if "## [Unreleased]" not in changelog:
    raise SystemExit("release: CHANGELOG.md is missing '## [Unreleased]'")
if f"## [{version}]" in changelog:
    raise SystemExit(f"release: CHANGELOG.md already contains '## [{version}]'")

changelog = changelog.replace(
    "## [Unreleased]",
    f"## [Unreleased]\n\n## [{version}] - {today}",
    1,
)

repo_url = "https://github.com/gogoymh/ontology-anything"
unreleased_link_re = re.compile(
    r"^\[Unreleased\]:\s*(https://github\.com/[^/\s]+/[^/\s]+)/compare/(v\S+?)\.\.\.HEAD\s*$",
    re.MULTILINE,
)
match = unreleased_link_re.search(changelog)
if match:
    repo_url = match.group(1)
    prev_tag = match.group(2)
    replacement = (
        f"[Unreleased]: {repo_url}/compare/v{version}...HEAD\n"
        f"[{version}]: {repo_url}/compare/{prev_tag}...v{version}"
    )
    changelog = unreleased_link_re.sub(replacement, changelog, count=1)
else:
    changelog = changelog.rstrip() + (
        f"\n\n[Unreleased]: {repo_url}/compare/v{version}...HEAD\n"
        f"[{version}]: {repo_url}/releases/tag/v{version}\n"
    )

changelog_path.write_text(changelog, encoding="utf-8")


# The citation moves with the release: CITATION.cff (GitHub's "Cite this repository") and
# the README's Citation BibTeX name the same version, release date and year (key included).
def replace_once(path: Path, pattern: str, value: str) -> None:
    text = path.read_text(encoding="utf-8")
    new_text, count = re.subn(pattern, lambda m: m.group(1) + value, text, count=1, flags=re.MULTILINE)
    if count != 1:
        raise SystemExit(f"release: failed to update {pattern!r} in {path}")
    path.write_text(new_text, encoding="utf-8")


replace_once(Path("CITATION.cff"), r"^(version:\s*)\S+", version)
replace_once(Path("CITATION.cff"), r"^(date-released:\s*)\S+", today)
replace_once(Path("README.md"), r"^(  version = \{)[^}]*", version)
replace_once(Path("README.md"), r"^(  year    = \{)[^}]*", today[:4])
replace_once(Path("README.md"), r"^(@software\{ontologyanything)\d{4}", today[:4])
PY

cargo update --workspace --offline || cargo update --workspace

git add "${release_files[@]}"
git commit -m "chore(release): ${tag}"
committed=1
git tag -a "${tag}" -m "Release ${tag}"

echo "release: created commit and annotated tag ${tag}"
if [[ "$push" -eq 1 ]]; then
  git push origin HEAD
  git push origin "${tag}"
  echo "release: pushed commit and tag ${tag} to origin"
else
  echo "release: run 'git push origin HEAD && git push origin ${tag}' to publish"
fi
