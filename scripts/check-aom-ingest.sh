#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
aom=${OA_AOM_ROOT:-../auto-ontology-mcp}
python=${OA_AOM_PYTHON:-$aom/.venv/bin/python}
scratch=$(mktemp -d)
trap 'rm -rf "$scratch"' EXIT
git -C "$aom" archive --output="$scratch/source.tar" 9ea0a513120e06e446b806ddc4c77acfe2d668ce src
tar -xf "$scratch/source.tar" -C "$scratch"
mkdir -p "$scratch/notes/Archive"
echo "See [[Alpha]]." > "$scratch/notes/Meeting.md"
echo "See [[Beta]]." > "$scratch/notes/Archive/Meeting.md"
extract() {
    input=$1
    shift
    cargo run --locked --offline --quiet --bin ontology-anything -- extract "$input" --offline -f auto_ontology_mcp "$@"
}
extract tests/fixtures/record_time/contracts.csv -m strict --schema tests/fixtures/record_time/schema.yaml > "$scratch/contracts.json"
uri=https://wiki.example.com/team
extract "$scratch/notes" --source-uri "$uri" > "$scratch/files.jsonl"
extract "$scratch/notes" --merge --title Reports --source-uri "$uri" > "$scratch/merged.json"
PYTHONPATH="$scratch/src" AUTO_ONTOLOGY_HOME="$scratch/store" "$python" scripts/check_aom_ingest.py "$scratch"
