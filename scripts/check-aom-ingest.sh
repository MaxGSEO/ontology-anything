#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
aom=${OA_AOM_ROOT:-../auto-ontology-mcp}
python=${OA_AOM_PYTHON:-$aom/.venv/bin/python}
scratch=$(mktemp -d)
trap 'rm -rf "$scratch"' EXIT
git -C "$aom" archive --output="$scratch/source.tar" 11ef290aa25fec908a95948caaa1760e9268c2a1 src
tar -xf "$scratch/source.tar" -C "$scratch"
mkdir -p "$scratch/notes/Archive" "$scratch/v1" "$scratch/v2"
echo "See [[Alpha]]." > "$scratch/notes/Meeting.md"
echo "See [[Beta]]." > "$scratch/notes/Archive/Meeting.md"
cat > "$scratch/v1/Manual.md" <<'EOF'
---
title: Operations Manual
---

## Overview
Short summary by Naru Sol linking to [[Runbook]] with token briefmarker.

## Escalation Procedure
Step 1 (token escalationbeacon): verify the primary telemetry feed in [[Runbook]] before paging the on-call engineer.
Step 2: capture the failing request identifier, timestamp, payload digest, and retry counter from the edge gateway log.
Step 3: compare the recorded schema fingerprint against the active store snapshot so transient cache warmups are ruled out.
Step 4: isolate the affected queue partition and pause background replay jobs while preserving every pending message frame.
Step 5: record the incident timeline, affected endpoints, and customer impact summary in the operations ledger entry.
Step 6: confirm recovery across three consecutive health probes before closing the escalation with tailmarkerv1.
EOF
cat > "$scratch/v2/Manual.md" <<'EOF'
---
title: Operations Manual
---

## Overview
Short summary by Naru Sol linking to [[Runbook]] with token briefmarker.

## Escalation Procedure
Step 1 (token escalationbeacon): verify both primary and standby telemetry feeds in [[Runbook]] before paging on-call.
Step 2: capture the failing request identifier, timestamp, payload digest, and retry counter from the edge gateway log.
Step 3: compare the recorded schema fingerprint against the active store snapshot so transient cache warmups are ruled out.
Step 4: drain the affected queue partition cleanly and pause background replay jobs while keeping every pending message frame.
Step 5: record the revised timeline, affected endpoints, and customer impact summary in the operations ledger entry.
Step 6: confirm recovery across five consecutive health probes before closing the escalation with tailmarkerv2.
EOF
extract() {
    input=$1
    shift
    cargo run --locked --offline --quiet --bin ontology-anything -- extract "$input" --offline -f auto_ontology_mcp "$@"
}
extract tests/fixtures/aom/repairs.csv -m strict --schema tests/fixtures/aom/repairs.yaml > "$scratch/repairs.json"
extract tests/fixtures/record_time/contracts.csv -m strict --schema tests/fixtures/record_time/schema.yaml > "$scratch/contracts.json"
cat > "$scratch/xs_contracts.csv" <<'EOF'
name,amount,valid_from,valid_until
C7,100,2026-01-01,2026-02-10
C7,120,2026-02-10,
EOF
cat > "$scratch/xs_contracts.yaml" <<'EOF'
entity_types:
  - name: Contract
    keys: [name]
    properties:
      name: {type: string, required: true}
      amount: {type: integer}
      valid_from: {type: date}
      valid_until: {type: date}
relation_types: []
EOF
extract "$scratch/xs_contracts.csv" -m strict --schema "$scratch/xs_contracts.yaml" > "$scratch/xs_contracts.json"
uri=https://wiki.example.com/team
extract "$scratch/notes" --source-uri "$uri" > "$scratch/files.jsonl"
extract "$scratch/notes" --merge --title Reports --source-uri "$uri" > "$scratch/merged.json"
manual_uri=https://wiki.example.com/manual
extract "$scratch/v1/Manual.md" --source-uri "$manual_uri" > "$scratch/manual_v1.json"
extract "$scratch/v2/Manual.md" --source-uri "$manual_uri" > "$scratch/manual_v2.json"
PYTHONPATH="$scratch/src" AUTO_ONTOLOGY_HOME="$scratch/store" "$python" scripts/check_aom_ingest.py "$scratch"
