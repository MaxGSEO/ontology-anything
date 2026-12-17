# Development

[← README](../README.md)

Every test and benchmark runs offline with deterministic mock providers. No API key needed.

```bash
cargo test --workspace                                   # unit, integration, CLI and oa-convert
cargo test --test cli                                    # the ontology-anything binary, end to end
cargo test --test dataset_benchmark                      # 7-sample multimodal dataset
cargo run --release --bin ontology_bench -- --check      # 10-suite runtime & scale benchmark with thresholds
cargo run --release --bin ontology_bench -- --schema-robustness --check  # same 200 docs under 7 schema rewrites
```

## Shipping a new version

A new extraction strategy becomes the default only when it beats the current one on the dev split of the public benchmarks (`datasets/open/dev`: 150 documents of Re-DocRED, KLUE-NER, CrossRE, RED-FM). The test split is what this README reports, and `datasets/open-holdout` checks that it holds up on documents nobody looked at. `scripts/next_version.sh` enforces that:

```bash
scripts/next_version.sh gate grounded_v17    # replays datasets/open/dev; exits 1 unless the candidate wins
scripts/next_version.sh promote grounded_v17 # gate, then make it the default and rewrite docs/open-benchmark.json
scripts/next_version.sh verify               # the default beats the previous version, docs and figure match
```

A strategy wins when its mean per-category F1 is strictly higher, no category F1 drops, and it emits no more unsupported facts. Anything else is rejected, and the default stays where it is.

## Repository layout

```text
.
├── .claude-plugin/          # Optional Claude Code plugin and marketplace manifests
├── .github/workflows/       # CI (Linux, macOS, Windows), benchmark gates, release binaries
├── config.example.toml      # Reference config
├── crates/oa-convert/       # PDF, DOCX, PPTX, XLSX, DOC, PPT, XLS, MSG, HWP, HWPX, EPUB and EML to located segments (lib + CLI)
├── Dockerfile               # Server image with ffmpeg
├── examples/                # Sample table and YAML schema to try --offline
├── skills/ontology-anything # Cross-agent Agent Skill (SKILL.md), embedded in the binary
├── proto/ontology.proto     # gRPC service definition
├── datasets/sample/         # 7-sample multimodal dataset, manifest, schemas
├── datasets/open/           # Public benchmarks: dev (gate) and test (reported) splits, recorded responses
├── datasets/open-holdout/   # 200 held-out public documents and their recorded responses
├── docs/                    # Benchmark guide, results, PRD, assets
├── scripts/                 # Banner and How It Works renderers, gold builders
├── src/
│   ├── api/                 # OntologyEngine, Axum HTTP, Tonic gRPC
│   ├── cache/               # BLAKE3-keyed LRU cache
│   ├── ir/                  # OntologyIR and provenance models
│   ├── jobs/                # Async jobs, disk spooling, TTL cleanup
│   ├── pipeline/            # grounded_v17 (default), grounded_v16, grounded_v15, grounded_v14, grounded_v13, grounded_v12, grounded_v11, grounded_v10, grounded_v9, grounded_v8, grounded_v7, grounded_v6, grounded_v5, grounded_v4, grounded_v3, grounded_v2, map_reduce_v1, resolver, validator
│   ├── preprocess/          # Modality detection, media and document preprocessors
│   ├── provider/            # ModelProvider, OpenRouter, OpenAI-compatible, offline, mock
│   ├── schema/              # Ontology schema parser
│   ├── serializer/          # property_graph, json_ld, auto_ontology_mcp
│   ├── cli.rs               # doctor, skill install, schema loading
│   ├── main.rs              # ontology-anything CLI (extract, serve, doctor, skill)
│   └── bin/ontology_bench/  # Accuracy, efficiency and runtime benchmarks
└── tests/                   # CLI, HTTP/gRPC, dataset, multimodal E2E, pluggability
```
