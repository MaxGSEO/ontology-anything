<div align="center">

# Ontology Anything

<img src="docs/assets/banner.gif" alt="8-bit animation: under an aurora sky, text, image, audio and video files stream into the engine, which grows a knowledge graph in rainbow fireworks" width="100%">

### Turn any data into a verified ontology

Text, documents, images, audio, and video become schema-grounded entities and relations,<br>
with provenance for every fact, from one stateless Rust microservice.<br>
Reads what it can with zero model calls, sends the rest to an LLM, and keeps only the facts it finds in the source.

[![Rust](https://img.shields.io/badge/Rust-2021-000000?style=for-the-badge&logo=rust&logoColor=white)](https://www.rust-lang.org/) [![API](https://img.shields.io/badge/HTTP%20%2B%20gRPC-0ea5e9?style=for-the-badge)](docs/api.md) [![Modalities](https://img.shields.io/badge/Text%20%C2%B7%20Docs%20%C2%B7%20Image%20%C2%B7%20Audio%20%C2%B7%20Video-6366f1?style=for-the-badge)](#inputs) [![License](https://img.shields.io/badge/License-Apache%202.0-d22128?style=for-the-badge&logo=apache&logoColor=white)](LICENSE)

[Install](#install) &nbsp;·&nbsp;
[Start](#quick-start) &nbsp;·&nbsp;
[Inputs](#inputs) &nbsp;·&nbsp;
[Schemas](#schemas) &nbsp;·&nbsp;
[Outputs](#outputs) &nbsp;·&nbsp;
[Benchmarks](#benchmarks) &nbsp;·&nbsp;
[Docs](#documentation)

</div>

<br>

```bash
ontology-anything extract examples/mixed/ --offline     # a calendar, a chat export, contacts and code
```

```text
launch.ics   (Alex Chen:Person) ──ORGANIZES──▶ (Ontology Engine launch review:Event) ──HELD_AT──▶ (Seoul HQ:Place)
             └─ provenance: launch.ics, line 10
standup.txt  (Priya Natarajan:Person) ──POSTED──▶ (Priya Natarajan 2026-12-14T09:01:40:Message) ──POSTED_IN──▶ (standup:Conversation)
             └─ provenance: standup.txt, line 2, 2026-12-14T09:01:40
team.vcf     (Mateo Alvarez:Person) ──WORKS_AT──▶ (Acme Labs:Organization)
             └─ provenance: team.vcf, line 11
verifier.py  (verifier.verify:Function) ──CALLS──▶ (engine.quotes.locate:Function)
             └─ provenance: verifier.py, line 5 · 0 model calls
```

An ontology gives a domain one shared model: what kinds of things exist, how they relate, and which rules they follow. Data that fits that model joins into one **knowledge graph** that people and programs can query and check, and agents read the same graph as **agent memory** and as grounded context for **RAG**. **Ontology Anything** does the whole thing: it reads a file, a folder or a URL, extracts the entities and relations your schema asks for, and keeps the source of each fact, from one command or one endpoint.

## Install

```bash
cargo install --git https://github.com/gogoymh/ontology-anything   # or download a binary from Releases
ontology-anything doctor                                           # shows anything your machine is missing
```

Video also needs **`ffmpeg`** on your `PATH`. The Docker image bundles it and starts the server:

```bash
docker build -t ontology-anything .
docker run -p 8080:8080 -p 50051:50051 -e OPENROUTER_API_KEY ontology-anything
```

## Quick start

No API key needed for tables, records, code, chats, logs, calendars and media tags: Rust reads them with zero model calls. From a clone:

```bash
ontology-anything extract examples/team.csv --offline                                     # schema induced from the columns
ontology-anything extract examples/team.csv --schema examples/team.schema.yaml --offline  # or your own types
ontology-anything extract examples/mixed/ --offline --merge -f mermaid                   # a folder merged into one graph
```

Prose, images, audio and video go through a model: one on your own machine, or any model on OpenRouter.

```bash
ontology-anything extract examples/mixed/standup.txt --base-url http://localhost:11434/v1 --model llama3.1   # local Ollama

export OPENROUTER_API_KEY="sk-or-v1-..."
ontology-anything extract datasets/sample/files/architecture_meeting.txt                           # induces a schema
ontology-anything extract datasets/sample/files/demo_walkthrough.mp4 -f auto_ontology_mcp -o demo.json
```

JSON goes to stdout and logs to stderr (`-v` for progress), so it pipes into `jq`. `ontology-anything extract --help` lists every flag.

### Run it as a service

```bash
ontology-anything serve      # HTTP on :8080, gRPC on :50051 (configure with ONTOLOGY_CONFIG)

curl -X POST http://localhost:8080/v1/ontology/extract \
  -F "file=@datasets/sample/files/architecture_meeting.txt;type=text/plain" \
  -F 'options={"schema_mode": "hybrid", "output_format": "property_graph"}'
```

Tables and nested documents are read without a model here too; send `"read_tables_with_model": true` to have the model read them, or pick `"provider": {"name": "offline"}` to never call one. Async jobs for files up to 512 MB, the gRPC service and the config file: [docs/api.md](docs/api.md).

## Inputs

| Kind | Formats |
|---|---|
| Text and data | TXT, Markdown, CSV, TSV, JSON, JSONL, YAML, TOML, XML, HTML, text tables, in UTF-8, UTF-16 or a legacy encoding |
| Documents | PDF, DOCX, DOC, PPTX, PPT, XLSX, XLS, ODT, ODS, ODP, RTF, EPUB, HWP, HWPX |
| E-mail | EML, MSG (Outlook), MBOX |
| Archives | ZIP, TAR, TAR.GZ, and single `.gz`, `.zst`, `.bz2`, `.xz` files |
| Databases and columnar | SQLite, SQL scripts and dumps, Parquet, Avro, Arrow / Feather |
| Statistics and GIS | dBase, Shapefile, SPSS, Stata |
| RDF | Turtle, TriG, N-Triples, N-Quads, JSON-LD, RDF/XML |
| Graphs | GraphML, GEXF, GML, Graphviz DOT, Mermaid, Neo4j admin-import CSV, NetworkX node-link JSON, Cytoscape.js JSON |
| Code | Python, JavaScript, TypeScript, Rust, Go, Java, C, C++, C#, Kotlin, Swift, Jupyter notebooks |
| Conversations | Slack, Discord, Telegram, KakaoTalk and WhatsApp exports; SRT, WebVTT and SBV subtitles |
| Records | Server logs, ICS, vCard, RSS / Atom, BibTeX, GeoJSON, GPX, KML, Obsidian notes |
| Media | PNG, JPEG, WebP, GIF, BMP, TIFF · WAV, MP3, M4A, OGG, Opus, FLAC · MP4, MOV, WebM, MKV, OGV |

Every fact points back to where it was found: a page, slide, sheet cell, paragraph, line, JSON Pointer, frame or timestamp. What each format gives, and how damaged or truncated files are read: [docs/inputs.md](docs/inputs.md).

## Schemas

Pass a schema with `--schema`, or leave it out and one is induced from the data. The format is read from the content:

- This engine's YAML or JSON, or [plain English sentences](docs/schemas.md#describe-the-schema-in-plain-english)
- **LinkML**, JSON Schema, GraphQL SDL, SQL DDL
- OWL (Turtle, RDF/XML, OWL/XML, Functional, Manchester), SHACL shapes, OBO Foundry ontologies
- A **Neo4j OGS** (Ontology Graph Specification) model
- A schema exported from auto-ontology-mcp or Meta Ontology Lean

```bash
ontology-anything schema tests/fixtures/linkml/team.linkml.yaml          # prints the schema it read; exit 1 lists every problem
ontology-anything schema tests/fixtures/linkml/team.linkml.yaml --ogs    # the same schema as a Neo4j OGS 3.0.0 model
ontology-anything schema tests/fixtures/ogs/prov-o.ttl --ogs --warnings lost.md   # also lists every rule Neo4j OGS cannot hold
ontology-anything extract examples/inventory.csv --schema examples/inventory.schema.yaml -m strict --offline
```

```yaml
entity_types:
  - name: Product
    key: [sku]
    properties:
      sku: {type: string, required: true, pattern: "^[A-Z]-\\d+$", unique: true}
      price: {type: number, minimum: 0}
      category: {type: string, enum: [tools, toys]}
  - name: Supplier
    key: [name]
    properties:
      name: {type: string, required: true}
relation_types:
  - {name: SUPPLIED_BY, source: Product, target: Supplier, cardinality: many_to_one}
```

`-m strict` keeps only what the schema defines, `hybrid` also proposes extensions, `auto` induces a schema, and `open` ignores it so you can compare. A fact that breaks a rule goes to `held` with the reason instead of being dropped. Types, units, keys, rules and every format's mapping: [docs/schemas.md](docs/schemas.md).

## Outputs

Pick one with `-f` on the CLI or `output_format` over HTTP and gRPC. Every algorithm fills every format, provenance included.

| Format | Built for |
|---|---|
| `property_graph` | JSON for graph APIs, RAG and [Meta Ontology Lean](https://github.com/gogoymh/meta-ontology-lean) (default). Since 1.4 a relation with more than two ends keeps them as `roles` |
| `json_ld` | RDF stores, with schema.org links |
| `turtle` | RDF stores and SPARQL endpoints, with the rules as SHACL shapes |
| `neo4j_csv` | `neo4j-admin database import full`, plus the schema as a **Neo4j OGS** model (`schema.ogs.json`) |
| `graphml` | Gephi, yEd, Cytoscape, NetworkX |
| `mermaid` | Diagrams in Markdown |
| `auto_ontology_mcp` | An [auto-ontology-mcp](https://github.com/gogoymh/auto-ontology-mcp) knowledge store |

```bash
ontology-anything extract examples/team.csv --offline -f neo4j_csv -o import/   # nodes.csv, relationships.csv, meta.json, schema.ogs.json
```

Field by field, with examples, lineage and the loss report: [docs/output-formats.md](docs/output-formats.md).

## How it works

<!-- ontology-trilogy-figure:start -->
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/trilogy/ontology-anything/how-dark.svg">
  <img alt="How Ontology Anything works: any file (documents, slides, sheets, images, audio, video, tables, code, chats) is read by the cheapest path first (tables and plain sentences with zero AI calls, prose by a model, media confirmed by two hearings). A fact is kept with its page, cell or time only when its quote is found in the source, and held with a reason otherwise. One flag writes any format, including property_graph for Meta Ontology Lean and auto_ontology_mcp for Auto Ontology MCP." src="docs/trilogy/ontology-anything/how-light.svg" width="100%">
</picture>
<!-- ontology-trilogy-figure:end -->

The algorithm, the evidence check and the output format are three separate flags: `--strategy` (17 built-in strategies, `grounded_v17` by default, or your own script), `--verifier` (`exact`, `fuzzy`, `off` or your own) and `-f`. The stages of the default strategy: [docs/how-it-works.md](docs/how-it-works.md). Swapping and writing your own: [docs/extending.md](docs/extending.md).

## Use it from your agent

```bash
ontology-anything skill install                    # writes ~/.agents/skills plus any detected agent
ontology-anything skill install --agent claude     # or codex, antigravity, grok, muse, cursor, gemini, opencode, copilot, windsurf, agents, all
```

The skill follows the open [Agent Skills](https://agentskills.io) format. Paths per agent and the Claude Code plugin: [docs/agents.md](docs/agents.md).

## Benchmarks

On 200 human-annotated public documents in seven languages, with the cache off, the default `grounded_v17` scores:

| Benchmark | Entity F1 | Relation F1 |
|---|---:|---:|
| Re-DocRED (English) | 0.889 | 0.620 |
| KLUE-NER (Korean) | 0.880 | — |
| CrossRE (English) | 0.895 | 0.586 |
| RED-FM (German, Spanish, French, Italian, Chinese) | 0.736 | 0.386 |

0 of 2,757 output facts are unsupported by the source, at $0.007389 per document. On 200 held-out documents mean F1 is 0.644, and with a schema of your own relation F1 drops to 0.25–0.30. Every table, the known limits and how to rerun them offline: [docs/benchmarks.md](docs/benchmarks.md).

## Documentation

| Page | What it covers |
|---|---|
| [Inputs](docs/inputs.md) | Every input format, what each fact points to, folders, URLs, the `oa-convert` crate |
| [Schemas](docs/schemas.md) | Schema formats, modes, types, units, keys and rules, plain English schemas |
| [Output formats](docs/output-formats.md) | The seven formats, lineage, loss report, source tags, examples |
| [How it works](docs/how-it-works.md) | The default strategy stage by stage, and the earlier ones |
| [Swap and extend](docs/extending.md) | Strategies, verifiers and formats; bring your own algorithm; Rust traits |
| [Server and API](docs/api.md) | HTTP, async jobs, gRPC, configuration, local and hosted models |
| [Agents](docs/agents.md) | Skill install paths for every agent, Claude Code plugin |
| [Integrations](docs/integrations.md) | auto-ontology-mcp, Meta Ontology Lean, and what stays out of scope |
| [Benchmarks](docs/benchmarks.md) | Public, held-out, five domains, schema rewrites, OntologyBench T1, runtime |
| [Development](docs/development.md) | Tests, shipping a new version, repository layout |

<!-- ontology-trilogy:start -->
<!-- Generated by docs/trilogy/build.py of meta-ontology-lean. Change it there and run install again. -->
## The Ontology Trilogy

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/trilogy/ontology-anything/trilogy-dark.svg">
  <img alt="The Ontology Trilogy, chapter I of III. I Ontology Anything extracts, II Meta Ontology Lean verifies, III Auto Ontology MCP serves. property_graph goes from I to II, checked mappings from II to III, records, concepts and passages from I to III, and schemas and known keys flow back from III to I." src="docs/trilogy/ontology-anything/trilogy-light.svg" width="100%">
</picture>

Ontology Anything is chapter I of the Ontology Trilogy: three open projects that take a group's raw data to knowledge an AI assistant can query and cite. Each works on its own, and each reads what the others write, so together they run as one loop.

| | Project | What it does | Passes on |
|:-:|---|---|---|
| I | **Ontology Anything** (this repository) | Turns any file into an ontology, with the source of every fact | `property_graph` to II, `auto_ontology_mcp` records to III |
| II | [Meta Ontology Lean](https://github.com/gogoymh/meta-ontology-lean) | Checks the mappings between groups' ontologies, with Lean as a judge | checked mappings to III |
| III | [Auto Ontology MCP](https://github.com/gogoymh/auto-ontology-mcp) | Keeps ontologies and facts in a store an AI assistant queries with checked SQL and search | schemas and known keys back to I |
<!-- ontology-trilogy:end -->

## Citation

Ontology Anything is chapter I of the [Ontology Trilogy](#the-ontology-trilogy); [Meta Ontology Lean](https://github.com/gogoymh/meta-ontology-lean) (II) and [Auto Ontology MCP](https://github.com/gogoymh/auto-ontology-mcp) (III) are cited the same way.

If you use it in your work, please cite it as below. GitHub's **Cite this repository** button gives the same entry from [`CITATION.cff`](CITATION.cff).

```bibtex
@software{ontologyanything2026,
  author  = {Yu, Minhyeong},
  title   = {Ontology Anything: Turn any data into a verified ontology},
  year    = {2026},
  version = {0.1.0},
  url     = {https://github.com/gogoymh/ontology-anything},
  license = {Apache-2.0}
}
```

## License

Released under the [Apache License 2.0](LICENSE). Commercial use is allowed. [CONTRIBUTING.md](CONTRIBUTING.md) explains how to help, and [CHANGELOG.md](CHANGELOG.md) lists what changed.

We built the HWP reader using the HWP document file (.hwp) format that Hancom Inc. publishes as a reference. (본 제품은 한글과컴퓨터의 한/글 문서 파일(.hwp) 공개 문서를 참고하여 개발하였습니다.)

---

Made by [Goyo Drive](https://goyodrive.com/).

<!-- yuniverse:start -->
<p align="center">
  <a href="https://github.com/gogoymh/yuniverse"><img src="https://raw.githubusercontent.com/gogoymh/yuniverse/main/assets/yuniverse-banner.svg" alt="Part of Yuniverse" width="100%"></a>
</p>
<!-- yuniverse:end -->
