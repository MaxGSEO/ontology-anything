# Bring your own algorithm

Any program can be an extraction strategy. The engine still does everything around it:
file detection and preprocessing, caching, evidence checks, schema validation, and all
seven output formats (`-f`).

```bash
ontology-anything extract notes.txt --strategy examples/plugins/cooccurrence.py
```

The interpreter comes from the extension: `.py` (python3), `.js` (node), `.rb`, `.pl`,
`.php`, `.sh`, `.ps1`. Anything else is run directly, so a compiled binary works too.

To give it a name, or to make it the default for the CLI and the server, register it in
the config file (`ONTOLOGY_CONFIG=config.toml`). Relative paths resolve against the
config file's folder.

```toml
[pipeline]
default_strategy = "cooccurrence"   # or ONTOLOGY_DEFAULT_STRATEGY=cooccurrence

[[strategies]]
name = "cooccurrence"
command = ["python3", "examples/plugins/cooccurrence.py"]
timeout_secs = 300                  # killed after this
description = "Capitalized names, linked within a sentence"
env = { MY_ALGO_MODE = "fast" }     # optional
```

`ontology-anything strategies` and `GET /v1/strategies` list what is registered. HTTP and
gRPC requests pick a strategy by name (`"extraction_strategy": "cooccurrence"`); they can
never run a path, only what the config registered.

## Protocol 1

The engine writes one JSON request to stdin. `OA_STRATEGY_PROTOCOL=1` and
`OA_STRATEGY_NAME` are set in the environment. A document with several parts (PDF pages,
sheets) runs the program once per part.

```json
{
  "protocol": 1,
  "strategy": "cooccurrence",
  "filename": "notes.txt",
  "modality": "text",
  "mime_type": "text/plain",
  "duration_ms": null,
  "schema_mode": "hybrid",
  "schema": { "entity_types": [], "relation_types": [], "constraints": [] },
  "source_title": null,
  "source_author": null,
  "chunks": [
    {
      "chunk_id": 0,
      "modality": "text",
      "text": "Alex Chen designs the Ontology Engine.",
      "images": [{ "mime_type": "image/jpeg", "width": 1280, "height": 720, "frame_index": 0, "data_base64": "..." }],
      "audio": { "mime_type": "audio/wav", "duration_ms": 30000, "data_base64": "..." },
      "provenance": { "modality": "text", "chunk_id": 0, "char_start": 0, "char_end": 38 }
    }
  ]
}
```

`schema` is `null` in `auto` mode without one. `images` is empty and `audio` is `null`
for text.

The program prints one JSON object to stdout. Only `entities` is required.

```json
{
  "entities": [
    { "id": "e0", "type": "Person", "properties": { "name": "Alex Chen" },
      "provenance": [{ "chunk_id": 0, "char_start": 0, "char_end": 9, "evidence": "Alex Chen" }] }
  ],
  "relations": [
    { "type": "DESIGNS", "source_id": "e0", "target_id": "e1",
      "chunk_id": 0, "evidence": "Alex Chen designs the Ontology Engine." }
  ],
  "schema": null,
  "meta": { "model_used": "my-model", "cost_usd": 0.0012, "ai_calls": 1 }
}
```

Shortcuts: a missing `id` is filled in, `provenance` may be a single object, and a bare
`evidence` or `chunk_id` on the fact becomes its provenance. `held`, `passages`,
`glossary`, `source` and `proposed_extensions` pass through when present.

## What the engine checks

| Check | Result |
|---|---|
| An `evidence` quote is not in the cited chunk (or in any chunk) | fact moves to `held` as `evidence_not_found` |
| `strict` mode and the fact breaks the schema | fact moves to `held` as `schema_violation` |
| A relation points at an entity that is not there | relation moves to `held` as `schema_violation` |
| Stdout is not JSON, or a fact is malformed | the request fails and names the bad item |
| Non-zero exit | the request fails with the exit code and the end of stderr |
| Runs past `timeout_secs` | the program is killed and the request fails |

A held relation names both ends (`source_name`, `target_name`, `source_type`,
`target_type`, and `source_id` / `target_id` when that end is in `entities`).

With `--check-direction` (or `"check_direction": true`) in `strict` mode the engine runs
the program a second time with every relation type's `source` and `target` set to `*`
and no cardinality. A relation that read states against the schema's direction is added
to `held` as `schema_violation` with `detail.check: "direction"`; the first read's facts
are written out unchanged. Show the ends only when they are not `*`, as
[`claude_cli.py`](claude_cli.py) does.

Facts whose quote is found are marked `"verified": true`. With no schema given, the
output schema lists the types the program used.

## From Rust

Implement `ExtractionStrategy` and register it, or register a command from code:

```rust
engine.register_strategy(Arc::new(MyStrategy));
engine.register_plugin(PluginStrategyConfig::from_path(Path::new("my_algo.py"))?)?;
engine.set_default_strategy("my_algo")?;
```

## Verifiers

The evidence check swaps the same way. A verifier is a program that reads the source text
and the facts a strategy found, and answers keep or reject for each one:

```bash
ontology-anything extract notes.txt --verifier ./quote_in_source.py
```

[`quote_in_source.py`](quote_in_source.py) keeps a fact when every word of its quote is in
the source. Register one for HTTP and gRPC requests in the config, then ask for it by name
(`"verifier": "quote_in_source"`):

```toml
[[verifiers]]
name = "quote_in_source"
command = ["python3", "examples/plugins/quote_in_source.py"]
```

The request on stdin (`OA_VERIFIER_PROTOCOL=1`, `OA_VERIFIER_NAME` in the environment):

```json
{
  "protocol": 1,
  "verifier": "quote_in_source",
  "source": { "chunks": [ { "chunk_id": 0, "text": "Alex Chen leads Core Platform." } ] },
  "claims": [
    { "id": "e1", "kind": "entity", "type": "Person", "name": "Alex Chen", "evidence": "Alex Chen" },
    { "id": "r1", "kind": "relation", "type": "LEADS", "name": "Alex Chen -> Core Platform",
      "source": "Alex Chen", "target": "Core Platform", "evidence": "Alex Chen leads Core Platform." },
    { "id": "hr1", "kind": "relation", "type": "LEADS", "name": "Alex Chen -> Ontology Engine",
      "source": "Alex Chen", "target": "Ontology Engine", "evidence": "Alex runs the engine", "held": true }
  ]
}
```

Claims are the text facts of the result plus the ones the strategy held because their
quote was not found (`"held": true`). Facts read from pictures, audio and video are not
sent. The answer on stdout:

```json
{ "verdicts": [ { "id": "e1", "accept": true }, { "id": "r1", "accept": true },
                { "id": "hr1", "accept": false, "reason": "not in the source: runs, the, engine" } ] }
```

- A rejected fact moves to `held` as `evidence_not_found`, with `detail.verifier` and
  `detail.reason`. A relation whose end was rejected is held with it.
- An accepted held claim comes back into the result.
- A claim the answer leaves out is kept as it was.
- Every kept fact gets `lineage.accepted_by: "plugin:<name>"`, and `meta.verifier` names
  the verifier.

