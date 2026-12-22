# Swap and extend

[← README](../README.md)

## Swap Anything

The input, the algorithm and the output format change one at a time, and so does the evidence check between them. Everything else stays put: file detection, preprocessing, the result cache, schema validation and `held` facts. Trying a new extraction idea, a looser or stricter check, or a new store is one flag, not a migration.

```text
 any input                       any algorithm                                    any output
 text · PDF · HWP · tables  ──▶  grounded_v17 (default)       ──▶  OntologyIR  ──▶  property_graph     → graph APIs, RAG
 code · chats · ZIP · ICS        grounded_v16 … map_reduce_v1                       json_ld · turtle   → RDF triple stores
 image · audio · video           ./my_algo.py · .js · binary                        neo4j_csv          → neo4j-admin import
                                                                                    graphml · mermaid  → Gephi, yEd, Markdown
                                                                                    auto_ontology_mcp  → MCP knowledge store
```

```bash
# Same command, another input: a file, a folder, a URL or `-` for stdin
ontology-anything extract report.pdf

# Same file, another algorithm
ontology-anything extract notes.txt --strategy grounded_v16
ontology-anything extract notes.txt --strategy ./my_algo.py

# Same file, another evidence check
ontology-anything extract notes.txt --verifier fuzzy
ontology-anything extract notes.txt --verifier ./my_check.py

# Same file, another output
ontology-anything extract notes.txt -f json_ld
ontology-anything extract notes.txt -f turtle -o notes.ttl
ontology-anything extract notes.txt -f neo4j_csv -o import/       # nodes.csv, relationships.csv, meta.json, schema.ogs.json
ontology-anything extract notes.txt --strategy ./my_algo.py -f auto_ontology_mcp
```

| | Algorithm | Evidence check | Output format |
|---|---|---|---|
| **Per request** | `--strategy` on the CLI, `extraction_strategy` over HTTP and gRPC | `--verifier` on the CLI, `verifier` over HTTP and gRPC | `-f` on the CLI, `output_format` over HTTP and gRPC |
| **What you can pick** | 17 built-in strategies, plus any program registered in the config | `exact`, `fuzzy`, `off`, plus any program registered in the config | `property_graph`, `json_ld`, `turtle`, `neo4j_csv`, `graphml`, `mermaid`, `auto_ontology_mcp` |
| **Make it the default** | `[pipeline] default_strategy` or `ONTOLOGY_DEFAULT_STRATEGY` | `exact` unless the request names another | `property_graph` unless the request names another |
| **Add your own** | A script in any language that reads JSON on stdin and prints entities and relations. No rebuild. [Guide](#bring-your-own-algorithm) | A script that reads the source text and the claims as JSON and prints a verdict per claim. [Protocol](../examples/plugins/README.md#verifiers) | One serializer in `src/serializer/` that reads `OntologyIR`, plus an `OutputFormat` variant and its `-f` value. HTTP and gRPC take it by name, and no strategy changes. |

`exact` is the check every strategy already runs, so choosing it changes nothing. Any other verifier re-checks each text fact against the source after the strategy is done, and can also bring back a fact the strategy held only because its quote was not found word for word. Facts read from pictures, audio and video are not text quotes, so they pass through unchanged.

Every algorithm writes the same `OntologyIR`, and every format reads only that, so any pairing works. [`tests/swap_matrix.rs`](../tests/swap_matrix.rs) runs built-in and bring-your-own strategies into all seven formats, offline, on every CI run.

## Bring your own algorithm

Have your own extraction idea? Write it in any language and swap it in for the built-in pipeline. Your program reads one JSON request on stdin (chunks of text, images or audio, plus the schema) and prints entities and relations on stdout. The engine still handles everything around it: file detection, preprocessing, caching, output formats, and the same checks a built-in strategy gets.

```bash
ontology-anything extract notes.txt --strategy examples/plugins/cooccurrence.py   # .py, .js, .rb, .sh or a binary
ontology-anything strategies                                                      # built-in and yours, default marked
```

Name it once in the config and it works by name from the CLI, HTTP and gRPC, or becomes the default for everyone:

```toml
[pipeline]
default_strategy = "my_algo"     # or ONTOLOGY_DEFAULT_STRATEGY=my_algo

[[strategies]]
name = "my_algo"
command = ["python3", "plugins/my_algo.py"]   # relative to this config file
timeout_secs = 300
```

Your algorithm doesn't get a free pass. Each `evidence` quote must appear in the source, `strict` mode holds anything that breaks the schema, and relations need both ends; whatever fails moves to `held` with a reason. Bad JSON, a non-zero exit or a timeout fails the request and the error names the cause. Requests can pick a registered name but can never run a path. The full protocol and a working example are in [`examples/plugins/`](../examples/plugins/README.md).

## Rust traits

Both the AI backend and the pipeline are async traits. Ollama (`kind = "ollama"`), vLLM, LM Studio and other OpenAI-compatible servers need no code: list them as `[[providers]]` (see Configuration). A native cloud API or a local ONNX/Candle runtime is one `ModelProvider` impl, without touching the server or serializers.

```rust
// src/provider/mod.rs: register with ProviderRegistry
#[async_trait]
pub trait ModelProvider: Send + Sync {
    fn name(&self) -> &str;
    fn capabilities(&self, _model: Option<&str>) -> ProviderCapabilities { ProviderCapabilities::default() }
    fn default_model_for(&self, modality: Modality) -> String;
    async fn complete(&self, request: CompletionRequest) -> Result<CompletionResponse>;
}

// src/pipeline/mod.rs: engine.register_strategy(Arc::new(MyStrategy)); engine.set_default_strategy("mine")?;
#[async_trait]
pub trait ExtractionStrategy: Send + Sync {
    fn name(&self) -> &str;
    async fn extract(&self, input: &PreprocessedInput, options: &ExtractionOptions, ctx: &PipelineContext)
        -> Result<OntologyIR>;
}
```

`SchemaInducer`, `EntityResolver`, and `SchemaValidator` are exposed as separate traits too, so you can swap or benchmark a single stage.
