pub mod auto_ontology_mcp;
pub mod graphml;
pub mod json_bytes;
pub mod json_ld;
pub mod loss_report;
pub mod mermaid;
pub mod nary;
pub mod neo4j_csv;
pub mod property_graph;
mod stream;
pub mod turtle;

use std::collections::BTreeMap;
use std::io::Write;
use std::time::Instant;

use serde_json::Value;

use crate::ir::{OntologyIR, Provenance};
use crate::schema::{ConstraintKind, OntologySchema, OutputFormat};

#[derive(Default)]
struct SelfDirections {
    forward: bool,
    reverse: bool,
}

fn self_restrictions(schema: &OntologySchema) -> BTreeMap<&str, BTreeMap<&str, SelfDirections>> {
    let mut classes = BTreeMap::<_, BTreeMap<_, SelfDirections>>::new();
    for c in &schema.constraints {
        let forward = match ConstraintKind::parse(&c.kind) {
            Some(ConstraintKind::SelfRelation) => true,
            Some(ConstraintKind::SelfRev) => false,
            _ => continue,
        };
        if let Some(relation) = c.self_relation() {
            let directions = classes
                .entry(c.target.trim())
                .or_default()
                .entry(relation)
                .or_default();
            if forward {
                directions.forward = true;
            } else {
                directions.reverse = true;
            }
        }
    }
    classes
}

fn relation_local(name: &str) -> String {
    if name.starts_with(crate::schema::turtle::AUX_INVERSE_PREFIX) {
        name.to_string()
    } else {
        crate::pipeline::resolver::to_snake_case(name)
    }
}

/// Every distinct place a fact was read from (`page 3`, `00:01:05`...), in provenance order.
pub(crate) fn fact_locators(prov: &[Provenance]) -> Vec<String> {
    let mut out: Vec<String> = Vec::with_capacity(prov.len());
    for p in prov {
        let l = p.to_locator();
        if !out.contains(&l) {
            out.push(l);
        }
    }
    out
}

/// [`fact_locators`] that name a place in the source: a bare modality (`text`, the
/// locator of a provenance with no position) is left out.
pub(crate) fn positional_locators(prov: &[Provenance]) -> Vec<String> {
    let mut out: Vec<String> = Vec::with_capacity(prov.len());
    for p in prov {
        let l = p.to_locator();
        if l != p.modality.as_str() && !out.contains(&l) {
            out.push(l);
        }
    }
    out
}

/// Every distinct quote of a fact the evidence verifier did not reject, in provenance order.
pub(crate) fn fact_evidences(prov: &[Provenance]) -> Vec<&str> {
    let mut out: Vec<&str> = Vec::with_capacity(prov.len());
    for p in prov.iter().filter(|p| p.verified != Some(false)) {
        if let Some(ev) = p.evidence.as_deref().filter(|e| !e.trim().is_empty()) {
            if !out.contains(&ev) {
                out.push(ev);
            }
        }
    }
    out
}

/// A list of strings as one JSON array text (`["page 3","page 9"]`).
pub(crate) fn json_list<S: AsRef<str>>(items: &[S]) -> String {
    let v: Vec<&str> = items.iter().map(AsRef::as_ref).collect();
    serde_json::to_string(&v).unwrap_or_default()
}

pub fn serialize_ir(ir: &OntologyIR, format: OutputFormat) -> Value {
    serialize_ir_with(ir, format, None)
}

/// [`serialize_ir`] with the base IRI of JSON-LD and Turtle (`None` =
/// [`json_ld::DEFAULT_BASE_IRI`]). Text formats come back as their envelope.
pub fn serialize_ir_with(ir: &OntologyIR, format: OutputFormat, base_iri: Option<&str>) -> Value {
    serialize_ir_with_options(
        ir,
        format,
        base_iri,
        auto_ontology_mcp::AomSerializeOptions::default(),
    )
}

/// [`serialize_ir_with`] with explicit `auto_ontology_mcp` batch options: the bytes
/// [`write_ir`] writes, read back into a tree, for the loss report, the bench and tests.
/// The property graph keeps its own tree.
pub fn serialize_ir_with_options(
    ir: &OntologyIR,
    format: OutputFormat,
    base_iri: Option<&str>,
    aom: auto_ontology_mcp::AomSerializeOptions,
) -> Value {
    if format == OutputFormat::PropertyGraph {
        return property_graph::serialize(ir);
    }
    let bytes = serialize_ir_bytes_consuming_with_options(ir.clone(), format, base_iri, aom);
    serde_json::from_slice(&bytes).unwrap_or(Value::Null)
}

/// What [`write_ir`] writes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Layout {
    /// The bytes the cache, jobs, HTTP and gRPC carry: the JSON document, or a text
    /// format's envelope `{"content" | "files", "format", "media_type", "meta"}`.
    Envelope,
    /// What a reader opens: the JSON document, or a text format's own text. `neo4j_csv`
    /// keeps its envelope (one stream cannot hold four files; see [`write_neo4j_files`]).
    Raw,
}

/// Writes `ir` as `format` into `out` while consuming it: every format writes each fact
/// and drops it before the next, so neither the whole document nor a tree of it is ever
/// held beside the facts. Returns the bytes written. `lineage` stamps the facts of a
/// property graph that have none while they are written; other formats get facts
/// stamped before. Logs the start and end with the peak memory so far.
pub fn write_ir(
    ir: OntologyIR,
    format: OutputFormat,
    base_iri: Option<&str>,
    aom: auto_ontology_mcp::AomSerializeOptions,
    lineage: Option<&crate::pipeline::lineage::LineageStamp>,
    layout: Layout,
    out: &mut dyn Write,
) -> std::io::Result<u64> {
    debug_assert!(lineage.is_none() || format == OutputFormat::PropertyGraph);
    let log = Logged::start(format, &ir);
    let mut out = stream::Counted {
        inner: out,
        bytes: 0,
    };
    write_body(ir, format, base_iri, aom, lineage, layout, &mut out)?;
    log.end(out.bytes);
    Ok(out.bytes)
}

fn write_body(
    ir: OntologyIR,
    format: OutputFormat,
    base_iri: Option<&str>,
    aom: auto_ontology_mcp::AomSerializeOptions,
    lineage: Option<&crate::pipeline::lineage::LineageStamp>,
    layout: Layout,
    out: &mut dyn Write,
) -> std::io::Result<()> {
    let base = base_iri.unwrap_or(json_ld::DEFAULT_BASE_IRI);
    let mut ir = ir;
    if format != OutputFormat::PropertyGraph {
        nary::reify(&mut ir, format);
    }
    match format {
        OutputFormat::PropertyGraph => {
            property_graph::write_consuming_with_lineage(ir, lineage, out)
        }
        OutputFormat::JsonLd => json_ld::write(ir, base, out),
        OutputFormat::AutoOntologyMcp => auto_ontology_mcp::write(ir, aom, out),
        OutputFormat::Neo4jCsv => {
            let meta = serde_json::to_value(&ir.meta).map_err(std::io::Error::other)?;
            out.write_all(b"{\"files\":{")?;
            neo4j_csv::write(
                ir,
                &mut neo4j_csv::EnvelopeFiles {
                    out: &mut *out,
                    first: true,
                },
            )?;
            out.write_all(b"}")?;
            stream::envelope_tail(out, format, &meta)
        }
        OutputFormat::Turtle | OutputFormat::GraphMl | OutputFormat::Mermaid => {
            let meta = match layout {
                Layout::Envelope => {
                    out.write_all(b"{\"content\":\"")?;
                    Some(serde_json::to_value(&ir.meta).map_err(std::io::Error::other)?)
                }
                Layout::Raw => None,
            };
            let mut text = stream::TextOut::new(&mut *out, meta.is_some());
            match format {
                OutputFormat::Turtle => turtle::write(ir, base, &mut text)?,
                OutputFormat::GraphMl => graphml::write(ir, &mut text)?,
                _ => mermaid::write(ir, &mut text)?,
            }
            text.finish()?;
            match meta {
                Some(meta) => {
                    out.write_all(b"\"")?;
                    stream::envelope_tail(out, format, &meta)
                }
                None => Ok(()),
            }
        }
    }
}

/// Writes `neo4j_csv`'s `nodes.csv`, `relationships.csv`, `meta.json` and
/// `schema.ogs.json` into `dir`
/// (created when missing) while consuming `ir`.
pub fn write_neo4j_files(mut ir: OntologyIR, dir: &std::path::Path) -> std::io::Result<()> {
    nary::reify(&mut ir, OutputFormat::Neo4jCsv);
    let log = Logged::start(OutputFormat::Neo4jCsv, &ir);
    neo4j_csv::write(ir, &mut neo4j_csv::DirFiles { dir })?;
    let bytes = [
        neo4j_csv::NODES_FILE,
        neo4j_csv::RELATIONSHIPS_FILE,
        neo4j_csv::META_FILE,
        neo4j_csv::OGS_FILE,
    ]
    .iter()
    .filter_map(|f| std::fs::metadata(dir.join(f)).ok())
    .map(|m| m.len())
    .sum();
    log.end(bytes);
    Ok(())
}

/// The start of one serialization, logged again with its size when it ends.
struct Logged {
    format: OutputFormat,
    entities: usize,
    relations: usize,
    started: Instant,
}

impl Logged {
    fn start(format: OutputFormat, ir: &OntologyIR) -> Self {
        let l = Self {
            format,
            entities: ir.entities.len(),
            relations: ir.relations.len(),
            started: Instant::now(),
        };
        tracing::info!(
            format = format.as_str(),
            entities = l.entities,
            relations = l.relations,
            peak_rss_mb = crate::metrics::peak_rss_bytes() / (1024 * 1024),
            "output serialization started"
        );
        l
    }

    fn end(self, bytes: u64) {
        tracing::info!(
            format = self.format.as_str(),
            entities = self.entities,
            relations = self.relations,
            bytes,
            serialize_ms = self.started.elapsed().as_millis() as u64,
            peak_rss_mb = crate::metrics::peak_rss_bytes() / (1024 * 1024),
            "output serialized"
        );
    }
}

/// A text format's envelope from the engine: its format name and single content.
pub fn envelope_content(v: &Value) -> Option<(&str, &str)> {
    let format = v.get("format")?.as_str()?;
    let content = v.get("content")?.as_str()?;
    Some((format, content))
}

/// The run's meta as `(key, value)` pairs for formats that state it inline. `cache_hit`
/// is left out: a cached copy of the text would otherwise claim the wrong value.
pub(crate) fn meta_pairs(ir: &OntologyIR) -> Vec<(String, Value)> {
    match serde_json::to_value(&ir.meta) {
        Ok(Value::Object(m)) => m
            .into_iter()
            .filter(|(k, v)| k != "cache_hit" && !v.is_null())
            .collect(),
        _ => Vec::new(),
    }
}

/// A JSON value as one line of text: strings as is, anything else as JSON.
pub(crate) fn value_text(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        other => other.to_string(),
    }
}

/// Serializes straight to JSON bytes (a text format's envelope) without a tree.
pub fn serialize_ir_bytes(ir: &OntologyIR, format: OutputFormat) -> Vec<u8> {
    match format {
        OutputFormat::PropertyGraph => property_graph::to_vec(ir),
        other => serialize_ir_bytes_consuming(ir.clone(), other),
    }
}

/// Consuming variant of [`serialize_ir_bytes`] that drops `entities` and `relations`
/// progressively as they are serialized to minimize peak heap usage.
pub fn serialize_ir_bytes_consuming(ir: OntologyIR, format: OutputFormat) -> Vec<u8> {
    serialize_ir_bytes_consuming_with(ir, format, None)
}

/// [`serialize_ir_bytes_consuming`] with the JSON-LD base IRI.
pub fn serialize_ir_bytes_consuming_with(
    ir: OntologyIR,
    format: OutputFormat,
    base_iri: Option<&str>,
) -> Vec<u8> {
    serialize_ir_bytes_consuming_with_options(
        ir,
        format,
        base_iri,
        auto_ontology_mcp::AomSerializeOptions::default(),
    )
}

/// [`serialize_ir_bytes_consuming_with`] with explicit `auto_ontology_mcp` batch options:
/// the [`Layout::Envelope`] bytes of [`write_ir`].
pub fn serialize_ir_bytes_consuming_with_options(
    ir: OntologyIR,
    format: OutputFormat,
    base_iri: Option<&str>,
    aom: auto_ontology_mcp::AomSerializeOptions,
) -> Vec<u8> {
    if format == OutputFormat::PropertyGraph {
        // Sized from a sample of the facts, so the buffer is not copied as it grows.
        let log = Logged::start(format, &ir);
        let out = property_graph::to_vec_consuming(ir);
        log.end(out.len() as u64);
        return out;
    }
    let mut out = Vec::new();
    // Writing into a `Vec` cannot fail.
    let _ = write_ir(ir, format, base_iri, aom, None, Layout::Envelope, &mut out);
    out
}
