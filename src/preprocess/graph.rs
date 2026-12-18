//! Graph files read as an ontology without a model: GraphML, GEXF, GML, Graphviz DOT,
//! Mermaid flowcharts, Neo4j admin-import CSV, NetworkX node-link JSON and Cytoscape.js
//! JSON ([`oa_convert::graph_file`] reads them; this turns what they state into facts).
//!
//! A node is an entity and an edge a relation, so none is sent to a model:
//! * a node's type is its `:LABEL`, `labels`, `type` or `kind`, else its `label` when a
//!   `name` or `title` names it, else its Neo4j ID space, else `Node`; its name is its
//!   `name`, `title` or `label`, else its id;
//! * an edge's type is its `:TYPE`, `label`, `type`, `relation` or `kind` in UPPER_SNAKE
//!   case, else `RELATED_TO`; an undirected edge gets the property `directed: false`;
//! * the rest are properties, already typed by the file (GraphML `attr.type`, Neo4j
//!   `name:int`, JSON values).
//!
//! This engine's own output (`-f graphml`, `-f neo4j_csv`, `-f mermaid`) reads back to the
//! same graph: its lineage columns (`confidence`, `evidence`, `locator`, `source_blake3`,
//! `strategy`, `models`, `accepted_by`...) and the Neo4j folder's `meta.json` go to each
//! fact's `lineage.derived_from`, never into its properties, and its stable ids are kept.
//!
//! Every fact cites where the file states it: its line, the element path of an XML element
//! or the JSON Pointer of a JSON object. A node declared twice is one entity: a second,
//! different value of a property is held as a `conflict`. Parallel edges all stay. An edge
//! to an undeclared node makes a `Node` entity for it, with a warning (DOT and Mermaid
//! declare nodes by using them, so there it is no warning).

use std::collections::{BTreeMap, HashMap, HashSet};

use oa_convert::graph_file::{self, GraphFile, GraphFormat, Neo4jFile};
use serde_json::Value;
use tracing::{debug, info, warn};

use crate::error::{EngineError, Result};
use crate::ir::{
    conflict_hold, is_stable_id, same_value, stable_entity_id, stable_relation_id, DerivedFrom,
    Entity, FactLineage, HeldFact, Modality, Provenance, Relation,
};
use crate::preprocess::{LocatedInput, Prebuilt, PreprocessedInput};

/// What this engine writes about a fact rather than the fact itself.
const LINEAGE_KEYS: &[&str] = &[
    "confidence",
    "evidence",
    "locator",
    "locators",
    "evidences",
    "source_blake3",
    "strategy",
    "models",
    "accepted_by",
];
/// Keys that type a node, best first.
const NODE_TYPE_KEYS: &[&str] = &[":LABEL", "labels", "type", "kind"];
/// Keys that type an edge, best first.
const EDGE_TYPE_KEYS: &[&str] = &[":TYPE", "label", "type", "relation", "kind"];
/// Places kept per fact.
const MAX_LOCATIONS: usize = 4;
/// Detected types whose content is worth a look for a graph.
const LOOKED_AT: &[&str] = &[
    "text/plain",
    "application/json",
    "application/xml",
    "text/xml",
    "text/csv",
];

fn base_mime(m: &str) -> String {
    m.split(';')
        .next()
        .unwrap_or("")
        .trim()
        .to_ascii_lowercase()
}

/// The graph format of a text input: declared by its type (`.graphml`, `.dot`...) or
/// found in the content of plain text, JSON, XML and CSV. A `.gml` file that is
/// Geography Markup Language (XML) is not a graph.
pub fn sniff(text: &str, claimed: Option<&str>, detected: &str) -> Option<GraphFormat> {
    let declared = claimed.and_then(GraphFormat::from_mime);
    let detected = base_mime(detected);
    if declared.is_none()
        && GraphFormat::from_mime(&detected).is_none()
        && !LOOKED_AT.contains(&detected.as_str())
    {
        return None;
    }
    let found = graph_file::sniff(text);
    debug!(claimed = ?claimed, detected = %detected, format = ?found.map(GraphFormat::name), "graph sniff");
    found
}

/// [`sniff`] for bytes, for the offline check.
pub fn sniff_bytes(data: &[u8], claimed: Option<&str>, detected: &str) -> Option<GraphFormat> {
    let head = &data[..data.len().min(64 * 1024)];
    let text = match std::str::from_utf8(head) {
        Ok(t) => t,
        Err(e) if e.error_len().is_none() => std::str::from_utf8(&head[..e.valid_up_to()]).ok()?,
        Err(_) => return None,
    };
    sniff(text, claimed, detected)
}

/// Reads a graph file into one part holding its facts, or `None` when `data` is not a
/// graph file (a JSON document that only has a `nodes` key).
pub fn preprocess_graph(
    data: &[u8],
    claimed: Option<&str>,
    detected: &str,
    file: Option<&str>,
) -> Option<Result<Vec<LocatedInput>>> {
    let text = std::str::from_utf8(data).ok()?;
    let format = sniff(text, claimed, detected)?;
    let started = std::time::Instant::now();
    info!(
        file = file.unwrap_or(""),
        format = format.name(),
        bytes = data.len(),
        "graph input detected"
    );
    let (format, doc) = match graph_file::read(text, format) {
        Ok(Some(d)) => d,
        Ok(None) => {
            info!(
                file = file.unwrap_or(""),
                "json has nodes but is not shaped like a graph; read as a tree"
            );
            return None;
        }
        // Broken JSON gets its error from the JSON reader, with line and column.
        Err(e) if matches!(format, GraphFormat::NodeLink | GraphFormat::Cytoscape) => {
            debug!(error = %e, "graph json candidate unreadable; left to the json reader");
            return None;
        }
        Err(e) => {
            warn!(file = file.unwrap_or(""), format = format.name(), error = %e, "graph input unreadable");
            return Some(Err(EngineError::UnprocessableEntity(format!(
                "{}: {e}",
                format.name()
            ))));
        }
    };
    Some(Ok(vec![part(format, doc, file, None, started)]))
}

fn part(
    format: GraphFormat,
    doc: GraphFile,
    file: Option<&str>,
    origin: Option<DerivedFrom>,
    started: std::time::Instant,
) -> LocatedInput {
    let (nodes, edges) = (doc.nodes.len(), doc.edges.len());
    let (prebuilt, warnings) = build(format, doc, file, origin);
    info!(
        file = file.unwrap_or(""),
        format = format.name(),
        nodes,
        edges,
        entities = prebuilt.entities.len(),
        relations = prebuilt.relations.len(),
        held = prebuilt.held.len(),
        warnings = warnings.len(),
        ms = started.elapsed().as_millis() as u64,
        "graph input read without a model"
    );
    let mut part = LocatedInput::new(
        PreprocessedInput {
            columns: None,
            table_name: None,
            modality: Modality::Text,
            detected_mime: format.mime().to_string(),
            duration_ms: None,
            chunks: Vec::new(),
        },
        None,
    );
    part.prebuilt = Some(prebuilt);
    part.warnings = warnings;
    part
}

/// True for a CSV file whose header is a Neo4j admin-import header.
pub fn neo4j_kind(data: &[u8]) -> Option<Neo4jFile> {
    let head = &data[..data.len().min(8192)];
    let text = String::from_utf8_lossy(head);
    let line = text.trim_start_matches('\u{feff}').lines().next()?;
    graph_file::neo4j_header_kind(line)
}

/// True for the `meta.json` or `schema.ogs.json` this engine writes beside a Neo4j
/// export's `nodes.csv`: the run's meta and the schema, not facts.
pub fn is_export_sidecar(name: &str, data: &[u8]) -> bool {
    let base = name.rsplit(['/', '\\']).next().unwrap_or(name);
    match base {
        "meta.json" => export_meta(data).is_some(),
        "schema.ogs.json" => {
            let head = String::from_utf8_lossy(&data[..data.len().min(4096)]);
            head.contains("ontology-graph-spec")
        }
        _ => false,
    }
}

/// The run's meta from an export's `meta.json`, as the lineage its facts derive from.
fn export_meta(data: &[u8]) -> Option<DerivedFrom> {
    let v: Value = serde_json::from_slice(data).ok()?;
    let o = v.as_object()?;
    let text = |k: &str| o.get(k).and_then(Value::as_str).map(str::to_string);
    let (blake, strategy) = (text("source_blake3")?, text("extraction_strategy")?);
    Some(DerivedFrom {
        source_blake3: blake,
        strategy,
        models: text("model_used").into_iter().collect(),
        ..DerivedFrom::default()
    })
}

fn dir_of(path: &str) -> &str {
    path.rfind('/').map(|i| &path[..i]).unwrap_or("")
}

/// Takes the Neo4j CSV files of an archive or folder out of `entries` and reads them as
/// one graph, so `:START_ID` and `:END_ID` link nodes across files; the export's
/// `meta.json` and `schema.ogs.json` beside them go too (the meta as the facts' origin).
/// `None` when there is no nodes file together with a relationships file.
pub fn take_neo4j<B: AsRef<[u8]>>(entries: &mut Vec<(String, B)>) -> Option<Result<LocatedInput>> {
    let kinds: Vec<Option<Neo4jFile>> = entries
        .iter()
        .map(|(p, d)| {
            p.to_ascii_lowercase()
                .ends_with(".csv")
                .then(|| neo4j_kind(d.as_ref()))
                .flatten()
        })
        .collect();
    let has = |k: Neo4jFile| kinds.contains(&Some(k));
    if !(has(Neo4jFile::Nodes) && has(Neo4jFile::Relationships)) {
        return None;
    }
    let started = std::time::Instant::now();
    let dirs: HashSet<&str> = entries
        .iter()
        .zip(&kinds)
        .filter(|(_, k)| k.is_some())
        .map(|((p, _), _)| dir_of(p))
        .collect();
    let mut taken: Vec<usize> = Vec::new();
    let mut origin: Option<DerivedFrom> = None;
    let mut notes: Vec<String> = Vec::new();
    for (i, (p, d)) in entries.iter().enumerate() {
        if kinds[i].is_some() {
            taken.push(i);
        } else if dirs.contains(dir_of(p)) && is_export_sidecar(p, d.as_ref()) {
            if p.ends_with("meta.json") {
                origin = export_meta(d.as_ref());
            } else {
                notes.push(format!(
                    "Neo4j CSV: {p} is the export's schema, not facts; not read as facts"
                ));
            }
            taken.push(i);
        }
    }
    let mut files: Vec<(String, String)> = Vec::new();
    let mut skipped: Vec<String> = Vec::new();
    for &i in &taken {
        if kinds[i].is_none() {
            continue;
        }
        let (p, d) = &entries[i];
        match std::str::from_utf8(d.as_ref()) {
            Ok(t) => files.push((p.clone(), t.to_string())),
            Err(_) => skipped.push(format!("Neo4j CSV: {p} is not UTF-8 text; skipped")),
        }
    }
    let refs: Vec<(Option<&str>, &str)> = files
        .iter()
        .map(|(p, t)| (Some(p.as_str()), t.as_str()))
        .collect();
    info!(
        files = refs.len(),
        meta = origin.is_some(),
        "neo4j csv files read together"
    );
    let res = graph_file::read_neo4j(&refs);
    drop(refs);
    drop(files);
    let mut k = 0;
    entries.retain(|_| {
        let keep = !taken.contains(&k);
        k += 1;
        keep
    });
    Some(
        res.map_err(|e| EngineError::UnprocessableEntity(format!("Neo4j CSV: {e}")))
            .map(|doc| {
                let mut p = part(GraphFormat::Neo4jCsv, doc, None, origin, started);
                p.warnings.extend(skipped);
                p.notes.extend(notes);
                p
            }),
    )
}

/// A list from a value: an array, a JSON list in text, or `a;b` / `a,b` text.
fn list(v: &Value, sep: char) -> Vec<String> {
    match v {
        Value::Array(a) => a.iter().map(graph_file::value_text).collect(),
        Value::String(s) => {
            let t = s.trim();
            if t.starts_with('[') {
                if let Ok(Value::Array(a)) = serde_json::from_str::<Value>(t) {
                    return a.iter().map(graph_file::value_text).collect();
                }
            }
            t.split(sep)
                .map(str::trim)
                .filter(|x| !x.is_empty())
                .map(str::to_string)
                .collect()
        }
        Value::Null => Vec::new(),
        other => vec![graph_file::value_text(other)],
    }
    .into_iter()
    .filter(|s| !s.trim().is_empty())
    .collect()
}

fn push_unique(to: &mut Vec<String>, items: Vec<String>) {
    for i in items {
        if !to.contains(&i) {
            to.push(i);
        }
    }
}

/// The engine's lineage keys taken out of `props`.
fn take_lineage(props: &mut BTreeMap<String, Value>) -> DerivedFrom {
    let mut d = DerivedFrom::default();
    for k in LINEAGE_KEYS {
        let Some(v) = props.remove(*k) else { continue };
        match *k {
            "source_blake3" => d.source_blake3 = graph_file::value_text(&v),
            "strategy" => d.strategy = graph_file::value_text(&v),
            "accepted_by" => d.accepted_by = graph_file::value_text(&v),
            "models" => push_unique(&mut d.models, list(&v, ',')),
            "confidence" => {
                d.confidence = v
                    .as_f64()
                    .or_else(|| v.as_str().and_then(|s| s.trim().parse().ok()))
            }
            "locator" => push_unique(&mut d.locators, vec![graph_file::value_text(&v)]),
            "locators" => push_unique(&mut d.locators, list(&v, '\u{0}')),
            "evidence" => push_unique(&mut d.evidences, vec![graph_file::value_text(&v)]),
            "evidences" => push_unique(&mut d.evidences, list(&v, '\u{0}')),
            _ => {}
        }
    }
    d.locators.retain(|s| !s.is_empty());
    d.evidences.retain(|s| !s.is_empty());
    d
}

/// A Mermaid export's `%% lineage.<key>` and `%% provenance.<key>` comments.
fn comment_lineage(
    comments: &HashMap<&str, (Option<&str>, Option<&str>)>,
    key: &str,
) -> DerivedFrom {
    let mut d = DerivedFrom::default();
    let Some((lineage, places)) = comments.get(key) else {
        return d;
    };
    if let Some(l) = lineage {
        for pair in l.split("; ") {
            let Some((k, v)) = pair.split_once('=') else {
                continue;
            };
            match k.trim() {
                "accepted_by" => d.accepted_by = v.to_string(),
                "strategy" => d.strategy = v.to_string(),
                "models" => push_unique(&mut d.models, list(&Value::from(v), ',')),
                "source_blake3" => d.source_blake3 = v.to_string(),
                _ => {}
            }
        }
    }
    if let Some(p) = places {
        push_unique(&mut d.locators, p.split("; ").map(str::to_string).collect());
    }
    d
}

/// A type name: kept when it is one word (`Person`, `Software_Company`), else its words
/// in PascalCase (`software company` → `SoftwareCompany`).
fn type_name(raw: &str) -> Option<String> {
    let t = raw.trim();
    if t.is_empty() {
        return None;
    }
    if t.chars().all(|c| c.is_alphanumeric() || c == '_') {
        return Some(t.to_string());
    }
    let out: String = t
        .split(|c: char| !c.is_alphanumeric())
        .filter(|w| !w.is_empty())
        .map(|w| {
            let mut cs = w.chars();
            match cs.next() {
                Some(f) => f.to_uppercase().chain(cs).collect::<String>(),
                None => String::new(),
            }
        })
        .collect();
    (!out.is_empty()).then_some(out)
}

/// A relation type in UPPER_SNAKE case.
fn relation_name(raw: &str) -> Option<String> {
    let t = raw.trim();
    if t.is_empty() {
        return None;
    }
    if t.chars()
        .all(|c| c.is_ascii_uppercase() || c.is_ascii_digit() || c == '_')
    {
        return Some(t.to_string());
    }
    let n = crate::schema::turtle::upper_snake(t);
    (!n.is_empty()).then_some(n)
}

/// The first text of a type value (a string or a list) and the rest of a list.
fn type_values(v: &Value) -> Vec<String> {
    match v {
        Value::Array(a) => a
            .iter()
            .map(graph_file::value_text)
            .filter(|s| !s.trim().is_empty())
            .collect(),
        Value::String(s) if !s.trim().is_empty() => vec![s.clone()],
        _ => Vec::new(),
    }
}

fn prov(at: &oa_convert::Locator, quote: &str, file: Option<&str>) -> Provenance {
    let mut doc = super::document::to_doc(at);
    if doc.file.is_none() {
        doc.file = file.map(str::to_string);
    }
    let mut p = Provenance::empty(Modality::Text);
    p.evidence = (!quote.is_empty()).then(|| quote.to_string());
    p.verified = Some(true);
    p.set_doc(doc);
    p
}

fn add_prov(to: &mut Vec<Provenance>, p: Provenance) {
    if to.len() < MAX_LOCATIONS && !to.iter().any(|q| q.doc == p.doc) {
        to.push(p);
    }
}

fn lineage_of(d: DerivedFrom, origin: Option<&DerivedFrom>) -> Option<Box<FactLineage>> {
    let mut d = d;
    if let Some(o) = origin {
        if d.source_blake3.is_empty() {
            d.source_blake3 = o.source_blake3.clone();
        }
        if d.strategy.is_empty() {
            d.strategy = o.strategy.clone();
        }
        if d.models.is_empty() {
            d.models = o.models.clone();
        }
    }
    (!d.is_empty()).then(|| Box::new(FactLineage::pending(d)))
}

/// True when the props look like this engine's lineage columns.
fn has_engine_lineage(props: &BTreeMap<String, Value>) -> bool {
    props.contains_key("source_blake3")
        && (props.contains_key("strategy") || props.contains_key("accepted_by"))
}

/// The id a node's display id shows (`Person\0p1` → `p1`).
fn shown(key: &str) -> &str {
    key.rsplit('\u{0}').next().unwrap_or(key)
}

/// Turns what a graph file states into entities and relations; returns the warnings too.
fn build(
    format: GraphFormat,
    doc: GraphFile,
    file: Option<&str>,
    origin: Option<DerivedFrom>,
) -> (Prebuilt, Vec<String>) {
    let GraphFile {
        nodes,
        edges,
        graph,
        comments,
        engine,
        mut warnings,
        mut notes,
        ..
    } = doc;
    let fname = format.name();
    // This engine's own output: its lineage is not the facts' properties.
    let engine = engine
        || origin.is_some()
        || (graph.contains_key("source_blake3") && graph.contains_key("extraction_strategy"))
        || nodes.iter().take(8).any(|n| has_engine_lineage(&n.props))
        || edges.iter().take(8).any(|e| has_engine_lineage(&e.props));
    let mut by_comment: HashMap<&str, (Option<&str>, Option<&str>)> = HashMap::new();
    for (k, v) in &comments {
        if let Some(key) = k.strip_prefix("lineage.") {
            by_comment.entry(key).or_default().0 = Some(v.as_str());
        } else if let Some(key) = k.strip_prefix("provenance.") {
            by_comment.entry(key).or_default().1 = Some(v.as_str());
        }
    }
    if engine {
        info!(
            format = fname,
            "graph written by ontology-anything; lineage columns kept as derived_from"
        );
    }
    let mut entities: Vec<Entity> = Vec::with_capacity(nodes.len());
    let mut by_key: HashMap<String, usize> = HashMap::with_capacity(nodes.len());
    // The file's own id of each entity, for a Mermaid export's comments.
    let mut file_ids: Vec<String> = Vec::with_capacity(nodes.len());
    let mut used: HashSet<String> = HashSet::with_capacity(nodes.len());
    let mut held: Vec<HeldFact> = Vec::new();
    let mut repeated: BTreeMap<String, usize> = BTreeMap::new();
    let mut entity_id = |ty: &str, name: &str, key: &str, own: Option<&str>| -> String {
        if let Some(own) = own.filter(|o| is_stable_id(o) && !used.contains(*o)) {
            used.insert(own.to_string());
            return own.to_string();
        }
        let mut id = stable_entity_id(ty, name);
        if !used.insert(id.clone()) {
            // Two nodes with one type and name: told apart by their ids in the file.
            id = stable_entity_id(ty, &format!("{name}\u{0}{key}"));
            used.insert(id.clone());
        }
        id
    };
    for n in nodes {
        let key = GraphFile::key(n.space.as_deref(), &n.id);
        let mut props = n.props;
        let mut derived = if engine {
            take_lineage(&mut props)
        } else {
            DerivedFrom::default()
        };
        if format == GraphFormat::Mermaid && engine {
            derived = comment_lineage(&by_comment, &n.id);
        }
        // Type.
        let mut types: Vec<String> = Vec::new();
        for k in NODE_TYPE_KEYS {
            if let Some(v) = props.get(*k) {
                let vs = type_values(v);
                if !vs.is_empty() {
                    types = vs;
                    props.remove(*k);
                    break;
                }
            }
        }
        let named = props.contains_key("name") || props.contains_key("title");
        if types.is_empty() && named {
            if let Some(v) = props.get("label") {
                types = type_values(v);
                if !types.is_empty() {
                    props.remove("label");
                }
            }
        }
        let types: Vec<String> = types.iter().filter_map(|t| type_name(t)).collect();
        let ty = types
            .first()
            .cloned()
            .or_else(|| n.space.as_deref().and_then(type_name))
            .unwrap_or_else(|| "Node".to_string());
        // Name.
        let name = ["name", "title", "label"]
            .iter()
            .find_map(|k| {
                props
                    .get(*k)
                    .map(graph_file::value_text)
                    .filter(|s| !s.trim().is_empty())
            })
            .unwrap_or_else(|| n.id.clone());
        if props
            .get("label")
            .is_some_and(|l| same_value(l, &Value::from(name.as_str())))
        {
            props.remove("label");
        }
        props.insert("name".to_string(), Value::from(name.clone()));
        if types.len() > 1 {
            props.insert(
                "types".to_string(),
                Value::Array(types.iter().map(|t| Value::from(t.as_str())).collect()),
            );
        }
        let aliases: Vec<String> = props
            .remove("aliases")
            .map(|v| list(&v, ';'))
            .unwrap_or_default()
            .into_iter()
            .filter(|a| *a != name)
            .collect();
        let p = prov(&n.at, &n.quote, file);
        if let Some(&k) = by_key.get(&key) {
            *repeated.entry(shown(&key).to_string()).or_insert(1) += 1;
            let e: &mut Entity = &mut entities[k];
            add_prov(&mut e.provenance, p.clone());
            let ename = e.display_name().unwrap_or_else(|| e.id.clone());
            if e.entity_type != ty {
                held.push(conflict_hold(
                    e.entity_type.clone(),
                    ename.clone(),
                    "type",
                    (
                        Value::from(e.entity_type.clone()),
                        e.provenance.first().cloned(),
                    ),
                    (Value::from(ty.clone()), Some(p.clone())),
                ));
            }
            for (pk, v) in props {
                match e.properties.get(&pk) {
                    None => {
                        e.properties.insert(pk, v);
                    }
                    Some(cur) if same_value(cur, &v) => {}
                    Some(cur) => held.push(conflict_hold(
                        e.entity_type.clone(),
                        ename.clone(),
                        &pk,
                        (cur.clone(), e.provenance.first().cloned()),
                        (v, Some(p.clone())),
                    )),
                }
            }
            push_unique(&mut e.aliases, aliases);
            continue;
        }
        let own = if !engine {
            None
        } else if format == GraphFormat::Mermaid {
            n.id.strip_prefix("n_")
        } else {
            Some(n.id.as_str())
        };
        let id = entity_id(&ty, &name, &key, own);
        by_key.insert(key, entities.len());
        file_ids.push(n.id.clone());
        entities.push(Entity {
            typed_by_source: false,
            id,
            entity_type: ty,
            properties: props,
            aliases,
            provenance: vec![p],
            confidence: Some(1.0),
            lineage: lineage_of(derived, origin.as_ref()),
            status: None,
            retracted_reason: None,
        });
    }
    for (id, n) in &repeated {
        notes.push(format!(
            "{fname}: node {id} declared {n} times; read as one entity"
        ));
    }
    let declared = entities.len();
    let mut relations: Vec<Relation> = Vec::with_capacity(edges.len());
    let mut rel_ids: HashSet<String> = HashSet::with_capacity(edges.len());
    let mut undeclared: Vec<String> = Vec::new();
    for e in edges {
        let mut ends = [0usize; 2];
        for (slot, key) in [&e.source, &e.target].into_iter().enumerate() {
            ends[slot] = match by_key.get(key) {
                Some(&k) => k,
                None => {
                    let id = shown(key).to_string();
                    if format.declares_nodes() {
                        undeclared.push(id.clone());
                    }
                    let eid = entity_id("Node", &id, key, None);
                    let mut properties = BTreeMap::new();
                    properties.insert("name".to_string(), Value::from(id.clone()));
                    by_key.insert(key.clone(), entities.len());
                    file_ids.push(id);
                    entities.push(Entity {
                        typed_by_source: false,
                        id: eid,
                        entity_type: "Node".to_string(),
                        properties,
                        aliases: Vec::new(),
                        provenance: vec![prov(&e.at, &e.quote, file)],
                        confidence: Some(1.0),
                        lineage: None,
                        status: None,
                        retracted_reason: None,
                    });
                    entities.len() - 1
                }
            };
        }
        let mut props = e.props;
        let mut derived = if engine {
            take_lineage(&mut props)
        } else {
            DerivedFrom::default()
        };
        let mut ty = None;
        for k in EDGE_TYPE_KEYS {
            if let Some(n) = props
                .get(*k)
                .map(graph_file::value_text)
                .and_then(|t| relation_name(&t))
            {
                if format == GraphFormat::Mermaid && engine {
                    let key = format!(
                        "{}-{}->{}",
                        file_ids[ends[0]],
                        graph_file::value_text(&props[*k]),
                        file_ids[ends[1]]
                    );
                    derived = comment_lineage(&by_comment, &key);
                }
                props.remove(*k);
                ty = Some(n);
                break;
            }
        }
        let ty = ty.unwrap_or_else(|| "RELATED_TO".to_string());
        if !e.directed {
            props.insert("directed".to_string(), Value::Bool(false));
        }
        let (sid, tid) = (entities[ends[0]].id.clone(), entities[ends[1]].id.clone());
        let own =
            e.id.filter(|i| engine && is_stable_id(i) && !rel_ids.contains(i));
        let id = match own {
            Some(i) => i,
            None => {
                let mut id = stable_relation_id(&ty, &sid, &tid);
                let mut n = 1;
                // A parallel edge (same type and ends) is a relation of its own.
                while rel_ids.contains(&id) {
                    n += 1;
                    id = stable_relation_id(&ty, &sid, &format!("{tid}\u{0}{n}"));
                }
                id
            }
        };
        rel_ids.insert(id.clone());
        relations.push(Relation {
            id,
            relation_type: ty,
            source_id: sid,
            target_id: tid,
            properties: props,
            provenance: vec![prov(&e.at, &e.quote, file)],
            confidence: Some(1.0),
            lineage: lineage_of(derived, origin.as_ref()),
            status: None,
            retracted_reason: None,
            roles: Default::default(),
        });
    }
    if !undeclared.is_empty() {
        let n = undeclared.len();
        undeclared.dedup();
        let shown: Vec<&str> = undeclared.iter().take(10).map(String::as_str).collect();
        warn!(
            format = fname,
            nodes = n,
            "edges name undeclared nodes; Node entities made"
        );
        warnings.push(format!(
            "{fname}: {} edge end{} name{} a node that is not declared ({}{}); a Node entity was made for each",
            n,
            if n == 1 { "" } else { "s" },
            if n == 1 { "s" } else { "" },
            shown.join(", "),
            if undeclared.len() > 10 { ", ..." } else { "" }
        ));
    }
    if entities.len() > declared {
        debug!(
            made = entities.len() - declared,
            "graph nodes made for edge ends"
        );
    }
    if !held.is_empty() {
        info!(
            format = fname,
            held = held.len(),
            "graph node declared twice with different values; later values held as conflict"
        );
    }
    if entities.is_empty() {
        notes.push(format!("{fname}: the graph has no nodes"));
    }
    (
        Prebuilt {
            entities,
            relations,
            notes,
            held,
            ..Prebuilt::default()
        },
        warnings,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn type_and_relation_names() {
        assert_eq!(type_name("Person").as_deref(), Some("Person"));
        assert_eq!(
            type_name("software company").as_deref(),
            Some("SoftwareCompany")
        );
        assert_eq!(relation_name("WORKS_AT").as_deref(), Some("WORKS_AT"));
        assert_eq!(relation_name("works at").as_deref(), Some("WORKS_AT"));
        assert_eq!(relation_name("worksAt").as_deref(), Some("WORKS_AT"));
        assert_eq!(relation_name("  ").as_deref(), None);
    }

    #[test]
    fn engine_lineage_columns_leave_the_properties() {
        let mut props: BTreeMap<String, Value> = BTreeMap::new();
        props.insert("source_blake3".into(), Value::from("abc"));
        props.insert("strategy".into(), Value::from("grounded_v17"));
        props.insert("models".into(), Value::from("deterministic"));
        props.insert("locator".into(), Value::from("x.ics, line 8"));
        props.insert(
            "locators".into(),
            Value::from("[\"x.ics, line 8\",\"x.ics, line 9\"]"),
        );
        props.insert("confidence".into(), Value::from(1));
        props.insert("name".into(), Value::from("Ann"));
        let d = take_lineage(&mut props);
        assert_eq!(props.len(), 1);
        assert_eq!(d.source_blake3, "abc");
        assert_eq!(d.models, vec!["deterministic"]);
        assert_eq!(d.locators, vec!["x.ics, line 8", "x.ics, line 9"]);
        assert_eq!(d.confidence, Some(1.0));
    }
}
