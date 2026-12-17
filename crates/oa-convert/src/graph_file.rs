//! Graph files read as nodes and edges without a model: GraphML, GEXF, GML, Graphviz
//! DOT, Mermaid flowcharts, Neo4j admin-import CSV, NetworkX node-link JSON and
//! Cytoscape.js JSON (Gephi, yEd, Cytoscape, NetworkX, Neo4j, Graphviz and Mermaid files,
//! and this engine's own `-f graphml`, `-f neo4j_csv` and `-f mermaid` output).
//!
//! A reader only reports what the file states: each node with its id and properties,
//! each edge with its ends, direction and properties, and where each is written (its
//! line, the element path of an XML element, the JSON Pointer of a JSON object). What a
//! node's type or name is, and which properties are lineage, is the caller's choice.
//! Parallel edges stay apart, and a node declared twice comes back twice, so the caller
//! sees the clash. XML is streamed with `quick-xml` (no DOM, no DTD entity expansion).

use std::collections::{BTreeMap, HashMap};

use serde_json::Value;

use crate::Locator;

/// Longest quote kept per node or edge, in characters.
const MAX_QUOTE: usize = 300;
/// Most warnings kept; the rest are counted in the last one.
const MAX_WARNINGS: usize = 50;

/// A graph file format.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GraphFormat {
    GraphMl,
    Gexf,
    Gml,
    Dot,
    Mermaid,
    Neo4jCsv,
    NodeLink,
    Cytoscape,
}

impl GraphFormat {
    pub const ALL: [GraphFormat; 8] = [
        GraphFormat::GraphMl,
        GraphFormat::Gexf,
        GraphFormat::Gml,
        GraphFormat::Dot,
        GraphFormat::Mermaid,
        GraphFormat::Neo4jCsv,
        GraphFormat::NodeLink,
        GraphFormat::Cytoscape,
    ];

    pub fn name(self) -> &'static str {
        match self {
            GraphFormat::GraphMl => "GraphML",
            GraphFormat::Gexf => "GEXF",
            GraphFormat::Gml => "GML",
            GraphFormat::Dot => "DOT",
            GraphFormat::Mermaid => "Mermaid",
            GraphFormat::Neo4jCsv => "Neo4j CSV",
            GraphFormat::NodeLink => "node-link JSON",
            GraphFormat::Cytoscape => "Cytoscape JSON",
        }
    }

    pub fn mime(self) -> &'static str {
        match self {
            GraphFormat::GraphMl => "application/graphml+xml",
            GraphFormat::Gexf => "application/gexf+xml",
            GraphFormat::Gml => "text/x-gml",
            GraphFormat::Dot => "text/vnd.graphviz",
            GraphFormat::Mermaid => "text/vnd.mermaid",
            GraphFormat::Neo4jCsv => "text/x-neo4j-csv",
            GraphFormat::NodeLink => "application/x-node-link+json",
            GraphFormat::Cytoscape => "application/x-cytoscape+json",
        }
    }

    /// The format a declared type (file extension or upload type) names.
    pub fn from_mime(mime: &str) -> Option<Self> {
        let base = mime
            .split(';')
            .next()
            .unwrap_or("")
            .trim()
            .to_ascii_lowercase();
        GraphFormat::ALL
            .into_iter()
            .find(|f| f.mime() == base)
            .or(match base.as_str() {
                "text/x-graphviz" | "text/x-dot" => Some(GraphFormat::Dot),
                "text/x-mermaid" => Some(GraphFormat::Mermaid),
                _ => None,
            })
    }

    /// True when the format declares its nodes apart from its edges, so an edge naming
    /// an undeclared node is worth a warning (DOT and Mermaid declare nodes by use).
    pub fn declares_nodes(self) -> bool {
        !matches!(self, GraphFormat::Dot | GraphFormat::Mermaid)
    }
}

/// A node as the file states it. `id` is unique in its id space (`space`, Neo4j only).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct GraphNode {
    pub id: String,
    /// Neo4j ID space (`:ID(Person)`).
    pub space: Option<String>,
    pub props: BTreeMap<String, Value>,
    pub at: Locator,
    pub quote: String,
}

/// An edge between two node keys ([`GraphFile::key`]).
#[derive(Debug, Clone, PartialEq)]
pub struct GraphEdge {
    pub id: Option<String>,
    pub source: String,
    pub target: String,
    pub directed: bool,
    pub props: BTreeMap<String, Value>,
    pub at: Locator,
    pub quote: String,
}

/// What a graph file states.
#[derive(Debug, Clone, Default)]
pub struct GraphFile {
    pub nodes: Vec<GraphNode>,
    pub edges: Vec<GraphEdge>,
    /// Attributes of the graph itself (GraphML graph `<data>`, DOT `graph [...]`).
    pub graph: BTreeMap<String, Value>,
    /// `%% key: value` comments of a Mermaid file, in file order.
    pub comments: Vec<(String, String)>,
    /// Written by ontology-anything (its Mermaid export header).
    pub engine: bool,
    /// Things read only in part or skipped (a hyperedge, a nested graph).
    pub warnings: Vec<String>,
    /// Things worth knowing that lose nothing.
    pub notes: Vec<String>,
    skipped_warnings: usize,
}

impl GraphFile {
    /// The key edges use for a node: its id, prefixed by its ID space when it has one.
    pub fn key(space: Option<&str>, id: &str) -> String {
        match space {
            Some(s) if !s.is_empty() => format!("{s}\u{0}{id}"),
            _ => id.to_string(),
        }
    }

    fn warn(&mut self, msg: String) {
        if self.warnings.len() < MAX_WARNINGS {
            tracing::debug!(warning = %msg, "graph file warning");
            self.warnings.push(msg);
        } else {
            self.skipped_warnings += 1;
        }
    }

    fn finish(mut self) -> Self {
        if self.skipped_warnings > 0 {
            self.warnings.push(format!(
                "{} more warnings not listed",
                self.skipped_warnings
            ));
            self.skipped_warnings = 0;
        }
        self
    }
}

fn clip(s: &str) -> String {
    crate::graph::clip_chars(s.trim(), MAX_QUOTE)
}

fn at_line(line: usize) -> Locator {
    Locator {
        line: Some(line as u32),
        ..Locator::default()
    }
}

fn floor_boundary(s: &str, at: usize) -> usize {
    let mut i = at.min(s.len());
    while !s.is_char_boundary(i) {
        i -= 1;
    }
    i
}

/// A value's text: strings as they are, other values as JSON.
pub fn value_text(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        Value::Null => String::new(),
        other => other.to_string(),
    }
}

/// `raw` typed as a GraphML, GEXF or Neo4j CSV attribute type (`int`, `long`, `float`,
/// `double`, `boolean`, `string`...). Text that does not parse stays text; a string that
/// is a JSON list (`["a","b"]`, how this engine writes lists) becomes the list.
pub fn typed(raw: &str, ty: &str) -> Value {
    let t = raw.trim();
    match ty.to_ascii_lowercase().as_str() {
        "int" | "integer" | "long" | "short" | "byte" => t
            .parse::<i64>()
            .map(Value::from)
            .unwrap_or_else(|_| Value::from(raw)),
        "float" | "double" | "number" => {
            if let Ok(i) = t.parse::<i64>() {
                // `1` in a double column is still the number one.
                return Value::from(i);
            }
            t.parse::<f64>()
                .ok()
                .and_then(serde_json::Number::from_f64)
                .map(Value::Number)
                .unwrap_or_else(|| Value::from(raw))
        }
        "boolean" | "bool" => match t.to_ascii_lowercase().as_str() {
            "true" | "1" | "yes" => Value::Bool(true),
            "false" | "0" | "no" => Value::Bool(false),
            _ => Value::from(raw),
        },
        "liststring" => {
            let inner = t.strip_prefix('[').and_then(|s| s.strip_suffix(']'));
            let items: Vec<Value> = match inner {
                Some(i) => i.split(',').map(|s| Value::from(s.trim())).collect(),
                None => t.split('|').map(|s| Value::from(s.trim())).collect(),
            };
            Value::Array(items)
        }
        _ => json_list(t).unwrap_or_else(|| Value::from(raw)),
    }
}

/// `["a","b"]` as a list, when the text is a JSON list.
fn json_list(t: &str) -> Option<Value> {
    if !(t.starts_with('[') && t.ends_with(']')) {
        return None;
    }
    match serde_json::from_str::<Value>(t) {
        Ok(v @ Value::Array(_)) => Some(v),
        _ => None,
    }
}

/// Adds `v` under `key`; a second different value makes the property a list.
fn add_prop(props: &mut BTreeMap<String, Value>, key: String, v: Value) {
    match props.get_mut(&key) {
        None => {
            props.insert(key, v);
        }
        Some(Value::Array(a)) if !v.is_array() => {
            if !a.contains(&v) {
                a.push(v);
            }
        }
        Some(cur) => {
            if *cur != v {
                let first = cur.take();
                *cur = Value::Array(vec![first, v]);
            }
        }
    }
}

/// The local name of the first element of an XML text, after its declaration,
/// comments and doctype.
fn xml_root(head: &str) -> Option<&str> {
    let mut s = head;
    loop {
        s = s.trim_start();
        if let Some(rest) = s.strip_prefix("<?") {
            s = &rest[rest.find("?>")? + 2..];
        } else if let Some(rest) = s.strip_prefix("<!--") {
            s = &rest[rest.find("-->")? + 3..];
        } else if s.starts_with("<!") {
            // A doctype, maybe with an internal subset in brackets.
            let close = match (s.find('['), s.find('>')) {
                (Some(b), Some(g)) if b < g => s[b..].find("]>").map(|i| b + i + 2)?,
                (_, Some(g)) => g + 1,
                _ => return None,
            };
            s = &s[close..];
        } else {
            let rest = s.strip_prefix('<')?;
            let end = rest
                .find(|c: char| c.is_whitespace() || c == '>' || c == '/')
                .unwrap_or(rest.len());
            let q = &rest[..end];
            return Some(q.rsplit(':').next().unwrap_or(q));
        }
    }
}

/// The text without a leading byte order mark.
fn body(text: &str) -> &str {
    text.trim_start_matches('\u{feff}')
}

/// The graph format `text` is written in, from its content (and, for the line-based
/// formats DOT, Mermaid and GML, nothing else): an XML root `graphml` or `gexf`, a JSON
/// object with `nodes` or `elements`, a `digraph {` / `graph {` statement, a `graph LR`
/// or `flowchart TD` header, a GML `graph [`, or a CSV header with Neo4j's `:ID` or
/// `:START_ID` and `:END_ID` columns. A JSON object is only a candidate: [`read`] says
/// `None` when its shape is not a graph.
pub fn sniff(text: &str) -> Option<GraphFormat> {
    let b = body(text).trim_start();
    let head = &b[..floor_boundary(b, 64 * 1024)];
    if head.starts_with('<') {
        return match xml_root(head)? {
            "graphml" => Some(GraphFormat::GraphMl),
            "gexf" => Some(GraphFormat::Gexf),
            _ => None,
        };
    }
    if head.starts_with('{') {
        if head.contains("\"elements\"") {
            return Some(GraphFormat::Cytoscape);
        }
        if head.contains("\"nodes\"") {
            return Some(
                if head.contains("\"data\"") && !head.contains("\"links\"") {
                    GraphFormat::Cytoscape
                } else {
                    GraphFormat::NodeLink
                },
            );
        }
        return None;
    }
    if head.starts_with('[') {
        return (head.contains("\"group\"") && head.contains("\"data\""))
            .then_some(GraphFormat::Cytoscape);
    }
    if is_dot(head) {
        return Some(GraphFormat::Dot);
    }
    if is_mermaid(head) {
        return Some(GraphFormat::Mermaid);
    }
    if is_gml(head) {
        return Some(GraphFormat::Gml);
    }
    let first = head.lines().next().unwrap_or("");
    if neo4j_header_kind(first).is_some() {
        return Some(GraphFormat::Neo4jCsv);
    }
    None
}

/// Reads `text` as `format`, with the format it turned out to be (a JSON candidate may be
/// node-link or Cytoscape). `Ok(None)` when a JSON candidate is not shaped like a graph
/// after all (a JSON document that merely has a `nodes` key).
pub fn read(text: &str, format: GraphFormat) -> Result<Option<(GraphFormat, GraphFile)>, String> {
    let text = body(text);
    let (format, doc) = match format {
        GraphFormat::GraphMl => (format, read_graphml(text)?),
        GraphFormat::Gexf => (format, read_gexf(text)?),
        GraphFormat::Gml => (format, read_gml(text)?),
        GraphFormat::Dot => (format, read_dot(text)?),
        GraphFormat::Mermaid => (format, read_mermaid(text)?),
        GraphFormat::Neo4jCsv => (format, read_neo4j(&[(None, text)])?),
        GraphFormat::NodeLink | GraphFormat::Cytoscape => match read_json(text)? {
            Some(d) => d,
            None => return Ok(None),
        },
    };
    Ok(Some((format, doc.finish())))
}

// ---------------------------------------------------------------------------------------
// XML: GraphML and GEXF

/// Counts lines up to a byte offset; offsets only grow, so the text is scanned once.
struct Lines<'a> {
    text: &'a str,
    pos: usize,
    line: usize,
}

impl<'a> Lines<'a> {
    fn new(text: &'a str) -> Self {
        Lines {
            text,
            pos: 0,
            line: 1,
        }
    }

    fn at(&mut self, pos: usize) -> usize {
        let pos = floor_boundary(self.text, pos);
        if pos > self.pos {
            self.line += self.text.as_bytes()[self.pos..pos]
                .iter()
                .filter(|&&b| b == b'\n')
                .count();
            self.pos = pos;
        }
        self.line
    }
}

/// The element path of the open elements (`/graphml/graph[1]/node[2]`).
/// Also checks that each end tag closes the element it should (the event walker does
/// not), keeping the first mismatch.
#[derive(Default)]
struct XmlPath {
    stack: Vec<(String, String, HashMap<String, u32>)>,
    error: Option<String>,
}

impl XmlPath {
    fn push(&mut self, name: &str) {
        let path = match self.stack.last_mut() {
            None => format!("/{name}"),
            Some((parent, _, counts)) => {
                let n = counts.entry(name.to_string()).or_insert(0);
                *n += 1;
                format!("{parent}/{name}[{n}]")
            }
        };
        self.stack.push((path, name.to_string(), HashMap::new()));
    }

    fn pop(&mut self, name: &str, line: usize) {
        match self.stack.pop() {
            Some((_, open, _)) if open == name => {}
            Some((_, open, _)) => {
                self.error
                    .get_or_insert(format!("line {line}: </{name}> closes <{open}>"));
            }
            None => {
                self.error
                    .get_or_insert(format!("line {line}: </{name}> closes nothing"));
            }
        }
    }

    fn current(&self) -> String {
        self.stack
            .last()
            .map(|(p, ..)| p.clone())
            .unwrap_or_default()
    }

    /// The well-formedness error, or a warning when the file ends inside an element.
    fn finish(self, format: &str, doc: &mut GraphFile) -> Result<(), String> {
        if let Some(e) = self.error {
            return Err(format!("{format} is not well-formed XML: {e}"));
        }
        if let Some((_, open, _)) = self.stack.last() {
            doc.warn(format!(
                "{format}: the file ends inside <{open}> (cut off?); read as far as it goes"
            ));
        }
        Ok(())
    }
}

/// The start tag at byte `pos`, as a quote.
fn tag_quote(text: &str, pos: usize) -> String {
    let pos = floor_boundary(text, pos);
    let rest = &text[pos..];
    let rest = rest.trim_start();
    let end = rest.find('>').map(|i| i + 1).unwrap_or(rest.len());
    clip(&rest[..floor_boundary(rest, end)])
}

fn xml_at(lines: &mut Lines<'_>, path: &XmlPath, pos: usize, text: &str) -> Locator {
    // The event starts at `pos`, which may be the whitespace before the tag.
    let skip = text[floor_boundary(text, pos)..].len()
        - text[floor_boundary(text, pos)..].trim_start().len();
    Locator {
        line: Some(lines.at(pos + skip) as u32),
        pointer: Some(path.current()),
        ..Locator::default()
    }
}

struct KeyDef {
    name: String,
    ty: String,
    for_: String,
    default: Option<String>,
    graphics: bool,
}

enum Open {
    Graph,
    Node(GraphNode),
    Edge(GraphEdge),
    Hyper { id: String, ends: Vec<String> },
}

/// A `<data>` (GraphML) value being read.
struct DataRead {
    key: String,
    text: String,
    label: String,
    nested: usize,
    in_label: bool,
}

fn apply_defaults(props: &mut BTreeMap<String, Value>, keys: &HashMap<String, KeyDef>, of: &str) {
    for k in keys.values() {
        if (k.for_ == of || k.for_ == "all") && !props.contains_key(&k.name) {
            if let Some(d) = &k.default {
                props.insert(k.name.clone(), typed(d, &k.ty));
            }
        }
    }
}

fn read_graphml(text: &str) -> Result<GraphFile, String> {
    let mut doc = GraphFile::default();
    let mut keys: HashMap<String, KeyDef> = HashMap::new();
    let mut key_open: Option<String> = None;
    let mut in_default = false;
    let mut default_text = String::new();
    let mut open: Vec<Open> = Vec::new();
    let mut directed_stack: Vec<bool> = Vec::new();
    let mut data: Option<DataRead> = None;
    let mut lines = Lines::new(text);
    let mut path = XmlPath::default();
    let mut hyper = 0usize;
    crate::xml::walk_at(text, |ev, pos| match ev {
        crate::xml::Ev::Start { ref name, .. } => {
            path.push(name);
            if let Some(d) = data.as_mut() {
                d.nested += 1;
                if name == "NodeLabel" || name == "EdgeLabel" {
                    d.in_label = true;
                }
                return;
            }
            match name.as_str() {
                "key" => {
                    let id = ev.attr("id").unwrap_or("").to_string();
                    let def = KeyDef {
                        name: ev
                            .attr("attr.name")
                            .map(str::to_string)
                            .unwrap_or_else(|| id.clone()),
                        ty: ev.attr("attr.type").unwrap_or("string").to_string(),
                        for_: ev.attr("for").unwrap_or("all").to_string(),
                        default: None,
                        graphics: ev.attr("yfiles.type").is_some(),
                    };
                    keys.insert(id.clone(), def);
                    key_open = Some(id);
                }
                "default" if key_open.is_some() => {
                    in_default = true;
                    default_text.clear();
                }
                "graph" => {
                    let directed = match ev.attr("edgedefault") {
                        Some(d) => d != "undirected",
                        None => directed_stack.last().copied().unwrap_or(true),
                    };
                    if let Some(Open::Node(n)) =
                        open.iter().rev().find(|o| matches!(o, Open::Node(_)))
                    {
                        let gid = ev.attr("id").unwrap_or("").to_string();
                        let nid = n.id.clone();
                        doc.warn(format!(
                            "GraphML: nested graph {} in node {nid} read into the outer graph",
                            if gid.is_empty() { "(unnamed)".to_string() } else { gid }
                        ));
                    }
                    directed_stack.push(directed);
                    open.push(Open::Graph);
                }
                "node" => {
                    let id = ev.attr("id").unwrap_or("").to_string();
                    open.push(Open::Node(GraphNode {
                        id,
                        at: xml_at(&mut lines, &path, pos, text),
                        quote: tag_quote(text, pos),
                        ..GraphNode::default()
                    }));
                }
                "edge" => {
                    let directed = match ev.attr("directed") {
                        Some(d) => d == "true" || d == "1",
                        None => directed_stack.last().copied().unwrap_or(true),
                    };
                    open.push(Open::Edge(GraphEdge {
                        id: ev.attr("id").map(str::to_string),
                        source: ev.attr("source").unwrap_or("").to_string(),
                        target: ev.attr("target").unwrap_or("").to_string(),
                        directed,
                        props: BTreeMap::new(),
                        at: xml_at(&mut lines, &path, pos, text),
                        quote: tag_quote(text, pos),
                    }));
                }
                "hyperedge" => {
                    hyper += 1;
                    open.push(Open::Hyper {
                        id: ev
                            .attr("id")
                            .map(str::to_string)
                            .unwrap_or_else(|| format!("#{hyper}")),
                        ends: Vec::new(),
                    });
                }
                "endpoint" => {
                    if let Some(Open::Hyper { ends, .. }) = open.last_mut() {
                        ends.push(ev.attr("node").unwrap_or("").to_string());
                    }
                }
                "data" => {
                    data = Some(DataRead {
                        key: ev.attr("key").unwrap_or("").to_string(),
                        text: String::new(),
                        label: String::new(),
                        nested: 0,
                        in_label: false,
                    });
                }
                _ => {}
            }
        }
        crate::xml::Ev::Text(t) => {
            if let Some(d) = data.as_mut() {
                if d.in_label {
                    d.label.push_str(&t);
                } else if d.nested == 0 {
                    d.text.push_str(&t);
                }
            } else if in_default {
                default_text.push_str(&t);
            }
        }
        crate::xml::Ev::End { ref name } => {
            path.pop(name, lines.at(pos));
            if let Some(d) = data.as_mut() {
                if d.nested > 0 {
                    d.nested -= 1;
                    if name == "NodeLabel" || name == "EdgeLabel" {
                        d.in_label = false;
                    }
                    return;
                }
            }
            match name.as_str() {
                "data" => {
                    let Some(d) = data.take() else { return };
                    let def = keys.get(&d.key);
                    let (key, value) = if def.is_some_and(|k| k.graphics) || !d.label.is_empty() {
                        let l = d.label.trim();
                        if l.is_empty() {
                            return;
                        }
                        ("label".to_string(), Value::from(l))
                    } else {
                        let name = def.map(|k| k.name.clone()).unwrap_or(d.key.clone());
                        let ty = def.map(|k| k.ty.as_str()).unwrap_or("string");
                        (name, typed(&d.text, ty))
                    };
                    match open.last_mut() {
                        Some(Open::Node(n)) => add_prop(&mut n.props, key, value),
                        Some(Open::Edge(e)) => add_prop(&mut e.props, key, value),
                        Some(Open::Graph) => add_prop(&mut doc.graph, key, value),
                        _ => {}
                    }
                }
                "default" if in_default => {
                    in_default = false;
                    if let Some(k) = key_open.as_ref().and_then(|id| keys.get_mut(id)) {
                        k.default = Some(std::mem::take(&mut default_text));
                    }
                }
                "key" => key_open = None,
                "graph" => {
                    directed_stack.pop();
                    if matches!(open.last(), Some(Open::Graph)) {
                        open.pop();
                    }
                }
                "node" => {
                    if let Some(Open::Node(mut n)) = open.pop() {
                        apply_defaults(&mut n.props, &keys, "node");
                        doc.nodes.push(n);
                    }
                }
                "edge" => {
                    if let Some(Open::Edge(mut e)) = open.pop() {
                        apply_defaults(&mut e.props, &keys, "edge");
                        doc.edges.push(e);
                    }
                }
                "hyperedge" => {
                    if let Some(Open::Hyper { id, ends }) = open.pop() {
                        doc.warn(format!(
                            "GraphML: hyperedge {id} joining {} skipped: a relation joins two nodes",
                            ends.join(", ")
                        ));
                    }
                }
                _ => {}
            }
        }
    })
    .map_err(|e| format!("GraphML is not well-formed XML: {e}"))?;
    path.finish("GraphML", &mut doc)?;
    // Nodes and edges still open where the file ends keep what was read of them.
    for o in open {
        match o {
            Open::Node(mut n) => {
                apply_defaults(&mut n.props, &keys, "node");
                doc.nodes.push(n);
            }
            Open::Edge(mut e) => {
                apply_defaults(&mut e.props, &keys, "edge");
                doc.edges.push(e);
            }
            _ => {}
        }
    }
    Ok(doc)
}

struct GexfAttr {
    title: String,
    ty: String,
    default: Option<String>,
}

fn read_gexf(text: &str) -> Result<GraphFile, String> {
    let mut doc = GraphFile::default();
    // (class, id) → attribute
    let mut attrs: HashMap<(String, String), GexfAttr> = HashMap::new();
    let mut class = String::from("node");
    let mut attr_open: Option<(String, String)> = None;
    let mut in_default = false;
    let mut default_text = String::new();
    let mut directed = true;
    let mut open: Vec<Open> = Vec::new();
    let mut lines = Lines::new(text);
    let mut path = XmlPath::default();
    let mut nested_named: Vec<String> = Vec::new();
    crate::xml::walk_at(text, |ev, pos| match ev {
        crate::xml::Ev::Start { ref name, .. } => {
            path.push(name);
            match name.as_str() {
                "graph" => {
                    directed = ev.attr("defaultedgetype") != Some("undirected");
                }
                "attributes" => class = ev.attr("class").unwrap_or("node").to_string(),
                "attribute" => {
                    let id = ev.attr("id").unwrap_or("").to_string();
                    let a = GexfAttr {
                        title: ev
                            .attr("title")
                            .map(str::to_string)
                            .unwrap_or_else(|| id.clone()),
                        ty: ev.attr("type").unwrap_or("string").to_string(),
                        default: None,
                    };
                    attrs.insert((class.clone(), id.clone()), a);
                    attr_open = Some((class.clone(), id));
                }
                "default" if attr_open.is_some() => {
                    in_default = true;
                    default_text.clear();
                }
                "nodes" => {
                    if let Some(Open::Node(n)) = open.last() {
                        if !nested_named.contains(&n.id) {
                            nested_named.push(n.id.clone());
                        }
                    }
                }
                "node" => {
                    let mut props = BTreeMap::new();
                    if let Some(l) = ev.attr("label") {
                        props.insert("label".to_string(), Value::from(l));
                    }
                    open.push(Open::Node(GraphNode {
                        id: ev.attr("id").unwrap_or("").to_string(),
                        props,
                        at: xml_at(&mut lines, &path, pos, text),
                        quote: tag_quote(text, pos),
                        ..GraphNode::default()
                    }));
                }
                "edge" => {
                    let mut props = BTreeMap::new();
                    for k in ["label", "kind", "weight"] {
                        if let Some(v) = ev.attr(k) {
                            let v = if k == "weight" {
                                typed(v, "double")
                            } else {
                                Value::from(v)
                            };
                            props.insert(k.to_string(), v);
                        }
                    }
                    let d = match ev.attr("type") {
                        Some("undirected") | Some("mutual") => false,
                        Some(_) => true,
                        None => directed,
                    };
                    open.push(Open::Edge(GraphEdge {
                        id: ev.attr("id").map(str::to_string),
                        source: ev.attr("source").unwrap_or("").to_string(),
                        target: ev.attr("target").unwrap_or("").to_string(),
                        directed: d,
                        props,
                        at: xml_at(&mut lines, &path, pos, text),
                        quote: tag_quote(text, pos),
                    }));
                }
                "attvalue" => {
                    let of = match open.last() {
                        Some(Open::Node(_)) => "node",
                        Some(Open::Edge(_)) => "edge",
                        _ => return,
                    };
                    let id = ev.attr("for").or(ev.attr("id")).unwrap_or("").to_string();
                    let raw = ev.attr("value").unwrap_or("");
                    let (key, value) = match attrs.get(&(of.to_string(), id.clone())) {
                        Some(a) => (a.title.clone(), typed(raw, &a.ty)),
                        None => (id, Value::from(raw)),
                    };
                    match open.last_mut() {
                        Some(Open::Node(n)) => add_prop(&mut n.props, key, value),
                        Some(Open::Edge(e)) => add_prop(&mut e.props, key, value),
                        _ => {}
                    }
                }
                _ => {}
            }
        }
        crate::xml::Ev::Text(t) => {
            if in_default {
                default_text.push_str(&t);
            }
        }
        crate::xml::Ev::End { ref name } => {
            path.pop(name, lines.at(pos));
            match name.as_str() {
                "default" if in_default => {
                    in_default = false;
                    if let Some(a) = attr_open.as_ref().and_then(|k| attrs.get_mut(k)) {
                        a.default = Some(std::mem::take(&mut default_text));
                    }
                }
                "attribute" => attr_open = None,
                "node" => {
                    if let Some(Open::Node(mut n)) = open.pop() {
                        for ((c, _), a) in &attrs {
                            if c == "node" && !n.props.contains_key(&a.title) {
                                if let Some(d) = &a.default {
                                    n.props.insert(a.title.clone(), typed(d, &a.ty));
                                }
                            }
                        }
                        doc.nodes.push(n);
                    }
                }
                "edge" => {
                    if let Some(Open::Edge(mut e)) = open.pop() {
                        for ((c, _), a) in &attrs {
                            if c == "edge" && !e.props.contains_key(&a.title) {
                                if let Some(d) = &a.default {
                                    e.props.insert(a.title.clone(), typed(d, &a.ty));
                                }
                            }
                        }
                        doc.edges.push(e);
                    }
                }
                _ => {}
            }
        }
    })
    .map_err(|e| format!("GEXF is not well-formed XML: {e}"))?;
    path.finish("GEXF", &mut doc)?;
    for o in open {
        match o {
            Open::Node(n) => doc.nodes.push(n),
            Open::Edge(e) => doc.edges.push(e),
            _ => {}
        }
    }
    for n in nested_named {
        doc.warn(format!(
            "GEXF: nested nodes of node {n} read into the outer graph"
        ));
    }
    Ok(doc)
}

// ---------------------------------------------------------------------------------------
// GML

#[derive(Debug, Clone, PartialEq)]
enum GmlTok {
    Key(String),
    Val(Value),
    Open,
    Close,
}

fn gml_tokens(text: &str) -> Result<Vec<(GmlTok, usize)>, String> {
    let mut out = Vec::new();
    let mut line = 1usize;
    let mut it = text.char_indices().peekable();
    let mut at_line_start = true;
    while let Some(&(i, c)) = it.peek() {
        if c == '\n' {
            line += 1;
            at_line_start = true;
            it.next();
            continue;
        }
        if c.is_whitespace() {
            it.next();
            continue;
        }
        if c == '#' && at_line_start {
            while let Some(&(_, c)) = it.peek() {
                if c == '\n' {
                    break;
                }
                it.next();
            }
            continue;
        }
        at_line_start = false;
        match c {
            '[' => {
                it.next();
                out.push((GmlTok::Open, line));
            }
            ']' => {
                it.next();
                out.push((GmlTok::Close, line));
            }
            '"' => {
                it.next();
                let start_line = line;
                let mut s = String::new();
                let mut closed = false;
                for (_, c) in it.by_ref() {
                    if c == '"' {
                        closed = true;
                        break;
                    }
                    if c == '\n' {
                        line += 1;
                    }
                    s.push(c);
                }
                if !closed {
                    return Err(format!("line {start_line}: string not closed"));
                }
                out.push((GmlTok::Val(Value::from(html_unescape(&s))), start_line));
            }
            c if c.is_ascii_digit() || c == '-' || c == '+' || c == '.' => {
                let mut s = String::new();
                while let Some(&(_, c)) = it.peek() {
                    if c.is_ascii_alphanumeric() || matches!(c, '-' | '+' | '.') {
                        s.push(c);
                        it.next();
                    } else {
                        break;
                    }
                }
                let v = s
                    .parse::<i64>()
                    .map(Value::from)
                    .ok()
                    .or_else(|| {
                        s.parse::<f64>()
                            .ok()
                            .and_then(serde_json::Number::from_f64)
                            .map(Value::Number)
                    })
                    .ok_or_else(|| format!("line {line}: {s:?} is not a number"))?;
                out.push((GmlTok::Val(v), line));
            }
            c if c.is_alphabetic() || c == '_' => {
                let mut s = String::new();
                while let Some(&(_, c)) = it.peek() {
                    if c.is_alphanumeric() || c == '_' {
                        s.push(c);
                        it.next();
                    } else {
                        break;
                    }
                }
                out.push((GmlTok::Key(s), line));
            }
            _ => return Err(format!("line {line}: unexpected {c:?} at byte {i}")),
        }
    }
    Ok(out)
}

#[derive(Debug)]
enum GmlVal {
    Scalar(Value),
    List(Vec<(String, GmlVal, usize)>),
}

fn gml_list(
    toks: &[(GmlTok, usize)],
    i: &mut usize,
    top: bool,
) -> Result<Vec<(String, GmlVal, usize)>, String> {
    let mut out = Vec::new();
    loop {
        let Some((t, line)) = toks.get(*i) else {
            if top {
                return Ok(out);
            }
            return Err("a list is not closed with ']'".into());
        };
        let line = *line;
        match t {
            GmlTok::Close if !top => {
                *i += 1;
                return Ok(out);
            }
            GmlTok::Key(k) => {
                *i += 1;
                let v = match toks.get(*i) {
                    Some((GmlTok::Open, _)) => {
                        *i += 1;
                        GmlVal::List(gml_list(toks, i, false)?)
                    }
                    Some((GmlTok::Val(v), _)) => {
                        *i += 1;
                        GmlVal::Scalar(v.clone())
                    }
                    _ => return Err(format!("line {line}: key {k} has no value")),
                };
                out.push((k.clone(), v, line));
            }
            _ => return Err(format!("line {line}: expected a key")),
        }
    }
}

fn gml_json(v: &GmlVal) -> Value {
    match v {
        GmlVal::Scalar(v) => v.clone(),
        GmlVal::List(items) => {
            let mut m = BTreeMap::new();
            for (k, v, _) in items {
                add_prop(&mut m, k.clone(), gml_json(v));
            }
            Value::Object(m.into_iter().collect())
        }
    }
}

fn is_gml(head: &str) -> bool {
    let Ok(toks) = gml_tokens_head(head) else {
        return false;
    };
    let mut i = 0;
    while i + 1 < toks.len() {
        match (&toks[i], &toks[i + 1]) {
            (GmlTok::Key(k), GmlTok::Open) => return k == "graph",
            (GmlTok::Key(_), GmlTok::Val(_)) => i += 2,
            _ => return false,
        }
    }
    false
}

/// Tokens of the first lines only, so a sniff never tokenizes a whole file.
fn gml_tokens_head(head: &str) -> Result<Vec<GmlTok>, String> {
    let cut = head
        .char_indices()
        .filter(|(_, c)| *c == '[')
        .map(|(i, _)| i + 1)
        .next()
        .unwrap_or(head.len().min(4096));
    let toks = gml_tokens(&head[..floor_boundary(head, cut)])?;
    Ok(toks.into_iter().map(|(t, _)| t).collect())
}

fn read_gml(text: &str) -> Result<GraphFile, String> {
    let toks = gml_tokens(text)?;
    let mut i = 0;
    let top = gml_list(&toks, &mut i, true)?;
    let mut doc = GraphFile::default();
    let lines: Vec<&str> = text.lines().collect();
    let quote = |line: usize| clip(lines.get(line.saturating_sub(1)).copied().unwrap_or(""));
    let mut graphs = top.iter().filter(|(k, ..)| k == "graph");
    let Some((_, GmlVal::List(items), _)) = graphs.next() else {
        return Err("no graph [ ... ] list".into());
    };
    let extra = graphs.count();
    if extra > 0 {
        doc.warn(format!(
            "GML: {extra} more graph lists after the first skipped"
        ));
    }
    let directed = items.iter().any(|(k, v, _)| {
        k == "directed"
            && matches!(v, GmlVal::Scalar(v) if v.as_i64() == Some(1) || v == &Value::Bool(true))
    });
    for (k, v, line) in items {
        match (k.as_str(), v) {
            ("node", GmlVal::List(fields)) => {
                let mut n = GraphNode {
                    at: at_line(*line),
                    quote: quote(*line),
                    ..GraphNode::default()
                };
                for (fk, fv, _) in fields {
                    match (fk.as_str(), fv) {
                        ("id", GmlVal::Scalar(v)) => n.id = value_text(v),
                        ("graphics" | "LabelGraphics", _) => {}
                        (_, v) => add_prop(&mut n.props, fk.clone(), gml_json(v)),
                    }
                }
                doc.nodes.push(n);
            }
            ("edge", GmlVal::List(fields)) => {
                let mut e = GraphEdge {
                    id: None,
                    source: String::new(),
                    target: String::new(),
                    directed,
                    props: BTreeMap::new(),
                    at: at_line(*line),
                    quote: quote(*line),
                };
                for (fk, fv, _) in fields {
                    match (fk.as_str(), fv) {
                        ("source", GmlVal::Scalar(v)) => e.source = value_text(v),
                        ("target", GmlVal::Scalar(v)) => e.target = value_text(v),
                        ("id", GmlVal::Scalar(v)) => e.id = Some(value_text(v)),
                        ("graphics" | "LabelGraphics", _) => {}
                        (_, v) => add_prop(&mut e.props, fk.clone(), gml_json(v)),
                    }
                }
                doc.edges.push(e);
            }
            ("directed", _) => {}
            (k, v) => add_prop(&mut doc.graph, k.to_string(), gml_json(v)),
        }
    }
    Ok(doc)
}

fn html_unescape(s: &str) -> String {
    if !s.contains('&') {
        return s.to_string();
    }
    let mut out = String::with_capacity(s.len());
    let mut rest = s;
    while let Some(i) = rest.find('&') {
        out.push_str(&rest[..i]);
        let tail = &rest[i..];
        let end = tail.find(';').filter(|&e| e <= 10);
        let decoded = end.and_then(|e| {
            let name = &tail[1..e];
            let c = match name {
                "amp" => Some('&'),
                "lt" => Some('<'),
                "gt" => Some('>'),
                "quot" => Some('"'),
                "apos" => Some('\''),
                _ => name
                    .strip_prefix("#x")
                    .and_then(|h| u32::from_str_radix(h, 16).ok())
                    .or_else(|| name.strip_prefix('#').and_then(|d| d.parse().ok()))
                    .and_then(char::from_u32),
            }?;
            Some((c, e))
        });
        match decoded {
            Some((c, e)) => {
                out.push(c);
                rest = &tail[e + 1..];
            }
            None => {
                out.push('&');
                rest = &tail[1..];
            }
        }
    }
    out.push_str(rest);
    out
}

// ---------------------------------------------------------------------------------------
// Graphviz DOT

#[derive(Debug, Clone, PartialEq)]
enum DTok {
    /// An ID; `true` when it was quoted or an HTML string (never a keyword).
    Id(String, bool),
    /// A numeral, kept as written.
    Num(String),
    Sym(char),
    /// `->` (true) or `--` (false).
    Op(bool),
}

fn dot_tokens(text: &str) -> Result<Vec<(DTok, usize)>, String> {
    let b = text.as_bytes();
    let mut out = Vec::new();
    let (mut i, mut line) = (0usize, 1usize);
    let mut line_start = true;
    while i < b.len() {
        let c = b[i];
        if c == b'\n' {
            line += 1;
            line_start = true;
            i += 1;
            continue;
        }
        if c.is_ascii_whitespace() {
            i += 1;
            continue;
        }
        if c == b'#' && line_start {
            while i < b.len() && b[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        line_start = false;
        if c == b'/' && b.get(i + 1) == Some(&b'/') {
            while i < b.len() && b[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        if c == b'/' && b.get(i + 1) == Some(&b'*') {
            i += 2;
            while i + 1 < b.len() && !(b[i] == b'*' && b[i + 1] == b'/') {
                if b[i] == b'\n' {
                    line += 1;
                }
                i += 1;
            }
            i += 2;
            continue;
        }
        let start_line = line;
        match c {
            b'-' if b.get(i + 1) == Some(&b'>') => {
                out.push((DTok::Op(true), line));
                i += 2;
            }
            b'-' if b.get(i + 1) == Some(&b'-') => {
                out.push((DTok::Op(false), line));
                i += 2;
            }
            b'{' | b'}' | b'[' | b']' | b';' | b',' | b'=' | b':' => {
                out.push((DTok::Sym(c as char), line));
                i += 1;
            }
            b'"' => {
                // A quoted string, maybe `"a" + "b"`.
                let mut s = String::new();
                loop {
                    i += 1;
                    let start = i;
                    let mut closed = false;
                    while i < b.len() {
                        if b[i] == b'\\' && i + 1 < b.len() {
                            if b[i + 1] == b'\n' {
                                line += 1;
                            }
                            i += 2;
                            continue;
                        }
                        if b[i] == b'"' {
                            closed = true;
                            break;
                        }
                        if b[i] == b'\n' {
                            line += 1;
                        }
                        i += 1;
                    }
                    if !closed {
                        return Err(format!("line {start_line}: string not closed"));
                    }
                    s.push_str(&dot_unescape(&text[start..i]));
                    i += 1;
                    // `+` concatenation.
                    let mut j = i;
                    while j < b.len() && b[j].is_ascii_whitespace() {
                        j += 1;
                    }
                    if b.get(j) == Some(&b'+') {
                        let mut k = j + 1;
                        while k < b.len() && b[k].is_ascii_whitespace() {
                            k += 1;
                        }
                        if b.get(k) == Some(&b'"') {
                            line += text[i..k].matches('\n').count();
                            i = k;
                            continue;
                        }
                    }
                    break;
                }
                out.push((DTok::Id(s, true), start_line));
            }
            b'<' => {
                let start = i + 1;
                let mut depth = 1;
                i += 1;
                while i < b.len() && depth > 0 {
                    match b[i] {
                        b'<' => depth += 1,
                        b'>' => depth -= 1,
                        b'\n' => line += 1,
                        _ => {}
                    }
                    i += 1;
                }
                if depth > 0 {
                    return Err(format!("line {start_line}: HTML string not closed"));
                }
                out.push((DTok::Id(strip_tags(&text[start..i - 1]), true), start_line));
            }
            c if c.is_ascii_digit()
                || c == b'.'
                || (c == b'-'
                    && b.get(i + 1)
                        .is_some_and(|n| n.is_ascii_digit() || *n == b'.')) =>
            {
                let start = i;
                i += 1;
                while i < b.len() && (b[i].is_ascii_digit() || b[i] == b'.') {
                    i += 1;
                }
                out.push((DTok::Num(text[start..i].to_string()), line));
            }
            c if c.is_ascii_alphabetic() || c == b'_' || c >= 0x80 => {
                let start = i;
                while i < b.len() && (b[i].is_ascii_alphanumeric() || b[i] == b'_' || b[i] >= 0x80)
                {
                    i += 1;
                }
                out.push((DTok::Id(text[start..i].to_string(), false), line));
            }
            _ => {
                return Err(format!(
                    "line {line}: unexpected {:?}",
                    text[i..].chars().next().unwrap_or(' ')
                ))
            }
        }
    }
    Ok(out)
}

/// A quoted DOT string's text: `\"` is a quote, `\n`, `\l` and `\r` are line breaks
/// (read as spaces), and a backslash before a newline continues the line.
fn dot_unescape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut it = s.chars().peekable();
    while let Some(c) = it.next() {
        if c != '\\' {
            out.push(c);
            continue;
        }
        match it.next() {
            Some('"') => out.push('"'),
            Some('\\') => out.push('\\'),
            Some('n' | 'l' | 'r') => out.push(' '),
            Some('\n') => {}
            Some(o) => {
                out.push('\\');
                out.push(o);
            }
            None => out.push('\\'),
        }
    }
    out.trim().to_string()
}

fn strip_tags(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut in_tag = false;
    for c in s.chars() {
        match c {
            '<' => in_tag = true,
            '>' => {
                in_tag = false;
                out.push(' ');
            }
            c if !in_tag => out.push(c),
            _ => {}
        }
    }
    html_unescape(&out.split_whitespace().collect::<Vec<_>>().join(" "))
}

fn is_dot(head: &str) -> bool {
    // Tokens of the first statement only: `[strict] (graph|digraph) [ID] {`.
    let cut = head.find('{').map(|i| i + 1).unwrap_or(0);
    if cut == 0 {
        return false;
    }
    let Ok(toks) = dot_tokens(&head[..cut]) else {
        return false;
    };
    let mut t = toks.iter().map(|(t, _)| t).peekable();
    if matches!(t.peek(), Some(DTok::Id(s, false)) if s.eq_ignore_ascii_case("strict")) {
        t.next();
    }
    if !matches!(t.next(), Some(DTok::Id(s, false)) if s.eq_ignore_ascii_case("graph") || s.eq_ignore_ascii_case("digraph"))
    {
        return false;
    }
    if matches!(t.peek(), Some(DTok::Id(..) | DTok::Num(_))) {
        t.next();
    }
    matches!(t.next(), Some(DTok::Sym('{'))) && t.next().is_none()
}

#[derive(Clone, Default)]
struct DotScope {
    node: Vec<(String, Value)>,
    edge: Vec<(String, Value)>,
}

struct DotReader<'a> {
    toks: Vec<(DTok, usize)>,
    i: usize,
    lines: Vec<&'a str>,
    doc: GraphFile,
    index: HashMap<String, usize>,
    directed: bool,
    anonymous: usize,
}

fn kw(t: &DTok, word: &str) -> bool {
    matches!(t, DTok::Id(s, false) if s.eq_ignore_ascii_case(word))
}

impl<'a> DotReader<'a> {
    fn peek(&self) -> Option<&DTok> {
        self.toks.get(self.i).map(|(t, _)| t)
    }

    fn peek2(&self) -> Option<&DTok> {
        self.toks.get(self.i + 1).map(|(t, _)| t)
    }

    fn line(&self) -> usize {
        self.toks
            .get(self.i)
            .or(self.toks.last())
            .map(|(_, l)| *l)
            .unwrap_or(1)
    }

    fn quote(&self, line: usize) -> String {
        clip(
            self.lines
                .get(line.saturating_sub(1))
                .copied()
                .unwrap_or(""),
        )
    }

    fn expect(&mut self, c: char) -> Result<(), String> {
        match self.peek() {
            Some(DTok::Sym(s)) if *s == c => {
                self.i += 1;
                Ok(())
            }
            _ => Err(format!("line {}: expected '{c}'", self.line())),
        }
    }

    fn id_value(&mut self) -> Option<(String, Value)> {
        match self.peek()?.clone() {
            DTok::Id(s, _) => {
                self.i += 1;
                Some((s.clone(), Value::from(s)))
            }
            DTok::Num(n) => {
                self.i += 1;
                let v = n
                    .parse::<i64>()
                    .map(Value::from)
                    .ok()
                    .or_else(|| {
                        n.parse::<f64>()
                            .ok()
                            .and_then(serde_json::Number::from_f64)
                            .map(Value::Number)
                    })
                    .unwrap_or_else(|| Value::from(n.clone()));
                Some((n, v))
            }
            _ => None,
        }
    }

    /// `[a=1, b=2][c=3]`, or nothing.
    fn attr_lists(&mut self) -> Result<Vec<(String, Value)>, String> {
        let mut out = Vec::new();
        while matches!(self.peek(), Some(DTok::Sym('['))) {
            self.i += 1;
            loop {
                match self.peek() {
                    Some(DTok::Sym(']')) => {
                        self.i += 1;
                        break;
                    }
                    Some(DTok::Sym(';' | ',')) => self.i += 1,
                    Some(DTok::Id(..) | DTok::Num(_)) => {
                        let (k, _) = self.id_value().unwrap_or_default();
                        let v = if matches!(self.peek(), Some(DTok::Sym('='))) {
                            self.i += 1;
                            self.id_value().map(|(_, v)| v).ok_or_else(|| {
                                format!("line {}: attribute {k} has no value", self.line())
                            })?
                        } else {
                            Value::Bool(true)
                        };
                        out.push((k, v));
                    }
                    _ => return Err(format!("line {}: attribute list not closed", self.line())),
                }
            }
        }
        Ok(out)
    }

    fn node(&mut self, id: &str, line: usize, scope: &DotScope, section: Option<&str>) {
        if self.index.contains_key(id) {
            return;
        }
        let mut props = BTreeMap::new();
        for (k, v) in &scope.node {
            props.insert(k.clone(), v.clone());
        }
        let mut at = at_line(line);
        at.section = section.map(str::to_string);
        self.index.insert(id.to_string(), self.doc.nodes.len());
        self.doc.nodes.push(GraphNode {
            id: id.to_string(),
            props,
            at,
            quote: self.quote(line),
            ..GraphNode::default()
        });
    }

    /// A node id (with its port dropped) or a subgraph: the nodes it names.
    fn endpoint(&mut self, scope: &DotScope, section: Option<&str>) -> Result<Vec<String>, String> {
        let line = self.line();
        match self.peek() {
            Some(t) if kw(t, "subgraph") || matches!(t, DTok::Sym('{')) => {
                let mut name = None;
                if kw(self.peek().unwrap_or(&DTok::Sym(' ')), "subgraph") {
                    self.i += 1;
                    if matches!(self.peek(), Some(DTok::Id(..) | DTok::Num(_))) {
                        name = self.id_value().map(|(s, _)| s);
                    }
                }
                self.expect('{')?;
                let sub_section = match &name {
                    Some(n) => {
                        self.doc.warn(format!(
                            "DOT: subgraph {n} read into the graph (its grouping is kept as each node's section)"
                        ));
                        Some(n.clone())
                    }
                    None => {
                        self.anonymous += 1;
                        section.map(str::to_string)
                    }
                };
                let mut inner = scope.clone();
                let ids = self.stmts(&mut inner, sub_section.as_deref())?;
                self.expect('}')?;
                Ok(ids)
            }
            Some(DTok::Id(..) | DTok::Num(_)) => {
                let (id, _) = self.id_value().unwrap_or_default();
                // Port and compass point: `a:p:n`.
                while matches!(self.peek(), Some(DTok::Sym(':'))) {
                    self.i += 1;
                    self.id_value();
                }
                self.node(&id, line, scope, section);
                Ok(vec![id])
            }
            _ => Err(format!("line {line}: expected a node id or a subgraph")),
        }
    }

    fn stmts(
        &mut self,
        scope: &mut DotScope,
        section: Option<&str>,
    ) -> Result<Vec<String>, String> {
        let mut named: Vec<String> = Vec::new();
        loop {
            let line = self.line();
            match self.peek() {
                None => return Err(format!("line {line}: graph not closed with '}}'")),
                Some(DTok::Sym('}')) => return Ok(named),
                Some(DTok::Sym(';' | ',')) => self.i += 1,
                Some(t)
                    if (kw(t, "node") || kw(t, "edge") || kw(t, "graph"))
                        && matches!(self.peek2(), Some(DTok::Sym('['))) =>
                {
                    let which = match t {
                        DTok::Id(s, _) => s.to_ascii_lowercase(),
                        _ => String::new(),
                    };
                    self.i += 1;
                    let attrs = self.attr_lists()?;
                    match which.as_str() {
                        "node" => scope.node.extend(attrs),
                        "edge" => scope.edge.extend(attrs),
                        _ if section.is_none() => {
                            for (k, v) in attrs {
                                self.doc.graph.insert(k, v);
                            }
                        }
                        _ => {}
                    }
                }
                Some(DTok::Id(..) | DTok::Num(_))
                    if matches!(self.peek2(), Some(DTok::Sym('='))) =>
                {
                    let (k, _) = self.id_value().unwrap_or_default();
                    self.i += 1;
                    let v = self
                        .id_value()
                        .ok_or_else(|| format!("line {line}: {k} = has no value"))?
                        .1;
                    if section.is_none() {
                        self.doc.graph.insert(k, v);
                    }
                }
                Some(_) => {
                    let first_is_node = matches!(self.peek(), Some(DTok::Id(..) | DTok::Num(_)))
                        && !kw(self.peek().unwrap_or(&DTok::Sym(' ')), "subgraph");
                    let mut left = self.endpoint(scope, section)?;
                    named.extend(left.iter().cloned());
                    if matches!(self.peek(), Some(DTok::Op(_))) {
                        let mut pairs: Vec<(String, String, bool)> = Vec::new();
                        while let Some(DTok::Op(d)) = self.peek().cloned() {
                            self.i += 1;
                            let right = self.endpoint(scope, section)?;
                            named.extend(right.iter().cloned());
                            for a in &left {
                                for b in &right {
                                    pairs.push((a.clone(), b.clone(), d && self.directed));
                                }
                            }
                            left = right;
                        }
                        let attrs = self.attr_lists()?;
                        let quote = self.quote(line);
                        for (a, b, d) in pairs {
                            let mut props = BTreeMap::new();
                            for (k, v) in scope.edge.iter().chain(attrs.iter()) {
                                props.insert(k.clone(), v.clone());
                            }
                            let mut at = at_line(line);
                            at.section = section.map(str::to_string);
                            self.doc.edges.push(GraphEdge {
                                id: None,
                                source: a,
                                target: b,
                                directed: d,
                                props,
                                at,
                                quote: quote.clone(),
                            });
                        }
                    } else if first_is_node {
                        let attrs = self.attr_lists()?;
                        if let Some(id) = left.first() {
                            if let Some(&k) = self.index.get(id) {
                                for (a, v) in attrs {
                                    self.doc.nodes[k].props.insert(a, v);
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

fn read_dot(text: &str) -> Result<GraphFile, String> {
    let toks = dot_tokens(text)?;
    let mut r = DotReader {
        toks,
        i: 0,
        lines: text.lines().collect(),
        doc: GraphFile::default(),
        index: HashMap::new(),
        directed: true,
        anonymous: 0,
    };
    if matches!(r.peek(), Some(t) if kw(t, "strict")) {
        r.i += 1;
    }
    r.directed = match r.peek() {
        Some(t) if kw(t, "digraph") => true,
        Some(t) if kw(t, "graph") => false,
        _ => return Err("expected 'graph' or 'digraph'".into()),
    };
    r.i += 1;
    if matches!(r.peek(), Some(DTok::Id(..) | DTok::Num(_))) {
        if let Some((name, _)) = r.id_value() {
            r.doc.graph.insert("name".into(), Value::from(name));
        }
    }
    r.expect('{')?;
    let mut scope = DotScope::default();
    r.stmts(&mut scope, None)?;
    r.expect('}')?;
    if r.i < r.toks.len() {
        r.doc.warn(format!(
            "DOT: text after the first graph (line {}) skipped",
            r.line()
        ));
    }
    Ok(r.doc)
}

// ---------------------------------------------------------------------------------------
// Mermaid flowcharts

const MERMAID_DIRECTIONS: [&str; 6] = ["TB", "TD", "BT", "RL", "LR", ""];

/// The `graph LR` / `flowchart TD` header, when `line` is one.
fn mermaid_header(line: &str) -> Option<&str> {
    let l = line.trim().trim_end_matches(';').trim();
    let mut parts = l.split_whitespace();
    let kw = parts.next()?;
    if !(kw == "graph" || kw == "flowchart" || kw == "flowchart-elk") {
        return None;
    }
    let dir = parts.next().unwrap_or("");
    (parts.next().is_none() && MERMAID_DIRECTIONS.contains(&dir.to_ascii_uppercase().as_str()))
        .then_some(dir)
}

/// The first line that is not blank, a `%%` comment or YAML front matter.
fn mermaid_first(text: &str) -> Option<(usize, &str)> {
    let mut in_front = false;
    for (i, l) in text.lines().enumerate() {
        let t = l.trim();
        if i == 0 && t == "---" {
            in_front = true;
            continue;
        }
        if in_front {
            if t == "---" {
                in_front = false;
            }
            continue;
        }
        if t.is_empty() || t.starts_with("%%") {
            continue;
        }
        return Some((i, l));
    }
    None
}

fn is_mermaid(head: &str) -> bool {
    mermaid_first(head).is_some_and(|(_, l)| mermaid_header(l).is_some())
}

/// Mermaid entity codes (`#quot;`, `#35;`) and HTML entities decoded.
fn mermaid_unescape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut rest = s;
    while let Some(i) = rest.find('#') {
        out.push_str(&rest[..i]);
        let tail = &rest[i..];
        let end = tail.find(';').filter(|&e| e <= 8 && e > 1);
        let decoded = end.and_then(|e| {
            let name = &tail[1..e];
            let c = match name {
                "quot" => Some('"'),
                "amp" => Some('&'),
                "lt" => Some('<'),
                "gt" => Some('>'),
                _ => name.parse::<u32>().ok().and_then(char::from_u32),
            }?;
            Some((c, e))
        });
        match decoded {
            Some((c, e)) => {
                out.push(c);
                rest = &tail[e + 1..];
            }
            None => {
                out.push('#');
                rest = &tail[1..];
            }
        }
    }
    out.push_str(rest);
    html_unescape(&out)
}

/// A node label's name and type: this engine writes `Name<br/><i>Type</i>`.
fn mermaid_label(raw: &str) -> (String, Option<String>) {
    let mut t = raw.trim();
    if let Some(s) = t.strip_prefix('"').and_then(|s| s.strip_suffix('"')) {
        t = s;
    }
    if let Some(s) = t.strip_prefix('`').and_then(|s| s.strip_suffix('`')) {
        t = s;
    }
    let mut ty = None;
    let lower = t.to_ascii_lowercase();
    if let (Some(open), true) = (lower.rfind("<i>"), lower.ends_with("</i>")) {
        let inner = &t[open + 3..t.len() - 4];
        if !inner.trim().is_empty() {
            ty = Some(mermaid_unescape(inner.trim()));
        }
        t = &t[..open];
    }
    let name = t
        .replace("<br/>", " ")
        .replace("<br>", " ")
        .replace("<br />", " ");
    (mermaid_unescape(&strip_tags(&name)), ty)
}

struct MermaidCur<'a> {
    s: &'a str,
    i: usize,
}

impl<'a> MermaidCur<'a> {
    fn rest(&self) -> &'a str {
        &self.s[self.i..]
    }

    fn ws(&mut self) {
        let r = self.rest();
        self.i += r.len() - r.trim_start().len();
    }

    fn eat(&mut self, p: &str) -> bool {
        if self.rest().starts_with(p) {
            self.i += p.len();
            true
        } else {
            false
        }
    }

    /// A node id: letters, digits, `_`, `.`, and `-` between letters (`my-node`).
    fn id(&mut self) -> Option<&'a str> {
        let r = self.rest();
        let b = r.as_bytes();
        let mut end = 0;
        while end < b.len() {
            let c = b[end];
            let word = c.is_ascii_alphanumeric() || c == b'_' || c >= 0x80;
            let dash =
                c == b'-' && end > 0 && b.get(end + 1).is_some_and(|n| n.is_ascii_alphanumeric());
            if !(word || dash) {
                break;
            }
            end += 1;
        }
        while end > 0 && !r.is_char_boundary(end) {
            end -= 1;
        }
        (end > 0).then(|| {
            self.i += end;
            &r[..end]
        })
    }

    /// A shape with its text after a node id: `["text"]`, `(text)`, `{text}`, `>text]`...
    fn shape(&mut self) -> Option<String> {
        let r = self.rest();
        let first = r.chars().next()?;
        if !matches!(first, '[' | '(' | '{' | '>') {
            return None;
        }
        let open_len = r
            .find(|c: char| !matches!(c, '[' | '(' | '{' | '>' | '/' | '\\'))
            .unwrap_or(r.len());
        let inner = &r[open_len..];
        let (text, after) = if let Some(q) = inner.strip_prefix('"') {
            let end = q.find('"')?;
            (&q[..end], &q[end + 1..])
        } else {
            let end = inner.find([']', ')', '}'])?;
            (&inner[..end], &inner[end..])
        };
        let close_len = after
            .find(|c: char| !matches!(c, ']' | ')' | '}' | '/' | '\\'))
            .unwrap_or(after.len());
        let consumed = r.len() - after.len() + close_len;
        self.i += consumed;
        Some(text.trim_end_matches(['/', '\\']).to_string())
    }

    /// A link between nodes: its label and whether it points one way.
    fn link(&mut self) -> Option<(Option<String>, bool)> {
        let start = self.i;
        let r = self.rest();
        let back = r.starts_with('<');
        let mut j = usize::from(back);
        let b = r.as_bytes();
        if !back && matches!(b.first(), Some(b'o' | b'x')) && matches!(b.get(1), Some(b'-' | b'='))
        {
            j = 1;
        }
        let body_start = j;
        while j < b.len() && matches!(b[j], b'-' | b'=' | b'.' | b'~') {
            j += 1;
        }
        let body = &r[body_start..j];
        if body.len() < 2 {
            self.i = start;
            return None;
        }
        let mut arrow = false;
        let mut label = None;
        match b.get(j) {
            Some(b'>') => {
                arrow = true;
                j += 1;
            }
            Some(b'o' | b'x') if b.get(j + 1).is_none_or(|c| c.is_ascii_whitespace()) => j += 1,
            Some(c) if c.is_ascii_whitespace() && matches!(body, "--" | "==" | "-.") => {
                // `A -- text --> B`: the text runs to the closing arrow.
                let rest = &r[j..];
                let ends = ["-->", "---", "==>", "===", ".->", "-.-", "--o", "--x"];
                let found = ends
                    .iter()
                    .filter_map(|e| rest.find(e).map(|p| (p, *e)))
                    .min_by_key(|(p, _)| *p);
                if let Some((p, e)) = found {
                    label = Some(rest[..p].trim().to_string());
                    j += p + e.len();
                    let tail = &r[j..];
                    let extra = tail
                        .find(|c: char| !matches!(c, '-' | '=' | '.' | '>'))
                        .unwrap_or(tail.len());
                    arrow = e.ends_with('>') || tail[..extra].contains('>');
                    j += extra;
                }
            }
            _ => {}
        }
        self.i = start + j;
        self.ws();
        if label.is_none() && self.rest().starts_with('|') {
            let r = self.rest();
            if let Some(end) = r[1..].find('|') {
                label = Some(r[1..1 + end].to_string());
                self.i += end + 2;
            }
        }
        // Both ends marked (`<-->`) or an open link (`---`): no one direction.
        Some((label, arrow && !back))
    }
}

fn read_mermaid(text: &str) -> Result<GraphFile, String> {
    let mut doc = GraphFile::default();
    let (start, header) = mermaid_first(text).ok_or("no graph or flowchart header")?;
    if mermaid_header(header).is_none() {
        return Err(format!(
            "line {}: not a graph or flowchart header",
            start + 1
        ));
    }
    let mut index: HashMap<String, usize> = HashMap::new();
    let mut sections: Vec<String> = Vec::new();
    for (k, raw) in text.lines().enumerate() {
        let line = k + 1;
        let t = raw.trim();
        if let Some(c) = t.strip_prefix("%%") {
            let c = c.trim();
            if k == 0 && c == "ontology-anything Mermaid export" {
                doc.engine = true;
            } else if let Some((key, v)) = c.split_once(": ") {
                if !key.contains(' ') {
                    doc.comments.push((key.to_string(), v.to_string()));
                }
            }
            continue;
        }
        if k <= start || t.is_empty() {
            continue;
        }
        for stmt in t.split(';').map(str::trim).filter(|s| !s.is_empty()) {
            let word = stmt.split_whitespace().next().unwrap_or("");
            match word {
                "subgraph" => {
                    let name = stmt["subgraph".len()..].trim().to_string();
                    doc.warn(format!(
                        "Mermaid: subgraph {name} read into the graph (its grouping is kept as each node's section)"
                    ));
                    sections.push(name);
                    continue;
                }
                "end" => {
                    sections.pop();
                    continue;
                }
                "classDef" | "class" | "style" | "linkStyle" | "click" | "direction" => continue,
                _ => {}
            }
            let section = sections.last().cloned();
            let mut c = MermaidCur { s: stmt, i: 0 };
            let mut first = true;
            loop {
                c.ws();
                // One node group: `A["x"] & B`.
                let mut group: Vec<String> = Vec::new();
                loop {
                    c.ws();
                    let Some(id) = c.id() else { break };
                    let id = id.to_string();
                    let shape = c.shape();
                    let class = if c.eat(":::") {
                        c.id().map(str::to_string)
                    } else {
                        None
                    };
                    let k = match index.get(&id) {
                        Some(&k) => k,
                        None => {
                            index.insert(id.clone(), doc.nodes.len());
                            let mut at = at_line(line);
                            at.section = section.clone();
                            doc.nodes.push(GraphNode {
                                id: id.clone(),
                                at,
                                quote: clip(raw),
                                ..GraphNode::default()
                            });
                            doc.nodes.len() - 1
                        }
                    };
                    if let Some(s) = shape {
                        let (name, ty) = mermaid_label(&s);
                        let n = &mut doc.nodes[k];
                        if !name.is_empty() {
                            n.props.entry("name".into()).or_insert(Value::from(name));
                        }
                        if let Some(ty) = ty {
                            n.props.entry("type".into()).or_insert(Value::from(ty));
                        }
                    }
                    if let Some(cl) = class {
                        doc.nodes[k]
                            .props
                            .entry("class".into())
                            .or_insert(Value::from(cl));
                    }
                    group.push(id);
                    c.ws();
                    if !c.eat("&") {
                        break;
                    }
                }
                if group.is_empty() {
                    if first && !c.rest().is_empty() {
                        doc.warn(format!("Mermaid: line {line} not read: {}", clip(stmt)));
                    }
                    break;
                }
                first = false;
                c.ws();
                let Some((label, directed)) = c.link() else {
                    break;
                };
                c.ws();
                // The right-hand group, read on the next turn: remember the link.
                let save = c.i;
                let mut right: Vec<String> = Vec::new();
                loop {
                    c.ws();
                    let Some(id) = c.id() else { break };
                    let id = id.to_string();
                    let shape = c.shape();
                    let class = if c.eat(":::") {
                        c.id().map(str::to_string)
                    } else {
                        None
                    };
                    let _ = (shape, class);
                    right.push(id);
                    c.ws();
                    if !c.eat("&") {
                        break;
                    }
                }
                // Re-read the right-hand group as nodes (their shapes and classes).
                c.i = save;
                if right.is_empty() {
                    doc.warn(format!("Mermaid: line {line}: link without a target"));
                    break;
                }
                let sources = group;
                // Make sure the right-hand nodes exist before the edges point at them.
                for id in &right {
                    if !index.contains_key(id) {
                        index.insert(id.clone(), doc.nodes.len());
                        let mut at = at_line(line);
                        at.section = section.clone();
                        doc.nodes.push(GraphNode {
                            id: id.clone(),
                            at,
                            quote: clip(raw),
                            ..GraphNode::default()
                        });
                    }
                }
                for s in &sources {
                    for t in &right {
                        let mut props = BTreeMap::new();
                        if let Some(l) = label.as_deref().map(|l| mermaid_label(l).0) {
                            if !l.is_empty() {
                                props.insert("label".to_string(), Value::from(l));
                            }
                        }
                        let mut at = at_line(line);
                        at.section = section.clone();
                        doc.edges.push(GraphEdge {
                            id: None,
                            source: s.clone(),
                            target: t.clone(),
                            directed,
                            props,
                            at,
                            quote: clip(raw),
                        });
                    }
                }
            }
        }
    }
    Ok(doc)
}

// ---------------------------------------------------------------------------------------
// Neo4j admin-import CSV

/// What a Neo4j CSV header declares: nodes (`:ID`) or relationships (`:START_ID` and
/// `:END_ID`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Neo4jFile {
    Nodes,
    Relationships,
}

#[derive(Debug, Clone, PartialEq)]
enum Col {
    Id {
        name: String,
        space: Option<String>,
    },
    Label,
    Start(Option<String>),
    End(Option<String>),
    Type,
    Ignore,
    Prop {
        name: String,
        ty: String,
        array: bool,
    },
}

fn csv_delimiter(header: &str) -> char {
    [',', '\t', '|']
        .into_iter()
        .find(|d| header.contains(*d))
        .unwrap_or(',')
}

fn parse_col(field: &str) -> Col {
    let f = field.trim().trim_matches('"');
    if let Some(i) = f.rfind(':') {
        let (name, spec) = (&f[..i], &f[i + 1..]);
        let (kind, space) = match spec.find('(') {
            Some(p) => (
                &spec[..p],
                Some(spec[p + 1..].trim_end_matches(')').to_string()).filter(|s| !s.is_empty()),
            ),
            None => (spec, None),
        };
        // Neo4j's own column kinds are upper case; property types are lower case.
        match kind {
            "ID" => {
                return Col::Id {
                    name: name.to_string(),
                    space,
                }
            }
            "LABEL" => return Col::Label,
            "START_ID" => return Col::Start(space),
            "END_ID" => return Col::End(space),
            "TYPE" => return Col::Type,
            "IGNORE" => return Col::Ignore,
            _ => {}
        }
        let lower = kind.to_ascii_lowercase();
        let (base, array) = match lower.strip_suffix("[]") {
            Some(b) => (b.to_string(), true),
            None => (lower.clone(), false),
        };
        match base.as_str() {
            "int" | "long" | "short" | "byte" | "float" | "double" | "boolean" | "char"
            | "string" | "date" | "localtime" | "time" | "localdatetime" | "datetime"
            | "duration" | "point" => {
                return Col::Prop {
                    name: name.to_string(),
                    ty: base,
                    array,
                }
            }
            _ => {}
        }
    }
    Col::Prop {
        name: f.to_string(),
        ty: "string".into(),
        array: false,
    }
}

/// The kind of a Neo4j CSV file, from its header line.
pub fn neo4j_header_kind(header: &str) -> Option<Neo4jFile> {
    let d = csv_delimiter(header);
    let cols: Vec<Col> = header.split(d).map(parse_col).collect();
    if cols.iter().any(|c| matches!(c, Col::Start(_)))
        && cols.iter().any(|c| matches!(c, Col::End(_)))
    {
        return Some(Neo4jFile::Relationships);
    }
    cols.iter()
        .any(|c| matches!(c, Col::Id { .. }))
        .then_some(Neo4jFile::Nodes)
}

/// CSV records with the 1-based line each starts on (RFC 4180: quoted fields may hold
/// the delimiter, doubled quotes and line breaks).
fn csv_records(text: &str, d: char) -> Vec<(usize, Vec<String>, &str)> {
    let mut out = Vec::new();
    let mut line = 1usize;
    let mut it = text.char_indices().peekable();
    while it.peek().is_some() {
        let start_line = line;
        let start = it.peek().map(|(i, _)| *i).unwrap_or(text.len());
        let mut fields = Vec::new();
        let mut field = String::new();
        let mut quoted = false;
        let mut end = text.len();
        while let Some((i, c)) = it.next() {
            if quoted {
                if c == '"' {
                    if matches!(it.peek(), Some((_, '"'))) {
                        it.next();
                        field.push('"');
                    } else {
                        quoted = false;
                    }
                } else {
                    if c == '\n' {
                        line += 1;
                    }
                    field.push(c);
                }
                continue;
            }
            match c {
                '"' if field.is_empty() => quoted = true,
                '\r' => {}
                '\n' => {
                    line += 1;
                    end = i;
                    break;
                }
                c if c == d => fields.push(std::mem::take(&mut field)),
                c => field.push(c),
            }
        }
        fields.push(field);
        let raw = &text[start..end.max(start)];
        if !(fields.len() == 1 && fields[0].trim().is_empty()) {
            out.push((start_line, fields, raw));
        }
    }
    out
}

fn neo4j_value(raw: &str, ty: &str, array: bool) -> Value {
    if array {
        Value::Array(
            raw.split(';')
                .filter(|s| !s.is_empty())
                .map(|s| typed(s, ty))
                .collect(),
        )
    } else if ty == "string" {
        Value::from(raw)
    } else {
        typed(raw, ty)
    }
}

/// Reads Neo4j admin-import CSV files together: every nodes file first, then every
/// relationships file, whose `:START_ID` and `:END_ID` name nodes of any of them. `files`
/// holds each file's path (set on its locators) and text. A file whose header has no
/// `:ID` or `:START_ID` and `:END_ID` is skipped with a warning.
pub fn read_neo4j(files: &[(Option<&str>, &str)]) -> Result<GraphFile, String> {
    let mut doc = GraphFile::default();
    let mut kinds: Vec<(usize, Neo4jFile)> = Vec::new();
    for (i, (path, text)) in files.iter().enumerate() {
        let header = body(text).lines().next().unwrap_or("");
        match neo4j_header_kind(header) {
            Some(k) => kinds.push((i, k)),
            None => doc.warn(format!(
                "Neo4j CSV: {} has no :ID or :START_ID and :END_ID column; skipped",
                path.unwrap_or("file")
            )),
        }
    }
    kinds.sort_by_key(|(_, k)| *k == Neo4jFile::Relationships);
    let mut ids: HashMap<String, Vec<String>> = HashMap::new();
    for (i, kind) in kinds {
        let (path, text) = files[i];
        let text = body(text);
        let header = text.lines().next().unwrap_or("");
        let d = csv_delimiter(header);
        let records = csv_records(text, d);
        let Some((_, head, _)) = records.first() else {
            continue;
        };
        let cols: Vec<Col> = head.iter().map(|f| parse_col(f)).collect();
        for (line, fields, raw) in records.iter().skip(1) {
            let mut at = at_line(*line);
            at.file = path.map(str::to_string);
            let quote = clip(raw);
            if fields.len() != cols.len() {
                doc.warn(format!(
                    "Neo4j CSV: {}line {line} has {} fields where the header has {}",
                    path.map(|p| format!("{p} ")).unwrap_or_default(),
                    fields.len(),
                    cols.len()
                ));
            }
            match kind {
                Neo4jFile::Nodes => {
                    let mut n = GraphNode {
                        at,
                        quote,
                        ..GraphNode::default()
                    };
                    for (c, f) in cols.iter().zip(fields) {
                        if f.is_empty() {
                            continue;
                        }
                        match c {
                            Col::Id { name, space } => {
                                n.id = f.clone();
                                n.space = space.clone();
                                if !name.is_empty() && name != "id" {
                                    n.props.insert(name.clone(), Value::from(f.as_str()));
                                }
                            }
                            Col::Label => {
                                let labels: Vec<Value> = f
                                    .split(';')
                                    .map(str::trim)
                                    .filter(|l| !l.is_empty())
                                    .map(Value::from)
                                    .collect();
                                n.props.insert(":LABEL".into(), Value::Array(labels));
                            }
                            Col::Prop { name, ty, array } => {
                                n.props.insert(name.clone(), neo4j_value(f, ty, *array));
                            }
                            _ => {}
                        }
                    }
                    if n.id.is_empty() {
                        doc.warn(format!(
                            "Neo4j CSV: {}line {line} has no :ID; skipped",
                            path.map(|p| format!("{p} ")).unwrap_or_default()
                        ));
                        continue;
                    }
                    ids.entry(n.id.clone())
                        .or_default()
                        .push(GraphFile::key(n.space.as_deref(), &n.id));
                    doc.nodes.push(n);
                }
                Neo4jFile::Relationships => {
                    let mut e = GraphEdge {
                        id: None,
                        source: String::new(),
                        target: String::new(),
                        directed: true,
                        props: BTreeMap::new(),
                        at,
                        quote,
                    };
                    for (c, f) in cols.iter().zip(fields) {
                        if f.is_empty() {
                            continue;
                        }
                        match c {
                            Col::Start(space) => e.source = resolve(&ids, space.as_deref(), f),
                            Col::End(space) => e.target = resolve(&ids, space.as_deref(), f),
                            Col::Type => {
                                e.props.insert(":TYPE".into(), Value::from(f.as_str()));
                            }
                            Col::Prop { name, ty, array } if name == "id" && !array => {
                                e.id = Some(f.clone());
                                let _ = ty;
                            }
                            Col::Prop { name, ty, array } => {
                                e.props.insert(name.clone(), neo4j_value(f, ty, *array));
                            }
                            _ => {}
                        }
                    }
                    if e.source.is_empty() || e.target.is_empty() {
                        doc.warn(format!(
                            "Neo4j CSV: {}line {line} lacks a :START_ID or :END_ID; skipped",
                            path.map(|p| format!("{p} ")).unwrap_or_default()
                        ));
                        continue;
                    }
                    doc.edges.push(e);
                }
            }
        }
    }
    Ok(doc.finish())
}

/// The node key a relationship end names: its own ID space, else the one node of any
/// space with that id.
fn resolve(ids: &HashMap<String, Vec<String>>, space: Option<&str>, id: &str) -> String {
    let exact = GraphFile::key(space, id);
    match ids.get(id) {
        Some(keys) if keys.contains(&exact) => exact,
        Some(keys) if space.is_none() && keys.len() == 1 => keys[0].clone(),
        _ => exact,
    }
}

// ---------------------------------------------------------------------------------------
// JSON: NetworkX node-link and Cytoscape.js

fn json_id(v: &Value) -> Option<String> {
    match v {
        Value::String(s) => Some(s.clone()),
        Value::Number(n) => Some(n.to_string()),
        _ => None,
    }
}

fn json_props(o: &serde_json::Map<String, Value>, skip: &[&str]) -> BTreeMap<String, Value> {
    o.iter()
        .filter(|(k, _)| !skip.contains(&k.as_str()))
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect()
}

fn json_quote(v: &Value) -> String {
    clip(&serde_json::to_string(v).unwrap_or_default())
}

fn at_pointer(p: String) -> Locator {
    Locator {
        pointer: Some(p),
        ..Locator::default()
    }
}

fn read_json(text: &str) -> Result<Option<(GraphFormat, GraphFile)>, String> {
    let v: Value = serde_json::from_str(text).map_err(|e| format!("JSON: {e}"))?;
    if let Some(doc) = node_link(&v) {
        return Ok(Some((GraphFormat::NodeLink, doc)));
    }
    Ok(cytoscape(&v).map(|d| (GraphFormat::Cytoscape, d)))
}

/// NetworkX `node_link_data`: `nodes` with an `id` each and `links` (or `edges`) with a
/// `source` and `target` each.
fn node_link(v: &Value) -> Option<GraphFile> {
    let o = v.as_object()?;
    let nodes = o.get("nodes")?.as_array()?;
    let (edge_key, edges) = match (o.get("links"), o.get("edges")) {
        (Some(Value::Array(l)), _) => ("links", l),
        (_, Some(Value::Array(e))) => ("edges", e),
        _ => return None,
    };
    let node_ok = |n: &Value| {
        n.as_object()
            .is_some_and(|n| n.get("id").and_then(json_id).is_some())
    };
    let edge_ok = |e: &Value| {
        e.as_object()
            .is_some_and(|e| e.contains_key("source") && e.contains_key("target"))
    };
    if !nodes.iter().all(node_ok)
        || !edges.iter().all(edge_ok)
        || (nodes.is_empty() && edges.is_empty())
    {
        return None;
    }
    let directed = o.get("directed").and_then(Value::as_bool).unwrap_or(true);
    let mut doc = GraphFile::default();
    if let Some(Value::Object(g)) = o.get("graph") {
        doc.graph = json_props(g, &[]);
    }
    let ids: Vec<String> = nodes
        .iter()
        .filter_map(|n| n.get("id").and_then(json_id))
        .collect();
    for (i, n) in nodes.iter().enumerate() {
        let m = n.as_object()?;
        doc.nodes.push(GraphNode {
            id: ids[i].clone(),
            props: json_props(m, &["id"]),
            at: at_pointer(format!("/nodes/{i}")),
            quote: json_quote(n),
            ..GraphNode::default()
        });
    }
    let known: std::collections::HashSet<&str> = ids.iter().map(String::as_str).collect();
    // Old d3 files name ends by their index in `nodes`.
    let end = |v: &Value| -> String {
        let id = json_id(v).unwrap_or_default();
        if !known.contains(id.as_str()) {
            if let Some(k) = v.as_u64().and_then(|k| ids.get(k as usize)) {
                return k.clone();
            }
        }
        id
    };
    for (i, e) in edges.iter().enumerate() {
        let m = e.as_object()?;
        doc.edges.push(GraphEdge {
            id: m.get("id").and_then(json_id),
            source: end(&m["source"]),
            target: end(&m["target"]),
            directed,
            props: json_props(m, &["source", "target", "id", "key"]),
            at: at_pointer(format!("/{edge_key}/{i}")),
            quote: json_quote(e),
        });
    }
    Some(doc)
}

/// Cytoscape.js elements: `{"elements": {"nodes": [{"data": {...}}], "edges": [...]}}`,
/// `{"elements": [{"group": "nodes", "data": {...}}, ...]}`, the same without the
/// `elements` wrapper, or a bare list of elements.
fn cytoscape(v: &Value) -> Option<GraphFile> {
    let (base, els) = match v {
        Value::Object(o) => match o.get("elements") {
            Some(e) => ("/elements".to_string(), e),
            None if o.contains_key("nodes") => (String::new(), v),
            None => return None,
        },
        Value::Array(_) => (String::new(), v),
        _ => return None,
    };
    let mut items: Vec<(String, &Value, bool)> = Vec::new();
    match els {
        Value::Object(o) => {
            for (k, is_edge) in [("nodes", false), ("edges", true)] {
                if let Some(Value::Array(a)) = o.get(k) {
                    for (i, x) in a.iter().enumerate() {
                        items.push((format!("{base}/{k}/{i}"), x, is_edge));
                    }
                }
            }
        }
        Value::Array(a) => {
            for (i, x) in a.iter().enumerate() {
                let d = x.get("data");
                let is_edge = match x.get("group").and_then(Value::as_str) {
                    Some("edges") => true,
                    Some("nodes") => false,
                    _ => d.is_some_and(|d| d.get("source").is_some() && d.get("target").is_some()),
                };
                items.push((format!("{base}/{i}"), x, is_edge));
            }
        }
        _ => return None,
    }
    if items.is_empty() {
        return None;
    }
    let ok = items.iter().all(|(_, x, is_edge)| {
        x.get("data").and_then(Value::as_object).is_some_and(|d| {
            if *is_edge {
                d.contains_key("source") && d.contains_key("target")
            } else {
                d.get("id").and_then(json_id).is_some()
            }
        })
    });
    if !ok {
        return None;
    }
    let mut doc = GraphFile::default();
    for (ptr, x, is_edge) in items {
        let d = x.get("data")?.as_object()?;
        if is_edge {
            doc.edges.push(GraphEdge {
                id: d.get("id").and_then(json_id),
                source: json_id(&d["source"]).unwrap_or_default(),
                target: json_id(&d["target"]).unwrap_or_default(),
                directed: true,
                props: json_props(d, &["source", "target", "id"]),
                at: at_pointer(ptr),
                quote: json_quote(x),
            });
        } else {
            doc.nodes.push(GraphNode {
                id: json_id(&d["id"]).unwrap_or_default(),
                props: json_props(d, &["id"]),
                at: at_pointer(ptr),
                quote: json_quote(x),
                ..GraphNode::default()
            });
        }
    }
    Some(doc)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sniffs_each_format_by_content() {
        assert_eq!(
            sniff("<?xml version=\"1.0\"?>\n<graphml xmlns=\"x\"><graph/></graphml>"),
            Some(GraphFormat::GraphMl)
        );
        assert_eq!(
            sniff("<gexf version=\"1.3\"></gexf>"),
            Some(GraphFormat::Gexf)
        );
        assert_eq!(
            sniff("Creator \"yFiles\"\ngraph\n[\n node [ id 1 ]\n]"),
            Some(GraphFormat::Gml)
        );
        assert_eq!(
            sniff("// x\ndigraph G {\n a -> b\n}"),
            Some(GraphFormat::Dot)
        );
        assert_eq!(sniff("strict graph {\n a -- b\n}"), Some(GraphFormat::Dot));
        assert_eq!(
            sniff("%% c\ngraph LR\n  A --> B"),
            Some(GraphFormat::Mermaid)
        );
        assert_eq!(sniff("flowchart TD\n  A --> B"), Some(GraphFormat::Mermaid));
        assert_eq!(
            sniff("id:ID,:LABEL,name\n1,Person,Ann\n"),
            Some(GraphFormat::Neo4jCsv)
        );
        assert_eq!(
            sniff(":START_ID,:END_ID,:TYPE\n1,2,KNOWS\n"),
            Some(GraphFormat::Neo4jCsv)
        );
        assert_eq!(sniff("graph theory is a field of mathematics"), None);
        assert_eq!(sniff("<root><nodes/></root>"), None);
        assert_eq!(sniff("name,age\nAnn,3\n"), None);
    }

    #[test]
    fn json_with_nodes_but_no_graph_shape_is_not_a_graph() {
        let doc = read(
            r#"{"nodes": [{"name": "x"}], "count": 1}"#,
            GraphFormat::NodeLink,
        )
        .unwrap();
        assert!(doc.is_none());
        let doc = read(
            r#"{"nodes": [{"id": "a"}, {"id": "b"}], "links": [{"source": "a", "target": "b"}]}"#,
            GraphFormat::NodeLink,
        )
        .unwrap()
        .unwrap()
        .1;
        assert_eq!((doc.nodes.len(), doc.edges.len()), (2, 1));
        assert_eq!(doc.edges[0].at.pointer.as_deref(), Some("/links/0"));
    }

    #[test]
    fn dot_chains_subgraphs_and_defaults() {
        let doc = read(
            "graph G {\n node [shape=box];\n subgraph cluster_a { a; b }\n a -- b -- c [label=\"x y\", weight=2];\n}\n",
            GraphFormat::Dot,
        )
        .unwrap()
        .unwrap()
        .1;
        assert_eq!(doc.nodes.len(), 3);
        assert_eq!(doc.edges.len(), 2);
        assert!(!doc.edges[0].directed);
        assert_eq!(doc.edges[1].props["weight"], 2);
        assert_eq!(doc.nodes[0].at.section.as_deref(), Some("cluster_a"));
        assert_eq!(doc.nodes[0].props["shape"], "box");
        assert!(doc.warnings.iter().any(|w| w.contains("cluster_a")));
    }

    #[test]
    fn mermaid_links_labels_and_groups() {
        let doc = read(
            "flowchart LR\n  A[\"Ann<br/><i>Person</i>\"] -->|WORKS_AT| C((Acme))\n  B & A -- knows --> D\n  A --- B\n",
            GraphFormat::Mermaid,
        )
        .unwrap()
        .unwrap()
        .1;
        assert_eq!(doc.nodes.len(), 4, "{:?}", doc.nodes);
        assert_eq!(doc.nodes[0].props["name"], "Ann");
        assert_eq!(doc.nodes[0].props["type"], "Person");
        assert_eq!(doc.nodes[1].props["name"], "Acme");
        assert_eq!(doc.edges.len(), 4, "{:?}", doc.edges);
        assert_eq!(doc.edges[0].props["label"], "WORKS_AT");
        assert_eq!(doc.edges[1].props["label"], "knows");
        assert!(doc.edges[1].directed);
        assert!(!doc.edges[3].directed);
    }

    #[test]
    fn graphml_keys_types_defaults_and_paths() {
        let doc = read(
            r#"<graphml><key id="d0" for="node" attr.name="age" attr.type="int"><default>0</default></key>
<graph edgedefault="undirected"><node id="a"><data key="d0">31</data></node><node id="b"/>
<edge source="a" target="b"/><hyperedge><endpoint node="a"/><endpoint node="b"/></hyperedge></graph></graphml>"#,
            GraphFormat::GraphMl,
        )
        .unwrap()
        .unwrap()
        .1;
        assert_eq!(doc.nodes[0].props["age"], 31);
        assert_eq!(doc.nodes[1].props["age"], 0);
        assert_eq!(
            doc.nodes[1].at.pointer.as_deref(),
            Some("/graphml/graph[1]/node[2]")
        );
        assert_eq!(doc.nodes[1].at.line, Some(2));
        assert!(!doc.edges[0].directed);
        assert!(doc.warnings.iter().any(|w| w.contains("hyperedge")));
    }

    #[test]
    fn xml_end_tags_must_match_and_a_cut_file_warns() {
        let err = read(
            "<graphml><graph><node id=\"a\"></graph></graphml>",
            GraphFormat::GraphMl,
        )
        .unwrap_err();
        assert!(err.contains("</graph> closes <node>"), "{err}");
        let (_, doc) = read(
            "<graphml><graph><node id=\"a\"/><node id=\"b\">",
            GraphFormat::GraphMl,
        )
        .unwrap()
        .unwrap();
        assert_eq!(doc.nodes.len(), 2);
        assert!(
            doc.warnings.iter().any(|w| w.contains("cut off")),
            "{:?}",
            doc.warnings
        );
    }

    #[test]
    fn neo4j_csv_types_arrays_and_spaces() {
        let doc = read_neo4j(&[
            (Some("r.csv"), ":START_ID(P),:END_ID(P),:TYPE,since:int\n1,2,KNOWS,2020\n"),
            (Some("n.csv"), "pid:ID(P),:LABEL,name,tags:string[],age:int\n1,Person;Admin,Ann,a;b,31\n2,Person,\"Bo, Jr\",,40\n"),
        ])
        .unwrap();
        assert_eq!(doc.nodes.len(), 2);
        assert_eq!(doc.nodes[0].props["age"], 31);
        assert_eq!(doc.nodes[0].props["tags"], serde_json::json!(["a", "b"]));
        assert_eq!(doc.nodes[1].props["name"], "Bo, Jr");
        assert_eq!(doc.edges[0].source, GraphFile::key(Some("P"), "1"));
        assert_eq!(doc.edges[0].props["since"], 2020);
        assert_eq!(doc.edges[0].at.file.as_deref(), Some("r.csv"));
    }

    #[test]
    fn gml_and_gexf_read() {
        let doc = read(
            "graph [\n directed 0\n node [ id 1 label \"Ann\" ]\n node [ id 2 label \"Bo\" ]\n edge [ source 1 target 2 label \"KNOWS\" ]\n]\n",
            GraphFormat::Gml,
        )
        .unwrap()
        .unwrap()
        .1;
        assert_eq!(doc.nodes[1].id, "2");
        assert_eq!(doc.nodes[1].at.line, Some(4));
        assert!(!doc.edges[0].directed);
        let doc = read(
            r#"<gexf><graph defaultedgetype="directed"><attributes class="node"><attribute id="0" title="kind" type="string"/></attributes>
<nodes><node id="a" label="Ann"><attvalues><attvalue for="0" value="Person"/></attvalues></node></nodes>
<edges><edge source="a" target="a" label="SELF"/></edges></graph></gexf>"#,
            GraphFormat::Gexf,
        )
        .unwrap()
        .unwrap()
        .1;
        assert_eq!(doc.nodes[0].props["kind"], "Person");
        assert_eq!(doc.nodes[0].props["label"], "Ann");
        assert_eq!(doc.edges[0].props["label"], "SELF");
    }
}
