//! Deterministic ontology induction for nested documents, with zero model calls.
//!
//! JSON, JSONL, YAML, TOML and XML are read into one tree model ([`Node`], byte spans
//! only) and become an ontology the way [`super::table_induce`] reads tables:
//!
//! - every object is an entity, typed by the key that holds it, singular and PascalCase
//!   (`employees` -> `Employee`); a map of objects under a plural key is a collection
//!   (`services: {api: ...}` -> a `Service` named `api`); the root is typed by its single
//!   key, else by the file name;
//! - scalars are typed properties; scalar arrays are multi-valued properties, and values
//!   that repeat across objects become their own entities (`skills` -> `Skill`);
//! - nested objects and arrays of objects are `HAS_<KEY>` relations, parent to child;
//! - a value that equals another object's name, map key or id is a reference
//!   (`manager: "Alice"` -> `MANAGER`, `depends_on: [db]` -> `DEPENDS_ON`), kept when at
//!   least half of that key's values resolve, as foreign keys between tables are;
//! - XML elements are objects, attributes and text-only children are properties, and
//!   repeated children are `HAS_` relations.
//!
//! Every entity, relation and property value carries char offsets, its line and a path:
//! a JSON Pointer (`/company/employees/1/name`) or, for XML, an element path
//! (`/company/departments/department[1]/employee[2]`).
//!
//! Untrusted input is bounded. Nesting deeper than [`MAX_DEPTH`] and nodes past
//! [`MAX_NODES`] are cut (iteratively, no recursion over the input), with a warning that
//! says where and how many. YAML alias expansion stops at a node budget tied to the input
//! size, so an alias bomb ends with a warning. Parsers keep byte offsets; the offsets a
//! result uses become char offsets in one pass over the text, never a `Vec<char>` copy.

use std::cell::Cell;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fmt;
use std::time::Instant;

use serde::de::{self, DeserializeSeed, Deserializer, MapAccess, SeqAccess, Visitor};
use serde_json::Value;
use tracing::{debug, info, warn};

use crate::ir::{
    stable_entity_id, stable_relation_id, DocLocator, Entity, Modality, Provenance, Relation,
};
use crate::ontologybench::profile::{self, compact, Datatype};
use crate::preprocess::{LocatedInput, Prebuilt};
use crate::schema::table_induce::{entity_def, prop_def, prop_key, relation_def, type_str, typed};
use crate::schema::OntologySchema;

/// Deepest nesting read; anything below is cut with a warning.
pub const MAX_DEPTH: usize = 128;
/// Most nodes (objects, arrays, scalars) read from one document.
pub const MAX_NODES: usize = 2_000_000;
/// Bytes searched ahead for a YAML key or value whose position the parser does not give.
const SEARCH_WINDOW: usize = 1 << 14;
/// YAML searches that may come back empty before the rest fall back to the key's place,
/// so a document of aliases cannot make the search quadratic.
const MAX_SEARCH_MISSES: usize = 10_000;
/// Longest value that names an object or refers to one.
const MAX_NAME_CHARS: usize = 120;
/// Longest source slice quoted as a relation's evidence; longer quotes the child alone.
const MAX_RELATION_QUOTE: usize = 300;
/// A repeated array value longer than this (characters, words) stays a property value.
const MAX_VALUE_CHARS: usize = 60;
const MAX_VALUE_WORDS: usize = 6;
/// A multi-valued property with more distinct values than this is not a value entity.
const MAX_VALUE_DISTINCT: usize = 1_000;
/// Values sampled per property to infer its type.
const PROFILE_VALUES: usize = 10_000;
/// Keys whose value identifies the object they sit in.
const ID_KEYS: &[&str] = &["id", "key", "uuid", "guid", "identifier"];

/// "Name" in other languages, as [`super::table_induce`] reads table headers.
const NAME_KEYS: &[&str] = &[
    "이름", "성명", "名前", "氏名", "姓名", "名称", "名字", "nombre", "nom", "nome", "имя",
];

type Span = (usize, usize);

/// The syntax a nested document is written in.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Format {
    Json,
    Jsonl,
    Yaml,
    Toml,
    Xml,
}

impl Format {
    pub fn as_str(self) -> &'static str {
        match self {
            Format::Json => "json",
            Format::Jsonl => "jsonl",
            Format::Yaml => "yaml",
            Format::Toml => "toml",
            Format::Xml => "xml",
        }
    }
}

#[derive(Debug, Clone)]
enum Scalar {
    Null,
    Bool(bool),
    Int(i64),
    Num(f64),
    Str(String),
}

impl Scalar {
    fn text(&self) -> Option<String> {
        match self {
            Scalar::Null => None,
            Scalar::Bool(b) => Some(b.to_string()),
            Scalar::Int(i) => Some(i.to_string()),
            Scalar::Num(n) => Some(n.to_string()),
            Scalar::Str(s) => Some(s.clone()),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum EntryKind {
    /// A key (JSON, YAML, TOML) or a child element (XML).
    Field,
    /// An XML attribute.
    Attr,
    /// The text of an XML element that also has attributes or children.
    Text,
}

#[derive(Debug)]
struct Entry {
    key: String,
    kind: EntryKind,
    key_span: Option<Span>,
    node: Node,
}

#[derive(Debug)]
enum Kind {
    Map(Vec<Entry>),
    Seq(Vec<Node>),
    Leaf(Scalar),
}

#[derive(Debug)]
struct Node {
    kind: Kind,
    /// Byte span of the value; a string's span is inside its quotes.
    span: Span,
    /// Nodes directly below this one that were not read (too deep, or past the cap).
    cut: usize,
}

impl Node {
    fn leaf(s: Scalar, span: Span) -> Self {
        Node {
            kind: Kind::Leaf(s),
            span,
            cut: 0,
        }
    }
}

/// A nested document read into the tree model.
pub struct Doc {
    pub fmt: Format,
    root: Node,
    /// Why the document was read in part only (alias or depth limits), for the result.
    limits: Vec<String>,
    /// What a lenient JSON or JSON Lines read repaired or left out (broken lines, `NaN`,
    /// duplicate keys, a cut-off end), as counts and line numbers, never values. A repaired
    /// document is read as a tree, so these reach the result's warnings.
    repairs: Vec<String>,
}

impl Doc {
    fn new(fmt: Format, root: Node, limits: Vec<String>) -> Self {
        Doc {
            fmt,
            root,
            limits,
            repairs: Vec::new(),
        }
    }

    fn json(fmt: Format, read: JsonRead) -> Self {
        let repairs = read.warnings(fmt);
        Doc {
            fmt,
            root: read.root,
            limits: Vec::new(),
            repairs,
        }
    }
}

// ---------------------------------------------------------------------------------------
// Detection
// ---------------------------------------------------------------------------------------

fn detect_format(text: &str, mime: &str) -> Option<Format> {
    let m = mime.to_ascii_lowercase();
    if m.contains("html")
        || m.contains("markdown")
        || m.contains("csv")
        || m.contains("tab-separated")
    {
        return None;
    }
    let t = text.trim_start_matches('\u{feff}').trim_start();
    if m.contains("ndjson") || m.contains("jsonl") {
        return Some(Format::Jsonl);
    }
    if m.contains("json") {
        return Some(Format::Json);
    }
    if m.contains("yaml") || m.contains("yml") {
        return Some(Format::Yaml);
    }
    if m.contains("toml") {
        return Some(Format::Toml);
    }
    if m.contains("xml") {
        return Some(Format::Xml);
    }
    if t.starts_with('{') || t.starts_with('[') {
        return Some(Format::Json);
    }
    if t.starts_with("<?xml") {
        return Some(Format::Xml);
    }
    if let Some(rest) = t.strip_prefix('<') {
        let lower: String = rest
            .chars()
            .take(14)
            .collect::<String>()
            .to_ascii_lowercase();
        if rest.starts_with(|c: char| c.is_alphabetic()) && !lower.starts_with("html") {
            return Some(Format::Xml);
        }
        return None;
    }
    if t.starts_with("---\n") || t.starts_with("---\r\n") {
        return Some(Format::Yaml);
    }
    // JSON with comments (`// ...`, `/* ... */`), as VS Code settings and tsconfig files
    // are written, when nothing declares another type.
    if (t.starts_with("//") || t.starts_with("/*"))
        && (m.is_empty() || m.starts_with("text/plain") || m.contains("octet"))
    {
        let mut p = JsonParser::new(t.as_bytes(), 0);
        p.ws();
        if matches!(p.peek(), Some(b'{' | b'[')) {
            return Some(Format::Json);
        }
    }
    None
}

/// Reads `text` (of MIME type `mime`) as a nested document, or `None` when it is not one.
pub fn parse_doc(text: &str, mime: &str) -> Option<Doc> {
    let fmt = detect_format(text, mime)?;
    let started = Instant::now();
    let body = text.strip_prefix('\u{feff}').map_or(0, |_| 3);
    let doc = match fmt {
        // A whole document first; then JSON Lines (one object per line, most lines
        // reading); then what a document cut off before it closed holds up to the cut.
        Format::Json => match read_json(text, body) {
            Ok(read) => Some(Doc::json(fmt, read)),
            Err(broken) => read_jsonl(text)
                .ok()
                .map(|read| Doc::json(Format::Jsonl, read))
                .or_else(|| broken.cut.map(|read| Doc::json(fmt, *read))),
        },
        Format::Jsonl => read_jsonl(text).ok().map(|read| Doc::json(fmt, read)),
        Format::Yaml => parse_yaml(text),
        Format::Toml => parse_toml(text),
        Format::Xml => parse_xml(text),
    };
    debug!(
        format = fmt.as_str(),
        parsed = doc.is_some(),
        repairs = doc.as_ref().map_or(0, |d| d.repairs.len()),
        bytes = text.len(),
        elapsed_ms = started.elapsed().as_millis() as u64,
        "nested document parse"
    );
    doc
}

fn leaf_only(n: &Node) -> bool {
    match &n.kind {
        Kind::Map(es) => {
            n.cut == 0
                && es
                    .iter()
                    .all(|e| e.kind == EntryKind::Field && matches!(e.node.kind, Kind::Leaf(_)))
        }
        _ => false,
    }
}

/// True when the table parsers read the whole document: records whose values are all
/// scalars (a JSON or YAML array, JSONL, TOML `[[records]]`, XML records without
/// attributes). Anything nested is read as a tree instead.
pub fn is_flat(doc: &Doc) -> bool {
    if !doc.limits.is_empty() || !doc.repairs.is_empty() || doc.root.cut > 0 {
        return false;
    }
    match doc.fmt {
        Format::Json | Format::Jsonl | Format::Yaml => match &doc.root.kind {
            Kind::Seq(items) => !items.is_empty() && items.iter().all(leaf_only),
            _ => false,
        },
        Format::Toml => match &doc.root.kind {
            Kind::Map(es) => {
                !es.is_empty()
                    && es.iter().all(|e| match &e.node.kind {
                        Kind::Seq(items) => !items.is_empty() && items.iter().all(leaf_only),
                        _ => false,
                    })
            }
            _ => false,
        },
        Format::Xml => match &doc.root.kind {
            Kind::Map(es) if es.len() == 1 => xml_records(&es[0].node),
            _ => false,
        },
    }
}

/// An element holding only records (repeated elements of text-only children), through
/// any wrappers, with no attributes anywhere.
fn xml_records(n: &Node) -> bool {
    let Kind::Map(es) = &n.kind else { return false };
    if n.cut > 0 || es.len() != 1 || es[0].kind != EntryKind::Field {
        return false;
    }
    match &es[0].node.kind {
        Kind::Seq(items) => items.iter().all(leaf_only),
        Kind::Map(_) => leaf_only(&es[0].node) || xml_records(&es[0].node),
        Kind::Leaf(_) => false,
    }
}

/// True when the document holds at least one object, or was cut by a limit (the result
/// says so): there is something to read without a model.
fn has_objects(doc: &Doc) -> bool {
    if !doc.limits.is_empty() {
        return true;
    }
    fn any_map(n: &Node, depth: usize) -> bool {
        if depth > MAX_DEPTH {
            return false;
        }
        match &n.kind {
            Kind::Map(_) => true,
            Kind::Seq(items) => items.iter().any(|i| any_map(i, depth + 1)),
            Kind::Leaf(_) => n.cut > 0,
        }
    }
    any_map(&doc.root, 0)
}

/// True when `text` is a nested document the table parsers do not read whole: it is read
/// as a tree, without a model.
pub fn is_tree_text(text: &str, mime: &str) -> bool {
    tree_given(text, mime, || {
        super::table_induce::reads_as_tables(text, mime)
    })
}

/// [`is_tree_text`] with the table parsers' verdict given (`tables` is asked only for a
/// flat document).
pub(crate) fn tree_given(text: &str, mime: &str, tables: impl FnOnce() -> bool) -> bool {
    let Some(doc) = parse_doc(text, mime) else {
        return false;
    };
    has_objects(&doc) && (!is_flat(&doc) || !tables())
}

/// True when the part is a text part holding a nested document.
pub fn is_tree_part(part: &LocatedInput) -> bool {
    part.prebuilt.is_none()
        && part.input.modality == Modality::Text
        && is_tree_text(
            &crate::pipeline::grounded_v5::borrow_full_text(&part.input),
            &part.input.detected_mime,
        )
}

/// [`json_error`] for a text part not already read: why a part declared as JSON or JSON
/// Lines cannot be read at all.
pub fn part_json_error(part: &LocatedInput) -> Option<String> {
    if part.prebuilt.is_some() || part.input.modality != Modality::Text {
        return None;
    }
    json_error(
        &crate::pipeline::grounded_v5::borrow_full_text(&part.input),
        &part.input.detected_mime,
    )
}

/// True when the table parsers read the whole document, records wrapped in a key and
/// a single flat record included (`members: [{...}]`, `{"name": ..., "role": ...}`):
/// a schema can map its columns. Nested objects or arrays inside records are not.
fn table_whole(doc: &Doc) -> bool {
    if is_flat(doc) {
        return true;
    }
    if !doc.limits.is_empty() || !doc.repairs.is_empty() || doc.root.cut > 0 {
        return false;
    }
    match (doc.fmt, &doc.root.kind) {
        (Format::Json | Format::Yaml, Kind::Map(es)) => {
            !es.is_empty()
                && es.iter().all(|e| {
                    e.kind == EntryKind::Field
                        && match &e.node.kind {
                            Kind::Leaf(_) => true,
                            Kind::Seq(items) => e.node.cut == 0 && items.iter().all(leaf_only),
                            Kind::Map(_) => false,
                        }
                })
        }
        _ => false,
    }
}

/// True when the part is a nested document the table parsers would read only in part
/// (an object or array inside a record): with a schema, it is still read as a tree.
pub fn is_nested_part(part: &LocatedInput) -> bool {
    if part.prebuilt.is_some() || part.input.modality != Modality::Text {
        return false;
    }
    let text = crate::pipeline::grounded_v5::borrow_full_text(&part.input);
    let mime = &part.input.detected_mime;
    let Some(doc) = parse_doc(&text, mime) else {
        return false;
    };
    has_objects(&doc) && (!table_whole(&doc) || !super::table_induce::reads_as_tables(&text, mime))
}

/// Reads the part's nested document without a model and puts the facts, with the induced
/// schema, on the part. Cuts (depth, node or alias limits) go to the part's warnings, so
/// the result says it is partial. `upload` names the root type when the part has no file.
pub fn induce_part(part: &mut LocatedInput, upload: &str) -> bool {
    let (prebuilt, cuts) = {
        let text = crate::pipeline::grounded_v5::borrow_full_text(&part.input);
        let Some(doc) = parse_doc(&text, &part.input.detected_mime) else {
            return false;
        };
        let name = part.file.as_deref().unwrap_or(upload);
        induce_doc(&doc, &text, name)
    };
    for w in &cuts {
        warn!("{w}");
    }
    part.prebuilt = Some(prebuilt);
    part.warnings.extend(cuts);
    part.locator = None;
    true
}

// ---------------------------------------------------------------------------------------
// JSON
// ---------------------------------------------------------------------------------------

enum Frame {
    Obj {
        start: usize,
        entries: Vec<Entry>,
        key: Option<(String, Span)>,
        cut: usize,
    },
    Arr {
        start: usize,
        items: Vec<Node>,
        cut: usize,
    },
}

/// An iterative JSON reader over bytes: no recursion, so nesting depth cannot overflow
/// the stack; containers deeper than [`MAX_DEPTH`] and nodes past [`MAX_NODES`] are
/// skipped and counted on their parent.
///
/// It reads what real exports write beside strict JSON: `//` and `/* */` comments are
/// whitespace, `NaN`, `Infinity` and `-Infinity` are null (counted), a number past `f64`
/// is kept as written, and a repeated key keeps its last value (counted). Strict JSON
/// reads exactly as before.
struct JsonParser<'a> {
    b: &'a [u8],
    i: usize,
    nodes: usize,
    /// `NaN`, `Infinity` and `-Infinity` read as null.
    nonfinite: usize,
    /// Keys given again in the same object, whose earlier value was dropped.
    dups: usize,
}

/// Drops all but the last entry of each key (`{"age":3,"age":4}` keeps 4, so only 4 is
/// quoted); returns how many were dropped.
fn dedup_keys(entries: &mut Vec<Entry>) -> usize {
    let n = entries.len();
    if n < 2 {
        return 0;
    }
    let any = if n <= 12 {
        (1..n).any(|j| entries[..j].iter().any(|e| e.key == entries[j].key))
    } else {
        let mut seen: HashSet<&str> = HashSet::with_capacity(n);
        !entries.iter().all(|e| seen.insert(e.key.as_str()))
    };
    if !any {
        return 0;
    }
    let mut seen: HashSet<&str> = HashSet::with_capacity(n);
    let keep: Vec<bool> = entries
        .iter()
        .rev()
        .map(|e| seen.insert(e.key.as_str()))
        .collect::<Vec<_>>()
        .into_iter()
        .rev()
        .collect();
    let mut k = 0;
    entries.retain(|_| {
        k += 1;
        keep[k - 1]
    });
    n - entries.len()
}

fn close_frame(frame: Frame, end: usize, dups: &mut usize) -> Node {
    match frame {
        Frame::Obj {
            start,
            mut entries,
            cut,
            ..
        } => {
            *dups += dedup_keys(&mut entries);
            Node {
                kind: Kind::Map(entries),
                span: (start, end),
                cut,
            }
        }
        Frame::Arr { start, items, cut } => Node {
            kind: Kind::Seq(items),
            span: (start, end),
            cut,
        },
    }
}

fn close(stack: &mut Vec<Frame>, end: usize, dups: &mut usize) -> Option<Node> {
    Some(close_frame(stack.pop()?, end, dups))
}

/// Puts `node` in the open container; returns it when there is none (the root).
fn attach(stack: &mut [Frame], node: Node) -> Option<Node> {
    match stack.last_mut() {
        None => Some(node),
        Some(Frame::Obj { entries, key, .. }) => {
            if let Some((k, ks)) = key.take() {
                entries.push(Entry {
                    key: k,
                    kind: EntryKind::Field,
                    key_span: Some(ks),
                    node,
                });
            }
            None
        }
        Some(Frame::Arr { items, .. }) => {
            items.push(node);
            None
        }
    }
}

fn add_cut(stack: &mut [Frame], n: usize) {
    match stack.last_mut() {
        Some(Frame::Obj { cut, key, .. }) => {
            *cut += n;
            *key = None;
        }
        Some(Frame::Arr { cut, .. }) => *cut += n,
        None => {}
    }
}

impl<'a> JsonParser<'a> {
    fn new(b: &'a [u8], i: usize) -> Self {
        JsonParser {
            b,
            i,
            nodes: 0,
            nonfinite: 0,
            dups: 0,
        }
    }

    /// Skips whitespace and comments (`// ...` to the line end, `/* ... */`); outside
    /// strings only, so `"http://x"` stays as written.
    fn ws(&mut self) {
        loop {
            while self.i < self.b.len() && matches!(self.b[self.i], b' ' | b'\t' | b'\n' | b'\r') {
                self.i += 1;
            }
            if self.b.get(self.i) != Some(&b'/') {
                return;
            }
            match self.b.get(self.i + 1) {
                Some(b'/') => {
                    self.i = self.b[self.i..]
                        .iter()
                        .position(|&c| c == b'\n')
                        .map_or(self.b.len(), |p| self.i + p);
                }
                Some(b'*') => {
                    self.i = self.b[self.i + 2..]
                        .windows(2)
                        .position(|w| w == b"*/")
                        .map_or(self.b.len(), |p| self.i + 2 + p + 2);
                }
                _ => return,
            }
        }
    }

    fn peek(&self) -> Option<u8> {
        self.b.get(self.i).copied()
    }

    fn value(&mut self) -> Option<Node> {
        let mut stack: Vec<Frame> = Vec::new();
        self.value_in(&mut stack)
    }

    /// Reads one value with `stack` as its open containers. On failure `self.i` is where
    /// the failing token starts and `stack` holds what was open there.
    fn value_in(&mut self, stack: &mut Vec<Frame>) -> Option<Node> {
        loop {
            self.ws();
            match stack.last_mut() {
                Some(Frame::Obj { key: None, .. }) => match self.peek()? {
                    b'}' => {
                        self.i += 1;
                        let n = close(stack, self.i, &mut self.dups)?;
                        if let Some(root) = attach(stack, n) {
                            return Some(root);
                        }
                        continue;
                    }
                    b',' => {
                        self.i += 1;
                        continue;
                    }
                    b'"' => {
                        let (k, ks) = self.string()?;
                        self.ws();
                        if self.peek()? != b':' {
                            return None;
                        }
                        self.i += 1;
                        if let Some(Frame::Obj { key, .. }) = stack.last_mut() {
                            *key = Some((k, ks));
                        }
                        continue;
                    }
                    _ => return None,
                },
                Some(Frame::Arr { .. }) => match self.peek()? {
                    b']' => {
                        self.i += 1;
                        let n = close(stack, self.i, &mut self.dups)?;
                        if let Some(root) = attach(stack, n) {
                            return Some(root);
                        }
                        continue;
                    }
                    b',' => {
                        self.i += 1;
                        continue;
                    }
                    _ => {}
                },
                _ => {}
            }
            let c = self.peek()?;
            if (c == b'{' || c == b'[') && stack.len() >= MAX_DEPTH || self.nodes >= MAX_NODES {
                if stack.is_empty() {
                    return None;
                }
                let n = self.skip_value()?;
                add_cut(stack, n);
                continue;
            }
            self.nodes += 1;
            let node = match c {
                b'{' => {
                    stack.push(Frame::Obj {
                        start: self.i,
                        entries: Vec::new(),
                        key: None,
                        cut: 0,
                    });
                    self.i += 1;
                    continue;
                }
                b'[' => {
                    stack.push(Frame::Arr {
                        start: self.i,
                        items: Vec::new(),
                        cut: 0,
                    });
                    self.i += 1;
                    continue;
                }
                _ => self.scalar()?,
            };
            if let Some(root) = attach(stack, node) {
                return Some(root);
            }
        }
    }

    /// True when the read failed only because the input ended: what is left from the
    /// failing token is nothing, an unclosed string, or the start of a literal or number.
    fn ended_early(&self) -> bool {
        let rest = self.b.get(self.i..).unwrap_or_default().trim_ascii();
        let Some(&first) = rest.first() else {
            return true;
        };
        if first == b'"' {
            let mut j = 1;
            while j < rest.len() {
                match rest[j] {
                    b'"' => return false,
                    b'\\' => j += 2,
                    _ => j += 1,
                }
            }
            return true;
        }
        [
            &b"true"[..],
            b"false",
            b"null",
            b"NaN",
            b"Infinity",
            b"-Infinity",
        ]
        .iter()
        .any(|k| k.starts_with(rest))
            || rest
                .iter()
                .all(|c| matches!(c, b'0'..=b'9' | b'-' | b'+' | b'.' | b'e' | b'E'))
    }

    /// A document cut off before it closed: the open containers closed where the text
    /// ends, an object left unfinished inside an array (a record) dropped, and an empty
    /// unfinished container dropped. Returns the root and how many records were dropped,
    /// or `None` when nothing finished was read.
    fn recover(&mut self, mut stack: Vec<Frame>) -> Option<(Node, usize)> {
        let end = self.b.trim_ascii_end().len();
        let mut dropped = 0usize;
        while let Some(frame) = stack.pop() {
            let root = stack.is_empty();
            let record = matches!(frame, Frame::Obj { .. })
                && matches!(stack.last(), Some(Frame::Arr { .. }));
            let empty = match &frame {
                Frame::Obj { entries, .. } => entries.is_empty(),
                Frame::Arr { items, .. } => items.is_empty(),
            };
            if record {
                dropped += 1;
                continue;
            }
            if empty && !root {
                continue;
            }
            let node = close_frame(frame, end, &mut self.dups);
            if let Some(root) = attach(&mut stack, node) {
                let read = match &root.kind {
                    Kind::Map(es) => !es.is_empty(),
                    Kind::Seq(items) => !items.is_empty(),
                    Kind::Leaf(_) => false,
                };
                return read.then_some((root, dropped));
            }
        }
        None
    }

    /// A string at `self.i` (the opening quote): its text and the span inside the quotes.
    fn string(&mut self) -> Option<(String, Span)> {
        let start = self.i + 1;
        let mut j = start;
        let mut out: Option<String> = None;
        loop {
            let c = *self.b.get(j)?;
            match c {
                b'"' => {
                    let s = match out {
                        Some(s) => s,
                        None => std::str::from_utf8(&self.b[start..j]).ok()?.to_string(),
                    };
                    self.i = j + 1;
                    return Some((s, (start, j)));
                }
                b'\\' => {
                    let buf = out.get_or_insert_with(|| {
                        String::from_utf8_lossy(&self.b[start..j]).into_owned()
                    });
                    let e = *self.b.get(j + 1)?;
                    j += 2;
                    match e {
                        b'"' => buf.push('"'),
                        b'\\' => buf.push('\\'),
                        b'/' => buf.push('/'),
                        b'b' => buf.push('\u{8}'),
                        b'f' => buf.push('\u{c}'),
                        b'n' => buf.push('\n'),
                        b'r' => buf.push('\r'),
                        b't' => buf.push('\t'),
                        b'u' => {
                            let hex = |at: usize| -> Option<u32> {
                                u32::from_str_radix(
                                    std::str::from_utf8(self.b.get(at..at + 4)?).ok()?,
                                    16,
                                )
                                .ok()
                            };
                            let hi = hex(j)?;
                            j += 4;
                            let cp = if (0xD800..0xDC00).contains(&hi)
                                && self.b.get(j) == Some(&b'\\')
                                && self.b.get(j + 1) == Some(&b'u')
                            {
                                let lo = hex(j + 2)?;
                                j += 6;
                                0x10000 + ((hi - 0xD800) << 10) + (lo.wrapping_sub(0xDC00) & 0x3FF)
                            } else {
                                hi
                            };
                            buf.push(char::from_u32(cp).unwrap_or('\u{fffd}'));
                        }
                        _ => return None,
                    }
                }
                _ => {
                    if let Some(buf) = out.as_mut() {
                        // Copy one UTF-8 character.
                        let len = utf8_len(c);
                        buf.push_str(std::str::from_utf8(self.b.get(j..j + len)?).ok()?);
                        j += len;
                    } else {
                        j += 1;
                    }
                }
            }
        }
    }

    fn scalar(&mut self) -> Option<Node> {
        let start = self.i;
        match self.peek()? {
            b'"' => {
                let (s, span) = self.string()?;
                Some(Node::leaf(Scalar::Str(s), span))
            }
            b't' if self.b[self.i..].starts_with(b"true") => {
                self.i += 4;
                Some(Node::leaf(Scalar::Bool(true), (start, self.i)))
            }
            b'f' if self.b[self.i..].starts_with(b"false") => {
                self.i += 5;
                Some(Node::leaf(Scalar::Bool(false), (start, self.i)))
            }
            b'n' if self.b[self.i..].starts_with(b"null") => {
                self.i += 4;
                Some(Node::leaf(Scalar::Null, (start, self.i)))
            }
            // Python's `json.dumps` writes these; JSON has no value for them.
            b'N' | b'I' | b'-'
                if [&b"NaN"[..], b"Infinity", b"-Infinity"]
                    .iter()
                    .any(|k| self.b[self.i..].starts_with(k)) =>
            {
                self.i += match self.b[self.i] {
                    b'N' => 3,
                    b'I' => 8,
                    _ => 9,
                };
                self.nonfinite += 1;
                Some(Node::leaf(Scalar::Null, (start, self.i)))
            }
            b'-' | b'0'..=b'9' => {
                while self.i < self.b.len()
                    && matches!(
                        self.b[self.i],
                        b'-' | b'+' | b'.' | b'e' | b'E' | b'0'..=b'9'
                    )
                {
                    self.i += 1;
                }
                let raw = std::str::from_utf8(&self.b[start..self.i]).unwrap_or("");
                let s = if let Ok(i) = raw.parse::<i64>() {
                    Scalar::Int(i)
                } else if raw.contains(['.', 'e', 'E']) {
                    match raw.parse::<f64>() {
                        Ok(f) if f.is_finite() => Scalar::Num(f),
                        // Past f64 (`1e400`): kept as written, as an integer past i64 is.
                        Ok(_) => Scalar::Str(raw.to_string()),
                        Err(_) => {
                            self.i = start;
                            return None;
                        }
                    }
                } else if raw
                    .trim_start_matches('-')
                    .bytes()
                    .all(|b| b.is_ascii_digit())
                {
                    // Past i64: kept as written rather than rounded.
                    Scalar::Str(raw.to_string())
                } else {
                    self.i = start;
                    return None;
                };
                Some(Node::leaf(s, (start, self.i)))
            }
            _ => None,
        }
    }

    fn skip_string(&mut self) -> Option<()> {
        self.i += 1;
        loop {
            match *self.b.get(self.i)? {
                b'"' => {
                    self.i += 1;
                    return Some(());
                }
                b'\\' => self.i += 2,
                _ => self.i += 1,
            }
        }
    }

    /// Skips one value without building it; returns how many nodes it held.
    fn skip_value(&mut self) -> Option<usize> {
        let mut depth = 0usize;
        let mut count = 0usize;
        loop {
            self.ws();
            match self.peek()? {
                b'{' | b'[' => {
                    depth += 1;
                    count += 1;
                    self.i += 1;
                }
                b'}' | b']' => {
                    depth = depth.checked_sub(1)?;
                    self.i += 1;
                    if depth == 0 {
                        return Some(count);
                    }
                }
                b',' | b':' => self.i += 1,
                b'"' => {
                    self.skip_string()?;
                    self.ws();
                    if self.peek() != Some(b':') {
                        count += 1;
                    }
                    if depth == 0 {
                        return Some(count);
                    }
                }
                _ => {
                    let from = self.i;
                    while self.i < self.b.len() && self.b[self.i].is_ascii_alphanumeric()
                        || self.i < self.b.len() && matches!(self.b[self.i], b'-' | b'+' | b'.')
                    {
                        self.i += 1;
                    }
                    if self.i == from {
                        return None;
                    }
                    count += 1;
                    if depth == 0 {
                        return Some(count);
                    }
                }
            }
        }
    }
}

fn utf8_len(first: u8) -> usize {
    match first {
        0x00..=0x7F => 1,
        0xC0..=0xDF => 2,
        0xE0..=0xEF => 3,
        _ => 4,
    }
}

/// A JSON or JSON Lines document read leniently, with what was repaired on the way.
struct JsonRead {
    root: Node,
    /// `NaN`, `Infinity` and `-Infinity` read as null.
    nonfinite: usize,
    /// Repeated keys whose earlier value was dropped.
    dups: usize,
    /// A document cut off before it closed: the line of the cut and the unfinished
    /// records left out.
    cut: Option<(usize, usize)>,
    /// JSON Lines skipped as broken or cut off: how many, and the first line numbers.
    skipped: usize,
    skipped_lines: Vec<usize>,
}

/// Line numbers of skipped JSON Lines named in a warning.
const MAX_SKIPPED_LINES_NAMED: usize = 10;

impl JsonRead {
    fn new(root: Node) -> Self {
        JsonRead {
            root,
            nonfinite: 0,
            dups: 0,
            cut: None,
            skipped: 0,
            skipped_lines: Vec::new(),
        }
    }

    /// The warnings for what was repaired, as counts and line numbers, never values.
    fn warnings(&self, fmt: Format) -> Vec<String> {
        let f = fmt.as_str();
        let s = |n: usize| if n == 1 { "" } else { "s" };
        let mut out = Vec::new();
        if self.skipped > 0 {
            let lines: Vec<String> = self.skipped_lines.iter().map(usize::to_string).collect();
            let more = if self.skipped > self.skipped_lines.len() {
                ", ..."
            } else {
                ""
            };
            out.push(format!(
                "{f}: {} broken or cut-off line{} skipped (line{} {}{more}); the other lines were read",
                self.skipped,
                s(self.skipped),
                s(self.skipped),
                lines.join(", ")
            ));
        }
        if let Some((line, dropped)) = self.cut {
            let left = if dropped > 0 {
                format!("; {dropped} unfinished record{} left out", s(dropped))
            } else {
                String::new()
            };
            out.push(format!(
                "{f}: the document is cut off at line {line} before it closes; only what was complete before the cut was read{left}"
            ));
        }
        if self.nonfinite > 0 {
            out.push(format!(
                "{f}: {} NaN or Infinity value{} read as null",
                self.nonfinite,
                s(self.nonfinite)
            ));
        }
        if self.dups > 0 {
            out.push(format!(
                "{f}: {} duplicate key{} overwritten; the last value of each is kept",
                self.dups,
                s(self.dups)
            ));
        }
        if !out.is_empty() {
            debug!(
                format = f,
                skipped_lines = self.skipped,
                cut_line = self.cut.map_or(0, |c| c.0),
                dropped_records = self.cut.map_or(0, |c| c.1),
                nonfinite = self.nonfinite,
                duplicate_keys = self.dups,
                "lenient JSON read: input repaired"
            );
        }
        out
    }
}

/// Why a JSON document did not read whole: where (byte offset of the failing token) and,
/// when it was only cut off at the end, what was complete before the cut.
struct Broken {
    at: usize,
    cut: Option<Box<JsonRead>>,
}

/// 1-based line of byte offset `at`.
fn line_of(text: &str, at: usize) -> usize {
    let at = at.min(text.len());
    text.as_bytes()[..at]
        .iter()
        .filter(|&&c| c == b'\n')
        .count()
        + 1
}

/// 1-based line and column (in characters) of byte offset `at`.
fn line_col(text: &str, at: usize) -> (usize, usize) {
    let mut at = at.min(text.len());
    while !text.is_char_boundary(at) {
        at -= 1;
    }
    let line_start = text[..at].rfind('\n').map_or(0, |p| p + 1);
    (line_of(text, at), text[line_start..at].chars().count() + 1)
}

/// Reads one JSON document from byte `from` to the end of `text`.
fn read_json(text: &str, from: usize) -> Result<JsonRead, Broken> {
    let mut p = JsonParser::new(text.as_bytes(), from);
    let mut stack: Vec<Frame> = Vec::new();
    match p.value_in(&mut stack) {
        Some(root) => {
            p.ws();
            if p.i == p.b.len() {
                let mut read = JsonRead::new(root);
                read.nonfinite = p.nonfinite;
                read.dups = p.dups;
                Ok(read)
            } else {
                Err(Broken { at: p.i, cut: None })
            }
        }
        None => {
            let at = p.i;
            let cut = if p.ended_early() {
                p.recover(stack).map(|(root, dropped)| {
                    let mut read = JsonRead::new(root);
                    read.nonfinite = p.nonfinite;
                    read.dups = p.dups;
                    read.cut = Some((line_of(text, at.min(text.trim_end().len())), dropped));
                    Box::new(read)
                })
            } else {
                None
            };
            Err(Broken { at, cut })
        }
    }
}

#[cfg(test)]
fn parse_json(text: &str, from: usize) -> Option<Node> {
    read_json(text, from).ok().map(|r| r.root)
}

/// JSON Lines: one object per non-empty line, as an array of those objects. A line that
/// is broken or cut off (a log still being written) is skipped and counted; the lines read
/// count when most non-empty lines are objects. Otherwise the byte offset of the first
/// error.
fn read_jsonl(text: &str) -> Result<JsonRead, usize> {
    let bytes = text.as_bytes();
    let mut items = Vec::new();
    let mut nodes = 0usize;
    let mut cut = 0usize;
    let mut at = 0usize;
    let (mut nonfinite, mut dups) = (0usize, 0usize);
    let mut skipped = 0usize;
    let mut skipped_lines = Vec::new();
    let mut first_err: Option<usize> = None;
    for (n, line) in text.split_inclusive('\n').enumerate() {
        let start = at;
        at += line.len();
        let end = start + line.trim_end().len();
        if line.trim().is_empty() {
            continue;
        }
        if nodes >= MAX_NODES {
            cut += 1;
            continue;
        }
        let mut p = JsonParser::new(&bytes[..end], start);
        p.nodes = nodes;
        p.ws();
        // A line holding only a comment is blank.
        if p.i >= end {
            continue;
        }
        let node = p.value().and_then(|node| {
            p.ws();
            (p.i == end && matches!(node.kind, Kind::Map(_))).then_some(node)
        });
        let Some(node) = node else {
            skipped += 1;
            if skipped_lines.len() < MAX_SKIPPED_LINES_NAMED {
                skipped_lines.push(n + 1);
            }
            first_err.get_or_insert(p.i.min(end));
            continue;
        };
        nodes = p.nodes;
        nonfinite += p.nonfinite;
        dups += p.dups;
        items.push(node);
    }
    if items.is_empty() || items.len() <= skipped {
        return Err(first_err.unwrap_or(0));
    }
    if skipped > 0 {
        debug!(
            lines_read = items.len(),
            skipped, "JSON Lines: broken or cut-off lines skipped"
        );
    }
    let mut read = JsonRead::new(Node {
        kind: Kind::Seq(items),
        span: (0, text.len()),
        cut,
    });
    read.nonfinite = nonfinite;
    read.dups = dups;
    read.skipped = skipped;
    read.skipped_lines = skipped_lines;
    Ok(read)
}

/// Why `text`, declared as JSON or JSON Lines by `mime`, cannot be read at all: it is
/// empty, or no record of it reads (with the line and column of the first error), so the
/// caller answers with a format error instead of reading it as prose or CSV. `None` when
/// it is not declared as JSON or reads at least in part.
pub fn json_error(text: &str, mime: &str) -> Option<String> {
    let m = mime.to_ascii_lowercase();
    let lines = m.contains("ndjson") || m.contains("jsonl");
    if !lines && !(m.contains("json") && !m.contains("ld+json")) {
        return None;
    }
    let kind = if lines { "JSON Lines" } else { "JSON" };
    let body = text.strip_prefix('\u{feff}').unwrap_or(text);
    let mut p = JsonParser::new(body.as_bytes(), 0);
    p.ws();
    if p.i >= body.len() {
        info!(format = kind, "empty JSON input");
        return Some(format!("empty file: the {kind} input holds no data"));
    }
    // Strict JSON is checked without building anything, so a valid upload is not read
    // twice; only text that fails it is read leniently.
    let strict = if lines {
        body.lines()
            .filter(|l| !l.trim().is_empty())
            .all(|l| serde_json::from_str::<de::IgnoredAny>(l).is_ok())
    } else {
        serde_json::from_str::<de::IgnoredAny>(body).is_ok()
    };
    if strict || parse_doc(text, mime).is_some() {
        return None;
    }
    let from = text.len() - body.len();
    let at = if lines {
        read_jsonl(text).err().unwrap_or(0)
    } else {
        read_json(text, from).err().map_or(0, |b| b.at)
    };
    let (line, col) = line_col(text, at);
    info!(format = kind, line, col, "JSON input unreadable");
    Some(format!(
        "{kind} format error at line {line}, column {col}: nothing in the file could be read as {kind}"
    ))
}

// ---------------------------------------------------------------------------------------
// YAML
// ---------------------------------------------------------------------------------------

/// A YAML value with document order kept. Built through a seed that counts every node it
/// receives, so alias expansion stops at the budget instead of filling memory.
enum YVal {
    Null,
    Bool(bool),
    Int(i64),
    Num(f64),
    Str(String),
    Seq(Vec<YVal>),
    Map(Vec<(String, YVal)>),
}

const YAML_BUDGET_ERROR: &str = "oa: yaml node budget exceeded";

#[derive(Clone, Copy)]
struct YSeed<'c> {
    left: &'c Cell<usize>,
}

impl YSeed<'_> {
    fn tick<E: de::Error>(&self) -> Result<(), E> {
        match self.left.get().checked_sub(1) {
            Some(n) => {
                self.left.set(n);
                Ok(())
            }
            None => Err(E::custom(YAML_BUDGET_ERROR)),
        }
    }
}

impl<'de> DeserializeSeed<'de> for YSeed<'_> {
    type Value = YVal;
    fn deserialize<D: Deserializer<'de>>(self, d: D) -> Result<YVal, D::Error> {
        d.deserialize_any(self)
    }
}

impl<'de> Visitor<'de> for YSeed<'_> {
    type Value = YVal;

    fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.write_str("a YAML value")
    }
    fn visit_bool<E: de::Error>(self, v: bool) -> Result<YVal, E> {
        self.tick()?;
        Ok(YVal::Bool(v))
    }
    fn visit_i64<E: de::Error>(self, v: i64) -> Result<YVal, E> {
        self.tick()?;
        Ok(YVal::Int(v))
    }
    fn visit_u64<E: de::Error>(self, v: u64) -> Result<YVal, E> {
        self.tick()?;
        Ok(i64::try_from(v).map_or_else(|_| YVal::Str(v.to_string()), YVal::Int))
    }
    fn visit_f64<E: de::Error>(self, v: f64) -> Result<YVal, E> {
        self.tick()?;
        Ok(if v.is_finite() {
            YVal::Num(v)
        } else {
            YVal::Str(v.to_string())
        })
    }
    fn visit_str<E: de::Error>(self, v: &str) -> Result<YVal, E> {
        self.tick()?;
        Ok(YVal::Str(v.to_string()))
    }
    fn visit_string<E: de::Error>(self, v: String) -> Result<YVal, E> {
        self.tick()?;
        Ok(YVal::Str(v))
    }
    fn visit_unit<E: de::Error>(self) -> Result<YVal, E> {
        self.tick()?;
        Ok(YVal::Null)
    }
    fn visit_none<E: de::Error>(self) -> Result<YVal, E> {
        self.visit_unit()
    }
    fn visit_some<D: Deserializer<'de>>(self, d: D) -> Result<YVal, D::Error> {
        d.deserialize_any(self)
    }
    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<YVal, A::Error> {
        self.tick()?;
        let mut out = Vec::new();
        while let Some(v) = seq.next_element_seed(self)? {
            out.push(v);
        }
        Ok(YVal::Seq(out))
    }
    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<YVal, A::Error> {
        self.tick()?;
        let mut out = Vec::new();
        while let Some(k) = map.next_key_seed(KeySeed)? {
            let v = map.next_value_seed(self)?;
            out.push((k, v));
        }
        Ok(YVal::Map(out))
    }
    /// A tagged value (`!Ref db`) keeps its value; the tag is dropped.
    fn visit_enum<A: de::EnumAccess<'de>>(self, data: A) -> Result<YVal, A::Error> {
        let (_tag, variant): (String, _) = data.variant()?;
        de::VariantAccess::newtype_variant_seed(variant, self)
    }
}

struct KeySeed;

impl<'de> DeserializeSeed<'de> for KeySeed {
    type Value = String;
    fn deserialize<D: Deserializer<'de>>(self, d: D) -> Result<String, D::Error> {
        d.deserialize_any(self)
    }
}

impl<'de> Visitor<'de> for KeySeed {
    type Value = String;
    fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.write_str("a scalar key")
    }
    fn visit_bool<E: de::Error>(self, v: bool) -> Result<String, E> {
        Ok(v.to_string())
    }
    fn visit_i64<E: de::Error>(self, v: i64) -> Result<String, E> {
        Ok(v.to_string())
    }
    fn visit_u64<E: de::Error>(self, v: u64) -> Result<String, E> {
        Ok(v.to_string())
    }
    fn visit_f64<E: de::Error>(self, v: f64) -> Result<String, E> {
        Ok(v.to_string())
    }
    fn visit_str<E: de::Error>(self, v: &str) -> Result<String, E> {
        Ok(v.to_string())
    }
    fn visit_string<E: de::Error>(self, v: String) -> Result<String, E> {
        Ok(v)
    }
    fn visit_unit<E: de::Error>(self) -> Result<String, E> {
        Ok("null".to_string())
    }
}

/// Nodes a YAML document may expand to: a few per input byte, so ordinary anchors and
/// merge keys fit while an alias bomb stops early.
fn yaml_budget(len: usize) -> usize {
    MAX_NODES.min(len.saturating_mul(4).saturating_add(10_000))
}

fn parse_yaml(text: &str) -> Option<Doc> {
    let budget = yaml_budget(text.len());
    let left = Cell::new(budget);
    let res = YSeed { left: &left }.deserialize(serde_yaml::Deserializer::from_str(text));
    let val = match res {
        Ok(v) => v,
        Err(e) => {
            let msg = e.to_string();
            let limit = if msg.contains(YAML_BUDGET_ERROR) || msg.contains("repetition limit") {
                format!(
                    "nested document: YAML aliases expand past {budget} nodes (an alias bomb?); \
                     the document was not read"
                )
            } else if msg.contains("recursion limit") {
                format!(
                    "nested document: YAML nests deeper than {MAX_DEPTH} levels; the document \
                     was not read"
                )
            } else {
                debug!(error = %msg, "not a YAML document");
                return None;
            };
            return Some(Doc::new(
                Format::Yaml,
                Node {
                    kind: Kind::Map(Vec::new()),
                    span: (0, 0),
                    cut: 0,
                },
                vec![limit],
            ));
        }
    };
    let mut loc = YamlLocator {
        text,
        cursor: 0,
        misses: 0,
    };
    let root = loc.node(val, None);
    Some(Doc::new(Format::Yaml, root, Vec::new()))
}

/// Places YAML keys and values in the text in document order: the parser gives values,
/// not positions, so each is searched for just past the previous one.
struct YamlLocator<'t> {
    text: &'t str,
    cursor: usize,
    misses: usize,
}

impl YamlLocator<'_> {
    fn window(&self) -> (usize, &str) {
        let mut end = (self.cursor + SEARCH_WINDOW).min(self.text.len());
        while !self.text.is_char_boundary(end) {
            end -= 1;
        }
        (self.cursor, &self.text[self.cursor..end])
    }

    fn find(&mut self, needle: &str) -> Option<Span> {
        if needle.is_empty() || self.misses >= MAX_SEARCH_MISSES {
            return None;
        }
        let (base, w) = self.window();
        let Some(rel) = w.find(needle) else {
            self.misses += 1;
            return None;
        };
        let at = base + rel;
        self.cursor = at + needle.len();
        Some((at, self.cursor))
    }

    /// A string value: as written, else its first line (a block scalar is indented).
    fn find_str(&mut self, s: &str) -> Option<Span> {
        self.find(s).or_else(|| {
            let first = s.lines().map(str::trim).find(|l| !l.is_empty())?;
            (first.len() < s.len()).then(|| self.find(first)).flatten()
        })
    }

    /// A key: the next occurrence followed (after a closing quote and spaces) by `:`.
    fn find_key(&mut self, key: &str) -> Option<Span> {
        if key.is_empty() || self.misses >= MAX_SEARCH_MISSES {
            return None;
        }
        let (base, w) = self.window();
        let mut from = 0usize;
        while let Some(rel) = w[from..].find(key) {
            let at = from + rel;
            let rest = w[at + key.len()..].trim_start_matches(['"', '\'']);
            if rest.trim_start_matches([' ', '\t']).starts_with(':') {
                self.cursor = base + at + key.len();
                return Some((base + at, self.cursor));
            }
            from = at + key.len().max(1);
            while from < w.len() && !w.is_char_boundary(from) {
                from += 1;
            }
            if from >= w.len() {
                break;
            }
        }
        self.misses += 1;
        None
    }

    /// A value copied from an anchor (`<<: *defaults`): where it was written is the
    /// anchor, not here, so it is placed at the key that pulled it in.
    fn copied(v: YVal, at: Span) -> Node {
        match v {
            YVal::Map(entries) => Node {
                kind: Kind::Map(
                    entries
                        .into_iter()
                        .map(|(k, v)| Entry {
                            key: k,
                            kind: EntryKind::Field,
                            key_span: Some(at),
                            node: Self::copied(v, at),
                        })
                        .collect(),
                ),
                span: at,
                cut: 0,
            },
            YVal::Seq(items) => Node {
                kind: Kind::Seq(items.into_iter().map(|i| Self::copied(i, at)).collect()),
                span: at,
                cut: 0,
            },
            YVal::Null => Node::leaf(Scalar::Null, at),
            YVal::Bool(b) => Node::leaf(Scalar::Bool(b), at),
            YVal::Int(i) => Node::leaf(Scalar::Int(i), at),
            YVal::Num(n) => Node::leaf(Scalar::Num(n), at),
            YVal::Str(s) => Node::leaf(Scalar::Str(s), at),
        }
    }

    fn node(&mut self, v: YVal, fallback: Option<Span>) -> Node {
        let here = fallback.unwrap_or((self.cursor, self.cursor));
        match v {
            YVal::Map(entries) => {
                let start = self.cursor;
                let mut out: Vec<Entry> = Vec::with_capacity(entries.len());
                let mut merged: Vec<Entry> = Vec::new();
                for (k, v) in entries {
                    let ks = self.find_key(&k);
                    if k == "<<" {
                        // YAML merge key: the anchor's keys join this map unless it has
                        // its own.
                        let at = ks.unwrap_or(here);
                        let maps = match v {
                            YVal::Seq(items) => items,
                            other => vec![other],
                        };
                        for m in maps {
                            if let Kind::Map(es) = Self::copied(m, at).kind {
                                merged.extend(es);
                            }
                        }
                        continue;
                    }
                    let node = self.node(v, ks);
                    out.push(Entry {
                        key: k,
                        kind: EntryKind::Field,
                        key_span: ks,
                        node,
                    });
                }
                for e in merged {
                    if !out.iter().any(|x| x.key == e.key) {
                        out.push(e);
                    }
                }
                let start = out.first().and_then(|e| e.key_span).map_or(start, |s| s.0);
                Node {
                    kind: Kind::Map(out),
                    span: (start, self.cursor.max(start)),
                    cut: 0,
                }
            }
            YVal::Seq(items) => {
                let start = self.cursor;
                let out: Vec<Node> = items.into_iter().map(|i| self.node(i, fallback)).collect();
                let start = out.first().map_or(start, |n| n.span.0);
                Node {
                    kind: Kind::Seq(out),
                    span: (start, self.cursor.max(start)),
                    cut: 0,
                }
            }
            YVal::Null => Node::leaf(Scalar::Null, here),
            YVal::Bool(b) => {
                let span = self.find(if b { "true" } else { "false" }).unwrap_or(here);
                Node::leaf(Scalar::Bool(b), span)
            }
            YVal::Int(i) => {
                let span = self.find(&i.to_string()).unwrap_or(here);
                Node::leaf(Scalar::Int(i), span)
            }
            YVal::Num(n) => {
                let span = self.find(&n.to_string()).unwrap_or(here);
                Node::leaf(Scalar::Num(n), span)
            }
            YVal::Str(s) => {
                let span = self.find_str(&s).unwrap_or(here);
                Node::leaf(Scalar::Str(s), span)
            }
        }
    }
}

// ---------------------------------------------------------------------------------------
// TOML
// ---------------------------------------------------------------------------------------

fn parse_toml(text: &str) -> Option<Doc> {
    let doc = match toml_edit::ImDocument::parse(text) {
        Ok(d) => d,
        Err(e) => {
            debug!(error = %e, "not a TOML document");
            return None;
        }
    };
    let mut nodes = 0usize;
    let root = toml_table(doc.as_table(), text, 0, &mut nodes);
    Some(Doc::new(Format::Toml, root, Vec::new()))
}

fn range(r: Option<std::ops::Range<usize>>) -> Option<Span> {
    r.map(|r| (r.start, r.end))
}

/// A container's span: from its first to its last child, or its own span.
fn hull(own: Option<Span>, parts: impl Iterator<Item = Span>) -> Span {
    let mut lo = usize::MAX;
    let mut hi = 0usize;
    for (s, e) in own.into_iter().chain(parts) {
        if e > s || s > 0 {
            lo = lo.min(s);
            hi = hi.max(e);
        }
    }
    if lo == usize::MAX {
        (0, 0)
    } else {
        (lo, hi)
    }
}

fn toml_table(t: &toml_edit::Table, text: &str, depth: usize, nodes: &mut usize) -> Node {
    let mut entries = Vec::new();
    let mut cut = 0usize;
    for (k, item) in t.iter() {
        if depth >= MAX_DEPTH || *nodes >= MAX_NODES {
            cut += 1;
            continue;
        }
        let key_span = t.get_key_value(k).and_then(|(key, _)| range(key.span()));
        if let Some(node) = toml_item(item, text, depth + 1, nodes) {
            entries.push(Entry {
                key: k.to_string(),
                kind: EntryKind::Field,
                key_span,
                node,
            });
        }
    }
    let span = hull(
        range(t.span()),
        entries
            .iter()
            .flat_map(|e| e.key_span.into_iter().chain([e.node.span])),
    );
    Node {
        kind: Kind::Map(entries),
        span,
        cut,
    }
}

fn toml_item(item: &toml_edit::Item, text: &str, depth: usize, nodes: &mut usize) -> Option<Node> {
    *nodes += 1;
    match item {
        toml_edit::Item::None => None,
        toml_edit::Item::Value(v) => Some(toml_value(v, text, depth, nodes)),
        toml_edit::Item::Table(t) => Some(toml_table(t, text, depth, nodes)),
        toml_edit::Item::ArrayOfTables(a) => {
            let items: Vec<Node> = a
                .iter()
                .map(|t| toml_table(t, text, depth + 1, nodes))
                .collect();
            let span = hull(range(a.span()), items.iter().map(|n| n.span));
            Some(Node {
                kind: Kind::Seq(items),
                span,
                cut: 0,
            })
        }
    }
}

/// The span of a TOML string's contents, inside its quotes.
fn unquote(text: &str, span: Span) -> Span {
    let raw = text.get(span.0..span.1).unwrap_or("");
    for q in ["\"\"\"", "'''", "\"", "'"] {
        if raw.len() >= 2 * q.len() && raw.starts_with(q) && raw.ends_with(q) {
            return (span.0 + q.len(), span.1 - q.len());
        }
    }
    span
}

fn toml_value(v: &toml_edit::Value, text: &str, depth: usize, nodes: &mut usize) -> Node {
    use toml_edit::Value as V;
    let span = range(v.span()).unwrap_or((0, 0));
    match v {
        V::String(f) => Node::leaf(Scalar::Str(f.value().clone()), unquote(text, span)),
        V::Integer(f) => Node::leaf(Scalar::Int(*f.value()), span),
        V::Float(f) => {
            let x = *f.value();
            Node::leaf(
                if x.is_finite() {
                    Scalar::Num(x)
                } else {
                    Scalar::Str(x.to_string())
                },
                span,
            )
        }
        V::Boolean(f) => Node::leaf(Scalar::Bool(*f.value()), span),
        V::Datetime(f) => Node::leaf(Scalar::Str(f.value().to_string()), span),
        V::Array(a) => {
            let mut cut = 0usize;
            let mut items = Vec::new();
            for x in a.iter() {
                if depth >= MAX_DEPTH || *nodes >= MAX_NODES {
                    cut += 1;
                    continue;
                }
                *nodes += 1;
                items.push(toml_value(x, text, depth + 1, nodes));
            }
            Node {
                kind: Kind::Seq(items),
                span,
                cut,
            }
        }
        V::InlineTable(t) => {
            let mut cut = 0usize;
            let mut entries = Vec::new();
            for (k, x) in t.iter() {
                if depth >= MAX_DEPTH || *nodes >= MAX_NODES {
                    cut += 1;
                    continue;
                }
                *nodes += 1;
                let key_span = t.get_key_value(k).and_then(|(key, _)| range(key.span()));
                entries.push(Entry {
                    key: k.to_string(),
                    kind: EntryKind::Field,
                    key_span,
                    node: toml_value(x, text, depth + 1, nodes),
                });
            }
            Node {
                kind: Kind::Map(entries),
                span,
                cut,
            }
        }
    }
}

// ---------------------------------------------------------------------------------------
// XML
// ---------------------------------------------------------------------------------------

/// `&amp;`, `&lt;`, `&gt;`, `&quot;`, `&apos;` and numeric references.
fn unescape_xml(s: &str) -> String {
    if !s.contains('&') {
        return s.to_string();
    }
    let mut out = String::with_capacity(s.len());
    let mut rest = s;
    while let Some(at) = rest.find('&') {
        out.push_str(&rest[..at]);
        let tail = &rest[at..];
        let Some(semi) = tail.find(';').filter(|&n| n <= 10) else {
            out.push('&');
            rest = &tail[1..];
            continue;
        };
        let ent = &tail[1..semi];
        let ch = match ent {
            "amp" => Some('&'),
            "lt" => Some('<'),
            "gt" => Some('>'),
            "quot" => Some('"'),
            "apos" => Some('\''),
            _ => ent
                .strip_prefix("#x")
                .or_else(|| ent.strip_prefix("#X"))
                .and_then(|h| u32::from_str_radix(h, 16).ok())
                .or_else(|| ent.strip_prefix('#').and_then(|d| d.parse().ok()))
                .and_then(char::from_u32),
        };
        match ch {
            Some(c) => {
                out.push(c);
                rest = &tail[semi + 1..];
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

struct XFrame {
    tag: String,
    tag_span: Span,
    start: usize,
    attrs: Vec<Entry>,
    children: Vec<(String, Span, Node)>,
    text: Option<(String, Span)>,
    cut: usize,
}

fn xml_node(f: XFrame, end: usize) -> (String, Span, Node) {
    let XFrame {
        tag,
        tag_span,
        start,
        attrs,
        children,
        text,
        cut,
    } = f;
    if attrs.is_empty() && children.is_empty() && cut == 0 {
        let node = match text {
            Some((t, span)) => Node::leaf(Scalar::Str(t), span),
            None => Node::leaf(Scalar::Null, (start, end)),
        };
        return (tag, tag_span, node);
    }
    let mut entries = attrs;
    if let Some((t, span)) = text {
        entries.push(Entry {
            key: "text".to_string(),
            kind: EntryKind::Text,
            key_span: None,
            node: Node::leaf(Scalar::Str(t), span),
        });
    }
    // Children grouped by tag, in the order each tag first appears; repeats are a list.
    let mut order: Vec<String> = Vec::new();
    let mut groups: HashMap<String, Vec<(Span, Node)>> = HashMap::new();
    for (t, ts, n) in children {
        if !groups.contains_key(&t) {
            order.push(t.clone());
        }
        groups.entry(t).or_default().push((ts, n));
    }
    for t in order {
        let mut g = groups.remove(&t).unwrap_or_default();
        let key_span = g.first().map(|(s, _)| *s);
        let node = if g.len() == 1 {
            g.pop().map(|(_, n)| n).expect("one child")
        } else {
            let span = (
                g.first().map_or(0, |(_, n)| n.span.0),
                g.last().map_or(0, |(_, n)| n.span.1),
            );
            Node {
                kind: Kind::Seq(g.into_iter().map(|(_, n)| n).collect()),
                span,
                cut: 0,
            }
        };
        entries.push(Entry {
            key: t,
            kind: EntryKind::Field,
            key_span,
            node,
        });
    }
    (
        tag,
        tag_span,
        Node {
            kind: Kind::Map(entries),
            span: (start, end),
            cut,
        },
    )
}

/// Trimmed text between `a` and `b`, as (unescaped text, byte span).
fn xml_text(text: &str, a: usize, b: usize) -> Option<(String, Span)> {
    let raw = &text[a..b];
    let lead = raw.len() - raw.trim_start().len();
    let t = raw.trim();
    (!t.is_empty()).then(|| (unescape_xml(t), (a + lead, a + lead + t.len())))
}

fn add_text(f: &mut XFrame, piece: (String, Span)) {
    match &mut f.text {
        Some((t, span)) => {
            t.push(' ');
            t.push_str(&piece.0);
            span.1 = piece.1 .1;
        }
        None => f.text = Some(piece),
    }
}

/// Start-tag attributes of `inner` (the text between `<name` and `>`), at byte `base`.
fn xml_attrs(text: &str, mut i: usize, end: usize) -> Option<Vec<Entry>> {
    let b = text.as_bytes();
    let mut out = Vec::new();
    loop {
        while i < end && b[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= end || b[i] == b'/' {
            return Some(out);
        }
        let ns = i;
        while i < end && !b[i].is_ascii_whitespace() && b[i] != b'=' && b[i] != b'/' {
            i += 1;
        }
        let name = &text[ns..i];
        while i < end && b[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= end || b[i] != b'=' {
            // An attribute without a value (HTML style): not XML.
            return None;
        }
        i += 1;
        while i < end && b[i].is_ascii_whitespace() {
            i += 1;
        }
        let q = *b.get(i)?;
        if q != b'"' && q != b'\'' {
            return None;
        }
        let vs = i + 1;
        let ve = vs + text[vs..end].find(q as char)?;
        i = ve + 1;
        out.push(Entry {
            key: name.to_string(),
            kind: EntryKind::Attr,
            key_span: Some((ns, ns + name.len())),
            node: Node::leaf(Scalar::Str(unescape_xml(&text[vs..ve])), (vs, ve)),
        });
    }
}

/// End of the markup that starts at `lt`, past `close`.
fn find_after(text: &str, from: usize, close: &str) -> Option<usize> {
    text[from..].find(close).map(|n| from + n + close.len())
}

/// The end of a start tag at `lt`: its `>`, skipping quoted attribute values.
fn tag_end(text: &str, lt: usize) -> Option<usize> {
    let b = text.as_bytes();
    let mut i = lt + 1;
    let mut quote: Option<u8> = None;
    while i < b.len() {
        match (quote, b[i]) {
            (None, b'"' | b'\'') => quote = Some(b[i]),
            (Some(q), c) if c == q => quote = None,
            (None, b'>') => return Some(i),
            _ => {}
        }
        i += 1;
    }
    None
}

fn parse_xml(text: &str) -> Option<Doc> {
    let b = text.as_bytes();
    let mut i = 0usize;
    let mut stack: Vec<XFrame> = Vec::new();
    let mut root: Option<(String, Span, Node)> = None;
    let mut nodes = 0usize;
    // While > 0: inside an element that is cut; counts its open descendants.
    let mut skipping = 0usize;
    let mut skipped = 0usize;
    while i < b.len() {
        let Some(rel) = text[i..].find('<') else {
            if !text[i..].trim().is_empty() && stack.is_empty() {
                return None;
            }
            break;
        };
        let lt = i + rel;
        if lt > i && skipping == 0 {
            match stack.last_mut() {
                Some(f) => {
                    if let Some(piece) = xml_text(text, i, lt) {
                        add_text(f, piece);
                    }
                }
                None if !text[i..lt].trim_start_matches('\u{feff}').trim().is_empty() => {
                    return None
                }
                None => {}
            }
        }
        let rest = &text[lt..];
        if rest.starts_with("<!--") {
            i = find_after(text, lt + 4, "-->")?;
            continue;
        }
        if rest.starts_with("<![CDATA[") {
            let end = lt + 9 + text[lt + 9..].find("]]>")?;
            if skipping == 0 {
                if let Some(f) = stack.last_mut() {
                    let raw = &text[lt + 9..end];
                    if !raw.trim().is_empty() {
                        add_text(f, (raw.to_string(), (lt + 9, end)));
                    }
                }
            }
            i = end + 3;
            continue;
        }
        if rest.starts_with("<?") {
            i = find_after(text, lt + 2, "?>")?;
            continue;
        }
        if rest.starts_with("<!") {
            // DOCTYPE, with an internal subset when it has one.
            let gt = tag_end(text, lt)?;
            i = match text[lt..gt].find('[') {
                Some(_) => find_after(text, lt, "]>").unwrap_or(gt + 1),
                None => gt + 1,
            };
            continue;
        }
        let gt = tag_end(text, lt)?;
        if let Some(name) = rest.strip_prefix("</") {
            let name = name[..gt - lt - 2].trim();
            if skipping > 0 {
                skipping -= 1;
                i = gt + 1;
                continue;
            }
            let f = stack.pop()?;
            if f.tag != name {
                return None;
            }
            let built = xml_node(f, gt + 1);
            match stack.last_mut() {
                Some(parent) => parent.children.push(built),
                None => root = Some(built),
            }
            i = gt + 1;
            continue;
        }
        let self_closing = b[gt - 1] == b'/';
        let ns = lt + 1;
        let mut ne = ns;
        while ne < gt && !b[ne].is_ascii_whitespace() && b[ne] != b'/' && b[ne] != b'>' {
            ne += 1;
        }
        let tag = &text[ns..ne];
        if tag.is_empty() || !tag.starts_with(|c: char| c.is_alphabetic() || c == '_') {
            return None;
        }
        if skipping > 0 {
            skipped += 1;
            if !self_closing {
                skipping += 1;
            }
            i = gt + 1;
            continue;
        }
        if root.is_some() {
            // A second root element: not one XML document.
            return None;
        }
        if !stack.is_empty() && (stack.len() >= MAX_DEPTH || nodes >= MAX_NODES) {
            skipped += 1;
            if !self_closing {
                skipping = 1;
            }
            if let Some(f) = stack.last_mut() {
                f.cut += 1;
            }
            i = gt + 1;
            continue;
        }
        nodes += 1;
        let attrs = xml_attrs(text, ne, if self_closing { gt - 1 } else { gt })?;
        nodes += attrs.len();
        let frame = XFrame {
            tag: tag.to_string(),
            tag_span: (ns, ne),
            start: lt,
            attrs,
            children: Vec::new(),
            text: None,
            cut: 0,
        };
        if self_closing {
            let built = xml_node(frame, gt + 1);
            match stack.last_mut() {
                Some(parent) => parent.children.push(built),
                None => root = Some(built),
            }
        } else {
            stack.push(frame);
        }
        i = gt + 1;
    }
    if !stack.is_empty() {
        return None;
    }
    let (tag, tag_span, node) = root?;
    if skipped > 0 {
        debug!(skipped, "XML elements past the depth or node limit skipped");
    }
    let span = node.span;
    Some(Doc::new(
        Format::Xml,
        Node {
            kind: Kind::Map(vec![Entry {
                key: tag,
                kind: EntryKind::Field,
                key_span: Some(tag_span),
                node,
            }]),
            span,
            cut: 0,
        },
        Vec::new(),
    ))
}

// ---------------------------------------------------------------------------------------
// Walking the tree into objects
// ---------------------------------------------------------------------------------------

struct Val<'d> {
    s: &'d Scalar,
    span: Span,
    ptr: String,
}

enum PVal<'d> {
    One(Val<'d>),
    Many(Vec<Val<'d>>),
}

impl<'d> PVal<'d> {
    fn vals(&self) -> &[Val<'d>] {
        match self {
            PVal::One(v) => std::slice::from_ref(v),
            PVal::Many(vs) => vs,
        }
    }
}

struct Obj<'d> {
    ty: String,
    /// The key the type comes from (`employees`), for the schema's description.
    key: String,
    ptr: String,
    span: Span,
    /// The map key that names it in a collection (`api` under `services`).
    hint: Option<(String, Option<Span>)>,
    /// The span of the key that holds it, an anchor when nothing names it.
    key_span: Option<Span>,
    props: Vec<(String, PVal<'d>)>,
    /// Parent object, relation type, cardinality.
    parent: Option<(usize, String, &'static str)>,
}

struct Walk<'d> {
    fmt: Format,
    objs: Vec<Obj<'d>>,
    /// Pointer -> nodes cut below it.
    cuts: BTreeMap<String, usize>,
    /// Pointer pattern -> values left out (arrays nested in arrays, loose top-level values).
    lost: BTreeMap<String, usize>,
}

/// JSON Pointer escaping: `~` -> `~0`, `/` -> `~1`.
fn esc(key: &str) -> String {
    if key.contains(['~', '/']) {
        key.replace('~', "~0").replace('/', "~1")
    } else {
        key.to_string()
    }
}

/// `/a/0/b/12` -> `/a/*/b/*`; `employee[2]` -> `employee[*]`.
fn pattern(ptr: &str) -> String {
    let segs: Vec<String> = ptr
        .split('/')
        .map(|s| {
            if !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit()) {
                "*".to_string()
            } else if let Some(open) = s.find('[').filter(|_| s.ends_with(']')) {
                format!("{}[*]", &s[..open])
            } else {
                s.to_string()
            }
        })
        .collect();
    let p = segs.join("/");
    if p.is_empty() {
        "/".to_string()
    } else {
        p
    }
}

/// The local name of an XML tag (`ns:employee` -> `employee`).
fn local(key: &str) -> &str {
    key.rsplit(':').next().unwrap_or(key)
}

/// `employees` -> `Employee`.
fn type_of(key: &str) -> String {
    oa_names::table_entity_type(local(key))
}

/// `dependsOn` / `depends-on` -> `depends_on`.
fn snake(key: &str) -> String {
    let mut out = String::with_capacity(key.len() + 4);
    let mut prev_lower = false;
    for c in local(key).chars() {
        if c.is_alphanumeric() {
            if c.is_uppercase() && prev_lower {
                out.push('_');
            }
            prev_lower = c.is_lowercase() || c.is_ascii_digit();
            out.extend(c.to_lowercase());
        } else {
            if !out.ends_with('_') {
                out.push('_');
            }
            prev_lower = false;
        }
    }
    out.trim_matches('_').to_string()
}

/// `employees` -> `HAS_EMPLOYEE`.
fn has_rel(key: &str) -> String {
    let s = snake(key);
    let mut parts: Vec<String> = s.split('_').map(str::to_string).collect();
    if let Some(last) = parts.last_mut() {
        *last = oa_names::singularize(last);
    }
    let core = parts.join("_").to_ascii_uppercase();
    if core.is_empty() {
        "HAS_PART".to_string()
    } else {
        format!("HAS_{core}")
    }
}

/// `manager` -> `MANAGER`, `managerId` -> `MANAGER`, `depends_on` -> `DEPENDS_ON`.
fn ref_rel(key: &str) -> String {
    let s = snake(key);
    let core = ["_ids", "_id", "_refs", "_ref"]
        .iter()
        .find_map(|suf| s.strip_suffix(suf))
        .unwrap_or(&s);
    if core.is_empty() || matches!(core, "id" | "ref" | "idref" | "refs" | "ids") {
        "REFERENCES".to_string()
    } else {
        core.to_ascii_uppercase()
    }
}

fn is_plural(key: &str) -> bool {
    let s = snake(key);
    let last = s.rsplit('_').next().unwrap_or(&s);
    !last.is_empty() && oa_names::singularize(last) != last
}

/// Keys that refer to another object by id (`manager_id`, `ref`, `idref`).
fn ref_like(key: &str) -> bool {
    let s = snake(key);
    s.ends_with("_id")
        || s.ends_with("_ids")
        || s.ends_with("_ref")
        || s.ends_with("_refs")
        || matches!(s.as_str(), "ref" | "idref" | "refs")
}

fn is_id_key(key: &str, ty: &str) -> bool {
    let c = compact(local(key));
    ID_KEYS.contains(&c.as_str()) || c == format!("{}id", compact(ty))
}

impl<'d> Walk<'d> {
    fn child_ptr(&self, base: &str, e: &Entry) -> String {
        match (self.fmt, e.kind) {
            (Format::Xml, EntryKind::Attr) => format!("{base}/@{}", e.key),
            (Format::Xml, EntryKind::Text) => format!("{base}/text()"),
            (Format::Xml, EntryKind::Field) => format!("{base}/{}", e.key),
            _ => format!("{base}/{}", esc(&e.key)),
        }
    }

    /// The pointer of item `i` of the list under `key`: `/a/key/3` or `/a/key[4]`.
    fn item_ptr(&self, parent: &str, entry_ptr: &str, key: &str, i: usize) -> String {
        match self.fmt {
            Format::Xml => format!("{parent}/{key}[{}]", i + 1),
            _ => format!("{entry_ptr}/{i}"),
        }
    }

    fn mark_cut(&mut self, ptr: &str, node: &Node) {
        if node.cut > 0 {
            *self.cuts.entry(ptr.to_string()).or_default() += node.cut;
        }
    }

    /// Values under a node that is not read (an array inside an array).
    fn count_lost(&mut self, ptr: &str, node: &Node) {
        let mut n = 0usize;
        let mut todo: Vec<&Node> = vec![node];
        while let Some(x) = todo.pop() {
            n += x.cut;
            match &x.kind {
                Kind::Leaf(Scalar::Null) => {}
                Kind::Leaf(_) => n += 1,
                Kind::Seq(items) => todo.extend(items),
                Kind::Map(es) => todo.extend(es.iter().map(|e| &e.node)),
            }
        }
        if n > 0 {
            *self.lost.entry(pattern(ptr)).or_default() += n;
        }
    }

    /// A wrapper element or key holding only a list of one kind (`departments` around
    /// `department`): the list is read as if it sat on the parent.
    fn wrapped<'e>(&self, key: &str, entries: &'e [Entry]) -> Option<&'e Entry> {
        let [inner] = entries else { return None };
        if inner.kind != EntryKind::Field {
            return None;
        }
        let same =
            || oa_names::singularize(&snake(key)) == oa_names::singularize(&snake(&inner.key));
        match &inner.node.kind {
            Kind::Seq(items) if same() && items.iter().any(|n| matches!(n.kind, Kind::Map(_))) => {
                Some(inner)
            }
            Kind::Map(_) if same() => Some(inner),
            _ => None,
        }
    }

    /// A map of objects under a plural key (`services: {api: {...}, db: {...}}`).
    fn is_collection(&self, key: &str, entries: &[Entry]) -> bool {
        self.fmt != Format::Xml
            && !entries.is_empty()
            && is_plural(key)
            && entries
                .iter()
                .all(|e| e.kind == EntryKind::Field && matches!(e.node.kind, Kind::Map(_)))
    }

    #[allow(clippy::too_many_arguments)]
    fn object(
        &mut self,
        entries: &'d [Entry],
        node: &'d Node,
        key: &str,
        ptr: String,
        hint: Option<(String, Option<Span>)>,
        key_span: Option<Span>,
        parent: Option<(usize, String, &'static str)>,
    ) {
        self.mark_cut(&ptr, node);
        let idx = self.objs.len();
        self.objs.push(Obj {
            ty: type_of(key),
            key: key.to_string(),
            ptr: ptr.clone(),
            span: node.span,
            hint,
            key_span,
            props: Vec::new(),
            parent,
        });
        for e in entries {
            let p = self.child_ptr(&ptr, e);
            match &e.node.kind {
                Kind::Leaf(Scalar::Null) => {}
                Kind::Leaf(s) => self.objs[idx].props.push((
                    e.key.clone(),
                    PVal::One(Val {
                        s,
                        span: e.node.span,
                        ptr: p,
                    }),
                )),
                Kind::Map(inner) => {
                    self.mark_cut(&p, &e.node);
                    if let Some(w) = self.wrapped(&e.key, inner) {
                        let wp = self.child_ptr(&p, w);
                        match &w.node.kind {
                            Kind::Seq(items) => {
                                self.list(idx, &w.key, &p, &wp, w.key_span, items, &w.node)
                            }
                            Kind::Map(m) => self.object(
                                m,
                                &w.node,
                                &w.key,
                                wp,
                                None,
                                w.key_span,
                                Some((idx, has_rel(&w.key), "one_to_many")),
                            ),
                            Kind::Leaf(_) => {}
                        }
                    } else if self.is_collection(&e.key, inner) {
                        for ce in inner {
                            if let Kind::Map(m) = &ce.node.kind {
                                let cp = self.child_ptr(&p, ce);
                                self.object(
                                    m,
                                    &ce.node,
                                    &e.key,
                                    cp,
                                    Some((ce.key.clone(), ce.key_span)),
                                    ce.key_span,
                                    Some((idx, has_rel(&e.key), "one_to_many")),
                                );
                            }
                        }
                    } else {
                        self.object(
                            inner,
                            &e.node,
                            &e.key,
                            p,
                            None,
                            e.key_span,
                            Some((idx, has_rel(&e.key), "one_to_one")),
                        );
                    }
                }
                Kind::Seq(items) => self.list(idx, &e.key, &ptr, &p, e.key_span, items, &e.node),
            }
        }
    }

    /// The items of a list under `key` of object `owner`: objects become children,
    /// scalars one multi-valued property, nested lists are counted as left out.
    #[allow(clippy::too_many_arguments)]
    fn list(
        &mut self,
        owner: usize,
        key: &str,
        parent_ptr: &str,
        ptr: &str,
        key_span: Option<Span>,
        items: &'d [Node],
        node: &'d Node,
    ) {
        self.mark_cut(ptr, node);
        let mut vals = Vec::new();
        for (i, it) in items.iter().enumerate() {
            let ip = self.item_ptr(parent_ptr, ptr, key, i);
            match &it.kind {
                Kind::Leaf(Scalar::Null) => {}
                Kind::Leaf(s) => vals.push(Val {
                    s,
                    span: it.span,
                    ptr: ip,
                }),
                Kind::Map(m) => self.object(
                    m,
                    it,
                    key,
                    ip,
                    None,
                    key_span,
                    Some((owner, has_rel(key), "one_to_many")),
                ),
                Kind::Seq(_) => self.count_lost(&ip, it),
            }
        }
        if !vals.is_empty() {
            self.objs[owner]
                .props
                .push((key.to_string(), PVal::Many(vals)));
        }
    }

    /// Objects at the top of a document without a root object.
    fn top_list(&mut self, key: &str, ptr: &str, items: &'d [Node], node: &'d Node) {
        self.mark_cut(if ptr.is_empty() { "/" } else { ptr }, node);
        for (i, it) in items.iter().enumerate() {
            let ip = self.item_ptr("", ptr, key, i);
            match &it.kind {
                Kind::Map(m) => self.object(m, it, key, ip, None, None, None),
                Kind::Leaf(Scalar::Null) => {}
                _ => self.count_lost(&ip, it),
            }
        }
    }

    fn root(&mut self, doc: &'d Doc, stem: &str, file: &str) {
        let root = &doc.root;
        match &root.kind {
            Kind::Map(entries) => {
                if let [e] = &entries[..] {
                    let p = self.child_ptr("", e);
                    match &e.node.kind {
                        Kind::Map(m) if self.is_collection(&e.key, m) => {
                            self.mark_cut(&p, &e.node);
                            for ce in m {
                                if let Kind::Map(cm) = &ce.node.kind {
                                    let cp = self.child_ptr(&p, ce);
                                    self.object(
                                        cm,
                                        &ce.node,
                                        &e.key,
                                        cp,
                                        Some((ce.key.clone(), ce.key_span)),
                                        ce.key_span,
                                        None,
                                    );
                                }
                            }
                            return;
                        }
                        Kind::Map(m) => {
                            self.object(m, &e.node, &e.key, p, None, e.key_span, None);
                            return;
                        }
                        Kind::Seq(items)
                            if items.iter().any(|n| matches!(n.kind, Kind::Map(_))) =>
                        {
                            self.top_list(&e.key, &p, items, &e.node);
                            return;
                        }
                        _ => {}
                    }
                }
                self.object(
                    entries,
                    root,
                    stem,
                    String::new(),
                    Some((file.to_string(), None)),
                    None,
                    None,
                );
            }
            Kind::Seq(items) => self.top_list(stem, "", items, root),
            Kind::Leaf(_) => {}
        }
    }
}

// ---------------------------------------------------------------------------------------
// From objects to facts
// ---------------------------------------------------------------------------------------

/// Byte offsets the result uses, turned into char offsets and 0-based lines in one pass.
struct Positions {
    bytes: Vec<usize>,
    chars: Vec<usize>,
    lines: Vec<usize>,
}

impl Positions {
    fn new(text: &str, mut offsets: Vec<usize>) -> Self {
        offsets.sort_unstable();
        offsets.dedup();
        let mut chars = Vec::with_capacity(offsets.len());
        let mut lines = Vec::with_capacity(offsets.len());
        let mut k = 0usize;
        let mut line = 0usize;
        let mut n = 0usize;
        for (b, c) in text.char_indices() {
            while k < offsets.len() && offsets[k] <= b {
                chars.push(n);
                lines.push(line);
                k += 1;
            }
            if k == offsets.len() {
                break;
            }
            if c == '\n' {
                line += 1;
            }
            n += 1;
        }
        while k < offsets.len() {
            chars.push(n);
            lines.push(line);
            k += 1;
        }
        Positions {
            bytes: offsets,
            chars,
            lines,
        }
    }

    fn at(&self, b: usize) -> (usize, usize) {
        let i = self
            .bytes
            .binary_search(&b)
            .unwrap_or_else(|i| i.min(self.bytes.len().saturating_sub(1)));
        (
            self.chars.get(i).copied().unwrap_or(0),
            self.lines.get(i).copied().unwrap_or(0),
        )
    }
}

/// Where a fact comes from, in bytes, before char offsets are known.
#[derive(Clone, PartialEq, Eq, Hash)]
struct Src {
    span: Span,
    ptr: String,
}

struct EntityPlan {
    id: String,
    ty: String,
    props: BTreeMap<String, Value>,
    srcs: Vec<Src>,
}

struct RelPlan {
    ty: String,
    source: String,
    target: String,
    src: Src,
}

/// The type a property's values share: integer, number, boolean, date, datetime, string.
fn infer(vals: &[&Scalar], from_text: bool) -> Datatype {
    let (mut b, mut i, mut f, mut s) = (0usize, 0usize, 0usize, 0usize);
    for v in vals {
        match v {
            Scalar::Bool(_) => b += 1,
            Scalar::Int(_) => i += 1,
            Scalar::Num(_) => f += 1,
            Scalar::Str(_) => s += 1,
            Scalar::Null => {}
        }
    }
    let n = b + i + f + s;
    if n == 0 {
        return Datatype::String;
    }
    if s == 0 {
        return if b == n {
            Datatype::Boolean
        } else if i == n {
            Datatype::Integer
        } else if b == 0 {
            Datatype::Decimal
        } else {
            Datatype::String
        };
    }
    if s < n {
        return Datatype::String;
    }
    let sample: Vec<Option<String>> = vals
        .iter()
        .take(PROFILE_VALUES)
        .filter_map(|v| v.text())
        .map(|t| Some(t.trim().to_string()))
        .collect();
    let dt = profile::profile_column("", &sample, None).datatype;
    match dt {
        // Text formats (XML) carry numbers and booleans as text; typed formats quote
        // strings on purpose, so only dates are read from them.
        Datatype::Date | Datatype::DateTime => dt,
        _ if from_text => dt,
        _ => Datatype::String,
    }
}

fn json_value(s: &Scalar, dt: Datatype) -> Option<Value> {
    match (s, dt) {
        (Scalar::Null, _) => None,
        (Scalar::Bool(b), Datatype::Boolean) => Some(Value::Bool(*b)),
        (Scalar::Int(i), Datatype::Integer | Datatype::Decimal) => Some(Value::from(*i)),
        (Scalar::Num(n), Datatype::Decimal) => serde_json::Number::from_f64(*n).map(Value::Number),
        (Scalar::Str(t), dt) => typed(t.trim(), dt),
        (other, _) => other.text().map(Value::String),
    }
}

/// Reads one nested document. Returns the facts with their induced schema, and the
/// warnings about what was cut (these make the result partial).
fn induce_doc(doc: &Doc, text: &str, file: &str) -> (Prebuilt, Vec<String>) {
    let started = Instant::now();
    let base = super::table_induce::base_name(file);
    let stem = base.rsplit_once('.').map_or(base, |(s, _)| s);
    let stem = if stem.is_empty() { "document" } else { stem };
    let mut walk = Walk {
        fmt: doc.fmt,
        objs: Vec::new(),
        cuts: BTreeMap::new(),
        lost: BTreeMap::new(),
    };
    walk.root(doc, stem, if base.is_empty() { "document" } else { base });
    let from_text = doc.fmt == Format::Xml;
    let Walk {
        objs, cuts, lost, ..
    } = walk;

    // Names: a name-like key, else an id (`Order 7`), else the map key, else a number.
    let mut counters: HashMap<String, usize> = HashMap::new();
    let mut names: Vec<(String, Option<Src>, bool)> = Vec::with_capacity(objs.len());
    let mut name_prop: Vec<Option<usize>> = Vec::with_capacity(objs.len());
    for o in &objs {
        let mut chosen: Option<(usize, String)> = None;
        'wanted: for wanted in oa_names::ROW_NAME_COLUMNS.iter().chain(NAME_KEYS) {
            let w = compact(wanted);
            for (pi, (k, v)) in o.props.iter().enumerate() {
                if compact(local(k)) != w {
                    continue;
                }
                if let PVal::One(val) = v {
                    if let Some(t) = val.s.text() {
                        let t = t.trim();
                        if !t.is_empty() && t.chars().count() <= MAX_NAME_CHARS {
                            chosen = Some((pi, t.to_string()));
                            break 'wanted;
                        }
                    }
                }
            }
        }
        if let Some((pi, name)) = chosen {
            let PVal::One(val) = &o.props[pi].1 else {
                unreachable!()
            };
            names.push((
                name,
                Some(Src {
                    span: val.span,
                    ptr: o.ptr.clone(),
                }),
                true,
            ));
            name_prop.push(Some(pi));
            continue;
        }
        name_prop.push(None);
        let id = o.props.iter().find_map(|(k, v)| match v {
            PVal::One(val) if is_id_key(k, &o.ty) => val.s.text().map(|t| (t, val.span)),
            _ => None,
        });
        if let Some((t, span)) = id.filter(|(t, _)| !t.trim().is_empty()) {
            names.push((
                format!("{} {}", o.ty, t.trim()),
                Some(Src {
                    span,
                    ptr: o.ptr.clone(),
                }),
                false,
            ));
            continue;
        }
        if let Some((h, hs)) = &o.hint {
            names.push((
                h.clone(),
                hs.map(|span| Src {
                    span,
                    ptr: o.ptr.clone(),
                }),
                true,
            ));
            continue;
        }
        let n = counters.entry(o.ty.clone()).or_default();
        *n += 1;
        names.push((format!("{} {n}", o.ty), None, false));
    }

    // Property types per (entity type, key).
    let mut kinds: BTreeMap<(String, String), Vec<&Scalar>> = BTreeMap::new();
    let mut many: HashSet<(String, String)> = HashSet::new();
    for (oi, o) in objs.iter().enumerate() {
        for (pi, (k, v)) in o.props.iter().enumerate() {
            if name_prop[oi] == Some(pi) {
                continue;
            }
            let slot = kinds.entry((o.ty.clone(), k.clone())).or_default();
            if slot.len() < PROFILE_VALUES {
                slot.extend(v.vals().iter().map(|x| x.s));
            }
            if matches!(v, PVal::Many(_)) {
                many.insert((o.ty.clone(), k.clone()));
            }
        }
    }
    let mut dtypes: HashMap<(String, String), Datatype> = kinds
        .iter()
        .map(|(k, vals)| (k.clone(), infer(vals, from_text)))
        .collect();
    // A value the sample's type cannot hold makes the property a string.
    for (oi, o) in objs.iter().enumerate() {
        for (pi, (k, v)) in o.props.iter().enumerate() {
            if name_prop[oi] == Some(pi) {
                continue;
            }
            let key = (o.ty.clone(), k.clone());
            let dt = dtypes[&key];
            if dt != Datatype::String && v.vals().iter().any(|x| json_value(x.s, dt).is_none()) {
                dtypes.insert(key, Datatype::String);
            }
        }
    }

    // References: values equal to exactly one other object's name, map key or id.
    let mut index: HashMap<String, Vec<usize>> = HashMap::new();
    for (oi, o) in objs.iter().enumerate() {
        let mut keys: Vec<String> = Vec::new();
        if names[oi].2 {
            keys.push(profile::norm_key(&names[oi].0));
        }
        if let Some((h, _)) = &o.hint {
            keys.push(profile::norm_key(h));
        }
        for (k, v) in &o.props {
            if let PVal::One(val) = v {
                if is_id_key(k, &o.ty) {
                    if let Some(t) = val.s.text() {
                        keys.push(profile::norm_key(&t));
                    }
                }
            }
        }
        keys.sort();
        keys.dedup();
        for k in keys.into_iter().filter(|k| !k.is_empty()) {
            index.entry(k).or_default().push(oi);
        }
    }
    // (type, key) -> (values, resolved), and the candidate links.
    let mut coverage: HashMap<(String, String), (usize, usize)> = HashMap::new();
    let mut candidates: Vec<(usize, usize, String, Src)> = Vec::new();
    for (oi, o) in objs.iter().enumerate() {
        for (pi, (k, v)) in o.props.iter().enumerate() {
            if name_prop[oi] == Some(pi) || is_id_key(k, &o.ty) {
                continue;
            }
            let refy = ref_like(k);
            let cov = coverage.entry((o.ty.clone(), k.clone())).or_default();
            for val in v.vals() {
                let t = match val.s {
                    Scalar::Str(s) if s.chars().count() <= MAX_NAME_CHARS => s.clone(),
                    Scalar::Int(i) if refy => i.to_string(),
                    _ => continue,
                };
                cov.0 += 1;
                let hits: Vec<usize> = index
                    .get(&profile::norm_key(&t))
                    .map(|v| v.iter().copied().filter(|&t| t != oi).collect())
                    .unwrap_or_default();
                if let [target] = hits[..] {
                    cov.1 += 1;
                    candidates.push((
                        oi,
                        target,
                        k.clone(),
                        Src {
                            span: val.span,
                            ptr: val.ptr.clone(),
                        },
                    ));
                }
            }
        }
    }
    let ref_keys: HashSet<(String, String)> = coverage
        .into_iter()
        .filter(|(_, (n, hit))| *hit > 0 && hit * 2 >= *n)
        .map(|(k, _)| k)
        .collect();

    // Scalar arrays whose values repeat across objects become value entities.
    let obj_types: HashSet<String> = objs.iter().map(|o| o.ty.clone()).collect();
    let mut dims: BTreeMap<(String, String), (String, String)> = BTreeMap::new();
    for key in &many {
        if ref_keys.contains(key) || dtypes.get(key) != Some(&Datatype::String) {
            continue;
        }
        let mut holders = 0usize;
        let mut total = 0usize;
        let mut distinct: HashSet<String> = HashSet::new();
        let mut short = true;
        for o in objs.iter().filter(|o| o.ty == key.0) {
            let Some((_, v)) = o.props.iter().find(|(k, _)| *k == key.1) else {
                continue;
            };
            holders += 1;
            for x in v.vals() {
                let t = x.s.text().unwrap_or_default();
                short &= t.chars().count() <= MAX_VALUE_CHARS
                    && t.split_whitespace().count() <= MAX_VALUE_WORDS;
                total += 1;
                distinct.insert(profile::norm_key(&t));
            }
        }
        let ty = type_of(&key.1);
        if holders >= 2
            && short
            && distinct.len() < total
            && distinct.len() <= MAX_VALUE_DISTINCT
            && !obj_types.contains(&ty)
        {
            dims.insert(key.clone(), (ty, has_rel(&key.1)));
        }
    }

    // Entities.
    let mut plans: Vec<EntityPlan> = Vec::new();
    let mut by_id: HashMap<String, usize> = HashMap::new();
    let mut ent_of: Vec<String> = Vec::with_capacity(objs.len());
    let mut anchors: Vec<Src> = Vec::with_capacity(objs.len());
    let mut prop_keys: BTreeMap<String, BTreeMap<String, String>> = BTreeMap::new();
    for (oi, o) in objs.iter().enumerate() {
        let (name, name_src, _) = &names[oi];
        let anchor = name_src.clone().unwrap_or_else(|| {
            let first = o
                .props
                .iter()
                .find_map(|(_, v)| v.vals().first().map(|x| x.span));
            let span = first
                .or(o.key_span)
                .unwrap_or_else(|| first_line(text, o.span));
            Src {
                span,
                ptr: o.ptr.clone(),
            }
        });
        let mut props: BTreeMap<String, Value> = BTreeMap::new();
        props.insert("name".to_string(), Value::String(name.clone()));
        let mut srcs = vec![anchor.clone()];
        let keymap = prop_keys.entry(o.ty.clone()).or_default();
        for (pi, (k, v)) in o.props.iter().enumerate() {
            if name_prop[oi] == Some(pi) {
                continue;
            }
            let key = (o.ty.clone(), k.clone());
            let dt = dtypes[&key];
            let out_key = match keymap.get(k) {
                Some(p) => p.clone(),
                None => {
                    let base = prop_key(local(k), pi);
                    let mut p = base.clone();
                    let mut n = 2;
                    while p == "name" || keymap.values().any(|x| *x == p) {
                        p = format!("{base}_{n}");
                        n += 1;
                    }
                    keymap.insert(k.clone(), p.clone());
                    p
                }
            };
            let vals: Vec<Value> = v
                .vals()
                .iter()
                .filter_map(|x| json_value(x.s, dt))
                .collect();
            let value = if many.contains(&key) {
                Value::Array(vals)
            } else {
                match vals.into_iter().next() {
                    Some(v) => v,
                    None => continue,
                }
            };
            props.insert(out_key, value);
            for x in v.vals() {
                srcs.push(Src {
                    span: x.span,
                    ptr: x.ptr.clone(),
                });
            }
        }
        dedup(&mut srcs);
        let mut id = stable_entity_id(&o.ty, name);
        if let Some(&at) = by_id.get(&id) {
            let clash = props
                .iter()
                .any(|(k, v)| k != "name" && plans[at].props.get(k).is_some_and(|old| old != v));
            if clash {
                // Same name, different facts: two objects, told apart by their place.
                id = stable_entity_id(&o.ty, &format!("{name} {}", o.ptr));
            } else {
                let p = &mut plans[at];
                for (k, v) in props {
                    p.props.entry(k).or_insert(v);
                }
                for s in srcs {
                    if !p.srcs.contains(&s) {
                        p.srcs.push(s);
                    }
                }
                ent_of.push(id);
                anchors.push(anchor);
                continue;
            }
        }
        by_id.insert(id.clone(), plans.len());
        plans.push(EntityPlan {
            id: id.clone(),
            ty: o.ty.clone(),
            props,
            srcs,
        });
        ent_of.push(id);
        anchors.push(anchor);
    }

    // Relations: parent -> child, references, value entities.
    let mut rels: Vec<RelPlan> = Vec::new();
    let mut rel_types: Vec<(String, String, String, &'static str, String)> = Vec::new();
    let mut rel_seen: HashSet<(String, String, String)> = HashSet::new();
    let mut note_rel = |ty: &str, s: &str, t: &str, card: &'static str, desc: String| {
        if rel_seen.insert((ty.to_string(), s.to_string(), t.to_string())) {
            rel_types.push((ty.to_string(), s.to_string(), t.to_string(), card, desc));
        }
    };
    for (oi, o) in objs.iter().enumerate() {
        if let Some((pi, rel, card)) = &o.parent {
            let p = &objs[*pi];
            let (a, c) = (&anchors[*pi], &anchors[oi]);
            let span = if a.span.0 <= c.span.0 && c.span.1 - a.span.0 <= MAX_RELATION_QUOTE {
                (a.span.0, c.span.1)
            } else {
                c.span
            };
            rels.push(RelPlan {
                ty: rel.clone(),
                source: ent_of[*pi].clone(),
                target: ent_of[oi].clone(),
                src: Src {
                    span,
                    ptr: o.ptr.clone(),
                },
            });
            note_rel(
                rel,
                &p.ty,
                &o.ty,
                card,
                format!("`{}` objects inside {} objects", o.key, p.ty),
            );
        }
    }
    for (oi, target, k, src) in candidates {
        let o = &objs[oi];
        if !ref_keys.contains(&(o.ty.clone(), k.clone())) {
            continue;
        }
        let rel = ref_rel(&k);
        let a = &anchors[oi];
        let span = if a.span.0 <= src.span.0 && src.span.1 - a.span.0 <= MAX_RELATION_QUOTE {
            (a.span.0, src.span.1)
        } else {
            src.span
        };
        let card = if many.contains(&(o.ty.clone(), k.clone())) {
            "many_to_many"
        } else {
            "many_to_one"
        };
        note_rel(
            &rel,
            &o.ty,
            &objs[target].ty,
            card,
            format!("`{k}` of {} names another object", o.ty),
        );
        rels.push(RelPlan {
            ty: rel,
            source: ent_of[oi].clone(),
            target: ent_of[target].clone(),
            src: Src { span, ptr: src.ptr },
        });
    }
    let mut dim_types: Vec<(String, String)> = Vec::new();
    for (oi, o) in objs.iter().enumerate() {
        for (k, v) in &o.props {
            let Some((ty, rel)) = dims.get(&(o.ty.clone(), k.clone())) else {
                continue;
            };
            if !dim_types.iter().any(|(t, _)| t == ty) {
                dim_types.push((ty.clone(), k.clone()));
            }
            note_rel(
                rel,
                &o.ty,
                ty,
                "many_to_many",
                format!("Values of `{k}` of {}", o.ty),
            );
            for x in v.vals() {
                let Some(t) = x.s.text().map(|t| t.trim().to_string()) else {
                    continue;
                };
                let src = Src {
                    span: x.span,
                    ptr: x.ptr.clone(),
                };
                let id = stable_entity_id(ty, &t);
                // A value entity is quoted where it first appears; each `HAS_` relation
                // quotes its own occurrence, as table dimensions do.
                match by_id.get(&id) {
                    Some(_) => {}
                    None => {
                        by_id.insert(id.clone(), plans.len());
                        plans.push(EntityPlan {
                            id: id.clone(),
                            ty: ty.clone(),
                            props: BTreeMap::from([("name".to_string(), Value::String(t))]),
                            srcs: vec![src.clone()],
                        });
                    }
                }
                rels.push(RelPlan {
                    ty: rel.clone(),
                    source: ent_of[oi].clone(),
                    target: id,
                    src,
                });
            }
        }
    }

    // Char offsets and lines, in one pass over the text.
    let mut offsets: Vec<usize> = Vec::new();
    for p in &plans {
        for s in &p.srcs {
            offsets.extend([s.span.0, s.span.1]);
        }
    }
    for r in &rels {
        offsets.extend([r.src.span.0, r.src.span.1]);
    }
    let pos = Positions::new(text, offsets);
    let prov = |s: &Src| -> Provenance {
        let (cs, line) = pos.at(s.span.0);
        let (ce, _) = pos.at(s.span.1);
        let mut p = Provenance::empty(Modality::Text);
        p.char_start = Some(cs);
        p.char_end = Some(ce);
        p.evidence = Some(text.get(s.span.0..s.span.1).unwrap_or("").to_string());
        p.verified = Some(true);
        p.doc = DocLocator {
            line: Some(line as u32 + 1),
            pointer: Some(if s.ptr.is_empty() {
                "/".to_string()
            } else {
                s.ptr.clone()
            }),
            ..Default::default()
        };
        p
    };
    let entities: Vec<Entity> = plans
        .iter()
        .map(|p| Entity {
            typed_by_source: false,
            lineage: Default::default(),
            status: None,
            retracted_reason: None,
            id: p.id.clone(),
            entity_type: p.ty.clone(),
            properties: p.props.clone(),
            aliases: Vec::new(),
            provenance: p.srcs.iter().map(prov).collect(),
            confidence: Some(1.0),
        })
        .collect();
    let mut seen: HashSet<String> = HashSet::new();
    let mut relations: Vec<Relation> = Vec::new();
    for r in &rels {
        if r.source == r.target {
            continue;
        }
        let id = stable_relation_id(&r.ty, &r.source, &r.target);
        if !seen.insert(id.clone()) {
            continue;
        }
        relations.push(Relation {
            roles: Default::default(),
            lineage: Default::default(),
            status: None,
            retracted_reason: None,
            id,
            relation_type: r.ty.clone(),
            source_id: r.source.clone(),
            target_id: r.target.clone(),
            properties: BTreeMap::new(),
            provenance: vec![prov(&r.src)],
            confidence: Some(1.0),
        });
    }

    // Schema.
    let mut schema = OntologySchema::default();
    let mut typed_seen: HashSet<&str> = HashSet::new();
    for o in &objs {
        if !typed_seen.insert(o.ty.as_str()) {
            continue;
        }
        schema.entity_types.push(entity_def(
            &o.ty,
            format!(
                "An object under `{}` in {base}, induced without a model",
                o.key
            ),
        ));
    }
    for ((ty, k), dt) in &dtypes {
        let Some(out_key) = prop_keys.get(ty).and_then(|m| m.get(k)) else {
            continue;
        };
        let t = if many.contains(&(ty.clone(), k.clone())) {
            "array"
        } else {
            type_str(*dt)
        };
        if let Some(def) = schema.entity_types.iter_mut().find(|d| d.name == *ty) {
            def.properties
                .entry(out_key.clone())
                .or_insert_with(|| prop_def(t, false));
        }
    }
    for (ty, k) in &dim_types {
        if schema.entity_types.iter().any(|t| t.name == *ty) {
            continue;
        }
        let mut def = entity_def(ty, format!("A value of `{k}` in {base}"));
        def.keys = vec!["name".to_string()];
        schema.entity_types.push(def);
    }
    for (name, s, t, card, desc) in rel_types {
        schema
            .relation_types
            .push(relation_def(&name, &s, &t, card, desc));
    }

    let mut cut_total = 0usize;
    let mut warnings: Vec<String> = doc.repairs.clone();
    warnings.extend(doc.limits.iter().cloned());
    for (ptr, n) in &cuts {
        cut_total += n;
        let at = if ptr.is_empty() { "/" } else { ptr.as_str() };
        warnings.push(format!(
            "nested document: {n} node{} below {at} not read (deeper than {MAX_DEPTH} levels or past {MAX_NODES} nodes)",
            if *n == 1 { "" } else { "s" }
        ));
    }
    if !lost.is_empty() {
        let total: usize = lost.values().sum();
        let list: Vec<String> = lost.iter().map(|(p, n)| format!("{p} {n}")).collect();
        warnings.push(format!(
            "nested document: {total} value{} in arrays nested in arrays not read ({})",
            if total == 1 { "" } else { "s" },
            list.join(", ")
        ));
    }
    info!(
        format = doc.fmt.as_str(),
        objects = objs.len(),
        entity_types = schema.entity_types.len(),
        relation_types = schema.relation_types.len(),
        entities = entities.len(),
        relations = relations.len(),
        cut_nodes = cut_total,
        elapsed_ms = started.elapsed().as_millis() as u64,
        "nested document induced without a model"
    );
    (
        Prebuilt {
            passages: Vec::new(),
            source_kind: None,
            original: None,
            held: Vec::new(),
            entities,
            relations,
            schema: Some(schema),
            notes: Vec::new(),
            nested: true,
        },
        warnings,
    )
}

fn dedup(srcs: &mut Vec<Src>) {
    let mut seen: HashSet<Src> = HashSet::with_capacity(srcs.len());
    srcs.retain(|s| seen.insert(s.clone()));
}

/// The first line of a span, at most [`MAX_NAME_CHARS`] bytes (on a char boundary).
fn first_line(text: &str, span: Span) -> Span {
    let body = text.get(span.0..span.1).unwrap_or("");
    let lead = body.len() - body.trim_start().len();
    let start = span.0 + lead;
    let rest = &text[start..span.1.max(start)];
    let mut end = rest.find('\n').unwrap_or(rest.len()).min(MAX_NAME_CHARS);
    while !rest.is_char_boundary(end) {
        end -= 1;
    }
    (start, start + rest[..end].trim_end().len())
}

/// Reads `text` (of MIME type `mime`, from file `file`) as a nested document, for callers
/// outside the engine's parts (tests, tools). `None` when it is not one.
pub fn induce_text(text: &str, mime: &str, file: &str) -> Option<(Prebuilt, Vec<String>)> {
    let doc = parse_doc(text, mime)?;
    Some(induce_doc(&doc, text, file))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lenient_json_keeps_strings_and_last_keys() {
        // Many keys take the hash path; the last value of a repeated key wins.
        let mut body: Vec<String> = (0..20).map(|i| format!("\"k{i}\": {i}")).collect();
        body.push("\"k3\": \"// not a comment\"".to_string());
        let text = format!("/* lead */ {{{}}} // tail", body.join(", "));
        let read = read_json(&text, 0).ok().unwrap();
        assert_eq!(read.dups, 1);
        let Kind::Map(es) = &read.root.kind else {
            panic!()
        };
        assert_eq!(es.len(), 20);
        let k3 = es.iter().find(|e| e.key == "k3").unwrap();
        assert!(matches!(&k3.node.kind, Kind::Leaf(Scalar::Str(s)) if s == "// not a comment"));
        // A failure that is not at the end is no cut-off document.
        let broken = read_json("[{\"a\": 1}, {\"a\": x}, {\"a\": 3}]", 0)
            .err()
            .unwrap();
        assert!(broken.cut.is_none());
        // Cut inside a nested record: the unfinished record goes, the finished one stays.
        let cut = read_json("[{\"a\": 1}, {\"a\": {\"b\": 2, \"c", 0)
            .err()
            .unwrap();
        let cut = cut.cut.unwrap();
        assert_eq!(cut.cut, Some((1, 1)));
        assert!(matches!(&cut.root.kind, Kind::Seq(items) if items.len() == 1));
    }

    fn slice_ok(text: &str, p: &Provenance) {
        let s: String = text
            .chars()
            .skip(p.char_start.unwrap())
            .take(p.char_end.unwrap() - p.char_start.unwrap())
            .collect();
        assert_eq!(Some(s.as_str()), p.evidence.as_deref());
    }

    #[test]
    fn json_strings_with_escapes_keep_spans() {
        let text = r#"{"a": "x\"yé", "b": [1, 2.5, true, null], "c": "가나"}"#;
        let root = parse_json(text, 0).unwrap();
        let Kind::Map(es) = &root.kind else { panic!() };
        assert_eq!(es.len(), 3);
        let Kind::Leaf(Scalar::Str(s)) = &es[0].node.kind else {
            panic!()
        };
        assert_eq!(s, "x\"yé");
        assert_eq!(&text[es[2].node.span.0..es[2].node.span.1], "가나");
    }

    #[test]
    fn deep_json_is_cut_not_overflowed() {
        let depth = 10_000;
        let text = format!("{}1{}", "[".repeat(depth), "]".repeat(depth));
        let root = parse_json(&text, 0).unwrap();
        let mut n = &root;
        let mut d = 0;
        while let Kind::Seq(items) = &n.kind {
            if items.is_empty() {
                assert!(n.cut > 0);
                break;
            }
            n = &items[0];
            d += 1;
        }
        assert!(d <= MAX_DEPTH);
    }

    #[test]
    fn xml_paths_and_entities() {
        let text = "<a x=\"1 &amp; 2\"><b><c>v1</c></b><b><c>v2</c></b></a>";
        let (p, w) = induce_text(text, "application/xml", "a.xml").unwrap();
        assert!(w.is_empty());
        for e in &p.entities {
            for pr in &e.provenance {
                slice_ok(text, pr);
            }
        }
        let ptrs: Vec<String> = p
            .entities
            .iter()
            .flat_map(|e| e.provenance.iter().filter_map(|p| p.doc.pointer.clone()))
            .collect();
        assert!(ptrs.contains(&"/a/b[2]/c".to_string()), "{ptrs:?}");
        assert!(ptrs.contains(&"/a/@x".to_string()), "{ptrs:?}");
    }

    #[test]
    fn yaml_merge_keys_and_block_scalars_stay_grounded() {
        let text = "base: &b\n  image: alpine\n  restart: always\nservices:\n  api:\n    <<: *b\n    note: |\n      first line\n      second line\n    image: acme/api\n";
        let (p, w) = induce_text(text, "application/yaml", "c.yaml").unwrap();
        assert!(w.is_empty(), "{w:?}");
        let api = p
            .entities
            .iter()
            .find(|e| e.properties.get("name") == Some(&Value::String("api".into())))
            .unwrap();
        assert_eq!(api.properties["image"], "acme/api");
        assert_eq!(api.properties["restart"], "always");
        for e in &p.entities {
            for pr in &e.provenance {
                slice_ok(text, pr);
            }
        }
        let note = api
            .provenance
            .iter()
            .find(|p| p.doc.pointer.as_deref() == Some("/services/api/note"))
            .unwrap();
        assert_eq!(note.evidence.as_deref(), Some("first line"));
    }

    #[test]
    fn positions_map_bytes_to_chars_and_lines() {
        let text = "가\nb가c";
        let pos = Positions::new(text, vec![0, 3, 4, 5, 8, 9]);
        assert_eq!(pos.at(0), (0, 0));
        assert_eq!(pos.at(4), (2, 1));
        assert_eq!(pos.at(8), (4, 1));
        assert_eq!(pos.at(9), (5, 1));
    }

    #[test]
    fn names_and_relations() {
        assert_eq!(has_rel("employees"), "HAS_EMPLOYEE");
        assert_eq!(ref_rel("managerId"), "MANAGER");
        assert_eq!(ref_rel("depends_on"), "DEPENDS_ON");
        assert_eq!(type_of("departments"), "Department");
        assert_eq!(pattern("/a/0/b/12"), "/a/*/b/*");
        assert_eq!(pattern("/a/b[2]/c"), "/a/b[*]/c");
    }
}
