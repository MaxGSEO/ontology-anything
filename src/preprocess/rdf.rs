//! RDF data files read as an ontology without a model: Turtle, TriG, N-Triples, N-Quads,
//! JSON-LD and RDF/XML (Wikidata and DBpedia dumps, schema.org JSON-LD from web pages,
//! Protégé exports, and this engine's own `-f turtle` and `-f json_ld` output).
//!
//! The triples are already the facts, so none is sent to a model:
//! * an IRI (or blank node) with an `rdf:type` is an entity of that class, named by its
//!   `rdfs:label`, `skos:prefLabel`, `foaf:name` or `schema:name` (other labels become
//!   aliases) and keeping its IRI as the `iri` property;
//! * a literal value is a property, typed by its XSD datatype;
//! * an IRI value is a relation named after the predicate (`foaf:knows` → `KNOWS`); a
//!   target with no type of its own becomes a `Resource` entity, so no relation is cut,
//!   and `meta.warnings` says how many;
//! * classes, properties and shapes in the same file (`owl:Class`, `sh:NodeShape`...) are
//!   the schema ([`crate::schema::turtle::schema_from_triples`]), not facts.
//!
//! Every fact cites where it is written: its line (Turtle, TriG, N-Triples, N-Quads), the
//! JSON Pointer of its node object (JSON-LD) or its element path (RDF/XML), and its named
//! graph as `section` (N-Quads, TriG). A statement that cannot be read is skipped and named
//! by its line in `meta.warnings`; N-Triples and N-Quads are read line by line, without
//! copying the file.

use std::collections::{BTreeMap, HashMap, HashSet};

use serde_json::Value;
use tracing::{debug, info, warn};

use crate::error::{EngineError, Result};
use crate::ir::{
    is_stable_id, stable_entity_id, stable_relation_id, DocLocator, Entity, Modality, Provenance,
    Relation,
};
use crate::preprocess::{LocatedInput, Prebuilt, PreprocessedInput};
use crate::schema::turtle::{
    local_name, upper_snake, xsd_type, Index, LocatedTriples, Term, Triple, OWL, RDF, RDFS, SH,
    SKOS, XSD,
};
use crate::schema::{EntityTypeDef, IriSource, OntologySchema, PropertyDef, RelationTypeDef};

const FOAF: &str = "http://xmlns.com/foaf/0.1/";
/// This engine's own vocabulary, in its Turtle and JSON-LD output.
const OA_VOCAB: &str = "urn:ontology-anything:vocab:";
const OA_ENTITY: &str = "urn:ontology-anything:entity:";
/// What this engine writes about a fact rather than the fact itself (lineage, quotes,
/// locators): left out when its output is read back.
const OA_LINEAGE: &[&str] = &[
    "confidence",
    "evidence",
    "locator",
    "source_blake3",
    "strategy",
    "model",
    "accepted_by",
    "entity_id",
    "lineage",
    "provenance",
    "relation_type",
    "schema",
];
/// Most warnings named one by one; the rest are counted.
const MAX_LISTED_ERRORS: usize = 20;
/// Locations kept per entity (the triples about it can be many).
const MAX_ENTITY_LOCATIONS: usize = 4;

/// An RDF serialization.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Syntax {
    Turtle,
    TriG,
    NTriples,
    NQuads,
    JsonLd,
    RdfXml,
}

impl Syntax {
    pub fn name(self) -> &'static str {
        match self {
            Syntax::Turtle => "Turtle",
            Syntax::TriG => "TriG",
            Syntax::NTriples => "N-Triples",
            Syntax::NQuads => "N-Quads",
            Syntax::JsonLd => "JSON-LD",
            Syntax::RdfXml => "RDF/XML",
        }
    }

    pub fn mime(self) -> &'static str {
        match self {
            Syntax::Turtle => "text/turtle",
            Syntax::TriG => "application/trig",
            Syntax::NTriples => "application/n-triples",
            Syntax::NQuads => "application/n-quads",
            Syntax::JsonLd => "application/ld+json",
            Syntax::RdfXml => "application/rdf+xml",
        }
    }

    fn from_mime(mime: &str) -> Option<Self> {
        Some(match mime {
            "text/turtle" | "application/x-turtle" => Syntax::Turtle,
            "application/trig" => Syntax::TriG,
            "application/n-triples" => Syntax::NTriples,
            "application/n-quads" => Syntax::NQuads,
            "application/ld+json" => Syntax::JsonLd,
            "application/rdf+xml" => Syntax::RdfXml,
            _ => None?,
        })
    }
}

fn base_mime(m: &str) -> String {
    m.split(';')
        .next()
        .unwrap_or("")
        .trim()
        .to_ascii_lowercase()
}

/// The text of `data` without a byte order mark, when it is UTF-8 (RDF always is).
fn utf8(data: &[u8]) -> Option<&str> {
    std::str::from_utf8(data.strip_prefix(b"\xEF\xBB\xBF").unwrap_or(data)).ok()
}

/// The RDF syntax `text` is written in, from its declared type (`claimed`, as the file
/// extension or upload gave it) and its content: `@prefix` / `PREFIX` lines, an
/// `<iri> <iri> ... .` line, a JSON object with `@context` or `@graph`, an `rdf:RDF`
/// root. Only plain text, JSON, XML and the RDF types are looked at, so other formats
/// (RSS, GeoJSON, notebooks) keep their own readers.
pub fn sniff(text: &str, claimed: Option<&str>, detected: &str) -> Option<Syntax> {
    let claimed = claimed.map(base_mime).unwrap_or_default();
    let declared = Syntax::from_mime(&claimed);
    let detected = base_mime(detected);
    if declared.is_none()
        && !matches!(
            detected.as_str(),
            "text/plain" | "application/json" | "application/xml" | "text/xml"
        )
    {
        return None;
    }
    let body = text.trim_start_matches('\u{feff}').trim_start();
    let head = &body[..floor_boundary(body, 64 * 1024)];
    let jsonish = detected == "application/json" || detected == "text/plain";
    let xmlish = detected.contains("xml") || detected == "text/plain";
    let found = if body.starts_with('{') || body.starts_with('[') {
        (declared == Some(Syntax::JsonLd)
            || (jsonish && (head.contains("\"@context\"") || head.contains("\"@graph\""))))
        .then_some(Syntax::JsonLd)
    } else if body.starts_with("<?xml") || body.starts_with("<!") || is_rdf_xml_root(body) {
        (declared == Some(Syntax::RdfXml) || (xmlish && is_rdf_xml(head))).then_some(Syntax::RdfXml)
    } else if crate::schema::turtle::looks_like_turtle(head) {
        Some(if declared == Some(Syntax::TriG) {
            Syntax::TriG
        } else {
            Syntax::Turtle
        })
    } else {
        match first_statement(head).map(parse_nt_line) {
            Some(Ok(Some(q))) if q.3.is_some() => Some(Syntax::NQuads),
            Some(Ok(Some(_))) => Some(match declared {
                Some(s @ (Syntax::Turtle | Syntax::TriG | Syntax::NQuads)) => s,
                _ => Syntax::NTriples,
            }),
            _ => None,
        }
    };
    // A declared RDF type with content none of the checks above knows (Turtle without
    // prefixes, a broken first line) is still read as that type.
    let found = found.or(declared);
    debug!(claimed = %claimed, detected = %detected, syntax = ?found.map(Syntax::name), "rdf sniff");
    found
}

/// The RDF syntax a declared type (file extension or upload type) names.
pub fn declared(claimed: Option<&str>) -> Option<Syntax> {
    Syntax::from_mime(&base_mime(claimed?))
}

/// [`sniff`] for bytes.
pub fn sniff_bytes(data: &[u8], claimed: Option<&str>, detected: &str) -> Option<Syntax> {
    let head = &data[..data.len().min(64 * 1024)];
    // A cut in the middle of a character is fine for a sniff: drop the partial tail.
    let text = match std::str::from_utf8(head) {
        Ok(t) => t,
        Err(e) if e.error_len().is_none() => std::str::from_utf8(&head[..e.valid_up_to()]).ok()?,
        Err(_) => return None,
    };
    sniff(text, claimed, detected)
}

fn floor_boundary(s: &str, at: usize) -> usize {
    let mut i = at.min(s.len());
    while !s.is_char_boundary(i) {
        i -= 1;
    }
    i
}

fn is_rdf_xml_root(body: &str) -> bool {
    body.starts_with("<rdf:RDF") || body.starts_with("<RDF")
}

fn is_rdf_xml(head: &str) -> bool {
    head.contains("<rdf:RDF")
        || (head.contains(RDF)
            && ["rdf:about", "rdf:Description", "rdf:resource"]
                .iter()
                .any(|k| head.contains(k)))
}

/// The first line that is not blank or a comment.
fn first_statement(text: &str) -> Option<&str> {
    text.lines()
        .map(str::trim)
        .find(|l| !l.is_empty() && !l.starts_with('#'))
}

/// One N-Triples or N-Quads line: subject, predicate, object and graph. `None` for a
/// blank or comment line.
#[allow(clippy::type_complexity)]
fn parse_nt_line(
    line: &str,
) -> std::result::Result<Option<(Term, String, Term, Option<Term>)>, String> {
    let mut c = Cur {
        s: line.trim(),
        i: 0,
    };
    if c.s.is_empty() || c.s.starts_with('#') {
        return Ok(None);
    }
    let subject = match c.term()? {
        t @ (Term::Iri(_) | Term::Blank(_)) => t,
        _ => return Err("a subject must be an IRI or a blank node".into()),
    };
    let predicate = match c.term()? {
        Term::Iri(p) => p,
        _ => return Err("a predicate must be an IRI".into()),
    };
    let object = c.term()?;
    c.ws();
    let graph = match c.peek() {
        Some('<') | Some('_') => match c.term()? {
            t @ (Term::Iri(_) | Term::Blank(_)) => Some(t),
            _ => return Err("a graph name must be an IRI or a blank node".into()),
        },
        _ => None,
    };
    c.ws();
    if c.peek() != Some('.') {
        return Err("expected '.' at the end of the statement".into());
    }
    c.i += 1;
    c.ws();
    if !(c.rest().is_empty() || c.rest().starts_with('#')) {
        return Err(format!("unexpected text after '.': {}", c.rest()));
    }
    Ok(Some((subject, predicate, object, graph)))
}

/// A cursor over one N-Triples line.
struct Cur<'a> {
    s: &'a str,
    i: usize,
}

impl<'a> Cur<'a> {
    fn rest(&self) -> &'a str {
        &self.s[self.i..]
    }

    fn peek(&self) -> Option<char> {
        self.rest().chars().next()
    }

    fn ws(&mut self) {
        let r = self.rest();
        self.i += r.len() - r.trim_start().len();
    }

    fn term(&mut self) -> std::result::Result<Term, String> {
        self.ws();
        match self.peek() {
            Some('<') => Ok(Term::Iri(self.iri()?)),
            Some('_') => {
                let r = self.rest();
                let Some(label) = r.strip_prefix("_:") else {
                    return Err(format!("expected a blank node, found {r}"));
                };
                let end = label
                    .find(|ch: char| ch.is_whitespace() || ch == '<' || ch == '"')
                    .unwrap_or(label.len());
                let mut label = &label[..end];
                // `_:b1.` ends the statement: the `.` is not part of the label.
                if label.ends_with('.') {
                    label = &label[..label.len() - 1];
                }
                if label.is_empty() {
                    return Err("empty blank node label".into());
                }
                self.i += 2 + label.len();
                Ok(Term::Blank(label.to_string()))
            }
            Some('"') => {
                self.i += 1;
                let value = self.string()?;
                let (mut lang, mut datatype) = (None, None);
                if self.rest().starts_with('@') {
                    self.i += 1;
                    let r = self.rest();
                    let end = r
                        .find(|ch: char| !(ch.is_ascii_alphanumeric() || ch == '-'))
                        .unwrap_or(r.len());
                    lang = Some(r[..end].to_string());
                    self.i += end;
                } else if self.rest().starts_with("^^") {
                    self.i += 2;
                    if self.peek() != Some('<') {
                        return Err("expected a datatype IRI after '^^'".into());
                    }
                    datatype = Some(self.iri()?);
                }
                Ok(Term::literal(value, datatype, lang))
            }
            Some(ch) => Err(format!("unexpected '{ch}'")),
            None => Err("the statement ends early".into()),
        }
    }

    fn iri(&mut self) -> std::result::Result<String, String> {
        let r = &self.rest()[1..];
        let Some(end) = r.find('>') else {
            return Err("unclosed IRI".into());
        };
        let raw = &r[..end];
        if raw.contains(char::is_whitespace) {
            return Err("an IRI cannot hold spaces".into());
        }
        self.i += end + 2;
        Ok(if raw.contains('\\') {
            unescape(raw)?
        } else {
            raw.to_string()
        })
    }

    /// A quoted string after its opening `"`, unescaped.
    fn string(&mut self) -> std::result::Result<String, String> {
        let r = self.rest();
        let mut escaped = false;
        let mut end = None;
        for (k, ch) in r.char_indices() {
            if escaped {
                escaped = false;
            } else if ch == '\\' {
                escaped = true;
            } else if ch == '"' {
                end = Some(k);
                break;
            }
        }
        let end = end.ok_or("unclosed string")?;
        let raw = &r[..end];
        self.i += end + 1;
        if raw.contains('\\') {
            unescape(raw)
        } else {
            Ok(raw.to_string())
        }
    }
}

/// N-Triples escapes: `\t \b \n \r \f \" \' \\`, `\uXXXX` and `\UXXXXXXXX`.
fn unescape(raw: &str) -> std::result::Result<String, String> {
    let mut out = String::with_capacity(raw.len());
    let mut it = raw.chars();
    while let Some(ch) = it.next() {
        if ch != '\\' {
            out.push(ch);
            continue;
        }
        match it.next() {
            Some('t') => out.push('\t'),
            Some('b') => out.push('\u{8}'),
            Some('n') => out.push('\n'),
            Some('r') => out.push('\r'),
            Some('f') => out.push('\u{c}'),
            Some(c @ ('"' | '\'' | '\\')) => out.push(c),
            Some(u @ ('u' | 'U')) => {
                let n = if u == 'u' { 4 } else { 8 };
                let hex: String = it.by_ref().take(n).collect();
                let c = u32::from_str_radix(&hex, 16)
                    .ok()
                    .filter(|_| hex.len() == n)
                    .and_then(char::from_u32)
                    .ok_or_else(|| format!("bad escape \\{u}{hex}"))?;
                out.push(c);
            }
            other => return Err(format!("bad escape \\{}", other.unwrap_or(' '))),
        }
    }
    Ok(out)
}

/// N-Triples or N-Quads read line by line: a broken line is skipped and noted.
fn parse_lines(text: &str) -> LocatedTriples {
    let mut out = LocatedTriples::default();
    for (n, line) in text.lines().enumerate() {
        let n = (n + 1) as u32;
        match parse_nt_line(line) {
            Ok(Some((s, p, o, g))) => {
                let graph = match g {
                    Some(Term::Iri(g)) => name_index(&mut out.names, g),
                    Some(Term::Blank(b)) => name_index(&mut out.names, format!("_:{b}")),
                    _ => 0,
                };
                out.triples.push((s, p, o));
                out.lines.push(n);
                out.pointers.push(0);
                out.graphs.push(graph);
            }
            Ok(None) => {}
            Err(e) => out.errors.push((n, format!("line {n}: {e}"))),
        }
    }
    out
}

/// 1 + the index of `name` in `names`, added when new. Graph names repeat on every line
/// of a quad file, so the last one is checked first.
fn name_index(names: &mut Vec<String>, name: String) -> u32 {
    if let Some(k) = names.iter().rposition(|n| *n == name) {
        return k as u32 + 1;
    }
    names.push(name);
    names.len() as u32
}

/// Parses `text` as `syntax`. A file that cannot be read at all (bad JSON, bad XML, no
/// readable statement) is an error; broken statements in a readable one are noted.
fn parse(text: &str, syntax: Syntax) -> Result<LocatedTriples> {
    let bad = |e: String| EngineError::UnprocessableEntity(format!("{}: {e}", syntax.name()));
    let lt = match syntax {
        Syntax::NTriples | Syntax::NQuads => parse_lines(text),
        Syntax::Turtle | Syntax::TriG => crate::schema::turtle::parse_located(text).map_err(bad)?,
        Syntax::JsonLd => {
            let v: Value = serde_json::from_str(text).map_err(|e| bad(e.to_string()))?;
            crate::schema::jsonld::parse_located(&v).map_err(bad)?
        }
        Syntax::RdfXml => crate::schema::rdfxml::parse_located(text).map_err(bad)?,
    };
    if lt.triples.is_empty() && !lt.errors.is_empty() {
        let shown: Vec<&str> = lt.errors.iter().take(3).map(|(_, e)| e.as_str()).collect();
        return Err(EngineError::UnprocessableEntity(format!(
            "{}: no statement could be read ({} broken: {})",
            syntax.name(),
            lt.errors.len(),
            shown.join("; ")
        )));
    }
    Ok(lt)
}

/// Reads an RDF data file into one part holding its facts and schema, or `None` when
/// `data` is not RDF. `claimed` is the declared type (extension or upload), `detected`
/// what the bytes look like, `file` the file name for every fact's locator.
pub fn preprocess_rdf(
    data: &[u8],
    claimed: Option<&str>,
    detected: &str,
    file: Option<&str>,
) -> Option<Result<Vec<LocatedInput>>> {
    let decoded;
    let text = match utf8(data) {
        Some(t) => t,
        // RDF is UTF-8; a file declared as RDF in another encoding (UTF-16 with a BOM)
        // is read when it decodes to RDF, and is an error otherwise.
        None => {
            let syntax = declared(claimed)?;
            decoded = super::text::decode_text(data, claimed);
            match decoded.as_deref() {
                Some(t) if !t.contains('\0') && sniff(t, claimed, detected).is_some() => t,
                _ => {
                    warn!(
                        file = file.unwrap_or(""),
                        syntax = syntax.name(),
                        "rdf data is not text"
                    );
                    return Some(Err(EngineError::UnprocessableEntity(format!(
                        "{}: the file is not UTF-8 text",
                        syntax.name()
                    ))));
                }
            }
        }
    };
    let syntax = sniff(text, claimed, detected)?;
    let started = std::time::Instant::now();
    info!(
        file = file.unwrap_or(""),
        syntax = syntax.name(),
        bytes = data.len(),
        "rdf data detected"
    );
    let lt = match parse(text, syntax) {
        Ok(lt) => lt,
        Err(e) => {
            warn!(file = file.unwrap_or(""), syntax = syntax.name(), error = %e, "rdf data unreadable");
            return Some(Err(e));
        }
    };
    let (triples, skipped) = (lt.triples.len(), lt.errors.len());
    let mut warnings: Vec<String> = Vec::new();
    for (line, e) in lt.errors.iter().take(MAX_LISTED_ERRORS) {
        debug!(line, error = %e, "rdf statement skipped");
        warnings.push(format!("{}: statement skipped, {e}", syntax.name()));
    }
    if skipped > MAX_LISTED_ERRORS {
        warnings.push(format!(
            "{}: {} more unreadable statements skipped",
            syntax.name(),
            skipped - MAX_LISTED_ERRORS
        ));
    }
    for n in &lt.notes {
        info!(file = file.unwrap_or(""), note = %n, "rdf data entity left unread");
        warnings.push(format!("{}: {n}", syntax.name()));
    }
    let prebuilt = build(lt, syntax, file);
    info!(
        file = file.unwrap_or(""),
        syntax = syntax.name(),
        triples,
        skipped,
        entities = prebuilt.entities.len(),
        relations = prebuilt.relations.len(),
        ms = started.elapsed().as_millis() as u64,
        "rdf data read without a model"
    );
    let mut part = LocatedInput::new(
        PreprocessedInput {
            columns: None,
            table_name: None,
            modality: Modality::Text,
            detected_mime: syntax.mime().to_string(),
            duration_ms: None,
            chunks: Vec::new(),
        },
        None,
    );
    part.prebuilt = Some(prebuilt);
    part.warnings = warnings;
    Some(Ok(vec![part]))
}

/// True for types that describe the vocabulary itself (`owl:Class`, `rdf:Property`,
/// `sh:NodeShape`, `rdf:Statement`) or this engine's run node: their subjects are not
/// facts. `owl:NamedIndividual` and `owl:Thing` say only that the subject is one.
fn is_schema_type(iri: &str) -> bool {
    if iri == format!("{OA_VOCAB}ExtractionRun") {
        return true;
    }
    [RDF, RDFS, OWL, SH, XSD].iter().any(|ns| {
        iri.strip_prefix(ns)
            .is_some_and(|l| !matches!(l, "NamedIndividual" | "Thing" | "Resource"))
    })
}

/// Predicates that only a class or property has.
fn is_schema_predicate(p: &str) -> bool {
    p.starts_with(SH)
        || p.strip_prefix(RDFS)
            .is_some_and(|l| matches!(l, "subClassOf" | "subPropertyOf" | "domain" | "range"))
        || p.strip_prefix(OWL).is_some_and(|l| {
            matches!(
                l,
                "equivalentClass"
                    | "equivalentProperty"
                    | "inverseOf"
                    | "disjointWith"
                    | "onProperty"
                    | "propertyChainAxiom"
                    | "unionOf"
                    | "intersectionOf"
                    | "oneOf"
                    | "hasKey"
            )
        })
}

/// Name predicates, best first.
fn label_rank(p: &str) -> Option<u8> {
    if p == format!("{RDFS}label") {
        Some(0)
    } else if p == format!("{SKOS}prefLabel") {
        Some(1)
    } else if p == format!("{FOAF}name")
        || p == "https://schema.org/name"
        || p == "http://schema.org/name"
    {
        Some(2)
    } else {
        None
    }
}

/// Engine lineage written on facts (`oa:confidence`), left out when reading it back.
fn is_lineage(p: &str) -> bool {
    p.strip_prefix(OA_VOCAB)
        .is_some_and(|l| OA_LINEAGE.contains(&l))
}

/// A literal as a JSON value of its XSD type.
fn literal_value(value: &str, datatype: Option<&str>) -> Value {
    match datatype.and_then(xsd_type) {
        Some("integer") => value
            .trim()
            .parse::<i64>()
            .map(Value::from)
            .unwrap_or_else(|_| Value::from(value)),
        Some("number") => value
            .trim()
            .parse::<f64>()
            .ok()
            .and_then(serde_json::Number::from_f64)
            .map(Value::Number)
            .unwrap_or_else(|| Value::from(value)),
        Some("boolean") => match value.trim() {
            "true" | "1" => Value::Bool(true),
            "false" | "0" => Value::Bool(false),
            _ => Value::from(value),
        },
        _ => Value::from(value),
    }
}

fn prop_type(v: &Value) -> &'static str {
    match v {
        Value::Bool(_) => "boolean",
        Value::Number(n) if n.is_i64() || n.is_u64() => "integer",
        Value::Number(_) => "number",
        Value::Array(a) => a.first().map(prop_type).unwrap_or("string"),
        _ => "string",
    }
}

/// A property key from a predicate IRI: its local name, `value` when it has none.
fn key_of(p: &str) -> String {
    let l = local_name(p);
    if l.is_empty() {
        "value".to_string()
    } else {
        l
    }
}

/// Adds `v` under `key`; a second value makes the property a list.
fn add_value(props: &mut BTreeMap<String, Value>, key: String, v: Value) {
    match props.get_mut(&key) {
        None => {
            props.insert(key, v);
        }
        Some(Value::Array(a)) => {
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

/// Where triple `i` is written.
fn locator(lt: &LocatedTriples, i: usize, file: Option<&str>) -> DocLocator {
    let name = |k: u32| (k > 0).then(|| lt.names[k as usize - 1].clone());
    DocLocator {
        line: Some(lt.lines[i]).filter(|l| *l > 0),
        pointer: name(lt.pointers[i]),
        section: name(lt.graphs[i]),
        file: file.map(str::to_string),
        ..DocLocator::default()
    }
}

fn provenance(doc: DocLocator) -> Provenance {
    let mut p = Provenance::empty(Modality::Text);
    p.verified = Some(true);
    p.set_doc(doc);
    p
}

/// An entity for subject `s`, keeping its IRI; this engine's own entity IRIs keep their id.
fn make_entity(s: &Term, ty: String, doc: DocLocator, file: Option<&str>) -> Entity {
    let identity = match s {
        Term::Iri(i) => i.clone(),
        Term::Blank(b) => format!("_:{b}\u{0}{}", file.unwrap_or("")),
        Term::Literal { value, .. } => value.clone(),
    };
    let id = match s {
        Term::Iri(i) => i
            .strip_prefix(OA_ENTITY)
            .filter(|l| is_stable_id(l))
            .map(str::to_string)
            .unwrap_or_else(|| stable_entity_id(&ty, &identity)),
        _ => stable_entity_id(&ty, &identity),
    };
    let mut properties = BTreeMap::new();
    if let Term::Iri(i) = s {
        properties.insert("iri".to_string(), Value::from(i.clone()));
    }
    Entity {
        typed_by_source: false,
        id,
        entity_type: ty,
        properties,
        aliases: Vec::new(),
        provenance: vec![provenance(doc)],
        confidence: Some(1.0),
        lineage: None,
        status: None,
        retracted_reason: None,
    }
}

/// Turns located triples into entities, relations and a schema.
fn build(lt: LocatedTriples, syntax: Syntax, file: Option<&str>) -> Prebuilt {
    let rdf_type = format!("{RDF}type");
    let rdf_first = format!("{RDF}first");
    let rdf_rest = format!("{RDF}rest");
    let rdf_nil = Term::Iri(format!("{RDF}nil"));
    let alias_pred = format!("{OA_VOCAB}alias");
    let triples = &lt.triples;
    let idx = Index::new(triples);
    // Each subject in file order, with its types.
    let mut order: Vec<&Term> = Vec::new();
    let mut types: HashMap<&Term, Vec<&str>> = HashMap::new();
    let mut seen: HashSet<&Term> = HashSet::new();
    for (s, p, o) in triples {
        if seen.insert(s) {
            order.push(s);
        }
        if *p == rdf_type {
            if let Term::Iri(c) = o {
                types.entry(s).or_default().push(c.as_str());
            }
        }
    }
    // Subjects that describe the vocabulary: the schema, not facts.
    let schema_subject: HashSet<&Term> = order
        .iter()
        .copied()
        .filter(|s| {
            types
                .get(s)
                .is_some_and(|ts| ts.iter().any(|t| is_schema_type(t)))
                || idx.about(s).any(|(_, p, _)| is_schema_predicate(p))
        })
        .collect();
    let schema = (!schema_subject.is_empty())
        .then(|| {
            let tbox: Vec<Triple> = triples
                .iter()
                .filter(|(s, ..)| schema_subject.contains(s) || matches!(s, Term::Blank(_)))
                .cloned()
                .collect();
            match crate::schema::turtle::schema_from_triples(tbox, syntax.name()) {
                Ok((s, w)) => {
                    for w in &w {
                        debug!(warning = %w, "rdf data schema rule not read");
                    }
                    Some(s)
                }
                Err(e) => {
                    warn!(error = %e, "rdf data: classes in the file not read as a schema");
                    None
                }
            }
        })
        .flatten();
    // Class and property IRIs to the names the schema gives them.
    let mut class_names: HashMap<String, String> = HashMap::new();
    let mut rel_names: HashMap<String, String> = HashMap::new();
    if let Some(s) = &schema {
        for e in &s.entity_types {
            for i in e.iri.iter().chain(e.same_as.iter()) {
                class_names
                    .entry(i.clone())
                    .or_insert_with(|| e.name.clone());
            }
        }
        for r in &s.relation_types {
            for i in r.iri.iter().chain(r.same_as.iter()) {
                rel_names.entry(i.clone()).or_insert_with(|| r.name.clone());
            }
        }
    }
    let class_name = |iri: &str| -> String {
        if let Some(n) = class_names.get(iri) {
            return n.clone();
        }
        let l = local_name(iri);
        if l.is_empty() {
            "Resource".to_string()
        } else {
            l
        }
    };
    let data_types = |s: &Term| -> Vec<&str> {
        types
            .get(s)
            .map(|ts| {
                ts.iter()
                    .copied()
                    .filter(|t| !t.starts_with(OWL) && !t.starts_with(RDFS) && !t.starts_with(RDF))
                    .collect()
            })
            .unwrap_or_default()
    };
    // A fact subject: an IRI (typed or not) or a typed blank node, saying something
    // besides its types.
    let is_fact_subject = |s: &Term| -> bool {
        if schema_subject.contains(s) {
            return false;
        }
        match s {
            Term::Iri(_) => true,
            Term::Blank(_) => !data_types(s).is_empty(),
            Term::Literal { .. } => false,
        }
    };
    let mut entities: Vec<Entity> = Vec::new();
    let mut ids: HashMap<&Term, usize> = HashMap::new();
    let add_entity = |entities: &mut Vec<Entity>, s: &Term, ty: String, at: usize| -> usize {
        entities.push(make_entity(s, ty, locator(&lt, at, file), file));
        entities.len() - 1
    };
    let first_index: HashMap<&Term, usize> = {
        let mut m = HashMap::new();
        for (i, (s, ..)) in triples.iter().enumerate() {
            m.entry(s).or_insert(i);
        }
        m
    };
    for s in order.iter().copied().filter(|s| is_fact_subject(s)) {
        let dt = data_types(s);
        // A subject whose only triples are lineage or its own type says nothing.
        if dt.is_empty()
            && !idx
                .about(s)
                .any(|(_, p, _)| *p != rdf_type && !is_lineage(p))
        {
            continue;
        }
        let ty = dt
            .first()
            .map(|c| class_name(c))
            .unwrap_or_else(|| "Resource".into());
        let k = add_entity(&mut entities, s, ty, first_index[s]);
        ids.insert(s, k);
    }
    // Relations and properties.
    let mut relations: Vec<Relation> = Vec::new();
    let mut rel_at: HashMap<String, usize> = HashMap::new();
    let mut resources = 0usize;
    let mut nested_skipped = 0usize;
    let mut names: HashMap<usize, (u8, bool, String)> = HashMap::new();
    let mut labels: HashMap<usize, Vec<String>> = HashMap::new();
    for i in 0..triples.len() {
        let (s, p, o) = &triples[i];
        let Some(&e) = ids.get(s) else { continue };
        if *p == rdf_type || is_lineage(p) {
            continue;
        }
        if entities[e].provenance.len() < MAX_ENTITY_LOCATIONS {
            let doc = locator(&lt, i, file);
            if !entities[e].provenance.iter().any(|q| q.doc == doc) {
                entities[e].provenance.push(provenance(doc));
            }
        }
        match o {
            Term::Literal {
                value,
                datatype,
                lang,
            } => {
                if let Some(rank) = label_rank(p) {
                    // Untagged or English text names the entity before other languages.
                    let en = lang
                        .as_deref()
                        .is_none_or(|l| l == "en" || l.starts_with("en-"));
                    labels.entry(e).or_default().push(value.clone());
                    let better = names
                        .get(&e)
                        .is_none_or(|(r, cur_en, _)| (rank, !en) < (*r, !*cur_en));
                    if better {
                        names.insert(e, (rank, en, value.clone()));
                    }
                } else if *p == alias_pred {
                    labels.entry(e).or_default().push(value.clone());
                } else {
                    add_value(
                        &mut entities[e].properties,
                        key_of(p),
                        literal_value(value, datatype.as_deref()),
                    );
                }
            }
            Term::Iri(_) | Term::Blank(_) => {
                // An RDF list: each item is a value or a target of the same predicate.
                let items: Vec<&Term> = if o == &rdf_nil {
                    Vec::new()
                } else if matches!(o, Term::Blank(_))
                    && idx.about(o).any(|(_, q, _)| *q == rdf_first)
                {
                    let mut items = Vec::new();
                    let mut cell = o;
                    let mut guard = 0;
                    while cell != &rdf_nil && guard < 100_000 {
                        guard += 1;
                        let Some((.., item)) = idx.about(cell).find(|(_, q, _)| *q == rdf_first)
                        else {
                            break;
                        };
                        items.push(item);
                        match idx.about(cell).find(|(_, q, _)| *q == rdf_rest) {
                            Some((.., next)) => cell = next,
                            None => break,
                        }
                    }
                    items
                } else {
                    vec![o]
                };
                for item in items {
                    match item {
                        Term::Literal {
                            value, datatype, ..
                        } => add_value(
                            &mut entities[e].properties,
                            key_of(p),
                            literal_value(value, datatype.as_deref()),
                        ),
                        Term::Blank(_)
                            if !ids.contains_key(item) && data_types(item).is_empty() =>
                        {
                            // A nested value with no type: its literals become properties
                            // of the subject (`address_city`).
                            let mut any = false;
                            for (_, q, v) in idx.about(item) {
                                if let Term::Literal {
                                    value, datatype, ..
                                } = v
                                {
                                    any = true;
                                    add_value(
                                        &mut entities[e].properties,
                                        format!("{}_{}", key_of(p), key_of(q)),
                                        literal_value(value, datatype.as_deref()),
                                    );
                                }
                            }
                            if !any {
                                nested_skipped += 1;
                            }
                        }
                        target => {
                            if schema_subject.contains(target) {
                                continue;
                            }
                            let t = match ids.get(target) {
                                Some(&t) => t,
                                None => {
                                    resources += 1;
                                    let k = add_entity(
                                        &mut entities,
                                        target,
                                        "Resource".to_string(),
                                        i,
                                    );
                                    ids.insert(target, k);
                                    k
                                }
                            };
                            let ty = rel_names
                                .get(p.as_str())
                                .map(|n| (*n).to_string())
                                .unwrap_or_else(|| {
                                    let n = upper_snake(&local_name(p));
                                    if n.is_empty() {
                                        "RELATED_TO".to_string()
                                    } else {
                                        n
                                    }
                                });
                            let (sid, tid) = (entities[e].id.clone(), entities[t].id.clone());
                            let id = stable_relation_id(&ty, &sid, &tid);
                            let doc = locator(&lt, i, file);
                            match rel_at.get(&id) {
                                Some(&k) => {
                                    let r: &mut Relation = &mut relations[k];
                                    if r.provenance.len() < MAX_ENTITY_LOCATIONS
                                        && !r.provenance.iter().any(|q| q.doc == doc)
                                    {
                                        r.provenance.push(provenance(doc));
                                    }
                                }
                                None => {
                                    rel_at.insert(id.clone(), relations.len());
                                    relations.push(Relation {
                                        roles: Default::default(),
                                        id,
                                        relation_type: ty,
                                        source_id: sid,
                                        target_id: tid,
                                        properties: BTreeMap::new(),
                                        provenance: vec![provenance(doc)],
                                        confidence: Some(1.0),
                                        lineage: None,
                                        status: None,
                                        retracted_reason: None,
                                    });
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    // Names, aliases and extra types.
    for (k, e) in entities.iter_mut().enumerate() {
        let name = match names.remove(&k) {
            Some((.., n)) => n,
            None => {
                let iri = e
                    .properties
                    .get("iri")
                    .and_then(Value::as_str)
                    .unwrap_or("");
                let l = local_name(iri);
                if l.is_empty() {
                    iri.to_string()
                } else {
                    l
                }
            }
        };
        if let Some(ls) = labels.remove(&k) {
            for l in ls {
                if l != name && !e.aliases.contains(&l) {
                    e.aliases.push(l);
                }
            }
        }
        if !name.is_empty() {
            e.properties.insert("name".to_string(), Value::from(name));
        }
    }
    for s in order.iter().copied() {
        if let Some(&k) = ids.get(s) {
            let dt = data_types(s);
            if dt.len() > 1 {
                entities[k].properties.insert(
                    "types".to_string(),
                    Value::Array(dt.iter().map(|c| Value::from(class_name(c))).collect()),
                );
            }
        }
    }
    let mut notes = Vec::new();
    if resources > 0 {
        notes.push(format!(
            "{}: {resources} relation target{} with no type of {} own read as Resource entities",
            syntax.name(),
            if resources == 1 { "" } else { "s" },
            if resources == 1 { "its" } else { "their" }
        ));
    }
    if nested_skipped > 0 {
        notes.push(format!(
            "{}: {nested_skipped} nested value{} with no type and no literal skipped",
            syntax.name(),
            if nested_skipped == 1 { "" } else { "s" }
        ));
    }
    if entities.is_empty() {
        notes.push(format!(
            "{}: no individuals, only classes and properties; pass the file with --schema to extract with it",
            syntax.name()
        ));
    }
    let schema = induce_schema(
        schema, &entities, &relations, &types, &ids, triples, &rel_names,
    );
    Prebuilt {
        nested: false,
        passages: Vec::new(),
        source_kind: None,
        original: None,
        held: Vec::new(),
        entities,
        relations,
        schema: Some(schema),
        notes,
    }
}

/// The schema of the facts: the classes the file defines, plus one type per class and
/// relation the facts use that it does not, each keeping its IRI.
#[allow(clippy::too_many_arguments)]
fn induce_schema(
    given: Option<OntologySchema>,
    entities: &[Entity],
    relations: &[Relation],
    types: &HashMap<&Term, Vec<&str>>,
    ids: &HashMap<&Term, usize>,
    triples: &[Triple],
    rel_names: &HashMap<String, String>,
) -> OntologySchema {
    let mut schema = given.unwrap_or_default();
    // Type name -> class IRI, from the facts.
    let mut class_iri: HashMap<String, String> = HashMap::new();
    for (s, &k) in ids {
        if let Some(c) = types.get(s).and_then(|ts| {
            ts.iter()
                .find(|t| !t.starts_with(OWL) && !t.starts_with(RDFS) && !t.starts_with(RDF))
        }) {
            class_iri
                .entry(entities[k].entity_type.clone())
                .or_insert_with(|| (*c).to_string());
        }
    }
    let mut by_type: BTreeMap<&str, BTreeMap<String, PropertyDef>> = BTreeMap::new();
    let mut order: Vec<&str> = Vec::new();
    for e in entities {
        let props = by_type.entry(e.entity_type.as_str()).or_insert_with(|| {
            order.push(e.entity_type.as_str());
            BTreeMap::new()
        });
        for (k, v) in &e.properties {
            props.entry(k.clone()).or_insert_with(|| PropertyDef {
                prop_type: prop_type(v).to_string(),
                required: false,
                description: None,
                enum_values: None,
                unit: None,
                aliases: Vec::new(),
            });
        }
    }
    for ty in order {
        if let Some(et) = schema.entity_types.iter_mut().find(|t| t.name == ty) {
            for (k, d) in by_type.remove(ty).unwrap_or_default() {
                et.properties.entry(k).or_insert(d);
            }
            continue;
        }
        let iri = class_iri.get(ty).cloned();
        schema.entity_types.push(EntityTypeDef {
            name: ty.to_string(),
            description: None,
            properties: by_type.remove(ty).unwrap_or_default(),
            keys: Vec::new(),
            synonyms: Vec::new(),
            related_synonyms: Vec::new(),
            broad_synonyms: Vec::new(),
            narrow_synonyms: Vec::new(),
            label: None,
            iri_source: iri.as_ref().map(|_| IriSource::User),
            iri,
            same_as: Vec::new(),
            subclass_of: None,
            disjoint_with: Vec::new(),
            partition_key: Vec::new(),
            implied_name: false,
        });
    }
    // Relation name -> predicate IRI.
    let mut pred_iri: HashMap<String, &str> = HashMap::new();
    for (_, p, o) in triples {
        if matches!(o, Term::Literal { .. }) || p.starts_with(RDF) {
            continue;
        }
        let n = rel_names
            .get(p.as_str())
            .map(|n| (*n).to_string())
            .unwrap_or_else(|| upper_snake(&local_name(p)));
        pred_iri.entry(n).or_insert(p.as_str());
    }
    let type_of: HashMap<&str, &str> = entities
        .iter()
        .map(|e| (e.id.as_str(), e.entity_type.as_str()))
        .collect();
    let mut seen: HashSet<(&str, &str, &str)> = HashSet::new();
    for r in relations {
        let (Some(st), Some(tt)) = (
            type_of.get(r.source_id.as_str()),
            type_of.get(r.target_id.as_str()),
        ) else {
            continue;
        };
        if !seen.insert((r.relation_type.as_str(), st, tt)) {
            continue;
        }
        let known = schema
            .relation_types
            .iter()
            .any(|d| d.name == r.relation_type && d.source == *st && d.target == *tt);
        if known {
            continue;
        }
        let iri = pred_iri.get(&r.relation_type).map(|i| i.to_string());
        schema.relation_types.push(RelationTypeDef {
            aliases: Vec::new(),
            roles: Default::default(),
            name: r.relation_type.clone(),
            description: None,
            source: st.to_string(),
            target: tt.to_string(),
            properties: BTreeMap::new(),
            cardinality: None,
            iri_source: iri.as_ref().map(|_| IriSource::User),
            iri,
            same_as: Vec::new(),
            subclass_of: None,
            disjoint_with: Vec::new(),
            key_columns: Vec::new(),
            key_name: None,
            label: None,
            separator: None,
        });
    }
    schema
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sniffs_each_syntax_by_content_and_by_type() {
        let ttl = "@prefix ex: <http://e/> .\nex:a ex:p ex:b .\n";
        assert_eq!(sniff(ttl, None, "text/plain"), Some(Syntax::Turtle));
        let nt = "<http://e/a> <http://e/p> \"x\" .\n";
        assert_eq!(sniff(nt, None, "text/plain"), Some(Syntax::NTriples));
        let nq = "<http://e/a> <http://e/p> \"x\" <http://e/g> .\n";
        assert_eq!(sniff(nq, None, "text/plain"), Some(Syntax::NQuads));
        let jl = r#"{"@context": {"ex": "http://e/"}, "@id": "ex:a"}"#;
        assert_eq!(
            sniff(jl, Some("application/json"), "application/json"),
            Some(Syntax::JsonLd)
        );
        let rx = r#"<?xml version="1.0"?><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"/>"#;
        assert_eq!(
            sniff(rx, Some("application/xml"), "application/xml"),
            Some(Syntax::RdfXml)
        );
        // Plain JSON, XML and prose stay with their own readers.
        assert_eq!(sniff(r#"{"name": "x"}"#, None, "application/json"), None);
        assert_eq!(sniff("<team><m/></team>", None, "application/xml"), None);
        assert_eq!(sniff("Alice leads Atlas.", None, "text/plain"), None);
        assert_eq!(sniff(ttl, None, "text/markdown"), None);
    }

    #[test]
    fn n_triples_lines_unescape_and_report_their_line() {
        let text = "<http://e/a> <http://e/p> \"tab\\there \\u00e9\"@en .\n\
                    # comment\n\
                    <http://e/a> <http://e/q> <http://e/b\n\
                    _:x <http://e/p> \"1\"^^<http://www.w3.org/2001/XMLSchema#integer> <http://e/g> .\n";
        let lt = parse_lines(text);
        assert_eq!(lt.triples.len(), 2);
        assert_eq!(lt.lines, vec![1, 4]);
        assert_eq!(lt.errors.len(), 1);
        assert!(lt.errors[0].1.starts_with("line 3:"), "{:?}", lt.errors);
        assert_eq!(lt.names, vec!["http://e/g".to_string()]);
        match &lt.triples[0].2 {
            Term::Literal { value, lang, .. } => {
                assert_eq!(value, "tab\there é");
                assert_eq!(lang.as_deref(), Some("en"));
            }
            o => panic!("{o:?}"),
        }
    }

    #[test]
    fn turtle_recovers_after_a_broken_statement() {
        let text = "@prefix ex: <http://e/> .\nex:a ex:p \"ok\" .\nex:b ex:p \"broken .\nex:c ex:p ex:a .\n";
        let lt = crate::schema::turtle::parse_located(text).unwrap();
        assert_eq!(lt.triples.len(), 2, "{:?}", lt.errors);
        assert_eq!(lt.lines, vec![2, 4]);
        assert!(lt.errors[0].1.contains("line 3"), "{:?}", lt.errors);
    }

    #[test]
    fn trig_graphs_name_the_section() {
        let text = "@prefix ex: <http://e/> .\nex:g1 { ex:a a ex:T ; ex:p ex:b }\nGRAPH ex:g2 { ex:b a ex:T . }\n";
        let lt = crate::schema::turtle::parse_located(text).unwrap();
        assert!(lt.errors.is_empty(), "{:?}", lt.errors);
        assert_eq!(lt.triples.len(), 3);
        assert_eq!(
            lt.names,
            vec!["http://e/g1".to_string(), "http://e/g2".to_string()]
        );
        assert_eq!(lt.graphs, vec![1, 1, 2]);
    }

    #[test]
    fn rdfxml_entity_bomb_is_an_error_not_a_hang() {
        let mut doc =
            String::from("<?xml version=\"1.0\"?>\n<!DOCTYPE rdf:RDF [<!ENTITY lol0 \"lol\">");
        for k in 1..=9 {
            doc.push_str(&format!(
                "<!ENTITY lol{k} \"{}\">",
                format!("&lol{};", k - 1).repeat(10)
            ));
        }
        doc.push_str("]>\n<rdf:RDF xmlns:rdf=\"http://www.w3.org/1999/02/22-rdf-syntax-ns#\" xmlns:ex=\"http://e/\"><rdf:Description rdf:about=\"http://e/a\"><ex:p>&lol9;</ex:p></rdf:Description></rdf:RDF>");
        assert!(doc.len() < 1024);
        let t = std::time::Instant::now();
        let r = preprocess_rdf(
            doc.as_bytes(),
            Some("application/rdf+xml"),
            "application/xml",
            Some("bomb.rdf"),
        )
        .expect("RDF/XML is RDF");
        assert!(
            t.elapsed() < std::time::Duration::from_secs(1),
            "{:?}",
            t.elapsed()
        );
        match r {
            Err(EngineError::UnprocessableEntity(m)) => {
                assert!(m.contains("XML entity expansion exceeds 16777216"), "{m}")
            }
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn rdfxml_external_entity_is_a_warning() {
        let doc = "<?xml version=\"1.0\"?>\n<!DOCTYPE rdf:RDF [<!ENTITY ext SYSTEM \"file:///etc/passwd\">]>\n<rdf:RDF xmlns:rdf=\"http://www.w3.org/1999/02/22-rdf-syntax-ns#\" xmlns:ex=\"http://e/\"><rdf:Description rdf:about=\"http://e/a\"><ex:p>&ext;</ex:p></rdf:Description></rdf:RDF>";
        let parts = preprocess_rdf(
            doc.as_bytes(),
            Some("application/rdf+xml"),
            "application/xml",
            Some("x.rdf"),
        )
        .expect("RDF/XML is RDF")
        .unwrap();
        assert!(
            parts[0]
                .warnings
                .iter()
                .any(|w| w.ends_with("external XML entity 'ext' not fetched")),
            "{:?}",
            parts[0].warnings
        );
    }
}
