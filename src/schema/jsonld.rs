//! Reads an OWL / RDFS ontology written as JSON-LD (`.jsonld`) into RDF triples for
//! [`super::turtle::schema_from_triples`]. Covers what ontology exports use: an inline
//! `@context` (prefixes, term definitions with `@id`, `@type: @id`, `@container: @list`,
//! `@vocab`, `@base`), `@graph`, `@id`, `@type`, `@value`, `@list`, `@set` and nested node
//! objects. A remote context (a URL) is not fetched; compact IRIs still expand with the
//! well-known `rdf`, `rdfs`, `owl`, `xsd` and `sh` prefixes.

use serde_json::{Map, Value};
use std::collections::HashMap;

use super::rdfxml::resolve;
use super::turtle::{Term, Triple, OWL, RDF, RDFS, SH, XSD};

#[derive(Clone, Default)]
struct Ctx {
    /// term or prefix -> (IRI, `@type` of its values, list container)
    terms: HashMap<String, (String, Option<String>, bool)>,
    vocab: Option<String>,
    base: String,
}

/// Predicates whose plain-string values name a class or property, not a literal.
const IRI_VALUED: &[&str] = &[
    "subClassOf",
    "subPropertyOf",
    "domain",
    "range",
    "disjointWith",
    "equivalentClass",
    "equivalentProperty",
    "sameAs",
    "inverseOf",
    "onProperty",
    "someValuesFrom",
    "allValuesFrom",
    "onClass",
    "onDataRange",
    "propertyDisjointWith",
    "propertyChainAxiom",
    "members",
    "distinctMembers",
];

/// SHACL predicates whose plain-string values name a class, property, shape or datatype.
const SH_IRI_VALUED: &[&str] = &[
    "targetClass",
    "targetNode",
    "targetSubjectsOf",
    "targetObjectsOf",
    "path",
    "inversePath",
    "class",
    "node",
    "datatype",
    "nodeKind",
    "severity",
    "property",
];

/// True when `v` looks like JSON-LD: it has `@context` or `@graph`, or is a list of node
/// objects with `@id`.
pub(crate) fn looks_like_jsonld(v: &Value) -> bool {
    match v {
        Value::Object(m) => m.contains_key("@context") || m.contains_key("@graph"),
        Value::Array(a) => !a.is_empty() && a.iter().all(|x| x.get("@id").is_some()),
        _ => false,
    }
}

impl Ctx {
    fn with_defaults() -> Self {
        let mut c = Ctx::default();
        for (p, ns) in [
            ("rdf", RDF),
            ("rdfs", RDFS),
            ("owl", OWL),
            ("xsd", XSD),
            ("sh", SH),
        ] {
            c.terms.insert(p.into(), (ns.into(), None, false));
        }
        c
    }

    fn merge(&mut self, ctx: &Value) {
        match ctx {
            Value::Array(a) => a.iter().for_each(|c| self.merge(c)),
            // A remote context is not fetched, but schema.org's (what web pages embed)
            // only sets its vocabulary.
            Value::String(url) if url.contains("schema.org") => {
                self.vocab = Some("https://schema.org/".to_string());
            }
            Value::Object(m) => {
                if let Some(v) = m.get("@vocab").and_then(Value::as_str) {
                    self.vocab = Some(v.to_string());
                }
                if let Some(b) = m.get("@base").and_then(Value::as_str) {
                    self.base = b.to_string();
                }
                // Prefixes first, so term definitions written with them expand.
                for (k, v) in m {
                    if let Value::String(iri) = v {
                        if !k.starts_with('@') {
                            self.terms.insert(k.clone(), (iri.clone(), None, false));
                        }
                    }
                }
                for (k, v) in m {
                    if let Value::Object(d) = v {
                        let id = d
                            .get("@id")
                            .and_then(Value::as_str)
                            .map(str::to_string)
                            .unwrap_or_else(|| k.clone());
                        let ty = d.get("@type").and_then(Value::as_str).map(str::to_string);
                        let list = d.get("@container").and_then(Value::as_str) == Some("@list");
                        self.terms.insert(k.clone(), (id, ty, list));
                    }
                }
                // Expand definitions that use a prefix.
                let snapshot = self.clone();
                for (iri, ..) in self.terms.values_mut() {
                    *iri = snapshot.compact(iri, 0);
                }
            }
            _ => {}
        }
    }

    fn compact(&self, s: &str, depth: usize) -> String {
        if depth > 8 || s.contains("://") || s.starts_with("urn:") || s.starts_with("_:") {
            return s.to_string();
        }
        if let Some((p, l)) = s.split_once(':') {
            if let Some((ns, ..)) = self.terms.get(p) {
                return format!("{}{l}", self.compact(ns, depth + 1));
            }
            return s.to_string();
        }
        s.to_string()
    }

    /// A key or `@type` value as an IRI (terms, compact IRIs, then `@vocab`).
    fn vocab_iri(&self, s: &str) -> Option<String> {
        if let Some((iri, ..)) = self.terms.get(s) {
            return Some(self.compact(iri, 0));
        }
        if s.contains(':') {
            return Some(self.compact(s, 0));
        }
        self.vocab.as_ref().map(|v| format!("{v}{s}"))
    }

    /// An `@id` value as an IRI (compact IRIs, then relative to `@base`).
    fn id_iri(&self, s: &str) -> String {
        let c = self.compact(s, 0);
        if c != s || s.contains("://") || s.starts_with("urn:") {
            return c;
        }
        resolve(&self.base, s)
    }
}

struct Reader {
    triples: Vec<Triple>,
    blanks: usize,
    /// Per triple, 1 + the index in `pointers` of the node object it is written in.
    at: Vec<u32>,
    pointers: Vec<String>,
    /// The node object being read (1 + its index in `pointers`).
    here: u32,
}

/// `key` escaped for a JSON Pointer.
fn pointer_key(key: &str) -> String {
    key.replace('~', "~0").replace('/', "~1")
}

impl Reader {
    fn push(&mut self, t: Triple) {
        self.triples.push(t);
        self.at.push(self.here);
    }

    fn blank(&mut self) -> Term {
        self.blanks += 1;
        Term::Blank(format!("j{}", self.blanks))
    }

    fn node(&mut self, m: &Map<String, Value>, ctx: &Ctx, ptr: &str) -> Term {
        let outer = self.here;
        self.pointers.push(ptr.to_string());
        self.here = self.pointers.len() as u32;
        let t = self.node_at(m, ctx, ptr);
        self.here = outer;
        t
    }

    fn node_at(&mut self, m: &Map<String, Value>, ctx: &Ctx, ptr: &str) -> Term {
        let mut ctx = ctx.clone();
        if let Some(c) = m.get("@context") {
            ctx.merge(c);
        }
        let subject = match m.get("@id").and_then(Value::as_str) {
            Some(id) if id.starts_with("_:") => Term::Blank(format!("j{}", &id[2..])),
            Some(id) => Term::Iri(ctx.id_iri(id)),
            None => self.blank(),
        };
        if let Some(g) = m.get("@graph") {
            self.values(g, &ctx, &format!("{ptr}/@graph"));
        }
        let types: Vec<&Value> = match m.get("@type") {
            Some(Value::Array(a)) => a.iter().collect(),
            Some(v) => vec![v],
            None => Vec::new(),
        };
        for t in types.into_iter().filter_map(Value::as_str) {
            if let Some(i) = ctx.vocab_iri(t) {
                self.push((subject.clone(), format!("{RDF}type"), Term::Iri(i)));
            }
        }
        for (k, v) in m {
            if k.starts_with('@') {
                continue;
            }
            let Some(pred) = ctx.vocab_iri(k) else {
                continue;
            };
            let (ty, list) = ctx
                .terms
                .get(k)
                .map(|(_, t, l)| (t.clone(), *l))
                .unwrap_or((None, false));
            let iri_valued = matches!(ty.as_deref(), Some("@id") | Some("@vocab"))
                || ((pred.starts_with(RDFS) || pred.starts_with(OWL))
                    && IRI_VALUED.contains(&super::turtle::local_name(&pred).as_str()))
                || pred
                    .strip_prefix(SH)
                    .is_some_and(|l| SH_IRI_VALUED.contains(&l))
                || pred == format!("{RDF}type");
            let default_dt = ty
                .as_deref()
                .filter(|t| !matches!(*t, "@id" | "@vocab" | "@json"))
                .and_then(|t| ctx.vocab_iri(t).or_else(|| Some(ctx.id_iri(t))));
            let key_ptr = format!("{ptr}/{}", pointer_key(k));
            let items: Vec<(String, &Value)> = match v {
                Value::Array(a) => a
                    .iter()
                    .enumerate()
                    .map(|(i, x)| (format!("{key_ptr}/{i}"), x))
                    .collect(),
                other => vec![(key_ptr, other)],
            };
            if list {
                let terms: Vec<Term> = items
                    .iter()
                    .map(|(p, x)| self.object(x, &ctx, iri_valued, default_dt.as_deref(), p))
                    .collect();
                let l = self.list(terms);
                self.push((subject.clone(), pred, l));
                continue;
            }
            for (p, x) in items {
                let o = self.object(x, &ctx, iri_valued, default_dt.as_deref(), &p);
                self.push((subject.clone(), pred.clone(), o));
            }
        }
        subject
    }

    fn list(&mut self, items: Vec<Term>) -> Term {
        let mut rest = Term::Iri(format!("{RDF}nil"));
        for item in items.into_iter().rev() {
            let cell = self.blank();
            self.push((cell.clone(), format!("{RDF}first"), item));
            self.push((cell.clone(), format!("{RDF}rest"), rest));
            rest = cell;
        }
        rest
    }

    fn object(
        &mut self,
        v: &Value,
        ctx: &Ctx,
        iri_valued: bool,
        default_dt: Option<&str>,
        ptr: &str,
    ) -> Term {
        match v {
            Value::String(s) if iri_valued => {
                Term::Iri(ctx.vocab_iri(s).unwrap_or_else(|| ctx.id_iri(s)))
            }
            Value::String(s) => Term::literal(s.clone(), default_dt.map(str::to_string), None),
            Value::Object(m) if m.contains_key("@value") => {
                let val = match &m["@value"] {
                    Value::String(s) => s.clone(),
                    other => other.to_string(),
                };
                let lang = m
                    .get("@language")
                    .and_then(Value::as_str)
                    .map(str::to_string);
                let dt = if lang.is_some() {
                    None
                } else {
                    m.get("@type")
                        .and_then(Value::as_str)
                        .and_then(|t| ctx.vocab_iri(t).or_else(|| Some(ctx.id_iri(t))))
                        .or_else(|| match &m["@value"] {
                            Value::Bool(_) => Some(format!("{XSD}boolean")),
                            Value::Number(n) => Some(if n.is_i64() || n.is_u64() {
                                format!("{XSD}integer")
                            } else {
                                format!("{XSD}double")
                            }),
                            _ => default_dt.map(str::to_string),
                        })
                };
                Term::literal(val, dt, lang)
            }
            Value::Object(m) if m.contains_key("@list") => {
                let items: Vec<Term> = match &m["@list"] {
                    Value::Array(a) => a
                        .iter()
                        .enumerate()
                        .map(|(i, x)| {
                            self.object(x, ctx, iri_valued, default_dt, &format!("{ptr}/@list/{i}"))
                        })
                        .collect(),
                    other => vec![self.object(
                        other,
                        ctx,
                        iri_valued,
                        default_dt,
                        &format!("{ptr}/@list"),
                    )],
                };
                self.list(items)
            }
            Value::Object(m) if m.contains_key("@set") => self.object(
                &m["@set"],
                ctx,
                iri_valued,
                default_dt,
                &format!("{ptr}/@set"),
            ),
            Value::Object(m) => self.node(m, ctx, ptr),
            Value::Null => Term::plain_literal(String::new()),
            Value::Bool(b) => Term::literal(b.to_string(), Some(format!("{XSD}boolean")), None),
            Value::Number(n) => {
                let dt = if n.is_i64() || n.is_u64() {
                    format!("{XSD}integer")
                } else {
                    format!("{XSD}double")
                };
                Term::literal(n.to_string(), Some(dt), None)
            }
            other => Term::plain_literal(other.to_string()),
        }
    }

    fn values(&mut self, v: &Value, ctx: &Ctx, ptr: &str) {
        match v {
            Value::Array(a) => a
                .iter()
                .enumerate()
                .for_each(|(i, x)| self.values(x, ctx, &format!("{ptr}/{i}"))),
            Value::Object(m) => {
                self.node(m, ctx, ptr);
            }
            _ => {}
        }
    }
}

/// Every triple of a JSON-LD document.
pub(crate) fn parse_terms(v: &Value) -> Result<Vec<Triple>, String> {
    read(v).map(|r| r.triples)
}

fn read(v: &Value) -> Result<Reader, String> {
    let mut ctx = Ctx::with_defaults();
    let mut r = Reader {
        triples: Vec::new(),
        blanks: 0,
        at: Vec::new(),
        pointers: Vec::new(),
        here: 0,
    };
    match v {
        Value::Object(m) if m.contains_key("@graph") && !m.contains_key("@id") => {
            if let Some(c) = m.get("@context") {
                ctx.merge(c);
            }
            r.values(&m["@graph"], &ctx, "/@graph");
        }
        Value::Object(_) | Value::Array(_) => r.values(v, &ctx, ""),
        _ => return Err("JSON-LD: expected an object or a list".into()),
    }
    Ok(r)
}

/// Every triple of a JSON-LD document with the JSON Pointer of the node object it is
/// written in (`/@graph/0`).
pub(crate) fn parse_located(v: &Value) -> Result<super::turtle::LocatedTriples, String> {
    let r = read(v)?;
    let n = r.triples.len();
    Ok(super::turtle::LocatedTriples {
        triples: r.triples,
        lines: vec![0; n],
        pointers: r.at,
        graphs: vec![0; n],
        names: r.pointers,
        errors: Vec::new(),
        notes: Vec::new(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn preserves_language_datatype_and_class_one_of() {
        let doc = json!({
            "@context": {
                "ex": "http://example.org/o#",
                "rdfs": RDFS,
                "owl": OWL,
                "xsd": XSD
            },
            "@graph": [
                {
                    "@id": "ex:Sugar",
                    "@type": "owl:Class",
                    "rdfs:comment": [
                        {"@value": "Sucre", "@language": "FR"},
                        {"@value": "Sugar", "@language": "en"}
                    ],
                    "owl:oneOf": {
                        "@list": [
                            {"@id": "ex:Dry"},
                            {"@id": "ex:Sweet"}
                        ]
                    }
                },
                {
                    "@id": "ex:level",
                    "@type": "owl:DatatypeProperty",
                    "rdfs:domain": {"@id": "ex:Sugar"},
                    "rdfs:range": {
                        "@type": "rdfs:Datatype",
                        "owl:oneOf": {
                            "@list": [
                                {"@value": "1", "@type": "xsd:integer"},
                                {"@value": "2", "@type": "xsd:integer"}
                            ]
                        }
                    }
                }
            ]
        });
        let triples = parse_terms(&doc).unwrap();
        assert!(triples
            .iter()
            .any(|(_, _, o)| *o == Term::literal("Sucre", None, Some("fr".into()))));
        assert!(triples
            .iter()
            .any(|(_, _, o)| *o == Term::literal("1", Some(format!("{XSD}integer")), None)));
        assert_ne!(
            Term::literal("1", Some(format!("{XSD}integer")), None),
            Term::plain_literal("1")
        );

        let (schema, w) = super::super::turtle::schema_from_triples(triples, "JSON-LD").unwrap();
        assert!(w.is_empty(), "{w:?}");
        let sugar = schema
            .entity_types
            .iter()
            .find(|e| e.name == "Sugar")
            .unwrap();
        assert_eq!(sugar.description.as_deref(), Some("Sugar"));
        assert_eq!(
            sugar.properties["name"].enum_values,
            Some(vec!["Dry".into(), "Sweet".into()])
        );
        assert_eq!(sugar.properties["level"].prop_type, "integer");
        assert_eq!(
            sugar.properties["level"].enum_values,
            Some(vec!["1".into(), "2".into()])
        );
    }

    #[test]
    fn property_chain_axiom_strings_are_iris() {
        let doc = json!({
            "@context": {"ex": "http://example.org/k#", "owl": OWL, "rdfs": RDFS},
            "@graph": [
                {"@id": "ex:Person", "@type": "owl:Class"},
                {"@id": "ex:p", "@type": "owl:ObjectProperty", "rdfs:domain": "ex:Person"},
                {"@id": "ex:q", "@type": "owl:ObjectProperty", "rdfs:domain": "ex:Person"},
                {"@id": "ex:r", "@type": "owl:ObjectProperty", "rdfs:domain": "ex:Person",
                 "owl:propertyChainAxiom": {"@list": ["ex:p", "ex:q"]}},
                {"@type": "owl:AllDisjointProperties", "owl:members": {"@list": ["ex:p", "ex:q", "ex:r"]}}
            ]
        });
        let triples = parse_terms(&doc).unwrap();
        let (s, w) = crate::schema::turtle::schema_from_triples(triples, "JSON-LD").unwrap();
        assert!(w.is_empty(), "{w:?}");
        let chain = s
            .constraints
            .iter()
            .find(|c| c.kind == "property_chain")
            .expect("property_chain");
        assert_eq!(chain.target, "R");
        assert_eq!(chain.chain(), ["P", "Q"]);
        assert!(s.are_relations_disjoint("P", "R"));
    }
}
