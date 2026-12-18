//! Reads the three OWL 2 syntaxes that are not RDF: Functional Syntax (`.ofn`),
//! OWL/XML (`.owx`) and Manchester Syntax (`.omn`). Each is parsed into one axiom tree
//! ([`Node`]), and [`axioms_to_triples`] maps the axioms onto their RDF form (the OWL 2
//! mapping to RDF graphs), so [`super::turtle::schema_from_triples`] reads them exactly as
//! it reads Turtle: `Declaration`, `SubClassOf`, `EquivalentClasses`, `DisjointClasses`,
//! `ObjectPropertyDomain` / `Range`, `DataPropertyDomain` / `Range` (with `DataOneOf`
//! enums), `FunctionalObjectProperty` and the other property characteristics, `HasKey`,
//! `SubObjectPropertyOf` (with `ObjectPropertyChain`, Manchester `SubPropertyChain:`),
//! `DisjointObjectProperties` / `DisjointDataProperties`, `InverseObjectProperties`, annotations, and class expressions
//! (restrictions, `ObjectUnionOf`...). Rules the schema cannot hold come back as warnings
//! from the same path; axioms with no RDF form here are counted by kind.

use std::collections::HashMap;

use super::rdfxml::resolve;
use super::turtle::{Term, Triple, OWL, RDF, RDFS, XSD};
use super::xml::{self, Element, XML_NS};

#[derive(Debug, Clone, PartialEq)]
pub(crate) enum Node {
    /// A functor and its arguments; `""` for a bare `( ... )` group (`HasKey`).
    App(String, Vec<Node>),
    Iri(String),
    Lit {
        value: String,
        datatype: Option<String>,
        lang: Option<String>,
    },
    Anon(String),
}

impl Node {
    fn plain_lit(value: impl Into<String>) -> Self {
        Node::Lit {
            value: value.into(),
            datatype: None,
            lang: None,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
enum RawDatatype {
    Iri(String),
    Pname(String),
}

fn standard_prefixes() -> HashMap<String, String> {
    HashMap::from([
        ("owl".into(), OWL.into()),
        ("rdf".into(), RDF.into()),
        ("rdfs".into(), RDFS.into()),
        ("xsd".into(), XSD.into()),
        ("xml".into(), XML_NS.to_string() + "#"),
    ])
}

fn expand(prefixes: &HashMap<String, String>, name: &str) -> Result<String, String> {
    let (p, l) = name.split_once(':').unwrap_or(("", name));
    prefixes
        .get(p)
        .map(|ns| format!("{ns}{l}"))
        .ok_or_else(|| format!("unknown prefix '{p}:' in '{name}'"))
}

// ---------------------------------------------------------------- Functional Syntax

#[derive(Debug, Clone, PartialEq)]
enum FTok {
    Open,
    Close,
    Eq,
    Iri(String),
    Lit {
        value: String,
        datatype: Option<RawDatatype>,
        lang: Option<String>,
    },
    Word(String),
}

fn lex_functional(src: &str) -> Result<Vec<FTok>, String> {
    let c: Vec<char> = src.chars().collect();
    let mut i = 0;
    let mut out = Vec::new();
    while i < c.len() {
        let ch = c[i];
        match ch {
            _ if ch.is_whitespace() => i += 1,
            '#' => {
                while i < c.len() && c[i] != '\n' {
                    i += 1;
                }
            }
            '(' => {
                out.push(FTok::Open);
                i += 1;
            }
            ')' => {
                out.push(FTok::Close);
                i += 1;
            }
            '=' => {
                out.push(FTok::Eq);
                i += 1;
            }
            '<' => {
                let s = i + 1;
                while i < c.len() && c[i] != '>' {
                    i += 1;
                }
                if i >= c.len() {
                    return Err("an IRI is missing its '>'".into());
                }
                out.push(FTok::Iri(c[s..i].iter().collect()));
                i += 1;
            }
            '"' => {
                let (v, next) = quoted(&c, i)?;
                let (datatype, lang, after) = parse_literal_suffix(&c, next)?;
                i = after;
                out.push(FTok::Lit {
                    value: v,
                    datatype,
                    lang,
                });
            }
            _ => {
                let s = i;
                while i < c.len()
                    && !c[i].is_whitespace()
                    && !matches!(c[i], '(' | ')' | '<' | '"' | '=')
                {
                    i += 1;
                }
                out.push(FTok::Word(c[s..i].iter().collect()));
            }
        }
    }
    Ok(out)
}

/// A `"..."` string starting at `at`; returns its text and the index after it.
fn quoted(c: &[char], at: usize) -> Result<(String, usize), String> {
    let mut i = at + 1;
    let mut v = String::new();
    while i < c.len() && c[i] != '"' {
        if c[i] == '\\' && i + 1 < c.len() {
            i += 1;
        }
        v.push(c[i]);
        i += 1;
    }
    if i >= c.len() {
        return Err("a string literal is not closed".into());
    }
    Ok((v, i + 1))
}

/// Parses `^^datatype` or `@lang` after a literal, returning `(datatype, lang, next_index)`.
fn parse_literal_suffix(
    c: &[char],
    mut i: usize,
) -> Result<(Option<RawDatatype>, Option<String>, usize), String> {
    if c.get(i) == Some(&'^') && c.get(i + 1) == Some(&'^') {
        i += 2;
        if c.get(i) == Some(&'<') {
            let s = i + 1;
            while i < c.len() && c[i] != '>' {
                i += 1;
            }
            if i >= c.len() {
                return Err("a datatype IRI is missing its '>'".into());
            }
            let iri: String = c[s..i].iter().collect();
            i += 1;
            return Ok((Some(RawDatatype::Iri(iri)), None, i));
        } else {
            let s = i;
            while i < c.len()
                && !c[i].is_whitespace()
                && !matches!(c[i], '(' | ')' | ',' | '}' | ']')
            {
                i += 1;
            }
            let pn: String = c[s..i].iter().collect();
            let dt = (!pn.is_empty()).then_some(RawDatatype::Pname(pn));
            return Ok((dt, None, i));
        }
    } else if c.get(i) == Some(&'@') {
        i += 1;
        let s = i;
        while i < c.len() && !c[i].is_whitespace() && !matches!(c[i], '(' | ')' | ',' | '}' | ']') {
            i += 1;
        }
        let tag: String = c[s..i].iter().collect();
        let lang = (!tag.is_empty()).then(|| tag.to_ascii_lowercase());
        return Ok((None, lang, i));
    }
    Ok((None, None, i))
}

fn resolve_raw_datatype(
    dt: Option<RawDatatype>,
    prefixes: &HashMap<String, String>,
) -> Result<Option<String>, String> {
    match dt {
        Some(RawDatatype::Iri(iri)) => Ok(Some(iri)),
        Some(RawDatatype::Pname(pn)) => expand(prefixes, &pn).map(Some),
        None => Ok(None),
    }
}

/// Parses OWL 2 Functional Syntax into its axioms.
pub(crate) fn parse_functional(text: &str) -> Result<Vec<Node>, String> {
    let toks = lex_functional(text)?;
    let mut prefixes = standard_prefixes();
    let mut at = 0;
    let mut axioms = Vec::new();
    while at < toks.len() {
        match &toks[at] {
            FTok::Word(w) if w == "Prefix" => {
                // Prefix( p: = <iri> )
                let name = match toks.get(at + 2) {
                    Some(FTok::Word(n)) => n.trim_end_matches(':').to_string(),
                    _ => return Err("Prefix(...) needs a prefix name".into()),
                };
                let iri = match (toks.get(at + 3), toks.get(at + 4)) {
                    (Some(FTok::Eq), Some(FTok::Iri(i))) => i.clone(),
                    _ => return Err(format!("Prefix({name}:=...) needs an IRI")),
                };
                prefixes.insert(name, iri);
                at += 6;
            }
            FTok::Word(w) if w == "Ontology" => {
                at += 2;
                // Ontology IRI and version IRI, then axioms up to the closing ')'.
                while matches!(toks.get(at), Some(FTok::Iri(_))) {
                    at += 1;
                }
                while at < toks.len() && toks[at] != FTok::Close {
                    axioms.push(f_node(&toks, &mut at, &prefixes)?);
                }
                at += 1;
            }
            other => return Err(format!("Functional Syntax: unexpected {other:?}")),
        }
    }
    Ok(axioms)
}

fn f_node(
    toks: &[FTok],
    at: &mut usize,
    prefixes: &HashMap<String, String>,
) -> Result<Node, String> {
    let t = toks
        .get(*at)
        .cloned()
        .ok_or("Functional Syntax: unexpected end")?;
    *at += 1;
    match t {
        FTok::Iri(i) => Ok(Node::Iri(i)),
        FTok::Lit {
            value,
            datatype,
            lang,
        } => Ok(Node::Lit {
            value,
            datatype: resolve_raw_datatype(datatype, prefixes)?,
            lang,
        }),
        FTok::Open => {
            let mut args = Vec::new();
            while toks.get(*at).is_some_and(|t| *t != FTok::Close) {
                args.push(f_node(toks, at, prefixes)?);
            }
            *at += 1;
            Ok(Node::App(String::new(), args))
        }
        FTok::Word(w) if !w.contains(':') && toks.get(*at) == Some(&FTok::Open) => {
            *at += 1;
            let mut args = Vec::new();
            while toks.get(*at).is_some_and(|t| *t != FTok::Close) {
                args.push(f_node(toks, at, prefixes)?);
            }
            if toks.get(*at).is_none() {
                return Err(format!("Functional Syntax: {w}( is not closed"));
            }
            *at += 1;
            Ok(Node::App(w, args))
        }
        FTok::Word(w) if w.starts_with("_:") => Ok(Node::Anon(w[2..].to_string())),
        FTok::Word(w) if w.contains(':') => Ok(Node::Iri(expand(prefixes, &w)?)),
        FTok::Word(w) => Ok(Node::plain_lit(w)),
        other => Err(format!("Functional Syntax: unexpected {other:?}")),
    }
}

// ---------------------------------------------------------------- OWL/XML

const ENTITY_KINDS: &[&str] = &[
    "Class",
    "ObjectProperty",
    "DataProperty",
    "AnnotationProperty",
    "NamedIndividual",
    "Datatype",
];

/// Parses an OWL/XML document into its axioms, and one warning per XML entity left
/// unread. Each `<Import>` is kept as `Import(<iri>)`, never fetched.
pub(crate) fn parse_owl_xml(text: &str) -> Result<(Vec<Node>, Vec<String>), String> {
    let doc = xml::parse(text)?;
    let root = &doc.root;
    if root.local != "Ontology" {
        return Err(format!(
            "OWL/XML: the root element is <{}>, not <Ontology>",
            root.local
        ));
    }
    let base = root
        .attr(XML_NS, "base")
        .or_else(|| root.attr_any("ontologyIRI"))
        .unwrap_or("")
        .to_string();
    let mut prefixes = standard_prefixes();
    for p in root.children.iter().filter(|c| c.local == "Prefix") {
        if let (Some(n), Some(i)) = (p.attr_any("name"), p.attr_any("IRI")) {
            prefixes.insert(n.to_string(), i.to_string());
        }
    }
    let axioms = root
        .children
        .iter()
        .filter(|c| !matches!(c.local.as_str(), "Prefix" | "Annotation"))
        .map(|c| match c.local.as_str() {
            "Import" => Ok(Node::App(
                "Import".into(),
                vec![Node::Iri(resolve(&base, c.text.trim()))],
            )),
            _ => x_node(c, &base, &prefixes, false),
        })
        .collect::<Result<Vec<_>, _>>()?;
    Ok((axioms, doc.unread_warnings()))
}

fn x_node(
    el: &Element,
    base: &str,
    prefixes: &HashMap<String, String>,
    in_declaration: bool,
) -> Result<Node, String> {
    let iri_of = |el: &Element| -> Result<Option<String>, String> {
        if let Some(i) = el.attr_any("IRI") {
            return Ok(Some(resolve(base, i)));
        }
        match el.attr_any("abbreviatedIRI") {
            Some(a) => expand(prefixes, a).map(Some),
            None => Ok(None),
        }
    };
    let l = el.local.as_str();
    if ENTITY_KINDS.contains(&l) {
        let iri = iri_of(el)?.ok_or_else(|| format!("OWL/XML: <{l}> has no IRI"))?;
        return Ok(if in_declaration {
            Node::App(l.to_string(), vec![Node::Iri(iri)])
        } else {
            Node::Iri(iri)
        });
    }
    match l {
        "IRI" => return Ok(Node::Iri(resolve(base, el.text.trim()))),
        "AbbreviatedIRI" => return expand(prefixes, el.text.trim()).map(Node::Iri),
        "Literal" => {
            let lang = el
                .attr(XML_NS, "lang")
                .or_else(|| el.attr_any("lang"))
                .map(|l| l.trim().to_ascii_lowercase())
                .filter(|l| !l.is_empty());
            let datatype = if lang.is_some() {
                None
            } else if let Some(dt) = el.attr_any("datatypeIRI") {
                if dt.contains("://") || dt.starts_with("urn:") {
                    Some(dt.to_string())
                } else if let Some((p, _)) = dt.split_once(':') {
                    if prefixes.contains_key(p) {
                        Some(expand(prefixes, dt)?)
                    } else {
                        Some(resolve(base, dt))
                    }
                } else {
                    Some(resolve(base, dt))
                }
            } else {
                None
            };
            return Ok(Node::Lit {
                value: el.text.clone(),
                datatype,
                lang,
            });
        }
        "AnonymousIndividual" => {
            return Ok(Node::Anon(el.attr_any("nodeID").unwrap_or("a").to_string()))
        }
        _ => {}
    }
    let mut args = Vec::new();
    if let Some(n) = el.attr_any("cardinality") {
        args.push(Node::plain_lit(n));
    }
    for c in &el.children {
        args.push(x_node(c, base, prefixes, l == "Declaration")?);
    }
    Ok(Node::App(l.to_string(), args))
}

// ---------------------------------------------------------------- Manchester Syntax

#[derive(Debug, Clone, PartialEq)]
enum MTok {
    Iri(String),
    Lit {
        value: String,
        datatype: Option<RawDatatype>,
        lang: Option<String>,
    },
    Punct(char),
    Word(String),
}

const FRAMES: &[&str] = &[
    "Prefix:",
    "Ontology:",
    "Import:",
    "Class:",
    "ObjectProperty:",
    "DataProperty:",
    "AnnotationProperty:",
    "Individual:",
    "Datatype:",
    "DisjointClasses:",
    "EquivalentClasses:",
    "DisjointProperties:",
    "EquivalentProperties:",
    "SameIndividual:",
    "DifferentIndividuals:",
];

const SECTIONS: &[&str] = &[
    "Annotations:",
    "SubClassOf:",
    "EquivalentTo:",
    "DisjointWith:",
    "DisjointUnionOf:",
    "HasKey:",
    "Domain:",
    "Range:",
    "Characteristics:",
    "InverseOf:",
    "SubPropertyOf:",
    "SubPropertyChain:",
    "Types:",
    "Facts:",
    "SameAs:",
    "DifferentFrom:",
];

fn lex_manchester(src: &str) -> Result<Vec<MTok>, String> {
    let c: Vec<char> = src.chars().collect();
    let mut i = 0;
    let mut out = Vec::new();
    while i < c.len() {
        let ch = c[i];
        match ch {
            _ if ch.is_whitespace() => i += 1,
            '#' if i == 0 || c[i - 1] == '\n' || c[i - 1].is_whitespace() => {
                while i < c.len() && c[i] != '\n' {
                    i += 1;
                }
            }
            '(' | ')' | '{' | '}' | '[' | ']' | ',' => {
                out.push(MTok::Punct(ch));
                i += 1;
            }
            '<' => {
                let s = i + 1;
                while i < c.len() && c[i] != '>' {
                    i += 1;
                }
                if i >= c.len() {
                    return Err("an IRI is missing its '>'".into());
                }
                out.push(MTok::Iri(c[s..i].iter().collect()));
                i += 1;
            }
            '"' => {
                let (v, next) = quoted(&c, i)?;
                let (datatype, lang, after) = parse_literal_suffix(&c, next)?;
                i = after;
                out.push(MTok::Lit {
                    value: v,
                    datatype,
                    lang,
                });
            }
            _ => {
                let s = i;
                while i < c.len()
                    && !c[i].is_whitespace()
                    && !matches!(c[i], '(' | ')' | '{' | '}' | '[' | ']' | ',' | '<' | '"')
                {
                    i += 1;
                }
                out.push(MTok::Word(c[s..i].iter().collect()));
            }
        }
    }
    Ok(out)
}

struct Man {
    toks: Vec<MTok>,
    at: usize,
    prefixes: HashMap<String, String>,
    axioms: Vec<Node>,
    unread: Vec<String>,
}

const RESTRICTION_WORDS: &[&str] = &["some", "only", "value", "min", "max", "exactly", "Self"];

impl Man {
    fn peek(&self) -> Option<&MTok> {
        self.toks.get(self.at)
    }

    fn peek_word(&self) -> Option<&str> {
        match self.peek() {
            Some(MTok::Word(w)) => Some(w.as_str()),
            _ => None,
        }
    }

    fn at_keyword(&self) -> bool {
        self.peek_word()
            .is_some_and(|w| FRAMES.contains(&w) || SECTIONS.contains(&w))
    }

    fn name(&mut self) -> Result<Node, String> {
        match self.toks.get(self.at).cloned() {
            Some(MTok::Iri(i)) => {
                self.at += 1;
                Ok(Node::Iri(i))
            }
            Some(MTok::Word(w)) if w.starts_with("_:") => {
                self.at += 1;
                Ok(Node::Anon(w[2..].to_string()))
            }
            Some(MTok::Word(w)) => {
                self.at += 1;
                let w = if w.contains(':') { w } else { format!(":{w}") };
                Ok(Node::Iri(expand(&self.prefixes, &w)?))
            }
            other => Err(format!(
                "Manchester Syntax: expected a name, found {other:?}"
            )),
        }
    }

    /// `a or b`, `a and b`, `not a`, `p some C`, `p min 1 C`, `(…)`, `{…}`.
    fn desc(&mut self) -> Result<Node, String> {
        let mut parts = vec![self.conj()?];
        while self.peek_word() == Some("or") {
            self.at += 1;
            parts.push(self.conj()?);
        }
        Ok(if parts.len() == 1 {
            parts.remove(0)
        } else {
            Node::App("ObjectUnionOf".into(), parts)
        })
    }

    fn conj(&mut self) -> Result<Node, String> {
        let mut parts = vec![self.prim()?];
        while matches!(self.peek_word(), Some("and") | Some("that")) {
            self.at += 1;
            parts.push(self.prim()?);
        }
        Ok(if parts.len() == 1 {
            parts.remove(0)
        } else {
            Node::App("ObjectIntersectionOf".into(), parts)
        })
    }

    fn prim(&mut self) -> Result<Node, String> {
        if self.peek_word() == Some("not") {
            self.at += 1;
            return Ok(Node::App("ObjectComplementOf".into(), vec![self.prim()?]));
        }
        if self.peek_word() == Some("inverse") {
            self.at += 1;
            let p = self.prim()?;
            return Ok(Node::App("ObjectInverseOf".into(), vec![p]));
        }
        match self.peek().cloned() {
            Some(MTok::Punct('(')) => {
                self.at += 1;
                let d = self.desc()?;
                if self.peek() == Some(&MTok::Punct(')')) {
                    self.at += 1;
                }
                return self.maybe_restriction(d);
            }
            Some(MTok::Punct('{')) => {
                self.at += 1;
                let mut items = Vec::new();
                let mut literal = false;
                while self.peek().is_some_and(|t| *t != MTok::Punct('}')) {
                    match self.peek().cloned() {
                        Some(MTok::Punct(',')) => self.at += 1,
                        Some(MTok::Lit {
                            value,
                            datatype,
                            lang,
                        }) => {
                            literal = true;
                            self.at += 1;
                            items.push(Node::Lit {
                                value,
                                datatype: resolve_raw_datatype(datatype, &self.prefixes)?,
                                lang,
                            });
                        }
                        _ => items.push(self.name()?),
                    }
                }
                self.at += 1;
                let kind = if literal { "DataOneOf" } else { "ObjectOneOf" };
                return Ok(Node::App(kind.into(), items));
            }
            Some(MTok::Lit {
                value,
                datatype,
                lang,
            }) => {
                self.at += 1;
                return Ok(Node::Lit {
                    value,
                    datatype: resolve_raw_datatype(datatype, &self.prefixes)?,
                    lang,
                });
            }
            _ => {}
        }
        let n = self.name()?;
        self.maybe_restriction(n)
    }

    fn maybe_restriction(&mut self, p: Node) -> Result<Node, String> {
        let Some(w) = self.peek_word().filter(|w| RESTRICTION_WORDS.contains(w)) else {
            // A datatype facet such as `xsd:integer[>= 0]`.
            if self.peek() == Some(&MTok::Punct('[')) {
                let mut depth = 0;
                while let Some(t) = self.peek().cloned() {
                    self.at += 1;
                    match t {
                        MTok::Punct('[') => depth += 1,
                        MTok::Punct(']') => {
                            depth -= 1;
                            if depth == 0 {
                                break;
                            }
                        }
                        _ => {}
                    }
                }
                return Ok(Node::App("DatatypeRestriction".into(), vec![p]));
            }
            return Ok(p);
        };
        let w = w.to_string();
        self.at += 1;
        let data = |n: &Node| match n {
            Node::Lit { .. } => true,
            Node::Iri(i) => i.starts_with(XSD) || *i == format!("{RDFS}Literal"),
            Node::App(k, _) => k.starts_with("Data") || k == "DatatypeRestriction",
            _ => false,
        };
        let filler_follows = |m: &Man| {
            m.peek().is_some_and(|t| match t {
                MTok::Word(w) => {
                    !FRAMES.contains(&w.as_str())
                        && !SECTIONS.contains(&w.as_str())
                        && !matches!(w.as_str(), "and" | "or" | "that")
                }
                MTok::Punct(c) => matches!(c, '(' | '{'),
                _ => true,
            })
        };
        Ok(match w.as_str() {
            "Self" => Node::App("ObjectHasSelf".into(), vec![p]),
            "some" | "only" | "value" => {
                let f = self.prim()?;
                let kind = match (w.as_str(), data(&f)) {
                    ("some", false) => "ObjectSomeValuesFrom",
                    ("some", true) => "DataSomeValuesFrom",
                    ("only", false) => "ObjectAllValuesFrom",
                    ("only", true) => "DataAllValuesFrom",
                    (_, false) => "ObjectHasValue",
                    (_, true) => "DataHasValue",
                };
                Node::App(kind.into(), vec![p, f])
            }
            _ => {
                let n = match self.peek().cloned() {
                    Some(MTok::Word(n)) => {
                        self.at += 1;
                        n
                    }
                    other => {
                        return Err(format!(
                            "Manchester Syntax: expected a number after {w}, found {other:?}"
                        ))
                    }
                };
                let mut args = vec![Node::plain_lit(n), p];
                let mut is_data = false;
                if filler_follows(self) {
                    let f = self.prim()?;
                    is_data = data(&f);
                    args.push(f);
                }
                let side = if is_data { "Data" } else { "Object" };
                let kind = match w.as_str() {
                    "min" => "MinCardinality",
                    "max" => "MaxCardinality",
                    _ => "ExactCardinality",
                };
                Node::App(format!("{side}{kind}"), args)
            }
        })
    }

    /// `p1 o p2 [o p3 ...]` (each `p` a property or `inverse p`) as an
    /// `ObjectPropertyChain`.
    fn chain(&mut self) -> Result<Node, String> {
        let mut items = Vec::new();
        loop {
            if self.peek_word() == Some("inverse") {
                self.at += 1;
                let p = self.name()?;
                items.push(Node::App("ObjectInverseOf".into(), vec![p]));
            } else {
                items.push(self.name()?);
            }
            if self.peek_word() == Some("o") {
                self.at += 1;
            } else {
                break;
            }
        }
        Ok(Node::App("ObjectPropertyChain".into(), items))
    }

    fn list(&mut self, item: fn(&mut Man) -> Result<Node, String>) -> Result<Vec<Node>, String> {
        let mut out = Vec::new();
        loop {
            // Inline annotations on an item are skipped.
            if self.peek_word() == Some("Annotations:") {
                self.at += 1;
                self.annotations(None)?;
            }
            if self.at >= self.toks.len() || self.at_keyword() {
                break;
            }
            out.push(item(self)?);
            if self.peek() == Some(&MTok::Punct(',')) {
                self.at += 1;
            } else {
                break;
            }
        }
        Ok(out)
    }

    fn annotations(&mut self, subject: Option<&Node>) -> Result<(), String> {
        loop {
            if self.at >= self.toks.len() || self.at_keyword() {
                return Ok(());
            }
            let p = self.name()?;
            let v = match self.peek().cloned() {
                Some(MTok::Lit {
                    value,
                    datatype,
                    lang,
                }) => {
                    self.at += 1;
                    Node::Lit {
                        value,
                        datatype: resolve_raw_datatype(datatype, &self.prefixes)?,
                        lang,
                    }
                }
                _ => self.name()?,
            };
            if let Some(s) = subject {
                self.axioms.push(Node::App(
                    "AnnotationAssertion".into(),
                    vec![p, s.clone(), v],
                ));
            }
            if self.peek() == Some(&MTok::Punct(',')) {
                self.at += 1;
            } else {
                return Ok(());
            }
        }
    }

    fn run(&mut self) -> Result<(), String> {
        while let Some(t) = self.peek().cloned() {
            let MTok::Word(frame) = t else {
                return Err(format!("Manchester Syntax: expected a frame, found {t:?}"));
            };
            self.at += 1;
            match frame.as_str() {
                "Prefix:" => {
                    let name = match self.peek().cloned() {
                        Some(MTok::Word(n)) => n.trim_end_matches(':').to_string(),
                        other => return Err(format!("Prefix: needs a name, found {other:?}")),
                    };
                    self.at += 1;
                    let Some(MTok::Iri(iri)) = self.peek().cloned() else {
                        return Err(format!("Prefix: {name}: needs an IRI"));
                    };
                    self.at += 1;
                    self.prefixes.insert(name, iri);
                }
                "Ontology:" => {
                    while matches!(self.peek(), Some(MTok::Iri(_))) {
                        self.at += 1;
                    }
                }
                // Kept as `Import(<iri>)` so the loader names it; never fetched.
                "Import:" => match self.name() {
                    Ok(iri) => self.axioms.push(Node::App("Import".into(), vec![iri])),
                    Err(_) => self.at += 1,
                },
                "DisjointClasses:"
                | "EquivalentClasses:"
                | "DisjointProperties:"
                | "EquivalentProperties:"
                | "SameIndividual:"
                | "DifferentIndividuals:" => {
                    let items = self.list(Man::desc)?;
                    let kind = match frame.as_str() {
                        "DisjointClasses:" => "DisjointClasses",
                        "EquivalentClasses:" => "EquivalentClasses",
                        "DisjointProperties:" => "DisjointObjectProperties",
                        "EquivalentProperties:" => "EquivalentObjectProperties",
                        "SameIndividual:" => "SameIndividual",
                        _ => "DifferentIndividuals",
                    };
                    self.axioms.push(Node::App(kind.into(), items));
                }
                "Class:"
                | "ObjectProperty:"
                | "DataProperty:"
                | "AnnotationProperty:"
                | "Individual:"
                | "Datatype:" => {
                    let kind = frame.trim_end_matches(':');
                    let x = self.name()?;
                    let decl = if kind == "Individual" {
                        "NamedIndividual"
                    } else {
                        kind
                    };
                    self.axioms.push(Node::App(
                        "Declaration".into(),
                        vec![Node::App(decl.into(), vec![x.clone()])],
                    ));
                    self.frame(kind, &x)?;
                }
                other => {
                    return Err(format!("Manchester Syntax: unknown frame '{other}'"));
                }
            }
        }
        Ok(())
    }

    fn frame(&mut self, kind: &str, x: &Node) -> Result<(), String> {
        let obj = kind == "ObjectProperty";
        let pre = if obj { "Object" } else { "Data" };
        while let Some(sec) = self
            .peek_word()
            .filter(|w| SECTIONS.contains(w))
            .map(str::to_string)
        {
            self.at += 1;
            if sec == "Annotations:" {
                self.annotations(Some(x))?;
                continue;
            }
            if sec == "Characteristics:" {
                let items = self.list(|m| match m.peek().cloned() {
                    Some(MTok::Word(w)) => {
                        m.at += 1;
                        Ok(Node::plain_lit(w))
                    }
                    other => Err(format!("Characteristics: expected a word, found {other:?}")),
                })?;
                for c in items {
                    let Node::Lit { value: c, .. } = c else {
                        continue;
                    };
                    let ax = match (c.as_str(), obj) {
                        ("Functional", _) => format!("Functional{pre}Property"),
                        (other, true) => format!("{other}ObjectProperty"),
                        (other, false) => format!("{other}DataProperty"),
                    };
                    self.axioms.push(Node::App(ax, vec![x.clone()]));
                }
                continue;
            }
            if sec == "Facts:" {
                loop {
                    if self.at >= self.toks.len() || self.at_keyword() {
                        break;
                    }
                    let neg = self.peek_word() == Some("not");
                    if neg {
                        self.at += 1;
                    }
                    let p = self.name()?;
                    let v = match self.peek().cloned() {
                        Some(MTok::Lit {
                            value,
                            datatype,
                            lang,
                        }) => {
                            self.at += 1;
                            Node::Lit {
                                value,
                                datatype: resolve_raw_datatype(datatype, &self.prefixes)?,
                                lang,
                            }
                        }
                        _ => self.name()?,
                    };
                    let ax = if neg {
                        "NegativePropertyAssertion"
                    } else {
                        "PropertyAssertion"
                    };
                    self.axioms
                        .push(Node::App(ax.into(), vec![p, x.clone(), v]));
                    if self.peek() == Some(&MTok::Punct(',')) {
                        self.at += 1;
                    } else {
                        break;
                    }
                }
                continue;
            }
            if sec == "SubPropertyChain:" {
                // `p1 o p2 [o p3 ...]`, several chains separated by commas.
                for chain in self.list(Man::chain)? {
                    self.axioms.push(Node::App(
                        "SubObjectPropertyOf".into(),
                        vec![chain, x.clone()],
                    ));
                }
                continue;
            }
            let items = self.list(Man::desc)?;
            if sec == "HasKey:" && kind == "Class" {
                let mut args = Vec::with_capacity(items.len() + 1);
                args.push(x.clone());
                args.extend(items);
                self.axioms.push(Node::App("HasKey".into(), args));
                continue;
            }
            for mut it in items {
                // Braces with only names (or no members) look like ObjectOneOf
                // to the description parser. A data property range requires literals.
                if sec == "Range:" && kind == "DataProperty" {
                    if let Node::App(ctor, _) = &mut it {
                        if ctor == "ObjectOneOf" {
                            *ctor = "DataOneOf".into();
                        }
                    }
                }
                let ax: Option<(&str, Vec<Node>)> = match (sec.as_str(), kind) {
                    ("SubClassOf:", "Class") => Some(("SubClassOf", vec![x.clone(), it])),
                    ("EquivalentTo:", "Class") => Some(("EquivalentClasses", vec![x.clone(), it])),
                    ("DisjointWith:", "Class") => Some(("DisjointClasses", vec![x.clone(), it])),
                    ("DisjointUnionOf:", "Class") => Some(("DisjointUnion", vec![x.clone(), it])),
                    ("Domain:", _) => Some((
                        if obj {
                            "ObjectPropertyDomain"
                        } else {
                            "DataPropertyDomain"
                        },
                        vec![x.clone(), it],
                    )),
                    ("Range:", _) => Some((
                        if obj {
                            "ObjectPropertyRange"
                        } else {
                            "DataPropertyRange"
                        },
                        vec![x.clone(), it],
                    )),
                    ("SubPropertyOf:", _) => Some((
                        if obj {
                            "SubObjectPropertyOf"
                        } else {
                            "SubDataPropertyOf"
                        },
                        vec![x.clone(), it],
                    )),
                    ("EquivalentTo:", "Datatype") => {
                        Some(("DatatypeDefinition", vec![x.clone(), it]))
                    }
                    ("EquivalentTo:", _) => Some((
                        if obj {
                            "EquivalentObjectProperties"
                        } else {
                            "EquivalentDataProperties"
                        },
                        vec![x.clone(), it],
                    )),
                    ("DisjointWith:", _) => Some((
                        if obj {
                            "DisjointObjectProperties"
                        } else {
                            "DisjointDataProperties"
                        },
                        vec![x.clone(), it],
                    )),
                    ("InverseOf:", _) => Some(("InverseObjectProperties", vec![x.clone(), it])),
                    ("Types:", _) => Some(("ClassAssertion", vec![it, x.clone()])),
                    ("SameAs:", _) => Some(("SameIndividual", vec![x.clone(), it])),
                    ("DifferentFrom:", _) => Some(("DifferentIndividuals", vec![x.clone(), it])),
                    _ => None,
                };
                match ax {
                    Some((k, args)) => self.axioms.push(Node::App(k.into(), args)),
                    None => self.unread.push(format!("{kind} {sec}")),
                }
            }
        }
        Ok(())
    }
}

/// Parses Manchester OWL Syntax into axioms plus the sections it could not place.
pub(crate) fn parse_manchester(text: &str) -> Result<(Vec<Node>, Vec<String>), String> {
    let mut m = Man {
        toks: lex_manchester(text)?,
        at: 0,
        prefixes: standard_prefixes(),
        axioms: Vec::new(),
        unread: Vec::new(),
    };
    m.run()?;
    Ok((m.axioms, m.unread))
}

// ---------------------------------------------------------------- axioms -> triples

struct Emit {
    triples: Vec<Triple>,
    blanks: usize,
    /// Axiom kinds with no RDF form here, in file order with their counts.
    unread: Vec<(String, usize)>,
}

fn owl(l: &str) -> String {
    format!("{OWL}{l}")
}

impl Emit {
    fn blank(&mut self) -> Term {
        self.blanks += 1;
        Term::Blank(format!("o{}", self.blanks))
    }

    fn add(&mut self, s: Term, p: String, o: Term) {
        self.triples.push((s, p, o));
    }

    fn not_read(&mut self, kind: &str) {
        match self.unread.iter_mut().find(|(k, _)| k == kind) {
            Some((_, n)) => *n += 1,
            None => self.unread.push((kind.to_string(), 1)),
        }
    }

    fn list(&mut self, items: Vec<Term>) -> Term {
        let mut rest = Term::Iri(format!("{RDF}nil"));
        for item in items.into_iter().rev() {
            let cell = self.blank();
            self.add(cell.clone(), format!("{RDF}first"), item);
            self.add(cell.clone(), format!("{RDF}rest"), rest);
            rest = cell;
        }
        rest
    }

    /// A class expression, data range, property expression or value as an RDF term.
    fn term(&mut self, n: &Node) -> Term {
        match n {
            Node::Iri(i) => Term::Iri(i.clone()),
            Node::Lit {
                value,
                datatype,
                lang,
            } => Term::literal(value.clone(), datatype.clone(), lang.clone()),
            Node::Anon(a) => Term::Blank(format!("a{a}")),
            Node::App(k, args) => self.expression(k, args),
        }
    }

    fn restriction(&mut self, prop: &Node, parts: Vec<(&str, Term)>) -> Term {
        let b = self.blank();
        self.add(
            b.clone(),
            format!("{RDF}type"),
            Term::Iri(owl("Restriction")),
        );
        let p = self.term(prop);
        self.add(b.clone(), owl("onProperty"), p);
        for (k, v) in parts {
            self.add(b.clone(), owl(k), v);
        }
        b
    }

    fn expression(&mut self, k: &str, args: &[Node]) -> Term {
        let arg = |i: usize| args.get(i).cloned().unwrap_or_else(|| Node::plain_lit(""));
        match k {
            "ObjectSomeValuesFrom" | "DataSomeValuesFrom" => {
                let f = self.term(&arg(1));
                self.restriction(&arg(0), vec![("someValuesFrom", f)])
            }
            "ObjectAllValuesFrom" | "DataAllValuesFrom" => {
                let f = self.term(&arg(1));
                self.restriction(&arg(0), vec![("allValuesFrom", f)])
            }
            "ObjectHasValue" | "DataHasValue" => {
                let f = self.term(&arg(1));
                self.restriction(&arg(0), vec![("hasValue", f)])
            }
            "ObjectHasSelf" => self.restriction(
                &arg(0),
                vec![(
                    "hasSelf",
                    Term::literal("true", Some(format!("{XSD}boolean")), None),
                )],
            ),
            "ObjectMinCardinality"
            | "ObjectMaxCardinality"
            | "ObjectExactCardinality"
            | "DataMinCardinality"
            | "DataMaxCardinality"
            | "DataExactCardinality" => {
                let n = self.term(&arg(0));
                let qualified = args.len() > 2;
                let base = match &k[k.len() - 14..] {
                    "MinCardinality" => "min",
                    "MaxCardinality" => "max",
                    _ => "",
                };
                let card = match (base, qualified) {
                    ("", false) => "cardinality".to_string(),
                    ("", true) => "qualifiedCardinality".to_string(),
                    (b, false) => format!("{b}Cardinality"),
                    (b, true) => format!("{b}QualifiedCardinality"),
                };
                let mut parts = vec![(card, n)];
                if qualified {
                    let f = self.term(&arg(2));
                    let on = if k.starts_with("Data") {
                        "onDataRange"
                    } else {
                        "onClass"
                    };
                    parts.push((on.to_string(), f));
                }
                let parts: Vec<(&str, Term)> =
                    parts.iter().map(|(a, b)| (a.as_str(), b.clone())).collect();
                self.restriction(&arg(1), parts)
            }
            "ObjectIntersectionOf"
            | "ObjectUnionOf"
            | "ObjectOneOf"
            | "DataIntersectionOf"
            | "DataUnionOf"
            | "DataOneOf" => {
                let items: Vec<Term> = args.iter().map(|a| self.term(a)).collect();
                let l = self.list(items);
                let b = self.blank();
                let ty = if k.starts_with("Data") {
                    format!("{RDFS}Datatype")
                } else {
                    owl("Class")
                };
                self.add(b.clone(), format!("{RDF}type"), Term::Iri(ty));
                let pred = if k.ends_with("IntersectionOf") {
                    "intersectionOf"
                } else if k.ends_with("UnionOf") {
                    "unionOf"
                } else {
                    "oneOf"
                };
                self.add(b.clone(), owl(pred), l);
                b
            }
            "ObjectComplementOf" | "DataComplementOf" => {
                let c = self.term(&arg(0));
                let b = self.blank();
                let pred = if k.starts_with("Data") {
                    "datatypeComplementOf"
                } else {
                    "complementOf"
                };
                self.add(b.clone(), owl(pred), c);
                b
            }
            "ObjectInverseOf" => {
                let p = self.term(&arg(0));
                let b = self.blank();
                self.add(b.clone(), owl("inverseOf"), p);
                b
            }
            "DatatypeRestriction" => {
                let d = self.term(&arg(0));
                let b = self.blank();
                self.add(b.clone(), owl("onDatatype"), d);
                self.add(b.clone(), owl("withRestrictions"), Term::plain_literal(""));
                b
            }
            other => {
                self.not_read(other);
                self.blank()
            }
        }
    }

    fn axiom(&mut self, n: &Node) {
        let Node::App(k, args) = n else { return };
        // Axiom annotations come first and say nothing about the data.
        let args: Vec<Node> = args
            .iter()
            .filter(|a| !matches!(a, Node::App(k, _) if k == "Annotation"))
            .cloned()
            .collect();
        let ty = format!("{RDF}type");
        let empty = Node::plain_lit("");
        let t = |e: &mut Emit, i: usize| e.term(args.get(i).unwrap_or(&empty));
        let pair = |e: &mut Emit, pred: &str| {
            for w in args.windows(2) {
                let (a, b) = (e.term(&w[0]), e.term(&w[1]));
                e.add(a, pred.to_string(), b);
            }
        };
        match k.as_str() {
            "Declaration" => {
                if let Some(Node::App(kind, inner)) = args.first() {
                    let class = match kind.as_str() {
                        "Class" => owl("Class"),
                        "ObjectProperty" => owl("ObjectProperty"),
                        "DataProperty" => owl("DatatypeProperty"),
                        "AnnotationProperty" => owl("AnnotationProperty"),
                        "NamedIndividual" => owl("NamedIndividual"),
                        _ => format!("{RDFS}Datatype"),
                    };
                    if let Some(x) = inner.first() {
                        let x = self.term(x);
                        self.add(x, ty, Term::Iri(class));
                    }
                }
            }
            "SubClassOf" => {
                let (a, b) = (t(self, 0), t(self, 1));
                self.add(a, format!("{RDFS}subClassOf"), b);
            }
            "EquivalentClasses" => pair(self, &owl("equivalentClass")),
            "DisjointClasses" if args.len() == 2 => pair(self, &owl("disjointWith")),
            "DisjointClasses" => {
                let items: Vec<Term> = args.iter().map(|a| self.term(a)).collect();
                let l = self.list(items);
                let b = self.blank();
                self.add(b.clone(), ty, Term::Iri(owl("AllDisjointClasses")));
                self.add(b, owl("members"), l);
            }
            "DisjointUnion" => {
                let c = t(self, 0);
                let items: Vec<Term> = args[1..].iter().map(|a| self.term(a)).collect();
                let l = self.list(items);
                self.add(c, owl("disjointUnionOf"), l);
            }
            "SubObjectPropertyOf" | "SubDataPropertyOf" | "SubAnnotationPropertyOf" => {
                if matches!(args.first(), Some(Node::App(k, _)) if k == "ObjectPropertyChain") {
                    let Some(Node::App(_, chain)) = args.first() else {
                        return;
                    };
                    let items: Vec<Term> = chain.iter().map(|a| self.term(a)).collect();
                    let l = self.list(items);
                    let p = t(self, 1);
                    self.add(p, owl("propertyChainAxiom"), l);
                } else {
                    let (a, b) = (t(self, 0), t(self, 1));
                    self.add(a, format!("{RDFS}subPropertyOf"), b);
                }
            }
            "EquivalentObjectProperties" | "EquivalentDataProperties" => {
                pair(self, &owl("equivalentProperty"))
            }
            "DisjointObjectProperties" | "DisjointDataProperties" if args.len() == 2 => {
                pair(self, &owl("propertyDisjointWith"))
            }
            // Every pair is disjoint, so three or more take one axiom over all of them.
            "DisjointObjectProperties" | "DisjointDataProperties" => {
                let items: Vec<Term> = args.iter().map(|a| self.term(a)).collect();
                let l = self.list(items);
                let b = self.blank();
                self.add(b.clone(), ty, Term::Iri(owl("AllDisjointProperties")));
                self.add(b, owl("members"), l);
            }
            "InverseObjectProperties" => pair(self, &owl("inverseOf")),
            "ObjectPropertyDomain" | "DataPropertyDomain" | "AnnotationPropertyDomain" => {
                let (a, b) = (t(self, 0), t(self, 1));
                self.add(a, format!("{RDFS}domain"), b);
            }
            "ObjectPropertyRange" | "DataPropertyRange" | "AnnotationPropertyRange" => {
                let (a, b) = (t(self, 0), t(self, 1));
                self.add(a, format!("{RDFS}range"), b);
            }
            "FunctionalObjectProperty" | "FunctionalDataProperty" => {
                let p = t(self, 0);
                self.add(p, ty, Term::Iri(owl("FunctionalProperty")));
            }
            "InverseFunctionalObjectProperty"
            | "TransitiveObjectProperty"
            | "SymmetricObjectProperty"
            | "AsymmetricObjectProperty"
            | "ReflexiveObjectProperty"
            | "IrreflexiveObjectProperty" => {
                let p = t(self, 0);
                let c = k.trim_end_matches("ObjectProperty");
                self.add(p, ty, Term::Iri(owl(&format!("{c}Property"))));
            }
            "HasKey" => {
                let c = t(self, 0);
                let mut props = Vec::new();
                for a in &args[1..] {
                    match a {
                        Node::App(g, inner) if g.is_empty() => {
                            props.extend(inner.iter().map(|i| self.term(i)))
                        }
                        other => props.push(self.term(other)),
                    }
                }
                let l = self.list(props);
                self.add(c, owl("hasKey"), l);
            }
            "AnnotationAssertion" => {
                let p = match args.first() {
                    Some(Node::Iri(i)) => i.clone(),
                    _ => return,
                };
                let (s, o) = (t(self, 1), t(self, 2));
                self.add(s, p, o);
            }
            "ClassAssertion" => {
                let (c, i) = (t(self, 0), t(self, 1));
                self.add(i, ty, c);
            }
            "ObjectPropertyAssertion" | "DataPropertyAssertion" | "PropertyAssertion" => {
                let p = match args.first() {
                    Some(Node::Iri(i)) => i.clone(),
                    _ => return,
                };
                let (s, o) = (t(self, 1), t(self, 2));
                self.add(s, p, o);
            }
            "SameIndividual" => pair(self, &owl("sameAs")),
            "DifferentIndividuals" if args.len() == 2 => pair(self, &owl("differentFrom")),
            // Not transitive, so three or more take one axiom over all of them.
            "DifferentIndividuals" => {
                let items: Vec<Term> = args.iter().map(|a| self.term(a)).collect();
                let l = self.list(items);
                let b = self.blank();
                self.add(b.clone(), ty, Term::Iri(owl("AllDifferent")));
                self.add(b, owl("distinctMembers"), l);
            }
            "DatatypeDefinition" => {
                let (a, b) = (t(self, 0), t(self, 1));
                self.add(a, owl("equivalentClass"), b);
            }
            other => self.not_read(other),
        }
    }
}

/// The RDF triples of `axioms`, plus one warning per axiom kind with no RDF form here.
pub(crate) fn axioms_to_triples(axioms: &[Node], syntax: &str) -> (Vec<Triple>, Vec<String>) {
    let mut e = Emit {
        triples: Vec::new(),
        blanks: 0,
        unread: Vec::new(),
    };
    for a in axioms {
        e.axiom(a);
    }
    let warnings = e
        .unread
        .into_iter()
        .map(|(k, n)| format!("{syntax} schema: {k} not read ({n})"))
        .collect();
    (e.triples, warnings)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn functional_syntax_maps_to_rdf() {
        let ofn = r##"Prefix(:=<http://ex.org/o#>)
Ontology(<http://ex.org/o>
  Declaration(Class(:A))
  SubClassOf(:A ObjectSomeValuesFrom(:p :B))
  HasKey(:A () (:k))
)"##;
        let ax = parse_functional(ofn).unwrap();
        let (t, w) = axioms_to_triples(&ax, "OWL Functional Syntax");
        assert!(w.is_empty(), "{w:?}");
        assert!(t
            .iter()
            .any(|(_, p, o)| p == &owl("someValuesFrom")
                && *o == Term::Iri("http://ex.org/o#B".into())));
        assert!(t.iter().any(|(_, p, _)| p == &owl("hasKey")));
    }

    #[test]
    fn manchester_reads_frames_and_restrictions() {
        let omn = r##"Prefix: : <http://ex.org/o#>
Class: A
    SubClassOf: p min 1 B, B and not C
ObjectProperty: p
    Characteristics: Functional
"##;
        let (ax, unread) = parse_manchester(omn).unwrap();
        assert!(unread.is_empty());
        assert!(ax
            .iter()
            .any(|a| matches!(a, Node::App(k, args) if k == "SubClassOf"
            && matches!(&args[1], Node::App(r, _) if r == "ObjectMinCardinality"))));
        assert!(ax
            .iter()
            .any(|a| matches!(a, Node::App(k, _) if k == "FunctionalObjectProperty")));
    }

    #[test]
    fn functional_owlxml_manchester_preserve_literals_and_object_one_of() {
        // Functional Syntax
        let ofn = r##"Prefix(:=<http://ex.org/o#>)
Prefix(xsd:=<http://www.w3.org/2001/XMLSchema#>)
Prefix(rdfs:=<http://www.w3.org/2000/01/rdf-schema#>)
Ontology(<http://ex.org/o>
  Declaration(Class(:Sugar))
  Declaration(DataProperty(:rank))
  AnnotationAssertion(rdfs:comment :Sugar "Sucre"@FR)
  AnnotationAssertion(rdfs:comment :Sugar "Sugar"@en)
  EquivalentClasses(:Sugar ObjectOneOf(:Dry :Sweet))
  DataPropertyDomain(:rank :Sugar)
  DataPropertyRange(:rank DataOneOf("1"^^xsd:integer "2"^^xsd:integer))
)"##;
        let ax = parse_functional(ofn).unwrap();
        let (triples, w1) = axioms_to_triples(&ax, "OWL Functional Syntax");
        assert!(w1.is_empty(), "{w1:?}");
        let (s, w2) = super::super::turtle::schema_from_triples(triples, "OWL Functional").unwrap();
        assert!(w2.is_empty(), "{w2:?}");
        let sugar = s.entity_types.iter().find(|e| e.name == "Sugar").unwrap();
        assert_eq!(sugar.description.as_deref(), Some("Sugar"));
        assert_eq!(
            sugar.properties["name"].enum_values,
            Some(vec!["Dry".into(), "Sweet".into()])
        );
        assert_eq!(sugar.properties["rank"].prop_type, "integer");

        // OWL/XML
        let owx = r##"<Ontology xmlns="http://www.w3.org/2002/07/owl#" ontologyIRI="http://ex.org/o">
  <Prefix name="" IRI="http://ex.org/o#"/>
  <Prefix name="xsd" IRI="http://www.w3.org/2001/XMLSchema#"/>
  <Prefix name="rdfs" IRI="http://www.w3.org/2000/01/rdf-schema#"/>
  <Declaration><Class IRI="#Sugar"/></Declaration>
  <Declaration><DataProperty IRI="#rank"/></Declaration>
  <AnnotationAssertion>
    <AnnotationProperty abbreviatedIRI="rdfs:comment"/>
    <IRI>#Sugar</IRI>
    <Literal xml:lang="fr">Sucre</Literal>
  </AnnotationAssertion>
  <AnnotationAssertion>
    <AnnotationProperty abbreviatedIRI="rdfs:comment"/>
    <IRI>#Sugar</IRI>
    <Literal xml:lang="EN">Sugar</Literal>
  </AnnotationAssertion>
  <EquivalentClasses>
    <Class IRI="#Sugar"/>
    <ObjectOneOf><NamedIndividual IRI="#Dry"/><NamedIndividual IRI="#Sweet"/></ObjectOneOf>
  </EquivalentClasses>
  <DataPropertyDomain><DataProperty IRI="#rank"/><Class IRI="#Sugar"/></DataPropertyDomain>
  <DataPropertyRange>
    <DataProperty IRI="#rank"/>
    <DataOneOf>
      <Literal datatypeIRI="http://www.w3.org/2001/XMLSchema#integer">1</Literal>
      <Literal datatypeIRI="http://www.w3.org/2001/XMLSchema#integer">2</Literal>
    </DataOneOf>
  </DataPropertyRange>
</Ontology>"##;
        let (ax, _) = parse_owl_xml(owx).unwrap();
        let (triples, w1) = axioms_to_triples(&ax, "OWL/XML");
        assert!(w1.is_empty(), "{w1:?}");
        let (s, w2) = super::super::turtle::schema_from_triples(triples, "OWL/XML").unwrap();
        assert!(w2.is_empty(), "{w2:?}");
        let sugar = s.entity_types.iter().find(|e| e.name == "Sugar").unwrap();
        assert_eq!(sugar.description.as_deref(), Some("Sugar"));
        assert_eq!(
            sugar.properties["name"].enum_values,
            Some(vec!["Dry".into(), "Sweet".into()])
        );
        assert_eq!(sugar.properties["rank"].prop_type, "integer");

        // Manchester Syntax
        let omn = r##"Prefix: : <http://ex.org/o#>
Prefix: xsd: <http://www.w3.org/2001/XMLSchema#>
Prefix: rdfs: <http://www.w3.org/2000/01/rdf-schema#>
Class: Sugar
    Annotations: rdfs:comment "Sucre"@fr, rdfs:comment "Sugar"@en
    EquivalentTo: {Dry, Sweet}
DataProperty: rank
    Domain: Sugar
    Range: {"1"^^xsd:integer, "2"^^xsd:integer}
"##;
        let (ax, unread) = parse_manchester(omn).unwrap();
        assert!(unread.is_empty(), "{unread:?}");
        let (triples, w1) = axioms_to_triples(&ax, "Manchester");
        assert!(w1.is_empty(), "{w1:?}");
        let (s, w2) = super::super::turtle::schema_from_triples(triples, "Manchester").unwrap();
        assert!(w2.is_empty(), "{w2:?}");
        let sugar = s.entity_types.iter().find(|e| e.name == "Sugar").unwrap();
        assert_eq!(sugar.description.as_deref(), Some("Sugar"));
        assert_eq!(
            sugar.properties["name"].enum_values,
            Some(vec!["Dry".into(), "Sweet".into()])
        );
        assert_eq!(sugar.properties["rank"].prop_type, "integer");
    }

    fn kin_schema(triples: Vec<Triple>) -> (crate::schema::OntologySchema, Vec<String>) {
        crate::schema::turtle::schema_from_triples(triples, "test").unwrap()
    }

    #[test]
    fn manchester_sub_property_chains_become_rdf_lists() {
        let omn = r##"Prefix: : <http://ex.org/k#>
Ontology: <http://ex.org/k>
Class: Person
ObjectProperty: p
    Domain: Person
ObjectProperty: q
    Domain: Person
ObjectProperty: s
    Domain: Person
ObjectProperty: r
    Domain: Person
    SubPropertyChain: p o q, p o q o s
    Characteristics: Asymmetric
"##;
        let (ax, unread) = parse_manchester(omn).unwrap();
        assert!(unread.is_empty(), "{unread:?}");
        let (t, w) = axioms_to_triples(&ax, "Manchester Syntax");
        assert!(w.is_empty(), "{w:?}");
        let chains: Vec<&Term> = t
            .iter()
            .filter(|(_, p, _)| *p == owl("propertyChainAxiom"))
            .map(|(.., o)| o)
            .collect();
        assert_eq!(chains.len(), 2);
        assert!(chains.iter().all(|o| matches!(o, Term::Blank(_))));
        let (s, w) = kin_schema(t);
        assert!(w.is_empty(), "{w:?}");
        let chains: Vec<Vec<&str>> = s
            .constraints
            .iter()
            .filter(|c| c.kind == "property_chain")
            .map(|c| c.chain())
            .collect();
        assert_eq!(chains, [vec!["P", "Q"], vec!["P", "Q", "S"]]);
        assert!(s
            .constraints
            .iter()
            .any(|c| c.kind == "asymmetric" && c.target == "R"));
    }

    #[test]
    fn three_or_more_disjoint_properties_keep_every_pair() {
        let ofn = r##"Prefix(:=<http://ex.org/k#>)
Ontology(<http://ex.org/k>
  Declaration(Class(:A))
  Declaration(ObjectProperty(:a)) Declaration(ObjectProperty(:b)) Declaration(ObjectProperty(:c))
  ObjectPropertyDomain(:a :A) ObjectPropertyDomain(:b :A) ObjectPropertyDomain(:c :A)
  DisjointObjectProperties(:a :b :c)
)"##;
        let owx = r##"<?xml version="1.0"?>
<Ontology xmlns="http://www.w3.org/2002/07/owl#" xml:base="http://ex.org/k" ontologyIRI="http://ex.org/k">
  <Declaration><Class IRI="#A"/></Declaration>
  <Declaration><ObjectProperty IRI="#a"/></Declaration>
  <Declaration><ObjectProperty IRI="#b"/></Declaration>
  <Declaration><ObjectProperty IRI="#c"/></Declaration>
  <ObjectPropertyDomain><ObjectProperty IRI="#a"/><Class IRI="#A"/></ObjectPropertyDomain>
  <ObjectPropertyDomain><ObjectProperty IRI="#b"/><Class IRI="#A"/></ObjectPropertyDomain>
  <ObjectPropertyDomain><ObjectProperty IRI="#c"/><Class IRI="#A"/></ObjectPropertyDomain>
  <DisjointObjectProperties>
    <ObjectProperty IRI="#a"/><ObjectProperty IRI="#b"/><ObjectProperty IRI="#c"/>
  </DisjointObjectProperties>
</Ontology>"##;
        for (syntax, ax) in [
            ("OWL Functional Syntax", parse_functional(ofn).unwrap()),
            ("OWL/XML", parse_owl_xml(owx).unwrap().0),
        ] {
            let (t, w) = axioms_to_triples(&ax, syntax);
            assert!(w.is_empty(), "{w:?}");
            assert!(t.iter().any(|(_, p, o)| *p == format!("{RDF}type")
                && *o == Term::Iri(owl("AllDisjointProperties"))));
            assert!(!t.iter().any(|(_, p, _)| *p == owl("propertyDisjointWith")));
            let (s, w) = kin_schema(t);
            assert!(w.is_empty(), "{w:?}");
            // (a, c) is kept: windows(2) used to drop it.
            assert!(s.are_relations_disjoint("A", "C"));
            assert!(s.are_relations_disjoint("A", "B"));
            assert!(s.are_relations_disjoint("B", "C"));
        }
        let omn = r##"Prefix: : <http://ex.org/k#>
Ontology: <http://ex.org/k>
Class: X
ObjectProperty: a
    Domain: X
ObjectProperty: b
    Domain: X
    DisjointWith: a
ObjectProperty: c
    Domain: X
DisjointProperties: a, b, c
"##;
        let (ax, _) = parse_manchester(omn).unwrap();
        let (t, w) = axioms_to_triples(&ax, "Manchester Syntax");
        assert!(w.is_empty(), "{w:?}");
        let (s, w) = kin_schema(t);
        assert!(w.is_empty(), "{w:?}");
        assert!(s.are_relations_disjoint("C", "A"));
        let b = s.relation_types.iter().find(|r| r.name == "B").unwrap();
        // `DisjointWith: a` and the frame both say (b, a); it is written once.
        assert_eq!(b.disjoint_with, ["A", "C"]);
    }
}
