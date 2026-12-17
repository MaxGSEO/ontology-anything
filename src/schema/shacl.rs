//! SHACL shapes (`sh:NodeShape`) in a schema file, read into the same schema as OWL, and
//! the schema's value rules written back as shapes.
//!
//! Read: a node shape's targets are its `sh:targetClass` classes, or the shape itself when
//! it is also an `rdfs:Class` / `owl:Class`. Each `sh:property` block whose `sh:path` is a
//! property IRI (or `[ sh:inversePath p ]`) becomes:
//!
//! * a property of the target type: `sh:datatype` sets its type, `sh:minCount` of one or
//!   more makes it `required`, `sh:maxCount 1` is the single value it already holds,
//!   `sh:in` sets `enum_values`, `sh:pattern` (with `sh:flags`) a `pattern` constraint,
//!   `sh:minInclusive` / `sh:maxInclusive` / `sh:minExclusive` / `sh:maxExclusive` /
//!   `sh:minLength` / `sh:maxLength` a `range` constraint, `sh:lessThan` /
//!   `sh:lessThanOrEquals` a `less_than` constraint, `sh:description` or `sh:name` its
//!   description;
//! * or a relation, when the path is an object property or the block has `sh:class` /
//!   `sh:node` / `sh:qualifiedValueShape`: the class is the far end, `sh:maxCount 1` on
//!   the near end is a `many_to_one` (inverse path: `one_to_many`) cardinality, other
//!   counts a `relation_count` constraint, and `sh:qualifiedValueShape [ sh:class C ]`
//!   (or `[ sh:node S ]` with `S` targeting `C`) with `sh:qualifiedMinCount` /
//!   `sh:qualifiedMaxCount` a `relation_count` constraint with `class: C`.
//!
//! When a shape gives a type that differs from the OWL definition in the same file, the
//! OWL definition is kept and the clash is a warning. Rules a schema cannot hold are
//! reported by kind, count and shape: `sh:or`, `sh:xone`, `sh:and`, `sh:not`, `sh:closed`,
//! `sh:qualifiedValueShapesDisjoint` and a qualified shape that is more than a class,
//! complex paths (sequences, `sh:alternativePath`, `sh:zeroOrMorePath`,
//! `sh:oneOrMorePath`, `sh:zeroOrOnePath`, nested inverse paths), `sh:sparql` and other
//! targets. Meta Ontology Lean (MOL-95, `f97976a`) checks every SHACL Core rule among
//! them, so the warning says so.
//!
//! Write: [`property_shapes`] lists the rules SHACL carries, one `sh:property` block each,
//! so the Turtle and JSON-LD writers emit the same shapes and a reader gets the same list.
//! A pattern's leading inline flags (`(?i)`) move to `sh:flags`, and [`xpath_unread`]
//! names the syntax MOL's XPath regex does not read, which the writers warn about.

use serde::Serialize;
use serde_json::{json, Map, Number, Value};
use std::collections::{BTreeMap, HashMap, HashSet};
use tracing::debug;

use super::turtle::{
    list_items, local_name, to_snake, upper_snake, xsd_type, Term, Triple, OWL, RDF, RDFS, SH, XSD,
};
use super::{
    constraint_pattern, Cardinality, ConstraintKind, EntityTypeDef, OntologySchema, PropertyDef,
    RelationTypeDef, SchemaConstraint,
};

fn sh(l: &str) -> String {
    format!("{SH}{l}")
}

/// Triples indexed by subject.
struct Graph<'a> {
    triples: &'a [Triple],
    by_subject: HashMap<&'a Term, Vec<usize>>,
}

impl<'a> Graph<'a> {
    fn new(triples: &'a [Triple]) -> Self {
        let mut by_subject: HashMap<&Term, Vec<usize>> = HashMap::new();
        for (i, (s, ..)) in triples.iter().enumerate() {
            by_subject.entry(s).or_default().push(i);
        }
        Self {
            triples,
            by_subject,
        }
    }

    /// `(triple index, object)` of every `s p ?o`.
    fn of(&self, s: &Term, p: &str) -> Vec<(usize, &'a Term)> {
        self.by_subject
            .get(s)
            .map(|v| {
                v.iter()
                    .filter(|&&i| self.triples[i].1 == p)
                    .map(|&i| (i, &self.triples[i].2))
                    .collect()
            })
            .unwrap_or_default()
    }

    fn first(&self, s: &Term, p: &str) -> Option<(usize, &'a Term)> {
        self.of(s, p).into_iter().next()
    }

    fn has_type(&self, s: &Term, ty: &str) -> bool {
        self.of(s, &format!("{RDF}type"))
            .iter()
            .any(|(_, o)| matches!(o, Term::Iri(i) if i == ty))
    }

    fn is_class(&self, s: &Term) -> bool {
        self.has_type(s, &format!("{OWL}Class")) || self.has_type(s, &format!("{RDFS}Class"))
    }
}

fn iri(t: &Term) -> Option<&str> {
    match t {
        Term::Iri(i) => Some(i),
        _ => None,
    }
}

fn literal(t: &Term) -> Option<&str> {
    match t {
        Term::Literal { value, .. } => Some(value),
        _ => None,
    }
}

fn label(t: &Term) -> String {
    match t {
        Term::Iri(i) => local_name(i),
        _ => "an anonymous shape".into(),
    }
}

/// Node shapes in file order: typed `sh:NodeShape`, with a `sh:targetClass`, or a class
/// that carries `sh:property` (an implicit class target).
fn node_shapes(g: &Graph) -> Vec<Term> {
    let (rdf_type, node_shape) = (format!("{RDF}type"), sh("NodeShape"));
    let (target_class, property) = (sh("targetClass"), sh("property"));
    let mut out: Vec<Term> = Vec::new();
    for (s, p, o) in g.triples {
        let shape = (*p == rdf_type && iri(o) == Some(node_shape.as_str()))
            || *p == target_class
            || (*p == property && g.is_class(s));
        if shape && !out.contains(s) {
            out.push(s.clone());
        }
    }
    out
}

fn deactivated(g: &Graph, shape: &Term) -> bool {
    g.of(shape, &sh("deactivated"))
        .iter()
        .any(|(_, o)| literal(o) == Some("true"))
}

/// The class IRIs a shape targets.
fn target_iris(g: &Graph, shape: &Term) -> Vec<(Option<usize>, String)> {
    let mut out: Vec<(Option<usize>, String)> = g
        .of(shape, &sh("targetClass"))
        .into_iter()
        .filter_map(|(i, o)| iri(o).map(|c| (Some(i), c.to_string())))
        .collect();
    if let Term::Iri(s) = shape {
        if g.is_class(shape) {
            out.push((None, s.clone()));
        }
    }
    out
}

/// `(path IRI, inverse)` of a property block with a predicate or `sh:inversePath` path.
fn simple_path(g: &Graph, block: &Term) -> Option<(usize, Option<usize>, String, bool)> {
    let (pi, path) = g.first(block, &sh("path"))?;
    match path {
        Term::Iri(p) => Some((pi, None, p.clone(), false)),
        Term::Blank(_) => {
            let (ii, inv) = g.first(path, &sh("inversePath"))?;
            let inv = iri(inv)?;
            // Nothing else on the path node: a sequence or alternative path is not read.
            (g.by_subject.get(path).map_or(0, Vec::len) == 1)
                .then(|| (pi, Some(ii), inv.to_string(), true))
        }
        _ => None,
    }
}

const SKIPPED_CLASSES: &[&str] = &[
    "http://www.w3.org/2002/07/owl#Thing",
    "http://www.w3.org/2000/01/rdf-schema#Resource",
];

/// Classes the shapes name (`sh:targetClass`, `sh:class` in a property block) that the
/// schema should declare, so a SHACL-only file still has its types. A class another one
/// declares as equivalent (`owl:equivalentClass`, `owl:sameAs`) is left to that one.
pub(crate) fn shape_classes(triples: &[Triple]) -> Vec<String> {
    let g = Graph::new(triples);
    let aliases: HashSet<&str> = triples
        .iter()
        .filter(|(_, p, _)| *p == format!("{OWL}equivalentClass") || *p == format!("{OWL}sameAs"))
        .filter_map(|(_, _, o)| iri(o))
        .collect();
    let mut out: Vec<String> = Vec::new();
    let mut add = |c: &str| {
        if !aliases.contains(c) && !SKIPPED_CLASSES.contains(&c) && !out.iter().any(|x| x == c) {
            out.push(c.to_string());
        }
    };
    for shape in node_shapes(&g) {
        if deactivated(&g, &shape) {
            continue;
        }
        for (_, c) in target_iris(&g, &shape) {
            add(&c);
        }
        for (_, block) in g.of(&shape, &sh("property")) {
            if let Some((_, c)) = g.first(block, &sh("class")) {
                if let Some(c) = iri(c) {
                    add(c);
                }
            }
            if let Some(q) = qualified_of(&g, block) {
                add(&q.class);
            }
        }
    }
    out
}

/// A `sh:qualifiedValueShape` the schema can hold: a class (`[ sh:class C ]`, or
/// `[ sh:node S ]` with `S` targeting `C`) and the qualified counts.
struct Qualified {
    /// Triples of the qualified rule, read once it maps.
    triples: Vec<usize>,
    class: String,
    min: Option<u64>,
    max: Option<u64>,
}

/// The qualified count rule of a property block, when it is only a class with counts.
/// `sh:qualifiedValueShapesDisjoint true`, a qualified shape with more than a class, and
/// one without counts give `None`, so they stay unread and are warned about.
fn qualified_of(g: &Graph, block: &Term) -> Option<Qualified> {
    let (qi, q) = g.first(block, &sh("qualifiedValueShape"))?;
    let mut triples = vec![qi];
    let rdf_type = format!("{RDF}type");
    let mut class: Option<String> = None;
    for &i in g.by_subject.get(q).map(Vec::as_slice).unwrap_or_default() {
        let (_, p, o) = &g.triples[i];
        let typed = *p == rdf_type && iri(o) == Some(sh("NodeShape").as_str());
        if !typed {
            // Anything but one `sh:class` / `sh:node` is more than the schema can hold.
            class = match class {
                None if *p == sh("class") => Some(iri(o)?.to_string()),
                None if *p == sh("node") => Some(target_iris(g, o).into_iter().next()?.1),
                _ => return None,
            };
        }
        triples.push(i);
    }
    let class = class?;
    if let Some((i, o)) = g.first(block, &sh("qualifiedValueShapesDisjoint")) {
        if literal(o) != Some("false") {
            return None;
        }
        triples.push(i);
    }
    let count = |facet: &str, triples: &mut Vec<usize>| -> Option<Option<u64>> {
        match g.first(block, &sh(facet)) {
            None => Some(None),
            Some((i, o)) => {
                triples.push(i);
                Some(Some(count_of(o)?))
            }
        }
    };
    let min = count("qualifiedMinCount", &mut triples)?.filter(|n| *n > 0);
    let max = count("qualifiedMaxCount", &mut triples)?;
    if min.is_none() && max.is_none() {
        return None;
    }
    Some(Qualified {
        triples,
        class,
        min,
        max,
    })
}

/// What a complex `sh:path` is: `sequence`, `sh:alternativePath`, `sh:zeroOrMorePath`...
fn path_kind(g: &Graph, path: &Term) -> String {
    if g.first(path, &format!("{RDF}first")).is_some() {
        return "sequence".into();
    }
    g.by_subject
        .get(path)
        .and_then(|v| {
            v.iter()
                .find_map(|&i| g.triples[i].1.strip_prefix(SH).map(|l| format!("sh:{l}")))
        })
        .map(|k| {
            if k == "sh:inversePath" {
                "nested sh:inversePath".into()
            } else {
                k
            }
        })
        .unwrap_or_else(|| "unknown path".into())
}

/// SHACL Core rules Meta Ontology Lean checks (MOL-95) that a schema cannot hold.
const MOL_CHECKS: &[&str] = &[
    "sh:or",
    "sh:and",
    "sh:not",
    "sh:xone",
    "sh:closed",
    "sh:ignoredProperties",
    "sh:qualifiedValueShape",
    "sh:qualifiedMinCount",
    "sh:qualifiedMaxCount",
    "sh:qualifiedValueShapesDisjoint",
    "sh:lessThan",
    "sh:lessThanOrEquals",
    "sh:equals",
    "sh:disjoint",
    "sh:hasValue",
    "sh:languageIn",
    "sh:uniqueLang",
];

/// What [`read_shapes`] did, for the log and `meta.warnings`.
pub(crate) struct ShaclRead {
    pub shapes: usize,
    pub mapped: usize,
    pub not_read: usize,
    pub warnings: Vec<String>,
}

fn class_at(iri: &str, ets: &[EntityTypeDef]) -> Option<usize> {
    ets.iter()
        .position(|e| e.iri.as_deref() == Some(iri) || e.same_as.iter().any(|s| s == iri))
}

/// `ty` and its parents, nearest first.
fn lineage(ets: &[EntityTypeDef], ty: usize) -> Vec<usize> {
    let mut out = vec![ty];
    while let Some(p) = ets[*out.last().unwrap()].subclass_of.as_deref() {
        match ets.iter().position(|e| e.name == p) {
            Some(i) if !out.contains(&i) => out.push(i),
            _ => break,
        }
    }
    out
}

fn is_a(ets: &[EntityTypeDef], ty: &str, ancestor: &str) -> bool {
    ty == ancestor
        || ets
            .iter()
            .position(|e| e.name == ty)
            .is_some_and(|i| lineage(ets, i).iter().any(|&a| ets[a].name == ancestor))
}

/// A literal as JSON: integers and decimals as numbers, anything else as text.
fn literal_json(t: &Term) -> Option<Value> {
    let Term::Literal {
        value, datatype, ..
    } = t
    else {
        return None;
    };
    let v = value.trim();
    let kind = datatype.as_deref().and_then(|d| d.strip_prefix(XSD));
    let num = match kind {
        Some(k) if xsd_type(&format!("{XSD}{k}")) == Some("integer") => {
            v.parse::<i64>().ok().map(Number::from)
        }
        Some("decimal" | "double" | "float") => v.parse::<f64>().ok().and_then(Number::from_f64),
        _ => None,
    };
    Some(num.map(Value::Number).unwrap_or_else(|| json!(value)))
}

fn count_of(t: &Term) -> Option<u64> {
    literal(t)?.trim().parse().ok()
}

/// The cardinality after adding "one target per source" (`target_side`) or "one source
/// per target".
fn narrow(current: Option<&str>, target_side: bool) -> String {
    let c = current.and_then(Cardinality::parse);
    let st = target_side || c.is_some_and(|c| c.single_target());
    let ss = !target_side || c.is_some_and(|c| c.single_source());
    match (st, ss) {
        (true, true) => "one_to_one",
        (true, false) => "many_to_one",
        (false, true) => "one_to_many",
        (false, false) => "many_to_many",
    }
    .to_string()
}

/// SHACL facets a range constraint takes: `(facet, params key, exclusive)`.
const RANGE_FACETS: [(&str, &str, bool); 6] = [
    ("minInclusive", "min", false),
    ("maxInclusive", "max", false),
    ("minExclusive", "min", true),
    ("maxExclusive", "max", true),
    ("minLength", "min_length", false),
    ("maxLength", "max_length", false),
];

/// Facets that only annotate a shape or block: read, nothing to keep.
const ANNOTATIONS: &[&str] = &["order", "group", "message", "defaultValue", "nodeKind"];

struct Ctx<'a, 'g> {
    g: &'a Graph<'g>,
    read: HashSet<usize>,
    conflicts: Vec<String>,
    mapped: usize,
}

impl Ctx<'_, '_> {
    fn conflict(&mut self, msg: String) {
        if !self.conflicts.contains(&msg) {
            self.conflicts.push(msg);
        }
    }
}

/// Reads every node shape into `entity_types`, `relation_types` and `constraints`, and
/// reports what it could not read. Runs after the OWL reader, so OWL definitions win.
pub(crate) fn read_shapes(
    triples: &[Triple],
    entity_types: &mut [EntityTypeDef],
    relation_types: &mut Vec<RelationTypeDef>,
    constraints: &mut Vec<SchemaConstraint>,
) -> ShaclRead {
    let g = Graph::new(triples);
    let mut cx = Ctx {
        g: &g,
        read: HashSet::new(),
        conflicts: Vec::new(),
        mapped: 0,
    };
    // Shapes and blocks that were read, with the name a warning gives them.
    let mut owners: HashMap<Term, String> = HashMap::new();
    let mut complex: Vec<String> = Vec::new();
    let shapes = node_shapes(&g);
    let rdf_type = format!("{RDF}type");
    for shape in &shapes {
        let name = label(shape);
        owners.insert(shape.clone(), name.clone());
        for (i, o) in g.of(shape, &rdf_type) {
            if iri(o) == Some(sh("NodeShape").as_str()) {
                cx.read.insert(i);
            }
        }
        if deactivated(&g, shape) {
            // Nothing of a deactivated shape applies.
            for i in reach(&g, shape, &HashMap::new()) {
                cx.read.insert(i);
            }
            continue;
        }
        let mut targets: Vec<usize> = Vec::new();
        for (ti, c) in target_iris(&g, shape) {
            if let Some(at) = class_at(&c, entity_types) {
                if let Some(ti) = ti {
                    cx.read.insert(ti);
                }
                if !targets.contains(&at) {
                    targets.push(at);
                }
            }
        }
        if targets.is_empty() {
            continue;
        }
        read_annotations(&mut cx, shape);
        let text = shape_text(&mut cx, shape);
        for &t in &targets {
            if entity_types[t].description.is_none() {
                entity_types[t].description = text.clone();
            }
        }
        for (pi, block) in g.of(shape, &sh("property")) {
            let Some((path_i, inv_i, path, inverse)) = simple_path(&g, block) else {
                if let Some((_, p)) = g.first(block, &sh("path")) {
                    // A complex path: the schema holds a property or its inverse only.
                    cx.read.insert(pi);
                    for i in reach(&g, block, &owners) {
                        cx.read.insert(i);
                    }
                    complex.push(format!("{name} ({})", path_kind(&g, p)));
                }
                continue;
            };
            cx.read.insert(pi);
            cx.read.insert(path_i);
            if let Some(i) = inv_i {
                cx.read.insert(i);
            }
            for (i, o) in g.of(block, &rdf_type) {
                if iri(o) == Some(sh("PropertyShape").as_str()) {
                    cx.read.insert(i);
                }
            }
            owners.insert(block.clone(), format!("{name} on {}", local_name(&path)));
            read_annotations(&mut cx, block);
            for &t in &targets {
                read_block(
                    &mut cx,
                    &name,
                    block,
                    &path,
                    inverse,
                    t,
                    entity_types,
                    relation_types,
                    constraints,
                );
            }
        }
    }
    let (warnings, mut not_read) = unread(&g, &cx.read, &owners);
    let mut all = warnings;
    if !complex.is_empty() {
        debug!(
            count = complex.len(),
            "SHACL: property blocks with a complex sh:path not read"
        );
        not_read += complex.len();
        all.push(format!(
            "SHACL shapes: complex sh:path not read ({}): {}; the schema holds a property or [ sh:inversePath p ] only, and Meta Ontology Lean still checks it",
            complex.len(),
            complex.join("; ")
        ));
    }
    all.extend(cx.conflicts);
    ShaclRead {
        shapes: shapes.len(),
        mapped: cx.mapped,
        not_read,
        warnings: all,
    }
}

fn read_annotations(cx: &mut Ctx, node: &Term) {
    for a in ANNOTATIONS {
        for (i, _) in cx.g.of(node, &sh(a)) {
            cx.read.insert(i);
        }
    }
    // Only the default severity holds a fact back; a warning-level shape is not read.
    for (i, o) in cx.g.of(node, &sh("severity")) {
        if iri(o) == Some(sh("Violation").as_str()) {
            cx.read.insert(i);
        }
    }
}

/// `sh:description`, else `sh:name`, of a shape or block.
fn shape_text(cx: &mut Ctx, node: &Term) -> Option<String> {
    let mut text = None;
    for facet in ["description", "name"] {
        for (i, o) in cx.g.of(node, &sh(facet)) {
            cx.read.insert(i);
            if text.is_none() {
                text = literal(o).map(str::to_string);
            }
        }
    }
    text
}

#[allow(clippy::too_many_arguments)]
fn read_block(
    cx: &mut Ctx,
    shape: &str,
    block: &Term,
    path: &str,
    inverse: bool,
    ty: usize,
    ets: &mut [EntityTypeDef],
    rts: &mut Vec<RelationTypeDef>,
    constraints: &mut Vec<SchemaConstraint>,
) {
    let g = cx.g;
    let ty_name = ets[ty].name.clone();
    let local = local_name(path);
    // The far end: `sh:class`, or the class `sh:node`'s shape targets.
    let mut class: Option<(usize, String)> = g
        .first(block, &sh("class"))
        .and_then(|(i, o)| iri(o).map(|c| (i, c.to_string())));
    if class.is_none() {
        if let Some((i, node)) = g.first(block, &sh("node")) {
            if let Some((_, c)) = target_iris(g, node).into_iter().next() {
                class = Some((i, c));
            }
        }
    }
    let qualified = qualified_of(g, block).filter(|q| class_at(&q.class, ets).is_some());
    let far = class.as_ref().and_then(|(_, c)| class_at(c, ets));
    let iri_kind = g
        .first(block, &sh("nodeKind"))
        .and_then(|(_, o)| iri(o))
        .is_some_and(|k| k == sh("IRI") || k == sh("BlankNodeOrIRI"));
    let prop = to_snake(&local);
    let declared_prop = lineage(ets, ty).into_iter().find(|&a| {
        ets[a].properties.contains_key(&prop) && !(prop == "name" && ets[a].implied_name)
    });
    let mut rel = rts
        .iter()
        .position(|r| r.iri.as_deref() == Some(path) || r.same_as.iter().any(|s| s == path));
    if rel.is_none() && (class.is_some() || inverse || qualified.is_some()) {
        rel = rts.iter().position(|r| r.name == upper_snake(&local));
    }
    let wants_relation = class.is_some() || inverse || iri_kind || qualified.is_some();
    if rel.is_none() && wants_relation {
        if let Some(owner) = declared_prop {
            if let Some((i, c)) = &class {
                cx.read.insert(*i);
                cx.conflict(format!(
                    "SHACL shapes: {shape} gives {local} the class {} (sh:class), but the OWL definition makes {prop} a property of {}; kept the property",
                    local_name(c),
                    ets[owner].name
                ));
            }
        } else {
            let far_name = far
                .map(|f| ets[f].name.clone())
                .unwrap_or_else(|| "*".into());
            let (source, target) = if inverse {
                (far_name, ty_name.clone())
            } else {
                (ty_name.clone(), far_name)
            };
            rts.push(RelationTypeDef {
                aliases: Vec::new(),
                roles: Default::default(),
                name: upper_snake(&local),
                description: None,
                source,
                target,
                properties: BTreeMap::new(),
                cardinality: None,
                iri: Some(path.to_string()),
                iri_source: None,
                same_as: Vec::new(),
                subclass_of: None,
                disjoint_with: Vec::new(),
                key_columns: Vec::new(),
                key_name: None,
                label: None,
                separator: None,
            });
            rel = Some(rts.len() - 1);
        }
    }
    let text = shape_text(cx, block);
    if let Some(r) = rel {
        read_relation_block(
            cx,
            shape,
            block,
            r,
            inverse,
            ty,
            far,
            class,
            qualified,
            text,
            ets,
            rts,
            constraints,
        );
    } else if !inverse {
        read_property_block(
            cx,
            shape,
            block,
            &prop,
            ty,
            declared_prop,
            text,
            ets,
            constraints,
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn read_relation_block(
    cx: &mut Ctx,
    shape: &str,
    block: &Term,
    r: usize,
    inverse: bool,
    ty: usize,
    far: Option<usize>,
    class: Option<(usize, String)>,
    qualified: Option<Qualified>,
    text: Option<String>,
    ets: &[EntityTypeDef],
    rts: &mut [RelationTypeDef],
    constraints: &mut Vec<SchemaConstraint>,
) {
    let g = cx.g;
    let ty_name = ets[ty].name.clone();
    let rel_name = rts[r].name.clone();
    if rts[r].description.is_none() {
        rts[r].description = text;
    }
    {
        let near = if inverse {
            &mut rts[r].target
        } else {
            &mut rts[r].source
        };
        if near == "*" {
            *near = ty_name.clone();
        }
    }
    if let Some((ci, c)) = class {
        cx.read.insert(ci);
        if let Some(f) = far {
            let want = ets[f].name.clone();
            let far_end = if inverse {
                rts[r].source.clone()
            } else {
                rts[r].target.clone()
            };
            if far_end == "*" {
                if inverse {
                    rts[r].source = want;
                } else {
                    rts[r].target = want;
                }
            } else if !is_a(ets, &want, &far_end) {
                cx.conflict(format!(
                    "SHACL shapes: {shape} says {rel_name} of {ty_name} points to {}, but the OWL definition says {far_end}; kept {far_end}",
                    local_name(&c)
                ));
            }
        }
    }
    if let Some((i, dt)) = g.first(block, &sh("datatype")) {
        cx.read.insert(i);
        cx.conflict(format!(
            "SHACL shapes: {shape} gives {rel_name} the datatype {}, but the OWL definition makes it a relation; kept the relation",
            iri(dt).map(local_name).unwrap_or_default()
        ));
    }
    let min = g.first(block, &sh("minCount"));
    let max = g.first(block, &sh("maxCount"));
    for (i, _) in min.iter().chain(max.iter()) {
        cx.read.insert(*i);
    }
    let min = min.and_then(|(_, o)| count_of(o)).filter(|n| *n > 0);
    let mut max = max.and_then(|(_, o)| count_of(o));
    let near = if inverse {
        &rts[r].target
    } else {
        &rts[r].source
    };
    if max == Some(1) && *near == ty_name {
        rts[r].cardinality = Some(narrow(rts[r].cardinality.as_deref(), !inverse));
        cx.mapped += 1;
        max = None;
    }
    if min.is_some() || max.is_some() {
        let mut params = Map::new();
        params.insert("relation".into(), json!(rel_name));
        if let Some(n) = min {
            params.insert("min".into(), json!(n));
        }
        if let Some(n) = max {
            params.insert("max".into(), json!(n));
        }
        if inverse {
            params.insert("direction".into(), json!("in"));
        }
        constraints.push(SchemaConstraint {
            kind: "relation_count".into(),
            target: ty_name.clone(),
            params: Value::Object(params),
        });
        cx.mapped += 1;
    }
    // `sh:qualifiedValueShape [ sh:class C ]`: a count of the edges that end at a `C`.
    if let Some(q) = qualified {
        let Some(c) = class_at(&q.class, ets) else {
            return;
        };
        cx.read.extend(q.triples.iter().copied());
        let mut params = Map::new();
        params.insert("relation".into(), json!(rel_name));
        params.insert("class".into(), json!(ets[c].name));
        if let Some(n) = q.min {
            params.insert("min".into(), json!(n));
        }
        if let Some(n) = q.max {
            params.insert("max".into(), json!(n));
        }
        if inverse {
            params.insert("direction".into(), json!("in"));
        }
        debug!(shape, relation = %rel_name, class = %ets[c].name, "SHACL: qualified count read as a class-qualified relation_count");
        constraints.push(SchemaConstraint {
            kind: "relation_count".into(),
            target: ty_name,
            params: Value::Object(params),
        });
        cx.mapped += 1;
    }
}

#[allow(clippy::too_many_arguments)]
fn read_property_block(
    cx: &mut Ctx,
    shape: &str,
    block: &Term,
    prop: &str,
    ty: usize,
    declared: Option<usize>,
    text: Option<String>,
    ets: &mut [EntityTypeDef],
    constraints: &mut Vec<SchemaConstraint>,
) {
    let g = cx.g;
    let ty_name = ets[ty].name.clone();
    let target = format!("{ty_name}.{prop}");
    let datatype = g
        .first(block, &sh("datatype"))
        .and_then(|(i, o)| iri(o).map(|d| (i, d.to_string())));
    let want = datatype.as_ref().map(|(_, d)| {
        if d == &format!("{RDF}langString") {
            "string"
        } else {
            xsd_type(d).unwrap_or("string")
        }
    });
    // The type that holds the property: the shape's own type unless a parent declares it.
    let owner = match declared {
        Some(o) => o,
        None => {
            let implied = prop == "name" && ets[ty].implied_name;
            if implied {
                ets[ty].implied_name = false;
                if let (Some(w), Some(def)) = (want, ets[ty].properties.get_mut(prop)) {
                    def.prop_type = w.to_string();
                }
            } else {
                ets[ty].properties.insert(
                    prop.to_string(),
                    PropertyDef {
                        prop_type: want.unwrap_or("string").to_string(),
                        required: false,
                        description: None,
                        enum_values: None,
                        unit: None,
                        aliases: Vec::new(),
                    },
                );
            }
            ty
        }
    };
    let own = owner == ty;
    if let Some((i, d)) = &datatype {
        cx.read.insert(*i);
        let have = ets[owner].properties[prop].prop_type.clone();
        if want.is_some_and(|w| w != have) {
            cx.conflict(format!(
                "SHACL shapes: {shape} gives {ty_name}.{prop} the type {} (sh:datatype {}), but the OWL definition says {have}; kept {have}",
                want.unwrap_or_default(),
                local_name(d)
            ));
        }
    }
    if own {
        let def = ets[ty]
            .properties
            .get_mut(prop)
            .expect("property just ensured");
        if def.description.is_none() {
            def.description = text;
        }
    }
    if let Some((i, n)) = g.first(block, &sh("minCount")) {
        cx.read.insert(i);
        if count_of(n).is_some_and(|n| n > 0) {
            if own {
                ets[ty].properties.get_mut(prop).unwrap().required = true;
            } else {
                constraints.push(SchemaConstraint {
                    kind: "required".into(),
                    target: target.clone(),
                    params: Value::Null,
                });
            }
            cx.mapped += 1;
        }
    }
    // One value is what a property holds; a larger maximum has no place in the schema.
    if let Some((i, n)) = g.first(block, &sh("maxCount")) {
        if count_of(n) == Some(1) {
            cx.read.insert(i);
        }
    }
    if let Some((i, head)) = g.first(block, &sh("in")) {
        cx.read.insert(i);
        let values: Vec<String> = list_items(g.triples, head)
            .into_iter()
            .map(|t| match t {
                Term::Literal { value, .. } | Term::Iri(value) => value,
                Term::Blank(b) => b,
            })
            .collect();
        let def = ets[ty].properties.get_mut(prop);
        match def {
            Some(d) if own && d.enum_values.is_none() => d.enum_values = Some(values),
            Some(d) if own && d.enum_values.as_ref() == Some(&values) => {}
            _ => constraints.push(SchemaConstraint {
                kind: "enum".into(),
                target: target.clone(),
                params: json!({ "values": values }),
            }),
        }
        cx.mapped += 1;
    }
    // Range facets fill one `range` constraint; a second bound of the same kind (both
    // `sh:minInclusive` and `sh:minExclusive`) opens another.
    let mut ranges: Vec<Map<String, Value>> = Vec::new();
    for (facet, key, exclusive) in RANGE_FACETS {
        for (i, o) in g.of(block, &sh(facet)) {
            let v = if key.ends_with("length") {
                count_of(o).map(|n| json!(n))
            } else {
                literal_json(o)
            };
            let Some(v) = v else { continue };
            cx.read.insert(i);
            let slot = match ranges.iter().position(|m| !m.contains_key(key)) {
                Some(s) => s,
                None => {
                    ranges.push(Map::new());
                    ranges.len() - 1
                }
            };
            ranges[slot].insert(key.into(), v);
            if exclusive {
                ranges[slot].insert(format!("{key}_exclusive"), json!(true));
            }
        }
    }
    for params in ranges {
        constraints.push(SchemaConstraint {
            kind: "range".into(),
            target: target.clone(),
            params: Value::Object(params),
        });
        cx.mapped += 1;
    }
    for (facet, or_equals) in [("lessThan", false), ("lessThanOrEquals", true)] {
        for (i, o) in g.of(block, &sh(facet)) {
            let Some(other) = iri(o) else { continue };
            let other = to_snake(&local_name(other));
            if other == prop {
                continue;
            }
            cx.read.insert(i);
            constraints.push(SchemaConstraint {
                kind: "less_than".into(),
                target: target.clone(),
                params: json!({ "other": other, "or_equals": or_equals }),
            });
            cx.mapped += 1;
        }
    }
    for (i, p) in g.of(block, &sh("pattern")) {
        let Some(p) = literal(p) else { continue };
        let flags = g.first(block, &sh("flags"));
        let mut params = json!({ "pattern": p });
        if let Some(f) = flags
            .and_then(|(_, f)| literal(f))
            .filter(|f| !f.is_empty())
        {
            params["flags"] = json!(f);
        }
        match constraint_pattern(&params) {
            Some(Ok(_)) => {
                cx.read.insert(i);
                if let Some((fi, _)) = flags {
                    cx.read.insert(fi);
                }
                constraints.push(SchemaConstraint {
                    kind: "pattern".into(),
                    target: target.clone(),
                    params,
                });
                cx.mapped += 1;
            }
            Some(Err(e)) => cx.conflict(format!(
                "SHACL shapes: {shape} sh:pattern on {ty_name}.{prop} not read: {e}"
            )),
            None => {}
        }
    }
}

/// Indices of every triple under `node` through nodes that are not `owners`.
fn reach(g: &Graph, node: &Term, owners: &HashMap<Term, String>) -> Vec<usize> {
    let mut out = Vec::new();
    let mut seen: HashSet<&Term> = HashSet::new();
    let mut stack: Vec<&Term> = vec![node];
    while let Some(n) = stack.pop() {
        if !seen.insert(n) {
            continue;
        }
        for &i in g.by_subject.get(n).map(Vec::as_slice).unwrap_or_default() {
            out.push(i);
            let o = &g.triples[i].2;
            if !owners.contains_key(o) && !matches!(o, Term::Literal { .. }) {
                stack.push(o);
            }
        }
    }
    out
}

/// One warning per kind of SHACL rule that was not read, such as
/// `SHACL shapes: sh:or not read (1): PersonShape on contact`, and how many rules that is.
fn unread(
    g: &Graph,
    read: &HashSet<usize>,
    owners: &HashMap<Term, String>,
) -> (Vec<String>, usize) {
    let rdf_type = format!("{RDF}type");
    let kind_of = |i: usize| -> Option<String> {
        let (_, p, o) = &g.triples[i];
        if let Some(l) = p.strip_prefix(SH) {
            return Some(format!("sh:{l}"));
        }
        (*p == rdf_type)
            .then(|| {
                iri(o)
                    .and_then(|o| o.strip_prefix(SH))
                    .map(|l| format!("sh:{l}"))
            })
            .flatten()
    };
    let pending: Vec<usize> = (0..g.triples.len())
        .filter(|i| !read.contains(i) && kind_of(*i).is_some())
        .collect();
    let objects: HashSet<&Term> = g.triples.iter().map(|(.., o)| o).collect();
    // A rule is reported once with its owner; what sits inside it (the shapes of an
    // `sh:or` list, a SPARQL query's prefixes) is part of it.
    let roots: Vec<usize> = pending
        .iter()
        .copied()
        .filter(|&i| {
            let s = &g.triples[i].0;
            owners.contains_key(s) || !objects.contains(s)
        })
        .collect();
    let mut nested: HashSet<usize> = HashSet::new();
    for &i in &roots {
        let o = &g.triples[i].2;
        if !owners.contains_key(o) {
            nested.extend(reach(g, o, owners));
        }
    }
    let mut kinds: Vec<(String, Vec<String>)> = Vec::new();
    for i in pending.into_iter().filter(|i| !nested.contains(i)) {
        let kind = kind_of(i).unwrap();
        let s = &g.triples[i].0;
        let target = owners.get(s).cloned().unwrap_or_else(|| match s {
            Term::Iri(x) => local_name(x),
            _ => "an anonymous node".into(),
        });
        match kinds.iter_mut().find(|(k, _)| *k == kind) {
            Some((_, t)) => t.push(target),
            None => kinds.push((kind, vec![target])),
        }
    }
    let total = kinds.iter().map(|(_, t)| t.len()).sum();
    let warnings = kinds
        .into_iter()
        .map(|(kind, targets)| {
            let mol = if MOL_CHECKS.contains(&kind.as_str()) {
                "; Meta Ontology Lean still checks it"
            } else {
                ""
            };
            format!(
                "SHACL shapes: {kind} not read ({}): {}{mol}",
                targets.len(),
                targets.join("; ")
            )
        })
        .collect();
    (warnings, total)
}

/// One `sh:property` block SHACL can carry for a schema: the rules on one property or
/// relation of one entity type.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct PropertyShape {
    /// Entity type the node shape targets.
    pub entity_type: String,
    /// Property name, or relation type name when `relation` is true.
    pub path: String,
    pub relation: bool,
    /// Counts the relation's edges that end at the entity (`sh:inversePath`).
    pub inverse: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub min_count: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_count: Option<u64>,
    /// Allowed values (`sh:in`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub values: Option<Vec<String>>,
    /// A `range` constraint's bound params.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub range: Option<Value>,
    /// A `pattern` constraint's params (`pattern`, `flags`), with leading inline flags
    /// moved to `flags` ([`xpath_flags`]).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pattern: Option<Value>,
    /// The class a relation block counts (`sh:qualifiedValueShape [ sh:class C ]`):
    /// `min_count` / `max_count` are then `sh:qualifiedMinCount` / `sh:qualifiedMaxCount`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub qualified_class: Option<String>,
    /// A `less_than` constraint's params (`other`, `or_equals`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub less_than: Option<Value>,
}

impl PropertyShape {
    fn new(entity_type: &str, path: &str, relation: bool, inverse: bool) -> Self {
        Self {
            entity_type: entity_type.into(),
            path: path.into(),
            relation,
            inverse,
            min_count: None,
            max_count: None,
            values: None,
            range: None,
            pattern: None,
            qualified_class: None,
            less_than: None,
        }
    }

    /// `(facet, other property)` of a `less_than` rule: `lessThan` or `lessThanOrEquals`.
    pub fn less_than_facet(&self) -> Option<(&'static str, &str)> {
        let l = self.less_than.as_ref()?;
        let other = l.get("other").and_then(Value::as_str)?;
        let facet = if l.get("or_equals").and_then(Value::as_bool) == Some(true) {
            "lessThanOrEquals"
        } else {
            "lessThan"
        };
        Some((facet, other))
    }

    /// `(facet, value)` of each range bound: `minInclusive`, `maxExclusive`, `minLength`...
    pub fn range_facets(&self) -> Vec<(&'static str, &Value)> {
        let Some(r) = &self.range else {
            return Vec::new();
        };
        let excl = |k: &str| r.get(k).and_then(Value::as_bool).unwrap_or(false);
        let mut out = Vec::new();
        if let Some(v) = r.get("min") {
            out.push((
                if excl("min_exclusive") {
                    "minExclusive"
                } else {
                    "minInclusive"
                },
                v,
            ));
        }
        if let Some(v) = r.get("max") {
            out.push((
                if excl("max_exclusive") {
                    "maxExclusive"
                } else {
                    "maxInclusive"
                },
                v,
            ));
        }
        if let Some(v) = r.get("min_length") {
            out.push(("minLength", v));
        }
        if let Some(v) = r.get("max_length") {
            out.push(("maxLength", v));
        }
        out
    }
}

/// A pattern and its SHACL flags with the pattern's leading inline flags (`(?i)`,
/// `(?is)`, `(?i)(?m)`) moved to the flags, since XPath regexes (and so `sh:pattern` in
/// Meta Ontology Lean) have no inline flags. A pattern with the `q` flag is plain text and
/// stays as it is.
pub fn xpath_flags(pattern: &str, flags: Option<&str>) -> (String, Option<String>) {
    let mut out: String = flags.unwrap_or("").to_string();
    if out.contains('q') {
        return (pattern.to_string(), flags.map(str::to_string));
    }
    let mut rest = pattern;
    while let Some(body) = rest.strip_prefix("(?") {
        let Some(end) = body.find(')') else { break };
        let group = &body[..end];
        if group.is_empty() || !group.chars().all(|c| "imsx".contains(c)) {
            break;
        }
        for f in group.chars() {
            if !out.contains(f) {
                out.push(f);
            }
        }
        rest = &body[end + 1..];
    }
    if rest.len() != pattern.len() {
        debug!(pattern, flags = %out, "SHACL: leading inline flags moved to sh:flags");
    }
    (rest.to_string(), (!out.is_empty()).then_some(out))
}

/// The syntax of `pattern` that Meta Ontology Lean's XPath regex (MOL-95) does not read,
/// in the order found: `\p{..}` (Unicode classes, also `\P{..}`), `\b` (word boundaries,
/// also `\B`), backreferences (`\1`, `\k<n>`), lazy quantifiers (`*?`, `+?`, `??`,
/// `{n,m}?`), lookaround (`(?=`, `(?!`, `(?<=`, `(?<!`), named groups and inline flags
/// after the start. MOL reports such a pattern as `shacl: sh:pattern (syntax not read)`.
/// Empty for a `q` (plain text) pattern.
pub fn xpath_unread(pattern: &str, flags: Option<&str>) -> Vec<&'static str> {
    let mut found: Vec<&'static str> = Vec::new();
    if flags.is_some_and(|f| f.contains('q')) {
        return found;
    }
    let mut add = |k: &'static str| {
        if !found.contains(&k) {
            found.push(k);
        }
    };
    let c: Vec<char> = pattern.chars().collect();
    let mut i = 0;
    let mut class_start: Option<usize> = None;
    while i < c.len() {
        let ch = c[i];
        if ch == '\\' {
            match c.get(i + 1).copied() {
                Some('p' | 'P') => add("\\p{..}"),
                Some('b' | 'B') if class_start.is_none() => add("\\b"),
                Some('1'..='9') if class_start.is_none() => add("backreference"),
                Some('k') if class_start.is_none() && c.get(i + 2) == Some(&'<') => {
                    add("backreference")
                }
                _ => {}
            }
            i += 2;
            continue;
        }
        if let Some(start) = class_start {
            // `[]a]` and `[^]a]`: a `]` first in the class is a literal.
            let first = i == start + 1 || (i == start + 2 && c[start + 1] == '^');
            if ch == ']' && !first {
                class_start = None;
            }
            i += 1;
            continue;
        }
        match ch {
            '[' => class_start = Some(i),
            '(' if c.get(i + 1) == Some(&'?') => {
                let rest: String = c[i + 2..].iter().take(3).collect();
                if rest.starts_with('=')
                    || rest.starts_with('!')
                    || rest.starts_with("<=")
                    || rest.starts_with("<!")
                {
                    add("lookaround");
                } else if rest.starts_with("P<") || rest.starts_with('<') || rest.starts_with('\'')
                {
                    add("named group");
                } else if !rest.starts_with(':') {
                    add("inline flags");
                }
                i += 2;
                continue;
            }
            '*' | '+' | '?' | '}' if c.get(i + 1) == Some(&'?') => {
                add("lazy quantifier");
                i += 2;
                continue;
            }
            _ => {}
        }
        i += 1;
    }
    found
}

/// The name of an entity type's node shape: `PersonShape`, or `PersonNodeShape` when a
/// type is already called `PersonShape`.
pub fn shape_name(schema: &OntologySchema, entity_type: &str) -> String {
    let name = format!("{entity_type}Shape");
    if schema.entity_types.iter().any(|e| e.name == name) {
        format!("{entity_type}NodeShape")
    } else {
        name
    }
}

/// The rules of `schema` that SHACL carries, one block each, in a stable order: required
/// and enum properties, `required` / `enum` / `range` / `pattern` / `less_than`
/// constraints on entity properties, `relation_count` constraints (with a `class`, a
/// block of its own with `sh:qualifiedValueShape`), and relation cardinality (at most one
/// target per source is `sh:maxCount 1` on the source type). Constraints on relation
/// properties have no block. The Turtle and JSON-LD writers emit exactly this list, so
/// reading their shapes back gives it again.
pub fn property_shapes(schema: &OntologySchema) -> Vec<PropertyShape> {
    let entity: HashSet<&str> = schema
        .entity_types
        .iter()
        .map(|e| e.name.as_str())
        .collect();
    let mut out: Vec<PropertyShape> = Vec::new();
    fn slot<'a>(
        out: &'a mut Vec<PropertyShape>,
        ty: &str,
        path: &str,
        relation: bool,
        inverse: bool,
    ) -> &'a mut PropertyShape {
        qualified_slot(out, ty, path, relation, inverse, None)
    }
    fn qualified_slot<'a>(
        out: &'a mut Vec<PropertyShape>,
        ty: &str,
        path: &str,
        relation: bool,
        inverse: bool,
        class: Option<&str>,
    ) -> &'a mut PropertyShape {
        let at = out.iter().position(|s| {
            s.entity_type == ty
                && s.path == path
                && s.relation == relation
                && s.inverse == inverse
                && s.qualified_class.as_deref() == class
        });
        match at {
            Some(i) => &mut out[i],
            None => {
                let mut s = PropertyShape::new(ty, path, relation, inverse);
                s.qualified_class = class.map(str::to_string);
                out.push(s);
                out.last_mut().unwrap()
            }
        }
    }
    // A second, different rule of one kind on the same property gets its own block.
    fn extra<'a>(out: &'a mut Vec<PropertyShape>, ty: &str, path: &str) -> &'a mut PropertyShape {
        out.push(PropertyShape::new(ty, path, false, false));
        out.last_mut().unwrap()
    }
    for et in &schema.entity_types {
        for (pn, pd) in &et.properties {
            if pd.required {
                slot(&mut out, &et.name, pn, false, false).min_count = Some(1);
            }
            if let Some(ev) = pd.enum_values.as_ref().filter(|v| !v.is_empty()) {
                slot(&mut out, &et.name, pn, false, false).values = Some(ev.clone());
            }
        }
    }
    let mut skipped = 0usize;
    for c in &schema.constraints {
        let Some(kind) = ConstraintKind::parse(&c.kind) else {
            continue;
        };
        let (ty, _) = c.split_target();
        if !entity.contains(ty) {
            if matches!(
                kind,
                ConstraintKind::Required
                    | ConstraintKind::Enum
                    | ConstraintKind::Range
                    | ConstraintKind::Pattern
                    | ConstraintKind::LessThan
            ) {
                skipped += 1;
            }
            continue;
        }
        let prop = c.property();
        match (kind, prop) {
            (ConstraintKind::Required, Some(p)) => {
                slot(&mut out, ty, p, false, false).min_count = Some(1);
            }
            (ConstraintKind::Enum, Some(p)) => {
                let values: Vec<String> = c
                    .params
                    .get("values")
                    .and_then(Value::as_array)
                    .map(|a| {
                        a.iter()
                            .map(|v| {
                                v.as_str()
                                    .map(str::to_string)
                                    .unwrap_or_else(|| v.to_string())
                            })
                            .collect()
                    })
                    .unwrap_or_default();
                let s = slot(&mut out, ty, p, false, false);
                match &s.values {
                    None => s.values = Some(values),
                    Some(v) if *v == values => {}
                    Some(_) => extra(&mut out, ty, p).values = Some(values),
                }
            }
            (ConstraintKind::Range, Some(p)) => {
                let bounds: Map<String, Value> = c
                    .params
                    .as_object()
                    .map(|m| {
                        m.iter()
                            .filter(|(k, v)| {
                                matches!(k.as_str(), "min" | "max" | "min_length" | "max_length")
                                    && !v.is_null()
                                    || (matches!(k.as_str(), "min_exclusive" | "max_exclusive")
                                        && v.as_bool() == Some(true))
                            })
                            .map(|(k, v)| (k.clone(), v.clone()))
                            .collect()
                    })
                    .unwrap_or_default();
                let bounds = Value::Object(bounds);
                let s = slot(&mut out, ty, p, false, false);
                match &s.range {
                    None => s.range = Some(bounds),
                    Some(r) if *r == bounds => {}
                    Some(_) => extra(&mut out, ty, p).range = Some(bounds),
                }
            }
            (ConstraintKind::Pattern, Some(p)) => {
                let Some(re) = c.params.get("pattern").and_then(Value::as_str) else {
                    continue;
                };
                let flags = c
                    .params
                    .get("flags")
                    .and_then(Value::as_str)
                    .filter(|f| !f.is_empty());
                let (re, flags) = xpath_flags(re, flags);
                let mut params = json!({ "pattern": re });
                if let Some(f) = flags {
                    params["flags"] = json!(f);
                }
                let s = slot(&mut out, ty, p, false, false);
                match &s.pattern {
                    None => s.pattern = Some(params),
                    Some(x) if *x == params => {}
                    Some(_) => extra(&mut out, ty, p).pattern = Some(params),
                }
            }
            (ConstraintKind::LessThan, Some(p)) => {
                let Some(other) = c.less_than_other() else {
                    continue;
                };
                let params = json!({ "other": other, "or_equals": c.less_than_or_equals() });
                let s = slot(&mut out, ty, p, false, false);
                match &s.less_than {
                    None => s.less_than = Some(params),
                    Some(x) if *x == params => {}
                    Some(_) => extra(&mut out, ty, p).less_than = Some(params),
                }
            }
            (ConstraintKind::RelationCount, _) => {
                let Some(rel) = c.params.get("relation").and_then(Value::as_str) else {
                    continue;
                };
                // `class`: a qualified count (`sh:qualifiedValueShape [ sh:class C ]`).
                let class = c.params.get("class").and_then(Value::as_str);
                let inverse = c.params.get("direction").and_then(Value::as_str) == Some("in");
                let s = qualified_slot(&mut out, ty, rel, true, inverse, class);
                if let Some(m) = c
                    .params
                    .get("min")
                    .and_then(Value::as_u64)
                    .filter(|m| *m > 0)
                {
                    s.min_count = Some(s.min_count.map_or(m, |x| x.max(m)));
                }
                if let Some(m) = c.params.get("max").and_then(Value::as_u64) {
                    s.max_count = Some(s.max_count.map_or(m, |x| x.min(m)));
                }
            }
            _ => {}
        }
    }
    for rt in &schema.relation_types {
        let Some(card) = schema.cardinality_of(&rt.name) else {
            continue;
        };
        if card.single_target() && entity.contains(rt.source.as_str()) {
            let s = slot(&mut out, &rt.source, &rt.name, true, false);
            s.max_count = Some(s.max_count.map_or(1, |x| x.min(1)));
        }
        if card.single_source() && entity.contains(rt.target.as_str()) {
            let s = slot(&mut out, &rt.target, &rt.name, true, true);
            s.max_count = Some(s.max_count.map_or(1, |x| x.min(1)));
        }
    }
    out.retain(|s| {
        s.min_count.is_some()
            || s.max_count.is_some()
            || s.values.is_some()
            || s.range.is_some()
            || s.pattern.is_some()
            || s.less_than.is_some()
    });
    out.sort_by(|a, b| {
        let key = |s: &PropertyShape| {
            (
                s.entity_type.clone(),
                s.relation,
                s.path.clone(),
                s.inverse,
                serde_json::to_string(s).unwrap_or_default(),
            )
        };
        key(a).cmp(&key(b))
    });
    if skipped > 0 {
        debug!(
            skipped,
            "SHACL: rules on relation properties have no property shape"
        );
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn xpath_unread_names_syntax_mol_does_not_read() {
        let cases: [(&str, &[&str]); 14] = [
            ("^[A-Z]{3}-\\d+$", &[]),
            ("^(ab|cd)?x*.+\\s\\W[^a-c]{2,4}$", &[]),
            ("^\\p{Lu}\\P{N}", &["\\p{..}"]),
            ("\\bword\\B", &["\\b"]),
            ("(a)\\1", &["backreference"]),
            ("(?<y>a)\\k<y>", &["named group", "backreference"]),
            ("(?P<year>\\d{4})", &["named group"]),
            ("a*?b+?c??d{1,2}?", &["lazy quantifier"]),
            ("foo(?=bar)", &["lookaround"]),
            ("(?!x)(?<=y)(?<!z)", &["lookaround"]),
            ("ab(?i)cd", &["inline flags"]),
            // Inside a class, `\b` and `?` are not boundaries or quantifiers.
            ("[\\b?*]+", &[]),
            ("[]?]x", &[]),
            ("(?:ab)+", &[]),
        ];
        for (pattern, want) in cases {
            assert_eq!(xpath_unread(pattern, None), want, "{pattern}");
        }
        // A `q` pattern is plain text.
        assert!(xpath_unread("\\p{Lu}(?=x)", Some("q")).is_empty());
    }

    #[test]
    fn xpath_flags_move_leading_inline_flags() {
        let f = |p: &str, fl: Option<&str>| xpath_flags(p, fl);
        assert_eq!(f("(?i)^abc$", None), ("^abc$".into(), Some("i".into())));
        assert_eq!(f("(?is)a.b", None), ("a.b".into(), Some("is".into())));
        assert_eq!(
            f("(?i)(?m)^a", Some("x")),
            ("^a".into(), Some("xim".into()))
        );
        assert_eq!(f("(?i)a", Some("i")), ("a".into(), Some("i".into())));
        // Not a leading flag group: left alone.
        assert_eq!(f("a(?i)b", None), ("a(?i)b".into(), None));
        assert_eq!(f("(?:ab)", None), ("(?:ab)".into(), None));
        assert_eq!(f("(?-i)a", None), ("(?-i)a".into(), None));
        assert_eq!(f("(?U)a+", None), ("(?U)a+".into(), None));
        // `q`: the pattern is plain text, so `(?i)` is text too.
        assert_eq!(f("(?i)a", Some("q")), ("(?i)a".into(), Some("q".into())));
        // After moving, nothing is left for the XPath check to warn about.
        let (p, fl) = f("(?is)^[a-z]+$", None);
        assert!(xpath_unread(&p, fl.as_deref()).is_empty());
    }
}
