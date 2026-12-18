//! JSON-LD 1.1 output that reads the same as RDF.
//!
//! * `@vocab` maps every key (properties, `provenance`, `confidence`, `aliases`, `meta`,
//!   `held`) to an IRI, so an RDF parser keeps names, values and quotes as literals.
//! * Entity IRIs are `<base>entity/<stable id>` ([`crate::ir::stable_entity_id`]): the
//!   same entity gets the same IRI in every document, different ones never share one.
//! * Each current relation is a direct edge on its source node and an `rdf:Statement`
//!   node that carries its evidence, confidence and properties.
//! * A superseded or retracted relation (`fact_status`) is no direct edge: RDF reads an
//!   edge asserted on its own as current whatever an `rdf:Statement` about it says. It
//!   lives only in its `rdf:Statement` (`rdf:subject`, `rdf:predicate`, `rdf:object`,
//!   `fact_status`, `retracted_reason`, provenance, lineage). Meta Ontology Lean's
//!   `meta-ontology oa-loss` (MOL-122, meta-ontology-lean bb1b0c3f) caught the old output
//!   asserting a corrected edge as current. A retracted entity keeps its node with
//!   `fact_status`, which readers take as retired with its facts.
//! * The schema is declared too, under this run's own vocabulary (`<base>vocab:`):
//!   `rdfs:Class` per entity type, `owl:ObjectProperty` per relation and
//!   `owl:DatatypeProperty` per property, with `rdfs:subClassOf`, `rdfs:subPropertyOf`,
//!   `rdfs:domain` and `rdfs:range` between those own terms only. A public term (`iri`,
//!   `same_as`) is tied by one `owl:equivalentClass` / `owl:equivalentProperty` line and
//!   never gets a rule of its own: `schema:Person rdfs:subClassOf ...` is never said.
//!   Facts still read the public term (`"@type": "Employee"` is `schema:Person`).
//! * Every node and statement carries its `lineage` (source BLAKE3, strategy, models,
//!   the check that accepted it); `source` holds the caller's source tags.
//! * `schema` also rides along as a JSON literal (`@json`), so a later run can reuse it.
//! * The schema's value rules are SHACL node shapes, the same ones Turtle writes
//!   ([`crate::schema::shacl::property_shapes`]).

use serde_json::{json, Map, Value};
use std::collections::HashMap;
use std::io::Write;

use super::stream::{write_value, Items};

use crate::ir::{entity_identity, stable_entity_id, Entity, OntologyIR};
use crate::pipeline::resolver::to_snake_case;
use crate::schema::ConstraintKind;

/// Base IRI used when the caller sets none. A URN needs no DNS; pass `--base-iri` (or the
/// `base_iri` option) with your own namespace to publish the graph.
pub const DEFAULT_BASE_IRI: &str = "urn:ontology-anything:";

/// The namespaces under one base IRI.
pub(crate) struct Ns {
    pub(crate) entity: String,
    pub(crate) relation: String,
    pub(crate) vocab: String,
}

impl Ns {
    pub(crate) fn new(base: &str) -> Self {
        let base = base.trim();
        let base = if base.is_empty() {
            DEFAULT_BASE_IRI
        } else {
            base
        };
        if base.ends_with(':') {
            Self {
                entity: format!("{base}entity:"),
                relation: format!("{base}relation:"),
                vocab: format!("{base}vocab:"),
            }
        } else {
            let b = if base.ends_with('/') || base.ends_with('#') {
                base.to_string()
            } else {
                format!("{base}/")
            };
            Self {
                entity: format!("{b}entity/"),
                relation: format!("{b}relation/"),
                vocab: format!("{b}vocab#"),
            }
        }
    }
}

/// True for ids already made by [`stable_entity_id`] (`person_0123456789ab`).
fn is_stable_id(id: &str) -> bool {
    id.rsplit_once('_').is_some_and(|(p, h)| {
        !p.is_empty() && h.len() == 12 && h.chars().all(|c| c.is_ascii_hexdigit())
    })
}

pub(crate) fn xsd_range(prop_type: &str) -> &'static str {
    match prop_type.to_lowercase().as_str() {
        "integer" | "int" => "xsd:integer",
        "number" | "float" => "xsd:decimal",
        "boolean" | "bool" => "xsd:boolean",
        "date" => "xsd:date",
        "datetime" => "xsd:dateTime",
        _ => "xsd:string",
    }
}

pub fn serialize(ir: &OntologyIR) -> Value {
    serialize_with_base(ir, DEFAULT_BASE_IRI)
}

pub fn serialize_with_base(ir: &OntologyIR, base_iri: &str) -> Value {
    let mut bytes = Vec::new();
    // Writing into a `Vec` cannot fail.
    let _ = write(ir.clone(), base_iri, &mut bytes);
    serde_json::from_slice(&bytes).unwrap_or(Value::Null)
}

/// Writes the JSON-LD document into `out` while consuming `ir`: each node of `@graph` is
/// built as a small `Value`, written and dropped before the next, so the document is
/// never held. Keys come in the order a `Value` tree writes them (sorted).
pub(crate) fn write(
    mut ir: OntologyIR,
    base_iri: &str,
    out: &mut dyn Write,
) -> std::io::Result<()> {
    let ns = Ns::new(base_iri);
    let mut context = Map::new();
    context.insert("@vocab".into(), json!(ns.vocab));
    for (p, iri) in [
        ("rdf", "http://www.w3.org/1999/02/22-rdf-syntax-ns#"),
        ("rdfs", "http://www.w3.org/2000/01/rdf-schema#"),
        ("owl", "http://www.w3.org/2002/07/owl#"),
        ("xsd", "http://www.w3.org/2001/XMLSchema#"),
        ("sh", "http://www.w3.org/ns/shacl#"),
        ("skos", crate::schema::turtle::SKOS),
        ("oboInOwl", crate::schema::turtle::OBO_IN_OWL),
    ] {
        context.insert(p.into(), json!(iri));
    }
    context.insert(
        "schema".into(),
        json!({"@id": format!("{}schema", ns.vocab), "@type": "@json"}),
    );
    let class_iri = |name: &str| -> String {
        ir.schema
            .entity_types
            .iter()
            .find(|e| e.name == name)
            .and_then(|e| e.iri.clone())
            .unwrap_or_else(|| format!("{}{}", ns.vocab, name))
    };
    // Type names are terms, so nodes read `"@type": "Product"`.
    for et in &ir.schema.entity_types {
        context.insert(et.name.clone(), json!(class_iri(&et.name)));
        for (pn, pd) in &et.properties {
            let range = xsd_range(&pd.prop_type);
            if matches!(range, "xsd:date" | "xsd:dateTime") && !context.contains_key(pn) {
                context.insert(
                    pn.clone(),
                    json!({"@id": format!("{}{pn}", ns.vocab), "@type": range}),
                );
            }
        }
    }
    // The run's own terms, where the schema's rules are stated.
    let own_class = |name: &str| format!("{}{name}", ns.vocab);
    let own_verb = |rel: &str| format!("{}{}", ns.vocab, super::relation_local(rel));
    let verb_iri = |rel: &str| -> String {
        ir.schema
            .relation_types
            .iter()
            .find(|r| r.name == rel)
            .and_then(|r| r.iri.clone())
            .unwrap_or_else(|| format!("{}{}", ns.vocab, super::relation_local(rel)))
    };
    for rt in &ir.schema.relation_types {
        context.insert(
            to_snake_case(&rt.name),
            json!({ "@id": verb_iri(&rt.name), "@type": "@id" }),
        );
    }
    for r in &ir.relations {
        let verb = to_snake_case(&r.relation_type);
        context
            .entry(verb)
            .or_insert_with(|| json!({ "@id": verb_iri(&r.relation_type), "@type": "@id" }));
    }
    // Stable IRIs, also for strategies whose ids are run-local (`ent_1`). A stable id is
    // its own IRI under the entity namespace, so only the others are kept.
    let iri_of: HashMap<String, String> = ir
        .entities
        .iter()
        .filter(|e| !is_stable_id(&e.id))
        .map(|e: &Entity| {
            let id = stable_entity_id(&e.entity_type, &entity_identity(&ir.schema, e));
            (e.id.clone(), format!("{}{id}", ns.entity))
        })
        .collect();
    let iri = |id: &str| -> String {
        iri_of
            .get(id)
            .cloned()
            .unwrap_or_else(|| format!("{}{id}", ns.entity))
    };

    out.write_all(b"{\"@context\":")?;
    serde_json::to_writer(&mut *out, &Value::Object(context))?;
    out.write_all(b",\"@graph\":[")?;
    let mut items = Items::new();

    let relations = std::mem::take(&mut ir.relations);
    // Only current relations become direct edges (see the module docs).
    let mut outgoing: HashMap<&str, Vec<&crate::ir::Relation>> = HashMap::new();
    let mut statement_only = 0usize;
    for rel in &relations {
        if rel.status.is_some() {
            statement_only += 1;
            continue;
        }
        outgoing
            .entry(rel.source_id.as_str())
            .or_default()
            .push(rel);
    }
    tracing::debug!(
        format = "json_ld",
        statement_only,
        "superseded or retracted relations written as rdf:Statement only"
    );

    for ent in std::mem::take(&mut ir.entities) {
        let mut node = Map::new();
        node.insert("@id".into(), json!(iri(&ent.id)));
        let known = ir
            .schema
            .entity_types
            .iter()
            .any(|t| t.name == ent.entity_type);
        node.insert(
            "@type".into(),
            json!(if known {
                ent.entity_type.clone()
            } else {
                class_iri(&ent.entity_type)
            }),
        );
        node.insert("entity_id".into(), json!(ent.id));
        for (k, v) in &ent.properties {
            node.insert(k.clone(), v.clone());
        }
        if let Some(n) = ent.display_name() {
            node.insert("rdfs:label".into(), json!(n));
        }
        if !ent.aliases.is_empty() {
            node.insert("aliases".into(), json!(ent.aliases));
        }
        node.insert("provenance".into(), json!(ent.provenance));
        if let Some(c) = ent.confidence {
            node.insert("confidence".into(), json!(c));
        }
        if let Some(l) = &ent.lineage {
            node.insert("lineage".into(), json!(l));
        }
        status_keys(&mut node, ent.status, ent.retracted_reason.as_deref());
        if let Some(rels) = outgoing.get(ent.id.as_str()) {
            let mut by_verb: HashMap<String, Vec<Value>> = HashMap::new();
            for rel in rels {
                by_verb
                    .entry(to_snake_case(&rel.relation_type))
                    .or_default()
                    .push(json!({ "@id": iri(&rel.target_id) }));
            }
            for (verb, targets) in by_verb {
                node.insert(verb, Value::Array(targets));
            }
        }
        items.value(out, &Value::Object(node))?;
    }
    drop(outgoing);

    // Each relation as a statement, so its evidence survives in RDF.
    for rel in relations {
        let mut st = Map::new();
        st.insert("@id".into(), json!(format!("{}{}", ns.relation, rel.id)));
        st.insert("@type".into(), json!("rdf:Statement"));
        st.insert("rdf:subject".into(), json!({"@id": iri(&rel.source_id)}));
        st.insert(
            "rdf:predicate".into(),
            json!({"@id": verb_iri(&rel.relation_type)}),
        );
        st.insert("rdf:object".into(), json!({"@id": iri(&rel.target_id)}));
        st.insert("relation_type".into(), json!(rel.relation_type));
        for (k, v) in &rel.properties {
            st.insert(k.clone(), v.clone());
        }
        if let Some(ev) = rel.provenance.iter().find_map(|p| p.evidence.clone()) {
            st.insert("evidence".into(), json!(ev));
        }
        st.insert("provenance".into(), json!(rel.provenance));
        if let Some(c) = rel.confidence {
            st.insert("confidence".into(), json!(c));
        }
        if let Some(l) = &rel.lineage {
            st.insert("lineage".into(), json!(l));
        }
        status_keys(&mut st, rel.status, rel.retracted_reason.as_deref());
        items.value(out, &Value::Object(st))?;
    }

    // The schema's declarations are few: built together, then written.
    let mut graph: Vec<Value> = Vec::new();

    // The schema as RDFS / OWL declarations.
    let self_rules = super::self_restrictions(&ir.schema);
    for et in &ir.schema.entity_types {
        let mut c = Map::new();
        c.insert("@id".into(), json!(own_class(&et.name)));
        c.insert("@type".into(), json!(["rdfs:Class", "owl:Class"]));
        c.insert("rdfs:label".into(), json!(et.name));
        name_keys(
            &mut c,
            &et.name,
            et.label.as_deref(),
            &et.synonym_predicates(),
        );
        if let Some(d) = &et.description {
            c.insert("rdfs:comment".into(), json!(d));
        }
        let mut parents: Vec<_> = et
            .subclass_of
            .iter()
            .map(|p| json!({"@id": own_class(p)}))
            .collect();
        if !et.disjoint_with.is_empty() {
            let disjoints: Vec<Value> = et
                .disjoint_with
                .iter()
                .map(|d| json!({"@id": own_class(d)}))
                .collect();
            c.insert("owl:disjointWith".into(), Value::Array(disjoints));
        }
        let has_custom_keys = !et.keys.is_empty() && !(et.keys.len() == 1 && et.keys[0] == "name");
        if has_custom_keys {
            let key_list: Vec<Value> = et
                .keys
                .iter()
                .map(|k| json!({"@id": format!("{}{k}", ns.vocab)}))
                .collect();
            c.insert("owl:hasKey".into(), json!({"@list": key_list}));
        }
        let mut eq: Vec<Value> = Vec::new();
        if let Some(i) = et.iri.as_ref().filter(|i| **i != own_class(&et.name)) {
            eq.push(json!({"@id": i}));
        }
        eq.extend(et.same_as.iter().map(|s| json!({"@id": s})));
        if let Some(rules) = self_rules.get(et.name.as_str()) {
            for (relation, directions) in rules {
                let mut restriction = json!({
                    "@type": "owl:Restriction",
                    "owl:onProperty": {"@id": own_verb(relation)},
                    "owl:hasSelf": true,
                });
                if directions.forward && directions.reverse {
                    eq.push(restriction);
                } else if directions.forward {
                    parents.push(restriction);
                } else {
                    restriction["rdfs:subClassOf"] = json!({"@id": own_class(&et.name)});
                    graph.push(restriction);
                }
            }
        }
        match parents.len() {
            0 => {}
            1 => {
                c.insert("rdfs:subClassOf".into(), parents.pop().unwrap());
            }
            _ => {
                c.insert("rdfs:subClassOf".into(), Value::Array(parents));
            }
        }
        if !eq.is_empty() {
            c.insert("owl:equivalentClass".into(), Value::Array(eq));
        }
        graph.push(Value::Object(c));
    }
    // One declaration per property name. Several `rdfs:domain` values would mean their
    // intersection, so a property more than one type has gets a union domain, and a range
    // only when every type declares the same one.
    struct DatatypePropDecl<'a> {
        name: &'a String,
        domains: Vec<String>,
        ranges: Vec<&'static str>,
        enums: Vec<Option<&'a Vec<String>>>,
        aliases: Vec<&'a String>,
    }
    let mut props: Vec<DatatypePropDecl<'_>> = Vec::new();
    for et in &ir.schema.entity_types {
        for (pn, pd) in &et.properties {
            let range = xsd_range(&pd.prop_type);
            let ev = pd.enum_values.as_ref().filter(|v| !v.is_empty());
            match props.iter_mut().find(|p| p.name == pn) {
                Some(prop) => {
                    prop.domains.push(own_class(&et.name));
                    if !prop.ranges.contains(&range) {
                        prop.ranges.push(range);
                    }
                    prop.enums.push(ev);
                    for a in &pd.aliases {
                        if !prop.aliases.contains(&a) {
                            prop.aliases.push(a);
                        }
                    }
                }
                None => props.push(DatatypePropDecl {
                    name: pn,
                    domains: vec![own_class(&et.name)],
                    ranges: vec![range],
                    enums: vec![ev],
                    aliases: pd.aliases.iter().collect(),
                }),
            }
        }
    }
    for DatatypePropDecl {
        name: pn,
        domains: doms,
        ranges,
        enums,
        aliases,
    } in props
    {
        let mut p = Map::new();
        p.insert("@id".into(), json!(format!("{}{pn}", ns.vocab)));
        p.insert(
            "@type".into(),
            json!(["rdf:Property", "owl:DatatypeProperty"]),
        );
        p.insert("rdfs:label".into(), json!(pn));
        if !aliases.is_empty() {
            p.insert("skos:altLabel".into(), json!(aliases));
        }
        p.insert(
            "rdfs:domain".into(),
            if let [one] = doms.as_slice() {
                json!({"@id": one})
            } else {
                let members: Vec<Value> = doms.iter().map(|d| json!({"@id": d})).collect();
                json!({"@type": "owl:Class", "owl:unionOf": {"@list": members}})
            },
        );
        let common_enum: Option<&Vec<String>> = match enums.as_slice() {
            [Some(first), rest @ ..] if rest.iter().all(|e| *e == Some(*first)) => Some(*first),
            _ => None,
        };
        if let Some(vals) = common_enum {
            let typed = match ranges.as_slice() {
                [one] if *one != "xsd:string" => Some(*one),
                _ => None,
            };
            let list: Vec<Value> = vals
                .iter()
                .map(|v| match typed {
                    Some(dt) => json!({"@value": v, "@type": dt}),
                    None => json!(v),
                })
                .collect();
            p.insert(
                "rdfs:range".into(),
                json!({"@type": "rdfs:Datatype", "owl:oneOf": {"@list": list}}),
            );
        } else if let [one] = ranges.as_slice() {
            p.insert("rdfs:range".into(), json!({"@id": one}));
        }
        graph.push(Value::Object(p));
    }
    let inverse_pairs = ir.schema.inverse_pairs();
    for rt in &ir.schema.relation_types {
        let mut p = Map::new();
        p.insert("@id".into(), json!(own_verb(&rt.name)));
        let mut types: Vec<Value> = vec![json!("rdf:Property"), json!("owl:ObjectProperty")];
        if let Some(card) = ir.schema.cardinality_of(&rt.name) {
            if card.single_target() {
                types.push(json!("owl:FunctionalProperty"));
            }
            if card.single_source() {
                types.push(json!("owl:InverseFunctionalProperty"));
            }
        }
        if ir.schema.constraints.iter().any(|c| {
            ConstraintKind::parse(&c.kind) == Some(ConstraintKind::Irreflexive)
                && c.target == rt.name
        }) {
            types.push(json!("owl:IrreflexiveProperty"));
        }
        if ir.schema.constraints.iter().any(|c| {
            ConstraintKind::parse(&c.kind) == Some(ConstraintKind::Asymmetric)
                && c.target == rt.name
        }) {
            types.push(json!("owl:AsymmetricProperty"));
        }
        if ir.schema.relation_is(&rt.name, ConstraintKind::Reflexive) {
            types.push(json!("owl:ReflexiveProperty"));
        }
        if ir.schema.relation_is(&rt.name, ConstraintKind::Symmetric) {
            types.push(json!("owl:SymmetricProperty"));
        }
        if ir.schema.relation_is(&rt.name, ConstraintKind::Transitive) {
            types.push(json!("owl:TransitiveProperty"));
        }
        p.insert("@type".into(), Value::Array(types));
        // Each `inverse_of` pair once, on the relation it was stated on.
        let inverses: Vec<Value> = inverse_pairs
            .iter()
            .filter(|(a, _)| *a == rt.name)
            .map(|(_, b)| json!({"@id": own_verb(b)}))
            .collect();
        if !inverses.is_empty() {
            p.insert("owl:inverseOf".into(), Value::Array(inverses));
        }
        p.insert("rdfs:label".into(), json!(rt.name));
        name_keys(&mut p, &rt.name, rt.label.as_deref(), &[]);
        if !rt.disjoint_with.is_empty() {
            let disjoints: Vec<Value> = rt
                .disjoint_with
                .iter()
                .map(|d| json!({"@id": own_verb(d)}))
                .collect();
            p.insert("owl:propertyDisjointWith".into(), Value::Array(disjoints));
        }
        let chains: Vec<Value> = ir
            .schema
            .constraints
            .iter()
            .filter(|c| {
                ConstraintKind::parse(&c.kind) == Some(ConstraintKind::PropertyChain)
                    && c.target == rt.name
            })
            .map(|c| c.chain())
            .filter(|ch| ch.len() >= 2)
            .map(|ch| {
                let items: Vec<Value> = ch.iter().map(|r| json!({"@id": own_verb(r)})).collect();
                json!({ "@list": items })
            })
            .collect();
        if !chains.is_empty() {
            p.insert("owl:propertyChainAxiom".into(), Value::Array(chains));
        }
        if let Some(d) = &rt.description {
            p.insert("rdfs:comment".into(), json!(d));
        }
        if rt.source != "*" {
            p.insert("rdfs:domain".into(), json!({"@id": own_class(&rt.source)}));
        }
        if rt.target != "*" {
            p.insert("rdfs:range".into(), json!({"@id": own_class(&rt.target)}));
        }
        if let Some(s) = &rt.subclass_of {
            p.insert("rdfs:subPropertyOf".into(), json!({"@id": own_verb(s)}));
        }
        let mut eq: Vec<Value> = Vec::new();
        if let Some(i) = rt.iri.as_ref().filter(|i| **i != own_verb(&rt.name)) {
            eq.push(json!({"@id": i}));
        }
        eq.extend(rt.same_as.iter().map(|s| json!({"@id": s})));
        if !eq.is_empty() {
            p.insert("owl:equivalentProperty".into(), Value::Array(eq));
        }
        graph.push(Value::Object(p));
    }

    // Each `different_from` constraint is an `owl:AllDifferent`. Members are typed as the
    // run's own class (not the public `iri`) and named with `rdfs:label`.
    let mut individual = 0usize;
    for (i, c) in ir.schema.constraints.iter().enumerate() {
        if ConstraintKind::parse(&c.kind) != Some(ConstraintKind::DifferentFrom) {
            continue;
        }
        let members = c.members();
        if members.len() < 2 {
            continue;
        }
        let mut refs = Vec::with_capacity(members.len());
        for name in members {
            individual += 1;
            let id = format!("{}ind-{individual}", ns.vocab);
            graph.push(json!({
                "@id": id,
                "@type": own_class(&c.target),
                "rdfs:label": name,
            }));
            refs.push(json!({ "@id": id }));
        }
        graph.push(json!({
            "@id": format!("_:ad{i}"),
            "@type": "owl:AllDifferent",
            "owl:distinctMembers": { "@list": refs },
        }));
    }

    shapes(&ir, &ns, &class_iri, &verb_iri, &mut graph);
    for v in &graph {
        items.value(out, v)?;
    }
    out.write_all(b"]")?;
    if !ir.held.is_empty() {
        out.write_all(b",\"held\":")?;
        write_value(out, &ir.held)?;
    }
    out.write_all(b",\"meta\":")?;
    write_value(out, &ir.meta)?;
    out.write_all(b",\"schema\":")?;
    write_value(out, &ir.schema)?;
    out.write_all(b",\"source\":")?;
    write_value(out, &ir.source)?;
    out.write_all(b"}")
}

/// `fact_status` (`superseded` / `retracted`) and `retracted_reason` of a fact the source
/// corrected or withdrew.
fn status_keys(
    node: &mut Map<String, Value>,
    status: Option<crate::ir::FactStatus>,
    reason: Option<&str>,
) {
    if let Some(st) = status {
        node.insert("fact_status".into(), json!(st.as_str()));
        if let Some(r) = reason {
            node.insert("retracted_reason".into(), json!(r));
        }
    }
}

/// What else a type goes by, as in Turtle: `skos:prefLabel` for the label text its name
/// was made from, then each oboInOwl synonym predicate of
/// [`crate::schema::EntityTypeDef::synonym_predicates`]: `oboInOwl:hasExactSynonym` for its other names,
/// `oboInOwl:hasRelatedSynonym` for related terms and `skos:altLabel` read in (weaker
/// synonym evidence for Meta Ontology Lean, MOL-99; never a name predicate), and
/// `oboInOwl:hasBroadSynonym` / `oboInOwl:hasNarrowSynonym` for broader and narrower terms,
/// which Meta Ontology Lean does not read.
fn name_keys(
    node: &mut Map<String, Value>,
    name: &str,
    label: Option<&str>,
    synonyms: &[(&str, &[String])],
) {
    if let Some(l) = label.filter(|l| *l != name) {
        node.insert("skos:prefLabel".into(), json!(l));
    }
    for (p, v) in synonyms {
        if !v.is_empty() {
            node.insert(format!("oboInOwl:{p}"), json!(v));
        }
    }
}

/// A range bound or `sh:in` value as a JSON-LD literal of the property's XSD type.
fn typed_value(v: &Value, range: &str) -> Value {
    match v {
        Value::Number(n) if n.is_i64() || n.is_u64() => {
            json!({"@value": n.to_string(), "@type": "xsd:integer"})
        }
        Value::Number(n) => json!({"@value": n.to_string(), "@type": "xsd:decimal"}),
        Value::String(s) if range != "xsd:string" => json!({"@value": s, "@type": range}),
        other => other.clone(),
    }
}

/// One `sh:NodeShape` per entity type with rules, as Turtle writes them.
fn shapes(
    ir: &OntologyIR,
    ns: &Ns,
    class_iri: &dyn Fn(&str) -> String,
    verb_iri: &dyn Fn(&str) -> String,
    graph: &mut Vec<Value>,
) {
    let all = crate::schema::shacl::property_shapes(&ir.schema);
    for et in &ir.schema.entity_types {
        let blocks: Vec<Value> = all
            .iter()
            .filter(|s| s.entity_type == et.name)
            .map(|s| {
                let mut b = Map::new();
                let path = if s.relation {
                    verb_iri(&s.path)
                } else {
                    format!("{}{}", ns.vocab, s.path)
                };
                b.insert(
                    "sh:path".into(),
                    if s.inverse {
                        json!({"sh:inversePath": {"@id": path}})
                    } else {
                        json!({"@id": path})
                    },
                );
                let range = et
                    .properties
                    .get(&s.path)
                    .map(|d| xsd_range(&d.prop_type))
                    .unwrap_or("xsd:string");
                if let Some(q) = &s.qualified_class {
                    // A class-qualified `relation_count`: only edges that end at a `q` count.
                    b.insert(
                        "sh:qualifiedValueShape".into(),
                        json!({"sh:class": {"@id": class_iri(q)}}),
                    );
                    if let Some(n) = s.min_count {
                        b.insert("sh:qualifiedMinCount".into(), json!(n));
                    }
                    if let Some(n) = s.max_count {
                        b.insert("sh:qualifiedMaxCount".into(), json!(n));
                    }
                    return Value::Object(b);
                }
                if s.relation {
                    let far = ir
                        .schema
                        .relation_types
                        .iter()
                        .find(|r| r.name == s.path)
                        .map(|r| if s.inverse { &r.source } else { &r.target });
                    if let Some(f) = far.filter(|f| *f != "*") {
                        b.insert("sh:class".into(), json!({"@id": class_iri(f)}));
                    }
                }
                if let Some(n) = s.min_count {
                    b.insert("sh:minCount".into(), json!(n));
                }
                if let Some(n) = s.max_count {
                    b.insert("sh:maxCount".into(), json!(n));
                }
                if let Some(vals) = &s.values {
                    let items: Vec<Value> = vals
                        .iter()
                        .map(|v| typed_value(&Value::String(v.clone()), range))
                        .collect();
                    b.insert("sh:in".into(), json!({"@list": items}));
                }
                for (facet, v) in s.range_facets() {
                    let r = if facet.ends_with("Length") {
                        "xsd:integer"
                    } else {
                        range
                    };
                    b.insert(format!("sh:{facet}"), typed_value(v, r));
                }
                if let Some(p) = &s.pattern {
                    if let Some(re) = p.get("pattern") {
                        b.insert("sh:pattern".into(), re.clone());
                        let flags = p.get("flags").and_then(Value::as_str);
                        let unread = re
                            .as_str()
                            .map(|r| crate::schema::shacl::xpath_unread(r, flags))
                            .unwrap_or_default();
                        if !unread.is_empty() {
                            tracing::warn!(
                                format = "json_ld",
                                target = %format!("{}.{}", s.entity_type, s.path),
                                pattern = %re,
                                syntax = %unread.join(", "),
                                "SHACL: sh:pattern uses syntax outside XPath regex; Meta Ontology Lean will not read it"
                            );
                        }
                    }
                    if let Some(f) = p.get("flags") {
                        b.insert("sh:flags".into(), f.clone());
                    }
                }
                if let Some((facet, other)) = s.less_than_facet() {
                    b.insert(
                        format!("sh:{facet}"),
                        json!({"@id": format!("{}{}", ns.vocab, other)}),
                    );
                }
                Value::Object(b)
            })
            .collect();
        if blocks.is_empty() {
            continue;
        }
        let mut targets = vec![json!({"@id": format!("{}{}", ns.vocab, et.name)})];
        let public = json!({"@id": class_iri(&et.name)});
        if !targets.contains(&public) {
            targets.push(public);
        }
        let name = crate::schema::shacl::shape_name(&ir.schema, &et.name);
        graph.push(json!({
            "@id": format!("{}{name}", ns.vocab),
            "@type": "sh:NodeShape",
            "sh:targetClass": targets,
            "sh:property": blocks,
        }));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::OntologyIR;
    use crate::schema::{jsonld, turtle, OntologySchema};

    #[test]
    fn emits_owl_rules_on_own_vocab_only_and_roundtrips() {
        let schema: OntologySchema = serde_json::from_value(json!({
            "entity_types": [
                {
                    "name": "Person",
                    "iri": "https://schema.org/Person",
                    "disjoint_with": ["Company"],
                    "keys": ["email"],
                    "properties": {
                        "name": {"type": "string"},
                        "email": {"type": "string"},
                        "level": {"type": "string", "enum_values": ["junior", "senior"]},
                        "rank": {"type": "integer", "enum_values": ["1", "2"]}
                    }
                },
                {
                    "name": "Company",
                    "iri": "https://schema.org/Organization",
                    "disjoint_with": ["Person"],
                    "properties": {
                        "name": {"type": "string"}
                    }
                }
            ],
            "relation_types": [
                {
                    "name": "WORKS_FOR",
                    "source": "Person",
                    "target": "Company",
                    "cardinality": "many_to_one",
                    "iri": "https://schema.org/worksFor"
                },
                {
                    "name": "OWNS_BADGE",
                    "source": "Person",
                    "target": "Company",
                    "cardinality": "one_to_one"
                },
                {
                    "name": "EMPLOYED",
                    "source": "Company",
                    "target": "Person",
                    "cardinality": "one_to_many"
                },
                {
                    "name": "MENTORS",
                    "source": "Person",
                    "target": "Person"
                }
            ],
            "constraints": [
                {"kind": "irreflexive", "target": "MENTORS"}
            ]
        }))
        .unwrap();
        schema.validate().unwrap();

        let meta: crate::ir::ExtractionMeta = serde_json::from_value(json!({
            "input_modality": "text",
            "schema_mode": "strict",
            "extraction_strategy": "test",
            "cache_hit": false,
            "provider": "test",
            "model_used": "test",
            "elapsed_ms": 0
        }))
        .unwrap();
        let ir = OntologyIR {
            meta,
            schema,
            entities: Vec::new(),
            relations: Vec::new(),
            proposed_extensions: crate::ir::ProposedExtensions::default(),
            source: crate::ir::SourceMetadata::default(),
            passages: Vec::new(),
            glossary: Vec::new(),
            held: Vec::new(),
        };
        let doc = serialize_with_base(&ir, DEFAULT_BASE_IRI);
        let graph = doc["@graph"].as_array().unwrap();

        // Public IRIs must never carry schema rules directly.
        for n in graph {
            let id = n["@id"].as_str().unwrap_or_default();
            if id.starts_with("https://schema.org/") {
                for rule in [
                    "owl:disjointWith",
                    "owl:hasKey",
                    "rdfs:subClassOf",
                    "rdfs:domain",
                    "rdfs:range",
                ] {
                    assert!(
                        n.get(rule).is_none(),
                        "public IRI {id} polluted with {rule}: {n}"
                    );
                }
            }
        }

        let node = |id: &str| {
            graph
                .iter()
                .find(|n| n["@id"] == id)
                .unwrap_or_else(|| panic!("missing node {id}"))
        };

        let person = node("urn:ontology-anything:vocab:Person");
        assert_eq!(
            person["owl:disjointWith"],
            json!([{"@id": "urn:ontology-anything:vocab:Company"}])
        );
        assert_eq!(
            person["owl:hasKey"],
            json!({"@list": [{"@id": "urn:ontology-anything:vocab:email"}]})
        );

        let works_for = node("urn:ontology-anything:vocab:works_for");
        let wf_types = works_for["@type"].as_array().unwrap();
        assert!(wf_types.contains(&json!("owl:FunctionalProperty")));
        assert!(!wf_types.contains(&json!("owl:InverseFunctionalProperty")));

        let badge = node("urn:ontology-anything:vocab:owns_badge");
        let badge_types = badge["@type"].as_array().unwrap();
        assert!(badge_types.contains(&json!("owl:FunctionalProperty")));
        assert!(badge_types.contains(&json!("owl:InverseFunctionalProperty")));

        let employed = node("urn:ontology-anything:vocab:employed");
        let emp_types = employed["@type"].as_array().unwrap();
        assert!(!emp_types.contains(&json!("owl:FunctionalProperty")));
        assert!(emp_types.contains(&json!("owl:InverseFunctionalProperty")));

        let mentors = node("urn:ontology-anything:vocab:mentors");
        assert!(mentors["@type"]
            .as_array()
            .unwrap()
            .contains(&json!("owl:IrreflexiveProperty")));

        let level = node("urn:ontology-anything:vocab:level");
        assert_eq!(
            level["rdfs:range"],
            json!({"@type": "rdfs:Datatype", "owl:oneOf": {"@list": ["junior", "senior"]}})
        );
        let rank = node("urn:ontology-anything:vocab:rank");
        assert_eq!(
            rank["rdfs:range"],
            json!({
                "@type": "rdfs:Datatype",
                "owl:oneOf": {
                    "@list": [
                        {"@value": "1", "@type": "xsd:integer"},
                        {"@value": "2", "@type": "xsd:integer"}
                    ]
                }
            })
        );

        // Round-trip through `schema::jsonld` -> `schema::turtle::schema_from_triples`.
        let triples = jsonld::parse_terms(&doc).unwrap();
        let (rt_schema, warnings) = turtle::schema_from_triples(triples, "JSON-LD").unwrap();
        for rule in [
            "disjointWith",
            "hasKey",
            "Functional",
            "Irreflexive",
            "oneOf",
        ] {
            assert!(
                !warnings.iter().any(|w| w.contains(rule)),
                "round-trip should read {rule}: {warnings:?}"
            );
        }

        let rt_person = rt_schema
            .entity_types
            .iter()
            .find(|e| e.name == "Person")
            .unwrap();
        assert_eq!(rt_person.disjoint_with, vec!["Company"]);
        assert_eq!(rt_person.keys, vec!["email"]);
        assert_eq!(
            rt_person.properties["level"].enum_values,
            Some(vec!["junior".into(), "senior".into()])
        );
        assert_eq!(rt_person.properties["rank"].prop_type, "integer");
        assert_eq!(
            rt_person.properties["rank"].enum_values,
            Some(vec!["1".into(), "2".into()])
        );
        assert_eq!(
            rt_schema.cardinality_of("WORKS_FOR"),
            Some(crate::schema::Cardinality::ManyToOne)
        );
        assert_eq!(
            rt_schema.cardinality_of("OWNS_BADGE"),
            Some(crate::schema::Cardinality::OneToOne)
        );
        assert_eq!(
            rt_schema.cardinality_of("EMPLOYED"),
            Some(crate::schema::Cardinality::OneToMany)
        );
        assert!(rt_schema
            .constraints
            .iter()
            .any(|c| c.kind == "irreflexive" && c.target == "MENTORS"));
    }

    fn kin_ir() -> OntologyIR {
        let schema: OntologySchema = serde_json::from_value(json!({
            "entity_types": [{"name": "Person", "properties": {"name": {"type": "string"}}}],
            "relation_types": [
                {"name": "HAS_PARENT", "source": "Person", "target": "Person",
                 "iri": "http://example.org/kin#hasParent", "disjoint_with": ["HAS_CHILD", "HAS_SPOUSE"]},
                {"name": "HAS_CHILD", "source": "Person", "target": "Person"},
                {"name": "HAS_SPOUSE", "source": "Person", "target": "Person"},
                {"name": "HAS_BROTHER", "source": "Person", "target": "Person"},
                {"name": "HAS_UNCLE", "source": "Person", "target": "Person",
                 "iri": "http://example.org/kin#hasUncle"},
                {"name": "HAS_GREAT_UNCLE", "source": "Person", "target": "Person"}
            ],
            "constraints": [
                {"kind": "asymmetric", "target": "HAS_PARENT"},
                {"kind": "property_chain", "target": "HAS_UNCLE", "params": {"chain": ["HAS_PARENT", "HAS_BROTHER"]}},
                {"kind": "property_chain", "target": "HAS_GREAT_UNCLE", "params": {"chain": ["HAS_PARENT", "HAS_PARENT", "HAS_BROTHER"]}}
            ]
        }))
        .unwrap();
        schema.validate().unwrap();
        let meta: crate::ir::ExtractionMeta = serde_json::from_value(json!({
            "input_modality": "text", "schema_mode": "strict", "extraction_strategy": "test",
            "cache_hit": false, "provider": "test", "model_used": "test", "elapsed_ms": 0
        }))
        .unwrap();
        OntologyIR {
            meta,
            schema,
            entities: Vec::new(),
            relations: Vec::new(),
            proposed_extensions: crate::ir::ProposedExtensions::default(),
            source: crate::ir::SourceMetadata::default(),
            passages: Vec::new(),
            glossary: Vec::new(),
            held: Vec::new(),
        }
    }

    /// The relation rules of a schema read back: sorted `disjoint_with` per relation and
    /// `(kind, target, params)` constraints, sorted.
    fn rules_of(s: &OntologySchema) -> Value {
        let mut rts: Vec<Value> = s
            .relation_types
            .iter()
            .map(|r| {
                let mut d = r.disjoint_with.clone();
                d.sort();
                json!([r.name, d])
            })
            .collect();
        rts.sort_by_key(|v| v.to_string());
        let mut cs: Vec<Value> = s
            .constraints
            .iter()
            .map(|c| json!([c.kind, c.target, c.params]))
            .collect();
        cs.sort_by_key(|v| v.to_string());
        json!([rts, cs])
    }

    #[test]
    fn writes_the_same_shacl_shapes_as_turtle_and_reads_them_back() {
        let ir = crate::serializer::turtle::tests::shapes_ir();
        let doc = serialize(&ir);
        let graph = doc["@graph"].as_array().unwrap();
        let shape = graph
            .iter()
            .find(|n| n["@id"] == "urn:ontology-anything:vocab:PersonShape")
            .expect("Person shape");
        assert_eq!(shape["@type"], "sh:NodeShape");
        assert!(shape["sh:property"].as_array().unwrap().iter().any(|b| b
            == &json!({"sh:path": {"@id": "urn:ontology-anything:vocab:score"},
                       "sh:minExclusive": {"@value": "0", "@type": "xsd:integer"},
                       "sh:maxExclusive": {"@value": "1.5", "@type": "xsd:decimal"}})));
        let triples = jsonld::parse_terms(&doc).unwrap();
        let (back, w) = turtle::schema_from_triples(triples, "JSON-LD").unwrap();
        // A name on two types is an `owl:unionOf` domain, read by the shape, not by OWL.
        assert!(!w.iter().any(|x| x.contains("sh:")), "{w:?}");
        back.validate().unwrap();
        assert_eq!(
            crate::schema::shacl::property_shapes(&back),
            crate::schema::shacl::property_shapes(&ir.schema)
        );
    }

    #[test]
    fn writes_property_chain_disjoint_and_asymmetric_rules_and_reads_them_back() {
        let ir = kin_ir();
        let doc = serialize(&ir);
        let graph = doc["@graph"].as_array().unwrap();
        let node = |id: &str| graph.iter().find(|n| n["@id"] == id).unwrap();
        let v = "urn:ontology-anything:vocab:";
        let parent = node(&format!("{v}has_parent"));
        assert_eq!(
            parent["owl:propertyDisjointWith"],
            json!([{"@id": format!("{v}has_child")}, {"@id": format!("{v}has_spouse")}])
        );
        assert!(parent["@type"]
            .as_array()
            .unwrap()
            .contains(&json!("owl:AsymmetricProperty")));
        assert_eq!(
            node(&format!("{v}has_great_uncle"))["owl:propertyChainAxiom"],
            json!([{"@list": [
                {"@id": format!("{v}has_parent")},
                {"@id": format!("{v}has_parent")},
                {"@id": format!("{v}has_brother")}
            ]}])
        );
        // Public IRIs are never nodes of their own.
        assert!(!graph.iter().any(|n| n["@id"]
            .as_str()
            .is_some_and(|i| i.starts_with("http://example.org/kin#"))));
        let triples = jsonld::parse_terms(&doc).unwrap();
        let (back, w) = turtle::schema_from_triples(triples, "JSON-LD").unwrap();
        assert!(w.is_empty(), "{w:?}");
        back.validate().unwrap();
        assert_eq!(rules_of(&back), rules_of(&ir.schema));
        let report = crate::serializer::loss_report::compute_loss_report(
            &ir,
            crate::schema::OutputFormat::JsonLd,
            &doc,
        );
        assert!(report.lossless, "{report:?}");
        // A format that drops the rules says so.
        let mermaid = crate::serializer::loss_report::compute_loss_report(
            &ir,
            crate::schema::OutputFormat::Mermaid,
            &Value::String("graph LR".into()),
        );
        let lost: Vec<&str> = mermaid.losses.iter().map(|l| l.feature.as_str()).collect();
        for f in ["property_disjoint_with", "property_chain", "asymmetric"] {
            assert!(lost.contains(&f), "{mermaid:?}");
        }
    }
}
