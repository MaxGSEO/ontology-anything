//! Neo4j Ontology Graph Specification (OGS) models, version 3.0.0
//! (<https://neo4j.com/docs/ontology-graph-spec/>): written beside `neo4j_csv` as
//! `schema.ogs.json`, printed by `schema --ogs`, and read as `--schema`.
//!
//! An entity type is a node (`label`, or `labels.identifier` with its ancestors as
//! `labels.implied`, as ohi's LinkML generator writes them), a relation type a relationship
//! (`type`, `from` / `to` node, its `properties`). Neo4j's own fields hold property types,
//! `must_exist`, `key` (a `KEY` constraint for a key over several properties), `unique`,
//! `pattern`, `one_of`, `description`, `aliases`, `reference` (the IRI) and the
//! relationship counts of a cardinality or a minimum. What has no field there (relation
//! inheritance, `disjoint_with`, `same_as`, units, the other rules) goes under
//! `extensions.custom.ontology_anything`, which the spec keeps for tools' own data, so a
//! model read back is the schema written. [`feature_counts`] says which features Neo4j
//! reads natively and which only that extension keeps.

use std::collections::{HashMap, HashSet};

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use serde_yaml::{Mapping, Value as Y};

use super::linkml::{bool_at, entries, keys_of, names_at, str_at, Unread};
use super::{
    Cardinality, EntityTypeDef, IriSource, OntologySchema, PropertyDef, RelationTypeDef,
    SchemaConstraint,
};

/// The JSON Schema URL a model names in `schema`.
pub const SPEC: &str = "https://neo4j.com/docs/ontology-graph-spec/3.0.0/schema.json";
/// The model's file beside `neo4j_csv`'s CSV files.
pub const FILE: &str = "schema.ogs.json";
/// The key under `extensions.custom` this engine keeps its own data in.
pub const EXT: &str = "ontology_anything";
const SOURCE: &str = "Neo4j OGS schema";

/// True when `v` is an OGS model: `schema` names the spec, or it has `nodes`, `id` and
/// `version` and none of the other formats' sections.
pub fn looks_like_ogs(v: &Value) -> bool {
    let Some(m) = v.as_object() else {
        return false;
    };
    if m.get("schema")
        .and_then(Value::as_str)
        .is_some_and(|s| s.contains("ontology-graph-spec"))
    {
        return true;
    }
    !m.contains_key("entity_types")
        && !m.contains_key("classes")
        && m.get("nodes").is_some_and(Value::is_object)
        && m.get("id").is_some_and(Value::is_string)
        && m.contains_key("version")
}

/// `WORKS_FOR` -> `works-for`, `PersonRole` -> `person-role`.
pub fn kebab(s: &str) -> String {
    let mut out = String::new();
    let mut prev_lower = false;
    for c in s.chars() {
        if c.is_alphanumeric() {
            if c.is_uppercase() && prev_lower {
                out.push('-');
            }
            out.extend(c.to_lowercase());
            prev_lower = c.is_lowercase() || c.is_ascii_digit();
        } else if !out.is_empty() && !out.ends_with('-') {
            out.push('-');
            prev_lower = false;
        }
    }
    let t = out.trim_end_matches('-');
    if t.is_empty() {
        "x".into()
    } else {
        t.to_string()
    }
}

fn unique_id(base: String, taken: &mut HashSet<String>) -> String {
    let mut id = base.clone();
    let mut n = 2;
    while !taken.insert(id.clone()) {
        id = format!("{base}-{n}");
        n += 1;
    }
    id
}

/// The Neo4j type of a property type.
fn neo4j_type(t: &str) -> &'static str {
    if t.starts_with("ref:") {
        return "STRING";
    }
    match t.to_ascii_lowercase().as_str() {
        "string" | "text" => "STRING",
        "integer" | "int" => "INTEGER",
        "number" | "float" => "FLOAT",
        "boolean" | "bool" => "BOOLEAN",
        "date" => "DATE",
        "datetime" => "ZONED DATETIME",
        _ => "ANY",
    }
}

/// The property type of a Neo4j type, and whether it names that type exactly (a list,
/// a time, a point, a vector, a UUID or `ANY` has no property type of its own here).
fn engine_type(n: &str) -> (&'static str, bool) {
    let n = n.trim();
    if let Some(inner) = n.strip_prefix("LIST<").and_then(|r| r.strip_suffix('>')) {
        return (engine_type(inner).0, false);
    }
    match n {
        "STRING" => ("string", true),
        "INTEGER" => ("integer", true),
        "FLOAT" => ("number", true),
        "BOOLEAN" => ("boolean", true),
        "DATE" => ("date", true),
        "ZONED DATETIME" | "LOCAL DATETIME" => ("datetime", true),
        _ => ("string", false),
    }
}

/// An ordered object under construction (OGS models keep the schema's order).
#[derive(Default)]
struct Obj(Mapping);

impl Obj {
    fn put(&mut self, k: &str, v: impl Into<Y>) {
        self.0.insert(Y::from(k), v.into());
    }
    fn opt(&mut self, k: &str, v: Option<&str>) {
        if let Some(v) = v {
            self.put(k, v);
        }
    }
    fn flag(&mut self, k: &str, on: bool) {
        if on {
            self.put(k, true);
        }
    }
    fn list(&mut self, k: &str, items: &[String]) {
        if !items.is_empty() {
            self.put(k, strings(items));
        }
    }
    fn json(&mut self, k: &str, v: &impl Serialize) {
        if let Ok(y) = serde_yaml::to_value(v) {
            self.put(k, y);
        }
    }
    fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
    fn done(self) -> Y {
        Y::Mapping(self.0)
    }
    /// `extensions: {custom: {ontology_anything: <self>}}` into `owner`, when not empty.
    fn into_extension(self, owner: &mut Obj) {
        if self.is_empty() {
            return;
        }
        let mut custom = Obj::default();
        custom.put(EXT, self.done());
        let mut ext = Obj::default();
        ext.put("custom", custom.done());
        owner.put("extensions", ext.done());
    }
}

fn strings(items: &[String]) -> Y {
    Y::Sequence(items.iter().map(|s| Y::from(s.as_str())).collect())
}

/// How a property is written natively beside its definition.
#[derive(Default, Clone, Copy)]
struct Flags<'a> {
    key: bool,
    unique: bool,
    pattern: Option<&'a str>,
}

/// `one_of` is Neo4j's only for strings.
fn native_enum(p: &PropertyDef) -> bool {
    p.enum_values.is_some() && neo4j_type(&p.prop_type) == "STRING"
}

fn write_property(p: &PropertyDef, f: Flags<'_>) -> Y {
    let ty = neo4j_type(&p.prop_type);
    let mut o = Obj::default();
    o.put("type", ty);
    o.flag("must_exist", p.required);
    o.flag("unique", f.unique);
    o.flag("key", f.key);
    o.opt("description", p.description.as_deref());
    o.list("aliases", &p.aliases);
    o.opt("pattern", f.pattern);
    if native_enum(p) {
        o.put(
            "one_of",
            strings(p.enum_values.as_deref().unwrap_or_default()),
        );
    }
    let mut ext = Obj::default();
    if engine_type(ty).0 != p.prop_type {
        ext.put("type", p.prop_type.as_str());
    }
    ext.opt("unit", p.unit.as_deref());
    if !native_enum(p) {
        if let Some(e) = &p.enum_values {
            ext.put("enum_values", strings(e));
        }
    }
    ext.into_extension(&mut o);
    o.done()
}

/// `iri_source` is written only when reading it back by the rule (`user` for an `iri`)
/// would not give it.
fn iri_source_ext(ext: &mut Obj, iri: &Option<String>, src: &Option<IriSource>) {
    let by_rule = iri.as_ref().map(|_| IriSource::User);
    if *src != by_rule {
        match src {
            Some(s) => ext.json("iri_source", s),
            None => ext.put("iri_source", Y::Null),
        }
    }
}

/// The OGS model of `schema`: `id` names it (kebab-case), `name` is its title.
pub fn to_ogs(schema: &OntologySchema, id: &str, name: Option<&str>) -> Y {
    let entity = |n: &str| schema.entity_types.iter().find(|e| e.name == n);
    let relation = |n: &str| schema.relation_types.iter().find(|r| r.name == n);

    // Rules Neo4j states itself; the rest stay rules in the extension.
    let mut unique: HashSet<&str> = HashSet::new();
    let mut pattern: HashMap<&str, &str> = HashMap::new();
    let mut min_from: HashMap<&str, u64> = HashMap::new();
    let mut min_to: HashMap<&str, u64> = HashMap::new();
    let mut rest: Vec<&SchemaConstraint> = Vec::new();
    for c in &schema.constraints {
        let prop = c
            .target
            .split_once('.')
            .and_then(|(t, p)| Some((entity(t)?, p)))
            .and_then(|(e, p)| e.properties.get(p));
        let params = c.params.as_object();
        let native = match c.kind.as_str() {
            "unique" => c.params.is_null() && prop.is_some() && unique.insert(c.target.as_str()),
            "pattern" => match (prop, params) {
                (Some(p), Some(m))
                    if m.len() == 1
                        && !native_enum(p)
                        && !pattern.contains_key(c.target.as_str()) =>
                {
                    match m.get("pattern").and_then(Value::as_str) {
                        Some(pat) => {
                            pattern.insert(c.target.as_str(), pat);
                            true
                        }
                        None => false,
                    }
                }
                _ => false,
            },
            "relation_count" => {
                let rel = params
                    .and_then(|m| m.get("relation"))
                    .and_then(Value::as_str)
                    .and_then(relation);
                let min = params.and_then(|m| m.get("min")).and_then(Value::as_u64);
                let dir = params
                    .and_then(|m| m.get("direction"))
                    .and_then(Value::as_str);
                let len = params.map_or(0, |m| m.len());
                match (rel, min, dir) {
                    (Some(r), Some(n), None)
                        if len == 2
                            && r.source == c.target
                            && !min_from.contains_key(r.name.as_str()) =>
                    {
                        min_from.insert(r.name.as_str(), n);
                        true
                    }
                    (Some(r), Some(n), Some("in"))
                        if len == 3
                            && r.target == c.target
                            && !min_to.contains_key(r.name.as_str()) =>
                    {
                        min_to.insert(r.name.as_str(), n);
                        true
                    }
                    _ => false,
                }
            }
            _ => false,
        };
        if !native {
            rest.push(c);
        }
    }

    let mut taken = HashSet::new();
    let node_ids: Vec<String> = schema
        .entity_types
        .iter()
        .map(|e| unique_id(kebab(&e.name), &mut taken))
        .collect();
    let node_of = |name: &str| -> Option<&str> {
        schema
            .entity_types
            .iter()
            .position(|e| e.name == name)
            .map(|i| node_ids[i].as_str())
    };

    let mut nodes = Obj::default();
    for (e, nid) in schema.entity_types.iter().zip(&node_ids) {
        let mut n = Obj::default();
        let ancestors: Vec<String> = schema
            .ancestors(&e.name)
            .into_iter()
            .skip(1)
            .map(str::to_string)
            .collect();
        if ancestors.is_empty() {
            n.put("label", e.name.as_str());
        } else {
            let mut labels = Obj::default();
            labels.put("identifier", e.name.as_str());
            labels.put("implied", strings(&ancestors));
            n.put("labels", labels.done());
        }
        n.opt("description", e.description.as_deref());
        n.list("aliases", &e.synonyms);
        n.opt("reference", e.iri.as_deref());
        let flag_key = e.keys.len() == 1 && e.properties.contains_key(&e.keys[0]);
        let mut props = Obj::default();
        for (pname, p) in &e.properties {
            let target = format!("{}.{pname}", e.name);
            let flags = Flags {
                key: flag_key && e.keys[0] == *pname,
                unique: unique.contains(target.as_str()),
                pattern: pattern.get(target.as_str()).copied(),
            };
            props.put(pname, write_property(p, flags));
        }
        if !props.is_empty() {
            n.put("properties", props.done());
        }
        if !flag_key && !e.keys.is_empty() {
            let mut key = Obj::default();
            key.put("type", "KEY");
            key.put("properties", strings(&e.keys));
            let mut cs = Obj::default();
            cs.put(&format!("{nid}-key"), key.done());
            n.put("constraints", cs.done());
        }
        let mut ext = Obj::default();
        ext.list("related_synonyms", &e.related_synonyms);
        ext.list("broad_synonyms", &e.broad_synonyms);
        ext.list("narrow_synonyms", &e.narrow_synonyms);
        ext.opt("label", e.label.as_deref());
        iri_source_ext(&mut ext, &e.iri, &e.iri_source);
        ext.list("same_as", &e.same_as);
        ext.list("disjoint_with", &e.disjoint_with);
        ext.list("partition_key", &e.partition_key);
        // The reader added `name`; the source schema does not declare it.
        ext.flag("implied_name", e.implied_name);
        ext.into_extension(&mut n);
        nodes.put(nid, n.done());
    }

    let end = |name: &str, count: Option<u64>, max_one: bool| -> Y {
        let mut t = Obj::default();
        if name != "*" {
            match node_of(name) {
                Some(id) => t.put("node", id),
                None => t.put("label", name),
            }
        }
        if let Some(n) = count {
            t.put("min_count", n);
        }
        if max_one {
            t.put("max_count", 1u64);
        }
        t.done()
    };
    let mut taken = HashSet::new();
    let mut rels = Obj::default();
    for r in &schema.relation_types {
        let mut o = Obj::default();
        let card = r.cardinality.as_deref();
        let parsed = card.and_then(Cardinality::parse);
        // `many_to_many` and spellings other than the canonical one stay in the extension.
        let native_card =
            parsed.filter(|c| *c != Cardinality::ManyToMany && Some(c.as_str()) == card);
        o.put("type", r.name.as_str());
        o.put(
            "from",
            end(
                &r.source,
                min_from.get(r.name.as_str()).copied(),
                native_card.is_some_and(|c| c.single_target()),
            ),
        );
        o.put(
            "to",
            end(
                &r.target,
                min_to.get(r.name.as_str()).copied(),
                native_card.is_some_and(|c| c.single_source()),
            ),
        );
        let mut props = Obj::default();
        for (pname, p) in &r.properties {
            props.put(pname, write_property(p, Flags::default()));
        }
        if !props.is_empty() {
            o.put("properties", props.done());
        }
        o.opt("description", r.description.as_deref());
        o.opt("reference", r.iri.as_deref());
        let mut ext = Obj::default();
        if native_card.is_none() {
            ext.opt("cardinality", card);
        }
        ext.opt("label", r.label.as_deref());
        iri_source_ext(&mut ext, &r.iri, &r.iri_source);
        ext.list("same_as", &r.same_as);
        ext.opt("subclass_of", r.subclass_of.as_deref());
        ext.list("disjoint_with", &r.disjoint_with);
        if !r.key_columns.is_empty() {
            ext.json("key_columns", &r.key_columns);
        }
        ext.opt("key_name", r.key_name.as_deref());
        ext.into_extension(&mut o);
        rels.put(&unique_id(kebab(&r.name), &mut taken), o.done());
    }

    let mut m = Obj::default();
    m.put("schema", SPEC);
    m.put("version", "1");
    m.put("id", kebab(id).as_str());
    m.opt("name", name);
    m.put("nodes", nodes.done());
    m.put("relationships", rels.done());
    let mut ext = Obj::default();
    if !rest.is_empty() {
        ext.json("constraints", &rest);
    }
    ext.into_extension(&mut m);
    tracing::info!(
        nodes = schema.entity_types.len(),
        relationships = schema.relation_types.len(),
        native_rules = schema.constraints.len() - rest.len(),
        extension_rules = rest.len(),
        "ogs model written"
    );
    m.done()
}

/// [`to_ogs`] as pretty JSON text.
pub fn to_ogs_json(schema: &OntologySchema, id: &str, name: Option<&str>) -> String {
    serde_json::to_string_pretty(&to_ogs(schema, id, name)).unwrap_or_default()
}

/// `extensions.custom.ontology_anything` of an element.
fn own_ext(m: &Mapping) -> Option<&Mapping> {
    m.get("extensions")?.get("custom")?.get(EXT)?.as_mapping()
}

/// Warns of what an element's `extensions` hold beside this engine's own data.
fn other_extensions(m: &Mapping, what: &str, at: &str, unread: &mut Unread) {
    let Some(Y::Mapping(ext)) = m.get("extensions") else {
        return;
    };
    for k in keys_of(ext) {
        if k == "custom" {
            if let Some(Y::Mapping(c)) = ext.get("custom") {
                for ck in keys_of(c).filter(|ck| ck != EXT) {
                    unread.add(format!("{what} `extensions.custom.{ck}`"), at);
                }
            }
        } else {
            unread.add(format!("{what} `extensions.{k}`"), at);
        }
    }
}

fn unknown_keys(m: &Mapping, known: &[&str], what: &str, at: &str, unread: &mut Unread) {
    for k in keys_of(m) {
        if !known.contains(&k.as_str()) {
            unread.add(format!("{what} `{k}`"), at);
        }
    }
}

fn from_ext<T: for<'de> Deserialize<'de>>(ext: Option<&Mapping>, k: &str) -> Option<T> {
    serde_yaml::from_value(ext?.get(k)?.clone()).ok()
}

fn list_ext(ext: Option<&Mapping>, k: &str) -> Vec<String> {
    ext.map(|e| names_at(e, k)).unwrap_or_default()
}

/// `iri_source` from the extension when it says one (`null` included), else `user` for an IRI.
fn iri_source_of(ext: Option<&Mapping>, iri: &Option<String>) -> Option<IriSource> {
    match ext.and_then(|e| e.get("iri_source")) {
        Some(v) => serde_yaml::from_value(v.clone()).ok(),
        None => iri.as_ref().map(|_| IriSource::User),
    }
}

/// A property read back, with what Neo4j states beside it.
struct ReadProperty {
    name: String,
    def: PropertyDef,
    key: bool,
    unique: bool,
    pattern: Option<String>,
}

fn read_property(
    id: &str,
    m: &Mapping,
    at: &str,
    custom: bool,
    unread: &mut Unread,
) -> ReadProperty {
    let ext = if custom { own_ext(m) } else { None };
    let ty = str_at(m, "type").unwrap_or_else(|| "STRING".into());
    let (mapped, exact) = engine_type(&ty);
    let prop_type = match from_ext::<String>(ext, "type") {
        Some(t) => t,
        None => {
            if !exact {
                unread.add(
                    "Neo4j type with no property type (read as its item or string)",
                    format!("{at}: {ty}"),
                );
            }
            mapped.to_string()
        }
    };
    unknown_keys(
        m,
        &[
            "type",
            "must_exist",
            "unique",
            "key",
            "description",
            "aliases",
            "pattern",
            "one_of",
            "extensions",
            "name",
        ],
        "property",
        at,
        unread,
    );
    other_extensions(m, "property", at, unread);
    let enum_values = match m.get("one_of") {
        Some(_) => Some(names_at(m, "one_of")),
        None => from_ext(ext, "enum_values"),
    };
    ReadProperty {
        // OGS 1.x names the database property in `name`; 3.0.0 keys it by id.
        name: str_at(m, "name").unwrap_or_else(|| id.to_string()),
        def: PropertyDef {
            prop_type,
            required: bool_at(m, "must_exist"),
            description: str_at(m, "description"),
            enum_values,
            unit: from_ext(ext, "unit"),
            aliases: names_at(m, "aliases"),
        },
        key: bool_at(m, "key"),
        unique: bool_at(m, "unique"),
        pattern: str_at(m, "pattern"),
    }
}

/// Reads an OGS model (YAML or JSON text) into a schema and one warning per kind of thing
/// it could not hold.
pub fn schema_from_ogs_text(raw: &str) -> Result<(OntologySchema, Vec<String>), String> {
    let doc: Y = serde_yaml::from_str(raw).map_err(|e| e.to_string())?;
    read(&doc, true)
}

/// [`schema_from_ogs_text`] on a parsed model.
pub fn schema_from_ogs(doc: &Y) -> Result<(OntologySchema, Vec<String>), String> {
    read(doc, true)
}

/// `custom`: also read this engine's `extensions.custom.ontology_anything` (false reads
/// only what Neo4j itself reads, for [`feature_counts`]).
fn read(doc: &Y, custom: bool) -> Result<(OntologySchema, Vec<String>), String> {
    let Y::Mapping(top) = doc else {
        return Err("an OGS model is a mapping".into());
    };
    let mut unread = Unread::new(SOURCE);
    unknown_keys(
        top,
        &[
            "schema",
            "version",
            "id",
            "name",
            "nodes",
            "relationships",
            "extensions",
        ],
        "model",
        "model",
        &mut unread,
    );
    other_extensions(top, "model", "model", &mut unread);
    let nodes = entries(top.get("nodes"));
    if nodes.is_empty() {
        return Err("no OGS `nodes` found".into());
    }
    let name_of_node: Vec<(String, String)> = nodes
        .iter()
        .map(|(id, n)| {
            let name = n
                .get("labels")
                .and_then(Y::as_mapping)
                .and_then(|l| str_at(l, "identifier"))
                .or_else(|| str_at(n, "label"))
                .unwrap_or_else(|| id.clone());
            (id.clone(), name)
        })
        .collect();
    let node_names: HashSet<&str> = name_of_node.iter().map(|(_, n)| n.as_str()).collect();
    let implied_of = |n: &Mapping| -> Vec<String> {
        n.get("labels")
            .and_then(Y::as_mapping)
            .map(|l| names_at(l, "implied"))
            .unwrap_or_default()
    };

    let mut entity_types = Vec::new();
    let mut constraints: Vec<SchemaConstraint> = Vec::new();
    for ((_, n), (_, name)) in nodes.iter().zip(&name_of_node) {
        let ext = if custom { own_ext(n) } else { None };
        unknown_keys(
            n,
            &[
                "label",
                "labels",
                "properties",
                "constraints",
                "extensions",
                "description",
                "aliases",
                "reference",
            ],
            "node",
            name,
            &mut unread,
        );
        other_extensions(n, "node", name, &mut unread);
        // The nearest ancestor: the implied node label that implies the most others.
        let implied = implied_of(n);
        let parent = implied
            .iter()
            .filter(|l| node_names.contains(l.as_str()))
            .max_by_key(|l| {
                nodes
                    .iter()
                    .zip(&name_of_node)
                    .find(|(_, (_, nm))| nm == *l)
                    .map_or(0, |((_, pn), _)| implied_of(pn).len())
            })
            .cloned();
        for l in implied.iter().filter(|l| !node_names.contains(l.as_str())) {
            unread.add("implied label with no node", format!("{name}: {l}"));
        }
        if let Some(Y::Mapping(l)) = n.get("labels") {
            for o in names_at(l, "optional") {
                unread.add("optional label", format!("{name}: {o}"));
            }
        }
        let iri = str_at(n, "reference");
        let mut et = EntityTypeDef {
            name: name.clone(),
            description: str_at(n, "description"),
            properties: Default::default(),
            keys: Vec::new(),
            synonyms: names_at(n, "aliases"),
            related_synonyms: list_ext(ext, "related_synonyms"),
            broad_synonyms: list_ext(ext, "broad_synonyms"),
            narrow_synonyms: list_ext(ext, "narrow_synonyms"),
            label: from_ext(ext, "label"),
            iri_source: iri_source_of(ext, &iri),
            iri,
            same_as: list_ext(ext, "same_as"),
            subclass_of: parent,
            disjoint_with: list_ext(ext, "disjoint_with"),
            partition_key: list_ext(ext, "partition_key"),
            implied_name: ext.is_some_and(|e| bool_at(e, "implied_name")),
        };
        let mut ids: HashMap<String, String> = HashMap::new();
        for (pid, pm) in entries(n.get("properties")) {
            let at = format!("{name}.{pid}");
            let p = read_property(&pid, &pm, &at, custom, &mut unread);
            ids.insert(pid, p.name.clone());
            if p.key && !et.keys.contains(&p.name) {
                et.keys.push(p.name.clone());
            }
            let target = format!("{name}.{}", p.name);
            if p.unique {
                constraints.push(SchemaConstraint {
                    kind: "unique".into(),
                    target: target.clone(),
                    params: Value::Null,
                });
            }
            if let Some(pat) = p.pattern {
                constraints.push(SchemaConstraint {
                    kind: "pattern".into(),
                    target,
                    params: json!({ "pattern": pat }),
                });
            }
            et.properties.insert(p.name, p.def);
        }
        for (cid, c) in entries(n.get("constraints")) {
            let props: Vec<String> = names_at(&c, "properties")
                .into_iter()
                .map(|p| ids.get(&p).cloned().unwrap_or(p))
                .collect();
            let at = format!("{name}.{cid}");
            match (str_at(&c, "type").as_deref(), props.as_slice()) {
                (Some("KEY"), _) => {
                    for p in props.iter() {
                        if !et.keys.contains(p) {
                            et.keys.push(p.clone());
                        }
                    }
                }
                (Some("UNIQUE"), [p]) => constraints.push(SchemaConstraint {
                    kind: "unique".into(),
                    target: format!("{name}.{p}"),
                    params: Value::Null,
                }),
                (Some("EXISTS"), _) => {
                    for p in &props {
                        if let Some(d) = et.properties.get_mut(p) {
                            d.required = true;
                        }
                    }
                }
                (Some(t), _) => unread.add(format!("node constraint `{t}`"), at),
                (None, _) => unread.add("node constraint with no type", at),
            }
        }
        entity_types.push(et);
    }

    let node_name = |id: &str| -> Option<String> {
        name_of_node
            .iter()
            .find(|(i, _)| i == id)
            .map(|(_, n)| n.clone())
    };
    let mut relation_types = Vec::new();
    for (rid, r) in entries(top.get("relationships")) {
        let ext = if custom { own_ext(&r) } else { None };
        let name = str_at(&r, "type").unwrap_or_else(|| rid.to_ascii_uppercase().replace('-', "_"));
        unknown_keys(
            &r,
            &[
                "type",
                "from",
                "to",
                "properties",
                "constraints",
                "extensions",
                "description",
                "reference",
            ],
            "relationship",
            &name,
            &mut unread,
        );
        other_extensions(&r, "relationship", &name, &mut unread);
        if r.contains_key("aliases") {
            unread.add("relationship `aliases`", name.clone());
        }
        if r.contains_key("constraints") {
            unread.add("relationship `constraints`", name.clone());
        }
        let ends: Vec<(String, Option<u64>, Option<u64>)> = ["from", "to"]
            .iter()
            .map(|side| {
                let t = r
                    .get(*side)
                    .and_then(Y::as_mapping)
                    .cloned()
                    .unwrap_or_default();
                let end = str_at(&t, "node")
                    .and_then(|id| node_name(&id))
                    .or_else(|| str_at(&t, "label"))
                    .unwrap_or_else(|| "*".into());
                let count = t.get("count").and_then(Y::as_u64);
                let min = t.get("min_count").and_then(Y::as_u64).or(count);
                let max = t.get("max_count").and_then(Y::as_u64).or(count);
                (end, min, max)
            })
            .collect();
        let (source, smin, smax) = ends[0].clone();
        let (target, tmin, tmax) = ends[1].clone();
        let derived = match (smax == Some(1), tmax == Some(1)) {
            (true, true) => Some(Cardinality::OneToOne),
            (true, false) => Some(Cardinality::ManyToOne),
            (false, true) => Some(Cardinality::OneToMany),
            _ => None,
        };
        for (end, min, max, dir) in [
            (&source, smin, smax, None),
            (&target, tmin, tmax, Some("in")),
        ] {
            let max = max.filter(|m| *m != 1);
            if (min.is_none() && max.is_none()) || end == "*" {
                continue;
            }
            let mut params = json!({ "relation": name });
            if let Some(m) = min {
                params["min"] = json!(m);
            }
            if let Some(m) = max {
                params["max"] = json!(m);
            }
            if let Some(d) = dir {
                params["direction"] = json!(d);
            }
            constraints.push(SchemaConstraint {
                kind: "relation_count".into(),
                target: end.clone(),
                params,
            });
        }
        let mut properties = std::collections::BTreeMap::new();
        for (pid, pm) in entries(r.get("properties")) {
            let at = format!("{name}.{pid}");
            let p = read_property(&pid, &pm, &at, custom, &mut unread);
            if p.key || p.unique || p.pattern.is_some() {
                unread.add("key, unique or pattern on a relationship property", at);
            }
            properties.insert(p.name, p.def);
        }
        let iri = str_at(&r, "reference");
        relation_types.push(RelationTypeDef {
            name: name.clone(),
            description: str_at(&r, "description"),
            source,
            target,
            properties,
            cardinality: from_ext::<String>(ext, "cardinality")
                .or_else(|| derived.map(|c| c.as_str().to_string())),
            label: from_ext(ext, "label"),
            iri_source: iri_source_of(ext, &iri),
            iri,
            same_as: list_ext(ext, "same_as"),
            subclass_of: from_ext(ext, "subclass_of"),
            disjoint_with: list_ext(ext, "disjoint_with"),
            key_columns: from_ext(ext, "key_columns").unwrap_or_default(),
            key_name: from_ext(ext, "key_name"),
            separator: None,
        });
    }
    if custom {
        if let Some(extra) = from_ext::<Vec<SchemaConstraint>>(own_ext(top), "constraints") {
            constraints.extend(extra);
        }
    }
    let mut warnings = Vec::new();
    let relation_types =
        super::load::merge_relations_by_name(&entity_types, relation_types, &mut warnings, SOURCE);
    let mut out = unread.warnings();
    out.extend(warnings);
    if custom {
        tracing::info!(
            nodes = entity_types.len(),
            relationships = relation_types.len(),
            constraints = constraints.len(),
            warnings = out.len(),
            "ogs model read"
        );
    }
    Ok((
        OntologySchema {
            entity_types,
            relation_types,
            constraints,
        },
        out,
    ))
}

/// How much of one schema feature an OGS model kept: `native` items Neo4j reads from its
/// own fields, `kept` those plus the ones only `extensions.custom.ontology_anything`
/// holds, of `total` in the schema.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct OgsFeature {
    pub feature: String,
    pub kept: usize,
    pub total: usize,
    pub native: usize,
}

/// One feature's items, each as a text that holds its whole value.
type Items = fn(&OntologySchema) -> Vec<String>;

fn props_of(s: &OntologySchema, relations: bool) -> Vec<(&str, &str, &PropertyDef)> {
    if relations {
        s.relation_types
            .iter()
            .flat_map(|r| {
                r.properties
                    .iter()
                    .map(move |(k, p)| (r.name.as_str(), k.as_str(), p))
            })
            .collect()
    } else {
        s.entity_types
            .iter()
            .flat_map(|e| {
                e.properties
                    .iter()
                    .map(move |(k, p)| (e.name.as_str(), k.as_str(), p))
            })
            .collect()
    }
}

const FEATURES: &[(&str, Items)] = &[
    ("entity_types", |s| {
        s.entity_types.iter().map(|e| e.name.clone()).collect()
    }),
    ("relation_types", |s| {
        s.relation_types
            .iter()
            .map(|r| format!("{}:{}->{}", r.name, r.source, r.target))
            .collect()
    }),
    ("properties", |s| {
        props_of(s, false)
            .into_iter()
            .map(|(t, k, p)| format!("{t}.{k}:{}", p.prop_type))
            .collect()
    }),
    ("relation_properties", |s| {
        props_of(s, true)
            .into_iter()
            .map(|(t, k, p)| format!("{t}.{k}:{}", p.prop_type))
            .collect()
    }),
    ("required", |s| {
        props_of(s, false)
            .into_iter()
            .chain(props_of(s, true))
            .filter(|(_, _, p)| p.required)
            .map(|(t, k, _)| format!("{t}.{k}"))
            .collect()
    }),
    ("keys", |s| {
        s.entity_types
            .iter()
            .flat_map(|e| e.keys.iter().map(move |k| format!("{}.{k}", e.name)))
            .collect()
    }),
    ("enums", |s| {
        props_of(s, false)
            .into_iter()
            .chain(props_of(s, true))
            .filter_map(|(t, k, p)| Some(format!("{t}.{k}={:?}", p.enum_values.as_ref()?)))
            .collect()
    }),
    ("units", |s| {
        props_of(s, false)
            .into_iter()
            .chain(props_of(s, true))
            .filter_map(|(t, k, p)| Some(format!("{t}.{k}={}", p.unit.as_ref()?)))
            .collect()
    }),
    ("descriptions", |s| {
        let types = s
            .entity_types
            .iter()
            .filter_map(|e| Some(format!("{}={}", e.name, e.description.as_ref()?)));
        let rels = s
            .relation_types
            .iter()
            .filter_map(|r| Some(format!("{}={}", r.name, r.description.as_ref()?)));
        let props = props_of(s, false)
            .into_iter()
            .chain(props_of(s, true))
            .filter_map(|(t, k, p)| Some(format!("{t}.{k}={}", p.description.as_ref()?)));
        types.chain(rels).chain(props).collect()
    }),
    ("aliases", |s| {
        let types = s
            .entity_types
            .iter()
            .flat_map(|e| e.synonyms.iter().map(move |a| format!("{}={a}", e.name)));
        let props = props_of(s, false)
            .into_iter()
            .chain(props_of(s, true))
            .flat_map(|(t, k, p)| p.aliases.iter().map(move |a| format!("{t}.{k}={a}")));
        types.chain(props).collect()
    }),
    ("other_synonyms", |s| {
        s.entity_types
            .iter()
            .flat_map(|e| {
                e.related_synonyms
                    .iter()
                    .map(move |a| format!("{}~{a}", e.name))
                    .chain(
                        e.broad_synonyms
                            .iter()
                            .map(move |a| format!("{}>{a}", e.name)),
                    )
                    .chain(
                        e.narrow_synonyms
                            .iter()
                            .map(move |a| format!("{}<{a}", e.name)),
                    )
            })
            .collect()
    }),
    ("iris", |s| {
        s.entity_types
            .iter()
            .map(|e| (&e.name, &e.iri, &e.iri_source))
            .chain(
                s.relation_types
                    .iter()
                    .map(|r| (&r.name, &r.iri, &r.iri_source)),
            )
            .filter_map(|(n, i, src)| Some(format!("{n}={}({src:?})", i.as_ref()?)))
            .collect()
    }),
    ("labels", |s| {
        s.entity_types
            .iter()
            .map(|e| (&e.name, &e.label))
            .chain(s.relation_types.iter().map(|r| (&r.name, &r.label)))
            .filter_map(|(n, l)| Some(format!("{n}={}", l.as_ref()?)))
            .collect()
    }),
    ("inheritance", |s| {
        s.entity_types
            .iter()
            .filter_map(|e| Some(format!("{}<{}", e.name, e.subclass_of.as_ref()?)))
            .collect()
    }),
    ("relation_inheritance", |s| {
        s.relation_types
            .iter()
            .filter_map(|r| Some(format!("{}<{}", r.name, r.subclass_of.as_ref()?)))
            .collect()
    }),
    ("cardinality", |s| {
        s.relation_types
            .iter()
            .filter_map(|r| Some(format!("{}={}", r.name, r.cardinality.as_ref()?)))
            .collect()
    }),
    ("disjoint_with", |s| {
        s.entity_types
            .iter()
            .map(|e| (&e.name, &e.disjoint_with))
            .chain(s.relation_types.iter().map(|r| (&r.name, &r.disjoint_with)))
            .flat_map(|(n, d)| d.iter().map(move |x| format!("{n}!{x}")))
            .collect()
    }),
    ("same_as", |s| {
        s.entity_types
            .iter()
            .map(|e| (&e.name, &e.same_as))
            .chain(s.relation_types.iter().map(|r| (&r.name, &r.same_as)))
            .flat_map(|(n, d)| d.iter().map(move |x| format!("{n}={x}")))
            .collect()
    }),
    ("partition_keys", |s| {
        s.entity_types
            .iter()
            .flat_map(|e| {
                e.partition_key
                    .iter()
                    .map(move |k| format!("{}.{k}", e.name))
            })
            .collect()
    }),
    ("composite_foreign_keys", |s| {
        s.relation_types
            .iter()
            .filter(|r| !r.key_columns.is_empty() || r.key_name.is_some())
            .map(|r| format!("{}={:?}/{:?}", r.name, r.key_columns, r.key_name))
            .collect()
    }),
    ("constraints", |s| {
        s.constraints
            .iter()
            .map(|c| serde_json::to_string(c).unwrap_or_default())
            .collect()
    }),
];

/// Per schema feature, how many of `schema`'s items the OGS model `text` keeps in Neo4j's
/// own fields (`native`) and in all (`kept`), read back from the text itself. Features the
/// schema does not use are left out, except entity and relation types.
pub fn feature_counts(schema: &OntologySchema, text: &str) -> Vec<OgsFeature> {
    let doc: Option<Y> = serde_yaml::from_str(text).ok();
    let native = doc.as_ref().and_then(|d| read(d, false).ok()).map(|r| r.0);
    let full = doc.as_ref().and_then(|d| read(d, true).ok()).map(|r| r.0);
    let mut out = Vec::new();
    for (feature, items) in FEATURES {
        let want = items(schema);
        if want.is_empty() && !matches!(*feature, "entity_types" | "relation_types") {
            continue;
        }
        let count = |got: &Option<OntologySchema>| -> usize {
            let Some(g) = got else { return 0 };
            let have: HashSet<String> = items(g).into_iter().collect();
            want.iter().filter(|w| have.contains(*w)).count()
        };
        out.push(OgsFeature {
            feature: feature.to_string(),
            kept: count(&full),
            total: want.len(),
            native: count(&native),
        });
    }
    tracing::debug!(features = out.len(), "ogs features counted");
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kebab_ids() {
        assert_eq!(kebab("WORKS_FOR"), "works-for");
        assert_eq!(kebab("PersonRole"), "person-role");
        assert_eq!(kebab("A b"), "a-b");
        assert_eq!(kebab("__"), "x");
    }

    #[test]
    fn neo4j_types_map_both_ways() {
        for t in ["string", "integer", "number", "boolean", "date", "datetime"] {
            assert_eq!(engine_type(neo4j_type(t)), (t, true));
        }
        assert_eq!(engine_type("LIST<INTEGER>"), ("integer", false));
        assert_eq!(engine_type("LOCAL TIME"), ("string", false));
    }
}
