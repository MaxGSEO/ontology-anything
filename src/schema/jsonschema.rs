//! Reads a JSON Schema (draft-07, 2019-09, 2020-12; JSON or YAML) into an
//! [`OntologySchema`].
//!
//! - every object in `$defs` / `definitions` -> an entity type (a root schema with
//!   `properties` is one too, named by its `title`).
//! - `properties` -> properties (`string`, `integer`, `number`, `boolean`; `format: date`
//!   / `date-time`), `enum` / `const` (inline or a `$ref` to an enum definition) ->
//!   `enum_values`, `description` -> description.
//! - a property that is a `$ref` to an object definition -> a `many_to_one` relation type
//!   named after the property (`employer_id` -> `EMPLOYER`, `worksFor` -> `WORKS_FOR`);
//!   an array whose `items` is such a `$ref` -> `one_to_many`.
//! - `allOf` with a `$ref` -> `subclass_of` (its other members' properties are merged);
//!   `not: {"$ref": ...}` -> `disjoint_with`; `x-key` (a name or a list) -> `keys`.
//! - `required` -> `required` constraints, `pattern` -> `pattern`, `minimum` / `maximum`
//!   -> `range`.
//!
//! Keywords that state a rule the schema cannot hold (`oneOf`, `anyOf`, `if` / `then`,
//! `patternProperties`, `dependentRequired`...) are counted by kind and returned as
//! warnings.

use serde_json::{json, Map, Value};
use std::collections::{BTreeMap, HashMap};

use super::turtle::upper_snake;
use super::{EntityTypeDef, OntologySchema, PropertyDef, RelationTypeDef, SchemaConstraint};

/// True when `v` reads as a JSON Schema rather than this engine's schema or an
/// auto-ontology-mcp export.
pub fn looks_like_json_schema(v: &Value) -> bool {
    let Some(m) = v.as_object() else { return false };
    if m.contains_key("entity_types") || m.contains_key("relation_types") {
        return false;
    }
    m.get("$schema")
        .and_then(Value::as_str)
        .is_some_and(|s| s.contains("json-schema"))
        || m.get("$defs").is_some_and(Value::is_object)
        || m.get("definitions").is_some_and(Value::is_object)
        || (m.get("type").and_then(Value::as_str) == Some("object")
            && m.get("properties").is_some_and(Value::is_object))
}

/// Keywords whose rule has no place in the schema.
const UNREAD: &[&str] = &[
    "oneOf",
    "anyOf",
    "if",
    "then",
    "else",
    "patternProperties",
    "dependentRequired",
    "dependentSchemas",
    "dependencies",
    "propertyNames",
    "unevaluatedProperties",
    "minProperties",
    "maxProperties",
    "contains",
    "minItems",
    "maxItems",
    "uniqueItems",
    "exclusiveMinimum",
    "exclusiveMaximum",
    "multipleOf",
    "minLength",
    "maxLength",
];

fn ref_name(r: &str) -> Option<&str> {
    r.strip_prefix("#/$defs/")
        .or_else(|| r.strip_prefix("#/definitions/"))
        .filter(|n| !n.is_empty() && !n.contains('/'))
}

fn is_object_def(d: &Value) -> bool {
    d.get("type").and_then(Value::as_str) == Some("object")
        || d.get("properties").is_some()
        || d.get("allOf").is_some()
}

fn enum_of(d: &Value) -> Option<Vec<String>> {
    let show = |v: &Value| match v {
        Value::String(s) => Some(s.clone()),
        Value::Number(_) | Value::Bool(_) => Some(v.to_string()),
        _ => None,
    };
    if let Some(a) = d.get("enum").and_then(Value::as_array) {
        let vs: Vec<String> = a.iter().filter_map(show).collect();
        return (!vs.is_empty()).then_some(vs);
    }
    d.get("const").and_then(show).map(|v| vec![v])
}

fn prim_type(d: &Value) -> &'static str {
    let t = match d.get("type") {
        Some(Value::Array(a)) => a
            .iter()
            .filter_map(Value::as_str)
            .find(|t| *t != "null")
            .unwrap_or("string"),
        Some(Value::String(s)) => s.as_str(),
        _ => "string",
    };
    match (t, d.get("format").and_then(Value::as_str)) {
        ("integer", _) => "integer",
        ("number", _) => "number",
        ("boolean", _) => "boolean",
        (_, Some("date")) => "date",
        (_, Some("date-time")) => "datetime",
        _ => "string",
    }
}

struct Reader<'a> {
    defs: Map<String, Value>,
    entity_defs: Vec<String>,
    constraints: Vec<SchemaConstraint>,
    relations: Vec<RelationTypeDef>,
    ref_rel_names: HashMap<(String, String), String>,
    unread: Vec<(String, Vec<String>)>,
    _root: &'a Value,
}

impl Reader<'_> {
    fn not_read(&mut self, kind: &str, target: String) {
        match self.unread.iter_mut().find(|(k, _)| k == kind) {
            Some((_, t)) => t.push(target),
            None => self.unread.push((kind.to_string(), vec![target])),
        }
    }

    fn entity_ref(&self, d: &Value) -> Option<String> {
        let r = d.get("$ref").and_then(Value::as_str).and_then(ref_name)?;
        self.entity_defs
            .contains(&r.to_string())
            .then(|| r.to_string())
    }

    fn scan_unread(&mut self, d: &Value, at: &str) {
        let Some(m) = d.as_object() else { return };
        for k in UNREAD {
            if m.contains_key(*k) {
                self.not_read(&format!("JSON Schema {k}"), at.to_string());
            }
        }
    }

    fn entity(&mut self, name: &str, d: &Value) -> EntityTypeDef {
        let mut et = EntityTypeDef {
            name: name.to_string(),
            description: d
                .get("description")
                .and_then(Value::as_str)
                .map(str::to_string),
            properties: BTreeMap::new(),
            keys: Vec::new(),
            synonyms: Vec::new(),
            iri: None,
            iri_source: None,
            same_as: Vec::new(),
            subclass_of: None,
            disjoint_with: Vec::new(),
            partition_key: Vec::new(),
            implied_name: false,
            related_synonyms: Vec::new(),
            broad_synonyms: Vec::new(),
            narrow_synonyms: Vec::new(),
            label: None,
        };
        self.scan_unread(d, name);
        // allOf: a $ref is the parent, other members add properties.
        let mut parts: Vec<Value> = vec![d.clone()];
        if let Some(all) = d.get("allOf").and_then(Value::as_array) {
            for a in all {
                if let Some(p) = self.entity_ref(a) {
                    if et.subclass_of.is_none() {
                        et.subclass_of = Some(p);
                    } else {
                        self.not_read(
                            "JSON Schema allOf with a second parent",
                            format!("{name} -> {p}"),
                        );
                    }
                } else {
                    self.scan_unread(a, name);
                    parts.push(a.clone());
                }
            }
        }
        if let Some(n) = d.get("not") {
            match self.entity_ref(n) {
                Some(o) if o != name => et.disjoint_with.push(o),
                _ => self.not_read("JSON Schema not", name.to_string()),
            }
        }
        for part in &parts {
            if let Some(props) = part.get("properties").and_then(Value::as_object) {
                for (p, pd) in props {
                    self.property(&mut et, p, pd);
                }
            }
            if let Some(req) = part.get("required").and_then(Value::as_array) {
                for r in req.iter().filter_map(Value::as_str) {
                    self.constraints.push(SchemaConstraint {
                        kind: "required".into(),
                        target: format!("{name}.{r}"),
                        params: Value::Null,
                    });
                }
            }
        }
        et.keys = match d.get("x-key") {
            Some(Value::String(k)) => vec![k.clone()],
            Some(Value::Array(a)) => a
                .iter()
                .filter_map(Value::as_str)
                .map(str::to_string)
                .collect(),
            _ if et.subclass_of.is_none() && et.properties.contains_key("name") => {
                vec!["name".into()]
            }
            _ => Vec::new(),
        };
        et
    }

    fn add_relation(&mut self, source: &str, prop: &str, target: String, card: &str, pd: &Value) {
        let base = upper_snake(prop.strip_suffix("_id").unwrap_or(prop));
        let mut name = base.clone();
        if self.relations.iter().any(|r| r.name == name) {
            let prefixed = format!("{}_{}", upper_snake(source), base);
            name = prefixed.clone();
            let mut n = 2usize;
            while self.relations.iter().any(|r| r.name == name) {
                name = format!("{prefixed}_{n}");
                n += 1;
            }
        }
        self.ref_rel_names
            .insert((source.to_string(), prop.to_string()), name.clone());
        self.relations.push(RelationTypeDef {
            aliases: Vec::new(),
            roles: Default::default(),
            name,
            description: pd
                .get("description")
                .and_then(Value::as_str)
                .map(str::to_string),
            source: source.to_string(),
            target,
            properties: BTreeMap::new(),
            cardinality: Some(card.to_string()),
            iri: None,
            iri_source: None,
            same_as: Vec::new(),
            subclass_of: None,
            disjoint_with: Vec::new(),
            key_columns: Vec::new(),
            key_name: None,
            label: None,
            separator: None,
        });
    }

    fn property(&mut self, et: &mut EntityTypeDef, p: &str, pd: &Value) {
        let at = format!("{}.{p}", et.name);
        if let Some(t) = self.entity_ref(pd) {
            self.add_relation(&et.name, p, t, "many_to_one", pd);
            return;
        }
        if let Some(t) = pd.get("items").and_then(|i| self.entity_ref(i)) {
            self.add_relation(&et.name, p, t, "one_to_many", pd);
            return;
        }
        self.scan_unread(pd, &at);
        // A $ref to a non-object definition (an enum or a string format) is read in place.
        let resolved = pd
            .get("$ref")
            .and_then(Value::as_str)
            .and_then(ref_name)
            .and_then(|r| self.defs.get(r).cloned());
        let d = resolved.as_ref().unwrap_or(pd);
        let d = match (d.get("type").and_then(Value::as_str), d.get("items")) {
            (Some("array"), Some(items)) => items,
            _ => d,
        };
        if let Some(pat) = d.get("pattern").and_then(Value::as_str) {
            self.constraints.push(SchemaConstraint {
                kind: "pattern".into(),
                target: at.clone(),
                params: json!({ "pattern": pat }),
            });
        }
        let (min, max) = (d.get("minimum"), d.get("maximum"));
        if min.is_some() || max.is_some() {
            let mut params = json!({});
            if let Some(m) = min {
                params["min"] = m.clone();
            }
            if let Some(m) = max {
                params["max"] = m.clone();
            }
            self.constraints.push(SchemaConstraint {
                kind: "range".into(),
                target: at.clone(),
                params,
            });
        }
        et.properties.insert(
            p.to_string(),
            PropertyDef {
                prop_type: prim_type(d).to_string(),
                required: false,
                description: pd
                    .get("description")
                    .or_else(|| d.get("description"))
                    .and_then(Value::as_str)
                    .map(str::to_string),
                enum_values: enum_of(d),
                unit: None,
                aliases: Vec::new(),
            },
        );
    }
}

/// [`schema_from_json_schema`] plus one warning per kind of keyword it could not read.
pub fn schema_from_json_schema_with_warnings(
    v: &Value,
) -> Result<(OntologySchema, Vec<String>), String> {
    let mut defs = Map::new();
    for key in ["definitions", "$defs"] {
        if let Some(m) = v.get(key).and_then(Value::as_object) {
            defs.extend(m.clone());
        }
    }
    let mut entity_defs: Vec<String> = defs
        .iter()
        .filter(|(_, d)| is_object_def(d))
        .map(|(k, _)| k.clone())
        .collect();
    let root_name = v
        .get("title")
        .and_then(Value::as_str)
        .map(|t| t.split_whitespace().collect::<String>())
        .filter(|t| !t.is_empty())
        .unwrap_or_else(|| "Root".into());
    let root_is_entity = v.get("properties").is_some_and(Value::is_object);
    if root_is_entity {
        entity_defs.insert(0, root_name.clone());
    }
    let mut r = Reader {
        defs: defs.clone(),
        entity_defs: entity_defs.clone(),
        constraints: Vec::new(),
        relations: Vec::new(),
        ref_rel_names: HashMap::new(),
        unread: Vec::new(),
        _root: v,
    };
    let mut entity_types = Vec::new();
    for name in &entity_defs {
        let d = if root_is_entity && *name == root_name {
            v.clone()
        } else {
            defs[name].clone()
        };
        entity_types.push(r.entity(name, &d));
    }
    if !root_is_entity {
        r.scan_unread(v, "root");
    }
    if entity_types.is_empty() {
        return Err("the JSON Schema defines no object in $defs, definitions or properties".into());
    }
    super::sql::required_links_to_counts(&mut r.constraints, &r.relations, |ent, prop| {
        r.ref_rel_names
            .get(&(ent.to_string(), prop.to_string()))
            .cloned()
    });
    let warnings: Vec<String> = r
        .unread
        .into_iter()
        .map(|(kind, targets)| {
            format!(
                "{kind} not read ({}): {}",
                targets.len(),
                targets.join("; ")
            )
        })
        .collect();
    tracing::info!(
        definitions = entity_types.len(),
        relations = r.relations.len(),
        constraints = r.constraints.len(),
        not_read = warnings.len(),
        "schema read from JSON Schema"
    );
    Ok((
        OntologySchema {
            entity_types,
            relation_types: r.relations,
            constraints: r.constraints,
        },
        warnings,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_defs_refs_arrays_and_enums() {
        let v = json!({
            "$schema": "https://json-schema.org/draft/2020-12/schema",
            "$defs": {
                "Status": {"enum": ["open", "closed"]},
                "Team": {"type": "object", "properties": {"name": {"type": "string"},
                    "members": {"type": "array", "items": {"$ref": "#/$defs/Person"}}}},
                "Person": {"type": "object", "required": ["name"], "properties": {
                    "name": {"type": "string"}, "status": {"$ref": "#/$defs/Status"},
                    "employer_id": {"$ref": "#/$defs/Team"},
                    "contact": {"oneOf": [{"type": "string"}, {"type": "integer"}]}}}
            }
        });
        assert!(looks_like_json_schema(&v));
        let (s, w) = schema_from_json_schema_with_warnings(&v).unwrap();
        let names: Vec<&str> = s.entity_types.iter().map(|e| e.name.as_str()).collect();
        assert_eq!(names, ["Person", "Team"]);
        let rels: Vec<(&str, &str)> = s
            .relation_types
            .iter()
            .map(|r| (r.name.as_str(), r.cardinality.as_deref().unwrap()))
            .collect();
        assert_eq!(
            rels,
            [("EMPLOYER", "many_to_one"), ("MEMBERS", "one_to_many")]
        );
        assert_eq!(
            s.entity_types[0].properties["status"]
                .enum_values
                .as_ref()
                .unwrap()
                .len(),
            2
        );
        assert!(
            w.iter()
                .any(|w| w.starts_with("JSON Schema oneOf not read (1)")),
            "{w:?}"
        );
    }
}
