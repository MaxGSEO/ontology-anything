//! Schema rules that cannot all be kept are named when the schema is read: which type or
//! property, and a minimal set of rules. For every rule a report names, the schema without
//! that one rule has a small model written by hand here, which `validate_graph` passes: the
//! role Meta Ontology Lean's counter-models play since MOL-134. Offline, no model call.

use std::path::{Path, PathBuf};
use std::process::Command;

use ontology_engine::ir::{Entity, Relation};
use ontology_engine::pipeline::validator::validate_graph;
use ontology_engine::schema::contradictions::find;
use ontology_engine::schema::load::schema_from_text;
use ontology_engine::schema::{ExtractionOptions, OntologySchema, SchemaMode};
use serde_json::{json, Value};

/// What an API request with this schema reports: warnings about contradictions, and
/// `meta.schema_contradictions`.
fn read(schema: &Value) -> (Vec<String>, Value) {
    let raw = json!({"schema_mode": "strict", "ontology_schema": schema}).to_string();
    let o = ExtractionOptions::parse(&raw).expect("options parse");
    o.validate()
        .expect("a contradiction is warned about, never refused");
    let lines = o
        .schema_warnings
        .iter()
        .filter(|w| w.contains("can have no valid") || w.contains("can hold no value"))
        .cloned()
        .collect();
    (lines, json!(o.schema_contradictions))
}

/// `schema` without one rule, found by what the report says of it alone.
fn without(schema: &Value, rule: &Value) -> Value {
    let mut s = schema.clone();
    if rule.get("kind").is_some() {
        let list = s["constraints"].as_array_mut().unwrap();
        let at = list.iter().position(|c| c == rule);
        list.remove(at.unwrap_or_else(|| panic!("{rule} is not a constraint of the schema")));
        return s;
    }
    let (list, name) = match rule.get("relation_type") {
        Some(n) => ("relation_types", n),
        None => ("entity_types", &rule["entity_type"]),
    };
    let ty = s[list]
        .as_array_mut()
        .unwrap()
        .iter_mut()
        .find(|t| &t["name"] == name)
        .unwrap_or_else(|| panic!("{rule} names no type"));
    if let Some(p) = rule.get("property") {
        let def = &mut ty["properties"][p.as_str().unwrap()];
        for key in ["required", "enum_values"] {
            if let Some(v) = rule.get(key) {
                assert_eq!(&def[key], v, "{rule} is written there");
                def.as_object_mut().unwrap().remove(key);
            }
        }
        return s;
    }
    for end in ["source", "target"] {
        if let Some(v) = rule.get(end) {
            assert_eq!(&ty[end], v, "{rule} is written there");
            ty[end] = json!("*");
        }
    }
    s
}

/// Whether a contradiction of `ty` (of its `property`, or of the type itself) is found.
fn reports(schema: &Value, ty: &str, property: Option<&str>) -> bool {
    let schema: OntologySchema = serde_json::from_value(schema.clone()).unwrap();
    find(&schema)
        .items
        .iter()
        .any(|c| c.type_name == ty && c.property.as_deref() == property)
}

/// Violations of a model: `(id, type, properties)` and `(type, source, target)`.
fn violations(
    schema: &Value,
    entities: &[(&str, &str, Value)],
    relations: &[(&str, &str, &str)],
) -> Vec<String> {
    let mut schema: OntologySchema = serde_json::from_value(schema.clone()).unwrap();
    schema.expand_inheritance();
    let (entities, relations) = facts(entities, relations);
    validate_graph(&schema, SchemaMode::Strict, &entities, &relations)
        .into_iter()
        .map(|v| v.message)
        .collect()
}

fn facts(
    entities: &[(&str, &str, Value)],
    relations: &[(&str, &str, &str)],
) -> (Vec<Entity>, Vec<Relation>) {
    let entities = entities
        .iter()
        .map(|(id, ty, p)| {
            serde_json::from_value(json!({"id": id, "type": ty, "properties": p})).unwrap()
        })
        .collect();
    let relations = relations
        .iter()
        .enumerate()
        .map(|(i, (ty, s, t))| {
            serde_json::from_value(
                json!({"id": format!("r{i}"), "type": ty, "source_id": s, "target_id": t}),
            )
            .unwrap()
        })
        .collect();
    (entities, relations)
}

type Model<'a> = (
    Vec<(&'a str, &'a str, Value)>,
    Vec<(&'a str, &'a str, &'a str)>,
);

/// The schema reports exactly one contradiction, on `ty` (and `property`), and it names
/// exactly the rules of `models`; without any one of them, that rule's model is valid.
fn one_contradiction(
    schema: &Value,
    ty: &str,
    property: Option<&str>,
    models: &[(Value, Model)],
) -> String {
    let (lines, found) = read(schema);
    assert_eq!(found.as_array().unwrap().len(), 1, "{found:#}");
    assert_eq!(lines.len(), 1, "{lines:?}");
    assert_eq!(found[0]["type"], ty);
    assert_eq!(found[0].get("property").and_then(Value::as_str), property);
    let rules = found[0]["rules"].as_array().unwrap();
    for (rule, (entities, relations)) in models {
        assert!(rules.contains(rule), "{rule} missing in {rules:#?}");
        let rest = without(schema, rule);
        assert_eq!(
            violations(&rest, entities, relations),
            Vec::<String>::new(),
            "without {rule}"
        );
        assert!(
            !violations(schema, entities, relations).is_empty(),
            "with {rule} the model breaks the schema"
        );
        assert!(
            entities
                .iter()
                .any(|(_, t, p)| *t == ty && property.is_none_or(|name| !p[name].is_null())),
            "the model fills what was reported"
        );
        assert!(
            !reports(&rest, ty, property),
            "it is not reported without {rule}"
        );
    }
    assert_eq!(rules.len(), models.len(), "{rules:#?}");
    lines[0].clone()
}

fn count(target: &str, params: Value) -> Value {
    json!({"kind": "relation_count", "target": target, "params": params})
}

/// Rules that have nothing to do with any case below.
fn unrelated() -> Vec<Value> {
    vec![
        count("Team", json!({"relation": "OWNS", "max": 3})),
        count("Person", json!({"relation": "OWNS", "max": 1})),
        json!({"kind": "range", "target": "Team.size", "params": {"min": 1, "max": 9}}),
        json!({"kind": "pattern", "target": "Person.email", "params": {"pattern": "@"}}),
        json!({"kind": "irreflexive", "target": "RUNS"}),
    ]
}

fn staff(constraints: Vec<Value>) -> Value {
    let mut all = unrelated();
    all.extend(constraints);
    json!({
        "entity_types": [
            {"name": "Person", "properties": {
                "name": {"type": "string"}, "age": {"type": "integer"},
                "email": {"type": "string"}}},
            {"name": "Lead", "subclass_of": "Person"},
            {"name": "Team", "disjoint_with": ["Person"],
             "properties": {"size": {"type": "integer"}}},
            {"name": "Squad", "subclass_of": "Team"}
        ],
        "relation_types": [
            {"name": "RUNS", "source": "Person", "target": "Team"},
            {"name": "STARTED", "source": "Person", "target": "Team", "subclass_of": "RUNS"},
            {"name": "OWNS", "source": "*", "target": "*"}
        ],
        "constraints": all
    })
}

// ------------------------------------------------------------------ the three cases

#[test]
fn inherited_maximum_below_a_minimum() {
    let max = count("Person", json!({"relation": "RUNS", "max": 1}));
    let min = count("Lead", json!({"relation": "RUNS", "min": 2}));
    let schema = staff(vec![max.clone(), min.clone()]);
    let teams = vec![
        ("l", "Lead", json!({})),
        ("a", "Team", json!({})),
        ("b", "Team", json!({})),
    ];
    let line = one_contradiction(
        &schema,
        "Lead",
        None,
        &[
            (
                max,
                (teams.clone(), vec![("RUNS", "l", "a"), ("RUNS", "l", "b")]),
            ),
            (min, (vec![("l", "Lead", json!({}))], vec![])),
        ]
        .map(|(r, m)| (r, m)),
    );
    assert_eq!(
        line,
        "type 'Lead' can have no valid entity: RUNS needs at least 2 (constraint on Lead) \
         but at most 1 (constraint on Person); remove or change one of these rules"
    );
}

#[test]
fn a_required_property_no_value_fits_empties_the_type() {
    let low = json!({"kind": "range", "target": "Person.age", "params": {"min": 10}});
    let high = json!({"kind": "range", "target": "Lead.age", "params": {"max": 5}});
    let required = json!({"kind": "required", "target": "Lead.age", "params": {}});
    let schema = staff(vec![low.clone(), high.clone(), required.clone()]);
    let lead = |p: Value| (vec![("l", "Lead", p)], vec![]);
    let line = one_contradiction(
        &schema,
        "Lead",
        None,
        &[
            (low, lead(json!({"age": 5}))),
            (high, lead(json!({"age": 10}))),
            (required, lead(json!({}))),
        ],
    );
    assert!(
        line.starts_with("type 'Lead' can have no valid entity: age "),
        "{line}"
    );
    for part in [
        "is required",
        "at least 10",
        "at most 5",
        "Person.age",
        "Lead.age",
    ] {
        assert!(line.contains(part), "{part:?} in {line}");
    }
}

/// The same with the property's own `required: true`, which the report names by its type
/// and property.
#[test]
fn required_written_on_the_property_is_named_where_it_stands() {
    let low = json!({"kind": "range", "target": "Person.age", "params": {"min": 10}});
    let high = json!({"kind": "range", "target": "Lead.age", "params": {"max": 5}});
    let mut schema = staff(vec![low.clone(), high.clone()]);
    schema["entity_types"][0]["properties"]["age"]["required"] = json!(true);
    let lead = |p: Value| (vec![("l", "Lead", p)], vec![]);
    one_contradiction(
        &schema,
        "Lead",
        None,
        &[
            (low, lead(json!({"age": 5}))),
            (high, lead(json!({"age": 10}))),
            (
                json!({"entity_type": "Person", "property": "age", "required": true}),
                lead(json!({})),
            ),
        ],
    );
}

#[test]
fn a_minimum_on_a_type_that_cannot_be_that_end() {
    let min = count("Team", json!({"relation": "STARTED", "min": 1}));
    let mut schema = staff(vec![min.clone()]);
    schema["relation_types"][1]["source"] = json!("*");
    let line = one_contradiction(
        &schema,
        "Team",
        None,
        &[
            (min, (vec![("t", "Team", json!({}))], vec![])),
            (
                json!({"relation_type": "RUNS", "source": "Person"}),
                (
                    vec![("t", "Team", json!({})), ("s", "Team", json!({}))],
                    vec![("STARTED", "t", "s"), ("STARTED", "s", "t")],
                ),
            ),
        ],
    );
    assert_eq!(
        line,
        "type 'Team' and its subtype can have no valid entity: STARTED needs at least 1 \
         (constraint on Team) but RUNS only starts from Person (source of RUNS); \
         remove or change one of these rules"
    );
}

// ---------------------------------------------------------------- the other forms

/// `owl:minCardinality 2` and `owl:maxCardinality 1` on one property.
#[test]
fn owl_minimum_and_maximum() {
    const OWL: &str = r#"
@prefix : <http://example.org/o#> .
@prefix owl: <http://www.w3.org/2002/07/owl#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
@prefix xsd: <http://www.w3.org/2001/XMLSchema#> .
:Person a owl:Class . :Team a owl:Class .
:runs a owl:ObjectProperty ; rdfs:domain :Person ; rdfs:range :Team .
:Person rdfs:subClassOf
  [ a owl:Restriction ; owl:onProperty :runs ; owl:minCardinality "2"^^xsd:nonNegativeInteger ] ,
  [ a owl:Restriction ; owl:onProperty :runs ; owl:maxCardinality "1"^^xsd:nonNegativeInteger ] .
"#;
    let (schema, _, _) = schema_from_text(OWL, "ttl").expect("Turtle reads");
    let schema = serde_json::to_value(schema).unwrap();
    let (lines, found) = read(&json!(OWL));
    assert_eq!(lines.len(), 1, "{lines:?}");
    assert!(
        lines[0].contains("type 'Person' can have no valid entity"),
        "{lines:?}"
    );
    let rules = found[0]["rules"].as_array().unwrap();
    assert_eq!(rules.len(), 2, "{rules:#?}");
    let relation = rules[0]["params"]["relation"].as_str().unwrap().to_string();
    for rule in rules {
        let rest = without(&schema, rule);
        let teams = [
            ("p", "Person", json!({"name": "P"})),
            ("a", "Team", json!({"name": "A"})),
            ("b", "Team", json!({"name": "B"})),
        ];
        let two = [(relation.as_str(), "p", "a"), (relation.as_str(), "p", "b")];
        let runs = if rule["params"].get("max").is_some() {
            &two[..]
        } else {
            &[]
        };
        assert_eq!(
            violations(&rest, &teams, runs),
            Vec::<String>::new(),
            "without {rule}"
        );
    }

    // The same file through `--schema`.
    let dir = tempfile::tempdir().unwrap();
    let file = dir.path().join("o.ttl");
    std::fs::write(&file, OWL).unwrap();
    let out = cli(&["schema", file.to_str().unwrap()]);
    assert!(out.status.success(), "warned, not refused");
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(err.contains(&lines[0]), "{err}");
}

#[test]
fn an_optional_property_no_value_fits_leaves_the_type() {
    let low = json!({"kind": "range", "target": "Person.age",
                     "params": {"min": 5, "min_exclusive": true}});
    let high = json!({"kind": "range", "target": "Lead.age", "params": {"max": 5}});
    let schema = staff(vec![low.clone(), high.clone()]);
    let line = one_contradiction(
        &schema,
        "Lead",
        Some("age"),
        &[
            (low, (vec![("l", "Lead", json!({"age": 5}))], vec![])),
            (high, (vec![("l", "Lead", json!({"age": 6}))], vec![])),
        ],
    );
    assert!(
        line.starts_with("property 'age' of type 'Lead' can hold no value: age "),
        "{line}"
    );
    // The type itself can have entities.
    assert!(violations(&schema, &[("l", "Lead", json!({}))], &[]).is_empty());
}

#[test]
fn a_type_that_needs_an_empty_type_is_empty() {
    let max = count("Team", json!({"relation": "OWNS", "max": 0}));
    let min = count("Squad", json!({"relation": "OWNS", "min": 1}));
    let needs = count(
        "Person",
        json!({"relation": "RUNS", "class": "Squad", "min": 1}),
    );
    let schema = staff(vec![max.clone(), min.clone(), needs.clone()]);
    let (lines, found) = read(&schema);
    let types: Vec<&str> = found
        .as_array()
        .unwrap()
        .iter()
        .map(|c| c["type"].as_str().unwrap())
        .collect();
    assert_eq!(
        types,
        ["Squad", "Person"],
        "the cause comes first: {lines:#?}"
    );
    assert_eq!(found[0]["rules"], json!([min, max]));
    assert_eq!(found[1]["rules"], json!([needs, min, max]));
    let p = ("p", "Person", json!({}));
    let (s, t) = (("s", "Squad", json!({})), ("t", "Team", json!({})));
    let full = [p.clone(), s, t];
    for (rule, entities, relations) in [
        (
            &max,
            &full[..],
            &[("RUNS", "p", "s"), ("OWNS", "s", "t")][..],
        ),
        (&min, &full[..], &[("RUNS", "p", "s")][..]),
        (&needs, &[p][..], &[][..]),
    ] {
        let rest = without(&schema, rule);
        assert_eq!(
            violations(&rest, entities, relations),
            Vec::<String>::new(),
            "{rule}"
        );
    }
    assert!(
        lines[1].contains("type 'Person' and its subtype"),
        "{}",
        lines[1]
    );
}

/// Enums that share no value, an enum outside a range, and an enum no pattern matches.
#[test]
fn enums_against_enums_ranges_and_patterns() {
    let en = |t: &str, v: Value| json!({"kind": "enum", "target": t, "params": {"values": v}});
    let cases = [
        (
            en("Person.email", json!(["a@x", "b@x"])),
            en("Lead.email", json!(["c@x", "d@x"])),
            "email",
            json!("c@x"),
            json!("a@x"),
        ),
        (
            json!({"kind": "range", "target": "Person.age", "params": {"min": 18}}),
            en("Lead.age", json!([3, 4])),
            "age",
            json!(3),
            json!(20),
        ),
        (
            json!({"kind": "pattern", "target": "Person.name", "params": {"pattern": "^[A-Z]"}}),
            en("Lead.name", json!(["ann", "bob"])),
            "name",
            json!("ann"),
            json!("Ann"),
        ),
        (
            json!({"kind": "range", "target": "Person.name", "params": {"min_length": 4}}),
            json!({"kind": "range", "target": "Lead.name", "params": {"max_length": 3}}),
            "name",
            json!("Ann"),
            json!("Anna"),
        ),
        (
            json!({"kind": "range", "target": "Person.age",
                   "params": {"min": 1, "min_exclusive": true}}),
            json!({"kind": "range", "target": "Lead.age",
                   "params": {"max": 2, "max_exclusive": true}}),
            "age",
            json!(1),
            json!(2),
        ),
    ];
    for (parent, child, property, without_parent, without_child) in cases {
        let schema = staff(vec![parent.clone(), child.clone()]);
        one_contradiction(
            &schema,
            "Lead",
            Some(property),
            &[
                (
                    parent,
                    (
                        vec![("l", "Lead", json!({property: without_parent}))],
                        vec![],
                    ),
                ),
                (
                    child,
                    (
                        vec![("l", "Lead", json!({property: without_child}))],
                        vec![],
                    ),
                ),
            ],
        );
    }
}

/// A minimum on a sub-relation counts against the maximum of the relation above it.
#[test]
fn sub_relation_minimum_against_the_parent_maximum() {
    let max = count("Person", json!({"relation": "RUNS", "max": 0}));
    let min = count("Person", json!({"relation": "STARTED", "min": 1}));
    let schema = staff(vec![max.clone(), min.clone()]);
    let pair = vec![("p", "Person", json!({})), ("t", "Team", json!({}))];
    one_contradiction(
        &schema,
        "Person",
        None,
        &[
            (max, (pair.clone(), vec![("STARTED", "p", "t")])),
            (min, (pair, vec![])),
        ],
    );
}

/// Relation types have properties too, and a type that needs such a relation is empty.
#[test]
fn a_relation_type_no_relation_fits() {
    let low = json!({"kind": "range", "target": "RUNS.since", "params": {"min": 2000}});
    let high = json!({"kind": "range", "target": "STARTED.since", "params": {"max": 1999}});
    let needs = count("Lead", json!({"relation": "STARTED", "min": 1}));
    let mut schema = staff(vec![low, high, needs.clone()]);
    schema["relation_types"][0]["properties"] =
        json!({"since": {"type": "integer", "required": true}});
    let (lines, found) = read(&schema);
    assert_eq!(lines.len(), 2, "{lines:#?}");
    assert!(lines[0].starts_with("relation type 'STARTED' can have no valid relation"));
    assert_eq!(found[0]["rules"].as_array().unwrap().len(), 3, "{found:#}");
    assert_eq!(found[1]["type"], "Lead");
    assert_eq!(found[1]["rules"].as_array().unwrap().len(), 4, "{found:#}");
    assert!(found[1]["rules"].as_array().unwrap().contains(&needs));
}

/// Two mistakes on one type are two reports, so one run names both.
#[test]
fn separate_mistakes_are_named_separately() {
    let schema = staff(vec![
        count("Person", json!({"relation": "RUNS", "max": 1})),
        count("Lead", json!({"relation": "RUNS", "min": 2})),
        json!({"kind": "range", "target": "Person.age", "params": {"min": 10}}),
        json!({"kind": "range", "target": "Lead.age", "params": {"max": 5}}),
        json!({"kind": "required", "target": "Lead.age", "params": {}}),
    ]);
    let (lines, found) = read(&schema);
    assert_eq!(lines.len(), 2, "{lines:#?}");
    let mut sizes: Vec<usize> = found
        .as_array()
        .unwrap()
        .iter()
        .map(|c| c["rules"].as_array().unwrap().len())
        .collect();
    sizes.sort();
    assert_eq!(sizes, [2, 3], "{found:#}");
}

// ------------------------------------------------------------------ not contradictions

#[test]
fn rules_that_can_be_kept_together_are_not_reported() {
    let person_enum = |values: Value| {
        let mut s = staff(vec![]);
        s["entity_types"][0]["properties"]["name"]["enum_values"] = json!(["a", "b"]);
        s["entity_types"][1]["properties"] =
            json!({"name": {"type": "string", "required": true, "enum_values": values}});
        s
    };
    let pair = vec![
        ("l", "Lead", json!({})),
        ("t", "Team", json!({})),
        ("u", "Team", json!({})),
    ];
    let cases: Vec<(&str, Value, Model)> = vec![
        (
            "a maximum of one class does not bound all partners",
            staff(vec![
                count(
                    "Person",
                    json!({"relation": "RUNS", "class": "Squad", "max": 1}),
                ),
                count("Lead", json!({"relation": "RUNS", "min": 2})),
            ]),
            (pair.clone(), vec![("RUNS", "l", "t"), ("RUNS", "l", "u")]),
        ),
        (
            "a maximum the other way round",
            staff(vec![
                count(
                    "Person",
                    json!({"relation": "RUNS", "direction": "in", "max": 0}),
                ),
                count("Lead", json!({"relation": "RUNS", "min": 2})),
            ]),
            (pair, vec![("RUNS", "l", "t"), ("RUNS", "l", "u")]),
        ),
        (
            "two types that need each other",
            staff(vec![
                count("Person", json!({"relation": "RUNS", "min": 1})),
                count(
                    "Team",
                    json!({"relation": "RUNS", "direction": "in", "min": 1}),
                ),
            ]),
            (
                vec![("p", "Person", json!({})), ("t", "Team", json!({}))],
                vec![("RUNS", "p", "t")],
            ),
        ),
        (
            "a subtype's own enum replaces its parent's",
            person_enum(json!(["c"])),
            (vec![("l", "Lead", json!({"name": "c"}))], vec![]),
        ),
        (
            "a minimum only a subtype can meet leaves the parent type non-empty",
            {
                let mut s = staff(vec![count("Person", json!({"relation": "OWNS", "min": 1}))]);
                s["relation_types"][2]["source"] = json!("Lead");
                s
            },
            (vec![("l", "Lead", json!({}))], vec![("OWNS", "l", "l")]),
        ),
        (
            "touching inclusive bounds leave one value",
            staff(vec![
                json!({"kind": "range", "target": "Person.age", "params": {"min": 5}}),
                json!({"kind": "range", "target": "Lead.age", "params": {"max": 5}}),
                json!({"kind": "required", "target": "Lead.age", "params": {}}),
            ]),
            (vec![("l", "Lead", json!({"age": 5}))], vec![]),
        ),
        (
            "two patterns are not compared",
            staff(vec![
                json!({"kind": "pattern", "target": "Person.name", "params": {"pattern": "^a"}}),
                json!({"kind": "pattern", "target": "Lead.name", "params": {"pattern": "z$"}}),
            ]),
            (vec![("l", "Lead", json!({"name": "az"}))], vec![]),
        ),
        (
            "an undeclared property can hold a list, which a range lets through",
            staff(vec![
                json!({"kind": "range", "target": "Person.score", "params": {"min": 5}}),
                json!({"kind": "range", "target": "Lead.score", "params": {"max": 1}}),
                json!({"kind": "required", "target": "Lead.score", "params": {}}),
            ]),
            (vec![("l", "Lead", json!({"score": [3]}))], vec![]),
        ),
    ];
    for (why, schema, (entities, relations)) in cases {
        let (lines, found) = read(&schema);
        assert!(lines.is_empty(), "{why}: {lines:?}");
        assert_eq!(found, json!([]), "{why}");
        assert_eq!(
            violations(&schema, &entities, &relations),
            Vec::<String>::new(),
            "{why}"
        );
    }
}

/// Twelve rules that clash in many ways, alone, in pairs and through other types.
fn pool() -> Vec<Value> {
    let range =
        |target: &str, params: Value| json!({"kind": "range", "target": target, "params": params});
    let required = |target: &str| json!({"kind": "required", "target": target, "params": {}});
    vec![
        count("Person", json!({"relation": "RUNS", "max": 0})),
        count("Person", json!({"relation": "RUNS", "max": 1})),
        count("Lead", json!({"relation": "RUNS", "min": 1, "max": 1})),
        count("Lead", json!({"relation": "STARTED", "min": 2})),
        count(
            "Squad",
            json!({"relation": "RUNS", "direction": "in", "min": 1}),
        ),
        count("Team", json!({"relation": "RUNS", "min": 1})),
        count(
            "Lead",
            json!({"relation": "RUNS", "class": "Squad", "min": 1}),
        ),
        range("Person.age", json!({"min": 10})),
        range("Lead.age", json!({"max": 5})),
        required("Person.age"),
        range("Squad.size", json!({"min": 4, "max": 3})),
        required("Team.size"),
    ]
}

/// The pool's schemas, one for each set of rules.
fn pool_schema(mask: usize) -> Value {
    let rules = pool().into_iter().enumerate();
    staff(
        rules
            .filter(|(i, _)| mask >> i & 1 == 1)
            .map(|(_, r)| r)
            .collect(),
    )
}

/// The rules of each report are contradictory by themselves, and no smaller part of them is.
#[test]
fn every_report_is_minimal_over_generated_schemas() {
    let mut count = 0;
    for mask in (0..1usize << pool().len()).step_by(5) {
        let schema = pool_schema(mask);
        let read: OntologySchema = serde_json::from_value(schema.clone()).unwrap();
        for c in &find(&read).items {
            count += 1;
            let only = |keep: &[&Value]| {
                let mut s = schema.clone();
                let (constraints, ends): (Vec<&Value>, Vec<&Value>) =
                    keep.iter().partition(|r| r.get("kind").is_some());
                s["constraints"] = json!(constraints);
                for rt in s["relation_types"].as_array_mut().unwrap() {
                    for end in ["source", "target"] {
                        let named =
                            |r: &&Value| r["relation_type"] == rt["name"] && r.get(end).is_some();
                        if !ends.iter().any(named) {
                            rt[end] = json!("*");
                        }
                    }
                }
                reports(&s, &c.type_name, c.property.as_deref())
            };
            let all: Vec<&Value> = c.rules.iter().collect();
            assert!(only(&all), "{c:#?} is not a contradiction by itself");
            for r in &c.rules {
                let rest: Vec<&Value> = c.rules.iter().filter(|x| *x != r).collect();
                assert!(!only(&rest), "{r} is not needed in {c:#?}");
            }
        }
    }
    assert!(count > 500, "{count}");
}

/// Nothing `validate_graph` passes is called impossible: in every small graph that keeps a
/// schema's rules, no entity is of a reported type and no reported property has a value.
#[test]
fn no_valid_graph_holds_what_is_reported() {
    let mut seed = 7u64;
    let mut draw = |n: u64| {
        seed = seed
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (seed >> 33) % n
    };
    let mut graphs: Vec<Model> = Vec::new();
    for _ in 0..400 {
        let all = [
            ("p", "Person"),
            ("l", "Lead"),
            ("t", "Team"),
            ("u", "Team"),
            ("s", "Squad"),
        ];
        let mut entities = Vec::new();
        for (id, ty) in all {
            if draw(3) == 0 {
                continue;
            }
            let (key, values) = match ty {
                "Person" | "Lead" => ("age", [3, 12]),
                _ => ("size", [3, 5]),
            };
            let value = values[draw(2) as usize];
            let properties = if draw(3) == 0 {
                json!({})
            } else {
                json!({key: value})
            };
            entities.push((id, ty, properties));
        }
        let mut relations = Vec::new();
        for source in ["p", "l"] {
            for target in ["t", "u", "s"] {
                let has = |id: &str| entities.iter().any(|e| e.0 == id);
                if has(source) && has(target) && draw(3) == 0 {
                    relations.push((["RUNS", "STARTED"][draw(2) as usize], source, target));
                }
            }
        }
        graphs.push((entities, relations));
    }
    let facts: Vec<_> = graphs.iter().map(|(e, r)| facts(e, r)).collect();
    let (mut valid, mut reported) = (0, 0);
    for mask in (0..1usize << pool().len()).step_by(37) {
        let schema = pool_schema(mask);
        let mut read: OntologySchema = serde_json::from_value(schema).unwrap();
        let found = find(&read).items;
        reported += found.len();
        read.expand_inheritance();
        for ((entities, relations), (es, rs)) in graphs.iter().zip(&facts) {
            if !validate_graph(&read, SchemaMode::Strict, es, rs).is_empty() {
                continue;
            }
            valid += 1;
            for (_, ty, properties) in entities {
                for c in &found {
                    let of = read.is_a(ty, &c.type_name);
                    let has = c.property.as_ref().is_none_or(|p| !properties[p].is_null());
                    assert!(
                        !(of && has),
                        "{entities:?} {relations:?} is valid, but {c:#?}"
                    );
                }
            }
        }
    }
    assert!(
        valid > 500 && reported > 100,
        "{valid} valid, {reported} reported"
    );
}

// ------------------------------------------------------------------ where it is said

fn cli(args: &[&str]) -> std::process::Output {
    Command::new(env!("CARGO_BIN_EXE_ontology-anything"))
        .current_dir(env!("CARGO_MANIFEST_DIR"))
        .env_remove("OPENROUTER_API_KEY")
        .env_remove("ONTOLOGY_CONFIG")
        .env_remove("ONTOLOGY_DEFAULT_STRATEGY")
        .env_remove("RUST_LOG")
        .args(args)
        .output()
        .expect("binary runs")
}

/// `meta.schema_contradictions` and one warning in the result and on stderr; the contract
/// version stays, and a schema without a contradiction has no such key.
#[test]
fn the_result_and_stderr_name_the_contradiction() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("p.csv"), "name,age\nAnn,31\n").unwrap();
    let rules = vec![
        count("Person", json!({"relation": "RUNS", "max": 1})),
        count("Lead", json!({"relation": "RUNS", "min": 2})),
    ];
    for (name, constraints) in [
        ("bad.json", rules.clone()),
        ("good.json", vec![rules[0].clone()]),
    ] {
        let schema = dir.path().join(name);
        std::fs::write(&schema, staff(constraints).to_string()).unwrap();
        for merge in [false, true] {
            let input = if merge {
                dir.path().to_path_buf()
            } else {
                dir.path().join("p.csv")
            };
            let mut args = vec!["extract", input.to_str().unwrap()];
            args.extend([
                "--schema",
                schema.to_str().unwrap(),
                "--offline",
                "-f",
                "property_graph",
            ]);
            if merge {
                args.push("--merge");
            }
            let out = cli(&args);
            let err = String::from_utf8_lossy(&out.stderr);
            let doc: Value = serde_json::from_slice(&out.stdout).expect("JSON result");
            assert_eq!(doc["meta"]["contract_version"], "1.5");
            let said = doc["meta"]["warnings"]
                .to_string()
                .contains("type 'Lead' can have no valid entity");
            if name == "bad.json" {
                assert_eq!(
                    doc["meta"]["schema_contradictions"],
                    json!([{"type": "Lead", "rules": [rules[1], rules[0]]}])
                );
                assert!(
                    said && err.contains("type 'Lead' can have no valid entity"),
                    "{err}"
                );
            } else {
                assert!(doc["meta"].get("schema_contradictions").is_none());
                assert!(!said && !err.contains("no valid entity"), "{err}");
            }
        }
    }
}

/// A schema whose rules can all be kept gives, byte for byte, what the engine gave before
/// it looked for contradictions (`438a711d`, run time aside). A contradiction beside the
/// data adds its key and warning and leaves every fact as it was.
#[test]
fn output_without_a_contradiction_is_what_it_was() {
    let dir = "tests/fixtures/schema_contradictions";
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let good = format!("{dir}/staff.schema.yaml");
    let time = regex::Regex::new(r#"(elapsed_ms"?:? ?"?)\d+"#).unwrap();
    let run = |input: &str, schema: &str, mode: &str, format: &str| {
        let input = format!("{dir}/staff.{input}");
        let out = cli(&[
            "extract",
            &input,
            "--schema",
            schema,
            "--offline",
            "-m",
            mode,
            "-f",
            format,
        ]);
        assert!(out.status.success(), "{input} {mode} {format}");
        let text = String::from_utf8(out.stdout).unwrap();
        time.replace_all(&text, "${1}0").into_owned()
    };
    for case in [
        "csv.strict.property_graph",
        "csv.hybrid.property_graph",
        "graphml.strict.property_graph",
        "graphml.hybrid.property_graph",
        "csv.strict.turtle",
    ] {
        let parts: Vec<&str> = case.split('.').collect();
        let file = root.join(dir).join(format!("{case}.expected"));
        let expected = std::fs::read_to_string(file).unwrap();
        assert_eq!(run(parts[0], &good, parts[1], parts[2]), expected, "{case}");
    }

    let text = std::fs::read_to_string(root.join(&good)).unwrap();
    let bad = text.replace("age: integer}", "age: integer, level: integer}")
        + "  - {kind: range, target: Person.level, params: {min: 5}}\n"
        + "  - {kind: range, target: Employee.level, params: {max: 4}}\n";
    let tmp = tempfile::tempdir().unwrap();
    let file = tmp.path().join("bad.yaml");
    std::fs::write(&file, bad).unwrap();
    for input in ["csv", "graphml"] {
        let doc = |schema: &str| -> Value {
            serde_json::from_str(&run(input, schema, "strict", "property_graph")).unwrap()
        };
        let (before, after) = (doc(&good), doc(file.to_str().unwrap()));
        for key in ["entities", "relations", "held"] {
            assert_eq!(before.get(key), after.get(key), "{input} {key}");
        }
        assert!(before["meta"].get("schema_contradictions").is_none());
        let found = &after["meta"]["schema_contradictions"];
        assert_eq!(found[0]["type"], "Employee", "{found}");
        assert_eq!(found[0]["property"], "level", "{found}");
        assert_eq!(found[0]["rules"].as_array().unwrap().len(), 2, "{found}");
    }
}

/// No schema this repository ships or tests with is reported, except the ones written to
/// be contradictory.
#[test]
fn shipped_schemas_have_no_contradiction() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let mut files: Vec<PathBuf> = Vec::new();
    let mut dirs = vec![root.join("tests/fixtures"), root.join("examples")];
    while let Some(d) = dirs.pop() {
        for e in std::fs::read_dir(&d).unwrap() {
            let p = e.unwrap().path();
            if p.is_dir() {
                dirs.push(p);
            } else {
                files.push(p);
            }
        }
    }
    files.sort();
    let mut read = 0;
    for f in files {
        if std::fs::metadata(&f).unwrap().len() > 300_000 {
            continue;
        }
        let Ok((_, warnings, origin)) = ontology_engine::cli::load_schema_with_lineage(&f) else {
            continue;
        };
        read += 1;
        assert!(
            origin.contradictions.is_empty(),
            "{}: {:#?}\n{:#?}",
            f.display(),
            origin.contradictions,
            warnings
        );
    }
    assert!(read > 30, "only {read} schemas were read");
    println!("{read} schemas read");
}

/// A `subclass_of` cycle is refused by `validate`, which runs after this check: the check
/// has to come back from it.
#[test]
fn a_subclass_cycle_is_still_refused() {
    let mut schema = staff(vec![count("Lead", json!({"relation": "RUNS", "min": 2}))]);
    schema["entity_types"][0]["subclass_of"] = json!("Lead");
    let raw = json!({"schema_mode": "strict", "ontology_schema": schema}).to_string();
    let e = ExtractionOptions::parse(&raw).unwrap().validate();
    assert!(e.unwrap_err().to_string().contains("its own ancestor"));
}

/// Thousands of types and rules, most of them on one relation of one root.
#[test]
fn a_large_schema_is_checked_quickly() {
    const N: usize = 4000;
    let mut entity_types = vec![json!({"name": "T0", "properties": {"n": {"type": "integer"}}})];
    let mut constraints = Vec::new();
    for i in 1..N {
        entity_types.push(json!({"name": format!("T{i}"), "subclass_of": format!("T{}", i / 3)}));
        constraints.push(count(&format!("T{i}"), json!({"relation": "R", "min": 1})));
        constraints.push(count(&format!("T{i}"), json!({"relation": "R", "max": 5})));
        constraints
            .push(json!({"kind": "range", "target": format!("T{i}.n"), "params": {"min": 1}}));
    }
    constraints.push(count(
        &format!("T{}", N - 1),
        json!({"relation": "R", "min": 6}),
    ));
    let schema: OntologySchema = serde_json::from_value(json!({
        "entity_types": entity_types,
        "relation_types": [{"name": "R", "source": "T0", "target": "T0"}],
        "constraints": constraints
    }))
    .unwrap();
    let started = std::time::Instant::now();
    let found = find(&schema);
    let took = started.elapsed();
    assert_eq!(found.items.len(), 1, "{:#?}", found.warnings);
    // The bound only catches work that grows with pairs of types or rules.
    assert!(took.as_secs() < 5, "{took:?}");
    println!("{} types, {} rules: {took:?}", N, schema.constraints.len());
}

#[test]
fn mol143_self_clash() {
    let mut schema = json!({
        "entity_types": [{"name": "Person", "properties": {"name": {"type": "string"}}}],
        "relation_types": [
            {"name": "PARENT", "source": "*", "target": "*"},
            {"name": "MIDDLE", "source": "*", "target": "*", "subclass_of": "PARENT"},
            {"name": "CHILD", "source": "*", "target": "*", "subclass_of": "MIDDLE"}
        ],
        "constraints": []
    });
    let forbidden = json!({"kind": "irreflexive", "target": "PARENT", "params": null});
    let inherited_self =
        json!({"kind": "self", "target": "Person", "params": {"relation": "CHILD"}});
    let direct_self = json!({"kind": "self", "target": "Person", "params": {"relation": "PARENT"}});
    let reflexive = json!({"kind": "reflexive", "target": "CHILD", "params": null});
    let reverse = json!({"kind": "self_rev", "target": "Person", "params": {"relation": "PARENT"}});

    for (name, rule) in [
        ("Person", &direct_self),
        ("Person", &inherited_self),
        ("CHILD", &reflexive),
    ] {
        schema["constraints"] = json!([rule, forbidden]);
        let (warnings, found) = read(&schema);
        assert_eq!(found, json!([{"type": name, "rules": [rule, forbidden]}]));
        assert_eq!(warnings.len(), 1);
        for removed in [rule, &forbidden] {
            let (warnings, found) = read(&without(&schema, removed));
            assert!(warnings.is_empty(), "{warnings:?}");
            assert_eq!(found, json!([]));
        }
    }
    schema["constraints"] = json!([reverse, forbidden]);
    assert_eq!(read(&schema).1, json!([]));

    let dir = tempfile::tempdir().unwrap();
    let file = dir.path().join("schema.json");
    schema["constraints"] = json!([{"kind": "reflexive", "target": "PARENT"}, forbidden]);
    std::fs::write(&file, schema.to_string()).unwrap();
    let error = ontology_engine::cli::load_schema(&file)
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("relation type 'PARENT' cannot be both reflexive and irreflexive"),
        "{error}"
    );

    schema["constraints"] = json!([inherited_self, reflexive, forbidden]);
    std::fs::write(&file, schema.to_string()).unwrap();
    let input = dir.path().join("Person.csv");
    std::fs::write(&input, "name\nAri\n").unwrap();
    let out = cli(&[
        "extract",
        input.to_str().unwrap(),
        "--schema",
        file.to_str().unwrap(),
        "--offline",
        "-m",
        "strict",
        "-f",
        "property_graph",
    ]);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "{stderr}");
    let graph: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(graph["meta"]["contract_version"], "1.5");
    assert_eq!(graph["relations"], json!([]));
    assert_eq!(
        graph["meta"]["schema_contradictions"],
        json!([
            {"type": "Person", "rules": [inherited_self, forbidden]},
            {"type": "CHILD", "rules": [reflexive, forbidden]},
        ])
    );
    for claim in [
        "type 'Person' can have no valid entity",
        "relation type 'CHILD' can have no valid relation",
    ] {
        assert_eq!(
            stderr.lines().filter(|line| line.contains(claim)).count(),
            1,
            "{stderr}"
        );
        let warnings = graph["meta"]["warnings"].as_array().unwrap();
        assert_eq!(
            warnings
                .iter()
                .filter(|w| w.as_str().unwrap().contains(claim))
                .count(),
            1,
            "{warnings:?}"
        );
    }
}
