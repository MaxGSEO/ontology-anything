//! N-ary relations and relation properties (`property_graph` 1.4), in sync with Meta
//! Ontology Lean MOL-120 (`dd9032f4`): a LinkML `represents_relationship` class reads as
//! a relation type with `roles`, table rows become one relation fact each with
//! `roles` and `properties` (offline, no model), the property_graph schema reads back
//! through `--schema` with its roles, a binary relation with properties keeps the 1.3
//! shape, and formats without roles write the facts as reified nodes and say so.
//! Expected values are written out by hand from the fixtures. Offline, no API key.

use ontology_engine::schema::linkml::schema_from_linkml_text;
use ontology_engine::schema::{OntologySchema, RelationTypeDef, RoleDef};
use serde_json::{json, Value};
use std::path::PathBuf;
use std::process::Command;

#[path = "common/pg_shape.rs"]
mod pg_shape;

const LINKML: &str = "tests/fixtures/linkml/prescription.linkml.yaml";
const ROWS: &str = "tests/fixtures/linkml/prescriptions.csv";
const EMPLOYMENT_ROWS: &str = "tests/fixtures/linkml/employment.csv";

fn root(p: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(p)
}

/// A fresh folder for this test's files, outside the checkout.
fn scratch(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("oa-nary-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// `extract <input> --schema <schema> -f <format> --offline -m strict`: (stdout, stderr).
fn extract(input: &str, schema: &str, format: &str) -> (Vec<u8>, String) {
    let out = Command::new(env!("CARGO_BIN_EXE_ontology-anything"))
        .current_dir(env!("CARGO_MANIFEST_DIR"))
        .env_remove("OPENROUTER_API_KEY")
        .env_remove("ONTOLOGY_CONFIG")
        .env_remove("ONTOLOGY_DEFAULT_STRATEGY")
        .env_remove("RUST_LOG")
        .args(["extract", input, "--schema", schema, "-f", format])
        .args(["--offline", "-m", "strict"])
        .output()
        .unwrap();
    let stderr = String::from_utf8_lossy(&out.stderr).to_string();
    assert!(out.status.success(), "{input} as {format}: {stderr}");
    (out.stdout, stderr)
}

fn graph(input: &str, schema: &str) -> Value {
    serde_json::from_slice(&extract(input, schema, "property_graph").0).expect("JSON")
}

fn relation<'a>(s: &'a OntologySchema, name: &str) -> &'a RelationTypeDef {
    s.relation_types
        .iter()
        .find(|r| r.name == name)
        .unwrap_or_else(|| panic!("no relation {name}: {:#?}", s.relation_types))
}

fn role(name: &str, ty: &str, multivalued: bool, max: Option<u64>) -> RoleDef {
    RoleDef {
        name: name.into(),
        role_type: ty.into(),
        required: true,
        multivalued,
        min: None,
        max,
    }
}

/// A relation fact as (type, role -> entity names, properties).
type Fact = (String, Vec<(String, Vec<String>)>, Value);

/// The relation facts of `g`, names in order.
fn facts(g: &Value) -> Vec<Fact> {
    let name = |id: &str| -> String {
        g["entities"]
            .as_array()
            .unwrap()
            .iter()
            .find(|e| e["id"] == id)
            .map(|e| e["properties"]["name"].as_str().unwrap().to_string())
            .unwrap_or_else(|| panic!("no entity {id}"))
    };
    g["relations"]
        .as_array()
        .unwrap()
        .iter()
        .map(|r| {
            let roles = r
                .get("roles")
                .and_then(Value::as_object)
                .into_iter()
                .flatten()
                .map(|(k, v)| {
                    let ids: Vec<String> = match v {
                        Value::String(id) => vec![name(id)],
                        Value::Array(ids) => {
                            ids.iter().map(|i| name(i.as_str().unwrap())).collect()
                        }
                        other => panic!("role {k} is {other}"),
                    };
                    (k.clone(), ids)
                })
                .collect();
            (
                r["type"].as_str().unwrap().to_string(),
                roles,
                r["properties"].clone(),
            )
        })
        .collect()
}

fn roles(pairs: &[(&str, &[&str])]) -> Vec<(String, Vec<String>)> {
    pairs
        .iter()
        .map(|(k, v)| (k.to_string(), v.iter().map(|s| s.to_string()).collect()))
        .collect()
}

#[test]
fn a_linkml_relationship_class_is_a_relation_with_roles() {
    let raw = std::fs::read_to_string(root(LINKML)).unwrap();
    let (s, warnings) = schema_from_linkml_text(&raw).expect("LinkML reads");
    // The relationship classes are relations, not entity types.
    let types: Vec<&str> = s.entity_types.iter().map(|e| e.name.as_str()).collect();
    assert_eq!(types, ["Doctor", "Patient", "Drug", "Hospital"]);

    let p = relation(&s, "Prescription");
    assert_eq!(
        p.roles,
        [
            role("prescriber", "Doctor", false, None),
            role("patient", "Patient", false, None),
            role("drug", "Drug", true, Some(3)),
        ]
    );
    assert_eq!(
        (p.source.as_str(), p.target.as_str()),
        ("Doctor", "Patient")
    );
    assert_eq!(p.properties["dose"].prop_type, "string");
    assert!(p.properties["dose"].required);
    assert_eq!(p.properties["date"].prop_type, "date");
    assert!(!p.properties["date"].required);
    assert_eq!(
        p.description.as_deref(),
        Some("A doctor prescribes a drug to a patient.")
    );

    // Two roles and a value slot: a binary relation with a property, no roles.
    let e = relation(&s, "Employment");
    assert!(e.roles.is_empty(), "{e:#?}");
    assert_eq!(
        (e.source.as_str(), e.target.as_str()),
        ("Hospital", "Doctor")
    );
    assert_eq!(e.properties["since"].prop_type, "date");

    // What has no place is named, never dropped.
    assert_eq!(
        warnings,
        ["LinkML schema: role slot `description` not read (1): Prescription.prescriber"]
    );
    s.validate().expect("valid schema");
}

#[test]
fn table_rows_become_nary_facts_in_property_graph_1_4() {
    let g = graph(ROWS, LINKML);
    assert_eq!(g["meta"]["contract_version"], "1.5");
    let rel = g["schema"]["relation_types"]
        .as_array()
        .unwrap()
        .iter()
        .find(|r| r["name"] == "Prescription")
        .expect("Prescription");
    assert_eq!(
        rel["roles"],
        json!([
            {"name": "prescriber", "type": "Doctor", "required": true, "multivalued": false},
            {"name": "patient", "type": "Patient", "required": true, "multivalued": false},
            {"name": "drug", "type": "Drug", "required": true, "multivalued": true, "max": 3}
        ])
    );
    assert_eq!(
        (&rel["source"], &rel["target"]),
        (&json!("Doctor"), &json!("Patient"))
    );

    let got = facts(&g);
    let want = vec![
        (
            "Prescription".to_string(),
            roles(&[
                ("drug", &["Amoxicillin"]),
                ("patient", &["Ben Okafor"]),
                ("prescriber", &["Dr. Ana Ruiz"]),
            ]),
            json!({"dose": "500 mg", "date": "2026-03-02"}),
        ),
        (
            "Prescription".to_string(),
            roles(&[
                ("drug", &["Ibuprofen", "Omeprazole"]),
                ("patient", &["Chloe Lin"]),
                ("prescriber", &["Dr. Ana Ruiz"]),
            ]),
            json!({"dose": "200 mg", "date": "2026-03-04"}),
        ),
        (
            "Prescription".to_string(),
            roles(&[
                ("drug", &["Metformin"]),
                ("patient", &["Ben Okafor"]),
                ("prescriber", &["Dr. Sam Patel"]),
            ]),
            json!({"dose": "850 mg", "date": "2026-03-05"}),
        ),
    ];
    assert_eq!(got, want);

    // `source_id` / `target_id` are the first ids of the first two roles.
    for r in g["relations"].as_array().unwrap() {
        assert_eq!(r["source_id"], r["roles"]["prescriber"]);
        assert_eq!(r["target_id"], r["roles"]["patient"]);
    }
    // One entity per person and drug: the list cell is two drugs, not a third one.
    let mut names: Vec<(&str, &str)> = g["entities"]
        .as_array()
        .unwrap()
        .iter()
        .map(|e| {
            (
                e["type"].as_str().unwrap(),
                e["properties"]["name"].as_str().unwrap(),
            )
        })
        .collect();
    names.sort();
    assert_eq!(
        names,
        [
            ("Doctor", "Dr. Ana Ruiz"),
            ("Doctor", "Dr. Sam Patel"),
            ("Drug", "Amoxicillin"),
            ("Drug", "Ibuprofen"),
            ("Drug", "Metformin"),
            ("Drug", "Omeprazole"),
            ("Patient", "Ben Okafor"),
            ("Patient", "Chloe Lin"),
        ]
    );
    assert!(g.get("held").is_none(), "{:#}", g["held"]);
    // The role and property columns are read: no "matches nothing" warning stays.
    let warnings = g["meta"]["warnings"].to_string();
    assert!(!warnings.contains("matches nothing"), "{warnings}");

    // The contract copy keeps the same shape.
    let pinned: Value = serde_json::from_str(
        &std::fs::read_to_string(root("tests/fixtures/property_graph/nary-example.json")).unwrap(),
    )
    .unwrap();
    assert_eq!(pg_shape::shape_of(&g), pg_shape::shape_of(&pinned));
    assert_eq!(g["schema"], pinned["schema"]);
    assert_eq!(g["relations"], pinned["relations"]);
}

#[test]
fn a_binary_relation_with_properties_keeps_the_1_3_shape() {
    let g = graph(EMPLOYMENT_ROWS, LINKML);
    let rel = g["schema"]["relation_types"]
        .as_array()
        .unwrap()
        .iter()
        .find(|r| r["name"] == "Employment")
        .expect("Employment");
    assert!(rel.get("roles").is_none(), "{rel:#}");
    assert_eq!(rel["properties"]["since"]["type"], "date");
    let got = facts(&g);
    assert_eq!(
        got,
        [
            (
                "Employment".to_string(),
                vec![],
                json!({"since": "2019-04-01"})
            ),
            (
                "Employment".to_string(),
                vec![],
                json!({"since": "2021-09-15"})
            ),
        ]
    );
    for r in g["relations"].as_array().unwrap() {
        assert!(r.get("roles").is_none(), "{r:#}");
    }
    let warnings = g["meta"]["warnings"].to_string();
    assert!(!warnings.contains("since"), "{warnings}");
}

#[test]
fn the_property_graph_schema_reads_back_with_its_roles() {
    let g = graph(ROWS, LINKML);
    let dir = scratch("readback");
    let back = dir.join("prescription.schema.json");
    std::fs::write(&back, serde_json::to_vec_pretty(&g["schema"]).unwrap()).unwrap();

    let read = ontology_engine::cli::load_schema(&back).expect("reads back");
    let raw = std::fs::read_to_string(root(LINKML)).unwrap();
    let (linkml, _) = schema_from_linkml_text(&raw).unwrap();
    assert_eq!(
        relation(&read, "Prescription").roles,
        relation(&linkml, "Prescription").roles
    );
    assert_eq!(
        relation(&read, "Prescription").properties,
        relation(&linkml, "Prescription").properties
    );

    // The same rows read with that schema give the same facts.
    let again = graph(ROWS, back.to_str().unwrap());
    assert_eq!(facts(&again), facts(&g));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn formats_without_roles_write_reified_nodes_and_say_so() {
    let (out, _) = extract(ROWS, LINKML, "auto_ontology_mcp");
    let aom: Value = serde_json::from_slice(&out).unwrap();
    let warnings: Vec<&str> = aom["meta"]["warnings"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(Value::as_str)
        .collect();
    assert!(
        warnings.contains(
            &"auto_ontology_mcp has no relation with more than two ends: n-ary relation type Prescription written as a node with one relation per role (3 facts); property_graph keeps them as `roles`"
        ),
        "{warnings:#?}"
    );
    // Every fact is a concept with one relation per role entity: nothing is lost.
    let concept = |name: &str| -> Vec<(String, String)> {
        aom["concepts"]
            .as_array()
            .unwrap()
            .iter()
            .find(|c| c["name"] == name)
            .unwrap_or_else(|| panic!("no concept {name}"))["relations"]
            .as_array()
            .unwrap()
            .iter()
            .map(|r| {
                (
                    r["relation"].as_str().unwrap().to_string(),
                    r["target"].as_str().unwrap().to_string(),
                )
            })
            .collect()
    };
    let pairs = |p: &[(&str, &str)]| -> Vec<(String, String)> {
        p.iter()
            .map(|(a, b)| (a.to_string(), b.to_string()))
            .collect()
    };
    assert_eq!(
        concept("rel_2"),
        pairs(&[
            ("prescriber", "Dr. Ana Ruiz"),
            ("patient", "Chloe Lin"),
            ("drug", "Ibuprofen"),
            ("drug", "Omeprazole"),
        ])
    );
    assert_eq!(
        concept("rel_3"),
        pairs(&[
            ("prescriber", "Dr. Sam Patel"),
            ("patient", "Ben Okafor"),
            ("drug", "Metformin"),
        ])
    );
    // The node type keeps the relation's properties as its columns.
    let table = aom["entities"]
        .as_array()
        .unwrap()
        .iter()
        .find(|e| e["name"] == "Prescription")
        .expect("Prescription table");
    let cols: Vec<&str> = table["columns"]
        .as_array()
        .unwrap()
        .iter()
        .map(|c| c["name"].as_str().unwrap())
        .collect();
    assert_eq!(cols, ["date", "dose"]);

    // The text and graph formats say it too.
    for format in ["turtle", "json_ld", "graphml", "mermaid", "neo4j_csv"] {
        let (out, _) = extract(ROWS, LINKML, format);
        let text = String::from_utf8_lossy(&out);
        assert!(
            text.contains(&format!("{format} has no relation with more than two ends")),
            "{format}: {}",
            &text[..text.len().min(400)]
        );
    }
}

#[test]
fn a_row_without_a_required_role_is_held_not_dropped() {
    let dir = scratch("held");
    let rows = dir.join("rows.csv");
    std::fs::write(
        &rows,
        "prescriber,patient,drug,dose,date\n\
         Dr. Ana Ruiz,Ben Okafor,,500 mg,2026-03-02\n\
         Dr. Ana Ruiz,Chloe Lin,Ibuprofen,,2026-03-04\n\
         Dr. Sam Patel,Ben Okafor,Metformin,850 mg,2026-03-05\n",
    )
    .unwrap();
    let g = graph(rows.to_str().unwrap(), LINKML);
    assert_eq!(g["relations"].as_array().unwrap().len(), 1);
    let held: Vec<(String, String, String)> = g["held"]
        .as_array()
        .expect("held")
        .iter()
        .map(|h| {
            (
                h["type"].as_str().unwrap().to_string(),
                h["reason"].as_str().unwrap().to_string(),
                h["detail"]["rule"].as_str().unwrap().to_string(),
            )
        })
        .collect();
    let s = |x: &str| x.to_string();
    assert_eq!(
        held,
        [
            (
                s("Prescription"),
                s("schema_violation"),
                s("required role is empty")
            ),
            (
                s("Prescription"),
                s("schema_violation"),
                s("required property is empty")
            ),
        ]
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn roles_in_this_engines_schema_name_the_ends_and_typos_are_named() {
    let s: OntologySchema = serde_json::from_value(json!({
        "entity_types": [{"name": "Doctor"}, {"name": "Patient"}, {"name": "Drug"}],
        "relation_types": [{
            "name": "PRESCRIBES",
            "roles": [
                {"name": "prescriber", "type": "Doctor"},
                {"name": "patient", "type": "Patient"},
                {"name": "drug", "type": "Drug", "multivalued": true}
            ]
        }]
    }))
    .unwrap();
    let r = relation(&s, "PRESCRIBES");
    // Left out, `source` and `target` are the first two roles' types.
    assert_eq!(
        (r.source.as_str(), r.target.as_str()),
        ("Doctor", "Patient")
    );
    assert!(r.roles[0].required && !r.roles[0].multivalued);
    s.validate().unwrap();

    // Ends that are not the first two roles are an error, as is a role of no type.
    let bad: OntologySchema = serde_json::from_value(json!({
        "entity_types": [{"name": "Doctor"}, {"name": "Patient"}],
        "relation_types": [{
            "name": "SEES", "source": "Patient", "target": "Doctor",
            "roles": [{"name": "a", "type": "Doctor"}, {"name": "b", "type": "Patient"}]
        }]
    }))
    .unwrap();
    let err = bad.validate().unwrap_err().to_string();
    assert!(
        err.contains("first two roles are 'Doctor' and 'Patient'"),
        "{err}"
    );

    let err = ontology_engine::schema::check_schema_keys(&json!({
        "entity_types": [{"name": "Doctor"}],
        "relation_types": [{"name": "X", "roles": [{"name": "a", "type": "Doctor", "multivalue": true}]}]
    }))
    .unwrap_err();
    assert!(err.contains("did you mean 'multivalued'"), "{err}");

    // Neither ends nor roles: named, not a panic later.
    let err = serde_json::from_value::<RelationTypeDef>(json!({"name": "X"})).unwrap_err();
    assert!(
        err.to_string()
            .contains("needs `source` and `target`, or `roles`"),
        "{err}"
    );
}
