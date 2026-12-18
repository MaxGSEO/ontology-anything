//! MOL-138 property rules survive a Turtle read, and a property `same_as` that adds a
//! rule or leaves no possible pair is named before extraction. Offline, no model call.
//! HTTP and gRPC both build options with [`ExtractionOptions::parse`], which is what
//! these schema checks call.

use std::path::Path;
use std::process::Command;

use ontology_engine::schema::property_rules::{find, PropertyRuleAdded};
use ontology_engine::schema::ExtractionOptions;
use ontology_engine::serializer::auto_ontology_mcp::CONTRACT_VERSION as AOM_VERSION;
use ontology_engine::serializer::property_graph::CONTRACT_VERSION as PG_VERSION;
use serde_json::{json, Value};

const SOURCE: &str = "# Source: meta-ontology-lean fb8e559afae6e9fe05992189076cd1c47ee74a74";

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

fn extract(path: &str) -> Value {
    let out = cli(&["extract", path, "--offline", "-f", "property_graph"]);
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(
        out.status.success(),
        "extract {path} failed: {err}\n{}",
        String::from_utf8_lossy(&out.stdout)
    );
    serde_json::from_slice(&out.stdout).unwrap_or_else(|e| panic!("{path}: {e}: {err}"))
}

fn entity_type<'a>(doc: &'a Value, name: &str) -> &'a Value {
    doc["schema"]["entity_types"]
        .as_array()
        .unwrap()
        .iter()
        .find(|t| t["name"] == name)
        .unwrap_or_else(|| panic!("no entity type {name}"))
}

fn relation_type<'a>(doc: &'a Value, name: &str) -> &'a Value {
    doc["schema"]["relation_types"]
        .as_array()
        .unwrap()
        .iter()
        .find(|t| t["name"] == name)
        .unwrap_or_else(|| {
            panic!(
                "no relation type {name} in {}",
                doc["schema"]["relation_types"]
            )
        })
}

fn has_constraint(doc: &Value, kind: &str, target: &str) -> bool {
    doc["schema"]["constraints"]
        .as_array()
        .unwrap()
        .iter()
        .any(|c| c["kind"] == kind && c["target"] == target)
}

fn disjoint(doc: &Value, ty: &str, other: &str) -> bool {
    entity_type(doc, ty)["disjoint_with"]
        .as_array()
        .unwrap_or(&Vec::new())
        .iter()
        .any(|d| d == other)
}

fn entity_by_iri<'a>(doc: &'a Value, suffix: &str) -> &'a Value {
    doc["entities"]
        .as_array()
        .unwrap()
        .iter()
        .find(|e| {
            e["properties"]["iri"]
                .as_str()
                .unwrap_or("")
                .ends_with(suffix)
        })
        .unwrap_or_else(|| panic!("no entity {suffix}"))
}

fn linked(doc: &Value, source: &str, target: &str, ty: &str) -> bool {
    doc["relations"]
        .as_array()
        .unwrap()
        .iter()
        .any(|r| r["type"] == ty && r["source_id"] == source && r["target_id"] == target)
}

fn read_rules(schema: &Value) -> (ExtractionOptions, Vec<PropertyRuleAdded>) {
    let raw = json!({"ontology_schema": schema}).to_string();
    let options = ExtractionOptions::parse(&raw).expect("options parse");
    options
        .validate()
        .expect("a property-rule warning does not refuse the schema");
    let found = find(options.ontology_schema.as_ref().unwrap());
    // `parse` records the rules from the schema as written, before inheritance copies
    // properties. The expanded schema must not invent a different list for these cases.
    assert_eq!(found.items, options.property_rule_added);
    (options, found.items)
}

fn pair<'a>(items: &'a [PropertyRuleAdded], a: &str, b: &str) -> &'a PropertyRuleAdded {
    items
        .iter()
        .find(|i| i.relations == [a, b])
        .unwrap_or_else(|| panic!("no pair {a}/{b} in {items:?}"))
}

fn classes() -> Value {
    json!([
        {"name": "Person", "same_as": ["Human"], "disjoint_with": ["Paper"]},
        {"name": "Human", "same_as": ["Person"], "disjoint_with": ["Article"]},
        {"name": "Staff", "same_as": ["Employee"]},
        {"name": "Employee", "same_as": ["Staff"], "subclass_of": "Human"},
        {"name": "Paper", "same_as": ["Article"], "disjoint_with": ["Person"]},
        {"name": "Article", "same_as": ["Paper"], "disjoint_with": ["Human"]}
    ])
}

fn schema(relations: Value, constraints: Value) -> Value {
    json!({
        "entity_types": classes(),
        "relation_types": relations,
        "constraints": constraints
    })
}

#[test]
fn contract_versions_stay() {
    assert_eq!(PG_VERSION, "1.5");
    assert_eq!(AOM_VERSION, "1.6");
}

#[test]
fn mol_138_fixtures_name_their_source() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/mol_138");
    for set in [
        "property-new-rules",
        "property-clean",
        "property-overlap",
        "property-reversed",
    ] {
        for side in ["a.ttl", "b.ttl"] {
            let text = std::fs::read_to_string(root.join(set).join(side)).unwrap();
            let line = text.lines().next().unwrap();
            assert_eq!(line, SOURCE, "{set}/{side}");
        }
    }
    let overlap = std::fs::read(root.join("property-overlap/a.ttl")).unwrap();
    let rules = std::fs::read(root.join("property-new-rules/a.ttl")).unwrap();
    assert_eq!(overlap, rules);
    assert_eq!(
        std::fs::read(root.join("property-overlap/b.ttl")).unwrap(),
        std::fs::read(root.join("property-new-rules/b.ttl")).unwrap()
    );
}

#[test]
fn property_new_rules_a_keeps_domain_range_disjoint_and_the_fact() {
    let doc = extract("tests/fixtures/mol_138/property-new-rules/a.ttl");
    assert_eq!(doc["meta"]["contract_version"], "1.5");
    assert!(doc["meta"].get("property_rule_added").is_none());
    assert!(entity_type(&doc, "Person").is_object());
    assert_eq!(entity_type(&doc, "Staff")["subclass_of"], "Person");
    assert!(entity_type(&doc, "Paper").is_object());
    assert!(disjoint(&doc, "Person", "Paper"));
    assert!(disjoint(&doc, "Staff", "Paper"));
    let writes = relation_type(&doc, "WRITES");
    assert_eq!(writes["source"], "Person");
    assert_eq!(writes["target"], "Paper");
    assert!(relation_type(&doc, "REVIEWS").is_object());
    assert!(relation_type(&doc, "KNOWS").is_object());
    let p1 = entity_by_iri(&doc, "/p1");
    let p2 = entity_by_iri(&doc, "/p2");
    let d1 = entity_by_iri(&doc, "/d1");
    assert_eq!(p1["type"], "Staff");
    assert_eq!(p2["type"], "Person");
    assert_eq!(d1["type"], "Paper");
    assert!(linked(
        &doc,
        p2["id"].as_str().unwrap(),
        d1["id"].as_str().unwrap(),
        "WRITES"
    ));
}

#[test]
fn property_new_rules_b_keeps_subproperty_functional_and_symmetric() {
    let doc = extract("tests/fixtures/mol_138/property-new-rules/b.ttl");
    assert_eq!(doc["meta"]["contract_version"], "1.5");
    assert!(doc["meta"].get("property_rule_added").is_none());
    assert_eq!(entity_type(&doc, "Employee")["subclass_of"], "Human");
    assert!(disjoint(&doc, "Human", "Article"));
    let authors = relation_type(&doc, "AUTHORS");
    assert_eq!(authors["source"], "Employee");
    assert_eq!(authors["target"], "Article");
    assert_eq!(relation_type(&doc, "EVALUATES")["subclass_of"], "AUTHORS");
    assert_eq!(
        relation_type(&doc, "ACQUAINTED_WITH")["cardinality"],
        "many_to_one"
    );
    assert!(has_constraint(&doc, "symmetric", "ACQUAINTED_WITH"));
}

#[test]
fn property_clean_keeps_the_same_rules_on_both_sides() {
    let a = extract("tests/fixtures/mol_138/property-clean/a.ttl");
    assert_eq!(relation_type(&a, "WRITES")["source"], "Staff");
    assert_eq!(relation_type(&a, "REVIEWS")["subclass_of"], "WRITES");
    assert_eq!(relation_type(&a, "KNOWS")["cardinality"], "many_to_one");
    assert!(has_constraint(&a, "symmetric", "KNOWS"));
    let p1 = entity_by_iri(&a, "/p1");
    let d1 = entity_by_iri(&a, "/d1");
    assert_eq!(p1["type"], "Staff");
    assert!(linked(
        &a,
        p1["id"].as_str().unwrap(),
        d1["id"].as_str().unwrap(),
        "WRITES"
    ));

    let b = extract("tests/fixtures/mol_138/property-clean/b.ttl");
    assert_eq!(relation_type(&b, "AUTHORS")["source"], "Employee");
    assert_eq!(relation_type(&b, "EVALUATES")["subclass_of"], "AUTHORS");
    assert_eq!(
        relation_type(&b, "ACQUAINTED_WITH")["cardinality"],
        "many_to_one"
    );
    assert!(has_constraint(&b, "symmetric", "ACQUAINTED_WITH"));
    assert!(a["meta"].get("property_rule_added").is_none());
    assert!(b["meta"].get("property_rule_added").is_none());
}

#[test]
fn property_reversed_keeps_the_swapped_ends() {
    let a = extract("tests/fixtures/mol_138/property-reversed/a.ttl");
    let writes = relation_type(&a, "WRITES");
    assert_eq!(writes["source"], "Person");
    assert_eq!(writes["target"], "Paper");
    assert!(disjoint(&a, "Person", "Paper"));

    let b = extract("tests/fixtures/mol_138/property-reversed/b.ttl");
    let written = relation_type(&b, "WRITTEN_BY");
    assert_eq!(written["source"], "Article");
    assert_eq!(written["target"], "Human");
    assert!(disjoint(&b, "Human", "Article"));
}

#[test]
fn property_overlap_keeps_the_same_triples_as_new_rules() {
    let a = extract("tests/fixtures/mol_138/property-overlap/a.ttl");
    assert_eq!(relation_type(&a, "WRITES")["source"], "Person");
    assert_eq!(relation_type(&a, "WRITES")["target"], "Paper");
    assert!(relation_type(&a, "REVIEWS").is_object());
    assert!(relation_type(&a, "KNOWS").is_object());
    let b = extract("tests/fixtures/mol_138/property-overlap/b.ttl");
    assert_eq!(relation_type(&b, "EVALUATES")["subclass_of"], "AUTHORS");
    assert_eq!(
        relation_type(&b, "ACQUAINTED_WITH")["cardinality"],
        "many_to_one"
    );
}

#[test]
fn same_as_that_adds_a_rule_is_named_and_a_clean_pair_is_not() {
    let (new_rules, items) = read_rules(&schema(
        json!([
            {"name": "writes", "source": "Person", "target": "Paper", "same_as": ["authors"]},
            {"name": "authors", "source": "Employee", "target": "Article", "same_as": ["writes"]},
            {"name": "reviews", "source": "*", "target": "*", "same_as": ["evaluates"]},
            {"name": "evaluates", "source": "*", "target": "*", "subclass_of": "authors", "same_as": ["reviews"]},
            {"name": "knows", "source": "*", "target": "*", "same_as": ["acquaintedWith"]},
            {"name": "acquaintedWith", "source": "*", "target": "*", "cardinality": "many_to_one", "same_as": ["knows"]}
        ]),
        json!([{"kind": "symmetric", "target": "acquaintedWith"}]),
    ));
    assert_eq!(pair(&items, "authors", "writes").added, ["domain"]);
    assert_eq!(pair(&items, "evaluates", "reviews").added, ["subproperty"]);
    assert_eq!(
        pair(&items, "acquaintedWith", "knows").added,
        ["functional", "symmetric"]
    );
    assert_eq!(items.len(), 3);
    for item in &items {
        let warning = new_rules
            .schema_warnings
            .iter()
            .find(|w| w.contains(&item.relations[0]) && w.contains(&item.relations[1]))
            .unwrap_or_else(|| panic!("no warning for {item:?}\n{:?}", new_rules.schema_warnings));
        for rule in &item.added {
            assert!(warning.contains(rule.as_str()), "{warning}");
        }
    }

    let (clean, clean_items) = read_rules(&schema(
        json!([
            {"name": "writes", "source": "Staff", "target": "Paper", "same_as": ["authors"]},
            {"name": "authors", "source": "Employee", "target": "Article", "same_as": ["writes"]},
            {"name": "reviews", "source": "*", "target": "*", "subclass_of": "writes", "same_as": ["evaluates"]},
            {"name": "evaluates", "source": "*", "target": "*", "subclass_of": "authors", "same_as": ["reviews"]},
            {"name": "knows", "source": "*", "target": "*", "cardinality": "many_to_one", "same_as": ["acquaintedWith"]},
            {"name": "acquaintedWith", "source": "*", "target": "*", "cardinality": "many_to_one", "same_as": ["knows"]}
        ]),
        json!([
            {"kind": "symmetric", "target": "knows"},
            {"kind": "symmetric", "target": "acquaintedWith"}
        ]),
    ));
    assert!(clean_items.is_empty());
    assert!(clean
        .schema_warnings
        .iter()
        .all(|w| !w.starts_with("same_as of ")));

    let (reversed, reversed_items) = read_rules(&schema(
        json!([
            {"name": "writes", "source": "Person", "target": "Paper", "same_as": ["writtenBy"]},
            {"name": "writtenBy", "source": "Article", "target": "Human", "same_as": ["writes"]}
        ]),
        json!([]),
    ));
    assert_eq!(
        pair(&reversed_items, "writes", "writtenBy").added,
        ["domain", "range", "no_pair"]
    );
    assert!(reversed
        .schema_warnings
        .iter()
        .any(|w| { w.contains("writes") && w.contains("writtenBy") && w.contains("no_pair") }));

    // `overlaps` is not a schema rule. With no property same_as, nothing is warned.
    let (overlap, overlap_items) = read_rules(&schema(
        json!([
            {"name": "writes", "source": "Person", "target": "Paper"},
            {"name": "authors", "source": "Employee", "target": "Article"},
            {"name": "reviews", "source": "*", "target": "*"},
            {"name": "evaluates", "source": "*", "target": "*", "subclass_of": "authors"},
            {"name": "knows", "source": "*", "target": "*"},
            {"name": "acquaintedWith", "source": "*", "target": "*", "cardinality": "many_to_one"}
        ]),
        json!([{"kind": "symmetric", "target": "acquaintedWith"}]),
    ));
    assert!(overlap_items.is_empty());
    assert!(overlap
        .schema_warnings
        .iter()
        .all(|w| !w.starts_with("same_as of ")));
}

#[test]
fn a_domain_disjoint_from_its_range_is_not_no_pair() {
    let (_options, items) = read_rules(&schema(
        json!([
            {"name": "writes", "source": "Person", "target": "Paper", "same_as": ["authors"]},
            {"name": "authors", "source": "Person", "target": "Paper", "same_as": ["writes"]}
        ]),
        json!([]),
    ));
    assert!(items.is_empty(), "{items:?}");
}

#[test]
fn each_added_rule_kind_is_named_on_its_own() {
    let cases = [
        (
            json!([
                {"name": "a", "source": "*", "target": "*", "cardinality": "one_to_many", "same_as": ["b"]},
                {"name": "b", "source": "*", "target": "*"}
            ]),
            json!([]),
            vec!["inverse_functional"],
        ),
        (
            json!([
                {"name": "a", "source": "*", "target": "*", "cardinality": "one_to_one", "same_as": ["b"]},
                {"name": "b", "source": "*", "target": "*", "cardinality": "many_to_one"}
            ]),
            json!([]),
            vec!["inverse_functional"],
        ),
        (
            json!([
                {"name": "a", "source": "*", "target": "*", "same_as": ["b"]},
                {"name": "b", "source": "*", "target": "*"}
            ]),
            json!([{"kind": "cardinality", "target": "a", "params": {"cardinality": "many_to_one"}}]),
            vec!["functional"],
        ),
        (
            json!([
                {"name": "a", "source": "*", "target": "*", "same_as": ["b"]},
                {"name": "b", "source": "*", "target": "*"}
            ]),
            json!([{"kind": "transitive", "target": "a"}]),
            vec!["transitive"],
        ),
        (
            json!([
                {"name": "a", "source": "*", "target": "*", "same_as": ["b"]},
                {"name": "b", "source": "*", "target": "*"}
            ]),
            json!([{"kind": "irreflexive", "target": "a"}]),
            vec!["irreflexive"],
        ),
        (
            json!([
                {"name": "a", "source": "*", "target": "*", "same_as": ["b"]},
                {"name": "b", "source": "*", "target": "*"}
            ]),
            json!([{"kind": "asymmetric", "target": "a"}]),
            vec!["asymmetric"],
        ),
        (
            json!([
                {"name": "a", "source": "*", "target": "*", "same_as": ["b"], "disjoint_with": ["c"]},
                {"name": "b", "source": "*", "target": "*"},
                {"name": "c", "source": "*", "target": "*"}
            ]),
            json!([]),
            vec!["property_disjoint"],
        ),
    ];
    for (relations, constraints, expect) in cases {
        let schema = json!({
            "entity_types": [{"name": "Thing"}],
            "relation_types": relations,
            "constraints": constraints
        });
        let (options, items) = read_rules(&schema);
        assert_eq!(items.len(), 1, "{items:?}");
        assert_eq!(items[0].added, expect);
        assert!(options
            .schema_warnings
            .iter()
            .any(|w| w.contains("same_as of ")));
    }
}

#[test]
fn functionality_is_not_taken_from_a_parent() {
    let schema = json!({
        "entity_types": [{"name": "Thing"}],
        "relation_types": [
            {"name": "parent", "source": "*", "target": "*", "cardinality": "many_to_one"},
            {"name": "child", "source": "*", "target": "*", "subclass_of": "parent", "same_as": ["other"]},
            {"name": "other", "source": "*", "target": "*"}
        ]
    });
    let (_options, items) = read_rules(&schema);
    assert_eq!(pair(&items, "child", "other").added, ["subproperty"]);
}

#[test]
fn the_warning_is_in_the_result_and_on_stderr_and_extraction_continues() {
    let dir = tempfile::tempdir().unwrap();
    let data = dir.path().join("rows");
    std::fs::create_dir(&data).unwrap();
    std::fs::write(data.join("p.csv"), "name\nAnn\n").unwrap();
    let bad = schema(
        json!([
            {"name": "writes", "source": "Person", "target": "Paper", "same_as": ["authors"]},
            {"name": "authors", "source": "Employee", "target": "Article"}
        ]),
        json!([]),
    );
    let good = schema(
        json!([
            {"name": "writes", "source": "Staff", "target": "Paper", "same_as": ["authors"]},
            {"name": "authors", "source": "Employee", "target": "Article"}
        ]),
        json!([]),
    );
    for (name, schema, warns) in [("bad.json", bad, true), ("good.json", good, false)] {
        let path = dir.path().join(name);
        std::fs::write(&path, schema.to_string()).unwrap();
        for merge in [false, true] {
            let input = if merge {
                data.clone()
            } else {
                data.join("p.csv")
            };
            let mut args = vec![
                "extract",
                input.to_str().unwrap(),
                "--schema",
                path.to_str().unwrap(),
                "--offline",
                "-f",
                "property_graph",
            ];
            if merge {
                args.push("--merge");
            }
            let out = cli(&args);
            let err = String::from_utf8_lossy(&out.stderr);
            assert!(out.status.success(), "{name} merge={merge}: {err}");
            let doc: Value = serde_json::from_slice(&out.stdout).expect("JSON");
            assert_eq!(doc["meta"]["contract_version"], "1.5");
            if warns {
                assert_eq!(
                    doc["meta"]["property_rule_added"],
                    json!([{"relations": ["authors", "writes"], "added": ["domain"]}])
                );
                let said = doc["meta"]["warnings"].as_array().unwrap().iter().any(|w| {
                    w.as_str()
                        .unwrap()
                        .contains("same_as of 'authors' and 'writes'")
                });
                assert!(
                    said && err.contains("same_as of 'authors' and 'writes'"),
                    "{err}"
                );
            } else {
                assert!(doc["meta"].get("property_rule_added").is_none());
                assert!(!err.contains("same_as of "));
            }
        }
    }
}

#[test]
fn equivalent_property_in_turtle_warns_without_a_schema_file() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("rev.ttl");
    std::fs::write(
        &path,
        r#"@prefix : <http://ex/> .
@prefix owl: <http://www.w3.org/2002/07/owl#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .

:Person a owl:Class .
:Paper a owl:Class .
:Person owl:disjointWith :Paper .
:writes a owl:ObjectProperty ; rdfs:domain :Person ; rdfs:range :Paper .
:writtenBy a owl:ObjectProperty ; rdfs:domain :Paper ; rdfs:range :Person .
:writes owl:equivalentProperty :writtenBy .
:p a :Person .
"#,
    )
    .unwrap();
    let doc = extract(path.to_str().unwrap());
    assert_eq!(doc["meta"]["contract_version"], "1.5");
    let items = doc["meta"]["property_rule_added"].as_array().unwrap();
    assert_eq!(items.len(), 1, "{items:?}");
    assert!(items[0]["added"]
        .as_array()
        .unwrap()
        .iter()
        .any(|v| v == "no_pair"));
    let rels = items[0]["relations"].to_string();
    assert!(
        rels.contains("WRITES") && rels.contains("WRITTEN_BY"),
        "{rels}"
    );
    assert!(doc["entities"]
        .as_array()
        .unwrap()
        .iter()
        .any(|e| e["type"] == "Person"));
}
