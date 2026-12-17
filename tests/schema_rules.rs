//! Schema rules survive `--schema` into the `property_graph` output, and the ones that
//! cannot be read are reported instead of dropped. Two schemas say the same kinds of rule:
//! `tests/fixtures/aom/export_with_rules.json` (an auto-ontology-mcp `export_ontology`
//! document) and `tests/fixtures/property_graph/owl-rules.ttl` (OWL in Turtle). Each
//! states `subclass_of`, `disjoint_with`, `cardinality`, `enum`, `key`, `unit`,
//! `constraints`, `iri` and `same_as`, plus rules this reader cannot hold.
//!
//! Then `--mode open`: the same input read with the schema withheld, so a schema rule
//! that bent the `strict` facts (a relation whose ends are swapped) shows up as a
//! difference between the two runs. Offline: the strategy is `held_plugin.py`, which
//! follows the schema's direction when it is shown and the document's when it is not.

use serde_json::{json, Value};
use std::process::{Command, Output};

use ontology_engine::serializer::property_graph::{CONTRACT, CONTRACT_VERSION};

const PG: &str = "tests/fixtures/property_graph";
const AOM_RULES: &str = "tests/fixtures/aom/export_with_rules.json";
const OWL_RULES: &str = "tests/fixtures/property_graph/owl-rules.ttl";

fn run(schema: &str, mode: &str, extra: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_ontology-anything"))
        .current_dir(env!("CARGO_MANIFEST_DIR"))
        .env_remove("OPENROUTER_API_KEY")
        .env_remove("ONTOLOGY_CONFIG")
        .env_remove("ONTOLOGY_DEFAULT_STRATEGY")
        .env_remove("RUST_LOG")
        .args(["extract", &format!("{PG}/held.txt"), "--schema", schema])
        .args(["--strategy", &format!("{PG}/held_plugin.py"), "-m", mode])
        .args(extra)
        .output()
        .unwrap()
}

fn json_of(out: &Output) -> Value {
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    serde_json::from_slice(&out.stdout).expect("stdout is JSON")
}

fn named<'a>(v: &'a Value, list: &str, name: &str) -> &'a Value {
    v["schema"][list]
        .as_array()
        .unwrap()
        .iter()
        .find(|t| t["name"] == name)
        .unwrap_or_else(|| panic!("no {list} {name}: {}", v["schema"]))
}

fn has_constraint(v: &Value, want: Value) -> bool {
    v["schema"]["constraints"]
        .as_array()
        .unwrap()
        .iter()
        .any(|c| {
            want.as_object()
                .unwrap()
                .iter()
                .all(|(k, x)| c.get(k) == Some(x))
        })
}

fn warnings(v: &Value) -> Vec<String> {
    v["meta"]["warnings"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|w| w.as_str().map(str::to_string))
        .collect()
}

#[test]
fn export_ontology_rules_are_kept_in_property_graph() {
    let out = run(AOM_RULES, "hybrid", &[]);
    let v = json_of(&out);
    assert_eq!(v["meta"]["contract_version"], CONTRACT_VERSION);

    let person = named(&v, "entity_types", "Person");
    assert_eq!(person["subclass_of"], "Agent");
    assert_eq!(person["iri"], "https://schema.org/Person");
    assert_eq!(person["iri_source"], "user");
    assert_eq!(
        person["same_as"],
        json!(["http://xmlns.com/foaf/0.1/Person"])
    );
    assert_eq!(person["disjoint_with"], json!(["Organization"]));
    assert_eq!(
        named(&v, "entity_types", "Organization")["disjoint_with"],
        json!(["Person"])
    );
    assert!(person["keys"].as_array().unwrap().contains(&json!("email")));
    assert_eq!(
        person["properties"]["level"]["enum_values"],
        json!(["junior", "senior"])
    );
    assert_eq!(person["properties"]["salary"]["unit"], "USD");
    assert_eq!(
        person["properties"]["height"]["unit"],
        "http://qudt.org/vocab/unit/CentiM"
    );
    // A ref column is many-to-one by default; the export's join says this one is 1:1.
    assert_eq!(
        named(&v, "relation_types", "EMPLOYER")["cardinality"],
        "many_to_one"
    );
    assert_eq!(
        named(&v, "relation_types", "BADGE")["cardinality"],
        "one_to_one"
    );
    for c in [
        json!({"kind": "unique", "target": "Person.email"}),
        json!({"kind": "pattern", "target": "Person.email"}),
        json!({"kind": "range", "target": "Person.salary", "params": {"min": 0}}),
        json!({"kind": "range", "target": "Organization.headcount", "params": {"min": 1}}),
    ] {
        assert!(has_constraint(&v, c.clone()), "{c}: {}", v["schema"]);
    }
}

#[test]
fn owl_turtle_rules_are_kept_in_property_graph() {
    let v = json_of(&run(OWL_RULES, "hybrid", &[]));
    let employee = named(&v, "entity_types", "Employee");
    assert_eq!(employee["subclass_of"], "Agent");
    assert_eq!(employee["iri"], "http://example.org/hr#Employee");
    assert_eq!(employee["same_as"], json!(["https://schema.org/Person"]));
    // owl:AllDisjointClasses ( Employee Team Product ): each with the other two.
    assert_eq!(employee["disjoint_with"], json!(["Team", "Product"]));
    assert_eq!(
        named(&v, "entity_types", "Product")["disjoint_with"],
        json!(["Employee", "Team"])
    );
    assert_eq!(employee["keys"][0], "email", "owl:hasKey ( ex:email )");
    assert_eq!(
        employee["properties"]["level"]["enum_values"],
        json!(["junior", "senior"])
    );
    assert_eq!(
        employee["properties"]["salary"]["unit"],
        "http://qudt.org/vocab/unit/USD"
    );
    // owl:minCardinality 1 on a datatype property.
    assert_eq!(employee["properties"]["email"]["required"], true);
    // The SHACL shape in the same file adds its rule to the OWL class.
    assert!(has_constraint(
        &v,
        json!({"kind": "pattern", "target": "Employee.email",
               "params": {"pattern": "^[^@]+@[^@]+$"}})
    ));
    assert_eq!(
        named(&v, "relation_types", "MEMBER_OF")["cardinality"],
        "many_to_one"
    );
    // Functional and inverse functional.
    assert_eq!(
        named(&v, "relation_types", "BADGE")["cardinality"],
        "one_to_one"
    );
    let mentors = named(&v, "relation_types", "MENTORS");
    assert_eq!(mentors["iri"], "http://example.org/hr#mentors");
    assert_eq!(mentors["same_as"], json!(["https://schema.org/mentor"]));
    assert!(has_constraint(
        &v,
        json!({"kind": "irreflexive", "target": "MENTORS"})
    ));
    assert!(has_constraint(
        &v,
        json!({"kind": "relation_count", "target": "Employee",
               "params": {"relation": "MEMBER_OF", "max": 1}})
    ));
}

#[test]
fn rules_the_schema_cannot_read_are_warned_on_stderr_and_in_meta() {
    let out = run(AOM_RULES, "hybrid", &[]);
    let stderr = String::from_utf8_lossy(&out.stderr).to_string();
    let v = json_of(&out);
    let ws = warnings(&v);
    for unread in [
        "Person.height.check",
        "Person.defined_by",
        "Badge disjoint_with Unicorn",
        "'foreign_check'",
    ] {
        assert!(
            ws.iter().any(|w| w.contains(unread)),
            "meta.warnings lacks {unread}: {ws:#?}"
        );
        assert!(stderr.contains(unread), "stderr lacks {unread}: {stderr}");
    }
    // Besides the fixture model's MOL-132 line (its entities are `ai:`), only these four.
    assert_eq!(
        ws.iter().filter(|w| !w.contains("MOL-132")).count(),
        4,
        "{ws:#?}"
    );

    let out = run(OWL_RULES, "hybrid", &[]);
    let stderr = String::from_utf8_lossy(&out.stderr).to_string();
    let ws = warnings(&json_of(&out));
    for unread in ["owl:inverseOf", "sh:closed not read (1): EmployeeShape"] {
        assert!(
            ws.iter().any(|w| w.contains(unread)),
            "meta.warnings lacks {unread}: {ws:#?}"
        );
        assert!(stderr.contains(unread), "stderr lacks {unread}: {stderr}");
    }
    // Every OWL rule and SHACL shape the file states and the schema holds is not reported.
    for read in [
        "disjoint",
        "equivalent",
        "hasKey",
        "oneOf",
        "Restriction",
        "Irreflexive",
        "InverseFunctional",
        "sh:NodeShape",
        "sh:targetClass",
        "sh:property",
        "sh:pattern",
    ] {
        assert!(
            !ws.iter().any(|w| w.contains(read)),
            "{read} reported as not read: {ws:#?}"
        );
    }
}

/// `(type, source name, target name, quote)` of every relation.
fn facts(v: &Value) -> Vec<(String, String, String, String)> {
    let name = |id: &Value| {
        v["entities"]
            .as_array()
            .unwrap()
            .iter()
            .find(|e| &e["id"] == id)
            .map(|e| e["properties"]["name"].as_str().unwrap().to_string())
            .unwrap_or_default()
    };
    let mut out: Vec<_> = v["relations"]
        .as_array()
        .unwrap()
        .iter()
        .map(|r| {
            (
                r["type"].as_str().unwrap().to_string(),
                name(&r["source_id"]),
                name(&r["target_id"]),
                r["provenance"][0]["evidence"]
                    .as_str()
                    .unwrap_or_default()
                    .to_string(),
            )
        })
        .collect();
    out.sort();
    out
}

#[test]
fn open_mode_extracts_free_of_the_schema_in_property_graph_form() {
    let schema = format!("{PG}/held.schema.yaml");
    let open = json_of(&run(&schema, "open", &[]));
    assert_eq!(open["meta"]["contract"], CONTRACT);
    assert_eq!(open["meta"]["contract_version"], CONTRACT_VERSION);
    assert_eq!(open["meta"]["schema_mode"], "auto");
    for key in ["meta", "schema", "entities", "relations"] {
        assert!(open.get(key).is_some(), "open output has no {key}");
    }
    // Entities with their quotes, as the document names them.
    let entities: Vec<(String, String)> = open["entities"]
        .as_array()
        .unwrap()
        .iter()
        .map(|e| {
            assert!(
                e["provenance"][0]["evidence"].is_string(),
                "entity without a quote: {e}"
            );
            (
                e["type"].as_str().unwrap().to_string(),
                e["properties"]["name"].as_str().unwrap().to_string(),
            )
        })
        .collect();
    assert!(entities.contains(&("Patient".into(), "Elliot Marsh".into())));
    assert!(entities.contains(&("Medication".into(), "ticagrelor".into())));
    // Relations in the document's direction, each with its quote, and nothing held.
    let rel = |t: &str, s: &str, o: &str, q: &str| {
        (t.to_string(), s.to_string(), o.to_string(), q.to_string())
    };
    assert_eq!(
        facts(&open),
        [
            rel(
                "PRESCRIBED",
                "Ana Ruiz",
                "ticagrelor",
                "Ana Ruiz prescribed it"
            ),
            rel(
                "TAKES",
                "Elliot Marsh",
                "ticagrelor",
                "Elliot Marsh takes ticagrelor"
            ),
        ]
    );
    assert!(open.get("held").is_none(), "{}", open["held"]);
    // The output schema is what was found, not the schema file's swapped TAKES.
    let takes = named(&open, "relation_types", "TAKES");
    assert_eq!(
        (&takes["source"], &takes["target"]),
        (&json!("Patient"), &json!("Medication"))
    );

    // Strict on the same input bends TAKES to the schema's swapped ends: the contrast
    // Meta Ontology Lean looks for.
    let strict = json_of(&run(&schema, "strict", &[]));
    assert!(facts(&strict).contains(&rel(
        "TAKES",
        "ticagrelor",
        "Elliot Marsh",
        "Elliot Marsh takes ticagrelor"
    )));

    // `unconstrained` is the same mode, and gives the same facts.
    let alias = json_of(&run(&schema, "unconstrained", &[]));
    assert_eq!(facts(&alias), facts(&open));
}

#[test]
fn open_mode_keeps_the_schema_files_warnings_and_refuses_the_direction_check() {
    let open = json_of(&run(OWL_RULES, "open", &[]));
    assert!(
        warnings(&open).iter().any(|w| w.contains("owl:inverseOf")),
        "{:#?}",
        warnings(&open)
    );
    let out = run(
        &format!("{PG}/held.schema.yaml"),
        "open",
        &["--check-direction"],
    );
    assert!(!out.status.success());
    assert!(String::from_utf8_lossy(&out.stderr).contains("--check-direction needs --mode strict"));
}

#[test]
fn auto_ontology_mcp_output_reads_back_with_disjoint_with_and_units() {
    let out = run(OWL_RULES, "hybrid", &["-f", "auto_ontology_mcp"]);
    let aom = json_of(&out);
    let dir = tempfile::tempdir().unwrap();
    let p = dir.path().join("aom.json");
    std::fs::write(&p, aom.to_string()).unwrap();
    let back = json_of(&run(p.to_str().unwrap(), "hybrid", &[]));
    let employee = named(&back, "entity_types", "Employee");
    assert_eq!(employee["disjoint_with"], json!(["Team", "Product"]));
    assert_eq!(
        employee["properties"]["salary"]["unit"],
        "http://qudt.org/vocab/unit/USD"
    );
}

#[test]
fn aom_187_export_ontology_block_and_column_rules_are_read() {
    let doc = json!({
        "format": "auto-ontology-mcp/v1",
        "terms": [
            {
                "name": "Agent",
                "table": "agent",
                "spec": {
                    "table": "agent",
                    "keys": ["name"],
                    "columns": [{"name": "name", "type": "text", "required": true}]
                }
            },
            {
                "name": "Organization",
                "table": "organization",
                "spec": {
                    "table": "organization",
                    "keys": ["name"],
                    "columns": [{"name": "name", "type": "text", "required": true}]
                }
            },
            {
                "name": "Person",
                "table": "person",
                "ontology": {
                    "subclass_of": "Agent",
                    "disjoint_with": ["Organization"],
                    "key": ["email"],
                    "iri": "https://schema.org/Person",
                    "same_as": ["http://xmlns.com/foaf/0.1/Person"],
                    "enum": {"level": ["junior", "senior"]},
                    "unit": {"salary": "USD"},
                    "constraints": [
                        {"pattern": "^[^@]+@[^@]+$", "on": "email"},
                        "salary must be less than manager salary"
                    ]
                },
                "spec": {
                    "table": "person",
                    "columns": [
                        {"name": "name", "type": "text", "required": true},
                        {"name": "email", "type": "text", "key": true, "constraints": {"unique": true}},
                        {"name": "level", "type": "text"},
                        {"name": "salary", "type": "number", "constraints": [{"min": 0, "max": 1000000}]},
                        {
                            "name": "employer_id",
                            "type": "ref:Organization",
                            "cardinality": {"min": 1, "max": 1},
                            "iri": "https://schema.org/worksFor",
                            "same_as": ["http://xmlns.com/foaf/0.1/workplaceHomepage"],
                            "subclass_of": "AFFILIATED_WITH",
                            "constraints": [{"irreflexive": true}]
                        }
                    ]
                }
            }
        ]
    });

    let (schema, ws) = ontology_engine::schema::aom::schema_from_aom_with_warnings(&doc).unwrap();
    schema.validate().unwrap();

    let person = schema
        .entity_types
        .iter()
        .find(|e| e.name == "Person")
        .unwrap();
    assert_eq!(person.subclass_of.as_deref(), Some("Agent"));
    assert_eq!(person.disjoint_with, ["Organization"]);
    assert_eq!(person.keys, ["email"]);
    assert_eq!(person.iri.as_deref(), Some("https://schema.org/Person"));
    assert_eq!(
        person.iri_source,
        Some(ontology_engine::schema::IriSource::User)
    );
    assert_eq!(person.same_as, ["http://xmlns.com/foaf/0.1/Person"]);
    assert_eq!(
        person.properties["level"].enum_values,
        Some(vec!["junior".into(), "senior".into()])
    );
    assert_eq!(person.properties["salary"].unit.as_deref(), Some("USD"));

    let emp = schema
        .relation_types
        .iter()
        .find(|r| r.name == "EMPLOYER")
        .unwrap();
    assert_eq!(emp.cardinality.as_deref(), Some("many_to_one"));
    assert_eq!(emp.iri.as_deref(), Some("https://schema.org/worksFor"));
    assert_eq!(
        emp.iri_source,
        Some(ontology_engine::schema::IriSource::User)
    );
    assert_eq!(emp.same_as, ["http://xmlns.com/foaf/0.1/workplaceHomepage"]);
    assert_eq!(emp.subclass_of.as_deref(), Some("AFFILIATED_WITH"));

    let has = |kind: &str, target: &str| {
        schema
            .constraints
            .iter()
            .any(|c| c.kind == kind && c.target == target)
    };
    assert!(has("unique", "Person.email"), "{:#?}", schema.constraints);
    assert!(has("pattern", "Person.email"), "{:#?}", schema.constraints);
    assert!(has("range", "Person.salary"), "{:#?}", schema.constraints);
    assert!(has("relation_count", "Person"), "{:#?}", schema.constraints);
    assert!(has("irreflexive", "EMPLOYER"), "{:#?}", schema.constraints);

    // Only the free-text constraint cannot be checked and produces an unread warning.
    assert_eq!(ws.len(), 1, "{ws:#?}");
    assert!(
        ws[0].contains("salary must be less than manager salary"),
        "{ws:#?}"
    );
}

#[test]
fn owl_rules_json_ld_emits_disjoint_keys_cardinality_irreflexive_and_one_of() {
    let out = run(OWL_RULES, "hybrid", &["-f", "json_ld"]);
    let doc = json_of(&out);
    let graph = doc["@graph"].as_array().unwrap();
    let node = |id: &str| {
        graph
            .iter()
            .find(|n| n["@id"] == id)
            .unwrap_or_else(|| panic!("missing node {id}"))
    };
    let emp = node("urn:ontology-anything:vocab:Employee");
    assert!(emp.get("owl:disjointWith").is_some(), "{emp}");
    assert!(emp.get("owl:hasKey").is_some(), "{emp}");
    let badge = node("urn:ontology-anything:vocab:badge");
    let badge_types = badge["@type"].as_array().unwrap();
    assert!(badge_types.contains(&json!("owl:FunctionalProperty")));
    assert!(badge_types.contains(&json!("owl:InverseFunctionalProperty")));
    let mentors = node("urn:ontology-anything:vocab:mentors");
    assert!(mentors["@type"]
        .as_array()
        .unwrap()
        .contains(&json!("owl:IrreflexiveProperty")));
    let level = node("urn:ontology-anything:vocab:level");
    assert_eq!(level["rdfs:range"]["@type"], "rdfs:Datatype");
    assert_eq!(
        level["rdfs:range"]["owl:oneOf"]["@list"],
        json!(["junior", "senior"])
    );
}

#[test]
fn owl_rules_turtle_emits_disjoint_keys_cardinality_irreflexive_and_one_of() {
    let out = run(OWL_RULES, "hybrid", &["-f", "turtle"]);
    assert!(
        out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let ttl = String::from_utf8(out.stdout).expect("utf-8 turtle");
    let triples =
        ontology_engine::schema::turtle::parse_triples(&ttl).expect("valid Turtle output");
    let has = |s: &str, p: &str, o: Option<&str>| {
        triples
            .iter()
            .any(|(ts, tp, to)| ts == s && tp == p && o.is_none_or(|want| to == want))
    };
    let rdf_type = "http://www.w3.org/1999/02/22-rdf-syntax-ns#type";
    let owl = "http://www.w3.org/2002/07/owl#";
    assert!(has(
        "urn:ontology-anything:vocab:Employee",
        &format!("{owl}disjointWith"),
        Some("urn:ontology-anything:vocab:Team")
    ));
    assert!(has(
        "urn:ontology-anything:vocab:Employee",
        &format!("{owl}hasKey"),
        None
    ));
    assert!(has(
        "urn:ontology-anything:vocab:badge",
        rdf_type,
        Some(&format!("{owl}FunctionalProperty"))
    ));
    assert!(has(
        "urn:ontology-anything:vocab:badge",
        rdf_type,
        Some(&format!("{owl}InverseFunctionalProperty"))
    ));
    assert!(has(
        "urn:ontology-anything:vocab:mentors",
        rdf_type,
        Some(&format!("{owl}IrreflexiveProperty"))
    ));
    assert!(ttl.contains("owl:oneOf ( \"junior\" \"senior\" )"), "{ttl}");
}

/// `extract <csv> --schema <schema> --offline -m strict -f <format>`: stdout as text.
fn extract_people_as(dir: &std::path::Path, schema: &std::path::Path, format: &str) -> String {
    let csv = dir.join("people.csv");
    std::fs::write(&csv, "name\nAda\nBen\n").unwrap();
    let out = Command::new(env!("CARGO_BIN_EXE_ontology-anything"))
        .current_dir(env!("CARGO_MANIFEST_DIR"))
        .env_remove("OPENROUTER_API_KEY")
        .env_remove("ONTOLOGY_CONFIG")
        .env_remove("ONTOLOGY_DEFAULT_STRATEGY")
        .env_remove("RUST_LOG")
        .arg("extract")
        .arg(&csv)
        .args(["--offline", "-m", "strict", "-f", format, "--schema"])
        .arg(schema)
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8(out.stdout).expect("utf-8 output")
}

/// `(relation, sorted disjoint_with)` and sorted `(kind, target, params)` constraints.
fn relation_rules(s: &ontology_engine::schema::OntologySchema) -> Value {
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
    json!({ "relation_types": rts, "constraints": cs })
}

/// `owl:propertyDisjointWith`, `owl:propertyChainAxiom` and `owl:AsymmetricProperty`
/// are written on the run's own vocabulary only (the public `http://example.org/kin#`
/// IRIs get none), and the Turtle and JSON-LD outputs read back through `--schema` with
/// the same relation rules and no warning.
#[test]
fn turtle_and_json_ld_write_chain_disjoint_and_asymmetric_rules_and_read_back() {
    use ontology_engine::cli::load_schema_with_warnings;

    let kinship = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/schema_formats/kinship.ttl");
    let (reference, w) = load_schema_with_warnings(&kinship).unwrap();
    assert!(w.is_empty(), "{w:?}");
    let want = relation_rules(&reference);
    let dir = tempfile::tempdir().unwrap();
    let owl = "http://www.w3.org/2002/07/owl#";
    let rdf_type = "http://www.w3.org/1999/02/22-rdf-syntax-ns#type";
    let v = "urn:ontology-anything:vocab:";
    let rule_preds = [
        format!("{owl}propertyDisjointWith"),
        format!("{owl}propertyChainAxiom"),
    ];

    for (format, file) in [("turtle", "out.ttl"), ("json_ld", "out.jsonld")] {
        let text = extract_people_as(dir.path(), &kinship, format);
        // (subject, predicate, object) of the rules, both formats in full IRIs.
        let triples: Vec<(String, String, String)> = if format == "turtle" {
            ontology_engine::schema::turtle::parse_triples(&text).expect("valid Turtle")
        } else {
            let doc: Value = serde_json::from_str(&text).unwrap();
            let full = |s: &str| s.replacen("owl:", owl, 1);
            let mut t = Vec::new();
            for n in doc["@graph"].as_array().unwrap() {
                let Some(id) = n["@id"].as_str() else {
                    continue;
                };
                for ty in n["@type"].as_array().into_iter().flatten() {
                    t.push((id.into(), rdf_type.into(), full(ty.as_str().unwrap())));
                }
                for d in n["owl:propertyDisjointWith"]
                    .as_array()
                    .into_iter()
                    .flatten()
                {
                    t.push((
                        id.into(),
                        rule_preds[0].clone(),
                        d["@id"].as_str().unwrap().into(),
                    ));
                }
                for c in n["owl:propertyChainAxiom"].as_array().into_iter().flatten() {
                    t.push((id.into(), rule_preds[1].clone(), c.to_string()));
                }
            }
            t
        };
        let has = |s: &str, p: &str, o: &str| {
            triples
                .iter()
                .any(|(ts, tp, to)| ts == s && tp == p && to == o)
        };
        assert!(
            has(
                &format!("{v}has_parent"),
                &format!("{owl}propertyDisjointWith"),
                &format!("{v}has_child")
            ),
            "{format}: {text}"
        );
        assert!(
            has(
                &format!("{v}has_parent"),
                rdf_type,
                &format!("{owl}AsymmetricProperty")
            ),
            "{format}: {text}"
        );
        assert!(
            triples
                .iter()
                .any(|(s, p, _)| *s == format!("{v}has_great_uncle")
                    && *p == format!("{owl}propertyChainAxiom")),
            "{format}: {text}"
        );
        // Public IRIs are linked by owl:equivalentProperty and carry no rule.
        for (s, p, o) in &triples {
            if s.starts_with("http://example.org/kin#") {
                assert!(
                    !rule_preds.contains(p) && !o.ends_with("AsymmetricProperty"),
                    "{format}: public IRI {s} got {p} {o}"
                );
            }
        }
        assert!(
            !text.contains("\"http://example.org/kin#hasParent\" a")
                && !text.contains("<http://example.org/kin#hasParent> a"),
            "{format}: public IRI declared: {text}"
        );

        let out = dir.path().join(file);
        std::fs::write(&out, &text).unwrap();
        let (back, w) = load_schema_with_warnings(&out).unwrap();
        assert!(w.is_empty(), "{format} read back with warnings: {w:#?}");
        assert_eq!(relation_rules(&back), want, "{format} round trip");
        back.validate().unwrap();
    }
}
