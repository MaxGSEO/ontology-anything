//! `--schema` reads nine formats into the same schema. `tests/fixtures/schema_formats/`
//! holds one small ontology (Party, Person and Company under Party, City; Person and
//! Company disjoint; WORKS_FOR and LOCATED_IN, both many-to-one; a `status` enum; Person
//! keyed by `email`) written as Turtle (the reference), N-Triples, RDF/XML (`.owl`),
//! JSON-LD, OWL/XML, OWL Functional Syntax, Manchester OWL Syntax, SQL DDL and JSON
//! Schema. Each must give the reference's entity types, relation types, `subclass_of`,
//! `disjoint_with`, keys and enums, and the same `schema` in a `property_graph` output.
//! Rules a format states that the schema cannot hold come back as one warning per kind.

use serde_json::Value;
use std::path::{Path, PathBuf};
use std::process::Command;

use ontology_engine::cli::load_schema_with_warnings;
use ontology_engine::schema::load::{detect, schema_from_text, SchemaFormat};
use ontology_engine::schema::OntologySchema;

const DIR: &str = "tests/fixtures/schema_formats";
const REFERENCE: &str = "company.ttl";

/// Every fixture with the format it must be detected as.
const FIXTURES: &[(&str, SchemaFormat)] = &[
    ("company.ttl", SchemaFormat::Turtle),
    ("company.nt", SchemaFormat::NTriples),
    ("company.owl", SchemaFormat::RdfXml),
    ("company.jsonld", SchemaFormat::JsonLd),
    ("company.owx", SchemaFormat::OwlXml),
    ("company.ofn", SchemaFormat::OwlFunctional),
    ("company.omn", SchemaFormat::Manchester),
    ("company.sql", SchemaFormat::SqlDdl),
    ("company.schema.json", SchemaFormat::JsonSchema),
];

fn path(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join(DIR).join(name)
}

/// The parts every format can state, in a stable order: entity types with their
/// properties (name, type, enum), keys, parent and disjoint types; relation types with
/// their ends and cardinality.
fn shape(s: &OntologySchema) -> Value {
    let mut ets: Vec<Value> = s
        .entity_types
        .iter()
        .map(|e| {
            let mut keys = e.keys.clone();
            keys.sort();
            let mut disjoint = e.disjoint_with.clone();
            disjoint.sort();
            let props: Vec<Value> = e
                .properties
                .iter()
                .map(|(k, p)| serde_json::json!([k, p.prop_type, p.enum_values]))
                .collect();
            serde_json::json!({
                "name": e.name, "keys": keys, "subclass_of": e.subclass_of,
                "disjoint_with": disjoint, "properties": props,
            })
        })
        .collect();
    ets.sort_by_key(|v| v["name"].as_str().unwrap_or_default().to_string());
    let mut rts: Vec<Value> = s
        .relation_types
        .iter()
        .map(|r| serde_json::json!([r.name, r.source, r.target, r.cardinality]))
        .collect();
    rts.sort_by_key(|v| v.to_string());
    serde_json::json!({ "entity_types": ets, "relation_types": rts })
}

#[test]
fn nine_formats_read_as_the_turtle_reference() {
    let (reference, w) = load_schema_with_warnings(&path(REFERENCE)).unwrap();
    assert!(w.is_empty(), "reference warnings: {w:?}");
    let want = shape(&reference);
    // The reference itself states every rule the fixtures must agree on.
    let ets = want["entity_types"].as_array().unwrap();
    assert!(ets.len() >= 3);
    let person = ets.iter().find(|e| e["name"] == "Person").unwrap();
    assert_eq!(person["subclass_of"], "Party");
    assert_eq!(person["disjoint_with"], serde_json::json!(["Company"]));
    assert!(person["keys"].as_array().unwrap().contains(&"email".into()));
    let company = ets.iter().find(|e| e["name"] == "Company").unwrap();
    assert!(company["properties"]
        .as_array()
        .unwrap()
        .contains(&serde_json::json!([
            "status",
            "string",
            ["active", "closed"]
        ])));
    assert_eq!(want["relation_types"].as_array().unwrap().len(), 2);

    for (name, format) in FIXTURES {
        let raw = std::fs::read_to_string(path(name)).unwrap();
        let ext = name.rsplit('.').next().unwrap();
        assert_eq!(detect(&raw, ext), *format, "{name} detected as");
        let (schema, w) =
            load_schema_with_warnings(&path(name)).unwrap_or_else(|e| panic!("{name}: {e}"));
        assert!(w.is_empty(), "{name} warnings: {w:?}");
        assert_eq!(
            shape(&schema),
            want,
            "{name} differs from {REFERENCE}:\n{}",
            serde_json::to_string_pretty(&shape(&schema)).unwrap()
        );
    }
}

#[test]
fn rdf_xml_owl_file_is_not_sent_to_the_turtle_parser() {
    let raw = std::fs::read_to_string(path("company.owl")).unwrap();
    assert!(raw.trim_start().starts_with("<?xml"));
    let (s, _) = load_schema_with_warnings(&path("company.owl")).unwrap();
    assert!(s.entity_types.iter().any(|e| e.name == "Person"));
    // A `.owl` file in Turtle still reads as Turtle.
    let dir = std::env::temp_dir().join(format!("oa-owl-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let ttl_owl = dir.join("turtle.owl");
    std::fs::copy(path(REFERENCE), &ttl_owl).unwrap();
    let (t, _) = load_schema_with_warnings(&ttl_owl).unwrap();
    assert_eq!(shape(&t), shape(&s));
    // A broken RDF/XML `.owl` names RDF/XML, not Turtle.
    let broken = dir.join("broken.owl");
    std::fs::write(&broken, raw.replace("</rdf:RDF>", "")).unwrap();
    let err = load_schema_with_warnings(&broken).unwrap_err().to_string();
    assert!(err.contains("RDF/XML") && !err.contains("Turtle"), "{err}");
    std::fs::remove_dir_all(&dir).ok();
}

/// One rule each format states that the schema cannot hold, and the warning it must give.
const UNREAD: &[(&str, &str, &str)] = &[
    (
        "ttl",
        "@prefix : <http://ex.org/o#> . @prefix owl: <http://www.w3.org/2002/07/owl#> .
:A a owl:Class . :p a owl:ObjectProperty ; owl:inverseOf :q .",
        "owl:inverseOf not read (1)",
    ),
    (
        "nt",
        "<http://ex.org/o#A> <http://www.w3.org/1999/02/22-rdf-syntax-ns#type> <http://www.w3.org/2002/07/owl#Class> .
<http://ex.org/o#p> <http://www.w3.org/2002/07/owl#inverseOf> <http://ex.org/o#q> .",
        "owl:inverseOf not read (1)",
    ),
    (
        "owl",
        r#"<rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#" xmlns:owl="http://www.w3.org/2002/07/owl#">
<owl:Class rdf:about="http://ex.org/o#A"/>
<owl:ObjectProperty rdf:about="http://ex.org/o#p"><owl:inverseOf rdf:resource="http://ex.org/o#q"/></owl:ObjectProperty>
</rdf:RDF>"#,
        "owl:inverseOf not read (1)",
    ),
    (
        "jsonld",
        r#"{"@context": {"ex": "http://ex.org/o#"}, "@graph": [
{"@id": "ex:A", "@type": "owl:Class"},
{"@id": "ex:p", "@type": "owl:ObjectProperty", "owl:inverseOf": {"@id": "ex:q"}}]}"#,
        "owl:inverseOf not read (1)",
    ),
    (
        "owx",
        r##"<Ontology xmlns="http://www.w3.org/2002/07/owl#" ontologyIRI="http://ex.org/o">
<Declaration><Class IRI="#A"/></Declaration>
<SubClassOf><Class IRI="#A"/><ObjectUnionOf><Class IRI="#B"/><Class IRI="#C"/></ObjectUnionOf></SubClassOf>
</Ontology>"##,
        "owl:unionOf not read (1)",
    ),
    (
        "ofn",
        "Prefix(:=<http://ex.org/o#>)
Ontology(<http://ex.org/o> Declaration(Class(:A)) InverseObjectProperties(:p :q))",
        "owl:inverseOf not read (1)",
    ),
    (
        "omn",
        "Prefix: : <http://ex.org/o#>
Class: A
ObjectProperty: p
    InverseOf: q",
        "owl:inverseOf not read (1)",
    ),
    (
        "sql",
        "CREATE TABLE a (id INT PRIMARY KEY);
CREATE TRIGGER t AFTER INSERT ON a FOR EACH ROW BEGIN SELECT 1; END;",
        "CREATE TRIGGER not read (1)",
    ),
    (
        "json",
        r##"{"$schema": "https://json-schema.org/draft/2020-12/schema", "$defs": {"A": {"type": "object",
"properties": {"id": {"type": "string"}, "contact": {"oneOf": [{"type": "string"}, {"type": "integer"}]}}}}}"##,
        "JSON Schema oneOf not read (1)",
    ),
];

#[test]
fn each_format_reports_what_it_could_not_read() {
    for (ext, text, want) in UNREAD {
        let (_, w, format) = schema_from_text(text, ext).unwrap_or_else(|e| panic!("{ext}: {e}"));
        assert!(
            w.iter().any(|w| w.contains(want)),
            "{ext} ({}): expected a warning with `{want}`, got {w:?}",
            format.as_str()
        );
    }
}

fn extract(schema: &Path) -> (Value, String) {
    extract_with(schema, Path::new("examples/team.csv"), &[])
}

fn extract_with(schema: &Path, input: &Path, options: &[&str]) -> (Value, String) {
    let out = Command::new(env!("CARGO_BIN_EXE_ontology-anything"))
        .current_dir(env!("CARGO_MANIFEST_DIR"))
        .env_remove("OPENROUTER_API_KEY")
        .env_remove("ONTOLOGY_CONFIG")
        .env_remove("ONTOLOGY_DEFAULT_STRATEGY")
        .env_remove("RUST_LOG")
        .arg("extract")
        .arg(input)
        .args(options)
        .args(["--offline", "-m", "strict"])
        .args(["-f", "property_graph", "--schema"])
        .arg(schema)
        .output()
        .unwrap();
    let stderr = String::from_utf8_lossy(&out.stderr).to_string();
    assert!(out.status.success(), "{}: {stderr}", schema.display());
    (serde_json::from_slice(&out.stdout).unwrap(), stderr)
}

/// Drops what only a source can say (IRIs, descriptions) and sorts the type lists.
///
/// Strict `property_graph` output also drops a `name` property the OWL reader invented
/// on a type that already has another key. SQL and JSON Schema state that column, so
/// the loaded schema (`shape`) still has to agree on it, and this comparison does not.
fn normalized(mut v: Value) -> Value {
    fn strip(v: &mut Value) {
        match v {
            Value::Object(m) => {
                m.remove("iri");
                m.remove("iri_source");
                m.remove("description");
                m.values_mut().for_each(strip);
            }
            Value::Array(a) => a.iter_mut().for_each(strip),
            _ => {}
        }
    }
    strip(&mut v);
    if let Some(types) = v.get_mut("entity_types").and_then(Value::as_array_mut) {
        for ty in types {
            if let Some(props) = ty.get_mut("properties").and_then(Value::as_object_mut) {
                props.remove("name");
            }
        }
    }
    for key in ["entity_types", "relation_types"] {
        if let Some(a) = v.get_mut(key).and_then(Value::as_array_mut) {
            a.sort_by_key(|x| x["name"].as_str().unwrap_or_default().to_string());
        }
    }
    v
}

#[test]
fn property_graph_schema_is_the_same_for_every_format() {
    let (reference, _) = extract(&path(REFERENCE));
    let want = normalized(reference["schema"].clone());
    assert!(want["entity_types"]
        .as_array()
        .is_some_and(|a| a.len() >= 3));
    for (name, _) in FIXTURES {
        let (out, _) = extract(&path(name));
        assert_eq!(
            normalized(out["schema"].clone()),
            want,
            "{name}: property_graph schema differs from {REFERENCE}"
        );
    }
}

#[test]
fn unread_rules_reach_stderr_and_meta_warnings() {
    let dir = std::env::temp_dir().join(format!("oa-unread-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let f = dir.join("rules.sql");
    let sql = std::fs::read_to_string(path("company.sql")).unwrap()
        + "\nCREATE TRIGGER audit AFTER UPDATE ON person FOR EACH ROW EXECUTE FUNCTION log_it();\n";
    std::fs::write(&f, sql).unwrap();
    let (out, stderr) = extract(&f);
    assert!(stderr.contains("CREATE TRIGGER not read (1)"), "{stderr}");
    let warnings = out["meta"]["warnings"].to_string();
    assert!(
        warnings.contains("CREATE TRIGGER not read (1)"),
        "{warnings}"
    );
    std::fs::remove_dir_all(&dir).ok();
}

/// HTTP and gRPC take `options` JSON: `ontology_schema` may be schema text in any of the
/// nine formats (or a JSON-LD / JSON Schema object), read by the same loader as the CLI.
#[test]
fn request_options_read_schema_text_with_the_same_loader() {
    use ontology_engine::schema::ExtractionOptions;
    let want = shape(&load_schema_with_warnings(&path(REFERENCE)).unwrap().0);
    for (name, _) in FIXTURES {
        let raw = std::fs::read_to_string(path(name)).unwrap();
        let opts = serde_json::json!({ "schema_mode": "strict", "ontology_schema": raw });
        let o =
            ExtractionOptions::parse(&opts.to_string()).unwrap_or_else(|e| panic!("{name}: {e}"));
        let s = o.ontology_schema.expect("schema read");
        assert_eq!(shape(&s), want, "{name} over HTTP/gRPC options");
    }
    // A JSON Schema given as an object, and the warnings of what it could not read.
    let js: Value = serde_json::from_str(UNREAD[8].1).unwrap();
    let opts = serde_json::json!({ "ontology_schema": js });
    let o = ExtractionOptions::parse(&opts.to_string()).unwrap();
    assert!(
        o.schema_warnings
            .iter()
            .any(|w| w.contains("JSON Schema oneOf not read (1)")),
        "{:?}",
        o.schema_warnings
    );
}

#[test]
fn prefixed_owl_xml_is_detected_and_loaded() {
    let xml = r##"<?xml version="1.0"?>
<owl:Ontology xmlns:owl="http://www.w3.org/2002/07/owl#" ontologyIRI="http://example.org/o">
  <owl:Declaration><owl:Class IRI="#Person"/></owl:Declaration>
</owl:Ontology>"##;
    assert_eq!(detect(xml, "owx"), SchemaFormat::OwlXml);
    let (schema, _, fmt) = schema_from_text(xml, "owx").unwrap();
    assert_eq!(fmt, SchemaFormat::OwlXml);
    assert!(schema.entity_types.iter().any(|e| e.name == "Person"));
    schema.validate().unwrap();
}

#[test]
fn sql_fk_reference_is_case_insensitive_and_disambiguates_shared_columns() {
    let sql = r#"
CREATE TABLE COMPANY (id INT PRIMARY KEY, name TEXT NOT NULL);
CREATE TABLE person (id INT PRIMARY KEY, name TEXT, company_id INT NOT NULL REFERENCES company(id));
CREATE TABLE project (id INT PRIMARY KEY, title TEXT, company_id INT REFERENCES company(id));
"#;
    let (schema, _, fmt) = schema_from_text(sql, "sql").unwrap();
    assert_eq!(fmt, SchemaFormat::SqlDdl);
    schema.validate().unwrap();
    let targets: Vec<&str> = schema
        .relation_types
        .iter()
        .map(|r| r.target.as_str())
        .collect();
    assert_eq!(targets, ["COMPANY", "COMPANY"]);
    assert_eq!(schema.relation_types.len(), 2);
    assert_ne!(schema.relation_types[0].name, schema.relation_types[1].name);
}

#[test]
fn json_schema_two_defs_same_ref_property_validates() {
    let js = r##"{
      "$schema": "https://json-schema.org/draft/2020-12/schema",
      "$defs": {
        "Company": {"type": "object", "properties": {"name": {"type": "string"}}},
        "Person": {"type": "object", "required": ["company"], "properties": {"name": {"type": "string"}, "company": {"$ref": "#/$defs/Company"}}},
        "Project": {"type": "object", "properties": {"title": {"type": "string"}, "company": {"$ref": "#/$defs/Company"}}}
      }
    }"##;
    let (schema, _, fmt) = schema_from_text(js, "json").unwrap();
    assert_eq!(fmt, SchemaFormat::JsonSchema);
    schema.validate().unwrap();
    assert_eq!(schema.relation_types.len(), 2);
    assert_ne!(schema.relation_types[0].name, schema.relation_types[1].name);
}

#[test]
fn manchester_composite_has_key_keeps_all_keys() {
    let omn = r#"
Prefix: : <http://example.org/o#>
Class: Person
    HasKey: first_name, last_name
DataProperty: first_name
    Domain: Person
    Range: xsd:string
DataProperty: last_name
    Domain: Person
    Range: xsd:string
"#;
    let (schema, _, fmt) = schema_from_text(omn, "omn").unwrap();
    assert_eq!(fmt, SchemaFormat::Manchester);
    schema.validate().unwrap();
    let person = schema
        .entity_types
        .iter()
        .find(|e| e.name == "Person")
        .unwrap();
    assert_eq!(person.keys, ["first_name", "last_name"]);
}

#[test]
fn graphql_sdl_detects_parses_warns_and_loads_via_cli_and_api() {
    use ontology_engine::schema::ExtractionOptions;

    let raw = std::fs::read_to_string(path("company.graphql")).unwrap();
    assert_eq!(detect(&raw, ""), SchemaFormat::GraphqlSdl);
    assert_eq!(detect(&raw, "graphql"), SchemaFormat::GraphqlSdl);
    assert_eq!(detect(&raw, "gql"), SchemaFormat::GraphqlSdl);
    // Extension fallback when content is minimal (e.g. only comments/scalar).
    assert_eq!(detect("# placeholder", "graphql"), SchemaFormat::GraphqlSdl);
    assert_eq!(detect("# placeholder", "gql"), SchemaFormat::GraphqlSdl);

    let (schema, warnings, fmt) = schema_from_text(&raw, "graphql").unwrap();
    assert_eq!(fmt, SchemaFormat::GraphqlSdl);
    assert!(warnings.is_empty(), "unexpected warnings: {warnings:?}");
    schema.validate().unwrap();

    // Entities, descriptions, inheritance, enums, keys, unions.
    let party = schema
        .entity_types
        .iter()
        .find(|e| e.name == "Party")
        .unwrap();
    assert_eq!(
        party.description.as_deref(),
        Some("A person or organization that participates in business relationships.")
    );
    let person = schema
        .entity_types
        .iter()
        .find(|e| e.name == "Person")
        .unwrap();
    assert_eq!(person.subclass_of.as_deref(), Some("Party"));
    assert!(person.keys.contains(&"id".to_string()));
    assert!(person.keys.contains(&"email".to_string()));
    assert_eq!(person.properties["age"].prop_type, "integer");
    assert!(person.properties["email"].required);
    assert!(!person.properties["age"].required);
    assert!(schema
        .constraints
        .iter()
        .any(|c| c.kind == "unique" && c.target == "Person.email"));

    let company = schema
        .entity_types
        .iter()
        .find(|e| e.name == "Company")
        .unwrap();
    assert_eq!(company.subclass_of.as_deref(), Some("Party"));
    assert_eq!(
        company.properties["status"].enum_values,
        Some(vec!["active".to_string(), "closed".to_string()])
    );
    assert_eq!(company.properties["revenue"].prop_type, "number");
    assert_eq!(company.properties["public"].prop_type, "boolean");

    let city = schema
        .entity_types
        .iter()
        .find(|e| e.name == "City")
        .unwrap();
    assert_eq!(city.subclass_of.as_deref(), Some("Searchable"));
    let project = schema
        .entity_types
        .iter()
        .find(|e| e.name == "Project")
        .unwrap();
    assert_eq!(project.subclass_of.as_deref(), Some("Searchable"));
    assert_eq!(project.keys, ["code"]);

    // Relations and cardinalities + non-null relation_count constraint.
    let works_for = schema
        .relation_types
        .iter()
        .find(|r| r.name == "WORKS_FOR")
        .unwrap();
    assert_eq!(works_for.source, "Person");
    assert_eq!(works_for.target, "Company");
    assert_eq!(works_for.cardinality.as_deref(), Some("many_to_one"));
    assert!(schema.constraints.iter().any(|c| {
        c.kind == "relation_count"
            && c.target == "Person"
            && c.params["relation"] == "WORKS_FOR"
            && c.params["min"] == 1
    }));

    let projects = schema
        .relation_types
        .iter()
        .find(|r| r.name == "PROJECTS")
        .unwrap();
    assert_eq!(projects.source, "Person");
    assert_eq!(projects.target, "Project");
    assert_eq!(projects.cardinality.as_deref(), Some("many_to_many"));

    // Unsupported constructs report warnings instead of being silently dropped.
    let with_unsupported = r#"
scalar DateTime
input FilterInput { q: String }
directive @audit(level: String) on FIELD_DEFINITION | OBJECT
schema { query: Person }
extend type Person { extra: String }

interface BaseA { id: ID! }
interface BaseB { tag: String }

type Person implements BaseA & BaseB @audit(level: "high") {
  id: ID!
  createdAt: DateTime
  notes(limit: Int): String @audit(level: "low")
}

union Highlight = Person
"#;
    let (s2, w2, fmt2) = schema_from_text(with_unsupported, "").unwrap();
    assert_eq!(fmt2, SchemaFormat::GraphqlSdl);
    s2.validate().unwrap();
    let joined = w2.join("\n");
    for expected in [
        "scalar",
        "input",
        "directive definition",
        "schema",
        "extend",
        "multiple implements",
        "field arguments",
        "directive",
        "union member parent conflict",
    ] {
        assert!(
            joined.contains(expected),
            "expected warning containing `{expected}`, got:\n{joined}"
        );
    }

    // CLI `--schema` load works end-to-end.
    let (pg_out, _) = extract(&path("company.graphql"));
    let pg_entities = pg_out["schema"]["entity_types"].as_array().unwrap();
    assert!(pg_entities.iter().any(|e| e["name"] == "Person"));
    assert!(pg_entities.iter().any(|e| e["name"] == "Company"));

    // API `ontology_schema` text load works with warnings preserved.
    let opts = serde_json::json!({
        "schema_mode": "strict",
        "ontology_schema": with_unsupported
    });
    let parsed = ExtractionOptions::parse(&opts.to_string()).unwrap();
    assert!(parsed.ontology_schema.is_some());
    assert!(parsed.schema_warnings.iter().any(|w| w.contains("scalar")));
}

#[test]
fn meta_ontology_schema_and_concepts_json_load_via_cli_and_api() {
    use ontology_engine::schema::ExtractionOptions;

    let schema_json = serde_json::json!({
        "name": "meta_ontology_shared_schema",
        "version": "0.1.0",
        "description": "Shared concepts exported by meta-ontology-lean",
        "entity_types": [
            {
                "name": "SharedCustomer",
                "iri": "urn:meta-ontology:shared:SharedCustomer",
                "description": "Customer shared across sales and billing",
                "attributes": [
                    {"name": "key", "data_type": "string", "required": true, "is_key": true},
                    {"name": "tier", "data_type": "string", "required": false}
                ]
            }
        ],
        "relation_types": []
    });

    let concepts_json = serde_json::json!({
        "format": "meta-ontology-concepts/v1",
        "ontology_anything_schema": schema_json,
        "known_entities": {
            "format": "ontology-anything-known-entities",
            "version": "0.1.0",
            "count": 1,
            "entities": [
                {
                    "name": "k1",
                    "entity_type": "SharedCustomer",
                    "canonical_key": "k1",
                    "aliases": ["Customer", "Client"],
                    "sources": ["sales", "billing"]
                }
            ]
        }
    });

    // Direct schema_from_value + API options for both schema.json and concepts.json.
    for (label, doc) in [
        ("schema.json", &schema_json),
        ("concepts.json", &concepts_json),
    ] {
        let (schema, warnings, _) =
            ontology_engine::schema::load::schema_from_value(doc, false).unwrap();
        assert!(warnings.is_empty(), "{label}: {warnings:?}");
        schema.validate().unwrap();
        assert_eq!(schema.entity_types.len(), 1);
        let sc = &schema.entity_types[0];
        assert_eq!(sc.name, "SharedCustomer");
        assert_eq!(
            sc.iri.as_deref(),
            Some("urn:meta-ontology:shared:SharedCustomer")
        );
        assert_eq!(sc.keys, ["key"]);
        assert_eq!(sc.properties["key"].prop_type, "string");
        assert!(sc.properties["key"].required);
        assert_eq!(sc.properties["tier"].prop_type, "string");
        assert!(!sc.properties["tier"].required);

        let opts = serde_json::json!({
            "schema_mode": "strict",
            "ontology_schema": doc
        });
        let parsed = ExtractionOptions::parse(&opts.to_string())
            .unwrap_or_else(|e| panic!("{label} via API options: {e}"));
        let api_schema = parsed.ontology_schema.unwrap();
        assert_eq!(api_schema.entity_types[0].name, "SharedCustomer");
        assert_eq!(api_schema.entity_types[0].keys, ["key"]);
    }

    // CLI `--schema` with both schema.json and concepts.json files.
    let dir = tempfile::tempdir().unwrap();
    for (fname, doc) in [
        ("schema.json", &schema_json),
        ("concepts.json", &concepts_json),
    ] {
        let f = dir.path().join(fname);
        std::fs::write(&f, serde_json::to_string_pretty(doc).unwrap()).unwrap();
        let (out, _) = extract(&f);
        let ets = out["schema"]["entity_types"].as_array().unwrap();
        assert!(
            ets.iter().any(|e| e["name"] == "SharedCustomer"),
            "{fname} CLI schema output missing SharedCustomer: {out}"
        );
    }

    // Existing typo rejection in check_schema_keys still works.
    let typo = serde_json::json!({
        "entity_types": [{
            "name": "Company",
            "properties": {
                "status": {"type": "string", "enum_value": ["active"]}
            }
        }],
        "relation_types": [{"name": "R", "source": "Company", "target": "Company", "cardinalty": "many_to_one"}]
    });
    let err = ontology_engine::schema::load::schema_from_value(&typo, false).unwrap_err();
    assert!(
        err.contains("enum_value") && err.contains("cardinalty"),
        "{err}"
    );
}

#[test]
fn meta_ontology_relation_types_merge_via_lca_or_widen_with_warning() {
    use ontology_engine::schema::ExtractionOptions;

    // Case 1: duplicate relation_types with a common `subclass_of` ancestor (`SharedStaff`)
    // merge cleanly with no warnings and preserve metadata (`iri`, `description`, `cardinality`).
    let lca_schema_json = serde_json::json!({
        "name": "meta_ontology_shared_schema",
        "version": "0.1.0",
        "entity_types": [
            {
                "name": "SharedStaff",
                "iri": "urn:meta-ontology:shared:SharedStaff",
                "attributes": [{"name": "name", "data_type": "string", "required": true, "is_key": true}]
            },
            {
                "name": "Staff",
                "subclass_of": "SharedStaff",
                "attributes": [{"name": "name", "data_type": "string", "required": true}]
            },
            {
                "name": "Worker",
                "subclass_of": "SharedStaff",
                "attributes": [{"name": "name", "data_type": "string", "required": true}]
            },
            {
                "name": "Office",
                "attributes": [{"name": "name", "data_type": "string", "required": true}]
            }
        ],
        "relation_types": [
            {
                "name": "basedIn",
                "source": "Staff",
                "target": "Office",
                "description": "Office where staff member is based",
                "iri": "urn:meta-ontology:rel:basedIn"
            },
            {
                "name": "basedIn",
                "source": "Worker",
                "target": "Office",
                "cardinality": "many_to_one"
            },
            {
                "name": "basedIn",
                "source": "Staff",
                "target": "Office"
            }
        ]
    });

    let lca_concepts_json = serde_json::json!({
        "format": "meta-ontology-concepts/v1",
        "ontology_anything_schema": lca_schema_json,
        "known_entities": {
            "format": "ontology-anything-known-entities",
            "version": "0.1.0",
            "count": 0,
            "entities": []
        }
    });

    let dir = tempfile::tempdir().unwrap();
    for (label, doc) in [
        ("lca_schema.json", &lca_schema_json),
        ("lca_concepts.json", &lca_concepts_json),
    ] {
        let (schema, warnings, _) =
            ontology_engine::schema::load::schema_from_value(doc, false).unwrap();
        assert!(warnings.is_empty(), "{label}: {warnings:?}");
        schema.validate().unwrap();
        assert_eq!(schema.relation_types.len(), 1);
        let r = &schema.relation_types[0];
        assert_eq!(r.name, "basedIn");
        assert_eq!(r.source, "SharedStaff");
        assert_eq!(r.target, "Office");
        assert_eq!(
            r.description.as_deref(),
            Some("Office where staff member is based")
        );
        assert_eq!(r.iri.as_deref(), Some("urn:meta-ontology:rel:basedIn"));
        assert_eq!(r.cardinality.as_deref(), Some("many_to_one"));
        assert!(schema.relation_endpoints_match("basedIn", "Staff", "Office"));
        assert!(schema.relation_endpoints_match("basedIn", "Worker", "Office"));
        assert!(schema.relation_endpoints_match("basedIn", "SharedStaff", "Office"));

        // API ExtractionOptions::parse
        let opts = serde_json::json!({
            "schema_mode": "strict",
            "ontology_schema": doc
        });
        let parsed = ExtractionOptions::parse(&opts.to_string())
            .unwrap_or_else(|e| panic!("{label} API parse: {e}"));
        assert!(
            parsed.schema_warnings.is_empty(),
            "{label}: {:?}",
            parsed.schema_warnings
        );
        let api_schema = parsed.ontology_schema.unwrap();
        api_schema.validate().unwrap();
        assert_eq!(api_schema.relation_types.len(), 1);
        assert_eq!(api_schema.relation_types[0].source, "SharedStaff");

        // CLI --schema
        let f = dir.path().join(label);
        std::fs::write(&f, serde_json::to_string_pretty(doc).unwrap()).unwrap();
        let (out, stderr) = extract(&f);
        assert!(!stderr.contains("widened"), "{label}: {stderr}");
        let rts = out["schema"]["relation_types"].as_array().unwrap();
        assert_eq!(rts.len(), 1);
        assert_eq!(rts[0]["name"], "basedIn");
        assert_eq!(rts[0]["source"], "SharedStaff");
        assert_eq!(rts[0]["target"], "Office");
    }

    // Case 2: duplicate relation_types with no common `subclass_of` ancestor widen the
    // differing side to `*` and record a warning in both CLI and API paths.
    let widened_schema_json = serde_json::json!({
        "name": "meta_ontology_shared_schema",
        "version": "0.1.0",
        "entity_types": [
            {"name": "Staff", "attributes": [{"name": "name", "data_type": "string"}]},
            {"name": "Worker", "attributes": [{"name": "name", "data_type": "string"}]},
            {"name": "Office", "attributes": [{"name": "name", "data_type": "string"}]}
        ],
        "relation_types": [
            {"name": "basedIn", "source": "Staff", "target": "Office"},
            {"name": "basedIn", "source": "Worker", "target": "Office"}
        ]
    });

    let (schema, warnings, _) =
        ontology_engine::schema::load::schema_from_value(&widened_schema_json, false).unwrap();
    schema.validate().unwrap();
    assert_eq!(schema.relation_types.len(), 1);
    assert_eq!(schema.relation_types[0].source, "*");
    assert_eq!(schema.relation_types[0].target, "Office");
    assert!(schema.relation_endpoints_match("basedIn", "Staff", "Office"));
    assert!(schema.relation_endpoints_match("basedIn", "Worker", "Office"));
    assert!(
        warnings.iter().any(|w| w.contains("basedIn")
            && w.contains("widened source to '*'")
            && w.contains("[Staff, Worker]")),
        "expected widening warning, got {warnings:?}"
    );

    // API ExtractionOptions::parse propagates schema_warnings
    let parsed = ExtractionOptions::parse(
        &serde_json::json!({
            "schema_mode": "strict",
            "ontology_schema": widened_schema_json
        })
        .to_string(),
    )
    .unwrap();
    parsed.validate().unwrap();
    assert!(
        parsed
            .schema_warnings
            .iter()
            .any(|w| w.contains("basedIn") && w.contains("widened source to '*'")),
        "expected API schema_warnings, got {:?}",
        parsed.schema_warnings
    );

    // CLI --schema surfaces the warning on stderr and meta.warnings
    let widened_file = dir.path().join("widened_schema.json");
    std::fs::write(
        &widened_file,
        serde_json::to_string_pretty(&widened_schema_json).unwrap(),
    )
    .unwrap();
    let (out, stderr) = extract(&widened_file);
    assert!(
        stderr.contains("widened source to '*'"),
        "expected stderr warning, got: {stderr}"
    );
    let meta_warnings = out["meta"]["warnings"].to_string();
    assert!(
        meta_warnings.contains("widened source to '*'"),
        "expected meta.warnings entry, got: {meta_warnings}"
    );
    assert_eq!(out["schema"]["relation_types"][0]["source"], "*");
}

#[test]
fn mol68_export_oa_schema_loads_cleanly_and_warns_wildcard_source_in_aom() {
    use ontology_engine::schema::ExtractionOptions;

    // MOL-68 `exportOaSchema` output: already deduplicated relation_types where shared
    // parent concepts (`SharedWorker`) are used when available, and `*` otherwise.
    let mol68_schema = serde_json::json!({
        "name": "meta_ontology_shared_schema",
        "version": "0.1.0",
        "entity_types": [
            {
                "name": "SharedWorker",
                "iri": "urn:meta-ontology:shared:SharedWorker",
                "attributes": [{"name": "name", "data_type": "string", "required": true, "is_key": true}]
            },
            {
                "name": "Staff",
                "subclass_of": "SharedWorker",
                "attributes": [{"name": "name", "data_type": "string", "required": true}]
            },
            {
                "name": "Worker",
                "subclass_of": "SharedWorker",
                "attributes": [{"name": "name", "data_type": "string", "required": true}]
            },
            {
                "name": "Office",
                "attributes": [{"name": "name", "data_type": "string", "required": true}]
            },
            {
                "name": "Dept",
                "attributes": [{"name": "name", "data_type": "string", "required": true}]
            },
            {
                "name": "Project",
                "attributes": [{"name": "name", "data_type": "string", "required": true}]
            },
            {
                "name": "Building",
                "attributes": [{"name": "name", "data_type": "string", "required": true}]
            }
        ],
        "relation_types": [
            {"name": "basedIn", "source": "SharedWorker", "target": "Office"},
            {"name": "locatedIn", "source": "*", "target": "Building"}
        ]
    });

    // 1. Direct schema_from_value: no widening warnings, relation_endpoints_match works.
    let (schema, warnings, _) =
        ontology_engine::schema::load::schema_from_value(&mol68_schema, false).unwrap();
    assert!(
        warnings.is_empty(),
        "MOL-68 deduplicated schema should load with no warnings: {warnings:?}"
    );
    schema.validate().unwrap();
    assert!(schema.relation_endpoints_match("basedIn", "Staff", "Office"));
    assert!(schema.relation_endpoints_match("basedIn", "Worker", "Office"));
    assert!(schema.relation_endpoints_match("locatedIn", "Dept", "Building"));
    assert!(schema.relation_endpoints_match("locatedIn", "Project", "Building"));

    // 2. API ExtractionOptions::parse: no warnings.
    let parsed = ExtractionOptions::parse(
        &serde_json::json!({
            "schema_mode": "strict",
            "ontology_schema": mol68_schema
        })
        .to_string(),
    )
    .unwrap();
    assert!(
        parsed.schema_warnings.is_empty(),
        "unexpected API warnings: {:?}",
        parsed.schema_warnings
    );
    parsed.ontology_schema.as_ref().unwrap().validate().unwrap();

    // 3. CLI `--schema` with property_graph: no widening warning on stderr.
    let dir = tempfile::tempdir().unwrap();
    let schema_file = dir.path().join("mol68.json");
    std::fs::write(
        &schema_file,
        serde_json::to_string_pretty(&mol68_schema).unwrap(),
    )
    .unwrap();
    let (pg_out, pg_stderr) = extract(&schema_file);
    assert!(
        !pg_stderr.contains("widened"),
        "unexpected widening warning on stderr: {pg_stderr}"
    );
    let rts = pg_out["schema"]["relation_types"].as_array().unwrap();
    assert_eq!(rts.len(), 2);

    // 4. CLI `--schema` with `-f auto_ontology_mcp`: meta.warnings includes `locatedIn` wildcard source.
    let aom_cmd = Command::new(env!("CARGO_BIN_EXE_ontology-anything"))
        .current_dir(env!("CARGO_MANIFEST_DIR"))
        .env_remove("OPENROUTER_API_KEY")
        .env_remove("ONTOLOGY_CONFIG")
        .env_remove("ONTOLOGY_DEFAULT_STRATEGY")
        .env_remove("RUST_LOG")
        .args(["extract", "examples/team.csv", "--offline", "-m", "strict"])
        .args(["-f", "auto_ontology_mcp", "--schema"])
        .arg(&schema_file)
        .output()
        .unwrap();
    assert!(
        aom_cmd.status.success(),
        "{}",
        String::from_utf8_lossy(&aom_cmd.stderr)
    );
    let aom_out: Value = serde_json::from_slice(&aom_cmd.stdout).unwrap();
    let aom_warnings: Vec<&str> = aom_out["meta"]["warnings"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(Value::as_str)
        .collect();
    assert!(
        aom_warnings.iter().any(|w| {
            w.contains("wildcard-source relation types (1)")
                && w.contains("locatedIn * -> Building")
        }),
        "expected wildcard-source warning for locatedIn in auto_ontology_mcp output, got: {aom_warnings:#?}"
    );
}

/// MOL-80 `exportOaSchema`: top-level `constraints` with `different_from` (from `diffInd`),
/// `unique` (from a key rule, `Type.prop`) and `irreflexive` (an exported relation type).
/// `unique` and `irreflexive` carry no `params`.
fn mol80_schema(unique_target: &str) -> Value {
    serde_json::json!({
        "name": "meta_ontology_shared_schema",
        "version": "0.1.0",
        "description": "Verified shared schema exported by meta-ontology for Ontology Anything (--schema).",
        "entity_types": [{
            "name": "Person",
            "iri": "urn:meta-ontology:t:Person",
            "description": "Entity type from people.",
            "attributes": [{"name": "name", "data_type": "string", "required": true, "is_key": true}]
        }],
        "relation_types": [{"name": "knows", "source": "Person", "target": "Person"}],
        "constraints": [
            {"kind": "different_from", "target": "Person", "params": {"members": ["Alex Chen", "Chen"]}},
            {"kind": "unique", "target": unique_target},
            {"kind": "irreflexive", "target": "knows"}
        ]
    })
}

/// `extract <csv> --schema <schema> --offline -m strict -f property_graph`: output and stderr.
fn extract_people(dir: &Path, schema: &Path) -> (Value, String) {
    let csv = dir.join("people.csv");
    std::fs::write(&csv, "name\nAlex Chen\nChen\n").unwrap();
    let out = Command::new(env!("CARGO_BIN_EXE_ontology-anything"))
        .current_dir(env!("CARGO_MANIFEST_DIR"))
        .env_remove("OPENROUTER_API_KEY")
        .env_remove("ONTOLOGY_CONFIG")
        .env_remove("ONTOLOGY_DEFAULT_STRATEGY")
        .env_remove("RUST_LOG")
        .arg("extract")
        .arg(&csv)
        .args([
            "--offline",
            "-m",
            "strict",
            "-f",
            "property_graph",
            "--schema",
        ])
        .arg(schema)
        .output()
        .unwrap();
    let stderr = String::from_utf8_lossy(&out.stderr).to_string();
    assert!(out.status.success(), "{}: {stderr}", schema.display());
    (serde_json::from_slice(&out.stdout).unwrap(), stderr)
}

/// Reads `schema` through `schema_from_value`, `ExtractionOptions::parse` and CLI `--schema`,
/// asserts none of them warns, and returns the CLI's `property_graph` output.
fn load_three_ways_without_warnings(schema: &Value, dir: &Path, file: &str) -> Value {
    use ontology_engine::schema::ExtractionOptions;

    let (loaded, warnings, _) =
        ontology_engine::schema::load::schema_from_value(schema, false).unwrap();
    assert!(
        warnings.is_empty(),
        "schema_from_value warned: {warnings:?}"
    );
    loaded.validate().unwrap();
    assert_eq!(loaded.constraints.len(), 3, "{:?}", loaded.constraints);

    let parsed = ExtractionOptions::parse(
        &serde_json::json!({"schema_mode": "strict", "ontology_schema": schema}).to_string(),
    )
    .unwrap();
    assert!(
        parsed.schema_warnings.is_empty(),
        "ExtractionOptions::parse warned: {:?}",
        parsed.schema_warnings
    );
    let api = parsed.ontology_schema.as_ref().unwrap();
    api.validate().unwrap();
    assert_eq!(api.constraints.len(), 3, "{:?}", api.constraints);

    let path = dir.join(file);
    std::fs::write(&path, serde_json::to_string_pretty(schema).unwrap()).unwrap();
    let (out, stderr) = extract_people(dir, &path);
    assert!(
        stderr.trim().is_empty(),
        "CLI --schema printed warnings: {stderr}"
    );
    assert!(
        out["meta"]["warnings"]
            .as_array()
            .is_none_or(|w| w.is_empty()),
        "meta.warnings: {}",
        out["meta"]["warnings"]
    );
    out
}

/// Each input constraint appears in `schema.constraints` with the same kind, target and
/// params (an absent `params` is written as `null`).
fn assert_constraints_kept(input: &Value, out: &Value) {
    let got = out["schema"]["constraints"]
        .as_array()
        .expect("constraints");
    let want = input["constraints"].as_array().unwrap();
    assert_eq!(got.len(), want.len(), "{got:#?}");
    for w in want {
        assert!(
            got.iter().any(|g| g["kind"] == w["kind"]
                && g["target"] == w["target"]
                && g.get("params").unwrap_or(&Value::Null)
                    == w.get("params").unwrap_or(&Value::Null)),
            "constraint {w} is missing or changed in {got:#?}"
        );
    }
}

fn person_names(out: &Value) -> Vec<&str> {
    let mut names: Vec<&str> = out["entities"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|e| e["type"] == "Person")
        .filter_map(|e| e["properties"]["name"].as_str())
        .collect();
    names.sort_unstable();
    names
}

#[test]
fn mol80_export_constraints_load_cleanly_and_round_trip() {
    let dir = tempfile::tempdir().unwrap();
    let schema = mol80_schema("Person.name");
    let out = load_three_ways_without_warnings(&schema, dir.path(), "mol80.json");
    assert_constraints_kept(&schema, &out);
    // `different_from` keeps the two names apart although `chen` is inside `alex chen`.
    assert_eq!(person_names(&out), ["Alex Chen", "Chen"], "{out}");

    // The output's `schema` goes back in through `--schema` with the rules intact.
    let again = dir.path().join("round_trip.json");
    std::fs::write(&again, serde_json::to_string(&out["schema"]).unwrap()).unwrap();
    let (rt, stderr) = extract_people(dir.path(), &again);
    assert!(stderr.trim().is_empty(), "round trip warned: {stderr}");
    assert_eq!(rt["schema"]["constraints"], out["schema"]["constraints"]);
    assert_eq!(person_names(&rt), ["Alex Chen", "Chen"], "{rt}");
}

/// MOL writes `unique` from a key rule even when the key column it exported as an
/// attribute has another name (`key`), so `unique` can name a property the entity type does
/// not declare. The rule is kept as written, with no warning, through load and round trip.
#[test]
fn mol80_unique_on_an_undeclared_property_is_kept_without_warning() {
    let dir = tempfile::tempdir().unwrap();
    let schema = mol80_schema("Person.email");
    let out = load_three_ways_without_warnings(&schema, dir.path(), "mol80_email.json");
    assert_constraints_kept(&schema, &out);
    let props = out["schema"]["entity_types"][0]["properties"]
        .as_object()
        .unwrap();
    assert!(
        !props.contains_key("email"),
        "email was invented: {props:?}"
    );
    assert_eq!(person_names(&out), ["Alex Chen", "Chen"], "{out}");

    let again = dir.path().join("round_trip_email.json");
    std::fs::write(&again, serde_json::to_string(&out["schema"]).unwrap()).unwrap();
    let (rt, stderr) = extract_people(dir.path(), &again);
    assert!(stderr.trim().is_empty(), "round trip warned: {stderr}");
    assert_constraints_kept(&schema, &rt);
}

#[test]
fn sql_ddl_parallel_prefix_families_and_cross_family_fk_warnings_surface() {
    use ontology_engine::schema::ExtractionOptions;

    let sql = r#"
CREATE TABLE v1_customers (id INT PRIMARY KEY, name TEXT NOT NULL, email TEXT);
CREATE TABLE v1_orders (id INT PRIMARY KEY, customer_id INT REFERENCES v1_customers(id), total NUMERIC(10,2));
CREATE TABLE v1_items (id INT PRIMARY KEY, order_id INT REFERENCES v1_orders(id), sku TEXT);

CREATE TABLE v2_customers (id INT PRIMARY KEY, name TEXT NOT NULL, email TEXT);
CREATE TABLE v2_orders (id INT PRIMARY KEY, customer_id INT REFERENCES v1_customers(id), total NUMERIC(10,2));
CREATE TABLE v2_items (id INT PRIMARY KEY, order_id INT REFERENCES v2_orders(id), sku TEXT);

CREATE TABLE orders_hist (id INT PRIMARY KEY, customer_id INT, total NUMERIC(10,2));
CREATE TABLE orders_history (id INT PRIMARY KEY, customer_id INT, total NUMERIC(10,2));
"#;

    let (schema, warnings, fmt) = schema_from_text(sql, "sql").unwrap();
    assert_eq!(fmt, SchemaFormat::SqlDdl);
    schema.validate().unwrap();
    assert!(
        warnings
            .iter()
            .any(|w| w.contains("SQL DDL schema: parallel prefix families detected (v1, v2")),
        "expected parallel prefix families warning, got: {warnings:#?}"
    );
    assert!(
        warnings.iter().any(|w| {
            w.contains("SQL DDL schema: cross-family foreign key")
                && w.contains("v2_orders.customer_id -> v1_customers")
        }),
        "expected cross-family foreign key warning, got: {warnings:#?}"
    );
    assert!(
        !warnings
            .iter()
            .any(|w| w.contains("orders_hist") || w.contains("orders_history")),
        "history tables must not appear in family warnings: {warnings:#?}"
    );

    // API ExtractionOptions::parse surfaces the warnings.
    let parsed = ExtractionOptions::parse(
        &serde_json::json!({
            "schema_mode": "strict",
            "ontology_schema": sql
        })
        .to_string(),
    )
    .unwrap();
    assert!(parsed
        .schema_warnings
        .iter()
        .any(|w| w.contains("parallel prefix families detected")));
    assert!(parsed
        .schema_warnings
        .iter()
        .any(|w| w.contains("cross-family foreign key")));

    // CLI `--schema` surfaces the warnings on stderr and meta.warnings.
    let dir = tempfile::tempdir().unwrap();
    let sql_file = dir.path().join("families.sql");
    std::fs::write(&sql_file, sql).unwrap();
    let (out, stderr) = extract(&sql_file);
    assert!(
        stderr.contains("parallel prefix families detected")
            && stderr.contains("cross-family foreign key"),
        "expected warnings on stderr, got: {stderr}"
    );
    let meta_warnings = out["meta"]["warnings"].to_string();
    assert!(
        meta_warnings.contains("parallel prefix families detected")
            && meta_warnings.contains("cross-family foreign key"),
        "expected warnings in meta.warnings, got: {meta_warnings}"
    );
}

/// `kinship.*`: one Person class and six object properties stating, in six formats, a
/// two-step chain (`hasParent ∘ hasBrother ⊑ hasUncle`), a three-step chain
/// (`hasParent ∘ hasParent ∘ hasBrother ⊑ hasGreatUncle`), two disjoint properties
/// (`hasParent` / `hasChild`), three pairwise disjoint properties (`hasSpouse`,
/// `hasParent`, `hasBrother`) and one asymmetric property (`hasParent`).
const KINSHIP: &[(&str, SchemaFormat)] = &[
    ("kinship.ttl", SchemaFormat::Turtle),
    ("kinship.owl", SchemaFormat::RdfXml),
    ("kinship.jsonld", SchemaFormat::JsonLd),
    ("kinship.owx", SchemaFormat::OwlXml),
    ("kinship.ofn", SchemaFormat::OwlFunctional),
    ("kinship.omn", SchemaFormat::Manchester),
];

/// Relation types with their ends and sorted `disjoint_with`, and every constraint, in
/// a stable order.
fn relation_rules(s: &OntologySchema) -> Value {
    let mut rts: Vec<Value> = s
        .relation_types
        .iter()
        .map(|r| {
            let mut d = r.disjoint_with.clone();
            d.sort();
            serde_json::json!([r.name, r.source, r.target, d])
        })
        .collect();
    rts.sort_by_key(|v| v.to_string());
    let mut cs: Vec<Value> = s
        .constraints
        .iter()
        .map(|c| serde_json::json!([c.kind, c.target, c.params]))
        .collect();
    cs.sort_by_key(|v| v.to_string());
    serde_json::json!({ "relation_types": rts, "constraints": cs })
}

fn kinship_reference() -> OntologySchema {
    let (s, w) = load_schema_with_warnings(&path("kinship.ttl")).unwrap();
    assert!(w.is_empty(), "kinship.ttl warnings: {w:?}");
    s
}

#[test]
fn property_chains_disjoint_and_asymmetric_properties_read_alike_in_six_formats() {
    let reference = kinship_reference();
    reference.validate().unwrap();
    let rel = |n: &str| {
        reference
            .relation_types
            .iter()
            .find(|r| r.name == n)
            .unwrap_or_else(|| panic!("no {n}"))
    };
    let sorted = |v: &[String]| {
        let mut v = v.to_vec();
        v.sort();
        v
    };
    assert_eq!(
        sorted(&rel("HAS_PARENT").disjoint_with),
        ["HAS_BROTHER", "HAS_CHILD", "HAS_SPOUSE"]
    );
    assert_eq!(
        sorted(&rel("HAS_SPOUSE").disjoint_with),
        ["HAS_BROTHER", "HAS_PARENT"]
    );
    assert_eq!(
        sorted(&rel("HAS_BROTHER").disjoint_with),
        ["HAS_PARENT", "HAS_SPOUSE"]
    );
    assert!(reference.are_relations_disjoint("HAS_CHILD", "HAS_PARENT"));
    assert!(!reference.are_relations_disjoint("HAS_CHILD", "HAS_SPOUSE"));
    let want_constraints = serde_json::json!([
        ["asymmetric", "HAS_PARENT", null],
        ["property_chain", "HAS_GREAT_UNCLE", {"chain": ["HAS_PARENT", "HAS_PARENT", "HAS_BROTHER"]}],
        ["property_chain", "HAS_UNCLE", {"chain": ["HAS_PARENT", "HAS_BROTHER"]}]
    ]);
    let want = relation_rules(&reference);
    assert_eq!(want["constraints"], want_constraints);

    for (name, format) in KINSHIP {
        let raw = std::fs::read_to_string(path(name)).unwrap();
        let ext = name.rsplit('.').next().unwrap();
        assert_eq!(detect(&raw, ext), *format, "{name} detected as");
        let (schema, w) =
            load_schema_with_warnings(&path(name)).unwrap_or_else(|e| panic!("{name}: {e}"));
        assert!(w.is_empty(), "{name} warnings: {w:?}");
        schema.validate().unwrap_or_else(|e| panic!("{name}: {e}"));
        assert_eq!(
            relation_rules(&schema),
            want,
            "{name} differs from kinship.ttl:\n{}",
            serde_json::to_string_pretty(&relation_rules(&schema)).unwrap()
        );
        assert_eq!(shape(&schema), shape(&reference), "{name}");
    }
}

#[test]
fn chain_and_disjoint_rules_on_undeclared_or_data_properties_are_warned_not_dropped() {
    let cases: &[(&str, &str, &[&str])] = &[
        (
            "bad.ttl",
            r#"@prefix : <http://example.org/kin#> .
@prefix owl: <http://www.w3.org/2002/07/owl#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
@prefix xsd: <http://www.w3.org/2001/XMLSchema#> .
:Person a owl:Class .
:hasParent a owl:ObjectProperty ; rdfs:domain :Person ; rdfs:range :Person ;
    owl:propertyDisjointWith :hasGhost .
:hasUncle a owl:ObjectProperty ; rdfs:domain :Person ; rdfs:range :Person ;
    owl:propertyChainAxiom ( :hasParent :hasGhost ) .
:age a owl:DatatypeProperty ; rdfs:domain :Person ; rdfs:range xsd:integer ;
    owl:propertyDisjointWith :height .
:height a owl:DatatypeProperty ; rdfs:domain :Person ; rdfs:range xsd:integer .
[] a owl:AllDisjointProperties ; owl:members ( :hasParent :hasUncle :age ) .
"#,
            &[
                "owl:propertyChainAxiom not read (1): hasUncle propertyChainAxiom ( hasParent http://example.org/kin#hasGhost )",
                "owl:propertyDisjointWith not read (2)",
                "owl:AllDisjointProperties not read (1)",
            ],
        ),
        (
            "bad.ofn",
            r#"Prefix(:=<http://example.org/kin#>)
Prefix(xsd:=<http://www.w3.org/2001/XMLSchema#>)
Ontology(<http://example.org/kin>
    Declaration(Class(:Person))
    Declaration(ObjectProperty(:hasParent))
    Declaration(ObjectProperty(:hasUncle))
    Declaration(DataProperty(:age))
    Declaration(DataProperty(:height))
    Declaration(DataProperty(:weight))
    ObjectPropertyDomain(:hasParent :Person)
    ObjectPropertyDomain(:hasUncle :Person)
    DataPropertyDomain(:age :Person)
    DataPropertyDomain(:height :Person)
    DataPropertyDomain(:weight :Person)
    SubObjectPropertyOf(ObjectPropertyChain(:hasParent :hasGhost) :hasUncle)
    DisjointDataProperties(:age :height)
    DisjointDataProperties(:age :height :weight)
)
"#,
            &[
                "owl:propertyChainAxiom not read (1)",
                "owl:propertyDisjointWith not read (1): age propertyDisjointWith height",
                "owl:AllDisjointProperties not read (1)",
            ],
        ),
        (
            "bad.omn",
            r#"Prefix: : <http://example.org/kin#>
Ontology: <http://example.org/kin>
Class: Person
DataProperty: age
    Domain: Person
DataProperty: height
    Domain: Person
ObjectProperty: hasParent
    Domain: Person
ObjectProperty: hasUncle
    Domain: Person
    SubPropertyChain: hasParent o hasGhost
DisjointProperties: age, height, hasParent
"#,
            &[
                "owl:propertyChainAxiom not read (1)",
                "owl:AllDisjointProperties not read (1)",
            ],
        ),
    ];
    let dir = tempfile::tempdir().unwrap();
    for (file, text, want) in cases {
        let p = dir.path().join(file);
        std::fs::write(&p, text).unwrap();
        let (schema, w) = load_schema_with_warnings(&p).unwrap_or_else(|e| panic!("{file}: {e}"));
        for needle in *want {
            assert!(
                w.iter().any(|x| x.contains(needle)),
                "{file}: no warning with {needle:?} in {w:#?}"
            );
        }
        assert!(
            schema.constraints.is_empty(),
            "{file}: {:?}",
            schema.constraints
        );
        assert!(
            schema
                .relation_types
                .iter()
                .all(|r| r.disjoint_with.is_empty()),
            "{file}: {:?}",
            schema.relation_types
        );
        schema.validate().unwrap_or_else(|e| panic!("{file}: {e}"));
    }
}

/// Meta Ontology Lean writes `derived_from` (tool, report SHA-256, every source file's
/// SHA-256) beside `ontology_anything_schema`. It reads without a warning and reaches
/// `meta.schema_derived_from` of the result; a schema without it adds no such key.
#[test]
fn schema_derived_from_reaches_meta_only_when_the_schema_has_it() {
    use ontology_engine::schema::load::{schema_from_value, schema_lineage};
    use ontology_engine::schema::ExtractionOptions;

    let fixture = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/meta_ontology/derived_from/concepts.json");
    let concepts: Value =
        serde_json::from_str(&std::fs::read_to_string(&fixture).unwrap()).unwrap();
    let want = serde_json::json!({"tool": "meta-ontology 0.1.0", "sources": 2});

    let (schema, warnings, _) = schema_from_value(&concepts, false).unwrap();
    assert!(warnings.is_empty(), "{warnings:?}");
    assert_eq!(schema.entity_types[0].name, "SharedCustomer");
    let lineage = schema_lineage(&concepts).unwrap();
    assert_eq!(serde_json::to_value(&lineage).unwrap(), want);
    let (_, warnings) = load_schema_with_warnings(&fixture).unwrap();
    assert!(warnings.is_empty(), "{warnings:?}");

    // A report named as the source gives its SHA-256.
    let mut from_report = concepts.clone();
    from_report["derived_from"]["from"] =
        serde_json::json!({"file": "report.json", "sha256": "ab12"});
    assert_eq!(
        schema_lineage(&from_report)
            .unwrap()
            .report_sha256
            .as_deref(),
        Some("ab12")
    );

    // API options carry it too.
    let opts = serde_json::json!({"schema_mode": "strict", "ontology_schema": concepts});
    let parsed = ExtractionOptions::parse(&opts.to_string()).unwrap();
    assert_eq!(parsed.schema_derived_from, Some(lineage.clone()));
    assert!(
        parsed.schema_warnings.is_empty(),
        "{:?}",
        parsed.schema_warnings
    );

    // CLI property_graph output: meta.schema_derived_from, no warning.
    let (out, stderr) = extract(&fixture);
    assert_eq!(out["meta"]["schema_derived_from"], want, "{}", out["meta"]);
    assert!(
        !stderr
            .lines()
            .any(|l| l.starts_with("warning:") && l.contains("derived_from")),
        "{stderr}"
    );
    assert!(
        !out["meta"]["warnings"].to_string().contains("derived_from"),
        "{}",
        out["meta"]
    );

    // The auto_ontology_mcp output's meta says the same.
    let aom = Command::new(env!("CARGO_BIN_EXE_ontology-anything"))
        .current_dir(env!("CARGO_MANIFEST_DIR"))
        .env_remove("OPENROUTER_API_KEY")
        .env_remove("ONTOLOGY_CONFIG")
        .env_remove("ONTOLOGY_DEFAULT_STRATEGY")
        .env_remove("RUST_LOG")
        .args(["extract", "examples/team.csv", "--offline", "-m", "strict"])
        .args(["-f", "auto_ontology_mcp", "--schema"])
        .arg(&fixture)
        .output()
        .unwrap();
    assert!(
        aom.status.success(),
        "{}",
        String::from_utf8_lossy(&aom.stderr)
    );
    let aom: Value = serde_json::from_slice(&aom.stdout).unwrap();
    assert_eq!(aom["meta"]["schema_derived_from"], want, "{}", aom["meta"]);

    // Without derived_from: no key at all.
    let dir = tempfile::tempdir().unwrap();
    let plain = dir.path().join("schema.json");
    std::fs::write(&plain, concepts["ontology_anything_schema"].to_string()).unwrap();
    assert!(schema_lineage(&concepts["ontology_anything_schema"]).is_none());
    let (out, _) = extract(&plain);
    assert!(
        out["meta"].get("schema_derived_from").is_none(),
        "{}",
        out["meta"]
    );
    let opts = serde_json::json!({"ontology_schema": concepts["ontology_anything_schema"]});
    assert!(ExtractionOptions::parse(&opts.to_string())
        .unwrap()
        .schema_derived_from
        .is_none());
}

const NOT_EXPORTED: &str = "tests/fixtures/meta_ontology/not_exported/concepts.json";
const MOL_CARRIABLE: &str = "tests/fixtures/meta_ontology/not_exported/carriable.json";

fn fixture_value(rel: &str) -> (PathBuf, Value) {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join(rel);
    let v = serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
    (path, v)
}

/// Meta Ontology Lean's `not_exported` block (MOL-121): one warning per left-out rule
/// kind with its count, naming the key when this schema has one, and one per non-empty
/// name list. The expected values are the fixture's literals.
#[test]
fn not_exported_block_becomes_one_warning_per_kind_and_list() {
    use ontology_engine::schema::load::{schema_from_value, schema_not_exported};
    use ontology_engine::schema::ExtractionOptions;

    let (path, concepts) = fixture_value(NOT_EXPORTED);
    let (_, warnings) = load_schema_with_warnings(&path).unwrap();
    let want = [
        "meta-ontology schema: 2 `disj` rules not exported; an Ontology Anything schema can hold them as entity_types[].disjoint_with, the export left them out",
        "meta-ontology schema: 2 `maxCard` rules not exported; an Ontology Anything schema can hold them as constraints[] kind relation_count params.max, the export left them out",
        "meta-ontology schema: 5 `sub` rules not exported; an Ontology Anything schema can hold them as entity_types[].subclass_of, the export left them out",
        "meta-ontology schema: 2 properties with rules but no relation type not exported (without_relation_type): Team.title, Worker.name",
        "meta-ontology schema: 2 properties with only a domain or only a range not exported (domain_or_range_only): api:Team.title, api:Worker.name",
    ];
    assert_eq!(warnings, want, "{warnings:#?}");

    // Every count and name in the block is in a warning.
    let block = &concepts["not_exported"];
    for (kind, n) in block["not_carried"].as_object().unwrap() {
        let line = format!("{n} `{kind}` rules not exported");
        assert!(warnings.iter().any(|w| w.contains(&line)), "{line}");
    }
    for list in ["without_relation_type", "domain_or_range_only"] {
        for name in block[list].as_array().unwrap() {
            assert!(
                warnings.iter().any(|w| w.contains(name.as_str().unwrap())),
                "{name}"
            );
        }
    }
    assert!(!warnings.iter().any(|w| w.contains("written_as_any")));

    // The block is kept as written, for `meta.schema_not_exported`.
    assert_eq!(schema_not_exported(&concepts).as_ref(), Some(block));
    let (_, w, _) = schema_from_value(&concepts, false).unwrap();
    assert_eq!(w, want);

    // API options read the same block and warnings, as an object or as text.
    for schema in [concepts.clone(), Value::String(concepts.to_string())] {
        let opts = serde_json::json!({"schema_mode": "strict", "ontology_schema": schema});
        let parsed = ExtractionOptions::parse(&opts.to_string()).unwrap();
        assert_eq!(parsed.schema_not_exported.as_ref(), Some(block));
        for w in want {
            assert!(parsed.schema_warnings.iter().any(|x| x == w), "{w}");
        }
    }
}

/// No block, an empty one, or one that states no loss: no warning, no
/// `schema_not_exported`, and the same schema as before. Unknown keys are ignored.
#[test]
fn not_exported_absent_or_empty_adds_nothing() {
    use ontology_engine::schema::load::{schema_from_value, schema_not_exported};
    use ontology_engine::schema::ExtractionOptions;

    let (_, concepts) = fixture_value(NOT_EXPORTED);
    let (with_block, _, _) = schema_from_value(&concepts, false).unwrap();
    let mut variants = Vec::new();
    let mut absent = concepts.clone();
    absent.as_object_mut().unwrap().remove("not_exported");
    variants.push(absent);
    for block in [
        serde_json::json!({}),
        serde_json::json!({"carries": concepts["not_exported"]["carries"], "not_carried": {}, "written_as_any": [], "without_relation_type": [], "domain_or_range_only": []}),
        serde_json::json!({"not_carried": {"sub": 0, "disj": 0}}),
        serde_json::json!({"future_key": ["x"]}),
        serde_json::json!("not an object"),
    ] {
        let mut v = concepts.clone();
        v["not_exported"] = block;
        variants.push(v);
    }
    for v in variants {
        let (schema, warnings, _) = schema_from_value(&v, false).unwrap();
        assert!(warnings.is_empty(), "{}: {warnings:?}", v["not_exported"]);
        assert_eq!(schema, with_block);
        assert!(schema_not_exported(&v).is_none(), "{}", v["not_exported"]);
        let opts = serde_json::json!({"ontology_schema": v});
        let parsed = ExtractionOptions::parse(&opts.to_string()).unwrap();
        assert!(parsed.schema_not_exported.is_none());
        assert!(
            parsed.schema_warnings.is_empty(),
            "{:?}",
            parsed.schema_warnings
        );
    }

    // Unknown keys next to a stated loss: only the known parts are read.
    let mut v = concepts.clone();
    v["not_exported"]["future_key"] = serde_json::json!(7);
    let (_, warnings, _) = schema_from_value(&v, false).unwrap();
    assert_eq!(warnings.len(), 5, "{warnings:#?}");
    assert!(!warnings.iter().any(|w| w.contains("future_key")));
}

/// A long name list shows the first five names and how many are left; a rule kind with
/// no key here says so.
#[test]
fn not_exported_long_lists_show_five_names_and_the_rest() {
    use ontology_engine::schema::load::schema_from_value;

    let (_, mut concepts) = fixture_value(NOT_EXPORTED);
    let names: Vec<String> = (1..=8).map(|i| format!("REL_{i}")).collect();
    concepts["not_exported"]["written_as_any"] = serde_json::json!(names);
    concepts["not_exported"]["not_carried"]["isA"] = serde_json::json!(555);
    let (_, warnings, _) = schema_from_value(&concepts, false).unwrap();
    assert!(
        warnings.iter().any(|w| w
            == "meta-ontology schema: 8 relation types written with `*` ends not exported (written_as_any): REL_1, REL_2, REL_3, REL_4, REL_5 and 3 more"),
        "{warnings:#?}"
    );
    assert!(
        warnings.iter().any(|w| w
            == "meta-ontology schema: 555 `isA` rules not exported; an Ontology Anything schema has no place for them"),
        "{warnings:#?}"
    );
}

/// The rule kinds MOL lists under `not_carried` that an OA schema has a key for
/// (`sub`, `disj`, `subProp`, `func` / `maxCard`, `minCard`, `enum`), written in MOL's
/// export shape: each loads with no warning and the validator enforces it.
#[test]
fn mol_carriable_rules_load_without_warning_and_are_enforced() {
    use ontology_engine::ir::{Entity, Relation};
    use ontology_engine::pipeline::validator::validate_graph;
    use ontology_engine::schema::load::MOL_CARRIABLE as KEYS;
    use ontology_engine::schema::SchemaMode;

    let (path, _) = fixture_value(MOL_CARRIABLE);
    let (schema, warnings) = load_schema_with_warnings(&path).unwrap();
    assert!(warnings.is_empty(), "{warnings:#?}");

    let et = |n: &str| schema.entity_types.iter().find(|e| e.name == n).unwrap();
    let rt = |n: &str| schema.relation_types.iter().find(|r| r.name == n).unwrap();
    assert_eq!(et("Person").subclass_of.as_deref(), Some("Agent"));
    assert_eq!(et("Person").disjoint_with, ["Organization"]);
    assert_eq!(rt("HAS_MOTHER").subclass_of.as_deref(), Some("HAS_PARENT"));
    assert_eq!(rt("HAS_FATHER").subclass_of.as_deref(), Some("HAS_PARENT"));
    assert_eq!(rt("HAS_PARENT").cardinality.as_deref(), Some("many_to_one"));
    assert_eq!(
        et("Person").properties["status"].enum_values.as_deref(),
        Some(&["active".to_string(), "retired".to_string()][..])
    );
    let rc = schema
        .constraints
        .iter()
        .find(|c| c.kind == "relation_count")
        .unwrap();
    assert_eq!(
        (rc.target.as_str(), &rc.params["min"]),
        ("Person", &serde_json::json!(1))
    );

    // The kinds the fixture shows are the ones the loader names as carriable.
    for kind in [
        "sub", "disj", "subProp", "func", "maxCard", "minCard", "enum",
    ] {
        assert!(KEYS.iter().any(|(k, _)| *k == kind), "{kind}");
    }

    let ent = |id: &str, ty: &str, props: Value| -> Entity {
        serde_json::from_value(serde_json::json!({"id": id, "type": ty, "properties": props}))
            .unwrap()
    };
    let rel = |id: &str, ty: &str, s: &str, t: &str| -> Relation {
        serde_json::from_value(
            serde_json::json!({"id": id, "type": ty, "source_id": s, "target_id": t}),
        )
        .unwrap()
    };
    let codes = |es: &[Entity], rs: &[Relation]| -> Vec<String> {
        let mut v: Vec<String> = validate_graph(&schema, SchemaMode::Strict, es, rs)
            .into_iter()
            .map(|v| v.code)
            .collect();
        v.sort();
        v
    };
    let ents = vec![
        ent(
            "c",
            "Person",
            serde_json::json!({"name": "Child", "status": "active"}),
        ),
        ent("m", "Person", serde_json::json!({"name": "Mona"})),
        ent("f", "Person", serde_json::json!({"name": "Fred"})),
        ent("o", "Organization", serde_json::json!({"name": "Guild"})),
    ];
    let member = |p: &str, i: usize| rel(&format!("mem{i}"), "MEMBER_OF", p, "o");
    let fine: Vec<Relation> = ["c", "m", "f"]
        .iter()
        .enumerate()
        .map(|(i, p)| member(p, i))
        .chain([rel("r1", "HAS_MOTHER", "c", "m")])
        .collect();
    assert!(codes(&ents, &fine).is_empty(), "{:?}", codes(&ents, &fine));

    // disj: a Person and an Organization with the same name.
    let mut clash = ents.clone();
    clash.push(ent(
        "o2",
        "Organization",
        serde_json::json!({"name": "Mona"}),
    ));
    assert_eq!(codes(&clash, &fine), ["DISJOINT_TYPE_CONFLICT"]);

    // subProp + func: a mother and a father are two HAS_PARENT targets.
    let mut two_parents = fine.clone();
    two_parents.push(rel("r2", "HAS_FATHER", "c", "f"));
    assert_eq!(codes(&ents, &two_parents), ["CARDINALITY_VIOLATION"]);

    // minCard: a Person in no organization.
    let no_member: Vec<Relation> = fine.iter().filter(|r| r.id != "mem0").cloned().collect();
    assert_eq!(codes(&ents, &no_member), ["CONSTRAINT_RELATION_COUNT"]);

    // enum: a status outside the list.
    let mut bad_status = ents.clone();
    bad_status[0] = ent(
        "c",
        "Person",
        serde_json::json!({"name": "Child", "status": "gone"}),
    );
    assert_eq!(codes(&bad_status, &fine), ["ENUM_VIOLATION"]);
}

/// JSON Schema length, exclusive bounds and `format: email` bind on a strict offline read.
#[test]
fn json_schema_facets_bind_offline() {
    let dir = tempfile::tempdir().unwrap();
    let schema = dir.path().join("person.schema.json");
    let csv = dir.path().join("people.csv");
    std::fs::write(
        &schema,
        r#"{
  "$schema": "https://json-schema.org/draft/2020-12/schema",
  "title": "Person",
  "type": "object",
  "x-key": "id",
  "properties": {
    "id": {"type": "string"},
    "name": {"type": "string", "minLength": 1, "maxLength": 40},
    "age": {"type": "integer", "exclusiveMinimum": 0, "maximum": 120},
    "email": {"type": "string", "format": "email"}
  }
}
"#,
    )
    .unwrap();
    std::fs::write(
        &csv,
        "id,name,age,email\np1,,0,not-an-email\np2,Ada,36,ada@example.com\n",
    )
    .unwrap();

    let out = Command::new(env!("CARGO_BIN_EXE_ontology-anything"))
        .current_dir(env!("CARGO_MANIFEST_DIR"))
        .env_remove("OPENROUTER_API_KEY")
        .env_remove("ONTOLOGY_CONFIG")
        .env_remove("ONTOLOGY_DEFAULT_STRATEGY")
        .env_remove("RUST_LOG")
        .args([
            "extract",
            "--offline",
            "-m",
            "strict",
            "-f",
            "property_graph",
            "--schema",
        ])
        .arg(&schema)
        .arg(&csv)
        .output()
        .unwrap();
    let stderr = String::from_utf8_lossy(&out.stderr).to_string();
    assert!(
        out.status.success(),
        "extract failed: {stderr}\n{}",
        String::from_utf8_lossy(&out.stdout)
    );
    let v: Value = serde_json::from_slice(&out.stdout).expect("stdout is JSON");
    let entities = v["entities"].as_array().expect("entities");
    let p2 = entities
        .iter()
        .find(|e| e["properties"]["id"] == "p2")
        .unwrap_or_else(|| panic!("no p2 entity: {v}"));
    assert_eq!(p2["properties"]["name"], "Ada");
    assert_eq!(p2["properties"]["age"], 36);
    assert_eq!(p2["properties"]["email"], "ada@example.com");

    let held = v["held"].as_array().expect("held");
    let violation = |prop: &str| -> &Value {
        held.iter()
            .find(|h| h["reason"] == "schema_violation" && h["detail"]["property"] == prop)
            .unwrap_or_else(|| panic!("{prop} not held: {held:#?}"))
    };
    let name = violation("name");
    assert_eq!(name["detail"]["value"], "");
    assert_eq!(name["detail"]["rule"], "range", "{name}");
    let age = violation("age");
    let age_value = &age["detail"]["value"];
    assert!(
        age_value == &serde_json::json!(0) || age_value == &serde_json::json!("0"),
        "{age}"
    );
    assert_eq!(age["detail"]["rule"], "range", "{age}");
    let email = violation("email");
    assert_eq!(email["detail"]["value"], "not-an-email");
    assert_eq!(email["detail"]["rule"], "pattern", "{email}");
    assert!(entities.iter().all(|e| {
        let props = &e["properties"];
        props.get("email").is_none_or(|v| v != "not-an-email")
            && props.get("age").is_none_or(|v| v != 0 && v != "0")
    }));
}

#[test]
fn mol143_reflexive_self_and_inverse_subproperty() {
    use ontology_engine::ir::OntologyIR;
    use ontology_engine::schema::OutputFormat;
    use ontology_engine::serializer::loss_report::serialize_with_loss_report;
    use serde_json::json;

    let want = json!([
        ["inverse_of", "_aux:inv:INVITES", {"relation": "INVITES"}],
        ["reflexive", "KNOWS", null],
        ["self", "Person", {"relation": "KNOWS"}],
        ["self", "Team", {"relation": "KNOWS"}],
        ["self_rev", "Person", {"relation": "KNOWS"}],
    ]);
    let assert_inverse = |schema: &OntologySchema| {
        let aux: Vec<_> = schema
            .relation_types
            .iter()
            .filter(|r| r.name.starts_with("_aux:inv:"))
            .collect();
        assert_eq!(aux.len(), 1);
        assert_eq!(
            (&*aux[0].name, &*aux[0].source, &*aux[0].target),
            ("_aux:inv:INVITES", "Team", "Person")
        );
        let child = schema
            .relation_types
            .iter()
            .find(|r| r.name == "INVITED_BY")
            .unwrap();
        assert_eq!(child.subclass_of.as_deref(), Some("_aux:inv:INVITES"));
    };
    for ext in ["ttl", "nt", "owl", "jsonld", "owx", "ofn", "omn"] {
        let (schema, warnings) = load_schema_with_warnings(&path(&format!("mol143/rules.{ext}")))
            .unwrap_or_else(|e| panic!("{ext}: {e}"));
        assert!(warnings.is_empty(), "{ext}: {warnings:?}");
        assert_eq!(relation_rules(&schema)["constraints"], want, "{ext}");
        assert_inverse(&schema);
    }

    let input = std::fs::read_to_string(path("mol143/rules.ttl")).unwrap()
        + r#"
        :Team rdfs:subClassOf :Person .
        :Visitor a owl:Class .
        [ a owl:Restriction ; owl:onProperty :knows ; owl:hasSelf true ] rdfs:subClassOf :Visitor .
        :Excluded a owl:Class ;
            owl:equivalentClass [ a owl:Restriction ; owl:onProperty :knows ; owl:hasSelf false ] .
        :Complex a owl:Class ;
            owl:equivalentClass [ owl:intersectionOf (:Person
                [ a owl:Restriction ; owl:onProperty :knows ; owl:hasSelf true ]) ] .
        :Unsupported a owl:ObjectProperty ; rdfs:subPropertyOf
            [ owl:inverseOf [ owl:inverseOf :knows ] ] .
    "#;
    let (schema, warnings, _) = schema_from_text(&input, "ttl").unwrap();
    assert!(
        warnings
            .iter()
            .any(|w| w.contains("Excluded") && w.contains("false")),
        "{warnings:?}"
    );
    assert!(
        warnings
            .iter()
            .any(|w| w.contains("intersectionOf") && w.contains("Complex")),
        "{warnings:?}"
    );
    assert!(
        warnings
            .iter()
            .any(|w| w.contains("subPropertyOf") && w.contains("Unsupported")),
        "{warnings:?}"
    );
    let mut expected = want.as_array().unwrap().clone();
    expected.push(json!(["self_rev", "Visitor", {"relation": "KNOWS"}]));
    assert_eq!(relation_rules(&schema)["constraints"], json!(expected));

    let ir: OntologyIR = serde_json::from_value(json!({
        "meta": {
            "input_modality": "text", "schema_mode": "strict", "extraction_strategy": "deterministic",
            "cache_hit": false, "provider": "none", "model_used": "none", "elapsed_ms": 0
        },
        "schema": schema,
        "entities": [{"id": "person", "type": "Person", "properties": {"name": "Ari"}}],
        "relations": []
    })).unwrap();
    let (graph, _) = serialize_with_loss_report(&ir, OutputFormat::PropertyGraph, None);
    assert_eq!(graph["meta"]["contract_version"], "1.5");
    assert_eq!(graph["relations"], json!([]));
    assert!(graph["schema"]["constraints"].as_array().unwrap().contains(
        &json!({"kind": "self_rev", "target": "Visitor", "params": {"relation": "KNOWS"}})
    ));

    for (format, ext) in [
        (OutputFormat::Turtle, "ttl"),
        (OutputFormat::JsonLd, "jsonld"),
    ] {
        let (output, report) = serialize_with_loss_report(&ir, format, None);
        for feature in ["reflexive", "self", "self_rev", "inverse_of"] {
            assert!(
                report.preserved_features.iter().any(|f| f == feature),
                "{ext}: {report:?}"
            );
        }
        assert!(report.preserves_inheritance, "{ext}: {report:?}");
        let text = if format == OutputFormat::Turtle {
            output["content"].as_str().unwrap().to_string()
        } else {
            output.to_string()
        };
        let (reread, warnings, _) = schema_from_text(&text, ext).unwrap();
        assert!(warnings.is_empty(), "{ext}: {warnings:?}");
        assert_eq!(
            relation_rules(&reread)["constraints"],
            json!(expected),
            "{ext}"
        );
        assert_inverse(&reread);
        if format == OutputFormat::Turtle {
            assert!(
                !text.contains(" oa:knows ent:") && !text.contains("rdf:Statement"),
                "{text}"
            );
        } else {
            let nodes = output["@graph"].as_array().unwrap();
            assert!(nodes
                .iter()
                .all(|n| n.get("knows").is_none() && n.get("rdf:predicate").is_none()));
        }
    }
}

#[test]
fn owl_key_and_data_one_of_losses_reach_all_schema_entry_points() {
    use ontology_engine::schema::ExtractionOptions;

    let dir = tempfile::tempdir().unwrap();
    let mut reference_warnings = None;
    for ext in ["ttl", "owx", "ofn", "omn"] {
        let file = path(&format!("mol144/keys-and-enums.{ext}"));
        let (schema, warnings) = load_schema_with_warnings(&file).unwrap();
        let entity = |name| {
            schema
                .entity_types
                .iter()
                .find(|ty| ty.name == name)
                .unwrap()
        };
        let person = entity("Person");
        assert_eq!(person.keys, ["badge"], "{ext}");
        assert_eq!(entity("Team").keys, ["region", "code"], "{ext}");
        let rank = &person.properties["rank"];
        assert_eq!(rank.prop_type, "integer", "{ext}");
        assert_eq!(
            rank.enum_values,
            Some(vec!["1".into(), "2".into()]),
            "{ext}"
        );
        for property in ["status", "empty", "unknown"] {
            assert_eq!(
                person.properties[property].enum_values, None,
                "{ext}: {property}"
            );
        }
        assert_eq!(
            entity("Palette").properties["name"].enum_values,
            Some(vec!["Red".into(), "Blue".into()]),
            "{ext}"
        );

        assert_eq!(warnings.len(), 5, "{ext}: {warnings:?}");
        for properties in [&["email"][..], &["handle", "nickname"][..]] {
            assert!(
                warnings.iter().any(|w| w.contains("hasKey")
                    && w.contains("Person")
                    && properties.iter().all(|name| w.contains(name))),
                "{ext}: {warnings:?}"
            );
        }
        for property in ["status", "empty", "unknown"] {
            assert!(
                warnings
                    .iter()
                    .any(|w| w.contains("oneOf") && w.contains(property)),
                "{ext}: {warnings:?}"
            );
        }
        assert_eq!(
            reference_warnings.get_or_insert_with(|| warnings.clone()),
            &warnings,
            "{ext}"
        );

        let options = serde_json::json!({
            "schema_mode": "strict",
            "ontology_schema": std::fs::read_to_string(&file).unwrap(),
        });
        let parsed = ExtractionOptions::parse(&options.to_string()).unwrap();
        assert_eq!(parsed.schema_warnings, warnings, "{ext}");

        let (out, stderr) = extract_people(dir.path(), &file);
        let person = out["schema"]["entity_types"]
            .as_array()
            .unwrap()
            .iter()
            .find(|ty| ty["name"] == "Person")
            .unwrap();
        assert_eq!(person["keys"], serde_json::json!(["badge"]), "{ext}");
        assert_eq!(
            person["properties"]["rank"]["enum_values"],
            serde_json::json!(["1", "2"]),
            "{ext}"
        );
        assert_eq!(person["properties"]["rank"]["type"], "integer", "{ext}");
        for property in ["status", "empty", "unknown"] {
            assert!(
                person["properties"][property]["enum_values"].is_null(),
                "{ext}: {property}"
            );
        }
        for warning in warnings {
            assert!(stderr.contains(&warning), "{ext}: {stderr}");
            assert!(
                out["meta"]["warnings"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .any(|w| w == &warning),
                "{ext}: {}",
                out["meta"]["warnings"]
            );
        }
    }
}

#[test]
fn mol147_export_round_trip() {
    use serde_json::json;

    let schema = Path::new("tests/fixtures/meta_ontology/mol147/concepts.json");
    let export: Value = serde_json::from_slice(&std::fs::read(schema).unwrap()).unwrap();
    let dir = tempfile::tempdir().unwrap();
    let input = dir.path().join("people.csv");
    std::fs::write(&input, "Person.key\nP1\n").unwrap();
    let (graph, stderr) = extract_with(schema, &input, &["--loss-report"]);
    assert_eq!(graph["meta"]["contract_version"], "1.5");
    assert_eq!(graph["entities"][0]["properties"]["key"], "P1");
    let constraints = graph["schema"]["constraints"].as_array().unwrap();
    for rule in [
        json!({"kind":"reflexive", "target":"KNOWS", "params":null}),
        json!({"kind":"self", "target":"Person", "params":{"relation":"KNOWS"}}),
        json!({"kind":"self_rev", "target":"Person", "params":{"relation":"KNOWS"}}),
    ] {
        assert!(constraints.contains(&rule), "{constraints:?}");
    }
    let relations = graph["schema"]["relation_types"].as_array().unwrap();
    let relation = |name: &str| relations.iter().find(|r| r["name"] == name).unwrap();
    assert_eq!(relation("MENTORS")["subclass_of"], "KNOWS");
    assert!(relation("CRITIQUES")["subclass_of"].is_null());

    let omitted = &export["not_exported"];
    assert_eq!(omitted["not_carried"], json!({"subProp": 2}));
    assert_eq!(&graph["meta"]["schema_not_exported"], omitted);
    let warnings = graph["meta"]["warnings"].as_array().unwrap();
    assert_eq!(warnings.len(), 1, "{warnings:?}");
    let warning = warnings[0].as_str().unwrap();
    assert!(
        warning.contains("2 `subProp` rules not exported"),
        "{warning}"
    );
    assert!(stderr.contains(warning), "{stderr}");

    let report = stderr
        .lines()
        .filter_map(|line| serde_json::from_str::<Value>(line).ok())
        .find(|v| v["format"] == "property_graph")
        .expect("CLI loss report");
    assert_eq!(report["losses"], json!([]));
    let preserved = report["preserved_features"].as_array().unwrap();
    for feature in ["inheritance", "reflexive", "self", "self_rev"] {
        assert!(preserved.contains(&json!(feature)), "{report}");
    }
}
