//! The schema as a Neo4j Ontology Graph Specification (OGS) 3.0.0 model: written beside
//! `neo4j_csv` as `schema.ogs.json` and by `schema --ogs`, read back by `--schema` as the
//! schema it was written from, valid against Neo4j's own JSON Schema
//! (`tests/fixtures/ogs/schema-3.0.0.json`), and counted feature by feature in
//! `loss_report`.

use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use std::process::Command;

use ontology_engine::cli::load_schema_with_warnings;
use ontology_engine::ir::{ExtractionMeta, OntologyIR};
use ontology_engine::schema::load::{detect, schema_from_text, SchemaFormat};
use ontology_engine::schema::{ogs, OntologySchema, OutputFormat};
use ontology_engine::serializer::loss_report::compute_loss_report;
use ontology_engine::serializer::serialize_ir;

fn fixture(rel: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(rel)
}

fn cli(args: &[&str]) -> (Vec<u8>, String) {
    let out = Command::new(env!("CARGO_BIN_EXE_ontology-anything"))
        .current_dir(env!("CARGO_MANIFEST_DIR"))
        .env_remove("OPENROUTER_API_KEY")
        .env_remove("ONTOLOGY_CONFIG")
        .env_remove("ONTOLOGY_DEFAULT_STRATEGY")
        .env_remove("RUST_LOG")
        .args(args)
        .output()
        .unwrap();
    let stderr = String::from_utf8_lossy(&out.stderr).to_string();
    assert!(out.status.success(), "{args:?}: {stderr}");
    (out.stdout, stderr)
}

/// A minimal JSON Schema (2020-12) check of the keywords Neo4j's OGS schema uses.
fn validate(root: &Value, schema: &Value, v: &Value, at: &str, errors: &mut Vec<String>) {
    if let Some(r) = schema.get("$ref").and_then(Value::as_str) {
        let def = r.trim_start_matches("#/$defs/");
        return validate(root, &root["$defs"][def], v, at, errors);
    }
    if let Some(types) = schema.get("type") {
        let names: Vec<&str> = match types {
            Value::String(s) => vec![s.as_str()],
            Value::Array(a) => a.iter().filter_map(Value::as_str).collect(),
            _ => vec![],
        };
        let ok = names.iter().any(|t| match *t {
            "object" => v.is_object(),
            "array" => v.is_array(),
            "string" => v.is_string(),
            "integer" => v.is_i64() || v.is_u64(),
            "number" => v.is_number(),
            "boolean" => v.is_boolean(),
            "null" => v.is_null(),
            _ => false,
        });
        if !ok {
            errors.push(format!("{at}: {v} is not {names:?}"));
            return;
        }
    }
    if let Some(e) = schema.get("enum").and_then(Value::as_array) {
        if !e.contains(v) {
            errors.push(format!("{at}: {v} not in enum"));
        }
    }
    if let Some(c) = schema.get("const") {
        if c != v {
            errors.push(format!("{at}: {v} is not {c}"));
        }
    }
    if let (Some(p), Some(s)) = (schema.get("pattern").and_then(Value::as_str), v.as_str()) {
        if !regex::Regex::new(p).unwrap().is_match(s) {
            errors.push(format!("{at}: {s} does not match {p}"));
        }
    }
    if let Some(one) = schema.get("oneOf").and_then(Value::as_array) {
        let passing = one
            .iter()
            .filter(|s| {
                let mut e = Vec::new();
                validate(root, s, v, at, &mut e);
                e.is_empty()
            })
            .count();
        if passing != 1 {
            errors.push(format!("{at}: {passing} of oneOf match"));
        }
    }
    if let (Some(items), Some(a)) = (schema.get("items"), v.as_array()) {
        for (i, x) in a.iter().enumerate() {
            validate(root, items, x, &format!("{at}[{i}]"), errors);
        }
    }
    let Some(obj) = v.as_object() else { return };
    for r in schema
        .get("required")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
    {
        if !obj.contains_key(r.as_str().unwrap()) {
            errors.push(format!("{at}: missing {r}"));
        }
    }
    let props = schema.get("properties").and_then(Value::as_object);
    for (k, x) in obj {
        let here = format!("{at}.{k}");
        if let Some(names) = schema.get("propertyNames") {
            validate(root, names, &json!(k), &here, errors);
        }
        match (
            props.and_then(|p| p.get(k)),
            schema.get("additionalProperties"),
        ) {
            (Some(s), _) => validate(root, s, x, &here, errors),
            (None, Some(Value::Bool(false))) => errors.push(format!("{here}: not allowed")),
            (None, Some(s)) if s.is_object() => validate(root, s, x, &here, errors),
            _ => {}
        }
    }
}

fn assert_valid_ogs(model: &Value) {
    let root: Value =
        serde_json::from_str(&std::fs::read_to_string(fixture("ogs/schema-3.0.0.json")).unwrap())
            .unwrap();
    let mut errors = Vec::new();
    validate(&root, &root, model, "$", &mut errors);
    assert!(errors.is_empty(), "invalid OGS 3.0.0 model: {errors:#?}");
    assert_eq!(model["schema"], ogs::SPEC);
}

/// The schema with its rules in a stable order: OGS keeps every rule, not their order.
fn sorted(mut s: OntologySchema) -> OntologySchema {
    s.constraints
        .sort_by_key(|c| serde_json::to_string(c).unwrap());
    s
}

/// A schema that uses every field the schema has.
const EVERY_FIELD: &str = r#"
entity_types:
  - name: Party
    description: Someone who can sign.
    synonyms: [Actor]
    related_synonyms: [Stakeholder]
    broad_synonyms: [Agent]
    narrow_synonyms: [Signatory]
    label: party
    iri: https://schema.org/Party
    iri_source: builtin
    same_as: [http://xmlns.com/foaf/0.1/Agent]
    properties:
      name: { type: string, required: true, description: Full name, aliases: [Full Name, 성명] }
  - name: Person
    subclass_of: Party
    disjoint_with: [Company]
    iri: https://example.org/Person
    properties:
      email: { type: text }
      age: { type: int }
      height: { type: number, unit: m }
      active: { type: boolean }
      born: { type: date }
      seen: { type: datetime }
      tags: { type: array }
      extra: { type: object }
      employer: { type: ref:Company }
      level: { type: integer, enum_values: ["1", "2", "3"] }
      status: { type: string, enum_values: [active, retired] }
    keys: [email]
  - name: Employee
    subclass_of: Person
    properties:
      badge: { type: string }
      code: { type: string }
    keys: [badge, code]
    partition_key: [badge]
  - name: Company
    subclass_of: Party
    properties:
      vat: { type: string, required: true }
relation_types:
  - name: KNOWS
    source: Person
    target: Person
    cardinality: many_to_many
    properties:
      since: { type: date, description: First met }
      how: { type: string, required: true, enum_values: [work, school] }
      weight: { type: float, unit: kg }
  - { name: WORKS_FOR, source: Person, target: Company, cardinality: many_to_one, iri: https://schema.org/worksFor, same_as: [https://example.org/employedBy] }
  - { name: EMPLOYED_BY, source: Employee, target: Company, cardinality: one_to_one, subclass_of: WORKS_FOR, label: employed by }
  - { name: OWNS, source: Party, target: Company, cardinality: one_to_many, disjoint_with: [WORKS_FOR] }
  - { name: LIKES, source: Person, target: Company, cardinality: "n:1" }
  - { name: MENTIONS, source: "*", target: Party }
  - { name: PART_OF, source: Company, target: Company }
  - { name: EMPLOYS, source: Company, target: Person }
  - name: LINE_OF
    source: Employee
    target: Company
    key_columns: [{ source: badge, target: vat }, { source: code, target: vat }]
    key_name: "employee(badge, code) → company(vat, vat)"
constraints:
  - { kind: unique, target: Company.vat }
  - { kind: pattern, target: Person.email, params: { pattern: "^.+@.+$" } }
  - { kind: pattern, target: Party.name, params: { pattern: "^[A-Z]", flags: i } }
  - { kind: range, target: Person.age, params: { min: 0, max: 150 } }
  - { kind: relation_count, target: Person, params: { relation: WORKS_FOR, min: 1 } }
  - { kind: relation_count, target: Company, params: { relation: OWNS, min: 1, direction: in } }
  - { kind: relation_count, target: Person, params: { relation: KNOWS, max: 500 } }
  - { kind: symmetric, target: KNOWS }
  - { kind: irreflexive, target: KNOWS }
  - { kind: transitive, target: PART_OF }
  - { kind: inverse_of, target: EMPLOYS, params: { relation: WORKS_FOR } }
  - { kind: property_chain, target: OWNS, params: { chain: [WORKS_FOR, OWNS] } }
  - { kind: different_from, target: Company, params: { members: [Acme, Globex] } }
"#;

fn every_field() -> OntologySchema {
    let dir = tempfile::tempdir().unwrap();
    let f = dir.path().join("every.yaml");
    std::fs::write(&f, EVERY_FIELD).unwrap();
    let (s, w) = load_schema_with_warnings(&f).unwrap();
    assert!(w.is_empty(), "{w:?}");
    s
}

fn round_trip(schema: &OntologySchema) -> (OntologySchema, Vec<String>, Value) {
    let text = ogs::to_ogs_json(schema, "test", Some("Test"));
    let model: Value = serde_json::from_str(&text).unwrap();
    assert_eq!(detect(&text, "json"), SchemaFormat::Ogs);
    let (back, w, format) = schema_from_text(&text, "json").unwrap();
    assert_eq!(format, SchemaFormat::Ogs);
    (back, w, model)
}

#[test]
fn ogs_round_trips_every_schema_field() {
    let schema = every_field();
    let (back, w, model) = round_trip(&schema);
    assert!(w.is_empty(), "{w:?}");
    assert_valid_ogs(&model);
    assert_eq!(sorted(back), sorted(schema));

    // Neo4j's own fields, as the spec and ohi's generator write them.
    let person = &model["nodes"]["person"];
    assert_eq!(
        person["labels"],
        json!({"identifier": "Person", "implied": ["Party"]})
    );
    assert_eq!(person["properties"]["email"]["key"], true);
    assert_eq!(person["properties"]["email"]["pattern"], "^.+@.+$");
    assert_eq!(
        person["properties"]["status"]["one_of"],
        json!(["active", "retired"])
    );
    assert_eq!(person["properties"]["seen"]["type"], "ZONED DATETIME");
    assert_eq!(
        model["nodes"]["employee"]["labels"]["implied"],
        json!(["Person", "Party"])
    );
    assert_eq!(
        model["nodes"]["employee"]["constraints"]["employee-key"],
        json!({"type": "KEY", "properties": ["badge", "code", "email"]})
    );
    assert_eq!(
        model["nodes"]["company"]["properties"]["vat"]["unique"],
        true
    );
    assert_eq!(
        model["nodes"]["party"]["reference"],
        "https://schema.org/Party"
    );
    let works = &model["relationships"]["works-for"];
    assert_eq!(works["type"], "WORKS_FOR");
    assert_eq!(
        works["from"],
        json!({"node": "person", "min_count": 1, "max_count": 1})
    );
    assert_eq!(works["to"], json!({"node": "company"}));
    assert_eq!(
        model["relationships"]["owns"]["to"],
        json!({"node": "company", "min_count": 1, "max_count": 1})
    );
    assert_eq!(model["relationships"]["mentions"]["from"], json!({}));
}

#[test]
fn relation_properties_are_written_as_relationship_properties() {
    let (_, _, model) = round_trip(&every_field());
    let knows = &model["relationships"]["knows"];
    assert_eq!(
        knows["properties"]["since"],
        json!({"type": "DATE", "description": "First met"})
    );
    assert_eq!(
        knows["properties"]["how"],
        json!({"type": "STRING", "must_exist": true, "one_of": ["work", "school"]})
    );
    assert_eq!(knows["properties"]["weight"]["type"], "FLOAT");
    assert_eq!(
        knows["properties"]["weight"]["extensions"]["custom"]["ontology_anything"],
        json!({"type": "float", "unit": "kg"})
    );
}

#[test]
fn schema_fixtures_in_every_format_round_trip_through_ogs() {
    for rel in [
        "linkml/team.linkml.yaml",
        "schema_formats/company.ttl",
        "schema_formats/company.sql",
        "schema_formats/kinship.ttl",
        "schema_formats/company.graphql",
    ] {
        let (schema, _) = load_schema_with_warnings(&fixture(rel)).unwrap();
        let (back, w, model) = round_trip(&schema);
        assert!(w.is_empty(), "{rel}: {w:?}");
        assert_valid_ogs(&model);
        assert_eq!(sorted(back), sorted(schema), "{rel}");
    }
}

#[test]
fn schema_subcommand_converts_linkml_to_ogs_and_back() {
    let dir = tempfile::tempdir().unwrap();
    let linkml = fixture("linkml/team.linkml.yaml");
    let (json_out, _) = cli(&["schema", linkml.to_str().unwrap(), "--ogs"]);
    let model: Value = serde_json::from_slice(&json_out).unwrap();
    assert_valid_ogs(&model);
    assert_eq!(model["id"], "team");
    let (yaml_out, _) = cli(&["schema", linkml.to_str().unwrap(), "--ogs", "--yaml"]);
    let from_yaml: Value = serde_yaml::from_slice(&yaml_out).unwrap();
    assert_eq!(from_yaml, model);

    let f = dir.path().join("team.ogs.json");
    std::fs::write(&f, &json_out).unwrap();
    let (back, stderr) = cli(&["schema", f.to_str().unwrap()]);
    assert!(stderr.is_empty(), "{stderr}");
    let (want, _) = cli(&["schema", linkml.to_str().unwrap()]);
    let back: OntologySchema = serde_json::from_slice(&back).unwrap();
    let want: OntologySchema = serde_json::from_slice(&want).unwrap();
    assert_eq!(sorted(back), sorted(want));
}

#[test]
fn neo4j_csv_writes_a_valid_ogs_model_of_its_schema() {
    let dir = tempfile::tempdir().unwrap();
    let out = dir.path().join("neo4j");
    let schema = fixture("linkml/team.linkml.yaml");
    cli(&[
        "extract",
        "examples/team.csv",
        "--offline",
        "-m",
        "strict",
        "-f",
        "neo4j_csv",
        "--schema",
        schema.to_str().unwrap(),
        "-o",
        out.to_str().unwrap(),
    ]);
    let text = std::fs::read_to_string(out.join(ogs::FILE)).unwrap();
    let model: Value = serde_json::from_str(&text).unwrap();
    assert_valid_ogs(&model);
    let (back, w, _) = schema_from_text(&text, "json").unwrap();
    assert!(w.is_empty(), "{w:?}");
    let (want, _) = load_schema_with_warnings(&schema).unwrap();
    let names = |s: &OntologySchema| -> Vec<String> {
        s.entity_types.iter().map(|e| e.name.clone()).collect()
    };
    assert_eq!(names(&back), names(&want));
    // Each relationship type of relationships.csv is one in the model.
    let rels = std::fs::read_to_string(out.join("relationships.csv")).unwrap();
    let types: Vec<&str> = model["relationships"]
        .as_object()
        .unwrap()
        .values()
        .filter_map(|r| r["type"].as_str())
        .collect();
    for line in rels.lines().skip(1) {
        let ty = line.split(',').nth(2).unwrap();
        assert!(types.contains(&ty), "{ty} not in {types:?}");
    }
    // Printed without `-o`, the envelope holds the same file.
    let (printed, _) = cli(&[
        "extract",
        "examples/team.csv",
        "--offline",
        "-m",
        "strict",
        "-f",
        "neo4j_csv",
        "--schema",
        schema.to_str().unwrap(),
    ]);
    let env: Value = serde_json::from_slice(&printed).unwrap();
    assert_eq!(env["files"][ogs::FILE].as_str(), Some(text.as_str()));
}

fn ir_of(schema: OntologySchema) -> OntologyIR {
    let meta: ExtractionMeta = serde_json::from_value(json!({
        "input_modality": "text", "schema_mode": "strict", "extraction_strategy": "test",
        "cache_hit": false, "provider": "test", "model_used": "test", "elapsed_ms": 0
    }))
    .unwrap();
    OntologyIR {
        meta,
        schema,
        entities: Vec::new(),
        relations: Vec::new(),
        proposed_extensions: Default::default(),
        source: Default::default(),
        passages: Vec::new(),
        glossary: Vec::new(),
        held: Vec::new(),
    }
}

#[test]
fn loss_report_lists_ogs_per_feature() {
    let ir = ir_of(every_field());
    let mut out = serialize_ir(&ir, OutputFormat::Neo4jCsv);
    let r = compute_loss_report(&ir, OutputFormat::Neo4jCsv, &out);
    let report = r.ogs.as_ref().expect("neo4j_csv lists its OGS model");
    assert_eq!(report.file, "schema.ogs.json");
    assert_eq!(report.spec, ogs::SPEC);
    assert!(report.lossless, "{report:?}");
    let feat = |name: &str| {
        report
            .features
            .iter()
            .find(|f| f.feature == name)
            .unwrap_or_else(|| panic!("{name} not listed: {report:?}"))
            .clone()
    };
    // Counted by hand from EVERY_FIELD (inherited properties and keys included).
    let f = |kept, total, native| (kept, total, native);
    for (name, want) in [
        ("entity_types", f(4, 4, 4)),
        ("relation_types", f(9, 9, 9)),
        ("properties", f(29, 29, 19)),
        ("relation_properties", f(3, 3, 2)),
        ("keys", f(4, 4, 4)),
        ("required", f(6, 6, 6)),
        ("enums", f(5, 5, 3)),
        ("units", f(3, 3, 0)),
        ("inheritance", f(3, 3, 3)),
        ("relation_inheritance", f(1, 1, 0)),
        ("cardinality", f(5, 5, 3)),
        ("disjoint_with", f(2, 2, 0)),
        ("same_as", f(2, 2, 0)),
        ("constraints", f(13, 13, 4)),
    ] {
        let got = feat(name);
        assert_eq!((got.kept, got.total, got.native), want, "{name}");
    }
    // Neo4j reads its own fields only. Rules the model holds only in
    // `extensions.custom.ontology_anything` are losses that name the extension, not
    // preserved features (MOL-122, meta-ontology-lean bb1b0c3f): relation inheritance
    // and the relation rules.
    assert!(!r.preserves_inheritance, "{r:?}");
    assert_eq!((r.inheritance.kept, r.inheritance.total), (3, 4), "{r:?}");
    for lost in [
        "disjoint_with",
        "symmetric",
        "transitive",
        "inverse_of",
        "property_chain",
    ] {
        assert!(
            !r.preserved_features.iter().any(|f| f == lost),
            "{lost}: {r:?}"
        );
        let item = r
            .losses
            .iter()
            .find(|l| l.feature == lost)
            .unwrap_or_else(|| panic!("{lost} not lost: {r:?}"));
        assert_eq!(item.severity, "info", "{lost}");
        assert!(
            item.reason
                .contains("kept only in extensions.custom.ontology_anything"),
            "{lost}: {}",
            item.reason
        );
    }

    // A model that lost a node and a relationship says so.
    let text = out["files"][ogs::FILE].as_str().unwrap().to_string();
    let mut model: Value = serde_json::from_str(&text).unwrap();
    model["nodes"].as_object_mut().unwrap().remove("company");
    model["relationships"]
        .as_object_mut()
        .unwrap()
        .remove("knows");
    out["files"][ogs::FILE] = json!(serde_json::to_string(&model).unwrap());
    let r = compute_loss_report(&ir, OutputFormat::Neo4jCsv, &out);
    let report = r.ogs.as_ref().unwrap();
    assert!(!report.lossless);
    let lost = |f: &str| r.losses.iter().find(|l| l.feature == f).map(|l| l.count);
    assert_eq!(lost("ogs_entity_types"), Some(1), "{r:?}");
    assert_eq!(lost("ogs_relation_properties"), Some(3), "{r:?}");

    // Other formats have no OGS model.
    for format in [OutputFormat::Turtle, OutputFormat::PropertyGraph] {
        let r = compute_loss_report(&ir, format, &serialize_ir(&ir, format));
        assert!(r.ogs.is_none(), "{}", format.as_str());
    }
}

#[test]
fn cli_loss_report_of_neo4j_csv_lists_ogs() {
    let schema = fixture("linkml/team.linkml.yaml");
    let (_, stderr) = cli(&[
        "extract",
        "examples/team.csv",
        "--offline",
        "-m",
        "strict",
        "-f",
        "neo4j_csv",
        "--loss-report",
        "--schema",
        schema.to_str().unwrap(),
    ]);
    let line = stderr
        .lines()
        .find(|l| l.contains("\"ogs\""))
        .unwrap_or_else(|| panic!("no loss report with ogs: {stderr}"));
    let report: Value = serde_json::from_str(line).unwrap();
    let features = report["ogs"]["features"].as_array().unwrap();
    let entity_types = features
        .iter()
        .find(|f| f["feature"] == "entity_types")
        .unwrap();
    assert_eq!(entity_types["kept"], 4);
    assert_eq!(entity_types["total"], 4);
    assert_eq!(entity_types["native"], 4);
}

#[test]
fn ohi_prov_o_model_reads_as_a_schema() {
    let (s, w) = load_schema_with_warnings(&fixture("ogs/prov-o.neo4j.yaml")).unwrap();
    let names: Vec<&str> = s.entity_types.iter().map(|e| e.name.as_str()).collect();
    assert_eq!(names, ["Activity", "Agent", "Entity"]);
    let activity = &s.entity_types[0];
    assert_eq!(activity.keys, ["id"]);
    assert_eq!(activity.properties["ended_at_time"].prop_type, "datetime");
    let rel = |n: &str| s.relation_types.iter().find(|r| r.name == n).unwrap();
    assert_eq!(rel("USED").source, "Activity");
    assert_eq!(rel("USED").target, "Entity");
    assert_eq!(rel("USED").cardinality, None);
    assert_eq!(
        rel("WAS_ATTRIBUTED_TO").cardinality.as_deref(),
        Some("many_to_one")
    );
    assert_eq!(
        rel("WAS_ASSOCIATED_WITH").iri.as_deref(),
        Some("http://www.w3.org/ns/prov#wasAssociatedWith")
    );
    // ohi's own LinkML notes and the property IRIs have no place in the schema.
    for want in [
        "Neo4j OGS schema: model `extensions.custom.linkml` not read (1): model",
        "Neo4j OGS schema: relationship `extensions.custom.linkml` not read (5)",
        "Neo4j OGS schema: property `reference` not read (2): Activity.ended_at_time; Activity.started_at_time",
    ] {
        assert!(w.iter().any(|x| x.starts_with(want)), "{want}: {w:?}");
    }
}
