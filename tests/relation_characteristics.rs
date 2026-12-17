//! Symmetric, transitive and inverse relations (`owl:SymmetricProperty`,
//! `owl:TransitiveProperty`, `owl:inverseOf`): read from every OWL syntax and the YAML
//! schema, checked at schema load, written to Turtle and JSON-LD and read back, kept by
//! `property_graph` and `auto_ontology_mcp`, and listed as lost by formats that cannot
//! carry them. Meta Ontology Lean (MOL-100) reasons over these rules; its reasoner-gap
//! regression ontologies load with no warning about them.

use std::path::{Path, PathBuf};
use std::process::Command;

use serde_json::{json, Value};

use ontology_engine::cli::load_schema_with_warnings;
use ontology_engine::ir::{ExtractionMeta, OntologyIR};
use ontology_engine::schema::{ConstraintKind, OntologySchema, OutputFormat};
use ontology_engine::serializer::loss_report::compute_loss_report;
use ontology_engine::serializer::serialize_ir;

const OWL: &str = "http://www.w3.org/2002/07/owl#";

/// A warning that names one of the three rules: none may remain once they are read.
fn names_a_rule(w: &str) -> bool {
    ["inverseOf", "SymmetricProperty", "TransitiveProperty"]
        .iter()
        .any(|k| w.contains(k))
}

/// `(kind, target, params)` of the symmetric, transitive and inverse_of constraints, with
/// the kind spelled one way (`inverse` and `inverse_of` are the same rule), sorted.
fn characteristics(s: &OntologySchema) -> Vec<(String, String, Value)> {
    let mut out: Vec<(String, String, Value)> = s
        .constraints
        .iter()
        .filter_map(|c| {
            let k = match ConstraintKind::parse(&c.kind)? {
                ConstraintKind::Symmetric => "symmetric",
                ConstraintKind::Transitive => "transitive",
                ConstraintKind::InverseOf => "inverse_of",
                _ => return None,
            };
            let params = match c.inverse_relation() {
                Some(r) => json!({ "relation": r }),
                None => Value::Null,
            };
            Some((k.to_string(), c.target.clone(), params))
        })
        .collect();
    out.sort_by_key(|(k, t, p)| format!("{k} {t} {p}"));
    out
}

/// What every kinship document below states: `knows` symmetric, `ancestorOf` transitive,
/// `hasChild` the inverse of `hasParent`.
fn kin_rules() -> Vec<(String, String, Value)> {
    vec![
        (
            "inverse_of".into(),
            "HAS_CHILD".into(),
            json!({"relation": "HAS_PARENT"}),
        ),
        ("symmetric".into(), "KNOWS".into(), Value::Null),
        ("transitive".into(), "ANCESTOR_OF".into(), Value::Null),
    ]
}

/// The same kinship rules in the five OWL syntaxes (Turtle and N-Triples, RDF/XML,
/// OWL/XML, OWL Functional, Manchester), JSON-LD and this engine's YAML schema.
const KIN: &[(&str, &str)] = &[
    (
        "ttl",
        r#"@prefix : <http://ex.org/kin#> .
@prefix owl: <http://www.w3.org/2002/07/owl#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
:Person a owl:Class .
:knows a owl:ObjectProperty , owl:SymmetricProperty ; rdfs:domain :Person ; rdfs:range :Person .
:ancestorOf a owl:TransitiveProperty ; rdfs:domain :Person ; rdfs:range :Person .
:hasParent a owl:ObjectProperty ; rdfs:domain :Person ; rdfs:range :Person .
:hasChild a owl:ObjectProperty ; rdfs:domain :Person ; rdfs:range :Person ; owl:inverseOf :hasParent .
:hasParent owl:inverseOf :hasChild .
"#,
    ),
    (
        "nt",
        r#"<http://ex.org/kin#Person> <http://www.w3.org/1999/02/22-rdf-syntax-ns#type> <http://www.w3.org/2002/07/owl#Class> .
<http://ex.org/kin#knows> <http://www.w3.org/1999/02/22-rdf-syntax-ns#type> <http://www.w3.org/2002/07/owl#ObjectProperty> .
<http://ex.org/kin#knows> <http://www.w3.org/1999/02/22-rdf-syntax-ns#type> <http://www.w3.org/2002/07/owl#SymmetricProperty> .
<http://ex.org/kin#knows> <http://www.w3.org/2000/01/rdf-schema#domain> <http://ex.org/kin#Person> .
<http://ex.org/kin#knows> <http://www.w3.org/2000/01/rdf-schema#range> <http://ex.org/kin#Person> .
<http://ex.org/kin#ancestorOf> <http://www.w3.org/1999/02/22-rdf-syntax-ns#type> <http://www.w3.org/2002/07/owl#ObjectProperty> .
<http://ex.org/kin#ancestorOf> <http://www.w3.org/1999/02/22-rdf-syntax-ns#type> <http://www.w3.org/2002/07/owl#TransitiveProperty> .
<http://ex.org/kin#ancestorOf> <http://www.w3.org/2000/01/rdf-schema#domain> <http://ex.org/kin#Person> .
<http://ex.org/kin#ancestorOf> <http://www.w3.org/2000/01/rdf-schema#range> <http://ex.org/kin#Person> .
<http://ex.org/kin#hasParent> <http://www.w3.org/1999/02/22-rdf-syntax-ns#type> <http://www.w3.org/2002/07/owl#ObjectProperty> .
<http://ex.org/kin#hasParent> <http://www.w3.org/2000/01/rdf-schema#domain> <http://ex.org/kin#Person> .
<http://ex.org/kin#hasParent> <http://www.w3.org/2000/01/rdf-schema#range> <http://ex.org/kin#Person> .
<http://ex.org/kin#hasChild> <http://www.w3.org/1999/02/22-rdf-syntax-ns#type> <http://www.w3.org/2002/07/owl#ObjectProperty> .
<http://ex.org/kin#hasChild> <http://www.w3.org/2000/01/rdf-schema#domain> <http://ex.org/kin#Person> .
<http://ex.org/kin#hasChild> <http://www.w3.org/2000/01/rdf-schema#range> <http://ex.org/kin#Person> .
<http://ex.org/kin#hasChild> <http://www.w3.org/2002/07/owl#inverseOf> <http://ex.org/kin#hasParent> .
"#,
    ),
    (
        "owl",
        r#"<?xml version="1.0"?>
<rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"
         xmlns:rdfs="http://www.w3.org/2000/01/rdf-schema#"
         xmlns:owl="http://www.w3.org/2002/07/owl#">
  <owl:Class rdf:about="http://ex.org/kin#Person"/>
  <owl:ObjectProperty rdf:about="http://ex.org/kin#knows">
    <rdf:type rdf:resource="http://www.w3.org/2002/07/owl#SymmetricProperty"/>
    <rdfs:domain rdf:resource="http://ex.org/kin#Person"/>
    <rdfs:range rdf:resource="http://ex.org/kin#Person"/>
  </owl:ObjectProperty>
  <owl:TransitiveProperty rdf:about="http://ex.org/kin#ancestorOf">
    <rdfs:domain rdf:resource="http://ex.org/kin#Person"/>
    <rdfs:range rdf:resource="http://ex.org/kin#Person"/>
  </owl:TransitiveProperty>
  <owl:ObjectProperty rdf:about="http://ex.org/kin#hasParent">
    <rdfs:domain rdf:resource="http://ex.org/kin#Person"/>
    <rdfs:range rdf:resource="http://ex.org/kin#Person"/>
  </owl:ObjectProperty>
  <owl:ObjectProperty rdf:about="http://ex.org/kin#hasChild">
    <rdfs:domain rdf:resource="http://ex.org/kin#Person"/>
    <rdfs:range rdf:resource="http://ex.org/kin#Person"/>
    <owl:inverseOf rdf:resource="http://ex.org/kin#hasParent"/>
  </owl:ObjectProperty>
</rdf:RDF>
"#,
    ),
    (
        "owx",
        r##"<?xml version="1.0"?>
<Ontology xmlns="http://www.w3.org/2002/07/owl#" xml:base="http://ex.org/kin" ontologyIRI="http://ex.org/kin">
  <Declaration><Class IRI="#Person"/></Declaration>
  <Declaration><ObjectProperty IRI="#knows"/></Declaration>
  <Declaration><ObjectProperty IRI="#ancestorOf"/></Declaration>
  <Declaration><ObjectProperty IRI="#hasParent"/></Declaration>
  <Declaration><ObjectProperty IRI="#hasChild"/></Declaration>
  <ObjectPropertyDomain><ObjectProperty IRI="#knows"/><Class IRI="#Person"/></ObjectPropertyDomain>
  <ObjectPropertyRange><ObjectProperty IRI="#knows"/><Class IRI="#Person"/></ObjectPropertyRange>
  <ObjectPropertyDomain><ObjectProperty IRI="#ancestorOf"/><Class IRI="#Person"/></ObjectPropertyDomain>
  <ObjectPropertyRange><ObjectProperty IRI="#ancestorOf"/><Class IRI="#Person"/></ObjectPropertyRange>
  <ObjectPropertyDomain><ObjectProperty IRI="#hasParent"/><Class IRI="#Person"/></ObjectPropertyDomain>
  <ObjectPropertyRange><ObjectProperty IRI="#hasParent"/><Class IRI="#Person"/></ObjectPropertyRange>
  <ObjectPropertyDomain><ObjectProperty IRI="#hasChild"/><Class IRI="#Person"/></ObjectPropertyDomain>
  <ObjectPropertyRange><ObjectProperty IRI="#hasChild"/><Class IRI="#Person"/></ObjectPropertyRange>
  <SymmetricObjectProperty><ObjectProperty IRI="#knows"/></SymmetricObjectProperty>
  <TransitiveObjectProperty><ObjectProperty IRI="#ancestorOf"/></TransitiveObjectProperty>
  <InverseObjectProperties><ObjectProperty IRI="#hasChild"/><ObjectProperty IRI="#hasParent"/></InverseObjectProperties>
</Ontology>
"##,
    ),
    (
        "ofn",
        r#"Prefix(:=<http://ex.org/kin#>)
Ontology(<http://ex.org/kin>
  Declaration(Class(:Person))
  Declaration(ObjectProperty(:knows))
  Declaration(ObjectProperty(:ancestorOf))
  Declaration(ObjectProperty(:hasParent))
  Declaration(ObjectProperty(:hasChild))
  ObjectPropertyDomain(:knows :Person) ObjectPropertyRange(:knows :Person)
  ObjectPropertyDomain(:ancestorOf :Person) ObjectPropertyRange(:ancestorOf :Person)
  ObjectPropertyDomain(:hasParent :Person) ObjectPropertyRange(:hasParent :Person)
  ObjectPropertyDomain(:hasChild :Person) ObjectPropertyRange(:hasChild :Person)
  SymmetricObjectProperty(:knows)
  TransitiveObjectProperty(:ancestorOf)
  InverseObjectProperties(:hasChild :hasParent)
)
"#,
    ),
    (
        "omn",
        r#"Prefix: : <http://ex.org/kin#>
Ontology: <http://ex.org/kin>
Class: Person
ObjectProperty: knows
    Domain: Person
    Range: Person
    Characteristics: Symmetric
ObjectProperty: ancestorOf
    Domain: Person
    Range: Person
    Characteristics: Transitive
ObjectProperty: hasParent
    Domain: Person
    Range: Person
ObjectProperty: hasChild
    Domain: Person
    Range: Person
    InverseOf: hasParent
"#,
    ),
    (
        "jsonld",
        r#"{"@context": {"ex": "http://ex.org/kin#",
  "owl": "http://www.w3.org/2002/07/owl#", "rdfs": "http://www.w3.org/2000/01/rdf-schema#"},
 "@graph": [
  {"@id": "ex:Person", "@type": "owl:Class"},
  {"@id": "ex:knows", "@type": ["owl:ObjectProperty", "owl:SymmetricProperty"],
   "rdfs:domain": {"@id": "ex:Person"}, "rdfs:range": {"@id": "ex:Person"}},
  {"@id": "ex:ancestorOf", "@type": ["owl:ObjectProperty", "owl:TransitiveProperty"],
   "rdfs:domain": {"@id": "ex:Person"}, "rdfs:range": {"@id": "ex:Person"}},
  {"@id": "ex:hasParent", "@type": "owl:ObjectProperty",
   "rdfs:domain": {"@id": "ex:Person"}, "rdfs:range": {"@id": "ex:Person"}},
  {"@id": "ex:hasChild", "@type": "owl:ObjectProperty",
   "rdfs:domain": {"@id": "ex:Person"}, "rdfs:range": {"@id": "ex:Person"},
   "owl:inverseOf": "ex:hasParent"}
 ]}
"#,
    ),
    (
        "yaml",
        r#"entity_types:
  - name: Person
    properties:
      name: {type: string}
relation_types:
  - {name: KNOWS, source: Person, target: Person}
  - {name: ANCESTOR_OF, source: Person, target: Person}
  - {name: HAS_PARENT, source: Person, target: Person}
  - {name: HAS_CHILD, source: Person, target: Person}
constraints:
  - {kind: symmetric, target: KNOWS}
  - {kind: Transitive, target: ANCESTOR_OF}
  - {kind: inverse, target: HAS_CHILD, params: {relation: HAS_PARENT}}
"#,
    ),
];

fn write(dir: &Path, name: &str, text: &str) -> PathBuf {
    let p = dir.join(name);
    std::fs::write(&p, text).unwrap();
    p
}

#[test]
fn every_owl_syntax_and_the_yaml_schema_read_the_three_rules_without_a_warning() {
    let dir = tempfile::tempdir().unwrap();
    for (ext, text) in KIN {
        let path = write(dir.path(), &format!("kin.{ext}"), text);
        let (s, w) = load_schema_with_warnings(&path).unwrap_or_else(|e| panic!("{ext}: {e}"));
        assert!(!w.iter().any(|w| names_a_rule(w)), "{ext}: {w:?}");
        assert!(w.is_empty(), "{ext}: {w:?}");
        assert_eq!(characteristics(&s), kin_rules(), "{ext}");
        assert!(s.relation_is("KNOWS", ConstraintKind::Symmetric), "{ext}");
        assert_eq!(s.inverses_of("HAS_PARENT"), ["HAS_CHILD"], "{ext}");
        assert_eq!(s.inverses_of("HAS_CHILD"), ["HAS_PARENT"], "{ext}");
    }
}

#[test]
fn an_inverse_of_an_anonymous_inverse_stays_a_warning() {
    let dir = tempfile::tempdir().unwrap();
    let ofn = write(
        dir.path(),
        "anon.ofn",
        r#"Prefix(:=<http://ex.org/kin#>)
Ontology(<http://ex.org/kin>
  Declaration(Class(:Person))
  Declaration(ObjectProperty(:hasParent))
  Declaration(ObjectProperty(:hasChild))
  ObjectPropertyDomain(:hasParent :Person) ObjectPropertyDomain(:hasChild :Person)
  InverseObjectProperties(:hasChild ObjectInverseOf(:hasParent))
)
"#,
    );
    let (s, w) = load_schema_with_warnings(&ofn).unwrap();
    assert!(characteristics(&s).is_empty(), "{:?}", s.constraints);
    assert!(w.iter().any(|w| w.contains("owl:inverseOf")), "{w:?}");
    // An inverse of a property the file never declares stays a warning too.
    let ttl = write(
        dir.path(),
        "ghost.ttl",
        "@prefix : <http://ex.org/kin#> . @prefix owl: <http://www.w3.org/2002/07/owl#> .
:Person a owl:Class . :hasChild a owl:ObjectProperty ; owl:inverseOf :ghost .",
    );
    let (s, w) = load_schema_with_warnings(&ttl).unwrap();
    assert!(characteristics(&s).is_empty(), "{:?}", s.constraints);
    assert!(
        w.iter().any(|w| w.contains("owl:inverseOf not read (1)")),
        "{w:?}"
    );
}

const PEOPLE: &str = r#"entity_types:
  - name: Person
    properties:
      name: {type: string}
  - name: Place
relation_types:
  - {name: KNOWS, source: Person, target: Person}
  - {name: ANCESTOR_OF, source: Person, target: Person}
  - {name: HAS_PARENT, source: Person, target: Person}
  - {name: HAS_CHILD, source: Person, target: Person}
  - {name: LIVES_IN, source: Person, target: Place}
  - {name: HOME_OF, source: Place, target: Person}
  - {name: SUB_KNOWS, source: Person, target: Person, subclass_of: KNOWS}
"#;

fn load_people(
    dir: &Path,
    name: &str,
    constraints: &str,
) -> Result<(OntologySchema, Vec<String>), String> {
    let path = write(dir, name, &format!("{PEOPLE}constraints:\n{constraints}"));
    load_schema_with_warnings(&path).map_err(|e| e.to_string())
}

#[test]
fn schema_load_refuses_contradictions_and_warns_about_dl_and_end_slips() {
    let dir = tempfile::tempdir().unwrap();
    let d = dir.path();
    // Errors.
    for (name, rules, want) in [
        (
            "sym-asym.yaml",
            "  - {kind: symmetric, target: KNOWS}\n  - {kind: asymmetric, target: KNOWS}\n",
            "cannot be both symmetric and asymmetric",
        ),
        // A sub-relation of an asymmetric relation is asymmetric too.
        (
            "sub-sym.yaml",
            "  - {kind: asymmetric, target: KNOWS}\n  - {kind: symmetric, target: SUB_KNOWS}\n",
            "'SUB_KNOWS' cannot be both symmetric and asymmetric",
        ),
        (
            "ghost.yaml",
            "  - {kind: inverse_of, target: HAS_CHILD, params: {relation: GHOST}}\n",
            "unknown relation type 'GHOST'",
        ),
        (
            "no-relation.yaml",
            "  - {kind: inverse_of, target: HAS_CHILD}\n",
            "params.relation must name the inverse relation type",
        ),
        (
            "on-entity.yaml",
            "  - {kind: transitive, target: Person}\n",
            "target must be a relation type",
        ),
    ] {
        let err = load_people(d, name, rules).expect_err(name);
        assert!(err.contains(want), "{name}: {err}");
    }
    // A symmetric parent with an asymmetric sub-relation is fine (only the parent holds
    // both ways), and neither characteristic is passed down to sub-relations.
    let (s, w) = load_people(
        d,
        "parent-sym.yaml",
        "  - {kind: symmetric, target: KNOWS}\n  - {kind: asymmetric, target: SUB_KNOWS}\n",
    )
    .unwrap();
    assert!(w.is_empty(), "{w:?}");
    assert!(!s.relation_is("SUB_KNOWS", ConstraintKind::Symmetric));

    // Warnings, not errors: a transitive relation with a single-valued cardinality (OWL 2
    // DL non-simple property), and an inverse whose ends are not swapped.
    let (_, w) = load_people(
        d,
        "trans-functional.yaml",
        "  - {kind: transitive, target: ANCESTOR_OF}\n  - {kind: cardinality, target: ANCESTOR_OF, params: {cardinality: many_to_one}}\n",
    )
    .unwrap();
    assert!(
        w.iter()
            .any(|w| w.contains("'ANCESTOR_OF' is transitive")
                && w.contains("cardinality many_to_one")),
        "{w:?}"
    );
    let (s, w) = load_people(
        d,
        "ends.yaml",
        "  - {kind: inverse_of, target: LIVES_IN, params: {relation: HOME_OF}}\n  - {kind: inverse_of, target: LIVES_IN, params: {relation: HAS_CHILD}}\n",
    )
    .unwrap();
    assert_eq!(s.inverses_of("LIVES_IN"), ["HOME_OF", "HAS_CHILD"]);
    assert_eq!(w.len(), 1, "{w:?}");
    assert!(
        w[0].contains("'LIVES_IN' (Person -> Place) is the inverse of 'HAS_CHILD'")
            && w[0].contains("not swapped"),
        "{w:?}"
    );
    // The same contradiction stated in OWL is refused as well.
    let ttl = write(
        d,
        "sym-asym.ttl",
        "@prefix : <http://ex.org/kin#> . @prefix owl: <http://www.w3.org/2002/07/owl#> .
:Person a owl:Class . :knows a owl:SymmetricProperty , owl:AsymmetricProperty .",
    );
    let err = load_schema_with_warnings(&ttl).unwrap_err().to_string();
    assert!(err.contains("both symmetric and asymmetric"), "{err}");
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

/// `extract --offline -f <format> --schema <schema>` over a two-row CSV.
fn extract_as(dir: &Path, schema: &Path, format: &str) -> String {
    let csv = write(dir, "people.csv", "name\nAda\nBen\n");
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

#[test]
fn turtle_json_ld_property_graph_and_aom_outputs_carry_the_rules_and_read_back() {
    let dir = tempfile::tempdir().unwrap();
    let d = dir.path();
    let schema = write(
        d,
        "people.yaml",
        &format!(
            "{PEOPLE}constraints:\n  - {{kind: symmetric, target: KNOWS}}\n  - {{kind: transitive, target: ANCESTOR_OF}}\n  - {{kind: inverse_of, target: HAS_CHILD, params: {{relation: HAS_PARENT}}}}\n  - {{kind: inverse_of, target: HAS_PARENT, params: {{relation: HAS_CHILD}}}}\n  - {{kind: inverse_of, target: LIVES_IN, params: {{relation: HOME_OF}}}}\n"
        ),
    );
    let (reference, w) = load_schema_with_warnings(&schema).unwrap();
    assert!(w.is_empty(), "{w:?}");
    // Stated both ways, one pair: written once, so it reads back once.
    let mut want = characteristics(&reference);
    want.retain(|(_, t, _)| t != "HAS_PARENT");
    assert_eq!(want.len(), 4, "{want:?}");

    let v = "urn:ontology-anything:vocab:";
    for (format, ext) in [
        ("turtle", "ttl"),
        ("json_ld", "jsonld"),
        ("property_graph", "json"),
        ("auto_ontology_mcp", "json"),
    ] {
        let text = extract_as(d, &schema, format);
        match format {
            "turtle" => {
                let t = ontology_engine::schema::turtle::parse_triples(&text).expect("Turtle");
                let has = |s: &str, p: &str, o: &str| {
                    t.iter().any(|(a, b, c)| a == s && b == p && c == o)
                };
                let ty = "http://www.w3.org/1999/02/22-rdf-syntax-ns#type";
                assert!(
                    has(&format!("{v}knows"), ty, &format!("{OWL}SymmetricProperty")),
                    "{text}"
                );
                assert!(
                    has(
                        &format!("{v}ancestor_of"),
                        ty,
                        &format!("{OWL}TransitiveProperty")
                    ),
                    "{text}"
                );
                assert!(
                    has(
                        &format!("{v}has_child"),
                        &format!("{OWL}inverseOf"),
                        &format!("{v}has_parent")
                    ),
                    "{text}"
                );
                assert!(
                    !has(
                        &format!("{v}has_parent"),
                        &format!("{OWL}inverseOf"),
                        &format!("{v}has_child")
                    ),
                    "{text}"
                );
                // Sub-relations do not inherit the characteristics.
                assert!(
                    !has(
                        &format!("{v}sub_knows"),
                        ty,
                        &format!("{OWL}SymmetricProperty")
                    ),
                    "{text}"
                );
            }
            "json_ld" => {
                let doc: Value = serde_json::from_str(&text).unwrap();
                let node = |id: &str| {
                    doc["@graph"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .find(|n| n["@id"] == json!(id))
                        .cloned()
                        .unwrap_or_else(|| panic!("no {id}: {text}"))
                };
                assert!(node(&format!("{v}knows"))["@type"]
                    .as_array()
                    .unwrap()
                    .contains(&json!("owl:SymmetricProperty")));
                assert!(node(&format!("{v}ancestor_of"))["@type"]
                    .as_array()
                    .unwrap()
                    .contains(&json!("owl:TransitiveProperty")));
                assert_eq!(
                    node(&format!("{v}has_child"))["owl:inverseOf"],
                    json!([{"@id": format!("{v}has_parent")}])
                );
            }
            "property_graph" => {
                let doc: Value = serde_json::from_str(&text).unwrap();
                let kinds: Vec<&str> = doc["schema"]["constraints"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .filter_map(|c| c["kind"].as_str())
                    .collect();
                for k in ["symmetric", "transitive", "inverse_of"] {
                    assert!(kinds.contains(&k), "{k}: {kinds:?}");
                }
            }
            _ => {
                let doc: Value = serde_json::from_str(&text).unwrap();
                let person = doc["entities"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .find(|e| e["name"] == "Person")
                    .expect("define_entity Person");
                let rules = person["ontology"]["constraints"].as_array().unwrap();
                assert!(
                    rules.contains(&json!({"kind": "symmetric", "target": "KNOWS"})),
                    "{rules:?}"
                );
                let place = doc["entities"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .find(|e| e["name"] == "Place")
                    .expect("define_entity Place");
                assert!(
                    place["ontology"]["constraints"]
                        .as_array()
                        .is_none_or(|r| !r.iter().any(|c| c["target"] == "LIVES_IN")),
                    "{place}"
                );
                let warnings = doc["meta"]["warnings"].to_string();
                assert!(
                    !warnings.contains("symmetric") && !warnings.contains("inverse_of"),
                    "{warnings}"
                );
            }
        }
        // Read back through `--schema` (a property_graph output's `schema` object): the
        // same rules, no warning about them.
        let text = if format == "property_graph" {
            let doc: Value = serde_json::from_str(&text).unwrap();
            doc["schema"].to_string()
        } else {
            text
        };
        let back_path = write(d, &format!("back-{format}.{ext}"), &text);
        let (back, w) =
            load_schema_with_warnings(&back_path).unwrap_or_else(|e| panic!("{format}: {e}"));
        assert!(!w.iter().any(|w| names_a_rule(w)), "{format}: {w:?}");
        let mut got = characteristics(&back);
        got.retain(|(_, t, _)| t != "HAS_PARENT");
        assert_eq!(got, want, "{format}");
        assert_eq!(back.inverses_of("HAS_PARENT"), ["HAS_CHILD"], "{format}");
    }

    // Formats with no place for them name each rule as lost; Turtle and JSON-LD keep them.
    // neo4j_csv holds them only in `extensions.custom` of its `schema.ogs.json`, which
    // Neo4j does not read, so they are `info` losses that say where they are (MOL-122).
    let ir = ir_of(reference);
    for format in [OutputFormat::GraphMl, OutputFormat::Mermaid] {
        let r = compute_loss_report(&ir, format, &serialize_ir(&ir, format));
        for f in ["symmetric", "transitive", "inverse_of"] {
            assert!(
                r.losses.iter().any(|l| l.feature == f),
                "{}: {f} not listed: {r:?}",
                format.as_str()
            );
        }
        let inv = r.losses.iter().find(|l| l.feature == "inverse_of").unwrap();
        assert_eq!(inv.count, 2, "{r:?}");
    }
    let r = compute_loss_report(
        &ir,
        OutputFormat::Neo4jCsv,
        &serialize_ir(&ir, OutputFormat::Neo4jCsv),
    );
    for f in ["symmetric", "transitive", "inverse_of"] {
        let loss = r.losses.iter().find(|l| l.feature == f);
        assert!(
            loss.is_some_and(|l| l.severity == "info"
                && l.reason.contains("extensions.custom.ontology_anything")),
            "neo4j_csv: {f}: {r:?}"
        );
        assert!(!r.preserved_features.contains(&f.to_string()), "{r:?}");
    }
    for format in [
        OutputFormat::Turtle,
        OutputFormat::JsonLd,
        OutputFormat::PropertyGraph,
    ] {
        let r = compute_loss_report(&ir, format, &serialize_ir(&ir, format));
        for f in ["symmetric", "transitive", "inverse_of"] {
            assert!(
                r.preserved_features.contains(&f.to_string()),
                "{}: {f}: {r:?}",
                format.as_str()
            );
        }
    }
}

/// Copies of Meta Ontology Lean's `Tests/data/reasoner-gap` ontologies (commit 2e759b67,
/// MOL-100): each loads through `--schema` with every symmetric and transitive property
/// read, and the Turtle this engine writes for MOL declares them again.
#[test]
fn meta_ontology_lean_reasoner_gap_files_load_with_their_characteristics() {
    let dir =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/meta_ontology/reasoner-gap");
    let sym = |t: &str| ("symmetric".to_string(), t.to_string(), Value::Null);
    let trans = |t: &str| ("transitive".to_string(), t.to_string(), Value::Null);
    for (file, want) in [
        ("back-allval-inverse.nt", vec![sym("P0")]),
        ("self-loop.nt", vec![sym("P1"), sym("P2"), trans("P2")]),
        ("trans-value-chain.nt", vec![trans("P1")]),
    ] {
        let (s, w) =
            load_schema_with_warnings(&dir.join(file)).unwrap_or_else(|e| panic!("{file}: {e}"));
        assert!(!w.iter().any(|w| names_a_rule(w)), "{file}: {w:?}");
        assert_eq!(characteristics(&s), want, "{file}");
        let ttl = serialize_ir(&ir_of(s), OutputFormat::Turtle);
        let ttl = ttl.as_str().map(str::to_string).unwrap_or_else(|| {
            ontology_engine::serializer::envelope_content(&ttl)
                .map(|(_, c)| c.to_string())
                .expect("Turtle text")
        });
        let back = ontology_engine::schema::turtle::schema_from_turtle_with_warnings(&ttl)
            .unwrap_or_else(|e| panic!("{file}: {e}"));
        assert_eq!(characteristics(&back.0), want, "{file}: {ttl}");
    }
}

/// Every constraint as `(kind, target, params)` (absent params as `null`) plus each relation
/// type's `disjoint_with`, sorted: the rule set a schema states.
fn rule_set(s: &OntologySchema) -> Vec<(String, String, Value)> {
    let mut out: Vec<(String, String, Value)> = s
        .constraints
        .iter()
        .map(|c| {
            let p = match &c.params {
                Value::Object(m) if m.is_empty() => Value::Null,
                p => p.clone(),
            };
            (c.kind.clone(), c.target.clone(), p)
        })
        .chain(
            s.relation_types
                .iter()
                .filter(|r| !r.disjoint_with.is_empty())
                .map(|r| {
                    (
                        "disjoint_with".to_string(),
                        r.name.clone(),
                        json!(r.disjoint_with),
                    )
                }),
        )
        .collect();
    out.sort_by_key(|(k, t, p)| format!("{k} {t} {p}"));
    out
}

/// Meta Ontology Lean's `export --to ontology-anything` (commit d78686c6, MOL-116) of its
/// pinned copy of this engine's kinship output: `--schema` reads every characteristic it
/// writes back with no warning, and a `property_graph` extraction with that schema states
/// the same rules again.
#[test]
fn meta_ontology_lean_export_reads_every_characteristic_and_round_trips() {
    let fixture = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/meta_ontology/relation_characteristics/concepts.json");
    let (s, w) = load_schema_with_warnings(&fixture).unwrap();
    assert!(w.is_empty(), "{w:?}");
    // The rules as the fixture states them (MOL contracts/README.md, Contract 1.3).
    let want: Vec<(String, String, Value)> = vec![
        ("asymmetric".into(), "HAS_PARENT".into(), Value::Null),
        (
            "disjoint_with".into(),
            "HAS_PARENT".into(),
            json!(["HAS_SPOUSE"]),
        ),
        (
            "inverse_of".into(),
            "HAS_CHILD".into(),
            json!({"relation": "HAS_PARENT"}),
        ),
        ("irreflexive".into(), "HAS_PARENT".into(), Value::Null),
        (
            "property_chain".into(),
            "HAS_GREAT_UNCLE".into(),
            json!({"chain": ["HAS_PARENT", "HAS_PARENT", "HAS_BROTHER"]}),
        ),
        (
            "property_chain".into(),
            "HAS_UNCLE".into(),
            json!({"chain": ["HAS_PARENT", "HAS_BROTHER"]}),
        ),
        ("symmetric".into(), "KNOWS".into(), Value::Null),
        ("transitive".into(), "ANCESTOR_OF".into(), Value::Null),
        ("unique".into(), "Person.name".into(), Value::Null),
    ];
    assert_eq!(rule_set(&s), want);
    assert_eq!(s.inverses_of("HAS_PARENT"), ["HAS_CHILD"]);
    assert!(s.are_relations_disjoint("HAS_PARENT", "HAS_SPOUSE"));

    let dir = tempfile::tempdir().unwrap();
    let d = dir.path();
    let text = extract_as(d, &fixture, "property_graph");
    let doc: Value = serde_json::from_str(&text).unwrap();
    let back_path = write(d, "back.json", &doc["schema"].to_string());
    let (back, w) = load_schema_with_warnings(&back_path).unwrap();
    assert!(w.is_empty(), "{w:?}");
    assert_eq!(rule_set(&back), want, "{text}");
}
