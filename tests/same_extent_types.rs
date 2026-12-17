//! `meta.same_extent_types` in `property_graph`: entity types whose cases (entities of
//! the type or of a `subclass_of` descendant) are the same set. Meta Ontology Lean
//! MOL-129 (`90166bb1`) withholds a 'same' mapping as `unconfirmed` / `indistinguishable`
//! when such a rival class passes every check in its place, unless only one of the two
//! has an `iri` or `same_as` (match-rules Amendment 1). The trilogy's group B fixture is
//! the case that made the rule: `Staff` has no entity of its own, `Employee` is a
//! `subclass_of: Staff`, and only Employee's `iri` tells them apart.
//!
//! Every expected value is counted by hand from the fixture files.

use std::path::Path;
use std::process::Command;

use serde_json::{json, Value};

const CREW_SCHEMA: &str = "entity_types:
  - name: Crew
    properties:
      name: { type: string, required: true }
    keys: [name]
  - name: Deckhand
    subclass_of: Crew
    properties:
      name: { type: string, required: true }
    keys: [name]
  - name: Ship
    properties:
      name: { type: string, required: true }
    keys: [name]
relation_types:
  - { name: SERVES_ON, source: Deckhand, target: Ship, cardinality: many_to_one }
  - { name: COMMANDS, source: Crew, target: Ship, cardinality: one_to_one }
";

/// Three deckhands, two ships, no entity typed `Crew` itself.
const DECKHANDS_ONLY: &str = "deckhand,ship\nAda Park,Sea Lark\nBo Lin,Sea Lark\nCy Moss,Gull\n";

/// `ontology-anything extract <csv> --schema <schema> -f property_graph --offline`:
/// the document and stderr.
fn extract(dir: &Path, csv: &str, schema: &str) -> (Value, String) {
    let res = Command::new(env!("CARGO_BIN_EXE_ontology-anything"))
        .current_dir(dir)
        .env_remove("OPENROUTER_API_KEY")
        .env_remove("ONTOLOGY_CONFIG")
        .env_remove("ONTOLOGY_DEFAULT_STRATEGY")
        .env_remove("RUST_LOG")
        .args(["extract", csv, "--schema", schema])
        .args(["-f", "property_graph", "--offline"])
        .output()
        .expect("ontology-anything runs");
    let stderr = String::from_utf8_lossy(&res.stderr).into_owned();
    assert!(res.status.success(), "{stderr}");
    let doc = serde_json::from_slice(&res.stdout).expect("property_graph JSON on stdout");
    (doc, stderr)
}

/// Writes `csv` and `schema` into a fresh folder and extracts them.
fn extract_written(csv: &str, schema: &str) -> (Value, String) {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("in.csv"), csv).unwrap();
    std::fs::write(dir.path().join("in.schema.yaml"), schema).unwrap();
    extract(dir.path(), "in.csv", "in.schema.yaml")
}

fn warnings(doc: &Value) -> Vec<String> {
    doc["meta"]["warnings"]
        .as_array()
        .map(|w| {
            w.iter()
                .filter_map(|s| s.as_str().map(String::from))
                .collect()
        })
        .unwrap_or_default()
}

fn entity_type<'a>(doc: &'a Value, name: &str) -> &'a Value {
    doc["schema"]["entity_types"]
        .as_array()
        .unwrap()
        .iter()
        .find(|t| t["name"] == name)
        .unwrap_or_else(|| panic!("no entity type {name}"))
}

/// (a) Group B: four employees, each also a Staff; only Employee has an `iri`.
#[test]
fn group_b_staff_and_employee_are_told_apart_by_iri() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/property_graph");
    let (doc, stderr) = extract(&dir, "team.csv", "team.schema.yaml");
    assert_eq!(
        doc["meta"]["same_extent_types"],
        json!([{"types": ["Employee", "Staff"], "entities": 4, "told_apart_by": "iri"}])
    );
    let employee = entity_type(&doc, "Employee");
    assert_eq!(employee["iri"], "https://schema.org/Person");
    assert_eq!(employee["iri_source"], "user");
    assert!(entity_type(&doc, "Staff").get("iri").is_none());
    assert_eq!(doc["meta"]["contract_version"], "1.5");
    let said = warnings(&doc)
        .into_iter()
        .find(|w| w.contains("Employee and Staff"))
        .expect("a warning names the pair");
    assert!(said.contains("iri"), "{said}");
    assert!(stderr.contains("Employee and Staff"), "{stderr}");
}

/// (b) A parent with one entity of its own has cases its child lacks: no pair.
#[test]
fn a_parent_with_its_own_entity_is_no_pair() {
    let csv = "deckhand,ship,crew\nAda Park,Sea Lark,Di Ray\nBo Lin,Gull,Ed Fox\n";
    let (doc, _) = extract_written(csv, CREW_SCHEMA);
    let crew = doc["entities"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|e| e["type"] == "Crew")
        .count();
    assert_eq!(crew, 2);
    assert!(doc["meta"].get("same_extent_types").is_none());
}

/// (c) Same cases and neither type has an `iri` or `same_as`: null, and MOL's
/// `indistinguishable` is said in `meta.warnings` and on stderr.
#[test]
fn same_cases_without_iri_or_same_as_are_null_and_warned() {
    let (doc, stderr) = extract_written(DECKHANDS_ONLY, CREW_SCHEMA);
    assert_eq!(
        doc["meta"]["same_extent_types"],
        json!([{"types": ["Crew", "Deckhand"], "entities": 3, "told_apart_by": null}])
    );
    let said = warnings(&doc)
        .into_iter()
        .find(|w| w.contains("Crew and Deckhand"))
        .expect("a warning names the pair");
    assert!(said.contains("indistinguishable"), "{said}");
    assert!(said.contains("iri or same_as"), "{said}");
    assert!(stderr.contains("indistinguishable"), "{stderr}");
}

/// A `same_as` on only one of the two tells them apart when neither has an `iri`.
#[test]
fn same_as_on_one_side_tells_them_apart() {
    let schema = CREW_SCHEMA.replace(
        "    subclass_of: Crew\n",
        "    subclass_of: Crew\n    same_as: [\"http://example.org/Sailor\"]\n",
    );
    let (doc, _) = extract_written(DECKHANDS_ONLY, &schema);
    assert_eq!(
        doc["meta"]["same_extent_types"],
        json!([{"types": ["Crew", "Deckhand"], "entities": 3, "told_apart_by": "same_as"}])
    );
}

/// A schema that says the two are one class (a `same_as` naming the other) is no pair.
#[test]
fn types_the_schema_declares_the_same_are_no_pair() {
    let schema = CREW_SCHEMA.replace(
        "    subclass_of: Crew\n",
        "    subclass_of: Crew\n    same_as: [Crew]\n",
    );
    let (doc, _) = extract_written(DECKHANDS_ONLY, &schema);
    assert!(doc["meta"].get("same_extent_types").is_none());
}

/// (d) No such pair: no key and no warning, so the document is what it was before.
#[test]
fn no_pair_writes_no_key() {
    let schema = CREW_SCHEMA.replace("    subclass_of: Crew\n", "");
    let (doc, stderr) = extract_written(DECKHANDS_ONLY, &schema);
    assert!(doc["meta"].get("same_extent_types").is_none());
    assert!(warnings(&doc).iter().all(|w| !w.contains("same")));
    assert!(!stderr.contains("same_extent_types"), "{stderr}");
}
