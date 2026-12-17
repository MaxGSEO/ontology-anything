//! `--schema` reads LinkML. `tests/fixtures/linkml/team.linkml.yaml` uses classes, `is_a`,
//! `mixins`, `slots`, `attributes`, `slot_usage`, ranges (types, enums and classes),
//! `required`, `identifier`, `multivalued`, `pattern` and `minimum_value`; `team.schema.yaml`
//! states the same schema in this engine's YAML, written by hand from LinkML's rules. Both
//! must load to the same schema and extract `examples/team.csv` alike, and whatever LinkML
//! states that the schema cannot hold must come back as a warning, never be dropped.

use serde_json::Value;
use std::path::{Path, PathBuf};
use std::process::Command;

use ontology_engine::cli::load_schema_with_warnings;
use ontology_engine::schema::load::{detect, schema_from_text, SchemaFormat};
use ontology_engine::schema::ExtractionOptions;

const DIR: &str = "tests/fixtures/linkml";

fn path(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join(DIR).join(name)
}

/// `extract examples/team.csv --offline -m strict -f property_graph --schema <schema>`.
fn extract(schema: &Path) -> (Value, String) {
    let out = Command::new(env!("CARGO_BIN_EXE_ontology-anything"))
        .current_dir(env!("CARGO_MANIFEST_DIR"))
        .env_remove("OPENROUTER_API_KEY")
        .env_remove("ONTOLOGY_CONFIG")
        .env_remove("ONTOLOGY_DEFAULT_STRATEGY")
        .env_remove("RUST_LOG")
        .args(["extract", "examples/team.csv", "--offline", "-m", "strict"])
        .args(["-f", "property_graph", "--schema"])
        .arg(schema)
        .output()
        .unwrap();
    let stderr = String::from_utf8_lossy(&out.stderr).to_string();
    assert!(out.status.success(), "{}: {stderr}", schema.display());
    (serde_json::from_slice(&out.stdout).unwrap(), stderr)
}

/// What LinkML states that the schema has no place for, as the loader must say it.
const FIXTURE_WARNINGS: &[&str] = &[
    "LinkML schema: schema key not read (1): title",
    "LinkML schema: mixin class `description` not read (1): Named",
    "LinkML schema: abstract not read (1): Agent",
    "LinkML schema: permissible value `description` not read (1): Seniority.senior",
    "LinkML schema: `multivalued` on a value slot (read as one value) not read (1): Project.tags",
];

#[test]
fn linkml_fixture_extracts_like_the_yaml_schema() {
    let raw = std::fs::read_to_string(path("team.linkml.yaml")).unwrap();
    assert_eq!(detect(&raw, "yaml"), SchemaFormat::LinkMl);
    let (linkml, warnings) = load_schema_with_warnings(&path("team.linkml.yaml")).unwrap();
    let (yaml, yaml_warnings) = load_schema_with_warnings(&path("team.schema.yaml")).unwrap();
    assert!(yaml_warnings.is_empty(), "{yaml_warnings:?}");
    assert_eq!(linkml, yaml, "the LinkML schema differs from its YAML");
    assert_eq!(warnings, FIXTURE_WARNINGS);

    let (from_linkml, _) = extract(&path("team.linkml.yaml"));
    let (from_yaml, _) = extract(&path("team.schema.yaml"));
    let people = from_yaml["entities"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|e| e["type"] == "Person")
        .count();
    assert!(people >= 4, "{from_yaml}");
    assert!(!from_yaml["relations"].as_array().unwrap().is_empty());
    for key in [
        "schema",
        "entities",
        "relations",
        "proposed_extensions",
        "source",
    ] {
        assert_eq!(from_linkml[key], from_yaml[key], "`{key}` differs");
    }
}

#[test]
fn unmapped_linkml_rules_reach_stderr_and_meta_warnings() {
    let (out, stderr) = extract(&path("team.linkml.yaml"));
    let meta = out["meta"]["warnings"].to_string();
    for w in FIXTURE_WARNINGS {
        assert!(stderr.contains(w), "stderr lacks `{w}`: {stderr}");
        assert!(meta.contains(w), "meta lacks `{w}`: {meta}");
    }
}

/// One LinkML rule each that the schema cannot hold, and the warning it must give.
const UNREAD: &[(&str, &str)] = &[
    (
        "classes:\n  A:\n    tree_root: true\n",
        "class `tree_root` not read (1): A",
    ),
    (
        "classes:\n  A:\n    slots: [b]\n  B: {}\nslots:\n  b: {range: B, inlined: true}\n",
        "slot `inlined` not read (1): A.b",
    ),
    (
        "classes:\n  A:\n    slots: [n]\nslots:\n  n: {range: string, slot_uri: 'ex:n'}\n",
        "`slot_uri` on a value slot not read (1): A.n",
    ),
    (
        "classes:\n  A:\n    slots: [t]\nslots:\n  t: {range: time}\n",
        "range with no property type (read as string) not read (1): A.t: time",
    ),
    (
        "classes:\n  A:\n    slots: [v]\nslots:\n  v: {any_of: [{range: string}, {range: integer}]}\n",
        "`any_of` / `exactly_one_of` range not read (1): A.v",
    ),
    (
        "classes:\n  A:\n    slots: [a, b]\n    unique_keys:\n      ab: {unique_key_slots: [a, b]}\nslots:\n  a: {}\n  b: {}\n",
        "`unique_keys` over several slots not read (1): A.ab",
    ),
    (
        "imports: [linkml:types, core]\nclasses:\n  A: {}\n",
        "import (not fetched) not read (1): core",
    ),
    (
        "classes:\n  A: {}\nslots:\n  lonely: {range: string}\n",
        "slot used by no class not read (1): lonely",
    ),
    (
        "classes:\n  A: {}\nenums:\n  E:\n    permissible_values: {x: {meaning: 'ex:X'}}\n",
        "enum used by no slot not read (1): E",
    ),
    (
        "classes:\n  A:\n    slots: [e]\nslots:\n  e: {range: E}\nenums:\n  E:\n    permissible_values: {x: {meaning: 'ex:X'}}\n",
        "permissible value `meaning` not read (1): E.x",
    ),
    (
        "classes:\n  A:\n    slots: [k]\nslots:\n  k: {range: Code}\ntypes:\n  Code: {typeof: string, pattern: '^[A-Z]+$'}\n",
        "type `pattern` not read (1): Code",
    ),
];

#[test]
fn each_unmapped_linkml_rule_is_a_warning() {
    for (body, want) in UNREAD {
        let doc = format!("id: https://example.org/x\nname: x\n{body}");
        let (_, w, format) =
            schema_from_text(&doc, "yaml").unwrap_or_else(|e| panic!("{body}: {e}"));
        assert_eq!(format, SchemaFormat::LinkMl, "{body}");
        let want = format!("LinkML schema: {want}");
        assert!(w.contains(&want), "{body}: expected `{want}`, got {w:?}");
    }
}

#[test]
fn linkml_relation_slots_carry_their_rules() {
    let doc = r#"
id: https://example.org/kin
name: kin
prefixes:
  ex: https://example.org/kin/
classes:
  Person:
    slots: [id, parent_of, child_of, knows, ancestor_of, friends]
slots:
  id: {identifier: true}
  parent_of:
    range: Person
    multivalued: true
    inverse: child_of
    asymmetric: true
    irreflexive: true
    slot_uri: ex:parentOf
    exact_mappings: [ex:hasChild]
    maximum_cardinality: 12
  child_of: {range: Person, multivalued: true}
  knows: {range: Person, multivalued: true, symmetric: true}
  ancestor_of: {range: Person, multivalued: true, transitive: true}
  friends: {is_a: knows, range: Person, multivalued: true}
"#;
    let (s, w, _) = schema_from_text(doc, "yaml").unwrap();
    assert!(w.is_empty(), "{w:?}");
    let rel = |n: &str| s.relation_types.iter().find(|r| r.name == n).unwrap();
    let p = rel("PARENT_OF");
    assert_eq!(p.cardinality.as_deref(), Some("many_to_many"));
    assert_eq!(p.iri.as_deref(), Some("https://example.org/kin/parentOf"));
    assert_eq!(p.same_as, ["https://example.org/kin/hasChild"]);
    assert_eq!(rel("FRIENDS").subclass_of.as_deref(), Some("KNOWS"));
    let rules: Vec<(String, String, Value)> = s
        .constraints
        .iter()
        .map(|c| (c.kind.clone(), c.target.clone(), c.params.clone()))
        .collect();
    for want in [
        (
            "inverse_of",
            "PARENT_OF",
            serde_json::json!({"relation": "CHILD_OF"}),
        ),
        ("asymmetric", "PARENT_OF", Value::Null),
        ("irreflexive", "PARENT_OF", Value::Null),
        ("symmetric", "KNOWS", Value::Null),
        ("transitive", "ANCESTOR_OF", Value::Null),
        (
            "relation_count",
            "Person",
            serde_json::json!({"relation": "PARENT_OF", "max": 12}),
        ),
    ] {
        let want = (want.0.to_string(), want.1.to_string(), want.2);
        assert!(rules.contains(&want), "{want:?} not in {rules:?}");
    }
    assert_eq!(s.entity_types[0].keys, ["id"]);
}

/// A slot two unrelated classes use is one relation type whose source is their nearest
/// common parent, or `*` with a warning.
#[test]
fn a_slot_shared_by_classes_is_one_relation() {
    let doc = r#"
id: https://example.org/s
name: s
classes:
  Thing: {}
  Place: {}
  Person: {is_a: Thing, slots: [lives_in]}
  Robot: {is_a: Thing, slots: [lives_in]}
  Ghost: {slots: [haunts]}
  House: {slots: [haunts]}
slots:
  lives_in: {range: Place}
  haunts: {range: House}
"#;
    let (s, w, _) = schema_from_text(doc, "yaml").unwrap();
    let rel = |n: &str| s.relation_types.iter().find(|r| r.name == n).unwrap();
    assert_eq!(rel("LIVES_IN").source, "Thing");
    assert_eq!(rel("HAUNTS").source, "*");
    assert!(
        w.iter()
            .any(|w| w
                == "LinkML schema: relation 'HAUNTS' widened source to '*' from [Ghost, House]"),
        "{w:?}"
    );
}

#[test]
fn http_and_grpc_options_read_linkml_text_and_json() {
    let raw = std::fs::read_to_string(path("team.linkml.yaml")).unwrap();
    let want = load_schema_with_warnings(&path("team.schema.yaml"))
        .unwrap()
        .0;
    let opts = serde_json::json!({ "schema_mode": "strict", "ontology_schema": raw });
    let o = ExtractionOptions::parse(&opts.to_string()).unwrap();
    assert_eq!(o.ontology_schema.as_ref(), Some(&want));
    for w in FIXTURE_WARNINGS {
        assert!(
            o.schema_warnings.iter().any(|x| x == w),
            "{w}: {:?}",
            o.schema_warnings
        );
    }
    // The same document as a JSON object.
    let doc: Value = serde_yaml::from_str(&raw).unwrap();
    let opts = serde_json::json!({ "schema_mode": "strict", "ontology_schema": doc });
    let o = ExtractionOptions::parse(&opts.to_string()).unwrap();
    let got = o.ontology_schema.unwrap();
    let names = |s: &ontology_engine::schema::OntologySchema| {
        let mut n: Vec<String> = s.entity_types.iter().map(|e| e.name.clone()).collect();
        n.sort();
        n
    };
    assert_eq!(names(&got), names(&want));
    assert_eq!(got.relation_types.len(), want.relation_types.len());
    assert_eq!(
        detect(&serde_json::to_string(&doc).unwrap(), "json"),
        SchemaFormat::LinkMl
    );
}
