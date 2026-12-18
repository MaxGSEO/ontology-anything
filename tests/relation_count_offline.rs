//! `relation_count` on files read without a model (graphs, tables joined by foreign key):
//! relations above `max` go to `held` as `conflict` with the rule's code and message, and
//! entities below `min` stay and are counted in `meta.warnings`. Offline: no API key, no
//! network, no model call.

use std::path::Path;
use std::process::Command;

use serde_json::Value;

/// `nodes` are `(id, type, name)`, `edges` `(source, target, label, valid_from, valid_until)`.
fn graphml(nodes: &[(&str, &str, &str)], edges: &[(&str, &str, &str, &str, &str)]) -> String {
    let mut s = String::from(
        r#"<?xml version="1.0" encoding="UTF-8"?>
<graphml xmlns="http://graphml.graphdrawing.org/xmlns">
  <key id="t" for="node" attr.name="type" attr.type="string"/>
  <key id="n" for="node" attr.name="name" attr.type="string"/>
  <key id="a" for="node" attr.name="age" attr.type="string"/>
  <key id="l" for="edge" attr.name="label" attr.type="string"/>
  <key id="f" for="edge" attr.name="valid_from" attr.type="string"/>
  <key id="u" for="edge" attr.name="valid_until" attr.type="string"/>
  <graph id="G" edgedefault="directed">
"#,
    );
    for (id, ty, name) in nodes {
        s += &format!(
            "    <node id=\"{id}\"><data key=\"t\">{ty}</data><data key=\"n\">{name}</data></node>\n"
        );
    }
    for (a, b, l, from, until) in edges {
        s += &format!("    <edge source=\"{a}\" target=\"{b}\"><data key=\"l\">{l}</data>");
        for (k, v) in [("f", from), ("u", until)] {
            if !v.is_empty() {
                s += &format!("<data key=\"{k}\">{v}</data>");
            }
        }
        s += "</edge>\n";
    }
    s + "  </graph>\n</graphml>\n"
}

fn extract(dir: &Path, input: &str, mode: &str, extra: &[&str]) -> Value {
    let out = Command::new(env!("CARGO_BIN_EXE_ontology-anything"))
        .current_dir(dir)
        .env_remove("OPENROUTER_API_KEY")
        .env_remove("ONTOLOGY_CONFIG")
        .env_remove("ONTOLOGY_DEFAULT_STRATEGY")
        .env_remove("RUST_LOG")
        .args(["extract", input, "--schema", "schema.yaml", "--offline"])
        .args(["-f", "property_graph", "-m", mode])
        .args(extra)
        .output()
        .expect("binary runs");
    assert!(
        matches!(out.status.code(), Some(0 | 3)),
        "{input} -m {mode} failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let doc: Value = serde_json::from_slice(&out.stdout).expect("JSON result");
    assert_eq!(doc["meta"]["ai_calls"], 0, "no model is called");
    doc
}

fn list<'a>(v: &'a Value, key: &str) -> &'a [Value] {
    v[key].as_array().map_or(&[], Vec::as_slice)
}

fn warnings(doc: &Value) -> Vec<&str> {
    list(&doc["meta"], "warnings")
        .iter()
        .filter_map(Value::as_str)
        .collect()
}

/// The lines about entities below a `relation_count` minimum.
fn below_min(doc: &Value) -> Vec<&str> {
    warnings(doc)
        .into_iter()
        .filter(|w| w.contains("minimum"))
        .collect()
}

/// `(relation name, reason, code, message)` of every held relation.
fn held(doc: &Value) -> Vec<(&str, &str, &str, &str)> {
    list(doc, "held")
        .iter()
        .filter(|h| h["kind"] == "relation")
        .map(|h| {
            (
                h["name"].as_str().unwrap_or(""),
                h["reason"].as_str().unwrap_or(""),
                h["detail"]["code"].as_str().unwrap_or(""),
                h["detail"]["message"].as_str().unwrap_or(""),
            )
        })
        .collect()
}

const LEADS: &str = "
entity_types:
  - {name: Lead, properties: {name: string}}
  - {name: Team, properties: {name: string}}
relation_types:
  - {name: RUNS, source: Lead, target: Team}
constraints:
";

fn setup(schema: &str, files: &[(&str, &str)]) -> tempfile::TempDir {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("schema.yaml"), schema).unwrap();
    for (name, text) in files {
        let p = dir.path().join(name);
        std::fs::create_dir_all(p.parent().unwrap()).unwrap();
        std::fs::write(p, text).unwrap();
    }
    dir
}

#[test]
fn graph_relations_above_max_are_held_as_conflict() {
    let g = graphml(
        &[
            ("a", "Lead", "Ann"),
            ("b", "Lead", "Bob"),
            ("t1", "Team", "Core"),
            ("t2", "Team", "Data"),
            ("t3", "Team", "Ops"),
        ],
        &[
            ("a", "t1", "RUNS", "", ""),
            ("a", "t2", "RUNS", "", ""),
            ("b", "t3", "RUNS", "", ""),
        ],
    );
    let schema = format!(
        "{LEADS}  - {{kind: relation_count, target: Lead, params: {{relation: RUNS, max: 1}}}}\n"
    );
    let dir = setup(&schema, &[("g.graphml", &g)]);
    for mode in ["strict", "hybrid"] {
        let doc = extract(dir.path(), "g.graphml", mode, &[]);
        assert_eq!(list(&doc, "relations").len(), 2, "{mode}: one per lead");
        assert_eq!(list(&doc, "entities").len(), 5, "{mode}: no entity goes");
        let h = held(&doc);
        assert_eq!(h.len(), 1, "{mode}: {h:?}");
        let (name, reason, code, message) = h[0];
        assert_eq!(
            (name, reason, code),
            ("Ann -> Data", "conflict", "CONSTRAINT_RELATION_COUNT"),
            "{mode}: the first stated relation stays"
        );
        assert!(
            message.contains("has 2 'RUNS' edges (out), allowed 0..=1"),
            "{message}"
        );
        assert!(below_min(&doc).is_empty(), "{:?}", warnings(&doc));
    }
}

#[test]
fn graph_entities_below_min_stay_and_are_counted_in_one_line() {
    let names = ["Ann", "Bob", "Cid", "Dee", "Eve", "Fay", "Gus"];
    let mut nodes = vec![("t1", "Team", "Core")];
    nodes.extend(names.iter().map(|n| (*n, "Lead", *n)));
    let g = graphml(&nodes, &[("Ann", "t1", "RUNS", "", "")]);
    let schema = format!(
        "{LEADS}  - {{kind: relation_count, target: Lead, params: {{relation: RUNS, min: 1}}}}\n"
    );
    let dir = setup(&schema, &[("g.graphml", &g)]);
    for mode in ["strict", "hybrid"] {
        let doc = extract(dir.path(), "g.graphml", mode, &[]);
        assert_eq!(list(&doc, "entities").len(), 8, "{mode}");
        assert_eq!(list(&doc, "relations").len(), 1, "{mode}");
        assert!(held(&doc).is_empty(), "{mode}");
        let w = below_min(&doc);
        assert_eq!(w.len(), 1, "{mode}: {:?}", warnings(&doc));
        for part in ["6 Lead", "RUNS", "minimum of 1", "Bob, Cid, Dee, Eve, Fay"] {
            assert!(w[0].contains(part), "{part:?} in {}", w[0]);
        }
        assert!(!w[0].contains("Gus"), "only the first five: {}", w[0]);
        assert!(w[0].contains("1 more"), "{}", w[0]);
    }
}

/// A relation that ended where the next one starts is superseded: it takes no slot of
/// `max` and fills none of `min`.
#[test]
fn superseded_relations_are_not_counted() {
    let g = graphml(
        &[
            ("a", "Lead", "Ann"),
            ("t1", "Team", "Core"),
            ("t2", "Team", "Data"),
        ],
        &[
            ("a", "t1", "RUNS", "2019-01-01", "2021-01-01"),
            ("a", "t2", "RUNS", "2021-01-01", ""),
        ],
    );
    let count = |params: &str| {
        format!("{LEADS}  - {{kind: relation_count, target: Lead, params: {{relation: RUNS, {params}}}}}\n")
    };
    for mode in ["strict", "hybrid"] {
        let dir = setup(&count("max: 1"), &[("g.graphml", &g)]);
        let doc = extract(dir.path(), "g.graphml", mode, &[]);
        assert_eq!(list(&doc, "relations").len(), 2, "{mode}");
        assert!(
            list(&doc, "relations")
                .iter()
                .any(|r| r["status"] == "superseded"),
            "{mode}: {:?}",
            doc["relations"]
        );
        assert!(held(&doc).is_empty(), "{mode}: {:?}", held(&doc));

        let dir = setup(&count("min: 2"), &[("g.graphml", &g)]);
        let doc = extract(dir.path(), "g.graphml", mode, &[]);
        let w = below_min(&doc);
        assert_eq!(w.len(), 1, "{mode}: {:?}", warnings(&doc));
        assert!(w[0].contains("Ann"), "{}", w[0]);
    }
}

const STAFF: &str = "
entity_types:
  - {name: Employee, keys: [employee_id], properties: {employee_id: string, name: string}}
  - {name: Team, keys: [team_id], properties: {team_id: string, name: string}}
relation_types:
  - {name: HAS_TEAM, source: Employee, target: Team}
constraints:
  - {kind: relation_count, target: Team, params: {relation: HAS_TEAM, direction: in, max: 1}}
  - {kind: relation_count, target: Employee, params: {relation: HAS_TEAM, min: 1}}
";
const EMPLOYEES: &str = "employee_id,name,team_id\n1,Ann,T1\n2,Bob,T1\n3,Cid,\n";
const TEAMS: &str = "team_id,name\nT1,Core\nT2,Data\n";

#[test]
fn foreign_key_relations_above_max_are_held_and_rows_below_min_counted() {
    let dir = setup(
        STAFF,
        &[
            ("employees.csv", EMPLOYEES),
            ("dir/employees.csv", EMPLOYEES),
            ("dir/teams.csv", TEAMS),
        ],
    );
    for mode in ["strict", "hybrid"] {
        for (input, extra) in [("employees.csv", &[][..]), ("dir", &["--merge"][..])] {
            let doc = extract(dir.path(), input, mode, extra);
            let at = format!("{input} {mode}");
            assert_eq!(list(&doc, "relations").len(), 1, "{at}");
            let h = held(&doc);
            assert_eq!(h.len(), 1, "{at}: {h:?}");
            assert!(h[0].0.starts_with("Bob -> "), "{at}: {h:?}");
            assert_eq!(h[0].1, "conflict", "{at}");
            assert_eq!(h[0].2, "CONSTRAINT_RELATION_COUNT", "{at}");
            assert!(h[0].3.contains("(in), allowed 0..=1"), "{at}: {}", h[0].3);
            assert!(
                list(&doc, "entities")
                    .iter()
                    .any(|e| e["properties"]["name"] == "Bob"),
                "{at}: Bob stays"
            );
            // Bob's only relation was held, Cid never had one.
            let w = below_min(&doc);
            assert_eq!(w.len(), 1, "{at}: {:?}", warnings(&doc));
            assert!(
                w[0].contains("2 Employee") && w[0].contains("Bob, Cid"),
                "{at}: {}",
                w[0]
            );
        }
    }
}

/// Files of a folder read one by one are counted once, over the whole folder: a lead whose
/// relation another file states is not below the minimum.
#[test]
fn a_folder_is_counted_as_a_whole() {
    let alone = graphml(&[("a", "Lead", "Ann")], &[]);
    let linked = graphml(
        &[("a", "Lead", "Ann"), ("t1", "Team", "Core")],
        &[("a", "t1", "RUNS", "", "")],
    );
    let other = graphml(
        &[("a", "Lead", "Ann"), ("t2", "Team", "Data")],
        &[("a", "t2", "RUNS", "", "")],
    );
    let schema = format!(
        "{LEADS}  - {{kind: relation_count, target: Lead, params: {{relation: RUNS, min: 1, max: 1}}}}\n"
    );
    let dir = setup(
        &schema,
        &[
            ("dir/1.graphml", &alone),
            ("dir/2.graphml", &linked),
            ("dir/3.graphml", &other),
        ],
    );
    let doc = extract(dir.path(), "dir", "strict", &["--merge"]);
    assert!(below_min(&doc).is_empty(), "{:?}", warnings(&doc));
    assert_eq!(list(&doc, "relations").len(), 1, "{:?}", doc["relations"]);
    let h = held(&doc);
    assert_eq!(h.len(), 1, "{h:?}");
    assert_eq!((h[0].0, h[0].1), ("Ann -> Data", "conflict"));
}

/// A value of the wrong type in a graph file used to stay with nothing said about it.
#[test]
fn graph_values_of_the_wrong_type_are_counted() {
    let g = graphml(&[("a", "Lead", "Ann"), ("b", "Lead", "Bob")], &[])
        .replace("Ann</data>", "Ann</data><data key=\"a\">old</data>");
    let schema = LEADS
        .replace(
            "name: Lead, properties: {",
            "name: Lead, properties: {age: integer, ",
        )
        .replace("constraints:\n", "");
    let dir = setup(&schema, &[("g.graphml", &g)]);
    for mode in ["strict", "hybrid"] {
        let doc = extract(dir.path(), "g.graphml", mode, &[]);
        let w = warnings(&doc);
        assert!(
            w.iter()
                .any(|w| w.contains("Lead.age") && w.contains("integer") && w.contains("1 value")),
            "{mode}: {w:?}"
        );
    }
}
