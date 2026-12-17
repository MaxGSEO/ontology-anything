//! Denormalized tables: one row holds an employee and their department, an order and its
//! customer. Columns of the other type carry its name as a prefix (`department_name`), an
//! abbreviation of it (`dept_location`) or a role (`manager`, `boss`). The row type is the
//! type the unprefixed columns describe, the other columns become linked entities, and a
//! row that yields no row entity is named in `meta.warnings`. Offline: no API key, no
//! network. Every expected value below is counted by hand from the literal tables.

use std::path::Path;
use std::process::Command;

use serde_json::Value;

const EMP_SCHEMA: &str = r#"entity_types:
  - name: Employee
    key: [name]
    properties:
      name: {type: string, required: true}
      email: {type: string}
  - name: Department
    key: [name]
    properties:
      name: {type: string, required: true}
      location: {type: string}
relation_types:
  - {name: WORKS_IN, source: Employee, target: Department, cardinality: many_to_one}
  - {name: REPORTS_TO, source: Employee, target: Employee}
"#;

const EMP2: &str = "name,email,department_name,department_location,reports_to
Alice Kim,alice@x.com,Research,Seoul,Bob Lee
Bob Lee,bob@x.com,Research,Seoul,
Carol Park,carol@x.com,Sales,Busan,Bob Lee
";

/// Runs the binary in `dir`; a partial result (exit 3) is a run that did not fail.
fn run_in(dir: &Path, args: &[&str]) -> Vec<u8> {
    let out = Command::new(env!("CARGO_BIN_EXE_ontology-anything"))
        .current_dir(dir)
        .env_remove("OPENROUTER_API_KEY")
        .env_remove("ONTOLOGY_CONFIG")
        .env_remove("ONTOLOGY_DEFAULT_STRATEGY")
        .env_remove("RUST_LOG")
        .args(args)
        .output()
        .expect("binary runs");
    assert!(
        matches!(out.status.code(), Some(0 | 3)),
        "{args:?} failed ({:?}): {}",
        out.status,
        String::from_utf8_lossy(&out.stderr)
    );
    out.stdout
}

/// `extract <csv> --schema <schema> -m strict --offline` on two literal files.
fn extract(csv: &str, schema: &str) -> Value {
    let tmp = tempfile::tempdir().unwrap();
    std::fs::write(tmp.path().join("t.csv"), csv).unwrap();
    std::fs::write(tmp.path().join("s.schema.yaml"), schema).unwrap();
    let out = run_in(
        tmp.path(),
        &[
            "extract",
            "t.csv",
            "--schema",
            "s.schema.yaml",
            "-m",
            "strict",
            "--offline",
        ],
    );
    serde_json::from_slice(&out).expect("stdout is JSON")
}

fn list<'a>(doc: &'a Value, key: &str) -> &'a [Value] {
    doc[key].as_array().map_or(&[], Vec::as_slice)
}

fn of_type<'a>(doc: &'a Value, ty: &str) -> Vec<&'a Value> {
    list(doc, "entities")
        .iter()
        .filter(|e| e["type"] == ty)
        .collect()
}

/// Sorted `name` of every entity of type `ty`.
fn names(doc: &Value, ty: &str) -> Vec<String> {
    let mut n: Vec<String> = of_type(doc, ty)
        .iter()
        .map(|e| e["properties"]["name"].as_str().unwrap_or("").to_string())
        .collect();
    n.sort();
    n
}

fn entity<'a>(doc: &'a Value, ty: &str, name: &str) -> &'a Value {
    of_type(doc, ty)
        .into_iter()
        .find(|e| e["properties"]["name"] == name)
        .unwrap_or_else(|| panic!("no {ty} {name}: {doc}"))
}

fn name_of(doc: &Value, id: &str) -> String {
    list(doc, "entities")
        .iter()
        .find(|e| e["id"] == id)
        .and_then(|e| e["properties"]["name"].as_str())
        .unwrap_or_default()
        .to_string()
}

/// `(source name, target name)` of every relation of type `rel`, sorted.
fn pairs(doc: &Value, rel: &str) -> Vec<(String, String)> {
    let mut out: Vec<(String, String)> = list(doc, "relations")
        .iter()
        .filter(|r| r["type"] == rel)
        .map(|r| {
            (
                name_of(doc, r["source_id"].as_str().unwrap()),
                name_of(doc, r["target_id"].as_str().unwrap()),
            )
        })
        .collect();
    out.sort();
    out
}

fn warnings(doc: &Value) -> Vec<String> {
    list(&doc["meta"], "warnings")
        .iter()
        .filter_map(|w| w.as_str().map(str::to_string))
        .collect()
}

fn p(a: &str, b: &str) -> (String, String) {
    (a.to_string(), b.to_string())
}

fn s(v: &[&str]) -> Vec<String> {
    v.iter().map(|x| x.to_string()).collect()
}

#[test]
fn flat_table_keeps_row_entities() {
    let doc = extract(EMP2, EMP_SCHEMA);
    assert_eq!(
        names(&doc, "Employee"),
        s(&["Alice Kim", "Bob Lee", "Carol Park"]),
        "{doc}"
    );
    assert_eq!(
        entity(&doc, "Employee", "Alice Kim")["properties"]["email"],
        "alice@x.com"
    );
    assert_eq!(
        entity(&doc, "Employee", "Bob Lee")["properties"]["email"],
        "bob@x.com"
    );
    assert_eq!(
        entity(&doc, "Employee", "Carol Park")["properties"]["email"],
        "carol@x.com"
    );
    assert_eq!(names(&doc, "Department"), s(&["Research", "Sales"]));
    assert_eq!(
        entity(&doc, "Department", "Research")["properties"]["location"],
        "Seoul"
    );
    assert_eq!(
        entity(&doc, "Department", "Sales")["properties"]["location"],
        "Busan"
    );
    assert_eq!(
        pairs(&doc, "WORKS_IN"),
        vec![
            p("Alice Kim", "Research"),
            p("Bob Lee", "Research"),
            p("Carol Park", "Sales")
        ]
    );
    assert_eq!(
        pairs(&doc, "REPORTS_TO"),
        vec![p("Alice Kim", "Bob Lee"), p("Carol Park", "Bob Lee")]
    );
    let w = warnings(&doc);
    assert!(
        !w.iter().any(|w| w.contains("matches nothing")),
        "no column is left out: {w:?}"
    );
    assert!(
        !w.iter().any(|w| w.contains("produced no")),
        "every row made its entity: {w:?}"
    );
}

#[test]
fn abbreviated_type_prefix_columns() {
    let doc = extract(
        "name,email,dept,dept_location\nAlice Kim,alice@x.com,Research,Seoul\nCarol Park,carol@x.com,Sales,Busan\n",
        EMP_SCHEMA,
    );
    assert_eq!(names(&doc, "Employee"), s(&["Alice Kim", "Carol Park"]));
    assert_eq!(
        pairs(&doc, "WORKS_IN"),
        vec![p("Alice Kim", "Research"), p("Carol Park", "Sales")]
    );
    assert_eq!(
        entity(&doc, "Department", "Research")["properties"]["location"],
        "Seoul"
    );
    assert_eq!(
        entity(&doc, "Department", "Sales")["properties"]["location"],
        "Busan"
    );
    assert!(
        !warnings(&doc).iter().any(|w| w.contains("matches nothing")),
        "{:?}",
        warnings(&doc)
    );

    // Two letters are too few to stand for a type: `de` is left out and named.
    let doc = extract(
        "name,email,de\nAlice Kim,alice@x.com,Research\n",
        EMP_SCHEMA,
    );
    assert_eq!(names(&doc, "Employee"), s(&["Alice Kim"]));
    assert!(pairs(&doc, "WORKS_IN").is_empty());
    assert!(
        warnings(&doc)
            .iter()
            .any(|w| w.starts_with("column \"de\" matches nothing")),
        "{:?}",
        warnings(&doc)
    );

    // `dep` begins both Department and Deposit: no guess, both are named.
    let two = r#"entity_types:
  - name: Employee
    key: [name]
    properties:
      name: {type: string, required: true}
      email: {type: string}
  - name: Department
    properties:
      name: {type: string}
      location: {type: string}
  - name: Deposit
    properties:
      name: {type: string}
      location: {type: string}
relation_types:
  - {name: WORKS_IN, source: Employee, target: Department}
  - {name: HOLDS, source: Employee, target: Deposit}
"#;
    let doc = extract(
        "name,email,dep_location\nAlice Kim,alice@x.com,Seoul\n",
        two,
    );
    assert_eq!(names(&doc, "Employee"), s(&["Alice Kim"]));
    assert!(names(&doc, "Department").is_empty());
    assert!(names(&doc, "Deposit").is_empty());
    let w = warnings(&doc);
    assert!(
        w.iter()
            .any(|w| w.starts_with("column \"dep_location\" matches nothing")
                && w.contains("it fits Department and Deposit equally")),
        "{w:?}"
    );
}

#[test]
fn role_named_relation_columns() {
    // `manager` names no type and no relation; its values are employees of this table.
    let doc = extract(
        "employee,email,department,manager\nAlice Kim,alice@x.com,Research,Bob Lee\nBob Lee,bob@x.com,Research,\n",
        EMP_SCHEMA,
    );
    assert_eq!(names(&doc, "Employee"), s(&["Alice Kim", "Bob Lee"]));
    assert_eq!(pairs(&doc, "REPORTS_TO"), vec![p("Alice Kim", "Bob Lee")]);
    assert_eq!(
        pairs(&doc, "WORKS_IN"),
        vec![p("Alice Kim", "Research"), p("Bob Lee", "Research")]
    );
    assert!(
        !warnings(&doc).iter().any(|w| w.contains("matches nothing")),
        "{:?}",
        warnings(&doc)
    );

    // A relation's `aliases` name its column outright.
    let aliased = EMP_SCHEMA.replace(
        "{name: REPORTS_TO, source: Employee, target: Employee}",
        "{name: REPORTS_TO, source: Employee, target: Employee, aliases: [boss]}",
    );
    let doc = extract(
        "name,email,boss\nAlice Kim,alice@x.com,Bob Lee\nBob Lee,bob@x.com,\nCarol Park,carol@x.com,Bob Lee\n",
        &aliased,
    );
    assert_eq!(
        pairs(&doc, "REPORTS_TO"),
        vec![p("Alice Kim", "Bob Lee"), p("Carol Park", "Bob Lee")]
    );
    assert!(
        !warnings(&doc).iter().any(|w| w.contains("matches nothing")),
        "{:?}",
        warnings(&doc)
    );

    // Two relations from Employee to Employee: the values alone cannot say which.
    let two = EMP_SCHEMA.replace(
        "  - {name: REPORTS_TO, source: Employee, target: Employee}\n",
        "  - {name: REPORTS_TO, source: Employee, target: Employee}\n  - {name: MENTORED_BY, source: Employee, target: Employee}\n",
    );
    let doc = extract(
        "name,email,manager\nAlice Kim,alice@x.com,Bob Lee\nBob Lee,bob@x.com,\n",
        &two,
    );
    assert_eq!(names(&doc, "Employee"), s(&["Alice Kim", "Bob Lee"]));
    assert!(pairs(&doc, "REPORTS_TO").is_empty());
    assert!(pairs(&doc, "MENTORED_BY").is_empty());
    let w = warnings(&doc);
    assert!(
        w.iter()
            .any(|w| w.starts_with("column \"manager\" matches nothing")
                && w.contains("MENTORED_BY")
                && w.contains("REPORTS_TO")),
        "{w:?}"
    );
    assert!(
        !w.iter().any(|w| w.contains("Bob Lee")),
        "no cell value in a warning: {w:?}"
    );
}

#[test]
fn rows_without_row_entity_are_reported() {
    // The first two rows hold only the department: no employee comes of them.
    let doc = extract(
        "name,email,department_name,department_location\n,,Research,Seoul\n,,Sales,Busan\nCarol Park,carol@x.com,Sales,Busan\n",
        EMP_SCHEMA,
    );
    assert_eq!(names(&doc, "Employee"), s(&["Carol Park"]));
    let w = warnings(&doc);
    assert!(
        w.iter()
            .any(|w| w == "table \"t.csv\": 2 of 3 rows produced no Employee entity"),
        "{w:?}"
    );
    assert!(
        !w.iter()
            .any(|w| w.contains("Research") || w.contains("Seoul")),
        "no cell value in a warning: {w:?}"
    );
}

#[test]
fn order_table_unchanged() {
    let schema = r#"entity_types:
  - name: Order
    key: [order_id]
    properties:
      order_id: {type: string, required: true}
  - name: Customer
    key: [name]
    properties:
      name: {type: string, required: true}
      email: {type: string}
  - name: Product
    key: [name]
    properties:
      name: {type: string, required: true}
      price: {type: number}
relation_types:
  - {name: PLACED_BY, source: Order, target: Customer}
  - {name: CONTAINS, source: Order, target: Product}
"#;
    let doc = extract(
        "order_id,customer_name,customer_email,product_name,product_price\nO-1,Mina Park,mina@x.com,Lamp,30\nO-2,Mina Park,mina@x.com,Desk,120\n",
        schema,
    );
    assert_eq!(names(&doc, "Order"), s(&["O-1", "O-2"]), "{doc}");
    assert_eq!(names(&doc, "Customer"), s(&["Mina Park"]));
    assert_eq!(names(&doc, "Product"), s(&["Desk", "Lamp"]));
    assert_eq!(list(&doc, "entities").len(), 5);
    assert_eq!(
        entity(&doc, "Order", "O-1")["properties"]["order_id"],
        "O-1"
    );
    assert_eq!(
        entity(&doc, "Customer", "Mina Park")["properties"]["email"],
        "mina@x.com"
    );
    assert_eq!(entity(&doc, "Product", "Lamp")["properties"]["price"], 30.0);
    assert_eq!(
        entity(&doc, "Product", "Desk")["properties"]["price"],
        120.0
    );
    assert_eq!(list(&doc, "relations").len(), 4);
    assert_eq!(
        pairs(&doc, "PLACED_BY"),
        vec![p("O-1", "Mina Park"), p("O-2", "Mina Park")]
    );
    assert_eq!(
        pairs(&doc, "CONTAINS"),
        vec![p("O-1", "Lamp"), p("O-2", "Desk")]
    );
    let w = warnings(&doc);
    assert!(!w.iter().any(|w| w.contains("matches nothing")), "{w:?}");
    assert!(!w.iter().any(|w| w.contains("produced no")), "{w:?}");
}
