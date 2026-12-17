//! Partitioned SQL tables are one table, as auto-ontology-mcp AOM-243 (`b4600930`)
//! catalogues them: a partition (`PARTITION OF`, `ATTACH PARTITION`, nested ones resolved
//! to the top table) gives no type and no `Table` of its own, its rows are rows of the
//! partitioned table, and the table's `PARTITION BY` key reaches every output as the
//! type's `partition_key`. The fixture holds a range table with a nested LIST level, a
//! `COPY` block into a partition, `ATTACH PARTITION`, a hash table and a MySQL table with
//! an expression key and its partitions listed inline. Offline, no API key.
#![cfg(feature = "documents")]

use std::path::Path;
use std::process::Command;

use serde_json::{json, Value};

use ontology_engine::cli::load_schema_with_warnings;

const DUMP: &str = "tests/fixtures/sql/partitioned_dump.sql";

/// Runs `extract` from the repository root; the exit status and the JSON it printed.
fn extract(args: &[&str]) -> (Option<i32>, Value, String) {
    let out = Command::new(env!("CARGO_BIN_EXE_ontology-anything"))
        .current_dir(env!("CARGO_MANIFEST_DIR"))
        .env_remove("OPENROUTER_API_KEY")
        .env_remove("ONTOLOGY_CONFIG")
        .env_remove("ONTOLOGY_DEFAULT_STRATEGY")
        .env_remove("RUST_LOG")
        .env_remove("AUTO_ONTOLOGY_VAULT")
        .arg("extract")
        .args(args)
        .output()
        .expect("binary runs");
    let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
    let doc = serde_json::from_slice(&out.stdout).unwrap_or_else(|e| panic!("{e}: {stderr}"));
    (out.status.code(), doc, stderr)
}

/// `(type name, partition_key)` of every entity type, in order.
fn keys_of(types: &Value) -> Vec<(String, Value)> {
    types
        .as_array()
        .unwrap()
        .iter()
        .map(|t| {
            (
                t["name"].as_str().unwrap().to_string(),
                t["partition_key"].clone(),
            )
        })
        .collect()
}

#[test]
fn partition_rows_are_rows_of_the_partitioned_table() {
    let (status, doc, stderr) = extract(&[DUMP, "--offline", "-f", "property_graph"]);
    assert_eq!(status, Some(0), "{stderr}");
    assert!(!stderr.contains("skipped"), "{stderr}");
    assert_eq!(doc["meta"]["ai_calls"], 0);
    assert!(
        doc["meta"]["warnings"]
            .as_array()
            .is_none_or(|w| w.is_empty()),
        "{}",
        doc["meta"]["warnings"]
    );

    let entities = doc["entities"].as_array().unwrap();
    let by_id = |id: &Value| entities.iter().find(|e| &e["id"] == id).unwrap();
    // No partition is a table of its own.
    let tables: Vec<&str> = entities
        .iter()
        .filter(|e| e["type"] == "Table")
        .map(|e| e["properties"]["name"].as_str().unwrap())
        .collect();
    assert_eq!(tables, ["customers", "events", "sessions", "orders"]);
    let table = |name: &str| {
        entities
            .iter()
            .find(|e| e["type"] == "Table" && e["properties"]["name"] == name)
            .unwrap()["properties"]["partition_key"]
            .clone()
    };
    assert_eq!(table("events"), json!(["created_at"]));
    assert_eq!(table("sessions"), json!(["customer_id"]));
    assert_eq!(table("orders"), json!(["YEAR(created)"]));
    assert_eq!(table("customers"), Value::Null);

    // (id, table, partition, sheet, line) of each row of a type.
    let rows = |ty: &str| -> Vec<(i64, String, String, String, u64)> {
        entities
            .iter()
            .filter(|e| e["type"] == ty)
            .map(|e| {
                let p = &e["properties"];
                let at = &e["provenance"][0];
                (
                    p["id"].as_i64().unwrap(),
                    p["table"].as_str().unwrap().to_string(),
                    p["partition"].as_str().unwrap_or("").to_string(),
                    at["sheet"].as_str().unwrap().to_string(),
                    at["line"].as_u64().unwrap(),
                )
            })
            .collect()
    };
    let row = |id, table: &str, part: &str, line| {
        (
            id,
            table.to_string(),
            part.to_string(),
            part.to_string(),
            line,
        )
    };
    assert_eq!(
        rows("Event"),
        [
            row(10, "events", "events_2024", 41),
            row(11, "events", "events_2025", 42),
            row(12, "events", "events_2024_other", 44),
            row(13, "events", "events_2026", 46),
        ]
    );
    assert_eq!(
        rows("Session"),
        [
            row(100, "sessions", "sessions_p0", 47),
            row(101, "sessions", "sessions_p1", 48)
        ]
    );
    assert_eq!(
        rows("Order"),
        [(500, "orders".into(), String::new(), "orders".into(), 49)]
    );
    assert_eq!(rows("Customer").len(), 2);

    // Each row links to its customer through the partitioned table's foreign key.
    let mut links: Vec<(String, i64, String)> = doc["relations"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|r| r["type"] == "HAS_CUSTOMER")
        .map(|r| {
            let (s, t) = (by_id(&r["source_id"]), by_id(&r["target_id"]));
            (
                s["type"].as_str().unwrap().to_string(),
                s["properties"]["id"].as_i64().unwrap(),
                t["properties"]["name"].as_str().unwrap().to_string(),
            )
        })
        .collect();
    links.sort();
    let link = |ty: &str, id, who: &str| (ty.to_string(), id, who.to_string());
    assert_eq!(
        links,
        [
            link("Event", 10, "Ann"),
            link("Event", 11, "Bo"),
            link("Event", 12, "Ann"),
            link("Event", 13, "Bo"),
            link("Order", 500, "Ann"),
            link("Session", 100, "Ann"),
            link("Session", 101, "Bo"),
        ]
    );

    // The key is on the entity type, never a constraint.
    assert_eq!(
        keys_of(&doc["schema"]["entity_types"]),
        [
            ("Table".into(), Value::Null),
            ("Customer".into(), Value::Null),
            ("Event".into(), json!(["created_at"])),
            ("Session".into(), json!(["customer_id"])),
            ("Order".into(), json!(["YEAR(created)"])),
        ]
    );
    assert!(
        !doc["schema"]["constraints"]
            .to_string()
            .contains("partition"),
        "{}",
        doc["schema"]["constraints"]
    );
}

#[test]
fn a_partitioned_schema_has_one_type_per_table_and_its_key() {
    let (s, w) = load_schema_with_warnings(Path::new(DUMP)).unwrap();
    assert!(w.is_empty(), "{w:?}");
    let names: Vec<(&str, Vec<&str>)> = s
        .entity_types
        .iter()
        .map(|e| {
            (
                e.name.as_str(),
                e.partition_key.iter().map(String::as_str).collect(),
            )
        })
        .collect();
    assert_eq!(
        names,
        [
            ("Customers", vec![]),
            ("Events", vec!["created_at"]),
            ("Sessions", vec!["customer_id"]),
            ("Orders", vec!["YEAR(created)"]),
        ]
    );
    let events = &s.entity_types[1];
    assert_eq!(
        events.properties.keys().collect::<Vec<_>>(),
        ["created_at", "id", "kind"]
    );
    let rels: Vec<(&str, &str, &str)> = s
        .relation_types
        .iter()
        .map(|r| (r.name.as_str(), r.source.as_str(), r.target.as_str()))
        .collect();
    assert_eq!(
        rels,
        [
            ("CUSTOMER", "Events", "Customers"),
            ("SESSIONS_CUSTOMER", "Sessions", "Customers"),
            ("ORDERS_CUSTOMER", "Orders", "Customers"),
        ]
    );
    assert!(!s.constraints.iter().any(|c| c.kind.contains("partition")));
}

#[test]
fn partition_clauses_of_each_dialect() {
    let dir = tempfile::tempdir().unwrap();
    let read = |sql: &str| {
        let p = dir.path().join("t.sql");
        std::fs::write(&p, sql).unwrap();
        load_schema_with_warnings(&p).unwrap()
    };

    // Before: `PARTITION OF` was reported as "CREATE TABLE AS not read" and made no type
    // of the parent's; rules declared on a partition alone go with it.
    let (s, w) = read(
        "CREATE TABLE events (id int, created_at date) PARTITION BY RANGE (created_at);\n\
         CREATE TABLE events_2024 PARTITION OF events FOR VALUES FROM ('2024-01-01') TO ('2025-01-01') PARTITION BY LIST (id);\n\
         CREATE TABLE events_2024_eu PARTITION OF events_2024 FOR VALUES IN (1);\n\
         CREATE TABLE events_2025 PARTITION OF events DEFAULT;\n\
         CREATE TABLE events_2026 (id int, created_at date);\n\
         ALTER TABLE ONLY events_2026 ADD CONSTRAINT events_2026_pkey PRIMARY KEY (id);\n\
         CREATE UNIQUE INDEX events_2026_id ON events_2026 (id);\n\
         ALTER TABLE ONLY public.events ATTACH PARTITION public.events_2026 FOR VALUES FROM ('2026-01-01') TO ('2027-01-01');\n",
    );
    assert!(w.is_empty(), "{w:?}");
    assert_eq!(s.entity_types.len(), 1);
    assert_eq!(s.entity_types[0].name, "Events");
    assert_eq!(s.entity_types[0].partition_key, ["created_at"]);
    assert!(s.constraints.is_empty(), "{:?}", s.constraints);

    // MySQL: COLUMNS lists, LINEAR HASH over an expression, KEY () on the primary key,
    // and the clause inside mysqldump's versioned comment.
    let (s, w) = read(
        "CREATE TABLE a (id int, region varchar(8), y int) PARTITION BY LIST COLUMNS (region, y) (PARTITION p0 VALUES IN (('eu', 1)));\n\
         CREATE TABLE b (id int, created datetime) PARTITION BY LINEAR HASH (MONTH(created)) PARTITIONS 4;\n\
         CREATE TABLE c (id int NOT NULL, PRIMARY KEY (id)) PARTITION BY KEY () PARTITIONS 2;\n\
         CREATE TABLE `d` (`id` int, `created` date) ENGINE=InnoDB\n\
         /*!50100 PARTITION BY RANGE (year(`created`))\n\
         (PARTITION p0 VALUES LESS THAN (2025) ENGINE = InnoDB) */;\n\
         CREATE TABLE e (id int, \"Created At\" date) PARTITION BY RANGE (\"Created At\");\n",
    );
    assert!(w.is_empty(), "{w:?}");
    let keys: Vec<(&str, Vec<&str>)> = s
        .entity_types
        .iter()
        .map(|e| {
            (
                e.name.as_str(),
                e.partition_key.iter().map(String::as_str).collect(),
            )
        })
        .collect();
    assert_eq!(
        keys,
        [
            ("A", vec!["region", "y"]),
            ("B", vec!["MONTH(created)"]),
            ("C", vec!["id"]),
            ("D", vec!["year(created)"]),
            ("E", vec!["Created At"]),
        ]
    );

    // INHERITS is unchanged: subtypes, disjoint siblings, no partition key.
    let (s, w) = read(
        "CREATE TABLE person (id int PRIMARY KEY, name text);\n\
         CREATE TABLE student (school text) INHERITS (person);\n\
         CREATE TABLE teacher (subject text) INHERITS (person);\n",
    );
    assert!(w.is_empty(), "{w:?}");
    let t = &s.entity_types[2];
    assert_eq!(
        (t.subclass_of.as_deref(), t.disjoint_with.clone()),
        (Some("Person"), vec!["Student".to_string()])
    );
    assert!(s.entity_types.iter().all(|e| e.partition_key.is_empty()));

    // A partition of a table the file does not create is named, never made a type.
    let (s, w) = read(
        "CREATE TABLE notes (id int);\n\
         CREATE TABLE logs_2024 PARTITION OF logs FOR VALUES FROM (1) TO (2);\n",
    );
    assert_eq!(s.entity_types.len(), 1);
    assert_eq!(
        w,
        ["SQL DDL schema: PARTITION OF a table the file does not create not read (1): logs_2024"]
    );
}

#[test]
fn the_partition_key_reaches_both_outputs_and_reads_back() {
    let dir = tempfile::tempdir().unwrap();
    let csv = dir.path().join("events.csv");
    std::fs::write(&csv, "id,created_at,kind\n10,2024-03-01,signup\n").unwrap();
    let csv = csv.to_str().unwrap();
    let schema = format!("{}/{DUMP}", env!("CARGO_MANIFEST_DIR"));

    // property_graph: on `schema.entity_types[]`, omitted when empty, not a constraint.
    let (status, pg, stderr) = extract(&[
        csv,
        "--schema",
        &schema,
        "--offline",
        "-f",
        "property_graph",
    ]);
    assert_eq!(status, Some(0), "{stderr}");
    let want = [
        ("Customers".to_string(), Value::Null),
        ("Events".into(), json!(["created_at"])),
        ("Sessions".into(), json!(["customer_id"])),
        ("Orders".into(), json!(["YEAR(created)"])),
    ];
    assert_eq!(keys_of(&pg["schema"]["entity_types"]), want);
    assert!(pg["schema"]["entity_types"][0]
        .as_object()
        .unwrap()
        .get("partition_key")
        .is_none());
    assert!(!pg["schema"]["constraints"]
        .to_string()
        .contains("partition"));

    // auto_ontology_mcp: a `partition_key` rule in `define_entity.ontology.constraints`.
    let (status, aom, stderr) = extract(&[
        csv,
        "--schema",
        &schema,
        "--offline",
        "-f",
        "auto_ontology_mcp",
    ]);
    assert_eq!(status, Some(0), "{stderr}");
    let rules: Vec<Value> = aom["entities"]
        .as_array()
        .unwrap()
        .iter()
        .flat_map(|e| {
            e["ontology"]["constraints"]
                .as_array()
                .cloned()
                .unwrap_or_default()
        })
        .filter(|c| c["kind"] == "partition_key")
        .collect();
    assert_eq!(
        rules,
        [
            json!({"kind": "partition_key", "target": "Events", "params": {"properties": ["created_at"]}}),
            json!({"kind": "partition_key", "target": "Sessions", "params": {"properties": ["customer_id"]}}),
            json!({"kind": "partition_key", "target": "Orders", "params": {"properties": ["YEAR(created)"]}}),
        ]
    );

    // Both read back as `--schema` with the same keys and no warning.
    for (name, text) in [
        ("pg.json", pg["schema"].to_string()),
        ("aom.json", aom["entities"].to_string()),
    ] {
        let p = dir.path().join(name);
        std::fs::write(&p, text).unwrap();
        let (s, w) = load_schema_with_warnings(&p).unwrap();
        assert!(w.is_empty(), "{name}: {w:?}");
        let got: Vec<(String, Value)> = s
            .entity_types
            .iter()
            .map(|e| {
                let k = if e.partition_key.is_empty() {
                    Value::Null
                } else {
                    json!(e.partition_key)
                };
                (e.name.clone(), k)
            })
            .collect();
        assert_eq!(got, want, "{name}");
    }
}
