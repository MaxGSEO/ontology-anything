//! A database dump given to `extract --offline` keeps its data rows: they reach the
//! `property_graph` output as entities linked by their foreign keys, with zero model
//! calls, and a key that points at no row is named in `meta.warnings` (exit status 3,
//! partial). No network, no API key; the dump is a literal here.
#![cfg(feature = "documents")]

use std::process::Command;

use serde_json::Value;

/// mysqldump: backticks, an inline foreign key, a multi-line extended `INSERT` with a
/// `\'` escape, and one employee whose department is missing from the dump.
const DUMP: &str = "-- MySQL dump 10.13\n\
/*!40101 SET NAMES utf8mb4 */;\n\
CREATE TABLE `dept` (\n\
  `id` int NOT NULL,\n\
  `name` varchar(50) DEFAULT NULL,\n\
  PRIMARY KEY (`id`)\n\
) ENGINE=InnoDB;\n\
CREATE TABLE `emp` (\n\
  `id` int NOT NULL,\n\
  `name` varchar(50) DEFAULT NULL,\n\
  `dept_id` int DEFAULT NULL,\n\
  CONSTRAINT `emp_dept_fk` FOREIGN KEY (`dept_id`) REFERENCES `dept` (`id`)\n\
) ENGINE=InnoDB;\n\
INSERT INTO `dept` VALUES (1,'R&D'),(2,'Sales');\n\
INSERT INTO `emp` VALUES (1,'Kim',1),\n\
(2,'O\\'Brien',2),(3,'Park',9);\n";

#[test]
fn sql_dump_rows_reach_the_property_graph_offline() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("dump.sql"), DUMP).unwrap();
    let out = Command::new(env!("CARGO_BIN_EXE_ontology-anything"))
        .current_dir(dir.path())
        .env_remove("OPENROUTER_API_KEY")
        .env_remove("ONTOLOGY_CONFIG")
        .env_remove("RUST_LOG")
        .args(["extract", "dump.sql", "--offline", "-f", "property_graph"])
        .output()
        .expect("binary runs");
    // Park's department 9 is not in the dump: the result is whole but marked partial.
    assert_eq!(
        out.status.code(),
        Some(3),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let doc: Value = serde_json::from_slice(&out.stdout).expect("JSON output");
    assert_eq!(doc["meta"]["ai_calls"], 0);
    assert_eq!(doc["meta"]["contract"], "ontology-anything-property-graph");

    let entities = doc["entities"].as_array().unwrap();
    let rows = |ty: &str| -> Vec<(String, u64)> {
        let mut v: Vec<_> = entities
            .iter()
            .filter(|e| e["type"] == ty)
            .map(|e| {
                let p = &e["provenance"][0];
                assert_eq!(p["file"], "dump.sql", "{e}");
                assert_eq!(p["sheet"], e["properties"]["table"], "{e}");
                (
                    e["properties"]["name"].as_str().unwrap().to_string(),
                    p["line"].as_u64().unwrap(),
                )
            })
            .collect();
        v.sort();
        v
    };
    assert_eq!(rows("Dept"), [("R&D".into(), 14), ("Sales".into(), 14)]);
    assert_eq!(
        rows("Emp"),
        [
            ("Kim".into(), 15),
            ("O'Brien".into(), 16),
            ("Park".into(), 16)
        ]
    );

    let name_of = |id: &Value| {
        entities
            .iter()
            .find(|e| &e["id"] == id)
            .map(|e| e["properties"]["name"].as_str().unwrap().to_string())
            .unwrap()
    };
    let mut has_dept: Vec<(String, String)> = doc["relations"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|r| r["type"] == "HAS_DEPT")
        .map(|r| (name_of(&r["source_id"]), name_of(&r["target_id"])))
        .collect();
    has_dept.sort();
    assert_eq!(
        has_dept,
        [
            ("Kim".to_string(), "R&D".to_string()),
            ("O'Brien".to_string(), "Sales".to_string())
        ]
    );
    let warnings = doc["meta"]["warnings"].to_string();
    assert!(
        warnings.contains("1 `emp`.`dept_id` value(s) match no `dept` row"),
        "{warnings}"
    );
}
