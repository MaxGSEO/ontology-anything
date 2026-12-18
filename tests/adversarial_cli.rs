//! Regression tests for counterexamples found after OA-25: YAML inputs and schemas
//! must work regardless of frontmatter or extension case. No network, no API key.

use serde_json::Value;
use std::process::{Command, Output};

fn run(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_ontology-anything"))
        .current_dir(env!("CARGO_MANIFEST_DIR"))
        .env_remove("OPENROUTER_API_KEY")
        .env_remove("ONTOLOGY_CONFIG")
        .env_remove("RUST_LOG")
        .args(args)
        .output()
        .expect("binary runs")
}

fn json(out: &Output) -> Value {
    assert!(
        out.status.success(),
        "command failed (code {:?})\nstdout: {}\nstderr: {}",
        out.status.code(),
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    serde_json::from_slice(&out.stdout).expect("stdout is JSON")
}

fn names(doc: &Value) -> Vec<String> {
    doc["entities"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|e| e["properties"]["name"].as_str().map(str::to_string))
        .collect()
}

const TEAM_YAML: &str = "\
- person: Alex Chen
  role: CTO
  project: Ontology Engine
  language: Rust
  organization: Core Platform Team
- person: Naru Sol
  role: Product Designer
  project: Review Console
  language: TypeScript
  organization: Developer Experience
";

#[test]
fn uppercase_yaml_schema_extension_loads() {
    let dir = tempfile::tempdir().unwrap();
    for name in ["TEAM.YAML", "Team.Yml"] {
        let schema = dir.path().join(name);
        std::fs::copy("examples/team.schema.yaml", &schema).unwrap();
        let doc = json(&run(&[
            "extract",
            "examples/team.csv",
            "--offline",
            "--schema",
            schema.to_str().unwrap(),
            "-m",
            "strict",
        ]));
        assert_eq!(doc["entities"].as_array().unwrap().len(), 11, "{name}");
    }
}

#[test]
fn offline_yaml_file_extracts_without_frontmatter() {
    let dir = tempfile::tempdir().unwrap();
    for name in ["team.yaml", "TEAM.YML"] {
        let file = dir.path().join(name);
        std::fs::write(&file, TEAM_YAML).unwrap();
        assert!(!TEAM_YAML.starts_with("---"));
        for mode in [None, Some("strict")] {
            let mut args = vec![
                "extract",
                file.to_str().unwrap(),
                "--offline",
                "--schema",
                "examples/team.schema.yaml",
            ];
            if let Some(m) = mode {
                args.extend(["-m", m]);
            }
            let doc = json(&run(&args));
            assert_eq!(doc["meta"]["ai_calls"], 0);
            let got = names(&doc);
            for want in [
                "Alex Chen",
                "Naru Sol",
                "Ontology Engine",
                "Developer Experience",
            ] {
                assert!(
                    got.iter().any(|n| n == want),
                    "{name} {mode:?}: missing {want} in {got:?}"
                );
            }
        }
    }
}

#[test]
fn uppercase_yaml_config_extension_loads() {
    use ontology_engine::config::EngineConfig;
    let dir = tempfile::tempdir().unwrap();
    // Valid YAML that is not valid TOML: a TOML fallback would fail.
    let yaml = "server:\n  http_addr: \"127.0.0.1:9911\"\n  grpc_addr: \"127.0.0.1:9912\"\n";
    for name in ["config.yaml", "CONFIG.YAML", "Config.Yml"] {
        let path = dir.path().join(name);
        std::fs::write(&path, yaml).unwrap();
        let cfg = EngineConfig::from_file(&path).unwrap_or_else(|e| panic!("{name}: {e}"));
        assert_eq!(cfg.server.http_addr, "127.0.0.1:9911", "{name}");
        assert_eq!(cfg.server.grpc_addr, "127.0.0.1:9912", "{name}");
    }
}

#[test]
fn dataset_yaml_schema_file_loads() {
    use ontology_engine::dataset::SampleItem;
    let dir = tempfile::tempdir().unwrap();
    for name in ["team.schema.yaml", "TEAM.SCHEMA.YML"] {
        std::fs::copy("examples/team.schema.yaml", dir.path().join(name)).unwrap();
        let item: SampleItem = serde_json::from_value(serde_json::json!({
            "id": "team", "file": "team.csv", "modality": "text", "content_type": "text/csv",
            "schema_file": name, "schema_mode": "strict", "output_format": "property_graph",
            "source_title": null, "source_author": null, "description": "",
            "expected_min_entities": 1, "expected_min_relations": 0
        }))
        .unwrap();
        let schema = item
            .load_schema(dir.path())
            .unwrap_or_else(|e| panic!("{name}: {e}"))
            .expect("schema");
        assert!(!schema.entity_types.is_empty(), "{name}");
    }
}
