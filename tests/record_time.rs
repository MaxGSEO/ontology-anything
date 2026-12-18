use serde_json::Value;
use std::{fs, path::Path, process::Command};

fn extract(path: &Path, format: &str) -> Value {
    let result = Command::new(env!("CARGO_BIN_EXE_ontology-anything"))
        .arg("extract")
        .arg(path)
        .args([
            "--offline",
            "-m",
            "strict",
            "--schema",
            "tests/fixtures/record_time/schema.yaml",
            "-f",
            format,
        ])
        .output()
        .unwrap();
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    serde_json::from_slice(&result.stdout).unwrap()
}

#[test]
fn record_time_cli_preserves_versions_and_reports_invalid_intervals() {
    let file = Path::new("tests/fixtures/record_time/contracts.csv");
    for format in ["property_graph", "auto_ontology_mcp"] {
        let out = extract(file, format);
        let graph = format == "property_graph";
        let rows = if graph {
            &out["entities"]
        } else {
            &out["records"][0]["records"]
        };
        let rows = rows.as_array().unwrap();
        assert_eq!(rows.len(), 2);
        for (i, (amount, stamp)) in [(100, "2026-01-05T00:00:00Z"), (120, "2026-02-10T00:00:00Z")]
            .iter()
            .enumerate()
        {
            let row = &rows[i];
            let fields = if graph { &row["properties"] } else { row };
            assert_eq!(fields["amount"], *amount);
            assert_eq!(
                fields[if graph { "recorded_at" } else { "_recorded_at" }],
                *stamp
            );
            assert_eq!(
                fields[if graph {
                    "superseded_at"
                } else {
                    "_superseded_at"
                }]
                .as_str(),
                (i == 0).then_some("2026-02-10T00:00:00Z")
            );
            let evidence = if graph {
                assert_eq!(row["recorded_at"], *stamp);
                assert_eq!(row["superseded_at"], fields["superseded_at"]);
                let prov = &row["provenance"][0];
                let start = prov["char_start"].as_u64().unwrap() as usize;
                let end = prov["char_end"].as_u64().unwrap() as usize;
                assert_eq!(
                    &fs::read_to_string(file).unwrap()[start..end],
                    prov["evidence"].as_str().unwrap()
                );
                &row["provenance"][0]["evidence"]
            } else {
                assert!(row["_locator"].as_str().is_some_and(|s| !s.is_empty()));
                assert_eq!(out["source"]["title"], "contracts.csv");
                &row["_evidence"]
            };
            assert!(evidence
                .as_str()
                .unwrap()
                .contains(&format!("C7,{amount},")));
        }
    }
    let temp = tempfile::tempdir().unwrap();
    let bad = temp.path().join("bad.csv");
    let csv = fs::read_to_string(file).unwrap();
    for (replacement, warning) in [
        ("bad", "invalid recorded_at"),
        (
            "2026-03-01T00:00:00Z",
            "superseded_at must follow recorded_at",
        ),
        ("", "missing recorded_at"),
    ] {
        fs::write(&bad, csv.replace("2026-01-05T00:00:00Z", replacement)).unwrap();
        let out = extract(&bad, "property_graph");
        assert!(
            out["meta"]["warnings"].to_string().contains(warning),
            "{out}"
        );
    }
}
