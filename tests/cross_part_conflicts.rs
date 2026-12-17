//! Two files merged with `--merge` that state different values for one key keep the
//! first file's value (path order) and hold the other as a `property` fact with reason
//! `conflict`, naming both values, their quotes and files, as one file with both rows
//! does. Values that agree are no conflict. Offline: no API key, no network.

use std::collections::BTreeSet;
use std::path::Path;
use std::process::Command;

use serde_json::Value;

const HEADER: &str = "email,name,title,salary\n";
const HR_ALICE: &str = "alice@acme.example,Alice Kim,Engineer,100000";
const CRM_ALICE: &str = "alice@acme.example,Alice Kim,CTO,250000";
const BOB: &str = "bob@acme.example,Bob Lee,Analyst,80000";
const SCHEMA: &str = "entity_types:
  - name: Person
    keys: [email]
    properties:
      email: {type: string}
      name: {type: string}
      title: {type: string}
      salary: {type: integer}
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

/// `in/hr.csv` and `in/crm.csv` (Alice differs, Bob agrees), `one/all.csv` with the same
/// rows in one file, and the schema.
fn fixture(root: &Path) {
    let write = |rel: &str, text: String| {
        let path = root.join(rel);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, text).unwrap();
    };
    write("in/hr.csv", format!("{HEADER}{HR_ALICE}\n{BOB}\n"));
    write("in/crm.csv", format!("{HEADER}{CRM_ALICE}\n{BOB}\n"));
    write(
        "one/all.csv",
        format!("{HEADER}{CRM_ALICE}\n{BOB}\n{HR_ALICE}\n{BOB}\n"),
    );
    write("s.yaml", SCHEMA.to_string());
}

fn extract(root: &Path, input: &str, extra: &[&str]) -> Value {
    let mut args = vec![
        "extract",
        input,
        "--offline",
        "--schema",
        "s.yaml",
        "-m",
        "strict",
    ];
    args.extend_from_slice(extra);
    serde_json::from_slice(&run_in(root, &args)).expect("result is JSON")
}

fn held(v: &Value) -> Vec<Value> {
    v["held"].as_array().cloned().unwrap_or_default()
}

fn conflict_pairs(v: &Value) -> BTreeSet<(String, String)> {
    held(v)
        .iter()
        .filter(|h| h["reason"] == "conflict")
        .map(|h| {
            (
                h["type"].as_str().unwrap().to_string(),
                h["detail"]["property"].as_str().unwrap().to_string(),
            )
        })
        .collect()
}

fn hold_of<'a>(held: &'a [Value], ty: &str) -> &'a Value {
    held.iter()
        .find(|h| h["type"] == ty)
        .unwrap_or_else(|| panic!("no hold of {ty} in {held:?}"))
}

#[test]
fn differing_values_across_files_are_held_with_their_files() {
    let tmp = tempfile::tempdir().unwrap();
    fixture(tmp.path());
    let v = extract(tmp.path(), "in", &["--merge"]);

    let people = v["entities"].as_array().unwrap();
    let alice: Vec<_> = people
        .iter()
        .filter(|e| e["properties"]["email"] == "alice@acme.example")
        .collect();
    assert_eq!(alice.len(), 1, "one Person for Alice: {people:?}");
    // crm.csv comes before hr.csv in path order, so its values are kept.
    assert_eq!(alice[0]["properties"]["title"], "CTO");
    assert_eq!(alice[0]["properties"]["salary"], 250000);

    let held = held(&v);
    assert_eq!(held.len(), 2, "only Alice's two differing values: {held:?}");
    let title = hold_of(&held, "Person.title");
    assert_eq!(title["kind"], "property");
    assert_eq!(title["reason"], "conflict");
    assert_eq!(title["name"], "Alice Kim");
    let d = &title["detail"];
    assert_eq!(d["property"], "title");
    assert_eq!(d["kept"], "CTO");
    assert_eq!(d["kept_file"], "crm.csv");
    assert_eq!(d["kept_evidence"], CRM_ALICE);
    assert_eq!(d["dropped"], "Engineer");
    assert_eq!(d["dropped_file"], "hr.csv");
    assert_eq!(d["dropped_evidence"], HR_ALICE);
    assert_eq!(title["provenance"]["file"], "hr.csv");

    let salary = hold_of(&held, "Person.salary");
    assert_eq!(salary["reason"], "conflict");
    assert_eq!(salary["detail"]["kept"], 250000);
    assert_eq!(salary["detail"]["kept_file"], "crm.csv");
    assert_eq!(salary["detail"]["dropped"], 100000);
    assert_eq!(salary["detail"]["dropped_file"], "hr.csv");

    assert!(
        held.iter().all(|h| h["name"] != "Bob Lee"),
        "Bob states the same values in both files: {held:?}"
    );
}

#[test]
fn one_file_and_two_files_hold_the_same_conflicts() {
    let tmp = tempfile::tempdir().unwrap();
    fixture(tmp.path());
    let split = extract(tmp.path(), "in", &["--merge"]);
    let one = extract(tmp.path(), "one/all.csv", &[]);
    let expected: BTreeSet<(String, String)> = [
        ("Person.salary".to_string(), "salary".to_string()),
        ("Person.title".to_string(), "title".to_string()),
    ]
    .into();
    assert_eq!(conflict_pairs(&one), expected);
    assert_eq!(conflict_pairs(&split), expected);
}

#[test]
fn a_folder_with_other_files_holds_the_conflicts_too() {
    let tmp = tempfile::tempdir().unwrap();
    fixture(tmp.path());
    std::fs::write(tmp.path().join("in/notes.txt"), "Quarterly review notes.\n").unwrap();
    let v = extract(tmp.path(), "in", &["--merge"]);
    let held = held(&v);
    let d = &hold_of(&held, "Person.title")["detail"];
    assert_eq!(
        (d["kept"].as_str(), d["dropped"].as_str()),
        (Some("CTO"), Some("Engineer"))
    );
    assert_eq!(
        (d["kept_file"].as_str(), d["dropped_file"].as_str()),
        (Some("crm.csv"), Some("hr.csv"))
    );
}

#[test]
fn held_conflicts_reach_json_ld_and_auto_ontology_mcp() {
    let tmp = tempfile::tempdir().unwrap();
    fixture(tmp.path());
    for format in ["json_ld", "auto_ontology_mcp"] {
        let out = run_in(
            tmp.path(),
            &[
                "extract",
                "in",
                "--offline",
                "--merge",
                "--schema",
                "s.yaml",
                "-m",
                "strict",
                "-f",
                format,
            ],
        );
        let text = String::from_utf8(out).unwrap();
        assert!(
            text.contains("\"dropped_file\":\"hr.csv\"") && text.contains("Person.title"),
            "{format} carries the held conflict"
        );
    }
}
