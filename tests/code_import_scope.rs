use serde_json::Value;
use std::process::Command;

#[test]
fn resolves_only_visible_python_imports_at_the_call_site() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("scope.py");
    for module in [false, true] {
        for reversed in [false, true] {
            let mut source = String::new();
            let mut expected = Vec::new();
            if module {
                source.push_str("from root import run as go\n");
            }
            let mut functions = [("a", "alpha"), ("b", "beta")];
            if reversed {
                functions.reverse();
            }
            for (name, package) in functions {
                source.push_str(&format!(
                    "def {name}():\n    from {package} import run as go\n    go()\n"
                ));
                expected.push((
                    format!("scope.{name}"),
                    format!("{package}.run"),
                    source.lines().count(),
                ));
            }
            source.push_str("def shadow(go):\n    go()\ndef outer():\n    from nested import run as go\n    def inner():\n        go()\n");
            expected.push((
                "scope.outer.inner".into(),
                "nested.run".into(),
                source.lines().count(),
            ));
            source.push_str("def other():\n    go()\n");
            if module {
                expected.push((
                    "scope.other".into(),
                    "root.run".into(),
                    source.lines().count(),
                ));
            }
            std::fs::write(&path, source).unwrap();
            let out = Command::new(env!("CARGO_BIN_EXE_ontology-anything"))
                .args(["extract", "--offline"])
                .arg(&path)
                .output()
                .unwrap();
            assert!(
                out.status.success(),
                "{}",
                String::from_utf8_lossy(&out.stderr)
            );
            let graph: Value = serde_json::from_slice(&out.stdout).unwrap();
            let name = |id: &Value| {
                graph["entities"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .find(|e| e["id"] == *id)
                    .unwrap()["properties"]["name"]
                    .as_str()
                    .unwrap()
                    .to_owned()
            };
            let mut actual = Vec::new();
            for edge in graph["relations"]
                .as_array()
                .unwrap()
                .iter()
                .filter(|r| r["type"] == "CALLS")
            {
                let at = &edge["provenance"][0];
                assert_eq!(at["file"], "scope.py");
                assert_eq!(at["evidence"], "go()");
                actual.push((
                    name(&edge["source_id"]),
                    name(&edge["target_id"]),
                    at["line"].as_u64().unwrap() as usize,
                ));
            }
            expected.sort();
            actual.sort();
            assert_eq!(actual, expected);
        }
    }
}
