//! End-to-end tests of the `ontology-anything` binary. No network, no API key.

use serde_json::Value;
use std::io::Write;
use std::process::{Command, Output, Stdio};

fn bin() -> Command {
    let mut c = Command::new(env!("CARGO_BIN_EXE_ontology-anything"));
    c.current_dir(env!("CARGO_MANIFEST_DIR"))
        .env_remove("OPENROUTER_API_KEY")
        .env_remove("ONTOLOGY_CONFIG")
        .env_remove("RUST_LOG");
    c
}

fn run(args: &[&str]) -> Output {
    bin().args(args).output().expect("binary runs")
}

fn json(out: &Output) -> Value {
    assert!(
        out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    serde_json::from_slice(&out.stdout).expect("stdout is JSON")
}

fn name_of<'a>(doc: &'a Value, id: &str) -> &'a str {
    doc["entities"]
        .as_array()
        .unwrap()
        .iter()
        .find(|e| e["id"] == id)
        .and_then(|e| e["properties"]["name"].as_str())
        .unwrap()
}

#[test]
fn help_lists_every_subcommand() {
    let out = run(&["--help"]);
    assert!(out.status.success());
    let help = String::from_utf8_lossy(&out.stdout);
    for cmd in ["extract", "serve", "doctor", "skill"] {
        assert!(help.contains(cmd), "missing {cmd} in help:\n{help}");
    }
}

#[test]
fn offline_extract_parses_a_table_with_zero_model_calls() {
    let doc = json(&run(&[
        "extract",
        "examples/team.csv",
        "--offline",
        "--schema",
        "examples/team.schema.yaml",
        "-m",
        "strict",
    ]));
    assert_eq!(doc["meta"]["ai_calls"], 0);
    assert_eq!(doc["meta"]["provider"], "offline");
    assert_eq!(doc["entities"].as_array().unwrap().len(), 11);

    let rels: Vec<(String, String, String)> = doc["relations"]
        .as_array()
        .unwrap()
        .iter()
        .map(|r| {
            (
                name_of(&doc, r["source_id"].as_str().unwrap()).to_string(),
                r["type"].as_str().unwrap().to_string(),
                name_of(&doc, r["target_id"].as_str().unwrap()).to_string(),
            )
        })
        .collect();
    assert!(rels.contains(&("Alex Chen".into(), "LEADS".into(), "Ontology Engine".into())));
    assert!(rels.contains(&(
        "Naru Sol".into(),
        "WORKS_AT".into(),
        "Developer Experience".into()
    )));

    // Every fact points back at the exact cell it came from.
    let text = std::fs::read_to_string("examples/team.csv").unwrap();
    for e in doc["entities"].as_array().unwrap() {
        let p = &e["provenance"][0];
        let (s, t) = (
            p["char_start"].as_u64().unwrap() as usize,
            p["char_end"].as_u64().unwrap() as usize,
        );
        let cell: String = text.chars().skip(s).take(t - s).collect();
        assert_eq!(cell, e["properties"]["name"].as_str().unwrap());
    }
}

#[test]
fn reads_stdin_and_writes_other_formats() {
    let mut child = bin()
        .args([
            "extract",
            "-",
            "--content-type",
            "text/csv",
            "--offline",
            "--schema",
            "examples/team.schema.yaml",
            "-f",
            "auto_ontology_mcp",
            "--title",
            "Team",
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    child
        .stdin
        .take()
        .unwrap()
        .write_all(&std::fs::read("examples/team.csv").unwrap())
        .unwrap();
    let doc = json(&child.wait_with_output().unwrap());
    assert_eq!(doc["source"]["title"], "Team");
    assert!(!doc["records"].as_array().unwrap().is_empty());
}

#[test]
fn writes_to_a_file_with_output_flag() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("out.json");
    let out = run(&[
        "extract",
        "examples/team.csv",
        "--offline",
        "--schema",
        "examples/team.schema.yaml",
        "-f",
        "json_ld",
        "-o",
        path.to_str().unwrap(),
    ]);
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(out.stdout.is_empty());
    let doc: Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    assert!(doc["@graph"].as_array().unwrap().len() >= 11);
}

/// The team table under a title and a paragraph, as Markdown and as HTML.
fn titled_team_docs() -> [(&'static str, String); 2] {
    let csv = std::fs::read_to_string("examples/team.csv").unwrap();
    let rows: Vec<Vec<&str>> = csv.lines().map(|l| l.split(',').collect()).collect();
    let mut md = String::from("# Team\n\nThe people behind the engine, one row per person.\n\n");
    for (i, r) in rows.iter().enumerate() {
        md.push_str(&format!("| {} |\n", r.join(" | ")));
        if i == 0 {
            md.push_str(&format!("|{}\n", "---|".repeat(r.len())));
        }
    }
    let mut html = String::from(
        "<html><body><h1>Team</h1><p>The people behind the engine, one row per person.</p><table>",
    );
    for (i, r) in rows.iter().enumerate() {
        let tag = if i == 0 { "th" } else { "td" };
        html.push_str("<tr>");
        for c in r {
            html.push_str(&format!("<{tag}>{c}</{tag}>"));
        }
        html.push_str("</tr>");
    }
    html.push_str("</table></body></html>");
    [("team.md", md), ("team.html", html)]
}

#[test]
fn offline_skips_prose_beside_a_table_and_keeps_the_table() {
    let dir = tempfile::tempdir().unwrap();
    for (name, body) in titled_team_docs() {
        let path = dir.path().join(name);
        std::fs::write(&path, body).unwrap();
        for strategy in ["grounded_v4", "grounded_v3", "grounded_v2"] {
            let out = bin()
                .env("NO_COLOR", "1")
                .args([
                    "extract",
                    path.to_str().unwrap(),
                    "--offline",
                    "--schema",
                    "examples/team.schema.yaml",
                    "-m",
                    "strict",
                    "--strategy",
                    strategy,
                ])
                .output()
                .unwrap();
            let doc = json(&out);
            assert_eq!(doc["meta"]["ai_calls"], 0, "{name} {strategy}");
            assert_eq!(
                doc["entities"].as_array().unwrap().len(),
                11,
                "{name} {strategy}"
            );
            assert!(
                !doc["relations"].as_array().unwrap().is_empty(),
                "{name} {strategy}"
            );
            let stderr = String::from_utf8_lossy(&out.stderr);
            assert!(
                stderr.contains("skipped prose"),
                "{name} {strategy}: {stderr}"
            );
        }
    }
}

#[test]
fn offline_prose_fails_with_a_clear_message() {
    let out = run(&[
        "extract",
        "datasets/sample/files/architecture_meeting.txt",
        "--offline",
    ]);
    assert!(!out.status.success());
    assert!(out.stdout.is_empty());
    assert!(String::from_utf8_lossy(&out.stderr).contains("offline mode"));
}

#[test]
fn missing_file_and_bad_schema_fail() {
    let out = run(&["extract", "no/such/file.txt"]);
    assert!(!out.status.success());
    assert!(String::from_utf8_lossy(&out.stderr).contains("cannot read no/such/file.txt"));

    let out = run(&[
        "extract",
        "examples/team.csv",
        "--schema",
        "examples/team.csv",
    ]);
    assert!(!out.status.success());
    assert!(String::from_utf8_lossy(&out.stderr).contains("invalid schema"));
}

#[test]
fn skill_install_writes_skill_md() {
    let dir = tempfile::tempdir().unwrap();
    let out = run(&["skill", "install", "--dir", dir.path().to_str().unwrap()]);
    assert!(out.status.success());
    let skill = std::fs::read_to_string(dir.path().join("ontology-anything/SKILL.md")).unwrap();
    assert_eq!(
        skill,
        std::fs::read_to_string("skills/ontology-anything/SKILL.md").unwrap()
    );
    assert!(skill.contains("name: ontology-anything"));
}

#[test]
fn skill_install_defaults_to_agents_standard_and_detected_agents() {
    let expected = std::fs::read_to_string("skills/ontology-anything/SKILL.md").unwrap();

    // Fresh HOME: only the cross-agent ~/.agents/skills folder is written.
    let home = tempfile::tempdir().unwrap();
    let out = bin()
        .args(["skill", "install"])
        .env("HOME", home.path())
        .env("USERPROFILE", home.path())
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert_eq!(
        std::fs::read_to_string(
            home.path()
                .join(".agents/skills/ontology-anything/SKILL.md")
        )
        .unwrap(),
        expected
    );
    assert!(!home
        .path()
        .join(".claude/skills/ontology-anything/SKILL.md")
        .exists());

    // When specific agent config dirs exist, install into them as well.
    std::fs::create_dir_all(home.path().join(".codex")).unwrap();
    std::fs::create_dir_all(home.path().join(".cursor")).unwrap();
    let out = bin()
        .args(["skill", "install"])
        .env("HOME", home.path())
        .env("USERPROFILE", home.path())
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    for rel in [
        ".agents/skills/ontology-anything/SKILL.md",
        ".codex/skills/ontology-anything/SKILL.md",
        ".cursor/skills/ontology-anything/SKILL.md",
    ] {
        assert_eq!(
            std::fs::read_to_string(home.path().join(rel)).unwrap(),
            expected,
            "{rel}"
        );
    }
    assert!(!home
        .path()
        .join(".claude/skills/ontology-anything/SKILL.md")
        .exists());
}

#[test]
fn skill_install_supports_each_agent_and_all() {
    let expected = std::fs::read_to_string("skills/ontology-anything/SKILL.md").unwrap();
    let cases = [
        ("agents", ".agents/skills/ontology-anything/SKILL.md"),
        ("claude", ".claude/skills/ontology-anything/SKILL.md"),
        ("codex", ".codex/skills/ontology-anything/SKILL.md"),
        (
            "antigravity",
            ".gemini/config/skills/ontology-anything/SKILL.md",
        ),
        ("grok", ".grok/skills/ontology-anything/SKILL.md"),
        ("muse", ".muse/skills/ontology-anything/SKILL.md"),
        ("cursor", ".cursor/skills/ontology-anything/SKILL.md"),
        ("gemini", ".gemini/skills/ontology-anything/SKILL.md"),
        (
            "opencode",
            ".config/opencode/skills/ontology-anything/SKILL.md",
        ),
        ("copilot", ".copilot/skills/ontology-anything/SKILL.md"),
        (
            "windsurf",
            ".codeium/windsurf/skills/ontology-anything/SKILL.md",
        ),
    ];
    for (agent, rel) in cases {
        let home = tempfile::tempdir().unwrap();
        let out = bin()
            .args(["skill", "install", "--agent", agent])
            .env("HOME", home.path())
            .env("USERPROFILE", home.path())
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "{agent}: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        assert_eq!(
            std::fs::read_to_string(home.path().join(rel)).unwrap(),
            expected,
            "{agent}"
        );
    }

    let home = tempfile::tempdir().unwrap();
    let out = bin()
        .args(["skill", "install", "--agent", "all"])
        .env("HOME", home.path())
        .env("USERPROFILE", home.path())
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    for (_, rel) in cases {
        assert!(
            home.path().join(rel).exists(),
            "missing {rel} for --agent all"
        );
    }
}

#[test]
fn skill_install_supports_project_scope() {
    let expected = std::fs::read_to_string("skills/ontology-anything/SKILL.md").unwrap();
    let project = tempfile::tempdir().unwrap();
    let home = tempfile::tempdir().unwrap();

    // Default --project writes .agents/skills
    let out = bin()
        .current_dir(project.path())
        .args(["skill", "install", "--project"])
        .env("HOME", home.path())
        .env("USERPROFILE", home.path())
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert_eq!(
        std::fs::read_to_string(
            project
                .path()
                .join(".agents/skills/ontology-anything/SKILL.md")
        )
        .unwrap(),
        expected
    );

    // Agent-specific --project writes that agent's project folder (e.g. .github/skills for copilot)
    let out = bin()
        .current_dir(project.path())
        .args(["skill", "install", "--project", "--agent", "copilot"])
        .env("HOME", home.path())
        .env("USERPROFILE", home.path())
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert_eq!(
        std::fs::read_to_string(
            project
                .path()
                .join(".github/skills/ontology-anything/SKILL.md")
        )
        .unwrap(),
        expected
    );
}

#[test]
fn doctor_reports_checks_as_json() {
    let home = tempfile::tempdir().unwrap();
    let out = bin()
        .args(["doctor", "--json"])
        .env("HOME", home.path())
        .env("USERPROFILE", home.path())
        .output()
        .unwrap();
    // No API key is a warning, not a failure.
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stdout)
    );
    let checks: Value = serde_json::from_slice(&out.stdout).unwrap();
    let names: Vec<&str> = checks
        .as_array()
        .unwrap()
        .iter()
        .map(|c| c["name"].as_str().unwrap())
        .collect();
    assert_eq!(names, ["config", "api_key", "ffmpeg", "agent_skill"]);
    assert_eq!(checks[1]["ok"], false);
    assert_eq!(checks[3]["ok"], false);
}

#[test]
fn doctor_detects_skills_for_any_agent_or_project() {
    // Personal install for a non-Claude agent (codex) is detected.
    let home = tempfile::tempdir().unwrap();
    let project = tempfile::tempdir().unwrap();
    let install = bin()
        .current_dir(project.path())
        .args(["skill", "install", "--agent", "codex"])
        .env("HOME", home.path())
        .env("USERPROFILE", home.path())
        .output()
        .unwrap();
    assert!(install.status.success());

    let out = bin()
        .current_dir(project.path())
        .args(["doctor", "--json"])
        .env("HOME", home.path())
        .env("USERPROFILE", home.path())
        .output()
        .unwrap();
    assert!(out.status.success());
    let checks: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(checks[3]["name"], "agent_skill");
    assert_eq!(checks[3]["ok"], true);
    assert!(checks[3]["detail"].as_str().unwrap().contains(".codex"));

    // Project-scoped install (e.g. .github/skills for copilot) is also detected.
    let fresh_home = tempfile::tempdir().unwrap();
    let install = bin()
        .current_dir(project.path())
        .args(["skill", "install", "--project", "--agent", "copilot"])
        .env("HOME", fresh_home.path())
        .env("USERPROFILE", fresh_home.path())
        .output()
        .unwrap();
    assert!(install.status.success());

    let out = bin()
        .current_dir(project.path())
        .args(["doctor", "--json"])
        .env("HOME", fresh_home.path())
        .env("USERPROFILE", fresh_home.path())
        .output()
        .unwrap();
    assert!(out.status.success());
    let checks: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(checks[3]["name"], "agent_skill");
    assert_eq!(checks[3]["ok"], true);
    assert!(checks[3]["detail"].as_str().unwrap().contains(".github"));
}

#[test]
fn plugin_manifests_are_valid() {
    for f in [
        ".claude-plugin/plugin.json",
        ".claude-plugin/marketplace.json",
    ] {
        let v: Value = serde_json::from_slice(&std::fs::read(f).unwrap()).unwrap();
        assert_eq!(v["name"], "ontology-anything", "{f}");
    }
}

#[path = "../crates/oa-convert/tests/fixtures/mod.rs"]
mod fixtures;

/// Serves one HTTP response on a local port and returns the base URL.
fn serve_once(content_type: &'static str, body: Vec<u8>) -> String {
    use std::io::Read;
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    std::thread::spawn(move || {
        if let Ok((mut s, _)) = listener.accept() {
            let mut buf = [0u8; 4096];
            let _ = s.read(&mut buf);
            let head = format!("HTTP/1.1 200 OK\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n", body.len());
            let _ = s.write_all(head.as_bytes());
            let _ = s.write_all(&body);
        }
    });
    format!("http://{addr}")
}

fn bin_no_proxy() -> Command {
    let mut c = bin();
    for k in [
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "ALL_PROXY",
        "http_proxy",
        "https_proxy",
        "all_proxy",
    ] {
        c.env_remove(k);
    }
    c
}

#[test]
fn extracts_from_a_url() {
    let base = serve_once(
        "text/csv; charset=utf-8",
        std::fs::read("examples/team.csv").unwrap(),
    );
    let out = bin_no_proxy()
        .args([
            "extract",
            &format!("{base}/data/team"),
            "--offline",
            "--schema",
            "examples/team.schema.yaml",
            "-m",
            "strict",
        ])
        .output()
        .unwrap();
    let doc = json(&out);
    assert_eq!(doc["entities"].as_array().unwrap().len(), 11);
}

#[cfg(feature = "documents")]
#[test]
fn url_format_comes_from_magic_bytes_when_the_server_is_vague() {
    let csv = std::fs::read_to_string("examples/team.csv").unwrap();
    let rows: Vec<Vec<&str>> = csv.lines().map(|l| l.split(',').collect()).collect();
    let rows: Vec<&[&str]> = rows.iter().map(Vec::as_slice).collect();
    let base = serve_once(
        "application/octet-stream",
        fixtures::xlsx(&[("Team", &rows)]),
    );
    let out = bin_no_proxy()
        .args([
            "extract",
            &format!("{base}/download?id=7"),
            "--offline",
            "--schema",
            "examples/team.schema.yaml",
            "-m",
            "strict",
        ])
        .output()
        .unwrap();
    let doc = json(&out);
    assert_eq!(doc["entities"][0]["provenance"][0]["sheet"], "Team");
}

#[cfg(feature = "documents")]
#[test]
fn extracts_every_supported_file_in_a_folder() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    std::fs::create_dir(root.join("sub")).unwrap();
    std::fs::copy("examples/team.csv", root.join("a_team.csv")).unwrap();
    let csv = std::fs::read_to_string("examples/team.csv").unwrap();
    let rows: Vec<Vec<&str>> = csv.lines().map(|l| l.split(',').collect()).collect();
    let rows: Vec<&[&str]> = rows.iter().map(Vec::as_slice).collect();
    std::fs::write(
        root.join("sub/b_team.xlsx"),
        fixtures::xlsx(&[("People", &rows)]),
    )
    .unwrap();
    std::fs::write(root.join(".hidden.csv"), "person\nGhost\n").unwrap();
    std::fs::write(root.join("c_blob.bin"), [0u8, 1, 2]).unwrap();
    std::fs::write(root.join("d_prose.txt"), "Plain prose needs a model.").unwrap();

    let out = run(&[
        "extract",
        root.to_str().unwrap(),
        "--offline",
        "--schema",
        "examples/team.schema.yaml",
        "-m",
        "strict",
    ]);
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let lines: Vec<Value> = String::from_utf8(out.stdout)
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    let files: Vec<&str> = lines.iter().map(|l| l["file"].as_str().unwrap()).collect();
    assert_eq!(files, vec!["a_team.csv", "d_prose.txt", "sub/b_team.xlsx"]);
    assert_eq!(
        lines[0]["ontology"]["entities"].as_array().unwrap().len(),
        11
    );
    assert!(lines[1]["error"].as_str().unwrap().contains("offline mode"));
    assert_eq!(
        lines[2]["ontology"]["entities"][0]["provenance"][0]["sheet"],
        "People"
    );
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        stderr.contains("c_blob.bin") && stderr.contains("unsupported"),
        "{stderr}"
    );
    assert!(!stderr.contains(".hidden"), "{stderr}");
}

#[test]
fn empty_or_unsupported_folder_fails() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("x.bin"), [0u8]).unwrap();
    let out = run(&[
        "extract",
        dir.path().to_str().unwrap(),
        "--offline",
        "--schema",
        "examples/team.schema.yaml",
    ]);
    assert!(!out.status.success());
    assert!(String::from_utf8_lossy(&out.stderr).contains("could not extract any file in"));
}

/// A result without its run time, which differs from run to run.
fn without_elapsed(mut v: Value) -> Value {
    if let Some(meta) = v.get_mut("meta").and_then(Value::as_object_mut) {
        meta.remove("elapsed_ms");
    }
    v
}

/// Two tables that share no entity, and a prose file offline mode cannot read.
fn tables_folder() -> tempfile::TempDir {
    let dir = tempfile::tempdir().unwrap();
    std::fs::copy("examples/team.csv", dir.path().join("a_team.csv")).unwrap();
    let mut orders = String::from("order_id,customer,city,amount,date\n");
    for i in 1..=30 {
        orders.push_str(&format!(
            "{i},Buyer {i},Zeta Town {},{i}.50,2026-01-{:02}\n",
            i % 3,
            i % 28 + 1
        ));
    }
    std::fs::write(dir.path().join("b_orders.csv"), orders).unwrap();
    std::fs::write(dir.path().join("c_prose.txt"), "Plain prose needs a model.").unwrap();
    dir
}

#[test]
fn folder_jsonl_wraps_each_engine_result_as_it_is() {
    let dir = tables_folder();
    let out = run(&[
        "extract",
        dir.path().to_str().unwrap(),
        "--offline",
        "--loss-report",
    ]);
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8(out.stdout).unwrap();
    assert!(stdout.ends_with('\n'));
    let rows: Vec<Value> = stdout
        .lines()
        .map(|l| serde_json::from_str(l).expect("one JSON object per line"))
        .collect();
    let keys = |v: &Value| {
        let mut k: Vec<String> = v.as_object().unwrap().keys().cloned().collect();
        k.sort();
        k
    };
    assert_eq!(rows.len(), 3);
    assert_eq!(keys(&rows[0]), ["file", "ontology"]);
    assert_eq!(keys(&rows[1]), ["file", "ontology"]);
    assert_eq!(keys(&rows[2]), ["error", "file"]);
    assert_eq!(rows[2]["file"], "c_prose.txt");

    for row in &rows[..2] {
        let file = row["file"].as_str().unwrap();
        // The loss report goes to stderr, not into the row.
        assert!(row["ontology"]["meta"].get("loss_report").is_none());
        // The row holds what extracting the file alone gives.
        let alone = json(&run(&[
            "extract",
            dir.path().join(file).to_str().unwrap(),
            "--offline",
        ]));
        assert_eq!(
            without_elapsed(row["ontology"].clone()),
            without_elapsed(alone),
            "{file}"
        );
    }
    let stderr = String::from_utf8_lossy(&out.stderr);
    let reports: Vec<Value> = stderr
        .lines()
        .filter_map(|l| serde_json::from_str::<Value>(l).ok())
        .filter(|v| v.get("loss_report").is_some())
        .collect();
    let files: Vec<&str> = reports.iter().filter_map(|r| r["file"].as_str()).collect();
    assert_eq!(files, ["a_team.csv", "b_orders.csv"], "{stderr}");
}

#[test]
fn merged_folder_keeps_the_property_graph_shape() {
    let dir = tables_folder();
    std::fs::remove_file(dir.path().join("c_prose.txt")).unwrap();
    let merged = json(&run(&[
        "extract",
        dir.path().to_str().unwrap(),
        "--offline",
        "--merge",
    ]));
    let alone: Vec<Value> = ["a_team.csv", "b_orders.csv"]
        .iter()
        .map(|f| {
            json(&run(&[
                "extract",
                dir.path().join(f).to_str().unwrap(),
                "--offline",
            ]))
        })
        .collect();
    let keys = |v: &Value| {
        let mut k: Vec<String> = v.as_object().unwrap().keys().cloned().collect();
        k.sort();
        k
    };
    assert_eq!(keys(&merged), keys(&alone[0]));
    assert_eq!(keys(&merged["meta"]), keys(&alone[0]["meta"]));
    assert_eq!(
        merged["meta"]["contract"],
        "ontology-anything-property-graph"
    );
    let count = |v: &Value, k: &str| v[k].as_array().unwrap().len();
    for k in ["entities", "relations"] {
        assert_eq!(
            count(&merged, k),
            count(&alone[0], k) + count(&alone[1], k),
            "{k}"
        );
    }
    // Every fact names the file it came from.
    assert!(merged["entities"]
        .as_array()
        .unwrap()
        .iter()
        .all(|e| e["provenance"][0]["file"].is_string()));

    // A text format of the merged graph is written as its text.
    let ttl = dir.path().join("merged.ttl");
    let out = run(&[
        "extract",
        dir.path().to_str().unwrap(),
        "--offline",
        "--merge",
        "-f",
        "turtle",
        "-o",
        ttl.to_str().unwrap(),
    ]);
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(std::fs::read_to_string(&ttl).unwrap().contains("@prefix"));
}

#[test]
fn streamed_result_is_the_same_in_a_file_and_a_failed_run_keeps_the_old_file() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("out.json");
    let out = run(&["extract", "examples/team.csv", "--offline"]);
    let stdout = String::from_utf8(out.stdout.clone()).unwrap();
    assert!(stdout.ends_with("}\n") && stdout.matches('\n').count() == 1);
    let printed = json(&out);
    let written = run(&[
        "extract",
        "examples/team.csv",
        "--offline",
        "-o",
        path.to_str().unwrap(),
    ]);
    assert!(written.status.success() && written.stdout.is_empty());
    let file: Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    assert_eq!(without_elapsed(file), without_elapsed(printed.clone()));
    // The pretty form is the same document.
    let pretty = json(&run(&[
        "extract",
        "examples/team.csv",
        "--offline",
        "--pretty",
    ]));
    assert_eq!(without_elapsed(pretty), without_elapsed(printed));

    // A run that fails before its result leaves the file as it was.
    std::fs::write(&path, "keep").unwrap();
    let prose = dir.path().join("prose.txt");
    std::fs::write(&prose, "Plain prose needs a model.").unwrap();
    let failed = run(&[
        "extract",
        prose.to_str().unwrap(),
        "--offline",
        "-o",
        path.to_str().unwrap(),
    ]);
    assert!(!failed.status.success());
    assert_eq!(std::fs::read_to_string(&path).unwrap(), "keep");

    // A file that cannot be created is named in the error.
    let bad = dir.path().join("missing").join("out.json");
    let failed = run(&[
        "extract",
        "examples/team.csv",
        "--offline",
        "-o",
        bad.to_str().unwrap(),
    ]);
    assert!(!failed.status.success());
    let stderr = String::from_utf8_lossy(&failed.stderr);
    assert!(
        stderr.contains("cannot write") && stderr.contains("out.json"),
        "{stderr}"
    );
}

#[test]
fn new_extensions_map_to_mime_types() {
    use ontology_engine::cli::content_type_for;
    use std::path::Path;
    let ooxml = "application/vnd.openxmlformats-officedocument";
    for (file, mime) in [
        ("a.pdf", "application/pdf".to_string()),
        ("a.docx", format!("{ooxml}.wordprocessingml.document")),
        ("a.PPTX", format!("{ooxml}.presentationml.presentation")),
        ("a.xlsx", format!("{ooxml}.spreadsheetml.sheet")),
        ("a.epub", "application/epub+zip".to_string()),
        ("a.eml", "message/rfc822".to_string()),
        ("a.hwp", "application/x-hwp".to_string()),
        ("a.HWPX", "application/hwp+zip".to_string()),
        ("a.gif", "image/gif".to_string()),
        ("a.bmp", "image/bmp".to_string()),
        ("a.tiff", "image/tiff".to_string()),
        ("a.tif", "image/tiff".to_string()),
    ] {
        assert_eq!(
            content_type_for(Path::new(file)),
            Some(mime.as_str()),
            "{file}"
        );
    }
}

// ---------------------------------------------------------------------------------------
// OA-120: custom schemas and model choice through the CLI, against a local fake OpenRouter.
// ---------------------------------------------------------------------------------------

const TICKET_SCHEMA: &str = r#"
entity_types:
  - name: Ticket
    description: A support ticket
    properties:
      ticket_id: { type: string, required: true }
      priority: { type: string, enum_values: [p1, p2, p3] }
      hours: { type: number }
    keys: [ticket_id]
  - name: Engineer
    properties:
      name: { type: string, required: true }
relation_types:
  - name: ASSIGNED_TO
    source: Ticket
    target: Engineer
    cardinality: many_to_one
    properties:
      since: { type: date }
constraints:
  - kind: pattern
    target: Ticket.ticket_id
    params: { pattern: "^T-\\d+$" }
"#;

const TICKET_DOCS: [(&str, &str, &str, &str); 2] = [
    ("a.txt", "Ticket T-1 has priority P1 and took 3.5 hours. Ticket T-1 is assigned to Ana Silva since 2024-05-02.", "T-1", "Ana Silva"),
    ("b.txt", "Ticket T-2 has priority P3. Ticket T-2 is assigned to Ben Ode.", "T-2", "Ben Ode"),
];

/// Fake OpenRouter on a local port: chat completions answer with ticket facts and record
/// the requested model; the Decisions API answers 404. Returns (base URL, models, decision calls).
fn fake_openrouter() -> (
    String,
    std::sync::Arc<std::sync::Mutex<Vec<String>>>,
    std::sync::Arc<std::sync::atomic::AtomicUsize>,
) {
    use std::io::{BufRead, BufReader, Read};
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{Arc, Mutex};
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let models = Arc::new(Mutex::new(Vec::new()));
    let decisions = Arc::new(AtomicUsize::new(0));
    let (m, d) = (models.clone(), decisions.clone());
    std::thread::spawn(move || {
        for stream in listener.incoming() {
            let Ok(mut stream) = stream else { continue };
            let (m, d) = (m.clone(), d.clone());
            std::thread::spawn(move || {
                let mut reader = BufReader::new(stream.try_clone().unwrap());
                let mut first = String::new();
                if reader.read_line(&mut first).is_err() {
                    return;
                }
                let mut len = 0usize;
                loop {
                    let mut h = String::new();
                    if reader.read_line(&mut h).unwrap_or(0) == 0 || h == "\r\n" {
                        break;
                    }
                    if let Some(v) = h.to_ascii_lowercase().strip_prefix("content-length:") {
                        len = v.trim().parse().unwrap_or(0);
                    }
                }
                let mut body = vec![0u8; len];
                let _ = reader.read_exact(&mut body);
                let req: Value = serde_json::from_slice(&body).unwrap_or(Value::Null);
                let (status, reply) = if first.contains("/alpha/decisions") {
                    d.fetch_add(1, Ordering::SeqCst);
                    ("404 Not Found", serde_json::json!({"error": "not enabled"}))
                } else {
                    let model = req["model"].as_str().unwrap_or_default().to_string();
                    m.lock().unwrap().push(model.clone());
                    let user = req["messages"][1]["content"][0]["text"]
                        .as_str()
                        .unwrap_or_default();
                    let mut ents = vec![];
                    let mut rels = vec![];
                    for (_, text, ticket, eng) in TICKET_DOCS {
                        if !user.contains(text) {
                            continue;
                        }
                        let prio = if ticket == "T-1" { "P1" } else { "P3" };
                        ents.push(serde_json::json!({"id": "t", "type": "Ticket", "name": ticket,
                            "properties": {"ticket_id": ticket, "priority": prio, "hours": "3.5 h"}, "evidence": format!("Ticket {ticket}")}));
                        ents.push(serde_json::json!({"id": "e", "type": "Engineer", "name": eng, "evidence": eng}));
                        rels.push(serde_json::json!({"type": "ASSIGNED_TO", "source_id": "t", "target_id": "e",
                            "properties": {"since": "May 2, 2024"}, "evidence": format!("Ticket {ticket} is assigned to {eng}")}));
                    }
                    let content =
                        serde_json::json!({"entities": ents, "relations": rels}).to_string();
                    (
                        "200 OK",
                        serde_json::json!({"model": model, "choices": [{"message": {"content": content}}],
                        "usage": {"prompt_tokens": 20, "completion_tokens": 10}}),
                    )
                };
                let body = reply.to_string();
                let _ = write!(
                    stream,
                    "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                );
            });
        }
    });
    (format!("http://{addr}/api/v1"), models, decisions)
}

#[test]
fn extract_follows_a_custom_schema_and_the_model_flag_over_a_folder() {
    let (base, models, decisions) = fake_openrouter();
    let dir = tempfile::tempdir().unwrap();
    let docs = dir.path().join("docs");
    std::fs::create_dir(&docs).unwrap();
    for (name, text, _, _) in TICKET_DOCS {
        std::fs::write(docs.join(name), text).unwrap();
    }
    let schema = dir.path().join("tickets.yaml");
    std::fs::write(&schema, TICKET_SCHEMA).unwrap();
    let out = bin_no_proxy()
        .env("OPENROUTER_API_KEY", "sk-or-test")
        .env("OPENROUTER_BASE_URL", &base)
        .args([
            "extract",
            docs.to_str().unwrap(),
            "--schema",
            schema.to_str().unwrap(),
            "-m",
            "strict",
            "--model",
            "acme/cli-model",
        ])
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let rows: Vec<Value> = String::from_utf8_lossy(&out.stdout)
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert_eq!(rows.len(), 2, "one line per document");
    for (row, (name, _, ticket, eng)) in rows.iter().zip(TICKET_DOCS) {
        assert_eq!(row["file"], name);
        let doc = &row["ontology"];
        assert_eq!(doc["meta"]["model_used"], "acme/cli-model");
        let t = doc["entities"]
            .as_array()
            .unwrap()
            .iter()
            .find(|e| e["type"] == "Ticket")
            .unwrap();
        assert_eq!(t["properties"]["ticket_id"], ticket);
        assert_eq!(
            t["properties"]["priority"],
            if ticket == "T-1" { "p1" } else { "p3" }
        );
        assert_eq!(t["properties"]["hours"], serde_json::json!(3.5));
        let e = doc["entities"]
            .as_array()
            .unwrap()
            .iter()
            .find(|e| e["type"] == "Engineer")
            .unwrap();
        assert_eq!(e["properties"]["name"], eng);
        let r = &doc["relations"][0];
        assert_eq!(r["type"], "ASSIGNED_TO");
        assert_eq!(r["properties"]["since"], "2024-05-02");
    }
    let seen = models.lock().unwrap().clone();
    assert!(
        !seen.is_empty() && seen.iter().all(|m| m == "acme/cli-model"),
        "{seen:?}"
    );
    // The Decisions API answered 404 on the first document; the second skipped it.
    assert_eq!(decisions.load(std::sync::atomic::Ordering::SeqCst), 1);
}

#[test]
fn extract_uses_the_config_file_model_when_no_flag_is_given() {
    let (base, models, decisions) = fake_openrouter();
    let dir = tempfile::tempdir().unwrap();
    let cfg = dir.path().join("engine.toml");
    std::fs::write(
        &cfg,
        format!(
            "[provider.openrouter]\nbase_url = \"{base}\"\napi_key = \"sk-or-test\"\n\
             text_model = \"acme/config-model\"\nfallback_models = []\ndecisions_enabled = false\n"
        ),
    )
    .unwrap();
    let schema = dir.path().join("tickets.yaml");
    std::fs::write(&schema, TICKET_SCHEMA).unwrap();
    let input = dir.path().join("a.txt");
    std::fs::write(&input, TICKET_DOCS[0].1).unwrap();
    let out = bin_no_proxy()
        .env("ONTOLOGY_CONFIG", &cfg)
        .args([
            "extract",
            input.to_str().unwrap(),
            "--schema",
            schema.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    let doc = json(&out);
    assert_eq!(doc["meta"]["model_used"], "acme/config-model");
    assert_eq!(doc["meta"]["schema_mode"], "hybrid");
    assert_eq!(doc["relations"][0]["type"], "ASSIGNED_TO");
    assert!(models
        .lock()
        .unwrap()
        .iter()
        .all(|m| m == "acme/config-model"));
    assert_eq!(decisions.load(std::sync::atomic::Ordering::SeqCst), 0);
}

#[test]
fn pin_models_flag_is_listed_in_help() {
    let out = run(&["extract", "--help"]);
    let help = String::from_utf8_lossy(&out.stdout);
    assert!(help.contains("--pin-models"), "{help}");
    assert!(help.contains("--model"));
}

#[test]
fn skill_install_detects_antigravity_grok_muse() {
    let expected = std::fs::read_to_string("skills/ontology-anything/SKILL.md").unwrap();
    let home = tempfile::tempdir().unwrap();
    let project = tempfile::tempdir().unwrap();
    for dir in [".gemini/antigravity-cli", ".grok", ".muse"] {
        std::fs::create_dir_all(home.path().join(dir)).unwrap();
    }
    let out = bin()
        .current_dir(project.path())
        .args(["skill", "install"])
        .env("HOME", home.path())
        .env("USERPROFILE", home.path())
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    for rel in [
        ".agents/skills/ontology-anything/SKILL.md",
        ".gemini/config/skills/ontology-anything/SKILL.md",
        ".grok/skills/ontology-anything/SKILL.md",
        ".muse/skills/ontology-anything/SKILL.md",
    ] {
        assert_eq!(
            std::fs::read_to_string(home.path().join(rel)).unwrap(),
            expected,
            "{rel}"
        );
    }

    let out = bin()
        .current_dir(project.path())
        .args(["doctor", "--json"])
        .env("HOME", home.path())
        .env("USERPROFILE", home.path())
        .output()
        .unwrap();
    let checks: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(checks[3]["name"], "agent_skill");
    assert_eq!(checks[3]["ok"], true);
    let detail = checks[3]["detail"].as_str().unwrap();
    let detail_norm = detail.replace('\\', "/");
    for dir in [".gemini/config/skills", ".grok/skills", ".muse/skills"] {
        assert!(detail_norm.contains(dir), "doctor misses {dir}: {detail}");
    }

    // Project installs for every agent write the shared `.agents/skills` folder once.
    let out = bin()
        .current_dir(project.path())
        .args(["skill", "install", "--project", "--agent", "all"])
        .env("HOME", home.path())
        .env("USERPROFILE", home.path())
        .output()
        .unwrap();
    assert!(out.status.success());
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stdout_norm = stdout.replace('\\', "/");
    assert_eq!(
        stdout_norm.matches(".agents/skills/").count(),
        1,
        "{stdout}"
    );
    for rel in [".grok/skills", ".muse/skills"] {
        assert!(project
            .path()
            .join(rel)
            .join("ontology-anything/SKILL.md")
            .exists());
    }
}

/// Agents the user ranks first, in order; every other agent follows.
const AGENT_PRIORITY: [&str; 5] = ["claude", "codex", "antigravity", "grok", "muse"];

fn priority_prefix_holds(found: &[String], what: &str) {
    assert!(found.len() > AGENT_PRIORITY.len(), "{what}: {found:?}");
    assert_eq!(&found[..AGENT_PRIORITY.len()], AGENT_PRIORITY, "{what}");
}

#[test]
fn skill_help_lists_agents_in_priority_order() {
    let out = bin().args(["skill", "install", "--help"]).output().unwrap();
    assert!(out.status.success());
    let help = String::from_utf8_lossy(&out.stdout);
    let values = help
        .lines()
        .find_map(|l| l.split("[possible values: ").nth(1))
        .map(|v| {
            v.trim_end_matches(']')
                .split(", ")
                .map(String::from)
                .collect::<Vec<_>>()
        })
        .or_else(|| {
            // Long help lists one `- name: description` line per value.
            let v: Vec<String> = help
                .lines()
                .filter_map(|l| l.trim().strip_prefix("- "))
                .filter_map(|l| l.split(':').next())
                .map(|s| s.trim().to_string())
                .collect();
            (!v.is_empty()).then_some(v)
        })
        .expect("agent values in help");
    priority_prefix_holds(&values, "skill install --help");
}

#[test]
fn readme_lists_agents_in_priority_order() {
    let readme = std::fs::read_to_string("README.md").unwrap();
    // The per-agent table sits in docs/agents.md; the README keeps the install example.
    let agents = std::fs::read_to_string("docs/agents.md").unwrap();
    assert!(
        readme.contains("(docs/agents.md)"),
        "README does not link docs/agents.md"
    );
    let rows: Vec<String> = agents
        .lines()
        .filter(|l| l.starts_with("| ") && l.contains("| `--agent "))
        .filter_map(|l| l.split("`--agent ").nth(1))
        .map(|s| s.split('`').next().unwrap().to_string())
        .collect();
    priority_prefix_holds(&rows, "docs/agents.md agent table");
    for name in ["Google Antigravity", "xAI Grok", "Meta Muse"] {
        assert!(
            agents
                .lines()
                .any(|l| l.starts_with(&format!("| {name} |"))),
            "docs/agents.md table misses {name}"
        );
    }
    let example = readme
        .lines()
        .find(|l| l.contains("skill install --agent claude"))
        .expect("install example for claude");
    let listed: Vec<String> = example
        .split("--agent ")
        .nth(1)
        .unwrap()
        .split([' ', ',', '#'])
        .filter(|s| !s.is_empty() && *s != "or")
        .map(String::from)
        .collect();
    priority_prefix_holds(&listed, "README install example");
}

#[test]
fn source_uri_flag_and_url_input_populate_source_uri() {
    // 1. Explicit `--source-uri` flag on file input.
    let doc = json(&run(&[
        "extract",
        "examples/team.csv",
        "--offline",
        "--schema",
        "examples/team.schema.yaml",
        "-f",
        "auto_ontology_mcp",
        "--source-uri",
        "https://example.com/docs/team.csv",
    ]));
    assert_eq!(doc["source"]["uri"], "https://example.com/docs/team.csv");

    // 2. `--merge` folder input preserves `--source-uri`.
    let dir = tempfile::tempdir().unwrap();
    std::fs::copy("examples/team.csv", dir.path().join("team.csv")).unwrap();
    let merged = json(&run(&[
        "extract",
        dir.path().to_str().unwrap(),
        "--merge",
        "--offline",
        "--schema",
        "examples/team.schema.yaml",
        "-f",
        "auto_ontology_mcp",
        "--source-uri",
        "https://example.com/docs/merged-team",
    ]));
    assert_eq!(
        merged["source"]["uri"],
        "https://example.com/docs/merged-team"
    );

    // 3. URL input automatically sets `source.uri` to the input URL unless overridden.
    use std::io::Read;
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let csv = std::fs::read("examples/team.csv").unwrap();
    let csv_for_server = csv.clone();
    let server = std::thread::spawn(move || {
        for _ in 0..2 {
            let (mut stream, _) = listener.accept().unwrap();
            let mut req_buf = [0u8; 1024];
            let _ = stream.read(&mut req_buf);
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: text/csv\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                csv_for_server.len()
            );
            stream.write_all(resp.as_bytes()).unwrap();
            stream.write_all(&csv_for_server).unwrap();
            stream.flush().unwrap();
        }
    });

    let url = format!("http://{addr}/team.csv");
    let from_url = json(&run(&[
        "extract",
        &url,
        "--offline",
        "--schema",
        "examples/team.schema.yaml",
        "-f",
        "auto_ontology_mcp",
    ]));
    assert_eq!(from_url["source"]["uri"], url);

    let overridden = json(&run(&[
        "extract",
        &url,
        "--offline",
        "--schema",
        "examples/team.schema.yaml",
        "-f",
        "auto_ontology_mcp",
        "--source-uri",
        "https://canonical.example.com/team.csv",
    ]));
    assert_eq!(
        overridden["source"]["uri"],
        "https://canonical.example.com/team.csv"
    );
    server.join().unwrap();
}

#[test]
fn on_conflict_and_create_missing_refs_cli_flags_populate_aom_records() {
    let doc = json(&run(&[
        "extract",
        "examples/team.csv",
        "--offline",
        "--schema",
        "examples/team.schema.yaml",
        "-f",
        "auto_ontology_mcp",
        "--on-conflict",
        "flag",
        "--create-missing-refs",
        "false",
    ]));
    let records = doc["records"].as_array().expect("records array");
    assert!(!records.is_empty(), "expected non-empty records batches");
    for batch in records {
        assert_eq!(batch["on_conflict"], "flag");
        assert_eq!(batch["create_missing_refs"], false);
    }

    // `--no-create-missing-refs` shorthand and `--merge` folder path also forward both options.
    let dir = tempfile::tempdir().unwrap();
    std::fs::copy("examples/team.csv", dir.path().join("team.csv")).unwrap();
    let merged = json(&run(&[
        "extract",
        dir.path().to_str().unwrap(),
        "--merge",
        "--offline",
        "--schema",
        "examples/team.schema.yaml",
        "-f",
        "auto_ontology_mcp",
        "--on-conflict",
        "skip",
        "--no-create-missing-refs",
    ]));
    let merged_records = merged["records"].as_array().expect("merged records array");
    assert!(
        !merged_records.is_empty(),
        "expected non-empty merged records batches"
    );
    for batch in merged_records {
        assert_eq!(batch["on_conflict"], "skip");
        assert_eq!(batch["create_missing_refs"], false);
    }
}
