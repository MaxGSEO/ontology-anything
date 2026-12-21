//! The algorithm and the output format swap independently: every strategy, built-in or
//! bring-your-own, runs into every output format from the same CLI call with one flag
//! changed. Offline, no API key. Text formats are parse-checked, and each carries the
//! run's `meta.extraction_strategy` in its own way.

use serde_json::Value;
use std::collections::HashSet;
use std::path::Path;
use std::process::Command;

const TEXT: &str =
    "Alex Chen designs the Ontology Engine. The Core Platform Team owns the Ontology Engine.";

/// (format flag, top-level keys the format must have)
const JSON_FORMATS: [(&str, &[&str]); 3] = [
    ("property_graph", &["meta", "entities", "relations"]),
    ("json_ld", &["@context", "meta", "@graph"]),
    (
        "auto_ontology_mcp",
        &["meta", "source", "entities", "records", "concepts"],
    ),
];
const TEXT_FORMATS: [&str; 4] = ["turtle", "neo4j_csv", "graphml", "mermaid"];

#[test]
fn the_matrix_covers_every_output_format() {
    let names: HashSet<&str> = JSON_FORMATS
        .iter()
        .map(|(f, _)| *f)
        .chain(TEXT_FORMATS)
        .collect();
    for f in ontology_engine::schema::OutputFormat::ALL {
        assert!(
            names.contains(f.as_str()),
            "{} is not in the matrix",
            f.as_str()
        );
    }
}

fn run(args: &[&str]) -> Vec<u8> {
    let out = Command::new(env!("CARGO_BIN_EXE_ontology-anything"))
        .current_dir(env!("CARGO_MANIFEST_DIR"))
        .env_remove("OPENROUTER_API_KEY")
        .env_remove("ONTOLOGY_CONFIG")
        .env_remove("ONTOLOGY_DEFAULT_STRATEGY")
        .env_remove("RUST_LOG")
        .arg("extract")
        .args(args)
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "{args:?}: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    out.stdout
}

fn extract(args: &[&str]) -> Value {
    serde_json::from_slice(&run(args)).expect("stdout is JSON")
}

fn has_facts(format: &str, doc: &Value) -> bool {
    let key = match format {
        "json_ld" => "@graph",
        "auto_ontology_mcp" => "records",
        _ => "entities",
    };
    doc[key].as_array().is_some_and(|a| !a.is_empty())
}

/// What the property graph of the same run holds: entity count, and relations whose
/// two ends are entities.
struct Expected {
    entities: usize,
    relations: usize,
    strategy: String,
}

fn expected(pg: &Value, strategy: &str) -> Expected {
    let ids: HashSet<&str> = pg["entities"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|e| e["id"].as_str())
        .collect();
    let relations = pg["relations"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|r| {
            ids.contains(r["source_id"].as_str().unwrap_or(""))
                && ids.contains(r["target_id"].as_str().unwrap_or(""))
        })
        .count();
    Expected {
        entities: ids.len(),
        relations,
        strategy: strategy.to_string(),
    }
}

fn check_turtle(text: &str, want: &Expected, ctx: &str) {
    assert!(text.contains("@prefix rdf: <"), "{ctx}: no prefixes");
    let triples = ontology_engine::schema::turtle::parse_triples(text)
        .unwrap_or_else(|e| panic!("{ctx}: not Turtle: {e}\n{text}"));
    let vocab = "urn:ontology-anything:vocab:";
    let rdf_type = "http://www.w3.org/1999/02/22-rdf-syntax-ns#type";
    assert!(
        triples
            .iter()
            .any(|(_, p, o)| p == &format!("{vocab}extraction_strategy") && o == &want.strategy),
        "{ctx}: no oa:extraction_strategy \"{}\"",
        want.strategy
    );
    let typed: HashSet<&str> = triples
        .iter()
        .filter(|(s, p, _)| p == rdf_type && s.starts_with("urn:ontology-anything:entity:"))
        .map(|(s, ..)| s.as_str())
        .collect();
    assert_eq!(typed.len(), want.entities, "{ctx}: entity subjects");
    if want.relations > 0 {
        let edges = triples
            .iter()
            .filter(|(s, p, o)| {
                typed.contains(s.as_str()) && typed.contains(o.as_str()) && p.starts_with(vocab)
            })
            .count();
        assert!(edges > 0, "{ctx}: no entity-to-entity triple");
    }
}

fn check_graphml(text: &str, want: &Expected, ctx: &str) {
    use quick_xml::events::Event;
    let mut reader = quick_xml::Reader::from_str(text);
    reader.config_mut().check_end_names = true;
    let (mut keys, mut nodes) = (HashSet::new(), HashSet::new());
    let mut edges: Vec<(String, String)> = Vec::new();
    let mut data_keys: Vec<String> = Vec::new();
    let mut in_strategy = false;
    let mut strategy = String::new();
    let mut depth = 0i32;
    loop {
        let ev = reader
            .read_event()
            .unwrap_or_else(|e| panic!("{ctx}: GraphML is not well-formed XML: {e}"));
        let attr = |e: &quick_xml::events::BytesStart, name: &[u8]| -> String {
            e.try_get_attribute(name)
                .unwrap()
                .map(|a| {
                    a.normalized_value(quick_xml::XmlVersion::Implicit1_0)
                        .unwrap()
                        .into_owned()
                })
                .unwrap_or_default()
        };
        match &ev {
            Event::Start(e) | Event::Empty(e) => {
                if matches!(ev, Event::Start(_)) {
                    depth += 1;
                }
                match e.name().as_ref() {
                    b"key" => {
                        keys.insert(attr(e, b"id"));
                    }
                    b"node" => {
                        assert!(nodes.insert(attr(e, b"id")), "{ctx}: duplicate node id");
                    }
                    b"edge" => edges.push((attr(e, b"source"), attr(e, b"target"))),
                    b"data" => {
                        let k = attr(e, b"key");
                        in_strategy = k == "g_extraction_strategy";
                        data_keys.push(k);
                    }
                    _ => {}
                }
            }
            Event::Text(t) if in_strategy => {
                strategy.push_str(&t.decode().unwrap());
            }
            Event::End(_) => {
                depth -= 1;
                in_strategy = false;
            }
            Event::Eof => break,
            _ => {}
        }
    }
    assert_eq!(depth, 0, "{ctx}: unbalanced elements");
    assert_eq!(
        strategy, want.strategy,
        "{ctx}: graph-level extraction_strategy"
    );
    assert_eq!(nodes.len(), want.entities, "{ctx}: nodes");
    assert_eq!(edges.len(), want.relations, "{ctx}: edges");
    for (s, t) in &edges {
        assert!(
            nodes.contains(s) && nodes.contains(t),
            "{ctx}: dangling edge"
        );
    }
    for k in &data_keys {
        assert!(keys.contains(k), "{ctx}: <data key={k}> has no <key>");
    }
}

/// Splits one CSV record line by line, honoring quotes (fields here hold no newlines).
fn csv_fields(line: &str) -> Vec<String> {
    let (mut out, mut cur, mut quoted) = (Vec::new(), String::new(), false);
    let mut chars = line.chars().peekable();
    while let Some(c) = chars.next() {
        match (c, quoted) {
            ('"', true) if chars.peek() == Some(&'"') => {
                cur.push('"');
                chars.next();
            }
            ('"', _) => quoted = !quoted,
            (',', false) => out.push(std::mem::take(&mut cur)),
            (c, _) => cur.push(c),
        }
    }
    out.push(cur);
    out
}

fn check_neo4j(dir: &Path, want: &Expected, ctx: &str) {
    let read = |f: &str| std::fs::read_to_string(dir.join(f)).unwrap();
    let nodes = read("nodes.csv");
    let rels = read("relationships.csv");
    let meta: Value = serde_json::from_str(&read("meta.json")).unwrap();
    assert_eq!(
        meta["extraction_strategy"], want.strategy,
        "{ctx}: meta.json"
    );

    let mut lines = nodes.lines();
    let header = csv_fields(lines.next().unwrap());
    assert_eq!(&header[..2], ["id:ID", ":LABEL"], "{ctx}: nodes header");
    assert!(header.contains(&"aliases:string[]".to_string()));
    let rows: Vec<Vec<String>> = lines.map(csv_fields).collect();
    assert_eq!(rows.len(), want.entities, "{ctx}: node rows");
    let ids: HashSet<&str> = rows.iter().map(|r| r[0].as_str()).collect();
    assert_eq!(ids.len(), rows.len(), "{ctx}: node ids are unique");
    for r in &rows {
        assert_eq!(r.len(), header.len(), "{ctx}: node row width");
        assert!(!r[1].is_empty(), "{ctx}: node without a label");
    }

    let mut lines = rels.lines();
    let header = csv_fields(lines.next().unwrap());
    assert_eq!(
        &header[..3],
        [":START_ID", ":END_ID", ":TYPE"],
        "{ctx}: relationships header"
    );
    let rows: Vec<Vec<String>> = lines.map(csv_fields).collect();
    assert_eq!(rows.len(), want.relations, "{ctx}: relationship rows");
    for r in &rows {
        assert_eq!(r.len(), header.len(), "{ctx}: relationship row width");
        assert!(ids.contains(r[0].as_str()) && ids.contains(r[1].as_str()));
    }
}

fn check_mermaid(text: &str, want: &Expected, ctx: &str) {
    assert!(
        text.contains(&format!("%% meta.extraction_strategy: {}\n", want.strategy)),
        "{ctx}: no meta comment"
    );
    let body: Vec<&str> = text
        .lines()
        .filter(|l| !l.trim_start().starts_with("%%"))
        .collect();
    assert!(
        body[0] == "graph LR" || body[0].starts_with("flowchart"),
        "{ctx}: starts with {}",
        body[0]
    );
    let safe = |id: &str| {
        id.starts_with("n_") && id.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')
    };
    let mut nodes = HashSet::new();
    let mut edges = 0;
    for l in &body[1..] {
        let l = l.trim();
        if let Some((a, rest)) = l.split_once(" -->|\"") {
            let (_, b) = rest.split_once("\"| ").expect("edge label");
            assert!(safe(a) && safe(b), "{ctx}: edge ids {a} {b}");
            assert!(
                nodes.contains(a) && nodes.contains(b),
                "{ctx}: edge to undeclared node"
            );
            edges += 1;
        } else {
            let (id, label) = l.split_once("[\"").expect("node line");
            assert!(safe(id), "{ctx}: node id {id}");
            assert!(label.ends_with("\"]") && !label[..label.len() - 2].contains('"'));
            nodes.insert(id);
        }
    }
    assert_eq!(nodes.len(), want.entities, "{ctx}: nodes");
    assert_eq!(edges, want.relations, "{ctx}: edges");
    assert!(edges > 0, "{ctx}: no edges");
}

#[test]
fn every_strategy_runs_into_every_output_format() {
    let dir = tempfile::tempdir().unwrap();
    let notes = dir.path().join("notes.txt");
    std::fs::write(&notes, TEXT).unwrap();
    let notes = notes.to_str().unwrap();

    // (strategy flag, input args, name the run reports)
    let builtin = [
        "examples/team.csv",
        "--schema",
        "examples/team.schema.yaml",
        "--offline",
    ];
    let runs: [(&str, &[&str], &str); 3] = [
        ("grounded_v17", &builtin, "grounded_v17"),
        ("grounded_v3", &builtin, "grounded_v3"),
        ("examples/plugins/cooccurrence.py", &[notes], "cooccurrence"),
    ];

    for (strategy, input, reported) in runs {
        let mut want = None;
        for (format, keys) in JSON_FORMATS {
            let mut args = input.to_vec();
            args.extend(["--strategy", strategy, "-f", format]);
            let doc = extract(&args);
            for key in keys {
                assert!(
                    doc.get(key).is_some(),
                    "{strategy} → {format}: no `{key}` in {doc}"
                );
            }
            assert_eq!(
                doc["meta"]["extraction_strategy"], reported,
                "{strategy} → {format}"
            );
            assert!(
                has_facts(format, &doc),
                "{strategy} → {format}: empty {doc}"
            );
            if format == "property_graph" {
                want = Some(expected(&doc, reported));
            }
        }
        let want = want.unwrap();
        assert!(want.entities > 0 && want.relations > 0, "{strategy}");
        for format in TEXT_FORMATS {
            let ctx = format!("{strategy} → {format}");
            let mut args = input.to_vec();
            args.extend(["--strategy", strategy, "-f", format]);
            if format == "neo4j_csv" {
                let out = dir.path().join(format!("neo4j-{reported}"));
                let out_s = out.to_str().unwrap().to_string();
                args.extend(["-o", &out_s]);
                run(&args);
                check_neo4j(&out, &want, &ctx);
                // Without -o, one JSON object holds the files and the meta.
                args.truncate(args.len() - 2);
                let env = extract(&args);
                assert_eq!(env["format"], "neo4j_csv");
                assert_eq!(env["meta"]["extraction_strategy"], reported);
                assert!(env["files"]["nodes.csv"]
                    .as_str()
                    .unwrap()
                    .starts_with("id:ID,"));
                continue;
            }
            let text = String::from_utf8(run(&args)).unwrap();
            match format {
                "turtle" => check_turtle(&text, &want, &ctx),
                "graphml" => check_graphml(&text, &want, &ctx),
                "mermaid" => check_mermaid(&text, &want, &ctx),
                _ => unreachable!(),
            }
        }
    }
}
