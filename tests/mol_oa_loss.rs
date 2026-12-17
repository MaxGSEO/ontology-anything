//! Meta Ontology Lean's `meta-ontology oa-loss` (MOL-122, meta-ontology-lean bb1b0c3f)
//! reads one run of `tests/fixtures/mol_oa_loss` back in four formats and compares what
//! it finds with each format's `--loss-report`. Against `54bdeea6` it found 10 claims
//! that did not hold:
//!
//! * Turtle and JSON-LD asserted the superseded `Cleo WORKS_FOR Acme` as a plain triple
//!   (edge), which RDF reads as current whatever the `rdf:Statement` about it says, and
//!   still claimed `fact_status` 2 of 2.
//! * `neo4j_csv` counted rules that only `extensions.custom.ontology_anything` of its
//!   `schema.ogs.json` holds (Neo4j does not read it) as preserved, and inheritance as
//!   3 of 3.
//!
//! The run below is the command MOL's `bench/oa_loss.py make` runs, offline: the strategy
//! is the fixture's `python3` plugin, no model and no network.

use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::process::Command;

use serde_json::{json, Value};

use ontology_engine::ir::OntologyIR;
use ontology_engine::schema::turtle::parse_triples;
use ontology_engine::schema::OutputFormat;
use ontology_engine::serializer::loss_report::compute_loss_report;
use ontology_engine::serializer::{envelope_content, serialize_ir};

const RDF: &str = "http://www.w3.org/1999/02/22-rdf-syntax-ns#";
const LABEL: &str = "http://www.w3.org/2000/01/rdf-schema#label";

/// Rules `schema.ogs.json` keeps only in `extensions.custom.ontology_anything`.
const EXTENSION_ONLY: [&str; 7] = [
    "disjoint_with",
    "property_disjoint_with",
    "symmetric",
    "transitive",
    "inverse_of",
    "asymmetric",
    "property_chain",
];

fn fixtures() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/mol_oa_loss")
}

/// The loss report the CLI printed: the stderr line that is a JSON report.
fn report_line(stderr: &str) -> Value {
    stderr
        .lines()
        .filter(|l| l.trim_start().starts_with('{'))
        .filter_map(|l| serde_json::from_str::<Value>(l.trim()).ok())
        .find(|j| j.get("format").is_some() || j.get("loss_report").is_some())
        .map(|j| j.get("loss_report").cloned().unwrap_or(j))
        .unwrap_or_else(|| panic!("no loss_report on stderr: {stderr}"))
}

/// `ontology-anything extract loss.txt --schema loss.schema.yaml --strategy
/// loss_plugin.py -m strict -f <format> --loss-report -o <out>`, as MOL runs it.
fn run(dir: &Path, format: &str) -> (PathBuf, Value) {
    let out = dir.join(format);
    let res = Command::new(env!("CARGO_BIN_EXE_ontology-anything"))
        .current_dir(fixtures())
        .env_remove("OPENROUTER_API_KEY")
        .env_remove("ONTOLOGY_CONFIG")
        .env_remove("ONTOLOGY_DEFAULT_STRATEGY")
        .env_remove("RUST_LOG")
        .args([
            "extract",
            "loss.txt",
            "--schema",
            "loss.schema.yaml",
            "--strategy",
            "loss_plugin.py",
        ])
        .args(["-m", "strict", "-f", format, "--loss-report", "-o"])
        .arg(&out)
        .output()
        .expect("ontology-anything runs");
    let stderr = String::from_utf8_lossy(&res.stderr);
    assert!(res.status.success(), "{format}: {stderr}");
    (out, report_line(&stderr))
}

fn kept(report: &Value, feature: &str) -> Value {
    report[feature].clone()
}

fn has(list: &Value, feature: &str) -> bool {
    list.as_array()
        .unwrap()
        .iter()
        .any(|x| x == feature || x["feature"] == feature)
}

/// One Turtle document as triples, with the `rdf:Statement`s that carry a status.
struct Ttl {
    triples: HashSet<(String, String, String)>,
}

impl Ttl {
    fn parse(text: &str) -> Self {
        Self {
            triples: parse_triples(text)
                .expect("Turtle parses")
                .into_iter()
                .collect(),
        }
    }

    fn objects(&self, s: &str, p: &str) -> Vec<&str> {
        self.triples
            .iter()
            .filter(|(a, b, _)| a == s && b == p)
            .map(|(_, _, o)| o.as_str())
            .collect()
    }

    fn label(&self, s: &str) -> String {
        self.objects(s, LABEL)
            .first()
            .copied()
            .unwrap_or("")
            .to_string()
    }

    /// `(subject, predicate, object, status)` of every statement with a status.
    fn statuses(&self) -> Vec<(String, String, String, String)> {
        let mut out = Vec::new();
        for (st, p, status) in &self.triples {
            if !p.ends_with("factStatus") {
                continue;
            }
            let one = |k: &str| {
                self.objects(st, &format!("{RDF}{k}"))
                    .first()
                    .map(|x| x.to_string())
            };
            if let (Some(s), Some(p), Some(o)) = (one("subject"), one("predicate"), one("object")) {
                out.push((s, p, o, status.clone()));
            }
        }
        out
    }

    /// Facts with a status that no plain triple asserts as current: nodes that carry the
    /// status themselves, and statements whose triple is not asserted on its own.
    fn retired(&self) -> usize {
        let nodes = self
            .triples
            .iter()
            .filter(|(s, p, _)| {
                p.ends_with("factStatus") && self.objects(s, &format!("{RDF}subject")).is_empty()
            })
            .count();
        let statements = self
            .statuses()
            .into_iter()
            .filter(|(s, p, o, _)| !self.triples.contains(&(s.clone(), p.clone(), o.clone())))
            .count();
        nodes + statements
    }
}

fn read(path: &Path) -> String {
    std::fs::read_to_string(path).unwrap()
}

/// The JSON-LD node with `@id` `id`.
fn node<'a>(doc: &'a Value, id: &str) -> &'a Value {
    doc["@graph"]
        .as_array()
        .unwrap()
        .iter()
        .find(|n| n["@id"] == id && n["@type"] != "rdf:Statement")
        .unwrap_or_else(|| panic!("no node {id}"))
}

/// Whether JSON-LD node `n` has a direct edge to `target` under any key.
fn edge_to(n: &Value, target: &str) -> bool {
    n.as_object().unwrap().iter().any(|(k, v)| {
        !k.starts_with('@')
            && match v {
                Value::Array(a) => a.iter().any(|x| x["@id"] == target),
                x => x["@id"] == target,
            }
    })
}

/// Statements of a JSON-LD document that carry `fact_status`.
fn json_ld_statements(doc: &Value) -> Vec<&Value> {
    doc["@graph"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|n| n["@type"] == "rdf:Statement" && n.get("fact_status").is_some())
        .collect()
}

#[test]
fn superseded_relations_are_statements_only_and_the_report_agrees() {
    let dir = tempfile::tempdir().unwrap();

    // (a) Turtle: no plain `Cleo WORKS_FOR Acme`; its statement says superseded.
    let (ttl_path, ttl_report) = run(dir.path(), "turtle");
    let ttl = Ttl::parse(&read(&ttl_path));
    let st = ttl.statuses();
    assert_eq!(st.len(), 1, "{st:?}");
    let (s, p, o, status) = &st[0];
    assert_eq!(
        (
            ttl.label(s).as_str(),
            ttl.label(o).as_str(),
            status.as_str()
        ),
        ("Cleo", "Acme", "superseded")
    );
    assert!(p.to_lowercase().contains("works"), "{p}");
    assert!(
        !ttl.triples.contains(&(s.clone(), p.clone(), o.clone())),
        "Cleo WORKS_FOR Acme is asserted as a current triple"
    );
    // Cleo's current employer stays a plain triple.
    let current: Vec<String> = ttl.objects(s, p).iter().map(|x| ttl.label(x)).collect();
    assert_eq!(current, ["Initech"]);

    // (b) The claim matches what an RDF reader finds: Eve's node and Cleo's statement.
    assert_eq!(
        kept(&ttl_report, "fact_status"),
        json!({"kept": 2, "total": 2})
    );
    assert_eq!(ttl.retired(), 2);
    assert!(has(&ttl_report["preserved_features"], "fact_status"));

    // JSON-LD: the same, as edges.
    let (jl_path, jl_report) = run(dir.path(), "json_ld");
    let doc: Value = serde_json::from_str(&read(&jl_path)).unwrap();
    let st = json_ld_statements(&doc);
    assert_eq!(st.len(), 1, "{st:?}");
    assert_eq!(st[0]["fact_status"], "superseded");
    let (s, o) = (
        st[0]["rdf:subject"]["@id"].as_str().unwrap(),
        st[0]["rdf:object"]["@id"].as_str().unwrap(),
    );
    assert_eq!(node(&doc, s)["rdfs:label"], "Cleo");
    assert_eq!(node(&doc, o)["rdfs:label"], "Acme");
    assert!(!edge_to(node(&doc, s), o), "Cleo still has an edge to Acme");
    assert_eq!(
        kept(&jl_report, "fact_status"),
        json!({"kept": 2, "total": 2})
    );
    let retired_nodes = doc["@graph"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|n| n["@type"] != "rdf:Statement" && n.get("fact_status").is_some())
        .count();
    assert_eq!(retired_nodes + st.len(), 2);

    // property_graph is unchanged: the edge carries its status.
    let (pg_path, pg_report) = run(dir.path(), "property_graph");
    let pg: Value = serde_json::from_str(&read(&pg_path)).unwrap();
    assert_eq!(
        kept(&pg_report, "fact_status"),
        json!({"kept": 2, "total": 2})
    );
    let superseded: Vec<&Value> = pg["relations"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|r| r["status"] == "superseded")
        .collect();
    assert_eq!(superseded.len(), 1, "{superseded:?}");
    assert_eq!(superseded[0]["type"], "WORKS_FOR");
}

#[test]
fn neo4j_csv_counts_only_what_neo4j_reads() {
    let dir = tempfile::tempdir().unwrap();
    let (_, r) = run(dir.path(), "neo4j_csv");
    // (c) Rules only the extension block holds are losses that name it.
    for f in EXTENSION_ONLY {
        assert!(!has(&r["preserved_features"], f), "{f} preserved: {r}");
        let loss = r["losses"]
            .as_array()
            .unwrap()
            .iter()
            .find(|l| l["feature"] == f)
            .unwrap_or_else(|| panic!("{f} not in losses: {r}"));
        let reason = loss["reason"].as_str().unwrap();
        assert!(
            reason.contains("kept only in extensions.custom.ontology_anything")
                && reason.contains("Neo4j does not read"),
            "{f}: {reason}"
        );
        assert_eq!(loss["severity"], "info", "{f}");
        assert_eq!(loss["count"], 1, "{f}");
    }
    // Person and Organization subclass_of Agent are OGS labels; WORKS_FOR subclass_of
    // AFFILIATED_WITH is only in the extension.
    assert_eq!(kept(&r, "inheritance"), json!({"kept": 2, "total": 3}));
    assert_eq!(r["preserves_inheritance"], false);
    let inh = r["losses"]
        .as_array()
        .unwrap()
        .iter()
        .find(|l| l["feature"] == "inheritance")
        .expect("inheritance loss");
    assert!(
        inh["reason"]
            .as_str()
            .unwrap()
            .contains("extensions.custom.ontology_anything"),
        "{inh}"
    );
    assert_eq!(r["lossless"], false);
    // The `ogs` section still lists kept and native per feature.
    let feats = r["ogs"]["features"].as_array().expect("ogs features");
    let feat = |n: &str| feats.iter().find(|f| f["feature"] == n).cloned().unwrap();
    assert_eq!(feat("relation_inheritance")["native"], 0);
    assert_eq!(feat("relation_inheritance")["kept"], 1);
    assert_eq!(feat("inheritance")["native"], 2);
}

/// `serialize_ir` output as text (a bare string or a text envelope).
fn text(v: &Value) -> String {
    v.as_str()
        .map(str::to_string)
        .or_else(|| envelope_content(v).map(|(_, c)| c.to_string()))
        .expect("text output")
}

#[test]
fn a_plain_triple_put_back_is_reported_as_lost() {
    let dir = tempfile::tempdir().unwrap();
    let (pg_path, _) = run(dir.path(), "property_graph");
    let ir: OntologyIR = serde_json::from_str(&read(&pg_path)).expect("property_graph is IR");
    assert!(ir.relations.iter().any(|r| r.status.is_some()));

    // (d) Turtle: the old serializer's plain triple, put back by hand.
    let out = serialize_ir(&ir, OutputFormat::Turtle);
    let body = text(&out);
    let ok = compute_loss_report(&ir, OutputFormat::Turtle, &json!(body));
    assert_eq!(ok.fact_status.kept, 2, "{ok:?}");
    let ttl = Ttl::parse(&body);
    let (s, p, o, _) = ttl.statuses().remove(0);
    let tampered = format!("{body}\n<{s}> <{p}> <{o}> .\n");
    let r = compute_loss_report(&ir, OutputFormat::Turtle, &json!(tampered));
    assert_eq!((r.fact_status.kept, r.fact_status.total), (1, 2), "{r:?}");
    assert!(!r.lossless);
    let loss = r
        .losses
        .iter()
        .find(|l| l.feature == "fact_status")
        .unwrap();
    assert_eq!(loss.severity, "loss");
    assert!(loss.reason.contains("as current"), "{}", loss.reason);

    // JSON-LD: the direct edge on Cleo's node, put back by hand.
    let mut doc = serialize_ir(&ir, OutputFormat::JsonLd);
    let ok = compute_loss_report(&ir, OutputFormat::JsonLd, &doc);
    assert_eq!(ok.fact_status.kept, 2, "{ok:?}");
    let st = json_ld_statements(&doc)[0].clone();
    let (s, o) = (
        st["rdf:subject"]["@id"].as_str().unwrap().to_string(),
        st["rdf:object"]["@id"].as_str().unwrap().to_string(),
    );
    let cleo = doc["@graph"]
        .as_array_mut()
        .unwrap()
        .iter_mut()
        .find(|n| n["@id"] == s.as_str() && n["@type"] != "rdf:Statement")
        .unwrap();
    cleo["works_for"]
        .as_array_mut()
        .expect("Cleo's current works_for edge")
        .push(json!({"@id": o}));
    let r = compute_loss_report(&ir, OutputFormat::JsonLd, &doc);
    assert_eq!((r.fact_status.kept, r.fact_status.total), (1, 2), "{r:?}");
}
