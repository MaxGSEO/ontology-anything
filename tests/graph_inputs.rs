//! Graph files (GraphML, GEXF, GML, Graphviz DOT, Mermaid, Neo4j admin-import CSV,
//! NetworkX node-link JSON, Cytoscape.js JSON) are read without a model: nodes are
//! entities, edges are relations, and each fact cites its line, element path or JSON
//! Pointer. This engine's own `graphml`, `neo4j_csv` and `mermaid` output reads back to
//! the graph it was written from, a JSON or XML document that only looks like a graph is
//! still read as a tree, and HTTP gives what the CLI gives. Offline, no API key, no network.
#![cfg(feature = "documents")]

use std::collections::BTreeSet;
use std::io::Write as _;
use std::path::Path;
use std::process::Command;
use std::sync::Arc;

use axum::body::Body;
use axum::http::{Request, StatusCode};
use http_body_util::BodyExt;
use serde_json::Value;
use tower::ServiceExt;

use ontology_engine::api::{http, OntologyEngine};
use ontology_engine::cli::content_type_for;
use ontology_engine::config::EngineConfig;
use ontology_engine::provider::offline::OfflineProvider;
use ontology_engine::schema::{ExtractionOptions, OntologySchema, OutputFormat, SchemaMode};

const BIN: &str = env!("CARGO_BIN_EXE_ontology-anything");

// The same graph in every format: two people who work at one company.

const GRAPHML: &str = r#"<?xml version="1.0" encoding="UTF-8"?>
<graphml xmlns="http://graphml.graphdrawing.org/xmlns">
  <key id="d0" for="node" attr.name="type" attr.type="string"/>
  <key id="d1" for="node" attr.name="name" attr.type="string"/>
  <key id="d2" for="node" attr.name="age" attr.type="int"/>
  <key id="d3" for="edge" attr.name="label" attr.type="string"/>
  <graph id="G" edgedefault="directed">
    <node id="alice"><data key="d0">Person</data><data key="d1">Alice Kim</data><data key="d2">31</data></node>
    <node id="bob"><data key="d0">Person</data><data key="d1">Bob Lee</data></node>
    <node id="acme"><data key="d0">Company</data><data key="d1">Acme</data></node>
    <edge source="alice" target="acme"><data key="d3">WORKS_AT</data></edge>
    <edge source="bob" target="acme"><data key="d3">WORKS_AT</data></edge>
  </graph>
</graphml>
"#;

const GEXF: &str = r#"<?xml version="1.0" encoding="UTF-8"?>
<gexf xmlns="http://gexf.net/1.3" version="1.3">
  <graph defaultedgetype="directed">
    <attributes class="node">
      <attribute id="0" title="type" type="string"/>
      <attribute id="1" title="age" type="integer"/>
    </attributes>
    <nodes>
      <node id="alice" label="Alice Kim"><attvalues><attvalue for="0" value="Person"/><attvalue for="1" value="31"/></attvalues></node>
      <node id="bob" label="Bob Lee"><attvalues><attvalue for="0" value="Person"/></attvalues></node>
      <node id="acme" label="Acme"><attvalues><attvalue for="0" value="Company"/></attvalues></node>
    </nodes>
    <edges>
      <edge id="0" source="alice" target="acme" label="WORKS_AT"/>
      <edge id="1" source="bob" target="acme" label="WORKS_AT"/>
    </edges>
  </graph>
</gexf>
"#;

const GML: &str = r#"graph [
  directed 1
  node [ id 1 label "Alice Kim" type "Person" age 31 ]
  node [ id 2 label "Bob Lee" type "Person" ]
  node [ id 3 label "Acme" type "Company" ]
  edge [ source 1 target 3 label "WORKS_AT" ]
  edge [ source 2 target 3 label "WORKS_AT" ]
]
"#;

const DOT: &str = r#"digraph people {
  alice [label="Alice Kim", type=Person, age=31];
  bob [label="Bob Lee", type=Person];
  acme [label="Acme", type=Company];
  alice -> acme [label="WORKS_AT"];
  bob -> acme [label="WORKS_AT"];
}
"#;

const MERMAID: &str = r#"flowchart LR
  alice["Alice Kim<br/><i>Person</i>"]
  bob["Bob Lee<br/><i>Person</i>"]
  acme["Acme<br/><i>Company</i>"]
  alice -->|WORKS_AT| acme
  bob -->|WORKS_AT| acme
"#;

const NEO4J_NODES: &str = "personId:ID,:LABEL,name,age:int\nalice,Person,Alice Kim,31\nbob,Person,Bob Lee,\nacme,Company,Acme,\n";
const NEO4J_RELS: &str = ":START_ID,:END_ID,:TYPE\nalice,acme,WORKS_AT\nbob,acme,WORKS_AT\n";

const NODE_LINK: &str = r#"{
  "directed": true,
  "multigraph": false,
  "graph": {},
  "nodes": [
    {"id": "alice", "kind": "Person", "name": "Alice Kim", "age": 31},
    {"id": "bob", "kind": "Person", "name": "Bob Lee"},
    {"id": "acme", "kind": "Company", "name": "Acme"}
  ],
  "links": [
    {"source": "alice", "target": "acme", "relation": "WORKS_AT"},
    {"source": "bob", "target": "acme", "relation": "WORKS_AT"}
  ]
}
"#;

const CYTOSCAPE: &str = r#"{
  "elements": {
    "nodes": [
      {"data": {"id": "alice", "type": "Person", "name": "Alice Kim", "age": 31}},
      {"data": {"id": "bob", "type": "Person", "name": "Bob Lee"}},
      {"data": {"id": "acme", "type": "Company", "name": "Acme"}}
    ],
    "edges": [
      {"data": {"id": "e1", "source": "alice", "target": "acme", "label": "WORKS_AT"}},
      {"data": {"id": "e2", "source": "bob", "target": "acme", "label": "WORKS_AT"}}
    ]
  }
}
"#;

/// A calendar with one event, its organizer, an attendee and a place.
const ICS: &str = "BEGIN:VCALENDAR\r\nVERSION:2.0\r\nPRODID:-//Test//EN\r\nBEGIN:VEVENT\r\nUID:evt-1@example.com\r\nDTSTART:20261220T100000Z\r\nDTEND:20261220T110000Z\r\nSUMMARY:Quarterly review\r\nLOCATION:Room 4\r\nORGANIZER;CN=Alice Kim:mailto:alice@example.com\r\nATTENDEE;CN=Bob Lee:mailto:bob@example.com\r\nEND:VEVENT\r\nEND:VCALENDAR\r\n";

fn zip_of(files: &[(&str, &str)]) -> Vec<u8> {
    let mut buf = std::io::Cursor::new(Vec::new());
    {
        let mut zip = zip::ZipWriter::new(&mut buf);
        for (name, text) in files {
            zip.start_file(*name, zip::write::SimpleFileOptions::default())
                .unwrap();
            zip.write_all(text.as_bytes()).unwrap();
        }
        zip.finish().unwrap();
    }
    buf.into_inner()
}

fn engine() -> Arc<OntologyEngine> {
    let engine = Arc::new(OntologyEngine::new(EngineConfig::default()).unwrap());
    engine.register_provider(Arc::new(OfflineProvider), true);
    engine
}

async fn try_extract(
    data: &[u8],
    name: &str,
    schema: Option<OntologySchema>,
) -> ontology_engine::error::Result<Value> {
    let ct = content_type_for(Path::new(name));
    let options = ExtractionOptions {
        schema_mode: if schema.is_some() {
            SchemaMode::Strict
        } else {
            SchemaMode::Auto
        },
        output_format: OutputFormat::PropertyGraph,
        ontology_schema: schema,
        ..Default::default()
    };
    engine()
        .extract_sync(data, name.to_string(), ct.map(str::to_string), options)
        .await
}

async fn offline(data: &[u8], name: &str) -> Value {
    try_extract(data, name, None)
        .await
        .unwrap_or_else(|e| panic!("{name}: {e}"))
}

fn entities(doc: &Value) -> &Vec<Value> {
    doc["entities"].as_array().unwrap()
}

fn relations(doc: &Value) -> &Vec<Value> {
    doc["relations"].as_array().unwrap()
}

fn count(items: &[Value], ty: &str) -> usize {
    items.iter().filter(|x| x["type"] == ty).count()
}

fn warnings(doc: &Value) -> Vec<String> {
    doc["meta"]["warnings"]
        .as_array()
        .map(|w| {
            w.iter()
                .filter_map(|x| x.as_str().map(str::to_string))
                .collect()
        })
        .unwrap_or_default()
}

fn by_name<'a>(doc: &'a Value, name: &str) -> &'a Value {
    entities(doc)
        .iter()
        .find(|e| e["properties"]["name"] == name)
        .unwrap_or_else(|| panic!("no entity named {name}: {doc:#}"))
}

/// True when every provenance of the fact names a line or a pointer.
fn located(fact: &Value) -> bool {
    let p = fact["provenance"].as_array().unwrap();
    !p.is_empty()
        && p.iter()
            .all(|p| p["line"].is_u64() || p["pointer"].is_string())
}

/// `(type, count)` of entities and relations, sorted.
/// `(type, count)` pairs.
type Tally = Vec<(String, usize)>;

fn shape(doc: &Value) -> (Tally, Tally) {
    let tally = |items: &[Value]| {
        let types: BTreeSet<String> = items
            .iter()
            .map(|x| x["type"].as_str().unwrap().to_string())
            .collect();
        types
            .into_iter()
            .map(|t| {
                let n = count(items, &t);
                (t, n)
            })
            .collect::<Vec<_>>()
    };
    (tally(entities(doc)), tally(relations(doc)))
}

fn cli(args: &[&str]) -> Value {
    let out = Command::new(BIN)
        .args(args)
        .env("RUST_LOG", "warn")
        .env_remove("OPENROUTER_API_KEY")
        .env_remove("ONTOLOGY_CONFIG")
        .env_remove("ONTOLOGY_DEFAULT_STRATEGY")
        .output()
        .expect("the CLI runs");
    assert!(
        out.status.success(),
        "{args:?}: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    serde_json::from_slice(&out.stdout).unwrap_or_else(|e| {
        panic!(
            "{args:?}: not JSON ({e}): {}",
            String::from_utf8_lossy(&out.stdout)
        )
    })
}

fn cli_raw(args: &[&str]) -> Vec<u8> {
    let out = Command::new(BIN)
        .args(args)
        .env("RUST_LOG", "warn")
        .env_remove("OPENROUTER_API_KEY")
        .env_remove("ONTOLOGY_CONFIG")
        .env_remove("ONTOLOGY_DEFAULT_STRATEGY")
        .output()
        .expect("the CLI runs");
    assert!(
        out.status.success(),
        "{args:?}: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    out.stdout
}

/// Every format as `(file name, bytes)`.
fn eight_formats() -> Vec<(&'static str, Vec<u8>)> {
    vec![
        ("people.graphml", GRAPHML.as_bytes().to_vec()),
        ("people.gexf", GEXF.as_bytes().to_vec()),
        ("people.gml", GML.as_bytes().to_vec()),
        ("people.dot", DOT.as_bytes().to_vec()),
        ("people.mmd", MERMAID.as_bytes().to_vec()),
        (
            "people.zip",
            zip_of(&[
                ("nodes.csv", NEO4J_NODES),
                ("relationships.csv", NEO4J_RELS),
            ]),
        ),
        ("people.json", NODE_LINK.as_bytes().to_vec()),
        ("people.cyjs.json", CYTOSCAPE.as_bytes().to_vec()),
    ]
}

#[tokio::test]
async fn eight_formats_read_as_the_same_located_graph() {
    for (name, data) in eight_formats() {
        let doc = offline(&data, name).await;
        let (es, rs) = (entities(&doc), relations(&doc));
        assert_eq!(count(es, "Person"), 2, "{name}: {es:#?}");
        assert_eq!(count(es, "Company"), 1, "{name}: {es:#?}");
        assert_eq!(es.len(), 3, "{name}: {es:#?}");
        assert_eq!(count(rs, "WORKS_AT"), 2, "{name}: {rs:#?}");
        assert_eq!(rs.len(), 2, "{name}: {rs:#?}");
        let (alice, bob, acme) = (
            by_name(&doc, "Alice Kim"),
            by_name(&doc, "Bob Lee"),
            by_name(&doc, "Acme"),
        );
        assert_eq!(alice["type"], "Person", "{name}");
        assert_eq!(acme["type"], "Company", "{name}");
        let ends: BTreeSet<(String, String)> = rs
            .iter()
            .map(|r| {
                (
                    r["source_id"].as_str().unwrap().to_string(),
                    r["target_id"].as_str().unwrap().to_string(),
                )
            })
            .collect();
        let id = |e: &Value| e["id"].as_str().unwrap().to_string();
        assert_eq!(
            ends,
            BTreeSet::from([(id(alice), id(acme)), (id(bob), id(acme))]),
            "{name}: both people work at Acme"
        );
        if name != "people.mmd" {
            assert_eq!(
                alice["properties"]["age"], 31,
                "{name}: a typed number stays a number"
            );
        }
        for f in es.iter().chain(rs.iter()) {
            assert!(located(f), "{name}: fact without a line or pointer: {f:#}");
        }
        assert_eq!(doc["meta"]["ai_calls"], 0, "{name}: read without a model");
        assert!(warnings(&doc).is_empty(), "{name}: {:?}", warnings(&doc));
        assert!(
            doc["held"].as_array().is_none_or(|h| h.is_empty()),
            "{name}"
        );
    }
}

#[tokio::test]
async fn each_format_cites_its_own_kind_of_location() {
    let bob = |doc: &Value| by_name(doc, "Bob Lee")["provenance"][0].clone();
    let doc = offline(GRAPHML.as_bytes(), "people.graphml").await;
    assert_eq!(bob(&doc)["pointer"], "/graphml/graph[1]/node[2]");
    assert_eq!(bob(&doc)["line"], 9);
    let doc = offline(GEXF.as_bytes(), "people.gexf").await;
    assert_eq!(bob(&doc)["pointer"], "/gexf/graph[1]/nodes[1]/node[2]");
    let doc = offline(GML.as_bytes(), "people.gml").await;
    assert_eq!(bob(&doc)["line"], 4);
    let doc = offline(DOT.as_bytes(), "people.dot").await;
    assert_eq!(bob(&doc)["line"], 3);
    let works = relations(&doc)
        .iter()
        .find(|r| r["source_id"] == by_name(&doc, "Bob Lee")["id"])
        .unwrap();
    assert_eq!(works["provenance"][0]["line"], 6);
    assert_eq!(
        works["provenance"][0]["evidence"],
        "bob -> acme [label=\"WORKS_AT\"];"
    );
    let doc = offline(MERMAID.as_bytes(), "people.mmd").await;
    assert_eq!(bob(&doc)["line"], 3);
    let doc = offline(NODE_LINK.as_bytes(), "people.json").await;
    assert_eq!(bob(&doc)["pointer"], "/nodes/1");
    let works = &relations(&doc)[1];
    assert_eq!(works["provenance"][0]["pointer"], "/links/1");
    let doc = offline(CYTOSCAPE.as_bytes(), "people.json").await;
    assert_eq!(bob(&doc)["pointer"], "/elements/nodes/1");
    let zip = zip_of(&[
        ("nodes.csv", NEO4J_NODES),
        ("relationships.csv", NEO4J_RELS),
    ]);
    let doc = offline(&zip, "people.zip").await;
    assert_eq!(bob(&doc)["file"], "nodes.csv");
    assert_eq!(bob(&doc)["line"], 3);
    let works = relations(&doc)
        .iter()
        .find(|r| r["source_id"] == by_name(&doc, "Bob Lee")["id"])
        .unwrap();
    assert_eq!(works["provenance"][0]["file"], "relationships.csv");
    assert_eq!(works["provenance"][0]["line"], 3);
}

/// Types a graph format leaves behind when it is misread as an XML, JSON or CSV tree.
const RESIDUE: &[&str] = &[
    "Graphml",
    "Key",
    "Graph",
    "Data",
    "Strategy",
    "Meta",
    "Node",
    "Link",
    "Edge",
    "ModelsString",
    "SchemaOg",
    "Relationship",
    "Extension",
    "Nodes",
    "Edges",
];

fn assert_no_residue(doc: &Value, what: &str) {
    for e in entities(doc) {
        let ty = e["type"].as_str().unwrap();
        assert!(!RESIDUE.contains(&ty), "{what}: format residue {ty}: {e:#}");
        for k in [
            "source_blake3",
            "strategy",
            "accepted_by",
            "locator",
            "evidence",
        ] {
            assert!(
                e["properties"].get(k).is_none(),
                "{what}: lineage column {k} became a property: {e:#}"
            );
        }
    }
    for r in relations(doc) {
        let ty = r["type"].as_str().unwrap();
        assert!(
            !["HAS_KEY", "HAS_DATA", "SOURCE", "TARGET", "HAS_NODE"].contains(&ty),
            "{what}: format residue relation {ty}"
        );
    }
}

/// The ICS calendar read directly, and its file in `dir`.
fn ics_graph(dir: &Path) -> (std::path::PathBuf, Value) {
    let ics = dir.join("review.ics");
    std::fs::write(&ics, ICS).unwrap();
    let graph = cli(&["extract", ics.to_str().unwrap(), "--offline"]);
    assert!(
        relations(&graph).len() >= 3,
        "the calendar has an organizer, an attendee and a place: {graph:#}"
    );
    (ics, graph)
}

fn assert_same_graph(back: &Value, graph: &Value, what: &str) {
    assert_eq!(shape(back), shape(graph), "{what}: {back:#}");
    let ids = |doc: &Value| -> BTreeSet<String> {
        entities(doc)
            .iter()
            .map(|e| e["id"].as_str().unwrap().to_string())
            .collect()
    };
    assert_eq!(
        ids(back),
        ids(graph),
        "{what}: entity ids survive the round trip"
    );
    assert_no_residue(back, what);
    // The original lineage moved to `lineage.derived_from`.
    for f in entities(back).iter().chain(relations(back)) {
        let d = &f["lineage"]["derived_from"];
        assert_eq!(
            d["source_blake3"], graph["meta"]["source_blake3"],
            "{what}: derived_from names the calendar: {f:#}"
        );
        assert!(
            d["locators"][0]
                .as_str()
                .is_some_and(|l| l.contains("review.ics")),
            "{what}: derived_from keeps the calendar line: {f:#}"
        );
        assert!(located(f), "{what}: {f:#}");
    }
    assert_eq!(back["meta"]["ai_calls"], 0);
    assert!(
        warnings(back).iter().all(|w| !w.contains("not declared")),
        "{what}: {:?}",
        warnings(back)
    );
}

#[test]
fn roundtrip_graphml_output_reads_back_to_the_same_graph() {
    let dir = tempfile::tempdir().unwrap();
    let (ics, graph) = ics_graph(dir.path());
    let out = cli_raw(&[
        "extract",
        ics.to_str().unwrap(),
        "--offline",
        "-f",
        "graphml",
    ]);
    let file = dir.path().join("review.graphml");
    std::fs::write(&file, &out).unwrap();
    let back = cli(&["extract", file.to_str().unwrap(), "--offline"]);
    assert_same_graph(&back, &graph, "graphml");
    // Typed properties keep their values.
    let event = entities(&back)
        .iter()
        .find(|e| e["type"] == "Event")
        .unwrap();
    assert_eq!(event["properties"]["uid"], "evt-1@example.com");
}

#[test]
fn roundtrip_mermaid_output_reads_back_to_the_same_graph() {
    let dir = tempfile::tempdir().unwrap();
    let (ics, graph) = ics_graph(dir.path());
    let out = cli_raw(&[
        "extract",
        ics.to_str().unwrap(),
        "--offline",
        "-f",
        "mermaid",
    ]);
    let file = dir.path().join("review.mmd");
    std::fs::write(&file, &out).unwrap();
    let back = cli(&["extract", file.to_str().unwrap(), "--offline"]);
    assert_same_graph(&back, &graph, "mermaid");
}

#[test]
fn roundtrip_neo4j_csv_output_reads_back_to_the_same_graph() {
    let dir = tempfile::tempdir().unwrap();
    let (ics, graph) = ics_graph(dir.path());
    let export = dir.path().join("export");
    cli_raw(&[
        "extract",
        ics.to_str().unwrap(),
        "--offline",
        "-f",
        "neo4j_csv",
        "-o",
        export.to_str().unwrap(),
    ]);
    for f in ["nodes.csv", "relationships.csv", "meta.json"] {
        assert!(export.join(f).is_file(), "{f} written");
    }
    let back = cli(&["extract", export.to_str().unwrap(), "--offline", "--merge"]);
    assert_same_graph(&back, &graph, "neo4j_csv folder");
    // The same export as a ZIP archive.
    let read = |f: &str| std::fs::read_to_string(export.join(f)).unwrap();
    let (nodes, rels, meta) = (
        read("nodes.csv"),
        read("relationships.csv"),
        read("meta.json"),
    );
    let zip = zip_of(&[
        ("export/nodes.csv", &nodes),
        ("export/relationships.csv", &rels),
        ("export/meta.json", &meta),
    ]);
    let file = dir.path().join("export.zip");
    std::fs::write(&file, zip).unwrap();
    let back = cli(&["extract", file.to_str().unwrap(), "--offline"]);
    assert_same_graph(&back, &graph, "neo4j_csv zip");
}

#[tokio::test]
async fn json_and_xml_that_only_look_like_graphs_stay_trees() {
    // `nodes` without ids and no `links`: a JSON tree, as before.
    let json = r#"{"nodes": [{"name": "web-1", "cpu": 4}, {"name": "web-2", "cpu": 8}], "cluster": "prod"}"#;
    let doc = offline(json.as_bytes(), "infra.json").await;
    assert_eq!(count(entities(&doc), "Infra"), 1, "{doc:#}");
    assert_eq!(count(entities(&doc), "Node"), 2, "{doc:#}");
    assert_eq!(by_name(&doc, "web-2")["properties"]["cpu"], 8);
    assert_eq!(count(relations(&doc), "HAS_NODE"), 2, "{doc:#}");
    let xml = "<inventory>\n  <nodes>\n    <node id=\"n1\"><name>web-1</name><cpu>4</cpu></node>\n    <node id=\"n2\"><name>web-2</name><cpu>8</cpu></node>\n  </nodes>\n</inventory>\n";
    let doc = offline(xml.as_bytes(), "infra.xml").await;
    assert_eq!(count(entities(&doc), "Inventory"), 1, "{doc:#}");
    assert_eq!(count(entities(&doc), "Node"), 2, "{doc:#}");
    assert_eq!(by_name(&doc, "web-1")["properties"]["id"], "n1");
    assert_eq!(count(relations(&doc), "HAS_NODE"), 2, "{doc:#}");
    // A plain CSV table is still a table.
    let doc = offline(b"name,city\nAlice,Seoul\nBob,Busan\n", "people.csv").await;
    assert_eq!(entities(&doc).len(), 2, "{doc:#}");
    assert!(entities(&doc).iter().all(|e| e["type"] != "Node"));
}

#[tokio::test]
async fn undirected_edges_say_so() {
    let graphml = GRAPHML.replace("edgedefault=\"directed\"", "edgedefault=\"undirected\"");
    let dot = "graph g {\n  a -- b;\n}\n";
    let node_link = NODE_LINK.replace("\"directed\": true", "\"directed\": false");
    let mermaid = "graph TD\n  a --- b\n";
    for (name, text) in [
        ("u.graphml", graphml.as_str()),
        ("u.dot", dot),
        ("u.json", node_link.as_str()),
        ("u.mmd", mermaid),
    ] {
        let doc = offline(text.as_bytes(), name).await;
        let rs = relations(&doc);
        assert!(!rs.is_empty(), "{name}");
        for r in rs {
            assert_eq!(r["properties"]["directed"], false, "{name}: {r:#}");
        }
    }
    // A directed edge carries no `directed` property.
    let doc = offline(DOT.as_bytes(), "d.dot").await;
    assert!(relations(&doc)[0]["properties"].get("directed").is_none());
}

#[tokio::test]
async fn an_edge_to_an_undeclared_node_makes_the_node_and_warns() {
    let text = NODE_LINK.replace(
        r#"{"source": "bob", "target": "acme", "relation": "WORKS_AT"}"#,
        r#"{"source": "bob", "target": "acme", "relation": "WORKS_AT"}, {"source": "alice", "target": "carol", "relation": "KNOWS"}"#,
    );
    let doc = offline(text.as_bytes(), "people.json").await;
    let carol = by_name(&doc, "carol");
    assert_eq!(carol["type"], "Node");
    assert!(located(carol), "{carol:#}");
    assert_eq!(count(relations(&doc), "KNOWS"), 1);
    let w = warnings(&doc);
    assert!(
        w.iter()
            .any(|w| w.contains("carol") && w.contains("not declared")),
        "{w:?}"
    );
    // DOT declares nodes by using them: no warning there.
    let doc = offline(b"digraph { a -> b }", "x.dot").await;
    assert_eq!(entities(&doc).len(), 2);
    assert!(warnings(&doc).is_empty(), "{:?}", warnings(&doc));
}

#[tokio::test]
async fn a_node_declared_twice_is_one_entity_and_a_different_value_is_held() {
    let text = GRAPHML.replace(
        r#"<node id="bob">"#,
        r#"<node id="alice"><data key="d0">Person</data><data key="d1">Alice Kim</data><data key="d2">32</data></node>
    <node id="bob">"#,
    );
    let doc = offline(text.as_bytes(), "dup.graphml").await;
    assert_eq!(count(entities(&doc), "Person"), 2, "{doc:#}");
    let alice = by_name(&doc, "Alice Kim");
    assert_eq!(alice["properties"]["age"], 31, "the first value is kept");
    assert_eq!(
        alice["provenance"].as_array().unwrap().len(),
        2,
        "both places cited"
    );
    let held = doc["held"].as_array().expect("held facts");
    let age = held
        .iter()
        .find(|h| h["kind"] == "property" && h["detail"]["property"] == "age")
        .unwrap_or_else(|| panic!("age held: {held:#?}"));
    assert_eq!(age["reason"], "conflict");
    assert_eq!(age["detail"]["kept"], 31);
    assert_eq!(age["detail"]["dropped"], 32);
}

#[tokio::test]
async fn parallel_edges_all_stay() {
    let text = GRAPHML.replace(
        r#"<edge source="bob" target="acme">"#,
        r#"<edge source="alice" target="acme"><data key="d3">WORKS_AT</data></edge>
    <edge source="bob" target="acme">"#,
    );
    let doc = offline(text.as_bytes(), "parallel.graphml").await;
    let rs = relations(&doc);
    assert_eq!(count(rs, "WORKS_AT"), 3, "{rs:#?}");
    let ids: BTreeSet<&str> = rs.iter().map(|r| r["id"].as_str().unwrap()).collect();
    assert_eq!(ids.len(), 3, "each parallel edge has its own id");
    let dot = "digraph { a -> b [label=KNOWS]; a -> b [label=KNOWS]; }";
    let doc = offline(dot.as_bytes(), "p.dot").await;
    assert_eq!(count(relations(&doc), "KNOWS"), 2);
}

#[tokio::test]
async fn hyperedges_and_subgraphs_are_named_in_warnings() {
    let text = GRAPHML.replace(
        "  </graph>",
        "    <hyperedge id=\"team\"><endpoint node=\"alice\"/><endpoint node=\"bob\"/></hyperedge>\n  </graph>",
    );
    let doc = offline(text.as_bytes(), "h.graphml").await;
    assert_eq!(count(relations(&doc), "WORKS_AT"), 2);
    assert!(
        warnings(&doc).iter().any(|w| w.contains("hyperedge team")),
        "{:?}",
        warnings(&doc)
    );
    let dot =
        "digraph {\n  subgraph cluster_hq { alice; acme }\n  alice -> acme [label=WORKS_AT]\n}\n";
    let doc = offline(dot.as_bytes(), "s.dot").await;
    assert_eq!(count(relations(&doc), "WORKS_AT"), 1);
    assert_eq!(
        by_name(&doc, "alice")["provenance"][0]["section"],
        "cluster_hq"
    );
    assert!(
        warnings(&doc).iter().any(|w| w.contains("cluster_hq")),
        "{:?}",
        warnings(&doc)
    );
}

#[tokio::test]
async fn an_entity_bomb_or_external_entity_is_not_expanded() {
    let bomb = r#"<?xml version="1.0"?>
<!DOCTYPE graphml [
  <!ENTITY a "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa">
  <!ENTITY b "&a;&a;&a;&a;&a;&a;&a;&a;&a;&a;&a;&a;&a;&a;&a;&a;&a;&a;&a;&a;">
  <!ENTITY c "&b;&b;&b;&b;&b;&b;&b;&b;&b;&b;&b;&b;&b;&b;&b;&b;&b;&b;&b;&b;">
  <!ENTITY x SYSTEM "file:///etc/passwd">
]>
<graphml><key id="n" for="node" attr.name="name" attr.type="string"/>
<graph edgedefault="directed"><node id="a"><data key="n">&c;&x;</data></node><node id="b"/><edge source="a" target="b"/></graph></graphml>
"#;
    let started = std::time::Instant::now();
    let doc = offline(bomb.as_bytes(), "bomb.graphml").await;
    assert!(started.elapsed().as_secs() < 5);
    assert_eq!(entities(&doc).len(), 2, "{doc:#}");
    let text = doc.to_string();
    assert!(!text.contains("root:"), "no external entity read");
    assert!(!text.contains(&"a".repeat(200)), "no entity expanded");
}

#[tokio::test]
async fn strict_schema_holds_what_does_not_fit() {
    let schema: OntologySchema = serde_yaml::from_str(
        "entity_types:\n  - name: Person\n    properties:\n      name: { type: string }\nrelation_types:\n  - name: KNOWS\n    source: Person\n    target: Person\n",
    )
    .unwrap();
    let doc = try_extract(GRAPHML.as_bytes(), "people.graphml", Some(schema.clone()))
        .await
        .unwrap();
    assert_eq!(count(entities(&doc), "Person"), 2, "{doc:#}");
    assert_eq!(count(entities(&doc), "Company"), 0);
    assert_eq!(relations(&doc).len(), 0);
    let held = doc["held"].as_array().expect("held facts");
    assert!(
        held.iter()
            .any(|h| h["type"] == "Company" && h["reason"].is_string()),
        "{held:#?}"
    );
    assert!(held.iter().any(|h| h["type"] == "WORKS_AT"), "{held:#?}");
    // A type matched by the schema's name rules: `person` in the file is `Person`.
    let lower = DOT.replace("type=Person", "type=person");
    let doc = try_extract(lower.as_bytes(), "people.dot", Some(schema))
        .await
        .unwrap();
    assert_eq!(count(entities(&doc), "Person"), 2, "{doc:#}");
}

#[test]
fn cli_reads_dot_and_mermaid_offline_without_a_schema() {
    let dir = tempfile::tempdir().unwrap();
    for (name, text) in [("p.dot", DOT), ("p.mmd", MERMAID), ("p.gv", DOT)] {
        let path = dir.path().join(name);
        std::fs::write(&path, text).unwrap();
        let doc = cli(&["extract", path.to_str().unwrap(), "--offline"]);
        assert_eq!(count(relations(&doc), "WORKS_AT"), 2, "{name}");
    }
    // Content decides without an extension.
    let path = dir.path().join("graph.txt");
    std::fs::write(&path, MERMAID).unwrap();
    let doc = cli(&["extract", path.to_str().unwrap(), "--offline"]);
    assert_eq!(count(relations(&doc), "WORKS_AT"), 2);
}

fn multipart(boundary: &str, filename: &str, content_type: &str, data: &[u8]) -> Vec<u8> {
    let mut body = Vec::new();
    body.extend_from_slice(
        format!(
            "--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"{filename}\"\r\nContent-Type: {content_type}\r\n\r\n"
        )
        .as_bytes(),
    );
    body.extend_from_slice(data);
    body.extend_from_slice(format!("\r\n--{boundary}--\r\n").as_bytes());
    body
}

async fn post(app: &axum::Router, filename: &str, ct: &str, data: &[u8]) -> (StatusCode, Value) {
    let boundary = "GRAPHBOUNDARY42";
    let req = Request::builder()
        .method("POST")
        .uri("/v1/ontology/extract")
        .header(
            "content-type",
            format!("multipart/form-data; boundary={boundary}"),
        )
        .body(Body::from(multipart(boundary, filename, ct, data)))
        .unwrap();
    let resp = app.clone().oneshot(req).await.unwrap();
    let status = resp.status();
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    (
        status,
        serde_json::from_slice(&bytes).unwrap_or(Value::Null),
    )
}

/// Entities and relations as `(id, type)` and `(type, source, target)`, for comparing runs.
/// Entity `(id, type)` pairs and relation `(type, source, target)` triples.
type Facts = (BTreeSet<(String, String)>, Vec<(String, String, String)>);

fn facts(doc: &Value) -> Facts {
    let s = |v: &Value| v.as_str().unwrap_or("").to_string();
    let es = entities(doc)
        .iter()
        .map(|e| (s(&e["id"]), s(&e["type"])))
        .collect();
    let mut rs: Vec<_> = relations(doc)
        .iter()
        .map(|r| (s(&r["type"]), s(&r["source_id"]), s(&r["target_id"])))
        .collect();
    rs.sort();
    (es, rs)
}

#[tokio::test]
async fn http_upload_gives_what_the_cli_gives() {
    let dir = tempfile::tempdir().unwrap();
    let app = http::router(engine());
    for (name, ct, text) in [
        ("people.graphml", "application/graphml+xml", GRAPHML),
        ("people.dot", "text/vnd.graphviz", DOT),
        ("people.json", "application/json", NODE_LINK),
    ] {
        let path = dir.path().join(name);
        std::fs::write(&path, text).unwrap();
        let from_cli = cli(&["extract", path.to_str().unwrap(), "--offline"]);
        let (status, from_http) = post(&app, name, ct, text.as_bytes()).await;
        assert_eq!(status, StatusCode::OK, "{name}: {from_http:#}");
        assert_eq!(facts(&from_http), facts(&from_cli), "{name}");
        assert_eq!(count(relations(&from_http), "WORKS_AT"), 2, "{name}");
    }
    // An upload with no type of its own is still known by its content.
    let (status, doc) = post(&app, "upload", "application/octet-stream", GEXF.as_bytes()).await;
    assert_eq!(status, StatusCode::OK, "{doc:#}");
    assert_eq!(count(relations(&doc), "WORKS_AT"), 2, "{doc:#}");
    // A broken GraphML file is an error, not a tree of what could be read.
    let (status, doc) = post(
        &app,
        "broken.graphml",
        "application/graphml+xml",
        b"<graphml><graph><node id=\"a\"></graph>",
    )
    .await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY, "{doc:#}");
}

#[tokio::test]
async fn grpc_gives_what_the_cli_gives() {
    use ontology_engine::api::grpc::pb::ontology_service_client::OntologyServiceClient;
    use ontology_engine::api::grpc::pb::ExtractOntologyRequest;
    use ontology_engine::api::grpc::GrpcOntologyService;

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("people.graphml");
    std::fs::write(&path, GRAPHML).unwrap();
    let from_cli = cli(&["extract", path.to_str().unwrap(), "--offline"]);

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let incoming = tokio_stream::wrappers::TcpListenerStream::new(listener);
    let svc = GrpcOntologyService::new(engine()).into_server();
    let server = tokio::spawn(async move {
        tonic::transport::Server::builder()
            .add_service(svc)
            .serve_with_incoming(incoming)
            .await
            .unwrap();
    });
    let mut client = OntologyServiceClient::connect(format!("http://{addr}"))
        .await
        .unwrap();
    // No declared type: the content says it is GraphML.
    let resp = client
        .extract_ontology(ExtractOntologyRequest {
            encoding: String::new(),
            data: GRAPHML.as_bytes().to_vec(),
            filename: "people.graphml".to_string(),
            content_type: String::new(),
            options_json: serde_json::json!({ "schema_mode": "auto" }).to_string(),
        })
        .await
        .unwrap()
        .into_inner();
    server.abort();
    let from_grpc: Value = serde_json::from_str(&resp.result_json).unwrap();
    assert_eq!(facts(&from_grpc), facts(&from_cli), "{from_grpc:#}");
    assert_eq!(count(relations(&from_grpc), "WORKS_AT"), 2);
}
