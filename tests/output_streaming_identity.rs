//! Every output format is written straight from the IR into a `std::io::Write`, and the
//! bytes are the ones the `serde_json::Value` path wrote before streaming: key order,
//! number text and escapes included. The goldens in `tests/fixtures/output_streaming/`
//! were written by that Value path (commit 6b2dde5b) and are only ever compared against.
//! The Turtle and JSON-LD goldens were rewritten once for MOL-122 (OA-259): superseded and
//! retracted relations lost their direct triple and edge, and nothing else changed.
//!
//! * `ir.json` carries sources located by page, cell range, notebook cell, chat
//!   timestamp, JSON pointer, media time and image box; held facts; superseded and
//!   retracted facts; lineage; schema constraints and keys; source tags; and facts from
//!   several files of a merged folder.
//! * The CLI part runs one JSONL file and a merged folder through every format, offline,
//!   and compares what `-o` writes (`meta.elapsed_ms` set to 0 first).
//!
//! `OA_REGEN_STREAMING_GOLDENS=1` rewrites the goldens; do that only from the Value path.

use std::path::{Path, PathBuf};
use std::process::Command;

use ontology_engine::ir::OntologyIR;
use ontology_engine::schema::{AomOnConflict, OutputFormat, SchemaMode};
use ontology_engine::serializer::auto_ontology_mcp::AomSerializeOptions;
use ontology_engine::serializer::{
    serialize_ir_bytes_consuming_with_options, serialize_ir_with_options, write_ir,
    write_neo4j_files, Layout,
};

fn fixtures() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/output_streaming")
}

fn regen() -> bool {
    std::env::var_os("OA_REGEN_STREAMING_GOLDENS").is_some()
}

/// One IR with the options it is written with.
struct Variant {
    name: &'static str,
    ir: OntologyIR,
    base_iri: Option<&'static str>,
    aom: AomSerializeOptions,
}

fn variants() -> Vec<Variant> {
    let base: OntologyIR =
        serde_json::from_slice(&std::fs::read(fixtures().join("ir.json")).unwrap()).unwrap();
    let mut strict = base.clone();
    strict.meta.schema_mode = SchemaMode::Strict;
    strict.meta.partial = false;
    let mut empty = base.clone();
    empty.entities.clear();
    empty.relations.clear();
    empty.held.clear();
    empty.passages.clear();
    empty.glossary.clear();
    empty.proposed_extensions = Default::default();
    empty.meta.schema_mode = SchemaMode::Auto;
    empty.meta.source_tags.clear();
    empty.source = Default::default();
    vec![
        Variant {
            name: "hybrid",
            ir: base,
            base_iri: None,
            aom: AomSerializeOptions::default(),
        },
        Variant {
            name: "strict",
            ir: strict,
            base_iri: Some("https://example.org/kg/"),
            aom: AomSerializeOptions {
                on_conflict: AomOnConflict::Flag,
                create_missing_refs: false,
            },
        },
        Variant {
            name: "empty",
            ir: empty,
            base_iri: Some("urn:test:"),
            aom: AomSerializeOptions::default(),
        },
    ]
}

fn golden(path: &Path, bytes: &[u8]) {
    if regen() {
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, bytes).unwrap();
        return;
    }
    let want =
        std::fs::read(path).unwrap_or_else(|e| panic!("{}: {e} (no golden yet)", path.display()));
    if want != bytes {
        let at = want
            .iter()
            .zip(bytes)
            .position(|(a, b)| a != b)
            .unwrap_or(want.len().min(bytes.len()));
        let ctx = |b: &[u8]| {
            String::from_utf8_lossy(&b[at.saturating_sub(80)..(at + 80).min(b.len())]).into_owned()
        };
        panic!(
            "{} differs at byte {at} (golden {} bytes, got {}):\n golden: {}\n    got: {}",
            path.display(),
            want.len(),
            bytes.len(),
            ctx(&want),
            ctx(bytes)
        );
    }
}

/// The text a format's file holds: a text format's `content`, else the document itself.
fn raw_from_envelope(format: OutputFormat, doc: &[u8]) -> Option<Vec<u8>> {
    if !format.is_text() {
        return Some(doc.to_vec());
    }
    let v: serde_json::Value = serde_json::from_slice(doc).unwrap();
    v.get("content")
        .and_then(|c| c.as_str())
        .map(|c| c.as_bytes().to_vec())
}

#[test]
fn every_format_streams_the_bytes_of_the_value_path() {
    for v in variants() {
        for format in OutputFormat::ALL {
            let path = fixtures().join(format!("{}.{}.json", v.name, format.as_str()));
            let streamed =
                serialize_ir_bytes_consuming_with_options(v.ir.clone(), format, v.base_iri, v.aom);
            golden(&path, &streamed);
            if regen() {
                continue;
            }
            // The Value path reads the streamed bytes back: still the same document. The
            // property graph keeps its own tree (sorted keys, f32 widened), so it is left out.
            if format != OutputFormat::PropertyGraph {
                let value = serialize_ir_with_options(&v.ir, format, v.base_iri, v.aom);
                assert_eq!(
                    serde_json::to_vec(&value).unwrap(),
                    streamed,
                    "{} {}: Value path",
                    v.name,
                    format.as_str()
                );
            }
            // Written into any `Write` (a file, stdout), in pieces, as the CLI writes it.
            let mut env = Vec::new();
            let n = write_ir(
                v.ir.clone(),
                format,
                v.base_iri,
                v.aom,
                None,
                Layout::Envelope,
                &mut Trickle(&mut env),
            )
            .unwrap();
            assert_eq!(n as usize, env.len());
            assert_eq!(env, streamed, "{} {}: envelope", v.name, format.as_str());
            // What the CLI writes with `-o`: the text itself, or the JSON document; the
            // three files of neo4j_csv into a folder.
            let mut raw = Vec::new();
            write_ir(
                v.ir.clone(),
                format,
                v.base_iri,
                v.aom,
                None,
                Layout::Raw,
                &mut raw,
            )
            .unwrap();
            if format != OutputFormat::Neo4jCsv {
                assert_eq!(
                    raw_from_envelope(format, &streamed).unwrap(),
                    raw,
                    "{} {}: raw output",
                    v.name,
                    format.as_str()
                );
                continue;
            }
            assert_eq!(raw, streamed, "{}: neo4j_csv printed", v.name);
            let dir = tempfile::tempdir().unwrap();
            let files = dir.path().join("neo4j");
            write_neo4j_files(v.ir.clone(), &files).unwrap();
            let env: serde_json::Value = serde_json::from_slice(&streamed).unwrap();
            let want = env["files"].as_object().unwrap();
            assert_eq!(std::fs::read_dir(&files).unwrap().count(), want.len());
            for (name, text) in want {
                assert_eq!(
                    std::fs::read_to_string(files.join(name)).unwrap(),
                    text.as_str().unwrap(),
                    "{} neo4j_csv {name}",
                    v.name
                );
            }
        }
    }
}

/// Takes at most 7 bytes a call, so a writer that assumes whole writes shows.
struct Trickle<'a>(&'a mut Vec<u8>);

impl std::io::Write for Trickle<'_> {
    fn write(&mut self, b: &[u8]) -> std::io::Result<usize> {
        let n = b.len().min(7);
        self.0.extend_from_slice(&b[..n]);
        Ok(n)
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

/// `meta.elapsed_ms` (and its copy in a text format) set to 0: the one value that may
/// differ between two runs of the same input.
fn without_elapsed(bytes: &[u8]) -> Vec<u8> {
    let text = String::from_utf8(bytes.to_vec()).unwrap();
    let re = regex::Regex::new(r#"(elapsed_ms(?:\\?"|"|\s|:|>|<[^>]*>)*)\d+"#).unwrap();
    re.replace_all(&text, "${1}0").into_owned().into_bytes()
}

fn cli(dir: &Path, args: &[&str]) -> Vec<u8> {
    let out = Command::new(env!("CARGO_BIN_EXE_ontology-anything"))
        .current_dir(dir)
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

fn orders_jsonl() -> String {
    let mut s = String::new();
    for i in 1..=12u32 {
        s.push_str(&format!(
            "{{\"order_id\":{i},\"customer\":\"Cust {i} \\\"q\\\" <&>\",\"city\":\"City {}\",\"amount\":{}.5,\"date\":\"2026-{:02}-{:02}\"}}\n",
            i % 5,
            (i * 37) % 1000,
            i % 12 + 1,
            i % 28 + 1
        ));
    }
    s
}

#[test]
fn the_cli_writes_the_same_files_for_one_file_and_a_merged_folder() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("orders.jsonl"), orders_jsonl()).unwrap();
    let folder = dir.path().join("folder");
    std::fs::create_dir_all(&folder).unwrap();
    std::fs::write(folder.join("orders.jsonl"), orders_jsonl()).unwrap();
    std::fs::write(
        folder.join("people.csv"),
        "name,email,city\nAlice,alice@example.org,Berlin\nBob,bob@example.org,\"Paris, FR\"\n",
    )
    .unwrap();
    std::fs::write(
        folder.join("teams.json"),
        r#"{"teams":[{"team":"Core","lead":"Alice","size":4},{"team":"Data","lead":"Bob","size":2.5}]}"#,
    )
    .unwrap();

    for (name, input, merge) in [("one", "orders.jsonl", false), ("merged", "folder", true)] {
        for format in OutputFormat::ALL {
            let f = format.as_str();
            let out = dir.path().join(format!("out-{name}-{f}"));
            let mut args = vec![input, "--offline", "-f", f, "-o", out.to_str().unwrap()];
            if merge {
                args.push("--merge");
            }
            cli(dir.path(), &args);
            let mut written: Vec<(String, Vec<u8>)> = if out.is_dir() {
                let mut names: Vec<_> = std::fs::read_dir(&out)
                    .unwrap()
                    .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
                    .collect();
                names.sort();
                names
                    .into_iter()
                    .map(|n| {
                        let b = std::fs::read(out.join(&n)).unwrap();
                        (n, b)
                    })
                    .collect()
            } else {
                vec![(String::new(), std::fs::read(&out).unwrap())]
            };
            for (file, bytes) in &mut written {
                let suffix = if file.is_empty() {
                    String::new()
                } else {
                    format!(".{file}")
                };
                golden(
                    &fixtures().join(format!("cli-{name}.{f}{suffix}.out")),
                    &without_elapsed(bytes),
                );
            }
        }
    }

    // Printed to a pipe instead of a file: the same bytes, a JSON document ending in a
    // newline, and the envelope for the multi-file format.
    for format in [
        OutputFormat::Mermaid,
        OutputFormat::JsonLd,
        OutputFormat::Neo4jCsv,
    ] {
        let f = format.as_str();
        let printed = cli(dir.path(), &["orders.jsonl", "--offline", "-f", f]);
        golden(
            &fixtures().join(format!("cli-stdout.{f}.out")),
            &without_elapsed(&printed),
        );
    }
}
