//! Parquet, Avro and Arrow IPC (Feather v2) read offline, without a model. Fixtures are
//! written in the test by Rust writers; expected values come from the same orders written
//! by hand as JSON and read on the deterministic path, and from the counts that JSON gives
//! (4 entity types, 3 relation types, 10 entities, 9 relations).
#![cfg(feature = "documents")]

mod columnar_fixtures;

use std::collections::BTreeSet;
use std::io::Write;
use std::path::Path;
use std::sync::Arc;

use serde_json::Value;

use columnar_fixtures as fx;
use ontology_engine::api::OntologyEngine;
use ontology_engine::cli::{content_type_for, reads_without_model, walk_inputs};
use ontology_engine::config::{EngineConfig, PreprocessingConfig};
use ontology_engine::preprocess::preprocess_parts;
use ontology_engine::provider::offline::OfflineProvider;
use ontology_engine::schema::ExtractionOptions;

fn offline() -> Arc<OntologyEngine> {
    std::env::remove_var("OPENROUTER_API_KEY");
    let engine = Arc::new(OntologyEngine::new(EngineConfig::default()).unwrap());
    engine.register_provider(Arc::new(OfflineProvider), true);
    engine
}

async fn try_run(engine: &Arc<OntologyEngine>, data: &[u8], name: &str) -> Result<Value, String> {
    let ct = content_type_for(Path::new(name)).map(str::to_string);
    engine
        .extract_sync(data, name.to_string(), ct, ExtractionOptions::default())
        .await
        .map_err(|e| e.to_string())
}

async fn run(engine: &Arc<OntologyEngine>, data: &[u8], name: &str) -> Value {
    let doc = try_run(engine, data, name)
        .await
        .unwrap_or_else(|e| panic!("{name}: {e}"));
    assert_eq!(doc["meta"]["ai_calls"], 0, "{name}: {}", doc["meta"]);
    doc
}

fn arr<'a>(doc: &'a Value, key: &str) -> &'a [Value] {
    doc[key].as_array().map(Vec::as_slice).unwrap_or_default()
}

fn types(doc: &Value, key: &str) -> BTreeSet<String> {
    arr(doc, key)
        .iter()
        .map(|e| e["type"].as_str().unwrap().to_string())
        .collect()
}

/// Entity types, relation types, entity count, relation count.
fn shape(doc: &Value) -> (BTreeSet<String>, BTreeSet<String>, usize, usize) {
    (
        types(doc, "entities"),
        types(doc, "relations"),
        arr(doc, "entities").len(),
        arr(doc, "relations").len(),
    )
}

/// `(type, name, properties)` of every entity, sorted: the same facts whatever the format.
fn facts(doc: &Value) -> Vec<String> {
    let mut v: Vec<String> = arr(doc, "entities")
        .iter()
        .map(|e| format!("{} {}", e["type"], e["properties"]))
        .collect();
    v.sort();
    v
}

fn entity<'a>(doc: &'a Value, ty: &str, name: &str) -> &'a Value {
    arr(doc, "entities")
        .iter()
        .find(|e| e["type"] == ty && e["properties"]["name"] == name)
        .unwrap_or_else(|| panic!("no {ty} {name} in {:#}", doc["entities"]))
}

fn warnings(doc: &Value) -> Vec<String> {
    arr(&doc["meta"], "warnings")
        .iter()
        .map(|w| w.as_str().map_or_else(|| w.to_string(), str::to_string))
        .collect()
}

fn expected_shape() -> (BTreeSet<String>, BTreeSet<String>, usize, usize) {
    let set = |s: &[&str]| s.iter().map(|t| t.to_string()).collect();
    (
        set(&["Customer", "Item", "Nested", "Tag"]),
        set(&["HAS_CUSTOMER", "HAS_ITEM", "HAS_TAG"]),
        10,
        9,
    )
}

/// No evidence carries CSV-escaped quotes or a Rust debug rendering of a struct.
fn assert_clean_evidence(doc: &Value) {
    for f in arr(doc, "entities").iter().chain(arr(doc, "relations")) {
        for p in arr(f, "provenance") {
            let ev = p["evidence"].as_str().unwrap_or("");
            assert!(!ev.contains("\"\""), "escaped quotes in evidence: {p}");
        }
        for v in f["properties"]
            .as_object()
            .into_iter()
            .flat_map(|o| o.values())
        {
            let s = v.to_string();
            assert!(
                !s.contains("{name:") && !s.contains("[{sku"),
                "debug text in {f}"
            );
        }
    }
}

#[tokio::test]
async fn nested_parquet_reads_like_the_same_json() {
    let engine = offline();
    let json = run(&engine, fx::ORDERS_JSON.as_bytes(), "nested.json").await;
    assert_eq!(shape(&json), expected_shape(), "the hand-written JSON");

    let data = fx::parquet(&[fx::orders_batch(fx::ORDERS)], 2);
    let doc = run(&engine, &data, "nested.parquet").await;
    assert_eq!(shape(&doc), shape(&json));
    assert_eq!(facts(&doc), facts(&json));
    assert_clean_evidence(&doc);

    let alice = entity(&doc, "Customer", "Alice Kim");
    assert_eq!(alice["properties"]["email"], "alice@x.io");
    assert_eq!(alice["provenance"][0]["line"], 1, "{alice}");
    assert_eq!(alice["provenance"][0]["pointer"], "/0/customer", "{alice}");

    // The decimal keeps its value and its scale where it is written.
    let order = arr(&doc, "entities")
        .iter()
        .find(|e| e["type"] == "Nested" && e["properties"]["order_id"] == "O-1")
        .unwrap();
    assert_eq!(
        order["properties"]["amount"].as_f64(),
        Some(12.5),
        "{order}"
    );
    let parts = preprocess_parts(
        &data,
        Some("application/vnd.apache.parquet"),
        &PreprocessingConfig::default(),
    )
    .unwrap();
    let text = parts[0].input.chunks[0].text.as_deref().unwrap();
    assert!(text.contains(r#""amount":12.50"#), "{text}");
    assert!(text.contains(r#""items":[{"sku":"A1","qty":2}]"#), "{text}");
}

#[tokio::test]
async fn parquet_reads_every_row_past_100k() {
    const N: usize = 150_000;
    let batches: Vec<_> = (0..N)
        .step_by(50_000)
        .map(|f| fx::people_batch(f, 50_000))
        .collect();
    let data = fx::parquet(&batches, 40_000);
    let doc = run(&offline(), &data, "people.parquet").await;
    assert_eq!(arr(&doc, "entities").len(), N);
    let w = warnings(&doc);
    assert!(
        !w.iter()
            .any(|w| w.contains("rows") && (w.contains("only") || w.contains("left out"))),
        "{w:?}"
    );
    let last = entity(&doc, "Person", "Person 150000");
    assert_eq!(
        last["provenance"][0]["line"],
        N as u64 + 1,
        "line 1 is the header"
    );
}

#[tokio::test]
async fn avro_container_reads_offline_with_row_locators() {
    let engine = offline();
    let json = run(&engine, fx::ORDERS_JSON.as_bytes(), "nested.json").await;
    for codec in ["deflate", "null", "snappy", "zstandard"] {
        let data = fx::avro_orders(codec);
        assert!(data.starts_with(b"Obj\x01"));
        let doc = run(&engine, &data, "nested.avro").await;
        assert_eq!(shape(&doc), expected_shape(), "{codec}");
        assert_eq!(facts(&doc), facts(&json), "{codec}");
        assert_clean_evidence(&doc);
        for (row, name) in [(1, "Alice Kim"), (2, "Bob Lee"), (3, "Cara Diaz")] {
            let c = entity(&doc, "Customer", name);
            assert_eq!(c["provenance"][0]["line"], row, "{codec}: {c}");
            assert_eq!(
                c["provenance"][0]["pointer"],
                format!("/{}/customer", row - 1)
            );
        }
        let has_customer = arr(&doc, "relations")
            .iter()
            .filter(|r| r["type"] == "HAS_CUSTOMER")
            .count();
        assert_eq!(
            has_customer, 3,
            "{codec}: nested records are HAS_ relations"
        );
    }
    // A flat Avro file is a table: one entity per row, its CSV line as locator.
    let doc = run(&engine, &fx::avro_people(25, 10, "deflate"), "people.avro").await;
    assert_eq!(arr(&doc, "entities").len(), 25);
    assert_eq!(
        entity(&doc, "Person", "Person 000025")["provenance"][0]["line"],
        26
    );
}

#[tokio::test]
async fn arrow_ipc_file_and_stream_read_offline() {
    let engine = offline();
    let json = run(&engine, fx::ORDERS_JSON.as_bytes(), "nested.json").await;
    let batches = [
        fx::orders_batch(&fx::ORDERS[..2]),
        fx::orders_batch(&fx::ORDERS[2..]),
    ];
    let file = fx::arrow_file(&batches);
    let stream = fx::arrow_stream(&batches);
    assert!(file.starts_with(b"ARROW1"));
    let a = run(&engine, &file, "nested.arrow").await;
    let f = run(&engine, &file, "nested.feather").await;
    let s = run(&engine, &stream, "nested.arrows").await;
    assert_eq!(shape(&a), expected_shape());
    assert_eq!(facts(&a), facts(&json));
    assert_eq!(facts(&f), facts(&a));
    assert_eq!(facts(&s), facts(&a));
    assert_eq!(shape(&s), shape(&a));
    assert_clean_evidence(&s);
    assert_eq!(
        entity(&s, "Customer", "Cara Diaz")["provenance"][0]["line"],
        3
    );
    // No extension, no declared type: the magic bytes say which.
    let cfg = PreprocessingConfig::default();
    for data in [&file, &stream] {
        let parts = preprocess_parts(data, None, &cfg).unwrap();
        assert_eq!(parts[0].input.detected_mime, "application/x-ndjson");
    }
    // Feather v1 is refused with the reason.
    let err = preprocess_parts(b"FEA1\0\0\0\0old feather", None, &cfg).unwrap_err();
    assert!(err.to_string().contains("Feather v1"), "{err}");
}

/// Every prefix of a file reads its complete part with a warning, or fails with where
/// it breaks; nothing panics.
async fn check_prefixes(engine: &Arc<OntologyEngine>, data: &[u8], name: &str, full_rows: usize) {
    let mut cuts: Vec<usize> = (1..20).map(|i| data.len() * i / 20).collect();
    cuts.extend([1, 4, 7, 8, 9, 12, 16, 40, data.len() - 1]);
    let mut partial = 0;
    for cut in cuts {
        let part = &data[..cut];
        match try_run(engine, part, name).await {
            Ok(doc) => {
                let n = arr(&doc, "entities").len();
                // An Arrow file cut in its footer still holds every batch.
                assert!(n <= full_rows, "{name} cut at {cut}: {n} of {full_rows}");
                if n > 0 {
                    partial += 1;
                    let w = warnings(&doc);
                    assert!(
                        w.iter().any(|w| w.contains("byte") || w.contains("block")),
                        "{name} cut at {cut}: no warning saying where: {w:?}"
                    );
                }
            }
            Err(e) => assert!(
                e.contains("byte") || e.contains("block"),
                "{name} cut at {cut}: error without a place: {e}"
            ),
        }
    }
    if !name.ends_with(".parquet") {
        assert!(partial > 0, "{name}: no prefix kept its complete part");
    }
}

#[tokio::test]
async fn truncated_columnar_files_never_panic() {
    let engine = offline();
    let batches: Vec<_> = (0..4).map(|i| fx::people_batch(i * 30, 30)).collect();
    check_prefixes(&engine, &fx::parquet(&batches, 30), "people.parquet", 120).await;
    check_prefixes(&engine, &fx::arrow_file(&batches), "people.arrow", 120).await;
    check_prefixes(&engine, &fx::arrow_stream(&batches), "people.arrows", 120).await;
    check_prefixes(
        &engine,
        &fx::avro_people(120, 30, "null"),
        "people.avro",
        120,
    )
    .await;
    check_prefixes(
        &engine,
        &fx::avro_people(120, 30, "deflate"),
        "people.avro",
        120,
    )
    .await;

    // A sync marker that does not match: the blocks before it are kept.
    let mut avro = fx::avro_people(120, 30, "null");
    let last = avro.len() - 1;
    avro[last] ^= 0xFF;
    let doc = run(&engine, &avro, "people.avro").await;
    assert_eq!(arr(&doc, "entities").len(), 90);
    assert!(
        warnings(&doc)
            .iter()
            .any(|w| w.contains("block 4") && w.contains("sync")),
        "{:?}",
        warnings(&doc)
    );

    // A block that declares 2^40 rows in 2 bytes reserves nothing and fails where it is.
    let one = fx::avro_people(1, 1, "null");
    let sync = one[one.len() - 16..].to_vec();
    let header_end = one.windows(16).position(|w| w == sync).unwrap() + 16;
    let zigzag = |n: i64| {
        let mut v = ((n << 1) ^ (n >> 63)) as u64;
        let mut out = Vec::new();
        while v >= 0x80 {
            out.push((v as u8) | 0x80);
            v >>= 7;
        }
        out.push(v as u8);
        out
    };
    let mut bomb = one[..header_end].to_vec();
    bomb.extend(zigzag(1 << 40));
    bomb.extend(zigzag(2));
    bomb.extend([0x02, 0x00]);
    bomb.extend(&sync);
    let e = try_run(&engine, &bomb, "bomb.avro").await.unwrap_err();
    assert!(e.contains("block 1") && e.contains("byte"), "{e}");
}

#[tokio::test]
async fn columnar_extensions_are_registered() {
    let cases = [
        ("avro", "application/vnd.apache.avro"),
        ("arrow", "application/vnd.apache.arrow.file"),
        ("feather", "application/vnd.apache.arrow.file"),
        ("ipc", "application/vnd.apache.arrow.file"),
        ("arrows", "application/vnd.apache.arrow.stream"),
        ("parquet", "application/vnd.apache.parquet"),
    ];
    let dir = tempfile::tempdir().unwrap();
    let batch = fx::orders_batch(fx::ORDERS);
    for (ext, mime) in cases {
        assert_eq!(
            content_type_for(Path::new(&format!("t.{}", ext.to_uppercase()))),
            Some(mime)
        );
        let data = match ext {
            "avro" => fx::avro_orders("deflate"),
            "arrows" => fx::arrow_stream(std::slice::from_ref(&batch)),
            "parquet" => fx::parquet(std::slice::from_ref(&batch), 10),
            _ => fx::arrow_file(std::slice::from_ref(&batch)),
        };
        let path = dir.path().join(format!("orders.{ext}"));
        std::fs::write(&path, &data).unwrap();
        assert!(reads_without_model(&path), ".{ext} needs no schema offline");
    }
    let found = walk_inputs(dir.path()).unwrap();
    for (ext, mime) in cases {
        assert!(
            found
                .iter()
                .any(|(p, m)| p.extension().unwrap() == ext && *m == Some(mime)),
            ".{ext} not found by the folder walk: {found:?}"
        );
    }

    // The same reader inside a ZIP archive and a single compressed file.
    let engine = offline();
    let avro = fx::avro_orders("null");
    let zip = {
        let mut w = zip::ZipWriter::new(std::io::Cursor::new(Vec::new()));
        w.start_file("lake/nested.avro", zip::write::SimpleFileOptions::default())
            .unwrap();
        w.write_all(&avro).unwrap();
        w.finish().unwrap().into_inner()
    };
    let doc = run(&engine, &zip, "lake.zip").await;
    assert_eq!(types(&doc, "relations"), expected_shape().1);
    assert_eq!(
        entity(&doc, "Customer", "Bob Lee")["provenance"][0]["file"],
        "lake/nested.avro"
    );
    let gz = {
        let mut e = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::default());
        e.write_all(&avro).unwrap();
        e.finish().unwrap()
    };
    let path = dir.path().join("nested.avro.gz");
    std::fs::write(&path, &gz).unwrap();
    assert!(reads_without_model(&path));
    let doc = run(&engine, &gz, "nested.avro.gz").await;
    assert_eq!(shape(&doc).0, expected_shape().0);
}
