//! Text in legacy encodings reads as the characters it was written with (OA-240).
//!
//! The same `id,name,city` table saved in CP1251, KOI8-R, GBK, Big5, EUC-JP and the
//! Windows code pages came out as mojibake (`Èâàí Ïåòðîâ`, `ﾕﾅﾎｰ`) that the exact verifier
//! then "verified". Every fixture here is built from UTF-8 literals with
//! `encoding_rs`, and every expected value is the literal, never a re-decoded output.
#![cfg(feature = "documents")]

use axum::body::Body;
use axum::http::{Request, StatusCode};
use http_body_util::BodyExt;
use serde_json::{json, Value};
use std::collections::BTreeSet;
use std::io::Write;
use std::process::Command;
use std::sync::Arc;
use tower::ServiceExt;

use ontology_engine::api::grpc::pb::ontology_service_server::OntologyService;
use ontology_engine::api::grpc::pb::ExtractOntologyRequest;
use ontology_engine::api::grpc::GrpcOntologyService;
use ontology_engine::api::{http, OntologyEngine};
use ontology_engine::config::EngineConfig;
use ontology_engine::oa_charset::encoding_rs::{self as e, Encoding};
use ontology_engine::provider::offline::OfflineProvider;
use ontology_engine::schema::ExtractionOptions;

/// One table per encoding: rows of (name, city) the code page can write.
const TABLES: &[(&Encoding, &[(&str, &str)])] = &[
    (
        e::WINDOWS_1251,
        &[
            ("Иван Петров", "Москва"),
            ("Анна Смирнова", "Санкт-Петербург"),
        ],
    ),
    (
        e::KOI8_R,
        &[
            ("Иван Петров", "Москва"),
            ("Анна Смирнова", "Санкт-Петербург"),
        ],
    ),
    (
        e::KOI8_U,
        &[("Тарас Шевченко", "Київ"), ("Олена Коваль", "Львів")],
    ),
    (
        e::EUC_JP,
        &[
            ("田中太郎", "東京"),
            ("鈴木花子", "大阪"),
            ("佐藤健", "横浜"),
        ],
    ),
    (
        e::SHIFT_JIS,
        &[
            ("田中太郎", "東京"),
            ("鈴木花子", "大阪"),
            ("佐藤健", "横浜"),
        ],
    ),
    (
        e::GBK,
        &[("张伟", "北京"), ("李娜", "上海"), ("王芳", "广州")],
    ),
    (
        e::BIG5,
        &[("陳大文", "臺北"), ("林美玲", "高雄"), ("黃志明", "台中")],
    ),
    (
        e::EUC_KR,
        &[("홍길동", "서울"), ("김민수", "부산"), ("이영희", "대구")],
    ),
    (
        e::WINDOWS_1250,
        &[
            ("Paweł Kowalski", "Łódź"),
            ("Jiří Dvořák", "Brno"),
            ("Zsófia Kovács", "Győr"),
        ],
    ),
    (
        e::WINDOWS_1252,
        &[
            ("Hans Müller", "Köln"),
            ("João Silva", "São Paulo"),
            ("Søren Ødegård", "Århus"),
        ],
    ),
    (
        e::WINDOWS_1253,
        &[
            ("Γιώργος Παπαδόπουλος", "Αθήνα"),
            ("Μαρία Νικολάου", "Θεσσαλονίκη"),
        ],
    ),
    (
        e::WINDOWS_1254,
        &[
            ("Mehmet Yılmaz", "İstanbul"),
            ("Ayşe Öztürk", "İzmir"),
            ("Emre Doğan", "Ankara"),
        ],
    ),
    (
        e::WINDOWS_1255,
        &[("דוד כהן", "תל אביב"), ("שרה לוי", "ירושלים")],
    ),
    (
        e::WINDOWS_1256,
        &[("محمد علي", "القاهرة"), ("فاطمة حسن", "بيروت")],
    ),
    (
        e::WINDOWS_874,
        &[("สมชาย ใจดี", "กรุงเทพ"), ("สุดา แสงทอง", "เชียงใหม่")],
    ),
];

fn engine() -> Arc<OntologyEngine> {
    std::env::remove_var("OPENROUTER_API_KEY");
    let engine = Arc::new(OntologyEngine::new(EngineConfig::default()).unwrap());
    engine.register_provider(Arc::new(OfflineProvider), true);
    engine
}

fn csv(rows: &[(&str, &str)]) -> String {
    let mut s = String::from("id,name,city\n");
    for (i, (name, city)) in rows.iter().enumerate() {
        s.push_str(&format!("{},{name},{city}\n", i + 1));
    }
    s
}

fn encode(enc: &'static Encoding, text: &str) -> Vec<u8> {
    let (bytes, _, unmappable) = enc.encode(text);
    assert!(!unmappable, "{} cannot write {text}", enc.name());
    bytes.into_owned()
}

/// ISO-8859-1 bytes written by hand: each character is its own code point.
fn latin1(text: &str) -> Vec<u8> {
    text.chars()
        .map(|c| u8::try_from(c as u32).expect("Latin-1 text"))
        .collect()
}

async fn extract(engine: &Arc<OntologyEngine>, bytes: &[u8], file: &str) -> Value {
    extract_with(engine, bytes, file, None, ExtractionOptions::default()).await
}

async fn extract_with(
    engine: &Arc<OntologyEngine>,
    bytes: &[u8],
    file: &str,
    content_type: Option<&str>,
    options: ExtractionOptions,
) -> Value {
    engine
        .extract_sync(
            bytes,
            file.into(),
            content_type.map(str::to_string),
            options,
        )
        .await
        .unwrap_or_else(|err| panic!("{file}: {err}"))
}

/// The (name, city) of every entity that has both.
fn rows(doc: &Value) -> BTreeSet<(String, String)> {
    doc["entities"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|e| {
            let p = &e["properties"];
            Some((
                p["name"].as_str()?.to_string(),
                p["city"].as_str()?.to_string(),
            ))
        })
        .collect()
}

fn expected(rows: &[(&str, &str)]) -> BTreeSet<(String, String)> {
    rows.iter()
        .map(|(n, c)| (n.to_string(), c.to_string()))
        .collect()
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

fn cli(args: &[&str]) -> std::process::Output {
    Command::new(env!("CARGO_BIN_EXE_ontology-anything"))
        .args(args)
        .env("NO_COLOR", "1")
        .env_remove("OPENROUTER_API_KEY")
        .output()
        .unwrap()
}

#[tokio::test]
async fn every_legacy_encoding_reads_names_and_cities_exactly() {
    let engine = engine();
    let mut failures = Vec::new();
    for (enc, table) in TABLES {
        let file = format!("people-{}.csv", enc.name().to_ascii_lowercase());
        let doc = extract(&engine, &encode(enc, &csv(table)), &file).await;
        let meta = &doc["meta"];
        if rows(&doc) != expected(table) {
            failures.push(format!("{}: read {:?}", enc.name(), rows(&doc)));
        }
        if meta["source_encoding"] != enc.name() || meta["source_encoding_method"] != "detected" {
            failures.push(format!(
                "{}: meta says {} ({})",
                enc.name(),
                meta["source_encoding"],
                meta["source_encoding_method"]
            ));
        }
        if let Some(w) = warnings(&doc)
            .iter()
            .find(|w| w.contains("ambiguous_encoding"))
        {
            failures.push(format!("{}: {w}", enc.name()));
        }
        // The verifier checks quotes against the decoded text: every quote is the original.
        for ent in doc["entities"].as_array().unwrap() {
            for p in ent["provenance"].as_array().into_iter().flatten() {
                let Some(ev) = p["evidence"].as_str() else {
                    continue;
                };
                if !csv(table).contains(ev) {
                    failures.push(format!(
                        "{}: evidence {ev:?} is not in the source",
                        enc.name()
                    ));
                }
            }
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
}

#[tokio::test]
async fn western_names_in_windows_1252_and_iso_8859_1() {
    let table: &[(&str, &str)] = &[
        ("Hans Müller", "Köln"),
        ("Ana Souza", "São Paulo"),
        ("Søren Ødegård", "Århus"),
        ("Élodie Lefèvre", "Besançon"),
    ];
    let text = csv(table);
    let engine = engine();
    for (file, bytes) in [
        ("western-1252.csv", encode(e::WINDOWS_1252, &text)),
        ("western-latin1.csv", latin1(&text)),
    ] {
        let doc = extract(&engine, &bytes, file).await;
        assert_eq!(rows(&doc), expected(table), "{file}");
        assert_eq!(doc["meta"]["source_encoding"], "windows-1252", "{file}");
    }
}

#[tokio::test]
async fn declared_html_meta_charset_and_http_equiv_are_used() {
    let engine = engine();
    let body = "<table><tr><th>name</th><th>city</th></tr>\
                <tr><td>Иван Петров</td><td>Москва</td></tr>\
                <tr><td>Анна Смирнова</td><td>Санкт-Петербург</td></tr></table>";
    for head in [
        "<meta charset=\"windows-1251\">",
        "<meta http-equiv=\"Content-Type\" content=\"text/html; charset=windows-1251\">",
    ] {
        let html = format!(
            "<!doctype html><html><head>{head}<title>Люди</title></head><body>{body}</body></html>"
        );
        let doc = extract(&engine, &encode(e::WINDOWS_1251, &html), "people.html").await;
        let out = doc.to_string();
        assert!(
            out.contains("Иван Петров") && out.contains("Санкт-Петербург"),
            "{head}: {out}"
        );
        assert_eq!(doc["meta"]["source_encoding"], "windows-1251", "{head}");
        assert_eq!(doc["meta"]["source_encoding_method"], "declared", "{head}");
    }
}

#[tokio::test]
async fn declared_xml_encoding_is_used() {
    let xml = "<?xml version=\"1.0\" encoding=\"KOI8-R\"?>\n<people>\
               <person><name>Иван Петров</name><city>Москва</city></person>\
               <person><name>Анна Смирнова</name><city>Санкт-Петербург</city></person>\
               </people>\n";
    let doc = extract(&engine(), &encode(e::KOI8_R, xml), "people.xml").await;
    let out = doc.to_string();
    assert!(
        out.contains("Иван Петров") && out.contains("Санкт-Петербург"),
        "{out}"
    );
    assert_eq!(doc["meta"]["source_encoding"], "KOI8-R");
    assert_eq!(doc["meta"]["source_encoding_method"], "declared");
}

#[tokio::test]
async fn declared_content_type_charset_beats_detection() {
    // `ОАО` in KOI8-R bytes reads as `пбп` in Windows-1251, which detection prefers.
    let bytes = encode(e::KOI8_R, "id,name\n1,ОАО\n");
    let guessed = extract(&engine(), &bytes, "org.csv").await;
    assert_eq!(guessed["entities"][0]["properties"]["name"], "пбп");
    let doc = extract_with(
        &engine(),
        &bytes,
        "org.csv",
        Some("text/csv; charset=koi8-r"),
        ExtractionOptions::default(),
    )
    .await;
    assert_eq!(doc["entities"][0]["properties"]["name"], "ОАО");
    assert_eq!(doc["meta"]["source_encoding"], "KOI8-R");
    assert_eq!(doc["meta"]["source_encoding_method"], "declared");
}

#[tokio::test]
async fn source_encoding_names_the_encoding_and_how_it_was_chosen() {
    let engine = engine();
    let text = csv(&[("Иван Петров", "Москва")]);
    let doc = extract(&engine, &encode(e::WINDOWS_1251, &text), "ru.csv").await;
    assert_eq!(doc["meta"]["source_encoding"], "windows-1251");
    assert_eq!(doc["meta"]["source_encoding_method"], "detected");

    let mut bom = vec![0xFF, 0xFE];
    bom.extend(text.encode_utf16().flat_map(u16::to_le_bytes));
    let doc = extract(&engine, &bom, "ru16.csv").await;
    assert_eq!(rows(&doc), expected(&[("Иван Петров", "Москва")]));
    assert_eq!(doc["meta"]["source_encoding"], "UTF-16LE");
    assert_eq!(doc["meta"]["source_encoding_method"], "bom");

    // UTF-8 input names no encoding.
    let doc = extract(&engine, text.as_bytes(), "utf8.csv").await;
    assert!(
        doc["meta"].get("source_encoding").is_none(),
        "{}",
        doc["meta"]
    );
    assert!(doc["meta"].get("source_encoding_method").is_none());
}

#[tokio::test]
async fn ambiguous_short_sample_warns_with_both_encodings() {
    // Three capital letters: Windows-1251 `ООО` and KOI8-R `ннн` are both plausible.
    let bytes = encode(e::WINDOWS_1251, "id,name\n1,ООО\n");
    let doc = extract(&engine(), &bytes, "org.csv").await;
    let w = warnings(&doc);
    let amb = w
        .iter()
        .find(|w| w.starts_with("ambiguous_encoding"))
        .unwrap_or_else(|| panic!("no ambiguous_encoding warning: {w:?}"));
    assert!(
        amb.contains("windows-1251") && amb.contains("KOI8-R") && amb.contains("--encoding"),
        "{amb}"
    );
    assert!(amb.contains("org.csv"), "{amb}");
    // A close call is a warning, not a partial result.
    assert!(doc["meta"].get("partial").is_none(), "{}", doc["meta"]);
}

#[tokio::test]
async fn gzipped_cp1251_csv_reads_like_the_plain_file() {
    let table: &[(&str, &str)] = &[
        ("Иван Петров", "Москва"),
        ("Анна Смирнова", "Санкт-Петербург"),
    ];
    let mut gz = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::default());
    gz.write_all(&encode(e::WINDOWS_1251, &csv(table))).unwrap();
    let doc = extract(&engine(), &gz.finish().unwrap(), "people.csv.gz").await;
    assert_eq!(rows(&doc), expected(table));
    assert_eq!(doc["meta"]["source_encoding"], "windows-1251");
}

#[test]
fn override_cli_encoding_beats_detection() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("org.csv");
    std::fs::write(&path, encode(e::KOI8_R, "id,name\n1,ООО\n")).unwrap();
    let p = path.to_str().unwrap();

    let out = cli(&["extract", "--offline", "--encoding", "koi8-r", p]);
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let doc: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(doc["entities"][0]["properties"]["name"], "ООО");
    assert_eq!(doc["meta"]["source_encoding"], "KOI8-R");
    assert_eq!(doc["meta"]["source_encoding_method"], "override");
    assert!(!warnings(&doc)
        .iter()
        .any(|w| w.contains("ambiguous_encoding")));

    let out = cli(&["extract", "--offline", "--encoding", "klingon", p]);
    assert!(!out.status.success());
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(
        err.contains("unknown encoding 'klingon'") && err.contains("windows-1251"),
        "{err}"
    );

    let help = cli(&["extract", "--help"]);
    assert!(String::from_utf8_lossy(&help.stdout).contains("--encoding"));
}

fn multipart(file: &str, bytes: &[u8], options: &str) -> (String, Vec<u8>) {
    let b = "LEGACYENCODINGBOUNDARY";
    let mut body = format!(
        "--{b}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"{file}\"\r\n\
         Content-Type: text/csv\r\n\r\n"
    )
    .into_bytes();
    body.extend_from_slice(bytes);
    body.extend_from_slice(
        format!(
            "\r\n--{b}\r\nContent-Disposition: form-data; name=\"options\"\r\n\
             Content-Type: application/json\r\n\r\n{options}\r\n--{b}--\r\n"
        )
        .as_bytes(),
    );
    (format!("multipart/form-data; boundary={b}"), body)
}

#[tokio::test]
async fn override_http_options_encoding_beats_detection() {
    let app = http::router(engine());
    let bytes = encode(e::KOI8_R, "id,name\n1,ООО\n");
    let send = |options: Value| {
        let (ct, body) = multipart("org.csv", &bytes, &options.to_string());
        let req = Request::builder()
            .method("POST")
            .uri("/v1/ontology/extract")
            .header("content-type", ct)
            .body(Body::from(body))
            .unwrap();
        app.clone().oneshot(req)
    };

    let resp = send(json!({"encoding": "koi8-r"})).await.unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let doc: Value =
        serde_json::from_slice(&resp.into_body().collect().await.unwrap().to_bytes()).unwrap();
    assert_eq!(doc["entities"][0]["properties"]["name"], "ООО");
    assert_eq!(doc["meta"]["source_encoding"], "KOI8-R");
    assert_eq!(doc["meta"]["source_encoding_method"], "override");

    let resp = send(json!({"encoding": "klingon"})).await.unwrap();
    assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
    let body = resp.into_body().collect().await.unwrap().to_bytes();
    let text = String::from_utf8_lossy(&body);
    assert!(
        text.contains("unknown encoding") && text.contains("windows-1251"),
        "{text}"
    );
}

#[tokio::test]
async fn override_grpc_encoding_field_beats_detection() {
    let svc = GrpcOntologyService::new(engine());
    let req = |encoding: &str| ExtractOntologyRequest {
        data: encode(e::KOI8_R, "id,name\n1,ООО\n"),
        filename: "org.csv".into(),
        content_type: String::new(),
        options_json: String::new(),
        encoding: encoding.into(),
    };
    let resp = svc
        .extract_ontology(tonic::Request::new(req("koi8-r")))
        .await
        .unwrap()
        .into_inner();
    let doc: Value = serde_json::from_str(&resp.result_json).unwrap();
    assert_eq!(doc["entities"][0]["properties"]["name"], "ООО");
    assert_eq!(doc["meta"]["source_encoding_method"], "override");

    let err = svc
        .extract_ontology(tonic::Request::new(req("klingon")))
        .await
        .unwrap_err();
    assert_eq!(err.code(), tonic::Code::InvalidArgument);
}
