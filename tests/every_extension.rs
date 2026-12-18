//! Every input extension the CLI accepts, run on a real sample file of that type: text,
//! tables, documents, images, audio and video. A new entry in `INPUT_EXTENSIONS`
//! without a sample here fails the test, so no format ships untried.
#![cfg(feature = "documents")]

#[path = "../crates/oa-convert/tests/fixtures/mod.rs"]
mod fixtures;

mod columnar_fixtures;
mod survey_gis_fixtures;

use serde_json::Value;
use std::io::Cursor;
use std::path::Path;
use std::process::Command;
use std::sync::Arc;

use ontology_engine::api::OntologyEngine;
use ontology_engine::cli::{content_type_for, INPUT_EXTENSIONS};
use ontology_engine::config::{EngineConfig, PreprocessingConfig};
use ontology_engine::ir::Modality;
use ontology_engine::preprocess::preprocess_parts;
use ontology_engine::provider::mock::MockModelProvider;
use ontology_engine::schema::{ExtractionOptions, OntologySchema, SchemaMode};

const NAME: &str = "Alice Park";
const TEAM: &str = "examples/team.csv";

fn ffmpeg(ext: &str, args: &[&str]) -> Vec<u8> {
    let dir = tempfile::tempdir().unwrap();
    let out = dir.path().join(format!("s.{ext}"));
    let st = Command::new("ffmpeg")
        .args(["-y", "-v", "error"])
        .args(args)
        .arg(&out)
        .status()
        .expect("ffmpeg is installed");
    assert!(st.success(), "ffmpeg could not make a .{ext} sample");
    std::fs::read(out).unwrap()
}

fn audio(ext: &str, codec: &[&str]) -> Vec<u8> {
    let mut a = vec!["-f", "lavfi", "-i", "sine=frequency=440:duration=1"];
    a.extend_from_slice(codec);
    ffmpeg(ext, &a)
}

fn video(ext: &str, codec: &str) -> Vec<u8> {
    ffmpeg(
        ext,
        &[
            "-f",
            "lavfi",
            "-i",
            "testsrc=duration=1:size=96x64:rate=4",
            "-c:v",
            codec,
        ],
    )
}

fn image(format: image::ImageFormat) -> Vec<u8> {
    let img = image::RgbImage::from_fn(48, 32, |x, y| image::Rgb([x as u8 * 5, y as u8 * 7, 90]));
    let mut out = Vec::new();
    image::DynamicImage::ImageRgb8(img)
        .write_to(&mut Cursor::new(&mut out), format)
        .unwrap();
    out
}

fn b(s: &str) -> Vec<u8> {
    s.as_bytes().to_vec()
}

/// A Parquet file with a `name` and a `project` column.
fn parquet_names() -> Vec<u8> {
    use parquet::data_type::{ByteArray, ByteArrayType};
    use parquet::file::properties::WriterProperties;
    use parquet::file::writer::SerializedFileWriter;
    let schema = Arc::new(
        parquet::schema::parser::parse_message_type(
            "message t { required binary name (UTF8); required binary project (UTF8); }",
        )
        .unwrap(),
    );
    let mut out = Vec::new();
    let mut w = SerializedFileWriter::new(
        &mut out,
        schema,
        Arc::new(WriterProperties::builder().build()),
    )
    .unwrap();
    let mut rg = w.next_row_group().unwrap();
    for v in ["Alice Park", "Atlas"] {
        let mut c = rg.next_column().unwrap().unwrap();
        c.typed::<ByteArrayType>()
            .write_batch(&[ByteArray::from(v)], None, None)
            .unwrap();
        c.close().unwrap();
    }
    rg.close().unwrap();
    w.close().unwrap();
    out
}

/// Inputs whose facts are read without a model and name no person: source code, SQL
/// schemas, and map features. They must still extract.
const NO_PERSON: &[&str] = &[
    "py", "pyi", "js", "mjs", "cjs", "jsx", "ts", "mts", "cts", "tsx", "rs", "go", "java", "c",
    "h", "cpp", "cc", "cxx", "hpp", "hh", "cs", "kt", "kts", "swift", "sql", "geojson", "kml",
    "shp",
];

fn sqlite_sample() -> Vec<u8> {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("sample.sqlite");
    let st = Command::new("sqlite3")
        .arg(&db)
        .arg("CREATE TABLE people (id INTEGER PRIMARY KEY, name TEXT); INSERT INTO people VALUES (1, 'Alice Park');")
        .status()
        .expect("sqlite3 is installed");
    assert!(st.success(), "sqlite3 could not make sample db");
    std::fs::read(db).unwrap()
}

/// A real file of each type; text and documents mention [`NAME`].
fn sample(ext: &str) -> Vec<u8> {
    use image::ImageFormat as F;
    let para: &[(&str, &str)] = &[("", "Alice Park leads Project Atlas.")];
    match ext {
        "txt" | "log" => b("Alice Park leads Project Atlas."),
        "md" | "markdown" => b("# Atlas\n\nAlice Park leads Project Atlas.\n"),
        "csv" => b("name,project\nAlice Park,Atlas\n"),
        "tsv" | "tab" => b("name\tproject\nAlice Park\tAtlas\n"),
        "json" => b(r#"[{"name":"Alice Park","project":"Atlas"}]"#),
        "jsonl" | "ndjson" => b("{\"name\":\"Alice Park\",\"project\":\"Atlas\"}\n"),
        "yaml" | "yml" => b("- name: Alice Park\n  project: Atlas\n"),
        "xml" => b("<team><member><name>Alice Park</name><project>Atlas</project></member></team>"),
        "toml" => b("[[members]]\nname = \"Alice Park\"\nproject = \"Atlas\"\n"),
        "ttl" | "trig" => b("@prefix ex: <http://example.org/> .\n@prefix foaf: <http://xmlns.com/foaf/0.1/> .\nex:alice a foaf:Person ; foaf:name \"Alice Park\" ; foaf:currentProject ex:atlas .\n"),
        "nt" => b("<http://example.org/alice> <http://www.w3.org/1999/02/22-rdf-syntax-ns#type> <http://xmlns.com/foaf/0.1/Person> .\n<http://example.org/alice> <http://xmlns.com/foaf/0.1/name> \"Alice Park\" .\n"),
        "nq" => b("<http://example.org/alice> <http://www.w3.org/1999/02/22-rdf-syntax-ns#type> <http://xmlns.com/foaf/0.1/Person> <http://example.org/team> .\n<http://example.org/alice> <http://xmlns.com/foaf/0.1/name> \"Alice Park\" <http://example.org/team> .\n"),
        "jsonld" => b(r#"{"@context":{"foaf":"http://xmlns.com/foaf/0.1/"},"@id":"http://example.org/alice","@type":"foaf:Person","foaf:name":"Alice Park"}"#),
        "rdf" | "owl" => b(r#"<?xml version="1.0"?><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#" xmlns:foaf="http://xmlns.com/foaf/0.1/"><foaf:Person rdf:about="http://example.org/alice"><foaf:name>Alice Park</foaf:name></foaf:Person></rdf:RDF>"#),
        "graphml" => b(r#"<?xml version="1.0"?><graphml xmlns="http://graphml.graphdrawing.org/xmlns"><key id="t" for="node" attr.name="type" attr.type="string"/><key id="n" for="node" attr.name="name" attr.type="string"/><graph edgedefault="directed"><node id="a"><data key="t">Person</data><data key="n">Alice Park</data></node></graph></graphml>"#),
        "gexf" => b(r#"<?xml version="1.0"?><gexf version="1.3"><graph><attributes class="node"><attribute id="0" title="type" type="string"/></attributes><nodes><node id="a" label="Alice Park"><attvalues><attvalue for="0" value="Person"/></attvalues></node></nodes></graph></gexf>"#),
        "gml" => b("graph [\n  node [ id 1 label \"Alice Park\" type \"Person\" ]\n]\n"),
        "dot" | "gv" => b("digraph team {\n  a [label=\"Alice Park\", type=Person];\n}\n"),
        "mmd" | "mermaid" => b("graph LR\n  a[\"Alice Park<br/><i>Person</i>\"]\n"),
        "html" | "htm" => b("<html><head><style>p{}</style></head><body><p>Alice Park leads Project Atlas.</p></body></html>"),
        "xhtml" => b(r#"<?xml version="1.0"?><html xmlns="http://www.w3.org/1999/xhtml"><body><p>Alice Park leads Project Atlas.</p></body></html>"#),
        "png" => image(F::Png),
        "jpg" | "jpeg" => image(F::Jpeg),
        "webp" => image(F::WebP),
        "gif" => image(F::Gif),
        "bmp" => image(F::Bmp),
        "tif" | "tiff" => image(F::Tiff),
        "pdf" => fixtures::pdf(&[Some(&["Alice Park leads Project Atlas."])]),
        "docx" => fixtures::docx(para, &[]),
        "pptx" => fixtures::pptx(&[(&["Alice Park leads Project Atlas."], None)]),
        "xlsx" => fixtures::xlsx(&[("Team", &[&["name", "project"], &["Alice Park", "Atlas"]])]),
        "epub" => fixtures::epub("Atlas", &[("One", &["Alice Park leads Project Atlas."])]),
        "hwp" => fixtures::hwp5(para, &[], fixtures::HwpOpts { compressed: true, ..Default::default() }),
        "hwpx" => fixtures::hwpx("Atlas", para, &[]),
        "eml" => fixtures::eml().into_bytes(),
        "odt" => fixtures::odt("Atlas", &[(false, "Alice Park leads Project Atlas.")], &[]),
        "ods" => fixtures::ods("Atlas", &[("Team", &[&["name", "project"], &["Alice Park", "Atlas"]])]),
        "odp" => fixtures::odp("Atlas", &[(&["Alice Park leads Project Atlas."], &[], None)]),
        "rtf" => b("{\\rtf1\\ansi Alice Park leads Project Atlas.\\par}"),
        "doc" => fixtures::doc(&["Alice Park leads Project Atlas."], &[], fixtures::DocOpts::default()),
        "xls" => fixtures::xls(&[("Team", &[&["name", "project"], &["Alice Park", "Atlas"]])]),
        "ppt" => fixtures::ppt(&[(&["Alice Park leads Project Atlas."], None, None)], fixtures::PptOpts::default()),
        "msg" => fixtures::msg(&fixtures::MsgSpec {
            subject: Some("Atlas"),
            from: Some(("Alice Park", "alice@x.io")),
            body: Some("Alice Park leads Project Atlas."),
            ..Default::default()
        }),
        "zip" => fixtures::zip_bytes(&[("notes/atlas.txt", b"Alice Park leads Project Atlas.")]),
        "tar" => fixtures::tar_bytes(&[("notes/atlas.txt", b"Alice Park leads Project Atlas.")]),
        "tgz" | "gz" => fixtures::tar_gz_bytes(&[("notes/atlas.txt", b"Alice Park leads Project Atlas.")]),
        "zst" => zstd::encode_all(&b"Alice Park leads Project Atlas."[..], 3).unwrap(),
        "bz2" => {
            use std::io::Write;
            let mut e = bzip2::write::BzEncoder::new(Vec::new(), bzip2::Compression::default());
            e.write_all(b"Alice Park leads Project Atlas.").unwrap();
            e.finish().unwrap()
        }
        "xz" => {
            let mut out = Vec::new();
            lzma_rs::xz_compress(&mut Cursor::new(&b"Alice Park leads Project Atlas."[..]), &mut out).unwrap();
            out
        }
        "sqlite" | "sqlite3" | "db" => sqlite_sample(),
        "parquet" => parquet_names(),
        "dbf" => survey_gis_fixtures::dbf(
            &[("NAME", b'C', 20, 0), ("PROJECT", b'C', 10, 0)],
            &[(false, vec![b(NAME), b("Atlas")])],
            0x57,
            0x03,
        ),
        "shp" => survey_gis_fixtures::shapefile(1, &[survey_gis_fixtures::Shape::Point(126.978, 37.5665)]).0,
        "sav" | "zsav" => survey_gis_fixtures::sav(
            &[
                survey_gis_fixtures::SavVar { name: "NAME", width: 16, label: None, print: survey_gis_fixtures::A8, missing: vec![] },
                survey_gis_fixtures::SavVar { name: "PROJECT", width: 8, label: None, print: survey_gis_fixtures::A8, missing: vec![] },
            ],
            &[],
            &[],
            &[vec![survey_gis_fixtures::SavVal::S(NAME), survey_gis_fixtures::SavVal::S("Atlas")]],
            ext == "zsav",
        ),
        "dta" => survey_gis_fixtures::dta(
            118,
            &[
                survey_gis_fixtures::DtaVar { name: "name", ty: survey_gis_fixtures::DtaTy::Str(16), format: "%16s", value_label: "", label: "" },
                survey_gis_fixtures::DtaVar { name: "project", ty: survey_gis_fixtures::DtaTy::Str(8), format: "%8s", value_label: "", label: "" },
            ],
            &[],
            &[vec![survey_gis_fixtures::DtaVal::S(NAME), survey_gis_fixtures::DtaVal::S("Atlas")]],
        ),
        "avro" | "arrow" | "feather" | "ipc" | "arrows" => columnar_fixtures::name_project(ext, NAME),
        "py" | "pyi" => b("def lead(project):\n    return assign(project)\n\ndef assign(p):\n    return p\n"),
        "js" | "mjs" | "cjs" | "jsx" => b("function lead(p) { return assign(p); }\nfunction assign(p) { return p; }\n"),
        "ts" | "mts" | "cts" | "tsx" => b("export function lead(p: string): string { return assign(p); }\nfunction assign(p: string) { return p; }\n"),
        "rs" => b("fn lead() { assign(); }\nfn assign() {}\n"),
        "go" => b("package atlas\n\nfunc Lead() { assign() }\nfunc assign() {}\n"),
        "java" => b("class Atlas { void lead() { assign(); } void assign() {} }\n"),
        "c" | "h" => b("#include <stdio.h>\nint assign(int x) { return x; }\nint lead(void) { return assign(1); }\n"),
        "cpp" | "cc" | "cxx" | "hpp" | "hh" => b("#include <string>\nclass Atlas { void lead() { assign(); } void assign() {} };\n"),
        "cs" => b("using System;\nnamespace Atlas { class Runner { void Lead() { Assign(); } void Assign() {} } }\n"),
        "kt" | "kts" => b("package atlas\nclass Runner { fun lead() { assign() } fun assign() {} }\n"),
        "swift" => b("import Foundation\nclass Atlas { func lead() { assign() } func assign() {} }\n"),
        "sql" => b("CREATE TABLE teams (id INT PRIMARY KEY, name TEXT);\nCREATE TABLE projects (id INT PRIMARY KEY, team_id INT REFERENCES teams(id));\n"),
        "ipynb" => b(r#"{"nbformat":4,"metadata":{},"cells":[{"cell_type":"markdown","source":"Alice Park leads Project Atlas."},{"cell_type":"code","source":"def lead():\n    pass\n"}]}"#),
        "ics" | "ical" => b("BEGIN:VCALENDAR\nBEGIN:VEVENT\nSUMMARY:Atlas review\nATTENDEE;CN=Alice Park:mailto:a@x.io\nEND:VEVENT\nEND:VCALENDAR\n"),
        "vcf" | "vcard" => b("BEGIN:VCARD\nVERSION:3.0\nFN:Alice Park\nORG:Atlas\nEND:VCARD\n"),
        "geojson" => b(r#"{"type":"FeatureCollection","features":[{"type":"Feature","properties":{"name":"Atlas HQ"},"geometry":{"type":"Point","coordinates":[127.0,37.5]}}]}"#),
        "gpx" => b(r#"<?xml version="1.0"?><gpx version="1.1"><metadata><name>Atlas ride</name><author><name>Alice Park</name></author></metadata><wpt lat="37.5" lon="127.0"><name>HQ</name></wpt></gpx>"#),
        "kml" => b(r#"<?xml version="1.0"?><kml xmlns="http://www.opengis.net/kml/2.2"><Document><name>Atlas Map</name><Placemark><name>Atlas HQ</name><Point><coordinates>127.0,37.5,0</coordinates></Point></Placemark></Document></kml>"#),
        "mbox" => b("From alice@x.io Mon Dec 14 09:00:00 2026\nFrom: Alice Park <alice@x.io>\nTo: Bob Lee <bob@x.io>\nSubject: Atlas\nDate: Mon, 14 Dec 2026 09:00:00 +0000\n\nHi Bob\n"),
        "rss" => b(r#"<?xml version="1.0"?><rss version="2.0"><channel><title>Atlas</title><item><title>Launch</title><author>alice@x.io (Alice Park)</author></item></channel></rss>"#),
        "atom" => b(r#"<?xml version="1.0"?><feed xmlns="http://www.w3.org/2005/Atom"><title>Atlas</title><entry><title>Launch</title><author><name>Alice Park</name></author></entry></feed>"#),
        "bib" => b("@article{atlas26,\n  title = {Atlas},\n  author = {Park, Alice},\n  journal = {Systems},\n  year = {2026}\n}\n"),
        "vtt" => b("WEBVTT\n\n00:00:01.000 --> 00:00:03.000\n<v Alice Park>We ship Atlas on Friday.</v>\n"),
        "srt" => b("1\n00:00:01,000 --> 00:00:03,000\nAlice Park: We ship Atlas on Friday.\n"),
        "sbv" => b("0:00:01.000,0:00:03.000\nAlice Park: We ship Atlas on Friday.\n"),
        "wav" => audio("wav", &[]),
        "mp3" => audio("mp3", &[]),
        "m4a" => audio("m4a", &["-c:a", "aac"]),
        "ogg" => audio("ogg", &["-c:a", "libopus"]),
        "oga" => audio("oga", &["-c:a", "flac"]),
        "opus" => audio("opus", &[]),
        "flac" => audio("flac", &[]),
        "mp4" | "m4v" => video("mp4", "mpeg4"),
        "mov" => video("mov", "mpeg4"),
        "webm" => video("webm", "libvpx"),
        "mkv" => video("mkv", "mpeg4"),
        "ogv" => video("ogv", "libvpx"),
        other => panic!(".{other} is in INPUT_EXTENSIONS but has no sample in tests/every_extension.rs"),
    }
}

/// Names [`NAME`] wherever a text unit or image mentions it; anything else is `NONE`.
fn engine() -> Arc<OntologyEngine> {
    let engine = Arc::new(OntologyEngine::new(EngineConfig::default()).unwrap());
    let mock = MockModelProvider::new("extmock").with_handler(|req, _| {
        if req.system_prompt.starts_with("GROUNDED_EXTRACT_IMAGE") {
            return Ok("O|o1|1,1,40,10|Alice Park\nE|e1|Person|Alice Park|o1\n".to_string());
        }
        let mut out = String::new();
        for line in req.user_prompt.lines() {
            let Some((n, text)) = line.strip_prefix("[s").and_then(|r| r.split_once("] ")) else {
                continue;
            };
            if text.contains(NAME) {
                out.push_str(&format!("E|e{n}|Person|{NAME}|s{n}\n"));
            }
        }
        Ok(if out.is_empty() {
            "NONE".to_string()
        } else {
            out
        })
    });
    engine.register_provider(Arc::new(mock), true);
    engine
}

fn person_schema() -> OntologySchema {
    serde_yaml::from_str("entity_types:\n  - name: Person\n    properties:\n      name: { type: string, required: true }\n    keys: [name]\n").unwrap()
}

fn names(doc: &Value) -> Vec<String> {
    doc["entities"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|e| e["properties"]["name"].as_str().map(str::to_string))
        .collect()
}

#[tokio::test]
async fn every_supported_extension_extracts() {
    let engine = engine();
    let cfg = PreprocessingConfig::default();
    let mut failures = Vec::new();
    for (ext, mime) in INPUT_EXTENSIONS {
        let data = sample(ext);
        let file = format!("sample.{}", ext.to_ascii_uppercase());
        let ct = content_type_for(Path::new(&file));
        assert_eq!(ct, Some(*mime), "{file}");
        let modality = match preprocess_parts(&data, ct, &cfg) {
            Ok(parts) => parts[0].input.modality,
            Err(e) => {
                failures.push(format!(".{ext}: preprocess: {e}"));
                continue;
            }
        };
        let opts = ExtractionOptions {
            schema_mode: SchemaMode::Strict,
            ontology_schema: Some(person_schema()),
            ..Default::default()
        };
        match engine
            .extract_sync(&data, file.clone(), ct.map(str::to_string), opts)
            .await
        {
            Ok(doc) => {
                let want = matches!(modality, Modality::Text | Modality::Image)
                    && !NO_PERSON.contains(ext);
                if want && !names(&doc).iter().any(|n| n == NAME) {
                    failures.push(format!(".{ext}: no {NAME} in {:?}", names(&doc)));
                }
            }
            Err(e) => failures.push(format!(".{ext}: extract: {e}")),
        }
    }
    assert!(
        failures.is_empty(),
        "{} of {} extensions failed:\n{}",
        failures.len(),
        INPUT_EXTENSIONS.len(),
        failures.join("\n")
    );
}

#[test]
fn ogg_audio_is_accepted() {
    let cfg = PreprocessingConfig::default();
    for (ext, data) in [
        ("ogg", sample("ogg")),
        (
            "ogg",
            audio("ogg", &["-c:a", "vorbis", "-strict", "-2", "-ac", "2"]),
        ),
        ("opus", sample("opus")),
        ("oga", sample("oga")),
    ] {
        let ct = content_type_for(Path::new(&format!("a.{ext}")));
        let parts = preprocess_parts(&data, ct, &cfg).unwrap_or_else(|e| panic!(".{ext}: {e}"));
        assert_eq!(parts[0].input.modality, Modality::Audio, ".{ext}");
        assert_eq!(parts[0].input.detected_mime, "audio/ogg", ".{ext}");
        assert!(
            parts[0].input.duration_ms.unwrap_or(0) > 500,
            ".{ext} decoded to real audio"
        );
    }
    // Ogg with a video stream is video, even with no type claimed.
    let parts = preprocess_parts(&sample("ogv"), None, &cfg).unwrap();
    assert_eq!(
        (
            parts[0].input.modality,
            parts[0].input.detected_mime.as_str()
        ),
        (Modality::Video, "video/ogg")
    );
    // Matroska and WebM are told apart.
    let parts = preprocess_parts(&sample("mkv"), None, &cfg).unwrap();
    assert_eq!(parts[0].input.detected_mime, "video/x-matroska");
}

fn bin(args: &[&str]) -> Value {
    let out = Command::new(env!("CARGO_BIN_EXE_ontology-anything"))
        .args(args)
        .env("NO_COLOR", "1")
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "{args:?}: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    serde_json::from_slice(&out.stdout).unwrap()
}

/// Offline table extraction on `file`: zero model calls and every team member found.
fn offline_team(file: &Path, extra: &[&str], want: &[&str]) {
    let mut args = vec![
        "extract",
        file.to_str().unwrap(),
        "--offline",
        "-s",
        "examples/team.schema.yaml",
        "-m",
        "strict",
    ];
    args.extend_from_slice(extra);
    let doc = bin(&args);
    assert_eq!(doc["meta"]["ai_calls"], 0, "{}", file.display());
    let got = names(&doc);
    for w in want {
        assert!(
            got.iter().any(|n| n == w),
            "{}: {w} missing from {got:?}",
            file.display()
        );
    }
}

fn encode_utf16(s: &str, le: bool) -> Vec<u8> {
    let mut out = if le {
        vec![0xFF, 0xFE]
    } else {
        vec![0xFE, 0xFF]
    };
    for u in s.encode_utf16() {
        out.extend_from_slice(&if le { u.to_le_bytes() } else { u.to_be_bytes() });
    }
    out
}

#[test]
fn legacy_encodings_and_bom_parse_offline() {
    let dir = tempfile::tempdir().unwrap();
    let team = std::fs::read_to_string(TEAM).unwrap();
    let korean = "person,role,project,language,organization\n솔나루,디자이너,리뷰 콘솔,TypeScript,개발자 경험\n박민수,엔지니어,온톨로지 엔진,Rust,코어 플랫폼\n";
    let (cp949, _, bad) = encoding_rs::EUC_KR.encode(korean);
    assert!(!bad);
    let rows: Vec<Value> = {
        let mut lines = team.lines();
        let head: Vec<&str> = lines.next().unwrap().split(',').collect();
        lines
            .map(|l| {
                head.iter()
                    .zip(l.split(','))
                    .map(|(k, v)| (k.to_string(), Value::from(v)))
                    .collect::<serde_json::Map<_, _>>()
                    .into()
            })
            .collect()
    };
    let json = serde_json::to_string(&rows).unwrap();
    let english = ["Alex Chen", "Naru Sol", "Core Platform Team"];
    let hangul = ["솔나루", "박민수", "코어 플랫폼"];
    let cases: Vec<(&str, Vec<u8>, &[&str])> = vec![
        ("cp949.csv", cp949.into_owned(), &hangul),
        ("utf16le.csv", encode_utf16(korean, true), &hangul),
        ("utf16be.txt", encode_utf16(&team, false), &english),
        (
            "bom.csv",
            [&[0xEF, 0xBB, 0xBF][..], team.as_bytes()].concat(),
            &english,
        ),
        (
            "bom.json",
            [&[0xEF, 0xBB, 0xBF][..], json.as_bytes()].concat(),
            &english,
        ),
        (
            "latin1.tsv",
            encoding_rs::WINDOWS_1252
                .encode(&team.replace(',', "\t").replace("Naru Sol", "Renée Café"))
                .0
                .into_owned(),
            &["Renée Café", "Alex Chen"],
        ),
    ];
    for (name, data, want) in cases {
        let path = dir.path().join(name);
        std::fs::write(&path, data).unwrap();
        offline_team(&path, &[], want);
    }
    // A charset in the content type wins over guessing.
    let path = dir.path().join("labelled");
    std::fs::write(&path, encoding_rs::EUC_KR.encode(korean).0).unwrap();
    offline_team(
        &path,
        &["--content-type", "text/csv; charset=euc-kr"],
        &hangul,
    );
}

#[test]
fn html_reads_as_text_and_tables_run_offline() {
    let cfg = PreprocessingConfig::default();
    let page = b"<!DOCTYPE html><html><head><title>Team</title><style>.x{color:red}</style><script>track()</script></head>\
        <body><h1>Atlas</h1><p>Alice Park leads <b>Project Atlas</b> &amp; more.</p></body></html>";
    for ct in ["text/html", "application/xhtml+xml"] {
        let parts = preprocess_parts(page, Some(ct), &cfg).unwrap();
        let text = parts[0].input.chunks[0].text.as_deref().unwrap();
        assert_eq!(
            text, "# Atlas\n\nAlice Park leads Project Atlas & more.",
            "{ct}"
        );
        assert_eq!(parts[0].input.detected_mime, ct);
    }

    let team = std::fs::read_to_string(TEAM).unwrap();
    let mut html =
        String::from("<html><head><title>Team</title><style>td{}</style></head><body><table>");
    for (i, line) in team.lines().enumerate() {
        let tag = if i == 0 { "th" } else { "td" };
        html.push_str("<tr>");
        for c in line.split(',') {
            html.push_str(&format!("<{tag}>{c}</{tag}>"));
        }
        html.push_str("</tr>\n");
    }
    html.push_str("</table></body></html>");
    let dir = tempfile::tempdir().unwrap();
    for name in ["team.html", "team.HTM", "team.xhtml"] {
        let path = dir.path().join(name);
        std::fs::write(&path, &html).unwrap();
        offline_team(
            &path,
            &[],
            &["Alex Chen", "Naru Sol", "Developer Experience"],
        );
    }
}
