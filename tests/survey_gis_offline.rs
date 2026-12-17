//! dBase, Shapefile, SPSS and Stata files read offline, without a model and without an
//! API key. Fixtures are built in the test from the published file layouts
//! (`survey_gis_fixtures`); every expected value is a literal written into a fixture.
#![cfg(feature = "documents")]

mod survey_gis_fixtures;

use std::process::Command;
use std::sync::Arc;

use serde_json::Value;

use fx::{DtaVal as D, SavVal as S};
use ontology_engine::api::OntologyEngine;
use ontology_engine::config::EngineConfig;
use ontology_engine::provider::offline::OfflineProvider;
use ontology_engine::schema::{ExtractionOptions, OntologySchema, OutputFormat, SchemaMode};
use survey_gis_fixtures as fx;

fn offline() -> Arc<OntologyEngine> {
    std::env::remove_var("OPENROUTER_API_KEY");
    let engine = Arc::new(OntologyEngine::new(EngineConfig::default()).unwrap());
    engine.register_provider(Arc::new(OfflineProvider), true);
    engine
}

async fn run(data: &[u8], name: &str, ct: Option<&str>) -> Value {
    run_with(data, name, ct, ExtractionOptions::default()).await
}

async fn run_with(data: &[u8], name: &str, ct: Option<&str>, opts: ExtractionOptions) -> Value {
    let doc = offline()
        .extract_sync(data, name.to_string(), ct.map(str::to_string), opts)
        .await
        .unwrap_or_else(|e| panic!("{name}: {e}"));
    assert_eq!(doc["meta"]["ai_calls"], 0, "{name}: {}", doc["meta"]);
    doc
}

async fn run_files(files: Vec<(&str, Vec<u8>)>, name: &str) -> Value {
    let files = files
        .into_iter()
        .map(|(n, d)| (n.to_string(), bytes::Bytes::from(d)))
        .collect();
    let bytes = offline()
        .extract_files_json(files, name.to_string(), ExtractionOptions::default(), None)
        .await
        .unwrap_or_else(|e| panic!("{name}: {e}"));
    serde_json::from_slice(&bytes).unwrap()
}

fn entities(doc: &Value) -> &[Value] {
    doc["entities"]
        .as_array()
        .map(Vec::as_slice)
        .unwrap_or_default()
}

fn by_name<'a>(doc: &'a Value, name: &str) -> &'a Value {
    entities(doc)
        .iter()
        .find(|e| e["properties"]["name"] == name)
        .unwrap_or_else(|| panic!("no entity {name} in {}", doc["entities"]))
}

fn warnings(doc: &Value) -> String {
    doc["meta"]["warnings"].to_string()
}

fn prop<'a>(doc: &'a Value, ty: &str, prop: &str) -> &'a Value {
    let t = doc["schema"]["entity_types"]
        .as_array()
        .unwrap()
        .iter()
        .find(|t| t["name"] == ty)
        .unwrap_or_else(|| panic!("no type {ty} in {}", doc["schema"]));
    &t["properties"][prop]
}

fn cli(args: &[&str]) -> (bool, String, String) {
    let out = Command::new(env!("CARGO_BIN_EXE_ontology-anything"))
        .args(args)
        .env_remove("OPENROUTER_API_KEY")
        .env_remove("OPENAI_API_KEY")
        .env_remove("ANTHROPIC_API_KEY")
        .output()
        .unwrap();
    (
        out.status.success(),
        String::from_utf8_lossy(&out.stdout).into_owned(),
        String::from_utf8_lossy(&out.stderr).into_owned(),
    )
}

// ---------------------------------------------------------------------------------------
// Fixtures
// ---------------------------------------------------------------------------------------

const CITY_FIELDS: [fx::Field<'static>; 5] = [
    ("NAME", b'C', 20, 0),
    ("POP", b'N', 10, 0),
    ("AREA", b'N', 8, 2),
    ("FOUNDED", b'D', 8, 0),
    ("CAPITAL", b'L', 1, 0),
];

/// Seoul (record 1), a deleted record 2, Busan (record 3, no founding date), Incheon.
fn cities_dbf() -> Vec<u8> {
    let rows = vec![
        (
            false,
            vec![
                fx::t("Seoul"),
                fx::t("9411000"),
                fx::t("605.21"),
                fx::t("19460815"),
                fx::t("T"),
            ],
        ),
        (
            true,
            vec![
                fx::t("Gone"),
                fx::t("1"),
                fx::t("1.00"),
                fx::t("20000101"),
                fx::t("F"),
            ],
        ),
        (
            false,
            vec![
                fx::t("Busan"),
                fx::t("3349000"),
                fx::t("770.04"),
                fx::t("        "),
                fx::t("F"),
            ],
        ),
        (
            false,
            vec![
                fx::t("Incheon"),
                fx::t("2997000"),
                fx::t("1066.50"),
                fx::t("19810701"),
                fx::t("F"),
            ],
        ),
    ];
    fx::dbf(&CITY_FIELDS, &rows, 0x00, 0x03)
}

/// A point layer: Seoul (126.978, 37.5665) and Busan (129.0756, 35.1796).
fn point_layer() -> (Vec<u8>, Vec<u8>, Vec<u8>) {
    let (shp, shx) = fx::shapefile(
        1,
        &[
            fx::Shape::Point(126.978, 37.5665),
            fx::Shape::Point(129.0756, 35.1796),
        ],
    );
    let dbf = fx::dbf(
        &[("NAME", b'C', 16, 0), ("CODE", b'N', 4, 0)],
        &[
            (false, vec![fx::t("Seoul"), fx::t("11")]),
            (false, vec![fx::t("Busan"), fx::t("26")]),
        ],
        0x57,
        0x03,
    );
    (shp, shx, dbf)
}

fn survey_vars() -> Vec<fx::SavVar<'static>> {
    vec![
        fx::SavVar {
            name: "ID",
            width: 0,
            label: Some("Respondent id"),
            print: fx::F8_0,
            missing: vec![],
        },
        fx::SavVar {
            name: "Q1",
            width: 0,
            label: Some("Gender"),
            print: fx::F8_0,
            missing: vec![9.0],
        },
        fx::SavVar {
            name: "CITY",
            width: 12,
            label: Some("City of residence"),
            print: fx::A8,
            missing: vec![],
        },
        fx::SavVar {
            name: "BORN",
            width: 0,
            label: Some("Date of birth"),
            print: fx::DATE11,
            missing: vec![],
        },
        fx::SavVar {
            name: "INCOME",
            width: 0,
            label: None,
            print: fx::F8_2,
            missing: vec![],
        },
    ]
}

/// 13_092_134_400 seconds after 1582-10-14 is 1997-08-28; 1 = Male, 2 = Female and the
/// user-missing 9 = Refused.
fn survey_cases() -> Vec<Vec<S<'static>>> {
    vec![
        vec![
            S::N(1.0),
            S::N(1.0),
            S::S("Seoul"),
            S::N(13_092_134_400.0),
            S::N(4200.5),
        ],
        vec![
            S::N(2.0),
            S::N(2.0),
            S::S("Busan Metro"),
            S::Sysmis,
            S::N(3100.0),
        ],
        vec![
            S::N(3.0),
            S::N(1.0),
            S::S("Daegu"),
            S::N(13_092_134_400.0),
            S::N(5150.25),
        ],
        vec![S::N(4.0), S::N(9.0), S::S(""), S::Sysmis, S::Sysmis],
    ]
}

fn survey_sav(compressed: bool) -> Vec<u8> {
    let labels = vec![(
        vec![1],
        vec![(1.0, "Male"), (2.0, "Female"), (9.0, "Refused")],
    )];
    fx::sav(&survey_vars(), &labels, &[], &survey_cases(), compressed)
}

fn panel_vars() -> Vec<fx::DtaVar<'static>> {
    vec![
        fx::DtaVar {
            name: "pid",
            ty: fx::DtaTy::Long,
            format: "%12.0g",
            value_label: "",
            label: "Person id",
        },
        fx::DtaVar {
            name: "sex",
            ty: fx::DtaTy::Byte,
            format: "%8.0g",
            value_label: "sexlbl",
            label: "Sex of person",
        },
        fx::DtaVar {
            name: "visit",
            ty: fx::DtaTy::Long,
            format: "%td",
            value_label: "",
            label: "Visit date",
        },
        fx::DtaVar {
            name: "seen",
            ty: fx::DtaTy::Double,
            format: "%tc",
            value_label: "",
            label: "Seen at",
        },
        fx::DtaVar {
            name: "town",
            ty: fx::DtaTy::Str(10),
            format: "%10s",
            value_label: "",
            label: "Town",
        },
        fx::DtaVar {
            name: "score",
            ty: fx::DtaTy::Float,
            format: "%9.0g",
            value_label: "",
            label: "Test score",
        },
    ]
}

/// Day 23131 after 1960-01-01 is 2023-05-01; 1_998_557_400_000 ms is 2023-05-01 10:50.
fn panel_rows() -> Vec<Vec<D<'static>>> {
    vec![
        vec![
            D::I(1),
            D::I(1),
            D::I(23131),
            D::F(1_998_557_400_000.0),
            D::S("Daegu"),
            D::F(81.5),
        ],
        vec![
            D::I(2),
            D::I(2),
            D::Missing(1),
            D::Missing(0),
            D::S("Ulsan"),
            D::Missing(3),
        ],
        vec![
            D::I(3),
            D::I(1),
            D::I(23132),
            D::F(1_998_557_400_000.0),
            D::S("Jeonju"),
            D::F(77.0),
        ],
    ]
}

fn panel_dta(format: u16) -> Vec<u8> {
    fx::dta(
        format,
        &panel_vars(),
        &[("sexlbl", vec![(1, "Male"), (2, "Female")])],
        &panel_rows(),
    )
}

// ---------------------------------------------------------------------------------------
// dBase
// ---------------------------------------------------------------------------------------

#[tokio::test]
async fn dbf_rows_become_entities_with_iso_dates_and_numbers() {
    let doc = run(&cities_dbf(), "cities.dbf", Some("application/x-dbf")).await;
    assert_eq!(
        entities(&doc).len(),
        3,
        "deleted record left out: {}",
        doc["entities"]
    );
    let seoul = by_name(&doc, "Seoul");
    assert_eq!(seoul["properties"]["pop"], 9_411_000);
    assert_eq!(seoul["properties"]["area"], 605.21);
    assert_eq!(seoul["properties"]["founded"], "1946-08-15");
    assert_eq!(seoul["properties"]["capital"], true);
    let busan = by_name(&doc, "Busan");
    assert!(
        busan["properties"].get("founded").is_none(),
        "blank date is null"
    );
    assert_eq!(by_name(&doc, "Incheon")["properties"]["area"], 1066.5);
    // Provenance: file, record number (the deleted record 2 keeps Busan at 3), field.
    let p = &busan["provenance"][0];
    assert_eq!(p["file"], "cities.dbf");
    assert_eq!(p["line"], 3);
    assert_eq!(p["pointer"], "/NAME");
    assert_eq!(p["evidence"], "Busan");
    assert_eq!(by_name(&doc, "Incheon")["provenance"][0]["line"], 4);
    let ty = entities(&doc)[0]["type"].as_str().unwrap().to_string();
    assert_eq!(prop(&doc, &ty, "pop")["type"], "integer");
    assert_eq!(prop(&doc, &ty, "area")["type"], "number");
    assert_eq!(prop(&doc, &ty, "founded")["type"], "date");
    assert_eq!(prop(&doc, &ty, "capital")["type"], "boolean");
    assert_eq!(doc["meta"]["partial"], Value::Null, "{}", doc["meta"]);
}

#[tokio::test]
async fn dbf_is_known_by_its_header_without_a_name_or_type() {
    let doc = run(&cities_dbf(), "", None).await;
    assert_eq!(entities(&doc).len(), 3);
    by_name(&doc, "Seoul");
}

#[test]
fn dbf_reads_offline_from_the_cli_without_a_schema() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("cities.dbf");
    std::fs::write(&path, cities_dbf()).unwrap();
    let (ok, out, err) = cli(&["extract", path.to_str().unwrap(), "--offline"]);
    assert!(ok, "{err}");
    let doc: Value = serde_json::from_str(&out).unwrap();
    assert_eq!(entities(&doc).len(), 3);
    assert_eq!(
        by_name(&doc, "Seoul")["properties"]["founded"],
        "1946-08-15"
    );
}

#[tokio::test]
async fn dbf_decodes_with_the_language_driver_and_the_cpg_file() {
    let euc = euc_kr("서울특별시");
    let fields = [("NAME", b'C', 20, 0), ("POP", b'N', 10, 0)];
    let rows = vec![
        (false, vec![euc.clone(), fx::t("9411000")]),
        (false, vec![euc_kr("부산광역시"), fx::t("3349000")]),
    ];
    // Language driver 0x79 names code page 949.
    let doc = run(&fx::dbf(&fields, &rows, 0x79, 0x03), "kor.dbf", None).await;
    assert_eq!(by_name(&doc, "서울특별시")["properties"]["pop"], 9_411_000);
    // No language driver: the .cpg beside it names the code page.
    let table = fx::dbf(&fields, &rows, 0x00, 0x03);
    let zip = fx::zip(&[("kor.dbf", &table), ("kor.cpg", b"CP949")]);
    let doc = run(&zip, "kor.zip", None).await;
    let seoul = by_name(&doc, "서울특별시");
    assert_eq!(seoul["provenance"][0]["file"], "kor.dbf");
}

fn euc_kr(s: &str) -> Vec<u8> {
    let (b, _, _) = ontology_engine::oa_charset::encoding_rs::EUC_KR.encode(s);
    b.into_owned()
}

#[tokio::test]
async fn dbf_memo_fields_read_from_the_dbt_or_warn_without_it() {
    let fields = [("NAME", b'C', 10, 0), ("NOTE", b'M', 10, 0)];
    let rows = vec![(false, vec![fx::t("Seoul"), fx::t("         1")])];
    let table = fx::dbf(&fields, &rows, 0x00, 0x83);
    let doc = run(&table, "notes.dbf", None).await;
    assert!(
        warnings(&doc).contains("memo field NOTE not read"),
        "{}",
        warnings(&doc)
    );
    // dBase III memo: 512-byte blocks, block 1 holds the text up to 0x1A.
    let mut dbt = vec![0u8; 512];
    dbt[0] = 2;
    dbt.extend_from_slice(b"Capital since 1394\x1a\x1a");
    let zip = fx::zip(&[("notes.dbf", &table), ("notes.dbt", &dbt)]);
    let doc = run(&zip, "notes.zip", None).await;
    assert_eq!(
        by_name(&doc, "Seoul")["properties"]["note"],
        "Capital since 1394"
    );
}

#[tokio::test]
async fn dbf_over_http_with_its_mime_type() {
    use axum::body::Body;
    use axum::http::{Request, StatusCode};
    use http_body_util::BodyExt;
    use tower::ServiceExt;
    let app = ontology_engine::api::http::router(offline());
    for (name, ct) in [
        ("upload.bin", "application/x-dbf"),
        ("cities.dbf", "application/octet-stream"),
    ] {
        let b = "B0UNDARY";
        let mut body = format!(
            "--{b}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"{name}\"\r\nContent-Type: {ct}\r\n\r\n"
        )
        .into_bytes();
        body.extend_from_slice(&cities_dbf());
        body.extend_from_slice(format!("\r\n--{b}--\r\n").as_bytes());
        let req = Request::builder()
            .method("POST")
            .uri("/v1/ontology/extract")
            .header("content-type", format!("multipart/form-data; boundary={b}"))
            .body(Body::from(body))
            .unwrap();
        let resp = app.clone().oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK, "{name} {ct}");
        let doc: Value =
            serde_json::from_slice(&resp.into_body().collect().await.unwrap().to_bytes()).unwrap();
        assert_eq!(entities(&doc).len(), 3, "{name} {ct}: {doc}");
    }
}

#[tokio::test]
async fn spss_over_grpc_with_its_mime_type() {
    use ontology_engine::api::grpc::pb::ontology_service_client::OntologyServiceClient;
    use ontology_engine::api::grpc::pb::ExtractOntologyRequest;
    use ontology_engine::api::grpc::GrpcOntologyService;
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let incoming = tokio_stream::wrappers::TcpListenerStream::new(listener);
    let svc = GrpcOntologyService::new(offline()).into_server();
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
    let resp = client
        .extract_ontology(ExtractOntologyRequest {
            encoding: String::new(),
            data: survey_sav(true),
            filename: "survey.bin".to_string(),
            content_type: "application/x-spss-sav".to_string(),
            options_json: "{}".to_string(),
        })
        .await
        .unwrap()
        .into_inner();
    let doc: Value = serde_json::from_str(&resp.result_json).unwrap();
    assert_eq!(
        entities(&doc)
            .iter()
            .filter(|e| e["properties"].get("id").is_some())
            .count(),
        4,
        "{doc}"
    );
    server.abort();
}

#[tokio::test]
async fn dbf_facts_cite_file_record_and_field_in_every_output_format() {
    for format in OutputFormat::ALL {
        let opts = ExtractionOptions {
            output_format: format,
            ..ExtractionOptions::default()
        };
        let doc = run_with(&cities_dbf(), "cities.dbf", None, opts).await;
        let text = doc.to_string();
        assert!(
            text.contains("cities.dbf"),
            "{}: no file in {text}",
            format.as_str()
        );
        assert!(
            text.contains("line 3") || text.contains("\"line\":3"),
            "{}: no record 3 in {text}",
            format.as_str()
        );
        assert!(
            text.contains("/NAME"),
            "{}: no field in {text}",
            format.as_str()
        );
    }
}

// ---------------------------------------------------------------------------------------
// Shapefile
// ---------------------------------------------------------------------------------------

#[tokio::test]
async fn shapefile_zip_reads_one_entity_per_shape_with_its_attributes() {
    let (shp, shx, dbf) = point_layer();
    let zip = fx::zip(&[
        ("cities.shp", &shp),
        ("cities.shx", &shx),
        ("cities.dbf", &dbf),
        ("cities.prj", fx::WGS84_PRJ.as_bytes()),
    ]);
    let doc = run(&zip, "cities.zip", None).await;
    assert_eq!(entities(&doc).len(), 2, "{}", doc["entities"]);
    let seoul = by_name(&doc, "Seoul");
    assert_eq!(seoul["properties"]["geometry_type"], "Point");
    assert_eq!(seoul["properties"]["lon"], 126.978);
    assert_eq!(seoul["properties"]["lat"], 37.5665);
    assert_eq!(seoul["properties"]["code"], 11);
    let busan = by_name(&doc, "Busan");
    assert_eq!(busan["properties"]["lon"], 129.0756);
    assert_eq!(busan["provenance"][0]["file"], "cities.shp");
    assert_eq!(busan["provenance"][0]["line"], 2);
    assert!(
        warnings(&doc).contains("GCS_WGS_1984"),
        "{}",
        warnings(&doc)
    );
    assert!(!warnings(&doc).contains("no .dbf"), "{}", warnings(&doc));
    // `geometry_type` is a property, not an entity type of its own.
    assert!(entities(&doc).iter().all(|e| e["type"] != "GeometryType"));
}

#[tokio::test]
async fn shapefile_without_its_dbf_or_shx_keeps_the_shapes_and_warns() {
    let (shp, _, _) = point_layer();
    let zip = fx::zip(&[("cities.shp", &shp)]);
    let doc = run(&zip, "cities.zip", None).await;
    assert_eq!(entities(&doc).len(), 2, "{}", doc["entities"]);
    let w = warnings(&doc);
    assert!(w.contains("no .dbf attribute table"), "{w}");
    assert!(w.contains("no .shx index"), "{w}");
    let lons: Vec<&Value> = entities(&doc)
        .iter()
        .map(|e| &e["properties"]["lon"])
        .collect();
    assert!(lons.contains(&&Value::from(126.978)), "{lons:?}");
}

#[tokio::test]
async fn shapefile_polygons_and_lines_carry_bbox_and_vertex_count() {
    let square = vec![
        (127.0, 37.0),
        (127.0, 38.0),
        (128.0, 38.0),
        (128.0, 37.0),
        (127.0, 37.0),
    ];
    let island = vec![(130.0, 36.0), (130.0, 36.5), (130.5, 36.5), (130.0, 36.0)];
    let (shp, shx) = fx::shapefile(
        5,
        &[
            fx::Shape::Polygon(vec![square.clone()]),
            fx::Shape::Polygon(vec![square, island]),
        ],
    );
    let dbf = fx::dbf(
        &[("REGION", b'C', 10, 0)],
        &[(false, vec![fx::t("North")]), (false, vec![fx::t("East")])],
        0,
        0x03,
    );
    let doc = run_files(
        vec![
            ("regions.shp", shp),
            ("regions.shx", shx),
            ("regions.dbf", dbf),
        ],
        "regions",
    )
    .await;
    let north = by_name(&doc, "North");
    assert_eq!(north["properties"]["geometry_type"], "Polygon");
    assert_eq!(north["properties"]["bbox"], "[127,37,128,38]");
    assert_eq!(north["properties"]["vertices"], 5);
    let east = by_name(&doc, "East");
    assert_eq!(east["properties"]["geometry_type"], "MultiPolygon");
    assert_eq!(east["properties"]["vertices"], 9);
    let (shp, shx) = fx::shapefile(
        3,
        &[fx::Shape::PolyLine(vec![vec![
            (126.9, 37.5),
            (127.1, 37.6),
            (127.2, 37.4),
        ]])],
    );
    let doc = run_files(vec![("roads.shp", shp), ("roads.shx", shx)], "roads").await;
    let road = &entities(&doc)[0];
    assert_eq!(road["properties"]["geometry_type"], "LineString");
    assert_eq!(road["properties"]["bbox"], "[126.9,37.4,127.2,37.6]");
    assert_eq!(road["properties"]["vertices"], 3);
}

#[test]
fn shapefile_folder_and_single_shp_read_the_layer_from_the_cli() {
    let dir = tempfile::tempdir().unwrap();
    let (shp, shx, dbf) = point_layer();
    let layer = dir.path().join("gis");
    std::fs::create_dir(&layer).unwrap();
    std::fs::write(layer.join("cities.shp"), &shp).unwrap();
    std::fs::write(layer.join("cities.shx"), &shx).unwrap();
    std::fs::write(layer.join("cities.dbf"), &dbf).unwrap();
    std::fs::write(layer.join("cities.prj"), fx::WGS84_PRJ).unwrap();
    std::fs::write(layer.join("towns.csv"), "town,code\nJeonju,45\nMokpo,46\n").unwrap();

    // A single .shp reads the sidecars beside it.
    let (ok, out, err) = cli(&[
        "extract",
        layer.join("cities.shp").to_str().unwrap(),
        "--offline",
    ]);
    assert!(ok, "{err}");
    let doc: Value = serde_json::from_str(&out).unwrap();
    assert_eq!(by_name(&doc, "Seoul")["properties"]["lat"], 37.5665);
    assert!(!warnings(&doc).contains("no .dbf"), "{}", warnings(&doc));

    // A folder: the layer is one input, one line, the CSV another.
    let (ok, out, err) = cli(&["extract", layer.to_str().unwrap(), "--offline"]);
    assert!(ok, "{err}");
    let lines: Vec<Value> = out
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    let shp_line = lines
        .iter()
        .find(|l| l["file"] == "cities.shp")
        .expect("cities.shp line");
    assert_eq!(entities(&shp_line["ontology"]).len(), 2);
    assert_eq!(
        by_name(&shp_line["ontology"], "Busan")["properties"]["code"],
        26
    );
    assert!(lines
        .iter()
        .all(|l| l["file"] != "cities.dbf" && l["file"] != "cities.shx"));

    // A folder merged into one graph.
    let (ok, out, err) = cli(&["extract", layer.to_str().unwrap(), "--offline", "--merge"]);
    assert!(ok, "{err}");
    let doc: Value = serde_json::from_str(&out).unwrap();
    assert_eq!(
        by_name(&doc, "Seoul")["properties"]["geometry_type"],
        "Point"
    );
    by_name(&doc, "Jeonju");
}

// ---------------------------------------------------------------------------------------
// SPSS
// ---------------------------------------------------------------------------------------

#[tokio::test]
async fn spss_variable_and_value_labels_become_description_and_enum_values() {
    for compressed in [true, false] {
        let doc = run(&survey_sav(compressed), "survey.sav", None).await;
        let ty = entities(&doc)
            .iter()
            .find(|e| e["properties"].get("id").is_some())
            .unwrap()["type"]
            .as_str()
            .unwrap()
            .to_string();
        let q1 = prop(&doc, &ty, "q1");
        assert_eq!(q1["description"], "Gender", "{}", doc["schema"]);
        assert_eq!(q1["enum_values"], serde_json::json!(["Male", "Female"]));
        assert_eq!(prop(&doc, &ty, "city")["description"], "City of residence");
        assert_eq!(prop(&doc, &ty, "born")["type"], "date");
        let rows: Vec<&Value> = entities(&doc)
            .iter()
            .filter(|e| e["type"] == ty.as_str())
            .collect();
        assert_eq!(
            rows.len(),
            4,
            "compressed {compressed}: {}",
            doc["entities"]
        );
        let first = rows.iter().find(|e| e["properties"]["id"] == 1).unwrap();
        assert_eq!(first["properties"]["q1"], "Male");
        assert_eq!(first["properties"]["born"], "1997-08-28");
        assert_eq!(first["properties"]["income"], 4200.5);
        assert_eq!(first["properties"]["city"], "Seoul");
        let second = rows.iter().find(|e| e["properties"]["id"] == 2).unwrap();
        assert_eq!(second["properties"]["q1"], "Female");
        assert_eq!(second["properties"]["city"], "Busan Metro");
        assert!(
            second["properties"].get("born").is_none(),
            "system-missing is null"
        );
        // The user-missing 9 (Refused) is null, not a label.
        let fourth = rows.iter().find(|e| e["properties"]["id"] == 4).unwrap();
        assert!(fourth["properties"].get("q1").is_none(), "{}", fourth);
        // A coded cell's label is its value; its evidence keeps the code as written.
        let male = entities(&doc)
            .iter()
            .find(|e| e["properties"]["name"] == "Male" && e["type"] != ty.as_str())
            .expect("Male, a value of the coded column");
        assert_eq!(male["provenance"][0]["evidence"], "1");
        assert_eq!(male["provenance"][0]["pointer"], "/Q1");
        assert_eq!(male["provenance"][0]["file"], "survey.sav");
    }
}

#[tokio::test]
async fn spss_long_names_and_zsav_cases_read_the_same() {
    let labels = vec![(
        vec![1],
        vec![(1.0, "Male"), (2.0, "Female"), (9.0, "Refused")],
    )];
    let named = fx::sav(
        &survey_vars(),
        &labels,
        &[("Q1", "gender_q1")],
        &survey_cases(),
        true,
    );
    let doc = run(&named, "named.sav", None).await;
    let ty = entities(&doc)[0]["type"].as_str().unwrap().to_string();
    let found = doc["schema"]["entity_types"]
        .as_array()
        .unwrap()
        .iter()
        .any(|t| t["properties"]["gender_q1"]["description"] == "Gender");
    assert!(found, "{} {}", ty, doc["schema"]);

    // .zsav: the same cases, bytecode inside zlib blocks.
    let plain = survey_sav(true);
    let dict_end = find(&plain, &999i32.to_le_bytes()) + 8;
    let mut z = plain[..dict_end].to_vec();
    z[..4].copy_from_slice(b"$FL3");
    z[72..76].copy_from_slice(&2i32.to_le_bytes());
    let block = {
        use std::io::Write;
        let mut e = flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::default());
        e.write_all(&plain[dict_end..]).unwrap();
        e.finish().unwrap()
    };
    let zheader = z.len() as i64;
    let ztrailer = zheader + 24 + block.len() as i64;
    z.extend_from_slice(&zheader.to_le_bytes());
    z.extend_from_slice(&ztrailer.to_le_bytes());
    z.extend_from_slice(&48i64.to_le_bytes());
    z.extend_from_slice(&block);
    z.extend_from_slice(&(-100i64).to_le_bytes());
    z.extend_from_slice(&0i64.to_le_bytes());
    z.extend_from_slice(&0x3FF000i32.to_le_bytes());
    z.extend_from_slice(&1i32.to_le_bytes());
    z.extend_from_slice(&[0u8; 24]);
    let doc = run(&z, "survey.zsav", None).await;
    let males = entities(&doc)
        .iter()
        .filter(|e| e["properties"]["q1"] == "Male")
        .count();
    assert_eq!(males, 2, "{}", doc["entities"]);
}

fn find(hay: &[u8], needle: &[u8]) -> usize {
    // The dictionary's end: record type 999 followed by its filler (0).
    (0..hay.len() - 8)
        .find(|&i| &hay[i..i + 4] == needle && hay[i + 4..i + 8] == [0; 4] && i > 176)
        .unwrap()
}

#[tokio::test]
async fn spss_schema_headers_match_by_variable_label() {
    let schema: OntologySchema = serde_yaml::from_str(
        "entity_types:\n  - name: Respondent\n    properties:\n      name: { type: string }\n      respondent_id: { type: integer }\n      gender: { type: string }\n      city_of_residence: { type: string }\n    keys: [respondent_id]\n",
    )
    .unwrap();
    let opts = ExtractionOptions {
        ontology_schema: Some(schema),
        schema_mode: SchemaMode::Hybrid,
        ..ExtractionOptions::default()
    };
    let doc = run_with(&survey_sav(true), "survey.sav", None, opts).await;
    let rows: Vec<&Value> = entities(&doc)
        .iter()
        .filter(|e| e["type"] == "Respondent")
        .collect();
    assert!(!rows.is_empty(), "{}", doc);
    let first = rows
        .iter()
        .find(|e| e["properties"]["respondent_id"] == 1)
        .unwrap_or_else(|| panic!("{}", doc["entities"]));
    assert_eq!(first["properties"]["gender"], "Male", "{first}");
    assert_eq!(first["properties"]["city_of_residence"], "Seoul", "{first}");
}

// ---------------------------------------------------------------------------------------
// Stata
// ---------------------------------------------------------------------------------------

#[tokio::test]
async fn stata_labels_dates_and_missing_values_in_every_format() {
    for format in [114u16, 115, 117, 118, 119] {
        let doc = run(&panel_dta(format), "panel.dta", None).await;
        let daegu = by_name(&doc, "Daegu");
        let ty = daegu["type"].as_str().unwrap().to_string();
        assert_eq!(
            prop(&doc, &ty, "sex")["description"],
            "Sex of person",
            "{format}"
        );
        assert_eq!(
            prop(&doc, &ty, "sex")["enum_values"],
            serde_json::json!(["Male", "Female"]),
            "{format}"
        );
        assert_eq!(prop(&doc, &ty, "visit")["description"], "Visit date");
        assert_eq!(daegu["properties"]["sex"], "Male", "{format}");
        assert_eq!(daegu["properties"]["visit"], "2023-05-01", "{format}");
        assert_eq!(
            daegu["properties"]["seen"], "2023-05-01T10:50:00",
            "{format}"
        );
        assert_eq!(daegu["properties"]["score"], 81.5, "{format}");
        assert_eq!(daegu["provenance"][0]["file"], "panel.dta");
        assert_eq!(daegu["provenance"][0]["line"], 1);
        let ulsan = by_name(&doc, "Ulsan");
        assert_eq!(ulsan["properties"]["sex"], "Female", "{format}");
        for missing in ["visit", "seen", "score"] {
            assert!(
                ulsan["properties"].get(missing).is_none(),
                "{format}: .{missing} is null: {ulsan}"
            );
        }
        let jeonju = by_name(&doc, "Jeonju");
        assert_eq!(jeonju["properties"]["visit"], "2023-05-02", "{format}");
        assert_eq!(jeonju["provenance"][0]["line"], 3);
    }
}

#[test]
fn stata_and_spss_are_named_in_the_offline_message_and_need_no_schema() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("panel.dta");
    std::fs::write(&path, panel_dta(118)).unwrap();
    assert!(ontology_engine::cli::reads_without_model(&path));
    let sav = dir.path().join("survey.sav");
    std::fs::write(&sav, survey_sav(true)).unwrap();
    assert!(ontology_engine::cli::reads_without_model(&sav));
    let prose = dir.path().join("note.txt");
    std::fs::write(&prose, "Alice met Bob in Seoul.").unwrap();
    let (ok, _, err) = cli(&["extract", prose.to_str().unwrap(), "--offline"]);
    assert!(!ok);
    for name in ["dBase", "Shapefile", "SPSS", "Stata"] {
        assert!(err.contains(name), "{name} not in: {err}");
    }
}

// ---------------------------------------------------------------------------------------
// Files cut short
// ---------------------------------------------------------------------------------------

#[tokio::test]
async fn truncated_dbf_keeps_complete_records_and_names_the_cut() {
    let full = cities_dbf();
    // Records are 48 bytes after a 193-byte header; cut inside record 4 (Incheon).
    let header = 32 + 32 * CITY_FIELDS.len() + 1;
    let cut = &full[..header + 48 * 3 + 10];
    let doc = run(cut, "cities.dbf", None).await;
    assert_eq!(entities(&doc).len(), 2, "{}", doc["entities"]);
    assert_eq!(by_name(&doc, "Busan")["provenance"][0]["line"], 3);
    let w = warnings(&doc);
    assert!(w.contains("cut off at record 4"), "{w}");
    assert!(w.contains("2 complete records"), "{w}");
}

#[tokio::test]
async fn truncated_sav_keeps_complete_cases_and_names_the_cut() {
    let full = survey_sav(false);
    // Uncompressed: 6 slots of 8 bytes a case; cut inside case 3.
    let cut = &full[..full.len() - 48 - 20];
    let doc = run(cut, "survey.sav", None).await;
    let ids: Vec<&Value> = entities(&doc)
        .iter()
        .filter_map(|e| e["properties"].get("id"))
        .collect();
    assert_eq!(ids.len(), 2, "{}", doc["entities"]);
    let w = warnings(&doc);
    assert!(w.contains("cut off at record 3"), "{w}");
    let first = entities(&doc)
        .iter()
        .find(|e| e["properties"]["id"] == 1)
        .unwrap();
    assert_eq!(first["provenance"][0]["file"], "survey.sav");
}

#[tokio::test]
async fn truncated_dta_keeps_complete_records_and_names_the_cut() {
    for format in [115u16, 118] {
        let full = panel_dta(format);
        // Records are 4+1+4+8+10+4 = 31 bytes; cut inside record 3 (Jeonju).
        let start = full.windows(5).position(|w| w == b"Daegu").unwrap() - 17;
        let cut = &full[..start + 31 * 2 + 7];
        let doc = run(cut, "panel.dta", None).await;
        assert_eq!(entities(&doc).len(), 2, "{format}: {}", doc["entities"]);
        assert_eq!(by_name(&doc, "Ulsan")["provenance"][0]["line"], 2);
        let w = warnings(&doc);
        assert!(w.contains("cut off at record 3"), "{format}: {w}");
        assert!(w.contains("value labels"), "{format}: {w}");
    }
}

#[tokio::test]
async fn truncated_shp_keeps_complete_shapes_and_names_the_cut() {
    let (shp, _, dbf) = point_layer();
    let cut = &shp[..shp.len() - 5];
    let doc = run_files(
        vec![("cities.shp", cut.to_vec()), ("cities.dbf", dbf)],
        "cities",
    )
    .await;
    assert_eq!(entities(&doc).len(), 1, "{}", doc["entities"]);
    by_name(&doc, "Seoul");
    assert!(
        warnings(&doc).contains("cut off at record 2"),
        "{}",
        warnings(&doc)
    );
}

#[test]
fn truncated_inputs_reserve_nothing_for_declared_counts() {
    // A dBase header declaring four billion records, and a Stata header declaring as
    // many rows, with nothing behind them: read at once, no allocation for the count.
    let mut dbf = cities_dbf();
    let header = 32 + 32 * CITY_FIELDS.len() + 1;
    dbf.truncate(header);
    dbf[4..8].copy_from_slice(&u32::MAX.to_le_bytes());
    let cfg = ontology_engine::config::PreprocessingConfig::default();
    let parts = ontology_engine::preprocess::preprocess_parts(&dbf, None, &cfg).unwrap();
    assert!(
        parts[0]
            .warnings
            .iter()
            .any(|w| w.contains("cut off at record 1")),
        "{:?}",
        parts[0].warnings
    );
    let mut dta = panel_dta(115);
    dta[6..10].copy_from_slice(&u32::MAX.to_le_bytes());
    let parts = ontology_engine::preprocess::preprocess_parts(&dta, None, &cfg).unwrap();
    assert!(
        parts[0]
            .warnings
            .iter()
            .any(|w| w.contains("cut off at record")),
        "{:?}",
        parts[0].warnings
    );
}
