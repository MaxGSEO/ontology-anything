//! OntologyBench T1 adapter: a masked data-lake unit in, an Apache Ossie three-layer
//! ontology with EOB extensions out (`<unit>.semantic_model.yaml`, `<unit>.ontology.yaml`,
//! `<unit>.mapping.yaml`).
//!
//! Everything is inferred from the data with zero model calls, so a run is byte-for-byte
//! reproducible: file layout (`skiprows`, `nrows`, `thousands`), datatypes, missing-value
//! sentinels, minimal unique keys, inclusion-dependency joins with cardinality, and value
//! constraints that hold on every profiled row.

pub mod inference;
pub mod lake;
pub mod ossie;
pub mod profile;
pub mod validate;

use std::path::{Path, PathBuf};
use std::time::Instant;
use tracing::info;

use crate::error::{EngineError, Result};

pub use ossie::OssieDocs;

/// Builds the three documents for the lake unit at `lake_unit`.
pub fn build_unit(lake_unit: &Path, unit: &str, dataset: Option<&str>) -> Result<OssieDocs> {
    let t0 = Instant::now();
    let (tables, skipped) = lake::scan_unit(lake_unit)?;
    if tables.is_empty() {
        return Err(EngineError::UnprocessableEntity(format!(
            "no readable table in {} ({} files skipped)",
            lake_unit.display(),
            skipped.len()
        )));
    }
    let profiles: Vec<profile::TableProfile> = tables.iter().map(profile::profile_table).collect();
    let joins = profile::infer_joins(&tables, &profiles);
    let info = ossie::BuildInfo {
        unit: unit.to_string(),
        dataset: dataset.map(str::to_string),
        skipped: skipped
            .iter()
            .map(|s| (s.rel_path.clone(), s.reason.clone()))
            .collect(),
    };
    let docs = ossie::build(&tables, &profiles, &joins, &info);
    info!(
        unit,
        tables = tables.len(),
        skipped = skipped.len(),
        keys = profiles.iter().filter(|p| !p.primary_key.is_empty()).count(),
        joins = joins.len(),
        sentinels = ?profile::sentinel_summary(&profiles),
        elapsed_ms = t0.elapsed().as_millis() as u64,
        "ossie ontology built"
    );
    Ok(docs)
}

/// The YAML text of each document, in file order (semantic model, ontology, mapping).
pub fn render(docs: &OssieDocs) -> Result<[String; 3]> {
    Ok([
        emit_yaml(&docs.semantic_model)?,
        emit_yaml(&docs.ontology)?,
        emit_yaml(&docs.mapping)?,
    ])
}

/// Block-style YAML in which every string scalar is double-quoted (JSON escapes are valid
/// YAML escapes). Lake headers such as `2021-01-01 00:00:00`, `yes` or `1:30` therefore stay
/// strings under YAML 1.1 readers (PyYAML) as well as YAML 1.2 ones.
pub fn emit_yaml(v: &serde_yaml::Value) -> Result<String> {
    let mut out = String::new();
    emit(v, 0, &mut out)?;
    Ok(out)
}

fn scalar(v: &serde_yaml::Value) -> Result<Option<String>> {
    use serde_yaml::Value;
    Ok(Some(match v {
        Value::Null => "null".into(),
        Value::Bool(b) => b.to_string(),
        Value::Number(n) => n.to_string(),
        Value::String(s) => serde_json::to_string(s)
            .map_err(|e| EngineError::Internal(format!("cannot quote a YAML string: {e}")))?,
        Value::Sequence(s) if s.is_empty() => "[]".into(),
        Value::Mapping(m) if m.is_empty() => "{}".into(),
        Value::Sequence(_) | Value::Mapping(_) => return Ok(None),
        Value::Tagged(_) => {
            return Err(EngineError::Internal(
                "tagged YAML values are not emitted".into(),
            ))
        }
    }))
}

fn emit(v: &serde_yaml::Value, indent: usize, out: &mut String) -> Result<()> {
    use serde_yaml::Value;
    let pad = " ".repeat(indent);
    match v {
        Value::Mapping(m) if !m.is_empty() => {
            for (i, (k, val)) in m.iter().enumerate() {
                // The first key of a mapping inside a sequence item follows the `- `.
                if !(i == 0 && out.ends_with("- ")) {
                    out.push_str(&pad);
                }
                let key = k
                    .as_str()
                    .ok_or_else(|| EngineError::Internal("non-string YAML key".into()))?;
                out.push_str(key);
                out.push(':');
                match scalar(val)? {
                    Some(s) => {
                        out.push(' ');
                        out.push_str(&s);
                        out.push('\n');
                    }
                    None => {
                        out.push('\n');
                        emit(val, indent + 2, out)?;
                    }
                }
            }
        }
        Value::Sequence(s) if !s.is_empty() => {
            for item in s {
                out.push_str(&pad);
                out.push_str("- ");
                match scalar(item)? {
                    Some(x) => {
                        out.push_str(&x);
                        out.push('\n');
                    }
                    None if matches!(item, Value::Mapping(_)) => emit(item, indent + 2, out)?,
                    None => {
                        out.push('\n');
                        emit(item, indent + 2, out)?;
                    }
                }
            }
        }
        other => {
            out.push_str(&pad);
            out.push_str(&scalar(other)?.unwrap_or_default());
            out.push('\n');
        }
    }
    Ok(())
}

/// Writes `<unit>.{semantic_model,ontology,mapping}.yaml` into `out_dir` after the offline
/// checks pass; returns the written paths.
pub fn write_unit(docs: &OssieDocs, unit: &str, out_dir: &Path) -> Result<Vec<PathBuf>> {
    let errs = validate::check(&docs.semantic_model, &docs.ontology, &docs.mapping);
    if !errs.is_empty() {
        return Err(EngineError::ValidationFailed(errs.join("; ")));
    }
    std::fs::create_dir_all(out_dir)
        .map_err(|e| EngineError::Internal(format!("cannot create {}: {e}", out_dir.display())))?;
    let texts = render(docs)?;
    let mut out = Vec::new();
    for (kind, text) in ["semantic_model", "ontology", "mapping"].iter().zip(texts) {
        let p = out_dir.join(format!("{unit}.{kind}.yaml"));
        std::fs::write(&p, text)
            .map_err(|e| EngineError::Internal(format!("cannot write {}: {e}", p.display())))?;
        out.push(p);
    }
    info!(unit, dir = %out_dir.display(), "ossie ontology written");
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_yaml::Value;
    use std::fs;
    use std::sync::Arc;

    fn write(dir: &Path, name: &str, body: &str) {
        let p = dir.join(name);
        fs::create_dir_all(p.parent().unwrap()).unwrap();
        fs::write(p, body).unwrap();
    }

    fn write_parquet(path: &Path) {
        use parquet::data_type::{ByteArray, ByteArrayType, Int64Type};
        use parquet::file::properties::WriterProperties;
        use parquet::file::writer::SerializedFileWriter;
        use parquet::schema::parser::parse_message_type;

        let schema = Arc::new(
            parse_message_type(
                "message shipments { required int64 shipment_id; required binary order_id (UTF8); optional int64 weight_kg; }",
            )
            .unwrap(),
        );
        let file = fs::File::create(path).unwrap();
        let mut w =
            SerializedFileWriter::new(file, schema, Arc::new(WriterProperties::builder().build()))
                .unwrap();
        let mut rg = w.next_row_group().unwrap();
        let mut c = rg.next_column().unwrap().unwrap();
        c.typed::<Int64Type>()
            .write_batch(&[1, 2, 3, 4], None, None)
            .unwrap();
        c.close().unwrap();
        let mut c = rg.next_column().unwrap().unwrap();
        let ids: Vec<ByteArray> = ["O-1001", "O-1001", "O-1002", "O-1003"]
            .iter()
            .map(|s| ByteArray::from(*s))
            .collect();
        c.typed::<ByteArrayType>()
            .write_batch(&ids, None, None)
            .unwrap();
        c.close().unwrap();
        let mut c = rg.next_column().unwrap().unwrap();
        c.typed::<Int64Type>()
            .write_batch(&[12, 7, 30], Some(&[1, 1, 0, 1]), None)
            .unwrap();
        c.close().unwrap();
        rg.close().unwrap();
        w.close().unwrap();
    }

    /// A five-file lake: decorated CSV export, plain CSVs with a join, JSON and Parquet.
    fn fixture() -> tempfile::TempDir {
        let d = tempfile::tempdir().unwrap();
        write(
            d.path(),
            "customers.csv",
            "customer_id,name,segment\nC001,Ada,Retail\nC002,Bo,Wholesale\nC003,Cy,Retail\n",
        );
        write(
            d.path(),
            "orders.csv",
            "order_id,customer_id,order_date,amount\nO-1001,C001,2024-01-03,10.5\nO-1002,C002,2024-01-04,7\nO-1003,C001,2024-02-01,N/A\n",
        );
        write(
            d.path(),
            "reports/summary.csv",
            "\"Reports by year\",\n,\nYear,# of Reports\n2022,\"1,204\"\n2023,\"2,310\"\n2024,\"3,001\"\n\"Source: example\",\n",
        );
        write(
            d.path(),
            "products.json",
            r#"[{"sku":"P-01","title":"Pen","price":1.5},{"sku":"P-02","title":"Ink","price":3},{"sku":"P-03","title":"Pad","price":2.25}]"#,
        );
        write(d.path(), "notes.pdf", "%PDF-1.4 not a table");
        write_parquet(&d.path().join("shipments.parquet"));
        d
    }

    fn dataset<'a>(sm: &'a Value, name: &str) -> &'a Value {
        sm["datasets"]
            .as_sequence()
            .unwrap()
            .iter()
            .find(|d| d["name"].as_str() == Some(name))
            .unwrap_or_else(|| panic!("dataset {name} missing"))
    }

    fn eob(v: &Value) -> serde_json::Value {
        serde_json::from_str(v["custom_extensions"][0]["data"].as_str().unwrap()).unwrap()
    }

    #[test]
    fn decorated_csv_records_skiprows_nrows_and_thousands() {
        let t = lake::read_delimited(
            "\"Reports by year\",\n,\nYear,# of Reports\n2022,\"1,204\"\n2023,\"2,310\"\n\"Source: x\",\n",
            "r.csv",
            None,
        )
        .unwrap();
        assert_eq!(t.columns, vec!["Year", "# of Reports"]);
        assert_eq!(t.rows, 2);
        assert_eq!(t.parse["skiprows"], 2);
        assert_eq!(t.parse["nrows"], 2);
        assert_eq!(t.parse["thousands"], ",");
        assert_eq!(t.values[1][0].as_deref(), Some("1204"));
    }

    #[test]
    fn semicolon_csv_with_empty_header_cell() {
        let t = lake::read_delimited(";a;b\n1;x;2\n2;y;3\n", "s.csv", None).unwrap();
        assert_eq!(t.columns, vec!["Unnamed: 0", "a", "b"]);
        assert_eq!(t.parse["delimiter"], ";");
    }

    #[test]
    fn legacy_encodings_are_decoded_and_declared() {
        // A Western export with a stray `§` (0xA7) and `‡` (0x87): cp1252, not a CJK codec.
        let mut bytes = b"Category,Share\nFraud \xA7 1,5\nOther \x87,7\n".to_vec();
        bytes.extend(std::iter::repeat_n(b'x', 400));
        let (text, enc) = lake::decode_lake_text(&bytes).unwrap();
        assert_eq!(enc, Some("cp1252"));
        assert!(
            text.contains("Fraud § 1") && text.contains("Other ‡"),
            "{text}"
        );
        assert_eq!(
            lake::decode_lake_text("한글,값\n".as_bytes()).unwrap().1,
            None
        );
        let (text, enc) =
            lake::decode_lake_text(&encoding_rs::EUC_KR.encode("이름,나이\n홍길동,30\n").0)
                .unwrap();
        assert_eq!(enc, Some("cp949"));
        assert!(text.contains("홍길동"));

        let d = tempfile::tempdir().unwrap();
        fs::write(d.path().join("w.csv"), &bytes[..bytes.len() - 400]).unwrap();
        let t = lake::read_file(&d.path().join("w.csv"), "w.csv")
            .unwrap()
            .unwrap();
        assert_eq!(t.parse["encoding"], "cp1252");
        assert_eq!(t.values[0][0].as_deref(), Some("Fraud § 1"));
    }

    #[test]
    fn profile_types_sentinels_and_keys() {
        let v = |xs: &[&str]| xs.iter().map(|s| Some(s.to_string())).collect::<Vec<_>>();
        let p = profile::profile_column("amount", &v(&["1.5", "2", "-", "4"]), None);
        assert_eq!(p.datatype, profile::Datatype::Decimal);
        assert_eq!(p.na_values, vec!["-"]);
        let p = profile::profile_column("zip", &v(&["01234", "12345"]), None);
        assert_eq!(
            p.datatype,
            profile::Datatype::String,
            "leading zeros are codes, not numbers"
        );
        let p = profile::profile_column("when", &v(&["2024-01-01", "2024-01-02 10:00:00"]), None);
        assert_eq!(p.datatype, profile::Datatype::DateTime);
        let p = profile::profile_column("Year", &v(&["2020", "2021"]), None);
        assert!(p.is_year && p.unique);
    }

    #[test]
    fn fixture_lake_builds_valid_ossie_with_keys_joins_and_parse_specs() {
        let d = fixture();
        let docs = build_unit(d.path(), "shop", Some("bi-bench")).unwrap();
        let errs = validate::check(&docs.semantic_model, &docs.ontology, &docs.mapping);
        assert!(errs.is_empty(), "{errs:?}");
        let sm = &docs.semantic_model;

        assert_eq!(dataset(sm, "customers")["primary_key"][0], "customer_id");
        assert_eq!(dataset(sm, "orders")["primary_key"][0], "order_id");
        assert_eq!(dataset(sm, "products")["primary_key"][0], "sku");
        assert_eq!(dataset(sm, "shipments")["primary_key"][0], "shipment_id");
        let summary = eob(dataset(sm, "summary"));
        assert_eq!(summary["raw"]["path"], "reports/summary.csv");
        assert_eq!(summary["parse"]["skiprows"], 2);
        assert_eq!(summary["parse"]["thousands"], ",");
        assert_eq!(eob(dataset(sm, "shipments"))["source_kind"], "parquet");

        let amount = &dataset(sm, "orders")["fields"][3];
        assert_eq!(amount["datatype"], "Decimal");
        assert_eq!(eob(amount)["na_values"][0], "N/A");

        let rels = sm["relationships"].as_sequence().unwrap();
        let has = |from: &str, col: &str, to: &str, card: &str| {
            rels.iter().any(|r| {
                r["from"] == from
                    && r["to"] == to
                    && r["from_columns"][0] == col
                    && eob(r)["cardinality"] == card
            })
        };
        assert!(
            has("orders", "customer_id", "customers", "many_to_one"),
            "{rels:?}"
        );
        assert!(
            has("shipments", "order_id", "orders", "many_to_one"),
            "{rels:?}"
        );
        assert_eq!(rels.len(), 2, "no accidental joins: {rels:?}");

        // Skipped files are reported, not silently dropped.
        assert!(eob(sm)["note"].as_str().unwrap().contains("notes.pdf"));

        // Ontology: the join is an entity relationship, attributes are value types.
        let on = docs.ontology["ontology"].as_sequence().unwrap();
        let orders = on.iter().find(|c| c["concept"] == "Orders").unwrap();
        assert_eq!(orders["identify_by"][0], "order_id");
        let cust = orders["relationships"]
            .as_sequence()
            .unwrap()
            .iter()
            .find(|r| r["name"] == "customer_id")
            .unwrap();
        assert_eq!(cust["roles"][0]["concept"], "Customers");
        assert_eq!(cust["multiplicity"], "ManyToOne");
        let order_id = on.iter().find(|c| c["concept"] == "OrdersOrderId").unwrap();
        assert_eq!(
            order_id["requires"][0],
            "regexp_matches(OrdersOrderId, '^O\\-[0-9]{4}$')"
        );
    }

    #[test]
    fn build_is_deterministic_and_round_trips_through_yaml() {
        let d = fixture();
        let a = render(&build_unit(d.path(), "shop", None).unwrap()).unwrap();
        let b = render(&build_unit(d.path(), "shop", None).unwrap()).unwrap();
        assert_eq!(a, b);
        let parsed: Vec<Value> = a.iter().map(|t| serde_yaml::from_str(t).unwrap()).collect();
        assert!(validate::check(&parsed[0], &parsed[1], &parsed[2]).is_empty());

        let out = tempfile::tempdir().unwrap();
        let docs = build_unit(d.path(), "shop", None).unwrap();
        let paths = write_unit(&docs, "shop", out.path()).unwrap();
        let names: Vec<String> = paths
            .iter()
            .map(|p| p.file_name().unwrap().to_string_lossy().into_owned())
            .collect();
        assert_eq!(
            names,
            [
                "shop.semantic_model.yaml",
                "shop.ontology.yaml",
                "shop.mapping.yaml"
            ]
        );
    }

    #[test]
    fn validator_catches_broken_cross_layer_references() {
        let d = fixture();
        let docs = build_unit(d.path(), "shop", None).unwrap();

        let mut mp = docs.mapping.clone();
        mp["concept_mappings"][0]["link_mappings"][0]["children"][0]["object_mapping"]
            ["expression"] = Value::String("customers.missing".into());
        let errs = validate::check_eob(&docs.semantic_model, &docs.ontology, &mp);
        assert!(
            errs.iter()
                .any(|e| e.contains("not a dataset.field: customers.missing")),
            "{errs:?}"
        );

        let mut mp = docs.mapping.clone();
        mp["concept_mappings"][0]["concept"] = Value::String("Ghost".into());
        let errs = validate::check_eob(&docs.semantic_model, &docs.ontology, &mp);
        assert!(errs.iter().any(|e| e.contains("Ghost")), "{errs:?}");

        let mut sm = docs.semantic_model.clone();
        sm["relationships"][0]["to_columns"] = serde_yaml::from_str("[nope]").unwrap();
        let errs = validate::check_eob(&sm, &docs.ontology, &docs.mapping);
        assert!(
            errs.iter().any(|e| e.contains("nope not a field")),
            "{errs:?}"
        );

        let mut sm = docs.semantic_model.clone();
        sm["custom_extensions"][0]["data"] = Value::String("{not json".into());
        assert!(!validate::check(&sm, &docs.ontology, &docs.mapping).is_empty());

        let mut on = docs.ontology.clone();
        on["ontology"][0]["custom_extensions"] = Value::Sequence(vec![]);
        let errs = validate::check(&docs.semantic_model, &on, &docs.mapping);
        assert!(
            errs.iter()
                .any(|e| e.contains("'custom_extensions' is not allowed")),
            "{errs:?}"
        );
    }

    #[test]
    fn missing_or_empty_unit_is_an_error() {
        assert!(build_unit(Path::new("/definitely/not/here"), "x", None).is_err());
        let d = tempfile::tempdir().unwrap();
        write(d.path(), "readme.txt", "nothing tabular");
        assert!(build_unit(d.path(), "x", None).is_err());
    }

    #[test]
    fn yaml_keeps_timestamp_and_boolean_looking_headers_as_strings() {
        let v: Value = serde_yaml::from_str(
            r#"{a: ["2021-01-01 00:00:00", "yes", "1:30", "say \"hi\"\nbye", "~"], b: {c: 1, d: [], e: {}}, f: [[1, 2], {g: true}]}"#,
        )
        .unwrap();
        let text = emit_yaml(&v).unwrap();
        assert!(text.contains("- \"2021-01-01 00:00:00\"\n"), "{text}");
        assert!(text.contains("- \"yes\"\n"), "{text}");
        let back: Value = serde_yaml::from_str(&text).unwrap();
        assert_eq!(back, v, "{text}");
    }

    #[test]
    fn names_are_valid_identifiers() {
        assert_eq!(
            ossie::snake("Assembly details _ BOM"),
            "assembly_details_bom"
        );
        assert_eq!(ossie::snake("OrderLine (2)"), "order_line_2");
        assert_eq!(ossie::snake("2024_CSN_Report"), "t_2024_csn_report");
        assert_eq!(ossie::pascal("rel-f1"), "RelF1");
        assert_eq!(ossie::pascal("109267352"), "T109267352");
        assert_eq!(ossie::quote_ident("a \"b\""), "\"a \"\"b\"\"\"");
    }
}
