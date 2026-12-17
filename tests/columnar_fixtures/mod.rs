//! Parquet, Avro and Arrow IPC fixtures written by Rust writers (parquet's ArrowWriter,
//! arrow-ipc and apache-avro), so tests need no Python.
#![allow(dead_code)]

use std::sync::Arc;

use arrow_array::builder::{Int32Builder, ListBuilder, StringBuilder, StructBuilder};
use arrow_array::{ArrayRef, Decimal128Array, Int64Array, RecordBatch, StringArray, StructArray};
use arrow_schema::{DataType, Field, Fields, Schema};

/// Three orders: a customer (struct), items (list of structs), tags (list of strings)
/// and an amount (decimal(10, 2)). Every order is tagged `vip`, one `Tag`.
/// `(order_id, customer name, customer email, items (sku, qty), tags, amount in cents)`.
pub type Order = (
    &'static str,
    &'static str,
    &'static str,
    &'static [(&'static str, i32)],
    &'static [&'static str],
    i128,
);

pub const ORDERS: &[Order] = &[
    (
        "O-1",
        "Alice Kim",
        "alice@x.io",
        &[("A1", 2)],
        &["vip"],
        1250,
    ),
    ("O-2", "Bob Lee", "bob@x.io", &[("B2", 1)], &["vip"], 725),
    (
        "O-3",
        "Cara Diaz",
        "cara@x.io",
        &[("C3", 5)],
        &["vip"],
        10000,
    ),
];

/// The same orders written by hand as a JSON array.
pub const ORDERS_JSON: &str = r#"[
  {"order_id": "O-1", "customer": {"name": "Alice Kim", "email": "alice@x.io"}, "items": [{"sku": "A1", "qty": 2}], "tags": ["vip"], "amount": 12.50},
  {"order_id": "O-2", "customer": {"name": "Bob Lee", "email": "bob@x.io"}, "items": [{"sku": "B2", "qty": 1}], "tags": ["vip"], "amount": 7.25},
  {"order_id": "O-3", "customer": {"name": "Cara Diaz", "email": "cara@x.io"}, "items": [{"sku": "C3", "qty": 5}], "tags": ["vip"], "amount": 100.00}
]"#;

fn item_fields() -> Fields {
    Fields::from(vec![
        Field::new("sku", DataType::Utf8, false),
        Field::new("qty", DataType::Int32, false),
    ])
}

pub fn orders_schema() -> Arc<Schema> {
    let customer = Fields::from(vec![
        Field::new("name", DataType::Utf8, false),
        Field::new("email", DataType::Utf8, false),
    ]);
    Arc::new(Schema::new(vec![
        Field::new("order_id", DataType::Utf8, false),
        Field::new("customer", DataType::Struct(customer), false),
        Field::new(
            "items",
            DataType::List(Arc::new(Field::new(
                "item",
                DataType::Struct(item_fields()),
                true,
            ))),
            false,
        ),
        Field::new(
            "tags",
            DataType::List(Arc::new(Field::new("item", DataType::Utf8, true))),
            false,
        ),
        Field::new("amount", DataType::Decimal128(10, 2), false),
    ]))
}

/// Rows of [`ORDERS`] as one record batch.
pub fn orders_batch(rows: &[Order]) -> RecordBatch {
    let schema = orders_schema();
    let ids: ArrayRef = Arc::new(StringArray::from_iter_values(rows.iter().map(|r| r.0)));
    let customer: ArrayRef = Arc::new(StructArray::from(vec![
        (
            Arc::new(Field::new("name", DataType::Utf8, false)),
            Arc::new(StringArray::from_iter_values(rows.iter().map(|r| r.1))) as ArrayRef,
        ),
        (
            Arc::new(Field::new("email", DataType::Utf8, false)),
            Arc::new(StringArray::from_iter_values(rows.iter().map(|r| r.2))) as ArrayRef,
        ),
    ]));
    let mut items = ListBuilder::new(StructBuilder::from_fields(item_fields(), 4)).with_field(
        Arc::new(Field::new("item", DataType::Struct(item_fields()), true)),
    );
    for r in rows {
        for (sku, qty) in r.3 {
            let s = items.values();
            s.field_builder::<StringBuilder>(0)
                .unwrap()
                .append_value(sku);
            s.field_builder::<Int32Builder>(1)
                .unwrap()
                .append_value(*qty);
            s.append(true);
        }
        items.append(true);
    }
    let mut tags = ListBuilder::new(StringBuilder::new());
    for r in rows {
        for t in r.4 {
            tags.values().append_value(t);
        }
        tags.append(true);
    }
    let amount = Decimal128Array::from_iter_values(rows.iter().map(|r| r.5))
        .with_precision_and_scale(10, 2)
        .unwrap();
    RecordBatch::try_new(
        schema,
        vec![
            ids,
            customer,
            Arc::new(items.finish()),
            Arc::new(tags.finish()),
            Arc::new(amount),
        ],
    )
    .unwrap()
}

/// `n` flat people from row `from`: `id` and a unique `name`.
pub fn people_batch(from: usize, n: usize) -> RecordBatch {
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("name", DataType::Utf8, false),
    ]));
    RecordBatch::try_new(
        schema,
        vec![
            Arc::new(Int64Array::from_iter_values(
                (from..from + n).map(|i| i as i64 + 1),
            )),
            Arc::new(StringArray::from_iter_values(
                (from..from + n).map(|i| format!("Person {:06}", i + 1)),
            )),
        ],
    )
    .unwrap()
}

/// Batches written as Parquet, `group` rows per row group.
pub fn parquet(batches: &[RecordBatch], group: usize) -> Vec<u8> {
    use parquet::arrow::ArrowWriter;
    use parquet::basic::Compression;
    use parquet::file::properties::WriterProperties;
    let props = WriterProperties::builder()
        .set_max_row_group_row_count(Some(group))
        .set_compression(Compression::SNAPPY)
        .build();
    let mut out = Vec::new();
    let mut w = ArrowWriter::try_new(&mut out, batches[0].schema(), Some(props)).unwrap();
    for b in batches {
        w.write(b).unwrap();
    }
    w.close().unwrap();
    out
}

/// Batches written as an Arrow IPC file (Feather v2).
pub fn arrow_file(batches: &[RecordBatch]) -> Vec<u8> {
    let mut out = Vec::new();
    let mut w = arrow_ipc::writer::FileWriter::try_new(&mut out, &batches[0].schema()).unwrap();
    for b in batches {
        w.write(b).unwrap();
    }
    w.finish().unwrap();
    drop(w);
    out
}

/// Batches written as an Arrow IPC stream.
pub fn arrow_stream(batches: &[RecordBatch]) -> Vec<u8> {
    let mut out = Vec::new();
    let mut w = arrow_ipc::writer::StreamWriter::try_new(&mut out, &batches[0].schema()).unwrap();
    for b in batches {
        w.write(b).unwrap();
    }
    w.finish().unwrap();
    drop(w);
    out
}

pub const ORDERS_AVRO_SCHEMA: &str = r#"{
  "type": "record", "name": "Order", "namespace": "shop",
  "fields": [
    {"name": "order_id", "type": "string"},
    {"name": "customer", "type": {"type": "record", "name": "Customer",
      "fields": [{"name": "name", "type": "string"}, {"name": "email", "type": "string"}]}},
    {"name": "items", "type": {"type": "array", "items": {"type": "record", "name": "Item",
      "fields": [{"name": "sku", "type": "string"}, {"name": "qty", "type": "int"}]}}},
    {"name": "tags", "type": {"type": "array", "items": "string"}},
    {"name": "amount", "type": {"type": "bytes", "logicalType": "decimal", "precision": 10, "scale": 2}},
    {"name": "note", "type": ["null", "string"], "default": null}
  ]
}"#;

pub fn avro_codec(name: &str) -> apache_avro::Codec {
    match name {
        "deflate" => apache_avro::Codec::Deflate(Default::default()),
        "snappy" => apache_avro::Codec::Snappy,
        "zstandard" => apache_avro::Codec::Zstandard(Default::default()),
        _ => apache_avro::Codec::Null,
    }
}

/// [`ORDERS`] as an Avro object container file, one block per order.
pub fn avro_orders(codec: &str) -> Vec<u8> {
    use apache_avro::types::Value as A;
    let schema = apache_avro::Schema::parse_str(ORDERS_AVRO_SCHEMA).unwrap();
    let mut w = apache_avro::Writer::with_codec(&schema, Vec::new(), avro_codec(codec)).unwrap();
    for (id, name, email, items, tags, amount) in ORDERS {
        let rec = A::Record(vec![
            ("order_id".into(), A::String(id.to_string())),
            (
                "customer".into(),
                A::Record(vec![
                    ("name".into(), A::String(name.to_string())),
                    ("email".into(), A::String(email.to_string())),
                ]),
            ),
            (
                "items".into(),
                A::Array(
                    items
                        .iter()
                        .map(|(sku, qty)| {
                            A::Record(vec![
                                ("sku".into(), A::String(sku.to_string())),
                                ("qty".into(), A::Int(*qty)),
                            ])
                        })
                        .collect(),
                ),
            ),
            (
                "tags".into(),
                A::Array(tags.iter().map(|t| A::String(t.to_string())).collect()),
            ),
            (
                "amount".into(),
                A::Decimal(apache_avro::Decimal::new((*amount as i32).to_be_bytes()).unwrap()),
            ),
            ("note".into(), A::Union(0, Box::new(A::Null))),
        ]);
        w.append_value(rec).unwrap();
        w.flush().unwrap();
    }
    w.into_inner().unwrap()
}

/// `n` flat people as Avro, `block` rows per block.
pub fn avro_people(n: usize, block: usize, codec: &str) -> Vec<u8> {
    use apache_avro::types::Value as A;
    let schema = apache_avro::Schema::parse_str(
        r#"{"type": "record", "name": "Person", "fields": [
             {"name": "id", "type": "long"}, {"name": "name", "type": "string"}]}"#,
    )
    .unwrap();
    let mut w = apache_avro::Writer::with_codec(&schema, Vec::new(), avro_codec(codec)).unwrap();
    for i in 0..n {
        w.append_value(A::Record(vec![
            ("id".into(), A::Long(i as i64 + 1)),
            ("name".into(), A::String(format!("Person {:06}", i + 1))),
        ]))
        .unwrap();
        if (i + 1) % block == 0 {
            w.flush().unwrap();
        }
    }
    w.into_inner().unwrap()
}

/// A flat `name, project` table with one row naming `name`, in each format.
pub fn name_project(ext: &str, name: &str) -> Vec<u8> {
    use apache_avro::types::Value as A;
    let schema = Arc::new(Schema::new(vec![
        Field::new("name", DataType::Utf8, false),
        Field::new("project", DataType::Utf8, false),
    ]));
    let batch = RecordBatch::try_new(
        schema,
        vec![
            Arc::new(StringArray::from(vec![name])),
            Arc::new(StringArray::from(vec!["Atlas"])),
        ],
    )
    .unwrap();
    match ext {
        "avro" => {
            let s = apache_avro::Schema::parse_str(
                r#"{"type": "record", "name": "Member", "fields": [
                     {"name": "name", "type": "string"}, {"name": "project", "type": "string"}]}"#,
            )
            .unwrap();
            let mut w = apache_avro::Writer::new(&s, Vec::new()).unwrap();
            w.append_value(A::Record(vec![
                ("name".into(), A::String(name.into())),
                ("project".into(), A::String("Atlas".into())),
            ]))
            .unwrap();
            w.into_inner().unwrap()
        }
        "arrows" => arrow_stream(&[batch]),
        _ => arrow_file(&[batch]),
    }
}
